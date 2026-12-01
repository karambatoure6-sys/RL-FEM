"""Entraînement PPO de la politique GNN (docs/consignes_nuit.md §4, §6 étape 5).

Une itération : B assemblages du jeu d'entraînement fixe, G actions tirées par assemblage avec la
politique courante, récompenses (cache par (graine, action), résolutions réparties sur les
processus), avantages leave-one-out, puis `epochs` passes de PPO en mini-lots.

Par tranches : un lancement s'arrête après --minutes (60 au plus) en écrivant un point de reprise,
et --resume repart de ce point. L'entraînement se termine après budget.iterations itérations ou
budget.minutes_entrainement minutes cumulées ; il écrit alors results/train_summary.json.

Lancer avec : uv run python src/train.py [--resume] [--minutes 55]
Relance (§4.4, au plus 2) : uv run python src/train.py --relance --lr 1e-3 --entropie 0.02
"""

import parallel  # noqa: F401  (un seul fil BLAS, avant numpy)

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

import env
from generator import generate_assembly
from graph import FEATURES, build_graph

if __name__ != "__mp_main__":   # les processus de calcul (spawn) n'ont pas besoin de torch
    import torch

    import ppo
    from policy import make_policy

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CACHE_DIR = RESULTS / "cache" / "fine"
CHECKPOINT = RESULTS / "checkpoint.pt"
MODEL = RESULTS / "model.pt"
LOG = RESULTS / "train_log.csv"
LOG_EVAL = RESULTS / "train_eval.csv"
SUMMARY = RESULTS / "train_summary.json"
COLUMNS = ["iter", "relance", "r_moy", "tps", "err", "seuil", "entropie", "frac_F", "frac_G", "frac_U",
           "nouvelles_resolutions", "duree_s", "minutes_cumulees", "lr", "coef_entropie"]
N_SUIVI = 50        # assemblages d'entraînement pour le signal d'apprentissage
EVAL_EVERY = 50     # itérations entre deux mesures de la politique déterministe
SAVE_EVERY = 25     # itérations entre deux points de reprise
N_ALEATOIRE = 16    # tirages de la politique aléatoire par assemblage de suivi


class Data:
    """Jeu d'entraînement fixe : assemblages, graphes en tenseurs, statistiques de normalisation."""

    def __init__(self, cfg):
        n_range = tuple(cfg["n_range"])
        seeds = range(*cfg["graines"]["entrainement"])
        self.assemblies = [generate_assembly(n_range, s) for s in seeds]
        graphs = [build_graph(a) for a in self.assemblies]
        self.A = [torch.tensor(A, dtype=torch.float32) for A, _ in graphs]
        self.X = [torch.tensor(X, dtype=torch.float32) for _, X in graphs]
        X_all = np.vstack([X for _, X in graphs])
        self.x_mean, self.x_std = X_all.mean(0), X_all.std(0)
        self.a_scale = 1.0 / np.concatenate([A[A > 0] for A, _ in graphs]).mean()

    def batch(self, idx):
        """Graphes idx traités ensemble : A diagonale par blocs, X empilé, appartenance (B, n_tot)."""
        sizes = [len(self.A[i]) for i in idx]
        member = torch.zeros(len(idx), sum(sizes))
        for b, start in enumerate(np.cumsum([0] + sizes[:-1])):
            member[b, start:start + sizes[b]] = 1
        return torch.block_diag(*[self.A[i] for i in idx]), torch.cat([self.X[i] for i in idx]), member, sizes


def split(acts_row, sizes):
    """Découpe un vecteur d'actions (n_tot,) en un tuple par assemblage."""
    out, start = [], 0
    for n in sizes:
        out.append(tuple(int(v) for v in acts_row[start:start + n]))
        start += n
    return out


class Rewards:
    """Termes (tps, err, seuil, Mg) par (graine, action), calculés en parallèle, gardés en cache."""

    def __init__(self, pool, cfg, cache=None):
        self.pool, self.cfg = pool, cfg
        self.cache = cache if cache is not None else {}

    def fill(self, pairs):
        """pairs : liste de (assemblage, action). Calcule ce qui manque au cache, une tâche par
        assemblage. Renvoie le nombre de résolutions faites."""
        todo = {}
        for asm, a in pairs:
            if (asm.seed, a) not in self.cache:
                todo.setdefault(asm.seed, (asm, set()))[1].add(a)
        tasks = [(asm, sorted(acts), str(CACHE_DIR)) for asm, acts in todo.values()]
        for (asm, acts, _), res in zip(tasks, self.pool.map(env.components_task, tasks, chunksize=1)):
            self.cache.update(zip([(asm.seed, a) for a in acts], res))
        return sum(len(t[1]) for t in tasks)

    def r(self, seed, action):
        tps, err, seuil, _ = self.cache[(seed, action)]
        return env.combine(tps, err, seuil, self.cfg)


def mean_reward(rewards, data, idx, actions):
    rewards.fill([(data.assemblies[i], a) for i, a in zip(idx, actions)])
    return float(np.mean([rewards.r(data.assemblies[i].seed, a) for i, a in zip(idx, actions)]))


def greedy(policy, data, idx):
    """Action la plus probable, plaque par plaque (loi produit, F4), et entropie moyenne par plaque."""
    A, X, _, sizes = data.batch(idx)
    with torch.no_grad():
        logP = policy.log_probs(A, X)
    entropy = float(-(logP.exp() * logP).sum(0).mean())
    return split(logP.argmax(0).tolist(), sizes), entropy


def ppo_iteration(policy, opt, data, rewards, idx, p, gen):
    """Une itération de PPO ; renvoie les mesures du journal."""
    B, G = len(idx), p["G"]
    A, X, member, sizes = data.batch(idx)
    with torch.no_grad():
        logP = policy.log_probs(A, X)                                   # (3, n_tot)
        acts = torch.multinomial(logP.exp().T, G, replacement=True, generator=gen).T   # (G, n_tot)
        logp_old = (logP.gather(0, acts) @ member.T).T                 # (B, G)
        entropy = float(-(logP.exp() * logP).sum(0).mean())
    per_asm = [split(acts[g].tolist(), sizes) for g in range(G)]       # per_asm[g][b]
    seeds = [data.assemblies[i].seed for i in idx]
    n_new = rewards.fill([(data.assemblies[i], per_asm[g][b]) for b, i in enumerate(idx) for g in range(G)])
    terms = np.array([[rewards.cache[(seeds[b], per_asm[g][b])][:3] for g in range(G)] for b in range(B)])
    R = torch.tensor(env.combine(terms[..., 0], terms[..., 1], terms[..., 2], rewards.cfg), dtype=torch.float32)
    adv = ppo.advantages(R)

    flat_b = torch.arange(B).repeat_interleave(G)
    flat_g = torch.arange(G).repeat(B)
    for _ in range(p["epochs"]):
        for mb in torch.randperm(B * G, generator=gen).split(p["minibatch"]):
            logP = policy.log_probs(A, X)
            logp = (logP.gather(0, acts) @ member.T).T
            b, g = flat_b[mb], flat_g[mb]
            # entropie de la loi jointe pi(. | s) = somme des entropies des plaques, moyenne sur les assemblages
            ent = (-(logP.exp() * logP).sum(0) @ member.T).mean()
            loss = ppo.ppo_loss(logp[b, g], logp_old[b, g], adv[b, g], p["clip"]) - p["entropie"] * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), p["grad_clip"])
            opt.step()

    frac = [float((acts == lv).float().mean()) for lv in range(3)]
    return {"r_moy": float(R.mean()), "tps": float(terms[..., 0].mean()), "err": float(terms[..., 1].mean()),
            "seuil": float(terms[..., 2].mean()), "entropie": entropy, "frac_F": frac[0], "frac_G": frac[1],
            "frac_U": frac[2], "nouvelles_resolutions": n_new}


def append_csv(path, columns, row):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in columns})


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def new_policy(cfg, data, seed):
    torch.manual_seed(seed)
    policy = make_policy(len(FEATURES), cfg["K"], cfg["politique"]["cachee"])
    policy.set_normalization(data.x_mean, data.x_std, data.a_scale)
    return policy


def summary(policy, data, rewards, state, arret):
    """Signal d'apprentissage : politique déterministe contre politique aléatoire sur N_SUIVI assemblages."""
    idx = list(range(N_SUIVI))
    acts, entropy = greedy(policy, data, idx)
    r_pol = mean_reward(rewards, data, idx, acts)
    rng = np.random.default_rng(12345)
    rand_idx = [i for i in idx for _ in range(N_ALEATOIRE)]
    rand_acts = [tuple(int(v) for v in rng.integers(3, size=len(data.A[i]))) for i in rand_idx]
    r_rand = mean_reward(rewards, data, rand_idx, rand_acts)
    return {"iterations": state["iteration"], "minutes": state["minutes"], "arret": arret,
            "relances": state["relances"], "changements_hyperparametres": state["changements"],
            "r_politique": r_pol, "r_aleatoire": r_rand, "signal_apprentissage": r_pol > r_rand,
            "entropie_fin": entropy, "n_assemblages_suivi": N_SUIVI, "tirages_aleatoires_par_assemblage": N_ALEATOIRE,
            "resolutions_en_cache": len(rewards.cache)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--relance", action="store_true")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--entropie", type=float)
    ap.add_argument("--minutes", type=float, default=55.0)
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(1)
    RESULTS.mkdir(exist_ok=True)

    cfg = env.load_config()
    p, budget = dict(cfg["ppo"]), cfg["budget"]
    data = Data(cfg)

    if args.resume or args.relance:
        state = torch.load(CHECKPOINT, weights_only=False)
        if state.get("termine") and not args.relance:
            print("Entraînement déjà terminé.")
            return
        p["lr"], p["entropie"] = state["lr"], state["entropie"]
    else:
        for f in (LOG, LOG_EVAL, SUMMARY, CHECKPOINT):
            f.unlink(missing_ok=True)
        state = {"iteration": 0, "minutes": 0.0, "relances": 0, "cache": {},
                 "changements": list(cfg.get("changements_hyperparametres", [])),
                 "lr": p["lr"], "entropie": p["entropie"], "termine": False}

    policy = new_policy(cfg, data, seed=state["relances"])
    opt = torch.optim.Adam(policy.parameters(), lr=p["lr"])
    gen = torch.Generator().manual_seed(1000 + state["relances"])
    rng = np.random.default_rng(2000 + state["relances"])
    if args.relance:
        if state["relances"] >= 2:
            raise SystemExit("Au plus deux relances (§4.4).")
        state["relances"] += 1
        change = {"relance": state["relances"], "apres_iterations": state["iteration"],
                  "lr": [p["lr"], args.lr or p["lr"]], "entropie": [p["entropie"], args.entropie or p["entropie"]]}
        p["lr"], p["entropie"] = args.lr or p["lr"], args.entropie or p["entropie"]
        state.update(iteration=0, lr=p["lr"], entropie=p["entropie"], termine=False)
        state["changements"].append(change)
        policy = new_policy(cfg, data, seed=state["relances"])
        opt = torch.optim.Adam(policy.parameters(), lr=p["lr"])
        gen = torch.Generator().manual_seed(1000 + state["relances"])
        rng = np.random.default_rng(2000 + state["relances"])
    elif args.resume:
        policy.load_state_dict(state["policy"])
        opt.load_state_dict(state["opt"])
        gen.set_state(state["gen"])
        rng.bit_generator.state = state["rng"]

    minutes_before = state["minutes"]

    def checkpoint():
        state.update(policy=policy.state_dict(), opt=opt.state_dict(), gen=gen.get_state(),
                     rng=rng.bit_generator.state, minutes=minutes_before + (time.time() - t0) / 60)
        save(CHECKPOINT, state)
        save(MODEL, {"state_dict": policy.state_dict(), "in_dim": len(FEATURES), "K": cfg["K"],
                     "hidden": cfg["politique"]["cachee"], "features": FEATURES})

    arret = None
    with parallel.make_pool(budget["processus"]) as pool:
        rewards = Rewards(pool, cfg, state["cache"])
        state["cache"] = rewards.cache
        while True:
            minutes = minutes_before + (time.time() - t0) / 60
            if state["iteration"] >= budget["iterations"]:
                arret = "fin"
                break
            if minutes >= budget["minutes_entrainement"]:
                arret = "budget"
                break
            if (time.time() - t0) / 60 >= args.minutes:
                break
            t_it = time.time()
            idx = rng.choice(len(data.A), size=p["B"], replace=False)
            row = ppo_iteration(policy, opt, data, rewards, idx, p, gen)
            state["iteration"] += 1
            row.update(iter=state["iteration"], relance=state["relances"], duree_s=time.time() - t_it,
                       minutes_cumulees=minutes_before + (time.time() - t0) / 60, lr=p["lr"],
                       coef_entropie=p["entropie"])
            append_csv(LOG, COLUMNS, row)
            if state["iteration"] % EVAL_EVERY == 0 or state["iteration"] == 1:
                acts, ent = greedy(policy, data, range(N_SUIVI))
                r_det = mean_reward(rewards, data, range(N_SUIVI), acts)
                append_csv(LOG_EVAL, ["iter", "relance", "r_deterministe", "entropie"],
                           {"iter": state["iteration"], "relance": state["relances"], "r_deterministe": r_det,
                            "entropie": ent})
                print(f"it {state['iteration']:5d} | r {row['r_moy']:.3f} | r_det(50) {r_det:.3f} | "
                      f"tps {row['tps']:.3f} err {row['err']:.3f} seuil {row['seuil']:.3f} | H {row['entropie']:.3f} | "
                      f"F/G/U {row['frac_F']:.2f}/{row['frac_G']:.2f}/{row['frac_U']:.2f} | "
                      f"{row['duree_s']:.1f} s | {row['minutes_cumulees']:.1f} min | cache {len(rewards.cache)}",
                      flush=True)
            if state["iteration"] % SAVE_EVERY == 0:
                checkpoint()

        if arret is not None:
            state["termine"] = True
            checkpoint()
            s = summary(policy, data, rewards, state, arret)
            state["minutes"] = minutes_before + (time.time() - t0) / 60
            s["minutes"] = state["minutes"]
            save(CHECKPOINT, state)
            SUMMARY.write_text(json.dumps(s, indent=2), encoding="utf-8")
            print("Terminé :", json.dumps(s, indent=2), flush=True)
        else:
            checkpoint()
            print(f"Tranche finie à l'itération {state['iteration']} ({state['minutes']:.1f} min cumulées) : "
                  f"reprendre avec --resume.", flush=True)


if __name__ == "__main__":
    main()
