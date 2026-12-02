"""Entraînement de la politique MLP par plaque (src/policy_mlp.py) sur le problème v3, avec PPO.

On garde tout ce que Fares a fixé pour la v3 : récompense et réglages PPO de config/v3.json,
assemblages d'entraînement (graines "entrainement"), briques PPO de src/ppo.py (avantages,
objectif écrêté) et calcul des récompenses de src/oracle.py (Evaluator : résolutions en
parallèle, gardées en cache sur disque). src/train.py n'est pas encore passé en v3 : la boucle
PPO est donc écrite ici, sur le modèle de train.ppo_iteration.

Une itération PPO :
  1. on tire B assemblages d'entraînement au hasard (B = 16 dans config/v3.json) ;
  2. pour chacun, on tire G choix de maillage (G = 8) selon les probabilités du réseau ;
  3. chaque choix est maillé, résolu et noté par la récompense
     r = -(alpha Tps + beta Err + gamma Seuil) (en parallèle, avec un cache) ;
  4. avantage d'un choix = sa récompense moins la moyenne des G - 1 autres choix du même
     assemblage, divisé par l'écart-type des récompenses de cet assemblage ;
  5. mise à jour du réseau : les choix meilleurs que la moyenne deviennent plus probables,
     les autres moins. PPO limite la taille de chaque pas (écrêtage) et un bonus
     d'entropie garde un peu de hasard, pour continuer à essayer d'autres choix.

Lancer depuis la racine du projet :
    uv run python src/train_mlp.py [--graine 0] [--sans-voisinage] [--iterations 600] [--minutes 60] [--processus 12]
Sorties dans results/v3/mlp/graine_<g>/ (ou results/v3/mlp/sans_voisinage_graine_<g>/) :
model.pt (poids du réseau) et train_log.csv (une ligne par itération).
"""

import parallel  # noqa: F401  (un seul fil BLAS par processus : à importer avant numpy)

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

from config import load_config, results_dir
from generator import generate_assembly
from mesh import level_sizes

if __name__ != "__mp_main__":  # les processus de calcul (spawn) n'ont besoin ni de torch ni du réseau
    import torch

    import ppo
    from graph import FEATURES
    from oracle import Evaluator
    from policy_mlp import ALL_FEATURES, MLPPolicy, build_features

L = len(level_sizes())  # nombre de niveaux de maillage (5 dans config/v3.json)

# Colonnes de train_log.csv, une ligne par itération :
#   r_moy                 : récompense moyenne des B x G choix tirés ;
#   r_deterministe        : récompense moyenne du choix le plus probable sur N_SUIVI assemblages
#                           (remplie seulement toutes les SUIVI_EVERY itérations) ;
#   tps, err, seuil       : moyennes des 3 termes de la récompense sur les choix tirés ;
#   entropie              : hasard restant, en moyenne par plaque (ln L = 1,61 au départ) ;
#   frac_0 ... frac_{L-1} : part de chaque niveau dans les choix tirés (0 = le plus fin) ;
#   nouvelles_resolutions : résolutions faites pendant l'itération (hors cache) ;
#   duree_s, minutes      : durée de l'itération [s], temps écoulé depuis le début [min].
COLUMNS = (["iter", "r_moy", "r_deterministe", "tps", "err", "seuil", "entropie"]
           + [f"frac_{lv}" for lv in range(L)] + ["nouvelles_resolutions", "duree_s", "minutes"])
N_SUIVI = 50      # assemblages d'entraînement sur lesquels on suit le choix déterministe
SUIVI_EVERY = 25  # itérations entre deux mesures (et deux sauvegardes du modèle)


class TrainingSet:
    """Jeu d'entraînement fixe : les assemblages de Fares et leurs caractéristiques MLP.

    Paramètres
    ----------
    cfg       : configuration (config/v3.json).
    voisinage : vrai pour ajouter les 5 caractéristiques de VOISINAGE (voir policy_mlp).

    Attributs
    ---------
    assemblies   : les assemblages d'entraînement (graines "entrainement" de la configuration).
    X            : une matrice (n_plaques, n_caractéristiques) par assemblage, en tenseurs.
    x_mean, x_std: moyenne et écart-type de chaque caractéristique, sur toutes les plaques.
    """

    def __init__(self, cfg: dict, voisinage: bool):
        seeds = range(*cfg["graines"]["entrainement"])
        self.assemblies = [generate_assembly(s, cfg["generateur"]) for s in seeds]
        feats = [build_features(a, voisinage)[1] for a in self.assemblies]
        self.X = [torch.tensor(X, dtype=torch.float32) for X in feats]
        X_all = np.vstack(feats)  # toutes les plaques de tous les assemblages
        self.x_mean, self.x_std = X_all.mean(0), X_all.std(0)

    def batch(self, idx):
        """Regroupe plusieurs assemblages pour les passer ensemble dans le réseau.

        Paramètres
        ----------
        idx : indices des assemblages du lot.

        Renvoie
        -------
        X      : (n_tot, n_caractéristiques) les plaques de tous les assemblages, à la suite.
        member : (B, n_tot) member[b, i] = 1 si la plaque i appartient à l'assemblage b ;
                 member @ v additionne v plaque par plaque, pour chaque assemblage.
        sizes  : nombre de plaques de chaque assemblage.
        """
        sizes = [len(self.X[i]) for i in idx]
        member = torch.zeros(len(idx), sum(sizes))
        for b, start in enumerate(np.cumsum([0] + sizes[:-1])):
            member[b, start:start + sizes[b]] = 1
        return torch.cat([self.X[i] for i in idx]), member, sizes


def split(levels, sizes) -> list[tuple]:
    """Découpe une suite de niveaux (n_tot,) en un choix de maillage (tuple) par assemblage."""
    out, start = [], 0
    for n in sizes:
        out.append(tuple(int(v) for v in levels[start:start + n]))
        start += n
    return out


def greedy_rewards(policy, data: TrainingSet, ev, idx, rc: dict) -> float:
    """Récompense moyenne du choix déterministe (niveau le plus probable) sur les assemblages idx.

    Paramètres
    ----------
    policy : la politique MLP.
    data   : le jeu d'entraînement.
    ev     : l'Evaluator (récompenses en cache, résolutions en parallèle).
    idx    : indices des assemblages.
    rc     : section "recompense" de la configuration (poids alpha, beta, gamma...).
    """
    X, _, sizes = data.batch(idx)
    with torch.no_grad():
        actions = split(policy.log_probs(None, X).argmax(0).tolist(), sizes)
    keys = ev.add([data.assemblies[i] for i in idx])
    ev.ensure(zip(keys, actions))
    return float(np.mean([ev.rewards(k, [a], rc)[0] for k, a in zip(keys, actions)]))


def ppo_iteration(policy, opt, data: TrainingSet, ev, idx, p: dict, rc: dict, gen) -> dict:
    """Fait une itération de PPO (étapes 1 à 5 en haut du fichier) et renvoie ses mesures.

    Paramètres
    ----------
    policy : la politique MLP, mise à jour sur place.
    opt    : l'optimiseur (Adam).
    data   : le jeu d'entraînement.
    ev     : l'Evaluator (récompenses).
    idx    : indices des B assemblages du lot.
    p      : section "ppo" de la configuration (G, epochs, minibatch, clip, entropie...).
    rc     : section "recompense" de la configuration.
    gen    : générateur aléatoire de torch, pour les tirages des choix.

    Renvoie
    -------
    Un dictionnaire avec les colonnes r_moy, tps, err, seuil, entropie, frac_0... et
    nouvelles_resolutions de train_log.csv.
    """
    B, G = len(idx), p["G"]
    X, member, sizes = data.batch(idx)

    # Tirage de G choix de maillage par assemblage, avec la politique actuelle
    with torch.no_grad():
        logP = policy.log_probs(None, X)                                               # (L, n_tot)
        acts = torch.multinomial(logP.exp().T, G, replacement=True, generator=gen).T  # (G, n_tot)
        logp_old = (logP.gather(0, acts) @ member.T).T  # log-proba de chaque choix, (B, G)
        entropy = float(-(logP.exp() * logP).sum(0).mean())
    choices = [split(acts[g].tolist(), sizes) for g in range(G)]  # choices[g][b]

    # Récompenses : seuls les choix absents du cache sont résolus
    keys = ev.add([data.assemblies[i] for i in idx])
    n_new = ev.ensure((keys[b], choices[g][b]) for b in range(B) for g in range(G))
    det = [ev.details(keys[b], [choices[g][b] for g in range(G)], rc) for b in range(B)]
    R = torch.tensor(np.array([d["r"] for d in det]), dtype=torch.float32)  # (B, G)
    adv = ppo.advantages(R, eps=p["eps_avantages"], norm=p["normalisation_avantages"])

    # Mise à jour : epochs passes sur les B x G choix, en mini-lots
    flat_b = torch.arange(B).repeat_interleave(G)
    flat_g = torch.arange(G).repeat(B)
    for _ in range(p["epochs"]):
        for mb in torch.randperm(B * G, generator=gen).split(p["minibatch"]):
            logP = policy.log_probs(None, X)
            logp = (logP.gather(0, acts) @ member.T).T
            b, g = flat_b[mb], flat_g[mb]
            # Entropie de la loi jointe = somme des entropies des plaques, moyenne sur les assemblages
            ent = (-(logP.exp() * logP).sum(0) @ member.T).mean()
            loss = ppo.ppo_loss(logp[b, g], logp_old[b, g], adv[b, g], p["clip"]) - p["entropie"] * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), p["grad_clip"])
            opt.step()

    frac = {f"frac_{lv}": float((acts == lv).float().mean()) for lv in range(L)}
    return {"r_moy": float(R.mean()), "tps": float(np.mean([d["tps"] for d in det])),
            "err": float(np.mean([d["err"] for d in det])), "seuil": float(np.mean([d["seuil"] for d in det])),
            "entropie": entropy, **frac, "nouvelles_resolutions": n_new}


def save_model(path: Path, policy, hidden: int, features: list[str]) -> None:
    """Enregistre le réseau dans un fichier, pour le recharger avec policy_mlp.load_mlp.

    Paramètres
    ----------
    path     : fichier de sortie (model.pt).
    policy   : la politique MLP (poids et standardisation). Pas d'annotation de type :
               MLPPolicy n'est pas importé dans les processus de calcul.
    hidden   : taille des couches cachées, pour recréer le réseau au chargement.
    features : noms des caractéristiques d'entrée, dans l'ordre des colonnes de X.
    """
    tmp = path.with_suffix(".tmp")  # écrit à côté puis renommé : jamais de fichier à moitié écrit
    torch.save({"state_dict": policy.state_dict(), "in_dim": len(features), "hidden": hidden, "L": policy.L,
                "voisinage": policy.voisinage, "features": features}, tmp)
    os.replace(tmp, path)


def append_csv(path: Path, row: dict) -> None:
    """Ajoute une ligne (colonnes COLUMNS) à la fin d'un CSV, avec l'en-tête si le fichier est neuf."""
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in COLUMNS})


def main():
    """Entraîne une politique MLP et l'enregistre (étapes d'une itération : voir en haut du fichier).

    Le dossier de sortie dépend de la graine et de --sans-voisinage, pour ne pas écraser les
    autres lancements. Au départ, on affiche la récompense de chaque choix uniforme sur les
    N_SUIVI assemblages de suivi, pour situer la politique. Toutes les SUIVI_EVERY itérations,
    on mesure la récompense du choix déterministe sur ces mêmes assemblages, on l'affiche et
    on enregistre le modèle. L'entraînement s'arrête après --iterations itérations ou
    --minutes minutes.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, default=0, help="graine du réseau et des tirages")
    ap.add_argument("--sans-voisinage", action="store_true",
                    help="retirer les 5 caractéristiques de voisinage (test d'ablation)")
    ap.add_argument("--iterations", type=int, default=600, help="nombre maximal d'itérations PPO")
    ap.add_argument("--minutes", type=float, default=60.0, help="durée maximale de l'entraînement")
    ap.add_argument("--processus", type=int, default=12, help="processus pour les résolutions")
    args = ap.parse_args()
    torch.set_num_threads(1)  # le réseau est petit : un seul fil suffit

    cfg = load_config()
    p, rc = dict(cfg["ppo"]), cfg["recompense"]  # mêmes réglages PPO et même récompense que le GNN
    hidden = cfg["politique"]["cachee"]         # même largeur de couche cachée que le GNN

    # Un dossier par lancement, pour ne pas écraser les autres graines
    voisinage = not args.sans_voisinage
    out = results_dir(cfg) / "mlp" / f"{'' if voisinage else 'sans_voisinage_'}graine_{args.graine}"
    out.mkdir(parents=True, exist_ok=True)
    model_path, log = out / "model.pt", out / "train_log.csv"
    log.unlink(missing_ok=True)  # un nouveau lancement repart d'un journal vide

    features = ALL_FEATURES if voisinage else FEATURES
    data = TrainingSet(cfg, voisinage)

    # Réseau, optimiseur et générateurs aléatoires, tous fixés par la graine
    torch.manual_seed(args.graine)
    policy = MLPPolicy(len(features), hidden, L, voisinage)
    policy.set_normalization(data.x_mean, data.x_std)
    opt = torch.optim.Adam(policy.parameters(), lr=p["lr"])
    gen = torch.Generator().manual_seed(1000 + args.graine)  # tirage des choix de maillage
    rng = np.random.default_rng(2000 + args.graine)          # tirage des assemblages de chaque lot

    print(f"{out.name} : {len(data.assemblies)} assemblages d'entraînement, {len(features)} caractéristiques "
          f"par plaque, {L} niveaux, {sum(t.numel() for t in policy.parameters())} paramètres", flush=True)
    t0 = time.time()
    suivi = list(range(N_SUIVI))
    with parallel.make_pool(args.processus) as pool:
        ev = Evaluator(cfg, pool)  # résolutions en parallèle, gardées en cache (mémoire et disque)

        # Repères : récompense de chaque choix uniforme sur les assemblages de suivi
        keys = ev.add([data.assemblies[i] for i in suivi])
        uniformes = {lv: [tuple([lv] * len(data.X[i])) for i in suivi] for lv in range(L)}
        ev.ensure((k, a) for lvs in uniformes.values() for k, a in zip(keys, lvs))
        print("repères, tout au même niveau : " + " | ".join(
            f"niveau {lv} {np.mean([ev.rewards(k, [a], rc)[0] for k, a in zip(keys, acts)]):.3f}"
            for lv, acts in uniformes.items()), flush=True)

        for it in range(1, args.iterations + 1):
            if (time.time() - t0) / 60 >= args.minutes:
                print(f"Durée maximale atteinte ({args.minutes} min) : arrêt.", flush=True)
                break
            t_it = time.time()
            idx = rng.choice(len(data.assemblies), size=p["B"], replace=False)  # B assemblages, sans remise
            row = ppo_iteration(policy, opt, data, ev, idx, p, rc, gen)
            row.update(iter=it, r_deterministe="", duree_s=time.time() - t_it, minutes=(time.time() - t0) / 60)

            # Suivi : récompense du choix déterministe (le plus probable) sur N_SUIVI assemblages fixes
            if it == 1 or it % SUIVI_EVERY == 0:
                row["r_deterministe"] = greedy_rewards(policy, data, ev, suivi, rc)
                save_model(model_path, policy, hidden, features)
                niveaux = "/".join(f"{row[f'frac_{lv}']:.2f}" for lv in range(L))
                print(f"it {it:4d} | r lot {row['r_moy']:.3f} | r déterministe {row['r_deterministe']:.3f} | "
                      f"niveaux {niveaux} | entropie {row['entropie']:.3f} | {row['duree_s']:.1f} s/it | "
                      f"{row['minutes']:.1f} min", flush=True)
            append_csv(log, row)
        ev.save()  # écrit le cache des résolutions sur disque

    save_model(model_path, policy, hidden, features)
    print(f"Modèle écrit dans {model_path}", flush=True)


if __name__ == "__main__":
    main()
