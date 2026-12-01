"""Entraînement de la politique MLP par plaque (src/policy_mlp.py) avec le PPO de Fares.

On réutilise tel quel ce que Fares a écrit pour son GNN : même récompense (config/nuit.json),
mêmes assemblages d'entraînement, mêmes réglages PPO, même itération (train.ppo_iteration).
Seul le réseau change, ce qui rend la comparaison GNN / MLP équitable.

Une itération : B assemblages tirés au hasard, G actions tirées par assemblage avec la politique
courante, récompenses (résolutions en parallèle, gardées en cache), puis mise à jour PPO.

Lancer depuis la racine du projet :
    uv run python src/train_mlp.py [--graine 0] [--sans-voisinage] [--iterations 400] [--processus 8]
Sorties dans results/mlp/graine_<g>/ (ou results/mlp/sans_voisinage_graine_<g>/) :
model.pt (poids du réseau) et train_log.csv (une ligne par itération).
"""

import parallel  # noqa: F401  (un seul fil BLAS par processus : à importer avant numpy)

import argparse
import time
from pathlib import Path

import numpy as np

import env

if __name__ != "__mp_main__":  # les processus de calcul (spawn) n'ont besoin ni de torch ni du réseau
    import torch

    from graph import FEATURES
    from policy_mlp import ALL_FEATURES, MLPPolicy, build_features
    from train import Data, Rewards, append_csv, greedy, mean_reward, ppo_iteration, save

RESULTS = Path(__file__).resolve().parents[1] / "results" / "mlp"
COLUMNS = ["iter", "r_moy", "r_deterministe", "tps", "err", "seuil", "entropie",
           "frac_F", "frac_G", "frac_U", "nouvelles_resolutions", "duree_s", "minutes"]
N_SUIVI = 50      # assemblages d'entraînement sur lesquels on suit la politique déterministe
SUIVI_EVERY = 25  # itérations entre deux mesures (et deux sauvegardes du modèle)


def mlp_data(cfg: dict, voisinage: bool):
    """Jeu d'entraînement de Fares (mêmes graines), avec les caractéristiques du MLP à la place de X.

    On garde l'objet train.Data pour réutiliser son découpage en lots (Data.batch) ; on remplace
    seulement X et ses statistiques de standardisation.
    """
    data = Data(cfg)
    feats = [build_features(a, voisinage)[1] for a in data.assemblies]
    data.X = [torch.tensor(X, dtype=torch.float32) for X in feats]
    X_all = np.vstack(feats)
    data.x_mean, data.x_std = X_all.mean(0), X_all.std(0)
    return data


def save_model(path: Path, policy, hidden: int, features: list[str]) -> None:
    """Enregistre les poids et ce qu'il faut pour reconstruire le réseau (policy_mlp.load_mlp)."""
    save(path, {"state_dict": policy.state_dict(), "in_dim": len(features), "hidden": hidden,
                "voisinage": policy.voisinage, "features": features})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, default=0, help="graine du réseau et des tirages")
    ap.add_argument("--sans-voisinage", action="store_true",
                    help="retirer les 4 caractéristiques de voisinage (test d'ablation)")
    ap.add_argument("--iterations", type=int, default=400, help="nombre maximal d'itérations PPO")
    ap.add_argument("--minutes", type=float, default=60.0, help="durée maximale de l'entraînement")
    ap.add_argument("--processus", type=int, default=8, help="processus pour les résolutions")
    args = ap.parse_args()
    torch.set_num_threads(1)

    # Un dossier par lancement, pour ne pas écraser les autres graines
    voisinage = not args.sans_voisinage
    out = RESULTS / f"{'' if voisinage else 'sans_voisinage_'}graine_{args.graine}"
    out.mkdir(parents=True, exist_ok=True)
    model_path, log = out / "model.pt", out / "train_log.csv"
    log.unlink(missing_ok=True)  # un nouveau lancement repart d'un journal vide

    cfg = env.load_config()
    p = dict(cfg["ppo"])                 # mêmes réglages PPO que le GNN (B, G, epochs, lr, entropie...)
    hidden = cfg["politique"]["cachee"]  # même largeur de couche cachée que le GNN
    features = ALL_FEATURES if voisinage else FEATURES
    data = mlp_data(cfg, voisinage)

    torch.manual_seed(args.graine)
    policy = MLPPolicy(len(features), hidden, voisinage)
    policy.set_normalization(data.x_mean, data.x_std)
    opt = torch.optim.Adam(policy.parameters(), lr=p["lr"])
    gen = torch.Generator().manual_seed(1000 + args.graine)  # tirages des actions
    rng = np.random.default_rng(2000 + args.graine)          # tirage des assemblages de chaque lot

    print(f"{out.name} : {len(data.assemblies)} assemblages d'entraînement, {len(features)} caractéristiques "
          f"par plaque, {sum(t.numel() for t in policy.parameters())} paramètres", flush=True)
    t0 = time.time()
    with parallel.make_pool(args.processus) as pool:
        rewards = Rewards(pool, cfg)
        for it in range(1, args.iterations + 1):
            if (time.time() - t0) / 60 >= args.minutes:
                print(f"Durée maximale atteinte ({args.minutes} min) : arrêt.", flush=True)
                break
            t_it = time.time()
            idx = rng.choice(len(data.A), size=p["B"], replace=False)
            row = ppo_iteration(policy, opt, data, rewards, idx, p, gen)
            row.update(iter=it, r_deterministe="", duree_s=time.time() - t_it, minutes=(time.time() - t0) / 60)

            # Suivi : récompense de la politique déterministe (argmax) sur N_SUIVI assemblages fixes
            if it == 1 or it % SUIVI_EVERY == 0:
                acts, _ = greedy(policy, data, range(N_SUIVI))
                row["r_deterministe"] = mean_reward(rewards, data, range(N_SUIVI), acts)
                save_model(model_path, policy, hidden, features)
                print(f"it {it:4d} | r lot {row['r_moy']:.3f} | r déterministe {row['r_deterministe']:.3f} | "
                      f"F/G/U {row['frac_F']:.2f}/{row['frac_G']:.2f}/{row['frac_U']:.2f} | "
                      f"entropie {row['entropie']:.3f} | {row['duree_s']:.1f} s/it | {row['minutes']:.1f} min",
                      flush=True)
            append_csv(log, COLUMNS, row)

    save_model(model_path, policy, hidden, features)
    print(f"Modèle écrit dans {model_path}", flush=True)


if __name__ == "__main__":
    main()
