"""Évaluation des politiques MLP sur le jeu de test, contre l'heuristique et les autres choix.

Pour chaque assemblage de test (graines "test" de config/nuit.json, de 3 à 6 plaques), toutes
les 3^n actions sont résolues une fois : ce sont les tables exhaustives de src/evaluate.py,
gardées en cache dans results/cache/. Chaque méthode est ensuite lue dans ces tables : même
récompense, mêmes assemblages, et l'optimum exact comme référence.

Méthodes comparées :
  mlp (<dossier>)  chaque politique MLP entraînée (src/train_mlp.py), niveau le plus probable par plaque ;
  heuristique      règle écrite à la main (src/benchmark.py) ;
  tout_F, tout_G, tout_U : le même niveau pour toutes les plaques ;
  aleatoire        niveaux tirés au hasard (moyenne exacte sur les 3^n actions) ;
  optimum          meilleure action de chaque assemblage (recherche exhaustive).

Lancer depuis la racine du projet (par défaut : tous les modèles de results/mlp/*/model.pt) :
    uv run python src/evaluate_mlp.py [--modeles results/mlp/graine_0/model.pt ...] [--processus 8]
Sortie : results/mlp/evaluation.csv, une ligne par méthode (une par modèle MLP).
"""

import parallel  # noqa: F401  (un seul fil BLAS par processus : à importer avant numpy)

import argparse
from pathlib import Path

import numpy as np

import env
from exhaustive import action_index, all_actions, rewards
from generator import generate_assembly
from mesh import COARSE, FINE, ONE_NODE

if __name__ != "__mp_main__":  # les processus de calcul (spawn) n'ont besoin ni de torch ni du réseau
    from benchmark import heuristic, write_csv
    from evaluate import metrics, test_tables
    from policy_mlp import choose_levels, load_mlp

OUT = Path(__file__).resolve().parents[1] / "results" / "mlp"
BASES = ["heuristique", "tout_F", "tout_G", "tout_U", "aleatoire", "optimum"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", nargs="+", type=Path, default=sorted(OUT.glob("*/model.pt")),
                    help="modèles à évaluer (par défaut : tous ceux de results/mlp/)")
    ap.add_argument("--processus", type=int, default=8, help="processus pour calculer les tables")
    args = ap.parse_args()
    cfg = env.load_config()

    # Tables exhaustives du jeu de test (longues à calculer la première fois, puis lues dans le cache)
    tables = test_tables(cfg, args.processus)
    assemblies = [generate_assembly(tuple(cfg["n_range"]), t["seed"]) for t in tables]

    # Niveaux choisis par chaque méthode, pour chaque assemblage de test
    levels = {f"mlp ({path.parent.name})": [choose_levels(load_mlp(path), a) for a in assemblies]
              for path in args.modeles}
    mlp_names = list(levels)
    levels.update({
        "heuristique": [heuristic(a) for a in assemblies],
        "tout_F": [[FINE] * len(a.plates) for a in assemblies],
        "tout_G": [[COARSE] * len(a.plates) for a in assemblies],
        "tout_U": [[ONE_NODE] * len(a.plates) for a in assemblies],
        "optimum": [all_actions(len(t["Mf"]))[int(np.argmax(rewards(t, cfg)))].tolist() for t in tables],
    })
    choices = {name: [action_index(lv) for lv in lvs] for name, lvs in levels.items()}
    choices["aleatoire"] = [None] * len(tables)  # None = moyenne sur toutes les actions

    methods = mlp_names + BASES
    results = {name: metrics(tables, choices[name], cfg) for name in methods}
    r_heu = np.array(results["heuristique"]["r_par_assemblage"])
    r_g = np.array(results["tout_G"]["r_par_assemblage"])

    rows = []
    for name in methods:
        m = results[name]
        r = np.array(m["r_par_assemblage"])
        # Part de chaque niveau dans les choix (1/3 chacun en moyenne pour l'aléatoire)
        lv = np.concatenate(levels[name]) if name in levels else None
        part = {c: float(np.mean(lv == v)) if lv is not None else 1 / 3
                for c, v in (("F", FINE), ("G", COARSE), ("U", ONE_NODE))}
        rows.append({
            "methode": name,
            "r_moyen": m["r"],
            "ecart_optimum": m["ecart_optimum"],
            "tps": m["tps"],
            "err_K": m["err"],
            "seuil": m["seuil"],
            "depassements_manques": m["taux_depassements_manques"],
            "fausses_alertes": m["taux_fausses_alertes"],
            "justesse_verdict": m["justesse_verdict"],
            "part_F": part["F"],
            "part_G": part["G"],
            "part_U": part["U"],
            # Comparaison assemblage par assemblage (seulement pour les MLP)
            "mieux_que_heuristique": int(np.sum(r > r_heu + 1e-12)) if name in mlp_names else "",
            "mieux_que_tout_G": int(np.sum(r > r_g + 1e-12)) if name in mlp_names else "",
            "moins_bien_que_tout_G": int(np.sum(r < r_g - 1e-12)) if name in mlp_names else "",
        })
    write_csv(rows, OUT / "evaluation.csv")

    print(f"{len(tables)} assemblages de test")
    for row in rows:
        extra = (f" | mieux que tout_G sur {row['mieux_que_tout_G']}, moins bien sur {row['moins_bien_que_tout_G']}"
                 if row["methode"] in mlp_names else "")
        print(f"  {row['methode']:<36} r moyen {row['r_moyen']:8.4f} | écart à l'optimum "
              f"{row['ecart_optimum']:.4f}{extra}")
    print(f"Résultats écrits dans {OUT / 'evaluation.csv'}")


if __name__ == "__main__":
    main()
