"""Évaluation de la politique MLP sur le jeu de test, contre l'heuristique et les autres choix.

Pour chaque assemblage de test (graines "test" de config/nuit.json, de 3 à 6 plaques), toutes
les 3^n actions sont résolues une fois : ce sont les tables exhaustives de src/evaluate.py,
gardées en cache dans results/cache/. Chaque méthode est ensuite lue dans ces tables : même
récompense, mêmes assemblages, et l'optimum exact comme référence.

Méthodes comparées :
  mlp          politique MLP entraînée (src/train_mlp.py), niveau le plus probable de chaque plaque ;
  heuristique  règle écrite à la main (src/benchmark.py) ;
  tout_F, tout_G, tout_U : le même niveau pour toutes les plaques ;
  aleatoire    niveaux tirés au hasard (moyenne exacte sur les 3^n actions) ;
  optimum      meilleure action de chaque assemblage (recherche exhaustive).

Lancer depuis la racine du projet :
    uv run python src/evaluate_mlp.py [--processus 8]
Sortie : results/mlp/evaluation.csv, une ligne par méthode.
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
METHODS = ["mlp", "heuristique", "tout_F", "tout_G", "tout_U", "aleatoire", "optimum"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processus", type=int, default=8, help="processus pour calculer les tables")
    args = ap.parse_args()
    cfg = env.load_config()

    # Tables exhaustives du jeu de test (longues à calculer la première fois, puis lues dans le cache)
    tables = test_tables(cfg, args.processus)
    assemblies = [generate_assembly(tuple(cfg["n_range"]), t["seed"]) for t in tables]
    policy = load_mlp(OUT / "model.pt")

    # Niveaux choisis par chaque méthode, pour chaque assemblage de test
    levels = {
        "mlp": [choose_levels(policy, a) for a in assemblies],
        "heuristique": [heuristic(a) for a in assemblies],
        "tout_F": [[FINE] * len(a.plates) for a in assemblies],
        "tout_G": [[COARSE] * len(a.plates) for a in assemblies],
        "tout_U": [[ONE_NODE] * len(a.plates) for a in assemblies],
        "optimum": [all_actions(len(t["Mf"]))[int(np.argmax(rewards(t, cfg)))].tolist() for t in tables],
    }
    choices = {name: [action_index(lv) for lv in lvs] for name, lvs in levels.items()}
    choices["aleatoire"] = [None] * len(tables)  # None = moyenne sur toutes les actions

    results = {name: metrics(tables, choices[name], cfg) for name in METHODS}
    rows = []
    for name in METHODS:
        m = results[name]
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
        })
    write_csv(rows, OUT / "evaluation.csv")

    # Comparaison assemblage par assemblage : MLP contre heuristique
    r_mlp = np.array(results["mlp"]["r_par_assemblage"])
    r_heu = np.array(results["heuristique"]["r_par_assemblage"])
    gagne, egal = int(np.sum(r_mlp > r_heu + 1e-12)), int(np.sum(np.abs(r_mlp - r_heu) <= 1e-12))

    print(f"{len(tables)} assemblages de test")
    for row in rows:
        print(f"  {row['methode']:<12} r moyen {row['r_moyen']:8.4f} | écart à l'optimum {row['ecart_optimum']:.4f}")
    print(f"MLP meilleur que l'heuristique sur {gagne} assemblages, égal sur {egal}, "
          f"moins bon sur {len(tables) - gagne - egal}")
    print(f"Résultats écrits dans {OUT / 'evaluation.csv'}")


if __name__ == "__main__":
    main()
