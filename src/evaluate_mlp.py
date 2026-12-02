"""Évaluation des politiques MLP sur le jeu de test, contre l'heuristique et les autres choix.

Pour chaque assemblage de test (graines « test » de config/nuit.json, de 3 à 6 plaques), les
3^n choix de maillage possibles sont tous résolus une fois : ce sont les tables exhaustives
de src/evaluate.py, gardées en cache dans results/cache/. Chaque méthode est ensuite lue dans
ces tables : même récompense, mêmes assemblages, et l'optimum exact comme référence.

Méthodes comparées :
  mlp (<dossier>)  chaque politique MLP entraînée (src/train_mlp.py), niveau le plus probable par plaque ;
  heuristique      règle écrite à la main (src/benchmark.py) ;
  tout_F, tout_G, tout_U : le même niveau pour toutes les plaques (fin, grossier, un nœud) ;
  aleatoire        niveaux tirés au hasard (moyenne exacte sur les 3^n choix) ;
  optimum          meilleur choix de chaque assemblage (recherche exhaustive).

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
from mesh import COARSE as GROSSIER, FINE as FIN, ONE_NODE as UN_NOEUD

if __name__ != "__mp_main__":  # les processus de calcul (spawn) n'ont besoin ni de torch ni du réseau
    from benchmark import heuristic, write_csv
    from evaluate import metrics, test_tables
    from policy_mlp import choose_levels, load_mlp

OUT = Path(__file__).resolve().parents[1] / "results" / "mlp"  # dossier des sorties
BASES = ["heuristique", "tout_F", "tout_G", "tout_U", "aleatoire", "optimum"]  # méthodes de comparaison


def main():
    """Évalue chaque méthode sur les assemblages de test et écrit results/mlp/evaluation.csv.

    Étapes :
      1. lire (ou calculer, la première fois) les tables exhaustives du jeu de test ;
      2. noter le choix de maillage de chaque méthode, pour chaque assemblage ;
      3. lire dans les tables la récompense et les mesures de chaque choix (evaluate.metrics) ;
      4. écrire une ligne par méthode dans le CSV et un résumé dans le terminal.

    Colonnes du CSV (moyennes sur les assemblages de test) :
      methode                : nom de la méthode ;
      r_moyen                : récompense moyenne (toujours négative ; plus proche de 0 = mieux) ;
      ecart_optimum          : récompense de l'optimum moins celle de la méthode (0 = optimal) ;
      tps, err_K, seuil      : les 3 termes de la récompense (err_K en kelvins) ;
      depassements_manques   : part des plaques au-dessus de T_crit (en tout fin) que la méthode
                               voit en dessous ;
      fausses_alertes        : part des plaques sous T_crit (en tout fin) que la méthode voit
                               au-dessus ;
      justesse_verdict       : part des assemblages où le verdict « au moins une plaque dépasse
                               T_crit » est le même qu'en tout fin ;
      part_F, part_G, part_U : part des plaques mises en fin, grossier, un nœud ;
      mieux_que_heuristique, mieux_que_tout_G, moins_bien_que_tout_G (MLP seulement) :
                               nombre d'assemblages où le MLP fait mieux, ou moins bien.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", nargs="+", type=Path, default=sorted(OUT.glob("*/model.pt")),
                    help="modèles à évaluer (par défaut : tous ceux de results/mlp/)")
    ap.add_argument("--processus", type=int, default=8, help="processus pour calculer les tables")
    args = ap.parse_args()
    cfg = env.load_config()

    # Tables exhaustives du jeu de test (longues à calculer la première fois, puis lues dans le cache)
    tables = test_tables(cfg, args.processus)
    assemblies = [generate_assembly(tuple(cfg["n_range"]), t["seed"]) for t in tables]

    # Choix de maillage de chaque méthode, pour chaque assemblage de test
    levels = {f"mlp ({path.parent.name})": [choose_levels(load_mlp(path), a) for a in assemblies]
              for path in args.modeles}
    mlp_names = list(levels)
    levels.update({
        "heuristique": [heuristic(a) for a in assemblies],
        "tout_F": [[FIN] * len(a.plates) for a in assemblies],
        "tout_G": [[GROSSIER] * len(a.plates) for a in assemblies],
        "tout_U": [[UN_NOEUD] * len(a.plates) for a in assemblies],
        # meilleur choix de chaque table exhaustive
        "optimum": [all_actions(len(t["Mf"]))[int(np.argmax(rewards(t, cfg)))].tolist() for t in tables],
    })
    # Chaque choix devient un numéro de ligne dans sa table exhaustive
    choices = {name: [action_index(lv) for lv in lvs] for name, lvs in levels.items()}
    choices["aleatoire"] = [None] * len(tables)  # None = moyenne sur tous les choix

    # Mesures de chaque méthode, et récompenses par assemblage des deux références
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
                for c, v in (("F", FIN), ("G", GROSSIER), ("U", UN_NOEUD))}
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

    # Résumé dans le terminal
    print(f"{len(tables)} assemblages de test")
    for row in rows:
        extra = (f" | mieux que tout_G sur {row['mieux_que_tout_G']}, moins bien sur {row['moins_bien_que_tout_G']}"
                 if row["methode"] in mlp_names else "")
        print(f"  {row['methode']:<36} r moyen {row['r_moyen']:8.4f} | écart à l'optimum "
              f"{row['ecart_optimum']:.4f}{extra}")
    print(f"Résultats écrits dans {OUT / 'evaluation.csv'}")


if __name__ == "__main__":
    main()
