"""Test de généralisation : les politiques MLP sur des assemblages plus grands qu'à l'entraînement.

L'entraînement ne voit que des assemblages de 3 à 6 plaques. Ici, on tire 50 assemblages de 7 à
8 plaques (graines 700000 à 700049, utilisées nulle part ailleurs) et on compare la récompense
de chaque méthode. Avec 8 plaques, il y a 3^8 = 6561 choix possibles : trop pour la recherche
exhaustive, donc pas d'optimum ici, seulement la comparaison entre méthodes.

Lancer depuis la racine du projet (par défaut : tous les modèles de results/mlp/*/model.pt) :
    uv run python src/generalisation_mlp.py [--modeles ...] [--processus 8]
Sortie : results/mlp/generalisation.csv, une ligne par méthode.
"""

import parallel  # noqa: F401  (un seul fil BLAS par processus : à importer avant numpy)

import argparse
from pathlib import Path

import numpy as np

import env
from generator import generate_assembly
from mesh import COARSE as GROSSIER, FINE as FIN, ONE_NODE as UN_NOEUD

if __name__ != "__mp_main__":  # les processus de calcul (spawn) n'ont besoin ni de torch ni du réseau
    from benchmark import heuristic, write_csv
    from policy_mlp import choose_levels, load_mlp

OUT = Path(__file__).resolve().parents[1] / "results" / "mlp"  # dossier des sorties
N_RANGE = (7, 8)               # plus de plaques qu'à l'entraînement (3 à 6)
SEEDS = range(700000, 700050)  # graines jamais utilisées ailleurs


def main():
    """Compare les méthodes sur les 50 grands assemblages et écrit results/mlp/generalisation.csv.

    Étapes :
      1. tirer les assemblages et noter le choix de maillage de chaque méthode ;
      2. pour chaque assemblage, résoudre tous les choix distincts (en parallèle) ;
      3. calculer la récompense et les dépassements manqués de chaque méthode ;
      4. écrire une ligne par méthode dans le CSV et un résumé dans le terminal.

    Méthodes : chaque modèle MLP, l'heuristique, tout_G, tout_U et tout_F. Tout fin sert
    aussi de référence pour savoir quelles plaques dépassent vraiment T_crit.

    Colonnes du CSV : même sens que dans src/evaluate_mlp.py
      methode, r_moyen, depassements_manques, part_F, part_G, part_U et, pour les MLP,
      mieux_que_heuristique, mieux_que_tout_G, moins_bien_que_tout_G (sur 50 assemblages).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", nargs="+", type=Path, default=sorted(OUT.glob("*/model.pt")),
                    help="modèles à évaluer (par défaut : tous ceux de results/mlp/)")
    ap.add_argument("--processus", type=int, default=8, help="processus pour les résolutions")
    args = ap.parse_args()
    cfg = env.load_config()
    assemblies = [generate_assembly(N_RANGE, s) for s in SEEDS]

    # Choix de maillage de chaque méthode, pour chaque assemblage
    levels = {f"mlp ({path.parent.name})": [choose_levels(load_mlp(path), a) for a in assemblies]
              for path in args.modeles}
    mlp_names = list(levels)
    levels.update({
        "heuristique": [heuristic(a) for a in assemblies],
        "tout_G": [[GROSSIER] * len(a.plates) for a in assemblies],
        "tout_U": [[UN_NOEUD] * len(a.plates) for a in assemblies],
        "tout_F": [[FIN] * len(a.plates) for a in assemblies],
    })

    # Une tâche par assemblage : (assemblage, ses choix distincts, None). Une seule référence
    # fine par assemblage ; None = calculée en mémoire, sans cache sur disque.
    tasks = [(a, sorted({tuple(lvs[k]) for lvs in levels.values()}), None) for k, a in enumerate(assemblies)]
    with parallel.make_pool(args.processus) as pool:
        solved = pool.map(env.components_task, tasks, chunksize=1)
    # tables[k][choix] = (tps, err, seuil, Mg) pour l'assemblage k ; Mg = température max de chaque plaque
    tables = [dict(zip(acts, res)) for (_, acts, _), res in zip(tasks, solved)]

    def reward(k, lv):
        """Récompense du choix lv (un niveau par plaque) sur l'assemblage k, lue dans tables."""
        tps, err, seuil, _ = tables[k][tuple(lv)]
        return env.combine(tps, err, seuil, cfg)

    r = {name: np.array([reward(k, lv) for k, lv in enumerate(lvs)]) for name, lvs in levels.items()}
    rows = []
    for name, lvs in levels.items():
        # Dépassements manqués : plaques au-dessus de T_crit en tout fin, mais pas avec la méthode
        manques = depassements = 0
        for k, (a, lv) in enumerate(zip(assemblies, lvs)):
            Mf = np.array(tables[k][tuple([FIN] * len(a.plates))][3])  # températures max en tout fin
            Mg = np.array(tables[k][tuple(lv)][3])                     # températures max avec la méthode
            depassements += int(np.sum(Mf > a.T_crit))
            manques += int(np.sum((Mf > a.T_crit) & (Mg <= a.T_crit)))
        lv_all = np.concatenate(lvs)  # niveaux de toutes les plaques, tous assemblages confondus
        is_mlp = name in mlp_names
        rows.append({
            "methode": name,
            "r_moyen": float(r[name].mean()),
            "depassements_manques": manques / depassements if depassements else 0.0,
            "part_F": float(np.mean(lv_all == FIN)),
            "part_G": float(np.mean(lv_all == GROSSIER)),
            "part_U": float(np.mean(lv_all == UN_NOEUD)),
            # Comparaison assemblage par assemblage (seulement pour les MLP)
            "mieux_que_heuristique": int(np.sum(r[name] > r["heuristique"] + 1e-12)) if is_mlp else "",
            "mieux_que_tout_G": int(np.sum(r[name] > r["tout_G"] + 1e-12)) if is_mlp else "",
            "moins_bien_que_tout_G": int(np.sum(r[name] < r["tout_G"] - 1e-12)) if is_mlp else "",
        })
    write_csv(rows, OUT / "generalisation.csv")

    # Résumé dans le terminal
    print(f"{len(assemblies)} assemblages de {N_RANGE[0]} à {N_RANGE[1]} plaques (jamais vus à l'entraînement)")
    for row in rows:
        extra = (f" | mieux que tout_G sur {row['mieux_que_tout_G']}, moins bien sur {row['moins_bien_que_tout_G']}"
                 if row["methode"] in mlp_names else "")
        print(f"  {row['methode']:<36} r moyen {row['r_moyen']:8.4f} | dépassements manqués "
              f"{row['depassements_manques']:.1%}{extra}")
    print(f"Résultats écrits dans {OUT / 'generalisation.csv'}")


if __name__ == "__main__":
    main()
