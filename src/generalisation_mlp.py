"""Test de généralisation v3 : les politiques MLP sur des assemblages plus grands qu'à l'entraînement.

L'entraînement ne voit que des assemblages de 10 à 12 plaques. Ici, on tire 50 assemblages de 13
à 15 plaques (graines 800000 à 800049, utilisées nulle part ailleurs), avec le même générateur
pour le reste (composants, écoulement, matériaux), et on compare la récompense de chaque méthode.
Pas d'oracle ici : seulement la comparaison entre méthodes.

Les réglages des bases de comparaison (meilleur uniforme, H1, H2) sont ceux choisis par
src/evaluate_mlp.py sur les assemblages de calibration : lancer evaluate_mlp.py d'abord.

Lancer depuis la racine du projet (par défaut : tous les modèles de results/v3/mlp/*/model.pt) :
    uv run python src/generalisation_mlp.py [--modeles ...] [--processus 12]
Sortie : results/v3/mlp/generalisation.csv, une ligne par méthode (mêmes colonnes que
evaluation.csv, sans écart à l'oracle).
"""

import parallel  # noqa: F401  (un seul fil BLAS par processus : à importer avant numpy)

import argparse
import json
from pathlib import Path

from config import load_config, with_n_range
from generator import generate_assembly

if __name__ != "__mp_main__":  # les processus de calcul (spawn) n'ont besoin ni de torch ni du réseau
    from benchmark import write_csv
    from evaluate_mlp import NAMES, OUT, h2_inputs, method_actions, metrics, result_rows
    from oracle import Evaluator

N_RANGE = (13, 15)             # plus de plaques qu'à l'entraînement (10 à 12)
SEEDS = range(800000, 800050)  # graines jamais utilisées ailleurs


def main():
    """Compare les méthodes sur les 50 grands assemblages et écrit results/v3/mlp/generalisation.csv.

    Étapes :
      1. lire les réglages de calibration écrits par evaluate_mlp.py ;
      2. tirer les assemblages et noter le choix de maillage de chaque méthode ;
      3. résoudre tous ces choix (en parallèle, avec un cache) ;
      4. écrire une ligne par méthode dans le CSV et un résumé dans le terminal.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", nargs="+", type=Path, default=sorted(OUT.glob("*/model.pt")),
                    help="modèles à évaluer (par défaut : tous ceux de results/v3/mlp/)")
    ap.add_argument("--processus", type=int, default=12, help="processus pour les résolutions")
    args = ap.parse_args()
    reglages_path = OUT / "reglages_calibration.json"
    if not reglages_path.exists():
        raise SystemExit(f"{reglages_path} manque : lancer d'abord src/evaluate_mlp.py")
    reglages = json.loads(reglages_path.read_text(encoding="utf-8"))

    # Même configuration, sauf le nombre de plaques (les caches vont dans un autre dossier)
    cfg = with_n_range(load_config(), N_RANGE)
    rc = cfg["recompense"]
    assemblies = [generate_assembly(s, cfg["generateur"]) for s in SEEDS]

    with parallel.make_pool(args.processus) as pool:
        ev = Evaluator(cfg, pool)  # résolutions en parallèle, gardées en cache
        keys = ev.add(assemblies)
        methods = method_actions(args.modeles, assemblies, reglages, h2_inputs(pool, assemblies, cfg))
        ev.ensure((k, a) for acts in methods.values() for k, choix in zip(keys, acts) for a in choix)
        ev.save()

    results = {name: metrics(ev, keys, acts, rc) for name, acts in methods.items()}
    mlp_names = [m for m in methods if m.startswith("mlp")]
    reference = f"tout {NAMES[reglages['meilleur_uniforme']]}"
    rows = result_rows(results, mlp_names, reference)
    for row in rows:
        del row["ecart_oracle"]  # pas d'oracle ici
    write_csv(rows, OUT / "generalisation.csv")

    print(f"{len(assemblies)} assemblages de {N_RANGE[0]} à {N_RANGE[1]} plaques (jamais vus à l'entraînement)")
    for row in rows:
        extra = (f" | mieux que {reference} sur {row['mieux_que_meilleur_uniforme']}, "
                 f"moins bien sur {row['moins_bien_que_meilleur_uniforme']}" if row["methode"] in mlp_names else "")
        print(f"  {row['methode']:<34} r moyen {row['r_moyen']:8.4f} | dépassements manqués "
              f"{row['depassements_manques']:.1%}{extra}")
    print(f"Résultats écrits dans {OUT / 'generalisation.csv'}")


if __name__ == "__main__":
    main()
