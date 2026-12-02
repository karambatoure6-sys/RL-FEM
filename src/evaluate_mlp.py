"""Évaluation des politiques MLP sur le jeu de test v3, contre les bases de comparaison.

Avec 10 à 12 plaques et 5 niveaux, il y a jusqu'à 5^12 = 244 millions de choix par assemblage :
plus de recherche exhaustive. On compare donc le MLP aux bases de comparaison de Fares
(src/baselines.py), toutes sans solution fine, et, en option, à son oracle (src/oracle.py).

Étapes :
  1. calibration, sur des assemblages de calibration (jamais sur le test) : on choisit le
     meilleur niveau uniforme et les meilleurs réglages des règles H1 et H2 ;
  2. test (graines « test » de config/v3.json, 100 assemblages) : chaque méthode choisit un
     niveau par plaque, on résout, et on mesure la récompense et les erreurs.

Méthodes comparées :
  mlp (<dossier>)   chaque politique MLP entraînée (src/train_mlp.py), niveau le plus probable ;
  tout <taille>     le même niveau pour toutes les plaques (5 méthodes) ;
  heuristique       ta règle écrite à la main (src/benchmark.py) ;
  H1 (a, b, c)      règle de Fares : a sur les plaques à composant, b sur leurs voisines, c ailleurs ;
  H2 (...)          règle de Fares à partir d'une résolution « tout un nœud » (une résolution en
                    plus, non comptée dans la récompense) ;
  aleatoire         niveaux tirés au hasard (N_ALEATOIRE tirages par assemblage) ;
  oracle            meilleur choix trouvé par descente plaque par plaque (option --oracle K, sur
                    les K premiers assemblages de test ; ses mesures portent sur ces K seulement).
                    Il utilise la solution fine : c'est une référence, pas une méthode utilisable
                    en pratique.

Toutes les résolutions passent par oracle.Evaluator : calculées en parallèle et gardées en cache
sur disque (results/cache/v3_<empreinte>/termes/), donc un second lancement est rapide.

Lancer depuis la racine du projet (par défaut : tous les modèles de results/v3/mlp/*/model.pt) :
    uv run python src/evaluate_mlp.py [--modeles ...] [--oracle 20] [--n-calibration 50] [--processus 12]
Sorties : results/v3/mlp/evaluation.csv (une ligne par méthode) et
          results/v3/mlp/reglages_calibration.json (réglages choisis à l'étape 1).
"""

import parallel  # noqa: F401  (un seul fil BLAS par processus : à importer avant numpy)

import argparse
import json
from pathlib import Path

import numpy as np

from config import load_config, results_dir
from generator import generate_assembly
from mesh import level_names, level_sizes

if __name__ != "__mp_main__":  # les processus de calcul (spawn) n'ont besoin ni de torch ni du réseau
    import baselines
    from benchmark import heuristic, write_csv
    from oracle import Evaluator, run_oracle
    from policy_mlp import choose_levels, load_mlp

OUT = results_dir(load_config()) / "mlp"  # dossier des sorties (results/v3/mlp)
L = len(level_sizes())                    # nombre de niveaux de maillage
NAMES = level_names(level_sizes())        # « 1 mm », « 2 mm »... « un nœud »
N_ALEATOIRE = 16                          # tirages de la méthode aléatoire par assemblage


def best_setting(ev, keys, candidates: dict, rc: dict):
    """Choisit le réglage qui donne la meilleure récompense moyenne sur des assemblages.

    Paramètres
    ----------
    ev         : l'Evaluator (récompenses en cache, résolutions en parallèle).
    keys       : clés des assemblages (ev.add).
    candidates : {réglage: [choix de maillage de chaque assemblage, dans l'ordre de keys]}.
    rc         : section "recompense" de la configuration.

    Renvoie
    -------
    (réglage, r moyen) du meilleur réglage.
    """
    ev.ensure((k, a) for acts in candidates.values() for k, a in zip(keys, acts))
    scores = {s: float(np.mean([ev.rewards(k, [a], rc)[0] for k, a in zip(keys, acts)]))
              for s, acts in candidates.items()}
    best = max(scores, key=scores.get)
    return best, scores[best]


def h2_inputs(pool, assemblies, cfg: dict) -> list[np.ndarray]:
    """Estimations T̂ de chaque composant par une résolution « tout un nœud » (règle H2 de Fares).

    Paramètres
    ----------
    pool       : processus de calcul.
    assemblies : les assemblages.
    cfg        : configuration.

    Renvoie
    -------
    Une liste, un tableau (m,) par assemblage : température estimée de chaque composant [°C].
    """
    return [T for T, _ in pool.map(baselines.h2_estimates_task, [(a, cfg) for a in assemblies], chunksize=1)]


def calibrate(ev, pool, assemblies, cfg: dict) -> dict:
    """Étape 1 : choisit le meilleur uniforme et les meilleurs réglages de H1 et H2.

    Tout se fait sur les assemblages de calibration, jamais sur le test, pour ne pas
    avantager les règles écrites à la main. Seuils de densité de H2 : quartiles 25, 50 et
    75 % des densités de puissance des plaques porteuses (comme dans le plan de Fares).

    Paramètres
    ----------
    ev         : l'Evaluator.
    pool       : processus de calcul (pour les résolutions « tout un nœud » de H2).
    assemblies : assemblages de calibration.
    cfg        : configuration.

    Renvoie
    -------
    Un dictionnaire : meilleur_uniforme (niveau), h1 (a, b, c), h2 (t_m, t_d, l_chaud, l_froid),
    seuils_densite_h2, et la récompense moyenne de chacun sur la calibration.
    """
    rc = cfg["recompense"]
    keys = ev.add(assemblies)

    # Meilleur niveau uniforme
    uni, r_uni = best_setting(ev, keys, {lv: [baselines.uniform_action(a, lv) for a in assemblies]
                                         for lv in range(L)}, rc)
    print(f"  calibration : meilleur uniforme = {NAMES[uni]} (r = {r_uni:.4f})", flush=True)

    # H1 : L^3 réglages (a, b, c)
    h1, r_h1 = best_setting(ev, keys, {s: [baselines.h1_action(a, *s) for a in assemblies]
                                       for s in baselines.h1_grid(L)}, rc)
    print(f"  calibration : meilleur H1 = {h1} (r = {r_h1:.4f})", flush=True)

    # H2 : une résolution grossière par assemblage, puis jusqu'à 200 réglages
    T_hats = h2_inputs(pool, assemblies, cfg)
    densites = np.concatenate([baselines.plate_scores(a, T)[1][a.plate_powers() > 0]
                               for a, T in zip(assemblies, T_hats)])
    seuils = [float(t) for t in np.percentile(densites, [25, 50, 75])]
    h2, r_h2 = best_setting(ev, keys, {s: [baselines.h2_action(a, T, *s) for a, T in zip(assemblies, T_hats)]
                                       for s in baselines.h2_grid(L, seuils)}, rc)
    print(f"  calibration : meilleur H2 = {h2} (r = {r_h2:.4f})", flush=True)

    return {"n_assemblages": len(assemblies), "meilleur_uniforme": uni, "r_meilleur_uniforme": r_uni,
            "h1": list(h1), "r_h1": r_h1, "h2": list(h2), "r_h2": r_h2, "seuils_densite_h2": seuils}


def method_actions(models, assemblies, reglages: dict, h2_T) -> dict:
    """Choix de maillage de chaque méthode (sauf l'oracle), pour chaque assemblage.

    Paramètres
    ----------
    models     : chemins des modèles MLP (model.pt).
    assemblies : les assemblages.
    reglages   : réglages de calibration (voir `calibrate`).
    h2_T       : estimations T̂ de H2 pour ces assemblages (voir `h2_inputs`).

    Renvoie
    -------
    {nom de méthode: [liste de choix de maillage de chaque assemblage]}. Chaque méthode a un
    seul choix par assemblage, sauf « aleatoire » qui en a N_ALEATOIRE.
    """
    methods = {f"mlp ({path.parent.name})": [[choose_levels(load_mlp(path), a)] for a in assemblies]
               for path in models}
    for lv in range(L):
        methods[f"tout {NAMES[lv]}"] = [[baselines.uniform_action(a, lv)] for a in assemblies]
    methods["heuristique"] = [[heuristic(a)] for a in assemblies]
    h1, h2 = tuple(reglages["h1"]), tuple(reglages["h2"])
    methods[f"H1 {h1}"] = [[baselines.h1_action(a, *h1)] for a in assemblies]
    methods[f"H2 {h2}"] = [[baselines.h2_action(a, T, *h2)] for a, T in zip(assemblies, h2_T)]
    methods["aleatoire"] = [baselines.random_actions(a, L, N_ALEATOIRE) for a in assemblies]
    return methods


def metrics(ev, keys, actions, rc: dict) -> dict:
    """Mesures d'une méthode, en moyenne sur les assemblages.

    Pour un assemblage avec plusieurs choix (aléatoire), on prend la moyenne sur ses choix.
    Un composant « dépasse » quand sa température max M_j dépasse son T_crit,j ; la
    référence est la solution fine (tout au niveau 0).

    Paramètres
    ----------
    ev      : l'Evaluator (les choix doivent déjà être calculés, voir ev.ensure).
    keys    : clés des assemblages.
    actions : pour chaque assemblage, la liste de ses choix de maillage.
    rc      : section "recompense" de la configuration.

    Renvoie
    -------
    Un dictionnaire : r, tps, err (relative), err_K, seuil, taux de dépassements manqués,
    taux de fausses alertes, justesse du verdict, part de chaque niveau et r par assemblage.
    """
    r, tps, err, err_K, seuil, verdict = [], [], [], [], [], []
    manques = depassements = alertes = surs = 0.0
    counts = np.zeros(L)
    for k, acts in zip(keys, actions):
        d, info = ev.details(k, acts, rc), ev.info[k]
        r.append(d["r"].mean())
        tps.append(d["tps"].mean())
        err.append(d["err"].mean())
        err_K.append(d["err_K"].mean())
        seuil.append(d["seuil"].mean())
        hot_f = info.Mf > info.T_crit   # (m,) composants qui dépassent vraiment
        hot_g = d["Mg"] > info.T_crit   # (choix, m) composants qui dépassent selon la méthode
        manques += (hot_f & ~hot_g).sum(1).mean()
        alertes += (~hot_f & hot_g).sum(1).mean()
        depassements += hot_f.sum()
        surs += (~hot_f).sum()
        verdict.append(np.mean(hot_g.any(1) == hot_f.any()))  # « au moins un composant dépasse »
        counts += np.bincount(np.concatenate(acts), minlength=L)
    return {"r": float(np.mean(r)), "tps": float(np.mean(tps)), "err": float(np.mean(err)),
            "err_K": float(np.mean(err_K)), "seuil": float(np.mean(seuil)),
            "depassements_manques": float(manques / depassements) if depassements else 0.0,
            "fausses_alertes": float(alertes / surs) if surs else 0.0,
            "justesse_verdict": float(np.mean(verdict)), "parts": counts / counts.sum(),
            "r_par_assemblage": np.array(r)}


def result_rows(results: dict, mlp_names: list[str], reference: str, oracle_r=None) -> list[dict]:
    """Met les mesures de chaque méthode sous forme de lignes de CSV.

    Colonnes :
      methode                 : nom de la méthode ;
      r_moyen                 : récompense moyenne (toujours négative ; plus proche de 0 = mieux) ;
      tps, err_relative, err_K, seuil : termes de la récompense (Err relatif et en kelvins) ;
      depassements_manques    : part des composants au-dessus de T_crit (solution fine) que la
                                méthode voit en dessous ;
      fausses_alertes         : part des composants sous T_crit que la méthode voit au-dessus ;
      justesse_verdict        : part des assemblages où le verdict « au moins un composant
                                dépasse T_crit » est le même qu'avec la solution fine ;
      part_<taille>           : part des plaques mises à chaque niveau ;
      ecart_oracle            : r(oracle) - r(méthode), sur les assemblages où l'oracle est calculé ;
      mieux_que_<référence>, moins_bien_que_<référence>, mieux_que_heuristique (MLP seulement) :
                                nombre d'assemblages où le MLP fait mieux, ou moins bien.

    Paramètres
    ----------
    results   : {méthode: résultat de `metrics`}.
    mlp_names : noms des méthodes MLP.
    reference : nom de la méthode de référence pour les comparaisons (le meilleur uniforme).
    oracle_r  : r de l'oracle sur ses assemblages (les premiers du test), ou None.

    Renvoie
    -------
    rows : une ligne (dict) par méthode, prête pour benchmark.write_csv.
    """
    r_ref = results[reference]["r_par_assemblage"]
    r_heu = results["heuristique"]["r_par_assemblage"]
    rows = []
    for name, m in results.items():
        r = m["r_par_assemblage"]
        is_mlp = name in mlp_names
        rows.append({
            "methode": name,
            "r_moyen": m["r"],
            "tps": m["tps"],
            "err_relative": m["err"],
            "err_K": m["err_K"],
            "seuil": m["seuil"],
            "depassements_manques": m["depassements_manques"],
            "fausses_alertes": m["fausses_alertes"],
            "justesse_verdict": m["justesse_verdict"],
            **{f"part_{NAMES[lv].replace(' ', '_')}": float(m["parts"][lv]) for lv in range(L)},
            "ecart_oracle": float(np.mean(oracle_r - r[:len(oracle_r)])) if oracle_r is not None else "",
            # Comparaison assemblage par assemblage (seulement pour les MLP)
            "mieux_que_meilleur_uniforme": int(np.sum(r > r_ref + 1e-12)) if is_mlp else "",
            "moins_bien_que_meilleur_uniforme": int(np.sum(r < r_ref - 1e-12)) if is_mlp else "",
            "mieux_que_heuristique": int(np.sum(r > r_heu + 1e-12)) if is_mlp else "",
        })
    return rows


def main():
    """Calibre les bases de comparaison, évalue chaque méthode sur le test, écrit les résultats.

    Le résumé affiché donne, pour chaque méthode, la récompense moyenne, l'écart à l'oracle
    (si calculé) et, pour les MLP, le nombre d'assemblages où ils battent le meilleur uniforme.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", nargs="+", type=Path, default=sorted(OUT.glob("*/model.pt")),
                    help="modèles à évaluer (par défaut : tous ceux de results/v3/mlp/)")
    ap.add_argument("--oracle", type=int, default=0,
                    help="calculer l'oracle sur les K premiers assemblages de test (~2 000 résolutions chacun)")
    ap.add_argument("--n-calibration", type=int, default=50, help="assemblages de calibration utilisés")
    ap.add_argument("--processus", type=int, default=12, help="processus pour les résolutions")
    args = ap.parse_args()
    cfg = load_config()
    rc = cfg["recompense"]

    calibration = [generate_assembly(s, cfg["generateur"]) for s in range(*cfg["graines"]["calibration"])]
    test = [generate_assembly(s, cfg["generateur"]) for s in range(*cfg["graines"]["test"])]

    with parallel.make_pool(args.processus) as pool:
        ev = Evaluator(cfg, pool)  # résolutions en parallèle, gardées en cache

        # 1. Calibration des bases de comparaison
        print(f"Calibration sur {args.n_calibration} assemblages...", flush=True)
        reglages = calibrate(ev, pool, calibration[:args.n_calibration], cfg)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "reglages_calibration.json").write_text(json.dumps(reglages, indent=2), encoding="utf-8")

        # 2. Choix de chaque méthode sur le test, puis résolutions
        print(f"Test sur {len(test)} assemblages...", flush=True)
        keys = ev.add(test)
        methods = method_actions(args.modeles, test, reglages, h2_inputs(pool, test, cfg))
        mlp_names = [m for m in methods if m.startswith("mlp")]
        ev.ensure((k, a) for acts in methods.values() for k, choix in zip(keys, acts) for a in choix)

        # Oracle (option) : départs uniformes + choix des MLP, sur les premiers assemblages
        oracle_r = None
        if args.oracle > 0:
            print(f"Oracle sur {args.oracle} assemblages...", flush=True)
            sub = keys[:args.oracle]
            extra = {k: [methods[m][i][0] for m in mlp_names] for i, k in enumerate(sub)}
            res = run_oracle(ev, sub, {"v3": rc}, extra_starts=extra)
            methods["oracle"] = [[res[(k, "v3")]["action"]] for k in sub]
            oracle_r = np.array([res[(k, "v3")]["r"] for k in sub])
        ev.save()

    # 3. Mesures et sorties
    results = {name: metrics(ev, keys[:len(acts)], acts, rc) for name, acts in methods.items()}
    reference = f"tout {NAMES[reglages['meilleur_uniforme']]}"
    rows = result_rows(results, mlp_names, reference, oracle_r)
    write_csv(rows, OUT / "evaluation.csv")

    print(f"{len(test)} assemblages de test ; référence des comparaisons : {reference} (meilleur sur la calibration)")
    for row in rows:
        ecart = f" | écart à l'oracle {row['ecart_oracle']:.4f}" if row["ecart_oracle"] != "" else ""
        extra = (f" | mieux que {reference} sur {row['mieux_que_meilleur_uniforme']}, "
                 f"moins bien sur {row['moins_bien_que_meilleur_uniforme']}" if row["methode"] in mlp_names else "")
        print(f"  {row['methode']:<34} r moyen {row['r_moyen']:8.4f}{ecart}{extra}")
    print(f"Résultats écrits dans {OUT / 'evaluation.csv'}")


if __name__ == "__main__":
    main()
