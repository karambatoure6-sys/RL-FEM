"""Contrôle de calibration de beta, avant l'entraînement (docs/consignes_nuit.md §3.3).

Sur les assemblages de calibration (n <= 4), on calcule les 3^n récompenses et l'optimum
exhaustif. Le problème est dégénéré si une même action uniforme (tout F ou tout U) est optimale
dans plus de 80 % des assemblages ; on ajuste alors beta (au plus deux fois, facteur 3).
Écrit results/calibration.json et reporte beta_final dans config/nuit.json.

Lancer avec : uv run python src/calibration.py
"""

import parallel  # noqa: F401  (un seul fil BLAS, avant numpy)

import copy
import json
from pathlib import Path

import numpy as np

import env
from exhaustive import evaluate_all_task, rewards
from mesh import COARSE, FINE, ONE_NODE

ROOT = Path(__file__).resolve().parents[1]
BETA_DEPART = 0.1


def with_beta(cfg: dict, beta: float) -> dict:
    c = copy.deepcopy(cfg)
    c["recompense"]["beta"] = beta
    return c


def best_actions(tables, cfg):
    return [t["actions"][int(np.argmax(rewards(t, cfg)))] for t in tables]


def trial(tables, cfg, beta):
    best = best_actions(tables, with_beta(cfg, beta))
    frac_F = float(np.mean([np.all(a == FINE) for a in best]))
    frac_U = float(np.mean([np.all(a == ONE_NODE) for a in best]))
    return {"beta": beta, "frac_tout_F": frac_F, "frac_tout_U": frac_U,
            "degenere": max(frac_F, frac_U) > 0.8}


def stats(x):
    x = np.asarray(x, dtype=float)
    return {"min": float(x.min()), "mediane": float(np.median(x)), "max": float(x.max())}


def main():
    cfg = env.load_config()
    seeds = cfg["graines"]["calibration"]
    n_range = cfg["n_range_calibration"]
    with parallel.make_pool(cfg["budget"]["processus"]) as pool:
        tables = pool.map(evaluate_all_task, [(n_range, s) for s in range(*seeds)])

    essais, beta = [], BETA_DEPART
    for k in range(3):                                   # au plus deux ajustements
        e = trial(tables, cfg, beta)
        essais.append(e)
        print(e)
        if not e["degenere"] or k == 2:
            break
        beta = beta / 3 if e["frac_tout_F"] > 0.8 else min(3 * beta, cfg["recompense"]["alpha"])
    degenere_final = essais[-1]["degenere"]
    beta_final = BETA_DEPART if degenere_final else essais[-1]["beta"]

    cfg_final = with_beta(cfg, beta_final)
    best = best_actions(tables, cfg_final)
    levels = np.concatenate(best)
    rep = {name: float(np.mean(levels == lv)) for name, lv in (("F", FINE), ("G", COARSE), ("U", ONE_NODE))}

    # Échelle de Err d'un assemblage à l'autre (recompense.md §9, point 2) et lien avec l'échauffement
    idx_U = [int(np.flatnonzero(np.all(t["actions"] == ONE_NODE, axis=1))[0]) for t in tables]
    idx_G = [int(np.flatnonzero(np.all(t["actions"] == COARSE, axis=1))[0]) for t in tables]
    err_U = np.array([t["err"][i] for t, i in zip(tables, idx_U)])
    err_G = np.array([t["err"][i] for t, i in zip(tables, idx_G)])
    dT = np.array([t["dT_f"] for t in tables])
    r_best = np.array([rewards(t, cfg_final).max() for t in tables])
    regret = {name: float(np.mean([rewards(t, cfg_final).max() - rewards(t, cfg_final)[i]
                                   for t, i in zip(tables, idx)]))
              for name, idx in (("tout_G", idx_G), ("tout_U", idx_U))}
    regret["tout_F"] = float(np.mean(r_best + cfg_final["recompense"]["alpha"]))

    out = {
        "graines": seeds,
        "n_range": n_range,
        "n_assemblages": len(tables),
        "n_max": int(max(len(t["Mf"]) for t in tables)),
        "essais": essais,
        "beta_final": beta_final,
        "degenere_final": degenere_final,
        "repartition_niveaux_optimaux": rep,
        "echelle_err": stats(err_U),
        "echelle_err_definition": "Err de l'action tout U (la plus grossière), par assemblage [K]",
        "echelle_err_tout_G": stats(err_G),
        "echauffement_dT_f": stats(dT),
        "correlation_log_errU_log_dT": float(np.corrcoef(np.log(err_U), np.log(dT))[0, 1]),
        "r_optimum": stats(r_best),
        "ecart_moyen_a_l_optimum": regret,
        "actions_optimales": {str(t["seed"]): a.tolist() for t, a in zip(tables, best)},
        "n_optimum_uniforme": {"F": int(sum(np.all(a == FINE) for a in best)),
                               "G": int(sum(np.all(a == COARSE) for a in best)),
                               "U": int(sum(np.all(a == ONE_NODE) for a in best))},
    }
    (ROOT / "results" / "calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    cfg["recompense"]["beta"] = beta_final
    env.CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "actions_optimales"}, indent=2))


if __name__ == "__main__":
    main()
