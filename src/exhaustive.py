"""Recherche exhaustive sur les 3^n actions d'un assemblage (calibration §3.3 et évaluation §7)."""

import itertools

import numpy as np

import env
from assembly import Assembly


def all_actions(n: int) -> np.ndarray:
    """Les 3^n actions, une par ligne, dans l'ordre lexicographique (0 = FINE, 1, 2)."""
    return np.array(list(itertools.product(range(3), repeat=n)), dtype=int)


def evaluate_all(assembly: Assembly, cfg: dict | None = None) -> dict:
    """Termes de la pénalité pour chaque action : tableaux tps, err, seuil (3^n,), Mg (3^n, n)."""
    cfg = cfg or env.load_config()
    ref = env.fine_reference(assembly)
    acts = all_actions(len(assembly.plates))
    rows = [env.components(assembly, a, ref=ref, cfg=cfg) for a in acts]
    return {
        "seed": assembly.seed,
        "actions": acts,
        "tps": np.array([d["tps"] for d in rows]),
        "err": np.array([d["err"] for d in rows]),
        "seuil": np.array([d["seuil"] for d in rows]),
        "Mg": np.array([d["Mg"] for d in rows]),
        "Mf": ref.maxima,
        "N_f": len(ref.nodes),
        "dT_f": float(ref.T.max() - assembly.T_inf),
        "T_crit": assembly.T_crit,
        "T_inf": assembly.T_inf,
    }


def action_index(levels) -> int:
    """Rang d'une action dans all_actions(n) (écriture en base 3)."""
    idx = 0
    for lv in levels:
        idx = 3 * idx + int(lv)
    return idx


def rewards(table: dict, cfg: dict | None = None) -> np.ndarray:
    """r de chaque action d'une table de evaluate_all, avec les poids de cfg."""
    return env.combine(table["tps"], table["err"], table["seuil"], cfg)


def optimum(assembly: Assembly) -> tuple[list[int], float]:
    """Meilleure action et sa récompense."""
    table = evaluate_all(assembly)
    r = rewards(table)
    best = int(np.argmax(r))
    return table["actions"][best].tolist(), float(r[best])


def evaluate_all_task(args):
    """Pour un pool : args = (n_range, seed)."""
    from generator import generate_assembly
    n_range, seed = args
    return evaluate_all(generate_assembly(tuple(n_range), seed))
