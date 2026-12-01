"""Tests préalables (consignes §5.1) : temps de maillage, d'assemblage et de résolution,
exposant du terme de temps, bilan d'énergie. Écrit results/bench.json.

Lancer avec : uv run python scripts/bench.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from skfem import solve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import env  # noqa: E402
import mesh as mesh_module  # noqa: E402
from generator import generate_assembly  # noqa: E402
from heat import assemble_heat, heat_balance  # noqa: E402
from mesh import COARSE, FINE, ONE_NODE, build_mesh  # noqa: E402

SEEDS_BENCH = range(9_000_000, 9_000_002)   # disjointes des graines de la nuit
N_VALUES = (3, 4, 5, 6, 8)
REPEAT = 3
SIZES_SERIE = (0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0)  # tailles de maille pour l'exposant


def timed(f, *args):
    """(résultat, médiane du temps sur REPEAT appels)."""
    times = []
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        out = f(*args)
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))


def measure(assembly, levels, ref):
    m, t_mesh = timed(build_mesh, assembly, levels)
    p, t_asm = timed(assemble_heat, assembly, m)
    T, t_solve = timed(solve, p.A, p.b)
    bal = heat_balance(assembly, p, T)
    sol = env.Solution(m.nodes, m.triangles, m.piece, T,
                       [np.unique(m.triangles[m.piece == i]) for i in range(len(levels))])
    _, t_interp = timed(env.interpolate_on, sol, ref)
    return {"N": len(m.nodes), "t_maillage_s": t_mesh, "t_assemblage_s": t_asm,
            "t_resolution_s": t_solve, "t_interpolation_s": t_interp,
            "bilan_relatif": abs(bal["faces"] + bal["edges"] - bal["injected"]) / bal["injected"]}


def fit(N, t):
    """Pente et R² de log t en fonction de log N."""
    x, y = np.log(N), np.log(t)
    slope, intercept = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (slope * x + intercept)) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(slope), float(r2)


def main():
    rng = np.random.default_rng(0)
    mesures = []
    for n in N_VALUES:
        for seed in SEEDS_BENCH:
            asm = generate_assembly((n, n), seed)
            ref = env.solve_levels(asm, [FINE] * n)
            actions = {"F": [FINE] * n, "G": [COARSE] * n, "U": [ONE_NODE] * n}
            for niveaux, levels in list(actions.items()) + [("mixte", rng.integers(3, size=n).tolist())
                                                            for _ in range(2)]:
                e = {"n": n, "graine": seed, "niveaux": niveaux, "levels": [int(v) for v in levels]}
                e.update(measure(asm, levels, ref))
                mesures.append(e)
                print(f"n={n} {niveaux:5s} N={e['N']:6d} maillage {e['t_maillage_s']:.3f} s, "
                      f"assemblage {e['t_assemblage_s']:.3f} s, résolution {e['t_resolution_s']:.4f} s, "
                      f"interpolation {e['t_interpolation_s']:.4f} s")

    # Exposant : une même géométrie, maillage uniforme de plus en plus fin
    asm = generate_assembly((6, 6), SEEDS_BENCH[0])
    serie, default = [], mesh_module.LEVEL_SIZES[FINE]
    try:
        for size in SIZES_SERIE:
            mesh_module.LEVEL_SIZES[FINE] = size
            m = build_mesh(asm, [FINE] * 6)
            p = assemble_heat(asm, m)
            _, t_solve = timed(solve, p.A, p.b)
            _, t_mesh = timed(build_mesh, asm, [FINE] * 6)
            _, t_asm = timed(assemble_heat, asm, m)
            serie.append({"taille": size, "N": len(m.nodes), "t_resolution_s": t_solve,
                          "t_total_s": t_mesh + t_asm + t_solve})
            print(f"taille {size}: N={len(m.nodes)} résolution {t_solve:.4f} s")
    finally:
        mesh_module.LEVEL_SIZES[FINE] = default

    N = np.array([s["N"] for s in serie])
    slope, r2 = fit(N, [s["t_resolution_s"] for s in serie])
    slope_total, r2_total = fit(N, [s["t_total_s"] for s in serie])
    big = [e for e in mesures if e["N"] >= 500]
    slope_std, r2_std = fit([e["N"] for e in big], [e["t_resolution_s"] for e in big])

    out = {
        "mesures": mesures,
        "exposant_tps_mesure": slope,
        "r2": r2,
        "methode": "pente de log(t_resolution) en fonction de log(N), maillages uniformes de "
                   "tailles SIZES_SERIE sur un assemblage de 6 plaques (graine 9000000)",
        "serie_exposant": serie,
        "exposant_temps_total": {"pente": slope_total, "r2": r2_total},
        "exposant_mesures_N_sup_500": {"pente": slope_std, "r2": r2_std},
        "bilan_relatif_max": max(e["bilan_relatif"] for e in mesures),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "bench.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"exposant (résolution) = {slope:.2f} (R² {r2:.3f}) ; temps total : {slope_total:.2f} "
          f"(R² {r2_total:.3f}) ; mesures N >= 500 : {slope_std:.2f} (R² {r2_std:.3f})")
    print(f"bilan d'énergie : écart relatif max {out['bilan_relatif_max']:.1e}")


if __name__ == "__main__":
    main()
