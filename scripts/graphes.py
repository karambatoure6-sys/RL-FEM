"""Diamètres des graphes de contact du jeu d'entraînement (F7 : K >= diamètre max).
Écrit results/graphes.json.

Lancer avec : uv run python scripts/graphes.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from env import load_config  # noqa: E402
from generator import generate_assembly  # noqa: E402
from graph import adjacency, diameter  # noqa: E402

cfg = load_config()
n_range = tuple(cfg["n_range"])
seeds = range(*cfg["graines"]["entrainement"])
diam, sizes = Counter(), Counter()
for s in seeds:
    A = adjacency(generate_assembly(n_range, s))
    diam[diameter(A)] += 1
    sizes[len(A)] += 1

out = {
    "n_range": list(n_range),
    "graines": cfg["graines"]["entrainement"],
    "n_assemblages": len(seeds),
    "diametre_max": max(diam),
    "repartition_diametres": {str(d): diam[d] for d in sorted(diam)},
    "repartition_n": {str(n): sizes[n] for n in sorted(sizes)},
}
(ROOT / "results" / "graphes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
