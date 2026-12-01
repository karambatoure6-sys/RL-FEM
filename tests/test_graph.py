"""Vérifications du graphe de contact et des caractéristiques (src/graph.py).

Lancer avec : uv run pytest tests/test_graph.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from assembly import LENGTH_UNIT  # noqa: E402
from generator import generate_assembly  # noqa: E402
from graph import FEATURES, build_graph, diameter  # noqa: E402


def test_caracteristiques_physiques():
    asm = generate_assembly((4, 6), seed=3)
    A, X = build_graph(asm)
    f = {name: X[:, j] for j, name in enumerate(FEATURES)}
    assert X.shape == (len(asm.plates), len(FEATURES))
    assert np.all(f["bord_libre_cm"] >= 0)
    np.testing.assert_allclose(f["perimetre_cm"] - f["bord_libre_cm"], A.sum(1) / 10)
    p = asm.plates[0]
    L2 = p.width * p.height * LENGTH_UNIT**2
    assert f["log_biot"][0] == pytest.approx(np.log(2 * asm.h * L2 / (p.k * p.e * LENGTH_UNIT)))
    q_max = max(pl.q for pl in asm.plates)
    assert np.allclose(f["log_danger"], np.log(q_max / (2 * asm.h * (asm.T_crit - asm.T_inf))))
    assert f["source"].sum() == 1 and f["puissance_totale_W"][0] == pytest.approx(f["puissance_W"].sum())


def test_diametre_d_une_chaine():
    A = np.zeros((4, 4))
    for i in range(3):
        A[i, i + 1] = A[i + 1, i] = 1.0
    assert diameter(A) == 3
