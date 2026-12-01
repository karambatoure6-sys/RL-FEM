"""Vérifications de l'environnement de récompense (src/env.py).

Lancer avec : uv run pytest tests/test_env.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from skfem import solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import env  # noqa: E402
from generator import generate_assembly  # noqa: E402
from heat import LENGTH_UNIT, assemble_heat, heat_balance  # noqa: E402
from mesh import COARSE, FINE, ONE_NODE, build_mesh  # noqa: E402


@pytest.fixture(scope="module")
def asm():
    return generate_assembly((3, 3), seed=123)


def test_interpolation_reproduit_un_champ_affine(asm):
    """Le P1 reproduit exactement une fonction affine, quel que soit le triangle trouvé."""
    ref = env.fine_reference(asm)
    sol = env.solve_levels(asm, [COARSE, ONE_NODE, COARSE])
    affine = lambda p: 3.0 + 0.2 * p[:, 0] - 0.7 * p[:, 1]  # noqa: E731
    sol.T = affine(sol.nodes)
    np.testing.assert_allclose(env.interpolate_on(sol, ref), affine(ref.nodes), atol=1e-9)


def test_interpolation_egale_probes(asm):
    """Même résultat que basis.probes de scikit-fem (utilisé par la référence)."""
    ref = env.fine_reference(asm)
    m = build_mesh(asm, [COARSE] * 3)
    p = assemble_heat(asm, m)
    T = solve(p.A, p.b)
    sol = env.Solution(m.nodes, m.triangles, m.piece, T,
                       [np.unique(m.triangles[m.piece == i]) for i in range(3)])
    expected = p.basis.probes(ref.nodes.T * LENGTH_UNIT) @ T
    np.testing.assert_allclose(env.interpolate_on(sol, ref), expected, rtol=1e-10)


def test_cache_distingue_les_assemblages():
    """Même graine, autre n_range : autre assemblage, donc autre référence fine."""
    a, b = generate_assembly((3, 3), 7), generate_assembly((6, 6), 7)
    assert len(env.fine_reference(a).piece_nodes) == 3
    assert len(env.fine_reference(b).piece_nodes) == 6


def test_termes_et_bilan_pour_une_action_melangee(asm):
    d = env.components(asm, [FINE, ONE_NODE, COARSE])
    assert 0 < d["tps"] < 1 and d["err"] > 0 and d["seuil"] >= 0
    assert d["N"] < d["N_f"] and len(d["Mg"]) == 3
    m = build_mesh(asm, [FINE, ONE_NODE, COARSE])
    p = assemble_heat(asm, m)
    bal = heat_balance(asm, p, solve(p.A, p.b))
    assert bal["faces"] + bal["edges"] == pytest.approx(bal["injected"], rel=1e-9)
