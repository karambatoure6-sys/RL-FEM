"""T4 : la recherche exhaustive renvoie la meilleure des 3^n actions."""

import pytest

from _commun import SEEDS_ACCEPTANCE
from generator import generate_assembly
from mesh import COARSE, FINE, ONE_NODE

import env
import exhaustive


@pytest.mark.parametrize("seed", [SEEDS_ACCEPTANCE[10], SEEDS_ACCEPTANCE[11]])
def test_optimum(seed):
    asm = generate_assembly((3, 3), seed)
    n = len(asm.plates)
    levels, r = exhaustive.optimum(asm)
    levels = [int(l) for l in levels]
    assert len(levels) == n and set(levels) <= {FINE, COARSE, ONE_NODE}
    assert env.reward(asm, levels)[0] == pytest.approx(r, abs=1e-12)
    for lv in (FINE, COARSE, ONE_NODE):            # au moins aussi bon que chaque action uniforme
        assert r >= env.reward(asm, [lv] * n)[0] - 1e-12
