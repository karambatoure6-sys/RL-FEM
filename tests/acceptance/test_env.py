"""T3 : src/env.py doit donner la récompense de docs/recompense.md (§9) avec les choix des consignes."""

import random

import pytest

from _commun import SEEDS_ACCEPTANCE, load_cfg
from _reference import reference_reward
from generator import generate_assembly
from mesh import COARSE, FINE, ONE_NODE

import env

SEEDS = [SEEDS_ACCEPTANCE[i] for i in range(3)]


@pytest.fixture(scope="module", params=SEEDS)
def asm(request):
    return generate_assembly((3, 4), request.param)


def _cfg():
    return load_cfg()["recompense"]


def test_tout_fin(asm):
    n = len(asm.plates)
    r, tps, err, seuil = env.reward(asm, [FINE] * n)
    assert tps == pytest.approx(1.0, abs=1e-12)
    assert err == pytest.approx(0.0, abs=1e-9)
    assert seuil == pytest.approx(0.0, abs=1e-9)
    assert r == pytest.approx(-_cfg()["alpha"], abs=1e-9)


def test_egal_a_la_reference(asm):
    n = len(asm.plates)
    rng = random.Random(asm.seed)
    actions = [[COARSE] * n, [ONE_NODE] * n,
               [rng.choice([FINE, COARSE, ONE_NODE]) for _ in range(n)]]
    for levels in actions:
        got = env.reward(asm, levels)
        ref = reference_reward(asm, levels, _cfg())
        for name, g, e in zip(("r", "Tps", "Err", "Seuil"), got, ref):
            assert g == pytest.approx(e, rel=1e-6, abs=1e-9), f"{name} pour {levels}"


def test_bornes_et_monotonie(asm):
    n = len(asm.plates)
    out = {lv: env.reward(asm, [lv] * n) for lv in (FINE, COARSE, ONE_NODE)}
    assert out[FINE][1] > out[COARSE][1] > out[ONE_NODE][1] > 0
    assert out[ONE_NODE][2] > 0                      # Err dépend bien du maillage
    for r, tps, err, seuil in out.values():
        assert err >= 0 and -1e-12 <= seuil <= n + 1e-12 and r < 0


def test_deterministe(asm):
    n = len(asm.plates)
    levels = [COARSE] * (n - 1) + [ONE_NODE]
    assert env.reward(asm, levels) == pytest.approx(env.reward(asm, levels), abs=1e-12)
