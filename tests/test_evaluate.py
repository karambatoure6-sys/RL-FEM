"""Vérifications des mesures de l'évaluation (src/evaluate.py) sur une table synthétique.

Lancer avec : uv run pytest tests/test_evaluate.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import env  # noqa: E402
from evaluate import metrics  # noqa: E402
from exhaustive import action_index, all_actions  # noqa: E402


def _table():
    """Deux plaques, T_crit = 50 °C ; la plaque 0 dépasse en tout fin (55 °C), pas la plaque 1."""
    acts = all_actions(2)
    Mg = np.tile([55.0, 40.0], (9, 1))
    Mg[action_index([1, 1])] = [45.0, 40.0]       # GG : dépassement manqué sur la plaque 0
    Mg[action_index([2, 2])] = [52.0, 51.0]       # UU : fausse alerte sur la plaque 1
    return {"seed": 0, "actions": acts, "tps": np.linspace(1, 0.1, 9), "err": np.linspace(0, 2, 9),
            "seuil": np.zeros(9), "Mg": Mg, "Mf": np.array([55.0, 40.0]), "T_crit": 50.0}


def test_action_index():
    acts = all_actions(3)
    assert all(action_index(a) == k for k, a in enumerate(acts))


def test_taux_et_verdict():
    t, cfg = _table(), env.load_config()
    fin = metrics([t], [action_index([0, 0])], cfg)
    assert fin["taux_depassements_manques"] == 0 and fin["taux_fausses_alertes"] == 0
    assert fin["justesse_verdict"] == 1 and fin["tps"] == 1 and fin["err"] == 0
    gg = metrics([t], [action_index([1, 1])], cfg)
    assert gg["taux_depassements_manques"] == 1 and gg["justesse_verdict"] == 0
    uu = metrics([t], [action_index([2, 2])], cfg)
    assert uu["taux_fausses_alertes"] == 1 and uu["justesse_verdict"] == 1
    alea = metrics([t], [None], cfg)
    assert alea["taux_depassements_manques"] == pytest.approx(1 / 9)
    assert alea["taux_fausses_alertes"] == pytest.approx(1 / 9)
    assert alea["justesse_verdict"] == pytest.approx(8 / 9)
    assert alea["ecart_optimum"] >= 0
