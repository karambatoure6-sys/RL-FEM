"""Vérifications de la politique MLP par plaque (src/policy_mlp.py).

Lancer avec : uv run pytest tests/test_policy_mlp.py
"""

from dataclasses import replace

import numpy as np
import torch

from generator import generate_assembly
from graph import FEATURES
from policy_mlp import ALL_FEATURES, VOISINAGE, MLPPolicy, build_features


def voisinage(X):
    """Colonnes de VOISINAGE de X, par nom."""
    return {name: X[:, len(ALL_FEATURES) - len(VOISINAGE) + j] for j, name in enumerate(VOISINAGE)}


def test_caracteristiques_de_voisinage():
    asm = generate_assembly((4, 6), seed=3)
    A, X = build_features(asm)
    assert X.shape == (len(asm.plates), len(ALL_FEATURES))
    v = voisinage(X)
    src = next(i for i, p in enumerate(asm.plates) if p.q > 0)
    assert v["distance_source"][src] == 0 and v["touche_source"][src] == 0
    # toucher la source, c'est être à un contact d'elle, avec un contact de longueur > 0
    np.testing.assert_array_equal(v["touche_source"] == 1, v["distance_source"] == 1)
    np.testing.assert_array_equal(v["touche_source"] == 1, v["contact_source_cm"] > 0)


def test_sans_voisinage():
    """Sans voisinage, X se réduit aux caractéristiques de graph.build_graph, dans le même ordre."""
    asm = generate_assembly((3, 6), seed=2)
    _, X = build_features(asm)
    _, X_court = build_features(asm, voisinage=False)
    assert X_court.shape == (len(asm.plates), len(FEATURES))
    np.testing.assert_array_equal(X_court, X[:, :len(FEATURES)])


def test_la_numerotation_des_plaques_ne_compte_pas():
    """Permuter les plaques permute les lignes de X, donc les colonnes de P."""
    asm = generate_assembly((4, 6), seed=7)
    perm = np.random.default_rng(0).permutation(len(asm.plates))
    _, X = build_features(asm)
    _, X_perm = build_features(replace(asm, plates=[asm.plates[i] for i in perm]))
    np.testing.assert_allclose(X_perm, X[perm])

    torch.manual_seed(0)
    policy = MLPPolicy(len(ALL_FEATURES))
    with torch.no_grad():  # poids non nuls pour un test qui ait du sens
        policy.net[-1].weight.normal_()
    P = policy(None, torch.tensor(X, dtype=torch.float32))
    P_perm = policy(None, torch.tensor(X_perm, dtype=torch.float32))
    torch.testing.assert_close(P_perm, P[:, perm])


def test_politique_presque_uniforme_au_depart():
    _, X = build_features(generate_assembly((3, 6), seed=1))
    P = MLPPolicy(len(ALL_FEATURES))(None, torch.tensor(X, dtype=torch.float32))
    assert P.shape == (3, len(X))
    torch.testing.assert_close(P.sum(0), torch.ones(len(X)))
    assert torch.all((P - 1 / 3).abs() < 0.05)
