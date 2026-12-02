"""Vérifications de la politique MLP par plaque (src/policy_mlp.py).

Quatre tests :
  - les 4 caractéristiques de voisinage sont cohérentes entre elles ;
  - sans voisinage, on retrouve exactement les caractéristiques de Fares ;
  - la numérotation des plaques ne change pas les décisions ;
  - au départ, le réseau donne une probabilité proche de 1/3 à chaque niveau.

Lancer avec : uv run pytest tests/test_policy_mlp.py
"""

from dataclasses import replace

import numpy as np
import torch

from generator import generate_assembly
from graph import FEATURES
from policy_mlp import ALL_FEATURES, VOISINAGE, MLPPolicy, build_features


def voisinage(X):
    """Extrait les colonnes de VOISINAGE de X, rangées par nom.

    Paramètres
    ----------
    X : (n, 23) caractéristiques renvoyées par build_features.

    Renvoie
    -------
    Un dictionnaire nom -> colonne (n,), par exemple v["distance_source"].
    """
    debut = len(ALL_FEATURES) - len(VOISINAGE)  # les 4 dernières colonnes
    return {name: X[:, debut + j] for j, name in enumerate(VOISINAGE)}


def test_caracteristiques_de_voisinage():
    """Les 4 caractéristiques de voisinage sont cohérentes avec la position de la source.

    - la source est à distance 0 et ne se « touche » pas elle-même ;
    - toucher la source <=> être à 1 contact d'elle <=> avoir un contact de longueur > 0.
    """
    asm = generate_assembly((4, 6), seed=3)
    A, X = build_features(asm)
    assert X.shape == (len(asm.plates), len(ALL_FEATURES))
    v = voisinage(X)
    src = next(i for i, p in enumerate(asm.plates) if p.q > 0)  # indice de la source
    assert v["distance_source"][src] == 0 and v["touche_source"][src] == 0
    np.testing.assert_array_equal(v["touche_source"] == 1, v["distance_source"] == 1)
    np.testing.assert_array_equal(v["touche_source"] == 1, v["contact_source_cm"] > 0)


def test_sans_voisinage():
    """Sans voisinage, X se réduit aux 19 caractéristiques de graph.build_graph, dans le même ordre."""
    asm = generate_assembly((3, 6), seed=2)
    _, X = build_features(asm)
    _, X_court = build_features(asm, voisinage=False)
    assert X_court.shape == (len(asm.plates), len(FEATURES))
    np.testing.assert_array_equal(X_court, X[:, :len(FEATURES)])


def test_la_numerotation_des_plaques_ne_compte_pas():
    """Permuter les plaques permute les lignes de X, donc les colonnes de P.

    Autrement dit, la décision pour une plaque ne dépend pas de son numéro. On le vérifie
    sur les caractéristiques, puis sur les probabilités d'un réseau aux poids non nuls.
    """
    asm = generate_assembly((4, 6), seed=7)
    perm = np.random.default_rng(0).permutation(len(asm.plates))
    _, X = build_features(asm)
    _, X_perm = build_features(replace(asm, plates=[asm.plates[i] for i in perm]))  # mêmes plaques, autre ordre
    np.testing.assert_allclose(X_perm, X[perm])

    torch.manual_seed(0)
    policy = MLPPolicy(len(ALL_FEATURES))
    with torch.no_grad():  # dernière couche non nulle, sinon P vaut presque 1/3 partout et le test ne prouve rien
        policy.net[-1].weight.normal_()
    P = policy(None, torch.tensor(X, dtype=torch.float32))
    P_perm = policy(None, torch.tensor(X_perm, dtype=torch.float32))
    torch.testing.assert_close(P_perm, P[:, perm])


def test_politique_presque_uniforme_au_depart():
    """Avant l'entraînement, chaque niveau a une probabilité proche de 1/3 pour chaque plaque.

    Cela vient de la dernière couche presque nulle (MLPPolicy.__init__) : le réseau part
    sans préférence. On vérifie aussi que P a la forme (3, n) et que chaque colonne somme à 1.
    """
    _, X = build_features(generate_assembly((3, 6), seed=1))
    P = MLPPolicy(len(ALL_FEATURES))(None, torch.tensor(X, dtype=torch.float32))
    assert P.shape == (3, len(X))
    torch.testing.assert_close(P.sum(0), torch.ones(len(X)))
    assert torch.all((P - 1 / 3).abs() < 0.05)
