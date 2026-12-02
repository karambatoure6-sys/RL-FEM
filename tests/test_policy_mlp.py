"""Vérifications de la politique MLP par plaque (src/policy_mlp.py), problème v3.

Quatre tests :
  - les 5 caractéristiques de voisinage sont cohérentes avec les plaques à composant ;
  - sans voisinage, on retrouve exactement les caractéristiques de Fares ;
  - la numérotation des plaques ne change pas les décisions ;
  - au départ, le réseau donne une probabilité proche de 1/L à chaque niveau.

Lancer avec : uv run pytest tests/test_policy_mlp.py
"""

from dataclasses import replace

import numpy as np
import torch

from generator import generate_assembly
from graph import FEATURES
from mesh import level_sizes
from policy_mlp import ALL_FEATURES, VOISINAGE, MLPPolicy, build_features

L = len(level_sizes())


def voisinage(X):
    """Extrait les colonnes de VOISINAGE de X, rangées par nom.

    Paramètres
    ----------
    X : (n, 29) caractéristiques renvoyées par build_features.

    Renvoie
    -------
    Un dictionnaire nom -> colonne (n,), par exemple v["distance_porteuse"].
    """
    debut = len(FEATURES)  # les 5 dernières colonnes
    return {name: X[:, debut + j] for j, name in enumerate(VOISINAGE)}


def test_caracteristiques_de_voisinage():
    """Les 5 caractéristiques de voisinage sont cohérentes avec les plaques à composant.

    - une porteuse est à distance 0, les autres à distance >= 1 ;
    - une plaque sans composant est à 1 contact d'une porteuse <=> elle a un contact > 0 avec
      les porteuses <=> ses voisines portent de la puissance ;
    - la puissance des voisines est la somme des puissances des plaques en contact.
    """
    asm = generate_assembly(3)
    A, X = build_features(asm)
    assert X.shape == (len(asm.plates), len(ALL_FEATURES))
    v = voisinage(X)
    puissance = asm.plate_powers()
    porteuse = puissance > 0
    np.testing.assert_array_equal(v["distance_porteuse"] == 0, porteuse)

    autres = ~porteuse
    a_cote = v["distance_porteuse"][autres] == 1
    np.testing.assert_array_equal(a_cote, v["contact_porteuses_cm"][autres] > 0)
    np.testing.assert_array_equal(a_cote, v["puissance_voisines_W"][autres] > 0)
    np.testing.assert_allclose(v["puissance_voisines_W"], (A > 0) @ puissance)
    assert np.all(v["danger_max_voisines"] >= 0)


def test_sans_voisinage():
    """Sans voisinage, X se réduit aux 24 caractéristiques de graph.build_graph, dans le même ordre."""
    asm = generate_assembly(2)
    _, X = build_features(asm)
    _, X_court = build_features(asm, voisinage=False)
    assert X_court.shape == (len(asm.plates), len(FEATURES))
    np.testing.assert_array_equal(X_court, X[:, :len(FEATURES)])


def test_la_numerotation_des_plaques_ne_compte_pas():
    """Permuter les plaques permute les lignes de X, donc les colonnes de P.

    Autrement dit, la décision pour une plaque ne dépend pas de son numéro. Les composants
    sont renumérotés avec leur plaque. On le vérifie sur les caractéristiques, puis sur les
    probabilités d'un réseau aux poids non nuls.
    """
    asm = generate_assembly(7)
    perm = np.random.default_rng(0).permutation(len(asm.plates))  # nouvelle plaque i = ancienne perm[i]
    nouveau = np.argsort(perm)                                      # ancienne plaque j -> nouvelle nouveau[j]
    asm_perm = replace(asm, plates=[asm.plates[i] for i in perm],
                       components=[replace(c, plate=int(nouveau[c.plate])) for c in asm.components])
    _, X = build_features(asm)
    _, X_perm = build_features(asm_perm)
    np.testing.assert_allclose(X_perm, X[perm])

    torch.manual_seed(0)
    policy = MLPPolicy(len(ALL_FEATURES), L=L)
    with torch.no_grad():  # dernière couche non nulle, sinon P vaut presque 1/L partout et le test ne prouve rien
        policy.net[-1].weight.normal_()
    P = policy(None, torch.tensor(X, dtype=torch.float32))
    P_perm = policy(None, torch.tensor(X_perm, dtype=torch.float32))
    torch.testing.assert_close(P_perm, P[:, perm])


def test_politique_presque_uniforme_au_depart():
    """Avant l'entraînement, chaque niveau a une probabilité proche de 1/L pour chaque plaque.

    Cela vient de la dernière couche presque nulle (MLPPolicy.__init__) : le réseau part
    sans préférence. On vérifie aussi que P a la forme (L, n) et que chaque colonne somme à 1.
    """
    _, X = build_features(generate_assembly(1))
    P = MLPPolicy(len(ALL_FEATURES), L=L)(None, torch.tensor(X, dtype=torch.float32))
    assert P.shape == (L, len(X))
    torch.testing.assert_close(P.sum(0), torch.ones(len(X)))
    assert torch.all((P - 1 / L).abs() < 0.05)
