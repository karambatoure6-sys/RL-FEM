"""T5 : graphe (A, X) conforme à F5-F6 et politique GNN équivariante."""

from dataclasses import replace

import numpy as np
import torch

from _commun import SEEDS_ACCEPTANCE
from generator import contact_length, generate_assembly

import graph
import policy

SEEDS = [SEEDS_ACCEPTANCE[20 + i] for i in range(4)]


def _assemblies():
    return [generate_assembly((3, 6), s) for s in SEEDS]


def _numpy_graph(asm):
    A, X = graph.build_graph(asm)
    return np.asarray(A, dtype=float), np.asarray(X, dtype=float)


def _tensors(asm):
    A, X = _numpy_graph(asm)
    return torch.as_tensor(A, dtype=torch.float32), torch.as_tensor(X, dtype=torch.float32)


def _policy(in_dim, K=3):
    torch.manual_seed(0)
    pol = policy.make_policy(in_dim, K)
    assert pol.K == K
    return pol.eval()


def test_adjacence_ponderee_par_le_contact():
    for asm in _assemblies():
        A, X = _numpy_graph(asm)
        n = len(asm.plates)
        assert A.shape == (n, n) and X.ndim == 2 and X.shape[0] == n
        assert np.allclose(A, A.T) and np.all(np.diag(A) == 0) and np.all(A >= 0)
        assert np.all(np.isfinite(X))
        rects = [(p.x, p.y, p.width, p.height) for p in asm.plates]
        for i in range(n):
            for j in range(n):
                if i != j:
                    touche = (contact_length(rects[i], rects[j]) or 0) > 0
                    assert (A[i, j] > 0) == touche, f"A[{i},{j}] incohérent avec le contact"


def test_caracteristiques_independantes_de_la_numerotation():
    asm = generate_assembly((5, 6), SEEDS[0])
    perm = np.random.default_rng(0).permutation(len(asm.plates))
    # graine changée : un cache indexé par graine ne doit pas fausser le test
    asm_p = replace(asm, plates=[asm.plates[k] for k in perm], seed=asm.seed + 500)
    A, X = _numpy_graph(asm)
    Ap, Xp = _numpy_graph(asm_p)
    assert np.allclose(Ap, A[np.ix_(perm, perm)])
    assert np.allclose(Xp, X[perm])


def test_une_loi_par_plaque_pour_tout_n():
    asms = _assemblies()
    pol = _policy(_numpy_graph(asms[0])[1].shape[1])
    with torch.no_grad():
        for asm in asms:
            A, X = _tensors(asm)
            P = pol(A, X)
            n = len(asm.plates)
            assert P.shape == (3, n)
            assert torch.all(P > 0) and torch.allclose(P.sum(0), torch.ones(n), atol=1e-5)


def test_equivariance():
    asm = generate_assembly((5, 6), SEEDS[1])
    A, X = _tensors(asm)
    pol = _policy(X.shape[1])
    perm = torch.randperm(A.shape[0], generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        P = pol(A, X)
        Pp = pol(A[perm][:, perm], X[perm])
    assert torch.allclose(Pp, P[:, perm], atol=1e-5)


def test_blocs_diagonaux():
    """Deux graphes traités ensemble (A diagonale par blocs) = traités séparément."""
    a1, a2 = _assemblies()[:2]
    (A1, X1), (A2, X2) = _tensors(a1), _tensors(a2)
    pol = _policy(X1.shape[1])
    with torch.no_grad():
        P = pol(torch.block_diag(A1, A2), torch.cat([X1, X2]))
        n1 = A1.shape[0]
        assert torch.allclose(P[:, :n1], pol(A1, X1), atol=1e-5)
        assert torch.allclose(P[:, n1:], pol(A2, X2), atol=1e-5)
