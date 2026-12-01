"""T6 : briques de PPO (§4.2, §4.3) et apprentissage d'un bandit synthétique dont l'optimum est connu."""

import math

import numpy as np
import pytest
import torch

import policy
import ppo


def test_joint_logprob():
    P = torch.tensor([[0.2, 0.5, 0.1], [0.3, 0.25, 0.6], [0.5, 0.25, 0.3]])
    levels = torch.tensor([2, 0, 1])
    expected = math.log(0.5) + math.log(0.5) + math.log(0.6)
    assert float(ppo.joint_logprob(P, levels)) == pytest.approx(expected, rel=1e-6)


def test_avantages_leave_one_out():
    R = torch.tensor(np.random.default_rng(0).normal(size=(4, 8)), dtype=torch.float32)
    A = ppo.advantages(R)
    assert A.shape == R.shape
    G = R.shape[1]
    loo = R - (R.sum(1, keepdim=True) - R) / (G - 1)       # §4.3, avant normalisation
    a, l = A.flatten().double(), loo.flatten().double()
    assert abs(float(a.mean())) < 1e-5
    assert float(a.std()) == pytest.approx(1.0, rel=0.05)
    assert float(torch.corrcoef(torch.stack([a, l]))[0, 1]) > 0.9999


def test_avantages_recompenses_constantes():
    A = ppo.advantages(torch.full((3, 8), -0.7))
    assert torch.all(torch.isfinite(A)) and torch.allclose(A, torch.zeros_like(A), atol=1e-6)


def test_objectif_ecrete():
    adv = torch.tensor([1.0, -2.0, 0.5])
    lp = torch.tensor([-1.0, -2.0, -0.5])
    assert float(ppo.ppo_loss(lp, lp, adv, 0.2)) == pytest.approx(-float(adv.mean()), rel=1e-6)
    # ratio e^0,5 avec A > 0 et ratio e^-0,5 avec A < 0 : les deux termes sont écrêtés
    new = torch.tensor([0.5, -0.5], requires_grad=True)
    loss = ppo.ppo_loss(new, torch.zeros(2), torch.tensor([1.0, -1.0]), 0.2)
    assert float(loss) == pytest.approx(-(1.2 * 1.0 + 0.8 * (-1.0)) / 2, rel=1e-6)
    loss.backward()
    assert torch.allclose(new.grad, torch.zeros(2))


# --- Bandit synthétique : la bonne action de la plaque i dépend de ses voisins ---

D = 4  # deux caractéristiques utiles, deux de bruit


def _random_graph(rng):
    n = int(rng.integers(3, 7))
    A = np.zeros((n, n))
    for i in range(1, n):                       # arbre aléatoire, poids dans [0,5 ; 1,5]
        j = int(rng.integers(i))
        A[i, j] = A[j, i] = rng.uniform(0.5, 1.5)
    X = rng.normal(size=(n, D))
    s = X[:, 0] + A @ X[:, 1]                   # exige le passage de messages
    target = np.where(s < -0.5, 0, np.where(s < 0.5, 1, 2))
    return (torch.tensor(A, dtype=torch.float32), torch.tensor(X, dtype=torch.float32),
            torch.tensor(target))


def test_apprend_un_bandit_synthetique():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    pol = policy.make_policy(D, 2)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-3)
    B, G = 16, 8
    for _ in range(150):
        batch = [_random_graph(rng) for _ in range(B)]
        pol.eval()
        with torch.no_grad():
            acts, logp_old, R = [], [], torch.zeros(B, G)
            for b, (A, X, c) in enumerate(batch):
                P = pol(A, X)
                a = torch.distributions.Categorical(probs=P.T).sample((G,))   # (G, n)
                acts.append(a)
                logp_old.append(torch.stack([ppo.joint_logprob(P, a[g]) for g in range(G)]))
                R[b] = -(a != c).float().mean(1)
            adv = ppo.advantages(R)
        pol.train()
        for _ in range(4):
            loss = 0.0
            for b, (A, X, c) in enumerate(batch):
                P = pol(A, X)
                logp = torch.stack([ppo.joint_logprob(P, acts[b][g]) for g in range(G)])
                entropy = -(P * torch.log(P)).sum(0).mean()
                loss = loss + ppo.ppo_loss(logp, logp_old[b], adv[b], 0.2) - 0.01 * entropy
            opt.zero_grad()
            (loss / B).backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
            opt.step()
    pol.eval()
    correct = total = 0
    with torch.no_grad():
        for _ in range(300):
            A, X, c = _random_graph(rng)
            correct += int((pol(A, X).argmax(0) == c).sum())
            total += len(c)
    assert correct / total >= 0.8, f"précision {correct / total:.2f} (hasard : 0,33)"
