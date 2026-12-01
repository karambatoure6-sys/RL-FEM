"""PPO pour un bandit contextuel (docs/consignes_nuit.md F3, F10, §4.2, §4.3).

Une seule étape, sans actualisation ni GAE : l'avantage d'une action est r - b(s), avec pour b(s)
la moyenne des autres tirages du même assemblage (leave-one-out sur G tirages), puis une
normalisation sur le lot. Le ratio d'importance porte sur l'action jointe (loi produit, F4).
"""

import torch


def joint_logprob(P: torch.Tensor, levels) -> torch.Tensor:
    """log pi(a | s) = somme sur i de log P[a_i, i], avec P de forme (3, n)."""
    levels = torch.as_tensor(levels, dtype=torch.long)
    return torch.log(P.gather(0, levels[None, :])).sum()


def joint_logprob_from_log(logP: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Même chose à partir de log P (plus stable) ; levels de forme (n,) ou (m, n) -> (m,)."""
    levels = torch.as_tensor(levels, dtype=torch.long)
    if levels.ndim == 1:
        return logP.gather(0, levels[None, :]).sum()
    return logP.T.gather(1, levels.T).sum(0)


def advantages(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """R de forme (B, G) : r_g moins la moyenne des autres tirages du même assemblage,
    puis moyenne 0 et écart-type 1 sur tout le lot."""
    G = R.shape[1]
    A = R - (R.sum(dim=1, keepdim=True) - R) / (G - 1)
    return (A - A.mean()) / (A.std() + eps)


def ppo_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, adv: torch.Tensor, clip: float) -> torch.Tensor:
    """Objectif écrêté de PPO, changé de signe (à minimiser), moyenne sur les échantillons."""
    ratio = torch.exp(logp_new - logp_old)
    return -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
