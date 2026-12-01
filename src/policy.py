"""Politique GNN à passage de messages (docs/consignes_nuit.md, F5).

    Z^(0) = X standardisé,   Z^(k) = upd_k([Z^(k-1)  A msg_k(Z^(k-1))]),   k = 1..K,
    P = softmax par sommet de rho(Z^(K)),   P de forme (3, n), lignes FINE, COARSE, ONE_NODE.

msg_k, upd_k et rho sont des MLP appliqués ligne par ligne ; rho est commun à tous les sommets.
Rien ne dépend de la numérotation : permuter les plaques permute les colonnes de P. Plusieurs
graphes se traitent ensemble avec A diagonale par blocs.

La standardisation de X (moyenne, écart-type) et l'échelle de A sont des tampons du module,
fixés sur le jeu d'entraînement (set_normalization) et enregistrés avec les poids ; la politique
prend donc les (A, X) bruts de graph.build_graph.
"""

import torch
from torch import nn


def mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_out))


class GNNPolicy(nn.Module):
    def __init__(self, in_dim: int, K: int, hidden: int = 64):
        super().__init__()
        self.K = K
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))
        self.register_buffer("a_scale", torch.tensor(1.0))
        dims = [in_dim] + [hidden] * K
        self.msg = nn.ModuleList(mlp(d, hidden, hidden) for d in dims[:-1])
        # tanh en sortie de upd_k : Z reste borné, même pour des entrées brutes non standardisées
        self.upd = nn.ModuleList(nn.Sequential(mlp(d + hidden, hidden, hidden), nn.Tanh()) for d in dims[:-1])
        self.rho = mlp(hidden, hidden, 3)
        with torch.no_grad():                 # politique presque uniforme au départ
            self.rho[-1].weight.mul_(0.01)
            self.rho[-1].bias.zero_()

    def set_normalization(self, x_mean, x_std, a_scale: float) -> None:
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(x_std, dtype=torch.float32).clamp_min(1e-6))
        self.a_scale.fill_(float(a_scale))

    def logits(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """Scores (n, 3)."""
        Z = (X - self.x_mean) / self.x_std
        A = A * self.a_scale
        for msg, upd in zip(self.msg, self.upd):
            Z = upd(torch.cat([Z, A @ msg(Z)], dim=1))
        return self.rho(Z)

    def log_probs(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """log P, de forme (3, n)."""
        return torch.log_softmax(self.logits(A, X), dim=1).T

    def forward(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """P, de forme (3, n) : la colonne i est la loi du niveau de la plaque i."""
        return torch.softmax(self.logits(A, X), dim=1).T


def make_policy(in_dim: int, K: int, hidden: int = 64) -> GNNPolicy:
    return GNNPolicy(in_dim, K, hidden)
