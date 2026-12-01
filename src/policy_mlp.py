"""Politique MLP par plaque : le même petit réseau décide pour chaque plaque, séparément.

Pour chaque plaque i, le réseau reçoit un vecteur de caractéristiques x_i et sort 3 scores
(fin, grossier, un nœud). Un softmax les change en probabilités : colonne i de P, de forme (3, n).

Différence avec le GNN de Fares (src/policy.py) :
  - aucun passage de messages : chaque plaque est traitée seule, avec les mêmes poids ;
  - le voisinage n'entre que par quelques caractéristiques calculées à la main (VOISINAGE),
    une fois pour toutes, avant le réseau.

x_i = [caractéristiques de graph.build_graph (plaque + grandeurs globales), caractéristiques de VOISINAGE].
Aucune ne dépend de la numérotation des plaques : permuter les plaques permute les colonnes de P.
"""

from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import shortest_path
from torch import nn

from assembly import LENGTH_UNIT, Assembly
from graph import CM, FEATURES, build_graph

# Caractéristiques de voisinage, calculées à la main à partir du graphe de contact
VOISINAGE = [
    "touche_source",      # 1 si la plaque touche la plaque source, 0 sinon (0 pour la source elle-même)
    "distance_source",    # nombre de contacts à traverser pour aller à la source (0 pour la source)
    "contact_source_cm",  # longueur du contact avec la source [cm] (0 sans contact)
    "log_ke_voisins",     # moyenne de log(k e) des voisines, pondérée par la longueur de contact
]
ALL_FEATURES = FEATURES + VOISINAGE


def neighborhood_features(assembly: Assembly, A: np.ndarray) -> np.ndarray:
    """Caractéristiques de VOISINAGE de chaque plaque, de forme (n, len(VOISINAGE)).

    Paramètres
    ----------
    assembly : l'assemblage.
    A        : matrice d'adjacence de graph.build_graph (longueurs de contact en mm).
    """
    src = next(i for i, p in enumerate(assembly.plates) if p.q > 0)   # indice de la source
    touche = (A[:, src] > 0).astype(float)                             # A[src, src] = 0 : la source vaut 0
    distance = shortest_path(A > 0, unweighted=True, indices=src)      # en nombre de contacts
    contact = A[:, src] / CM

    # Moyenne des log(k e) des voisines, pondérée par la longueur de chaque contact
    log_ke = np.log([p.k * p.e * LENGTH_UNIT for p in assembly.plates])
    poids = A.sum(axis=1)
    log_ke_voisins = np.divide(A @ log_ke, poids, out=np.zeros_like(log_ke), where=poids > 0)

    return np.column_stack([touche, distance, contact, log_ke_voisins])


def build_features(assembly: Assembly, voisinage: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(A, X) : adjacence (n, n) et caractéristiques brutes (n, len(ALL_FEATURES)).

    voisinage : si faux, X ne contient que les caractéristiques de graph.build_graph (FEATURES),
                sans les 4 de VOISINAGE. Sert au test « le voisinage sert-il à quelque chose ? ».
    A n'est pas utilisée par le réseau ; on la renvoie pour garder la même interface que
    graph.build_graph, ce qui permet de réutiliser l'entraînement PPO de src/train.py.
    """
    A, X = build_graph(assembly)
    if not voisinage:
        return A, X
    return A, np.hstack([X, neighborhood_features(assembly, A)])


class MLPPolicy(nn.Module):
    """Réseau à deux couches cachées, appliqué ligne par ligne : x_i -> 3 scores.

    La standardisation des entrées (moyenne, écart-type) est fixée sur le jeu d'entraînement
    (set_normalization) et enregistrée avec les poids : la politique prend les X bruts.
    voisinage : vrai si le réseau attend les caractéristiques de VOISINAGE (voir build_features).
    """

    def __init__(self, in_dim: int, hidden: int = 64, voisinage: bool = True):
        super().__init__()
        self.voisinage = voisinage
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 3),
        )
        with torch.no_grad():  # dernière couche presque nulle : politique presque uniforme au départ
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def set_normalization(self, x_mean, x_std) -> None:
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(x_std, dtype=torch.float32).clamp_min(1e-6))

    def logits(self, X: torch.Tensor) -> torch.Tensor:
        """Scores (n, 3), une ligne par plaque."""
        return self.net((X - self.x_mean) / self.x_std)

    # A est accepté mais ignoré : même interface que policy.GNNPolicy (pour train.ppo_iteration)
    def log_probs(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """log P, de forme (3, n)."""
        return torch.log_softmax(self.logits(X), dim=1).T

    def forward(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """P, de forme (3, n) : la colonne i est la loi du niveau de la plaque i."""
        return torch.softmax(self.logits(X), dim=1).T


def choose_levels(policy: MLPPolicy, assembly: Assembly) -> list[int]:
    """Choix déterministe : pour chaque plaque, le niveau le plus probable (0 = fin, 1 = grossier, 2 = un nœud)."""
    A, X = build_features(assembly, policy.voisinage)
    with torch.no_grad():
        P = policy(torch.tensor(A, dtype=torch.float32), torch.tensor(X, dtype=torch.float32))
    return P.argmax(0).tolist()


def load_mlp(path: Path) -> MLPPolicy:
    """Recharge une politique enregistrée par src/train_mlp.py."""
    m = torch.load(path, weights_only=False)
    policy = MLPPolicy(m["in_dim"], m["hidden"], m.get("voisinage", True))
    policy.load_state_dict(m["state_dict"])
    return policy.eval()
