"""Politique MLP par plaque : le même petit réseau choisit le niveau de maillage de chaque plaque.

En apprentissage par renforcement, la « politique » est la règle qui choisit l'action. Ici,
l'action est le choix de maillage : un niveau par plaque (fin, grossier ou un nœud).

Pour chaque plaque i :
  1. on décrit la plaque par 23 nombres, ses caractéristiques x_i (voir `build_features`) ;
  2. le réseau transforme x_i en 3 scores : fin, grossier, un nœud ;
  3. un softmax change ces scores en 3 probabilités, rangées dans la colonne i de P (forme (3, n)).
Le même réseau, avec les mêmes poids, sert pour toutes les plaques.

Différence avec le GNN de Fares (src/policy.py) :
  - aucun passage de messages entre plaques : chaque plaque est traitée seule ;
  - le voisinage n'entre que par 4 caractéristiques calculées à la main (VOISINAGE),
    une fois pour toutes, avant le réseau.

Aucune caractéristique ne dépend de la numérotation des plaques : permuter les plaques
permute seulement les colonnes de P.

Entraînement : src/train_mlp.py. Évaluation : src/evaluate_mlp.py et src/generalisation_mlp.py.
"""

from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import shortest_path
from torch import nn

from assembly import LENGTH_UNIT, Assembly
from graph import CM, FEATURES, build_graph


# Caractéristiques d'entrée : les 19 de graph.FEATURES (code de Fares) + 4 de voisinage
VOISINAGE = [
    "touche_source",      # 1 si la plaque touche la source, 0 sinon (0 pour la source elle-même)
    "distance_source",    # nombre de contacts à traverser pour aller à la source (0 pour la source)
    "contact_source_cm",  # longueur du contact avec la source [cm] (0 sans contact)
    "log_ke_voisins",     # moyenne de log(k e) des voisines, pondérée par la longueur de contact
]
ALL_FEATURES = FEATURES + VOISINAGE  # 23 noms, dans l'ordre des colonnes de X


def neighborhood_features(assembly: Assembly, A: np.ndarray) -> np.ndarray:
    """Calcule les 4 caractéristiques de voisinage de chaque plaque (liste VOISINAGE).

    Le MLP traite chaque plaque seule : ces 4 nombres lui disent ce qui l'entoure.
      - touche_source     : 1 si la plaque est en contact avec la source, 0 sinon ;
      - distance_source   : nombre de contacts à traverser pour aller jusqu'à la source
                            (1 pour une voisine de la source, 2 pour une voisine de voisine...) ;
      - contact_source_cm : longueur du contact avec la source [cm], 0 sans contact ;
      - log_ke_voisins    : moyenne des log(k e) des voisines, pondérée par la longueur de
                            chaque contact. k e [W/K] dit à quel point une plaque conduit
                            la chaleur dans son plan.
    La source elle-même vaut 0 pour les trois premières.

    Paramètres
    ----------
    assembly : l'assemblage.
    A        : matrice d'adjacence (n, n) de graph.build_graph : A[i, j] = longueur du
               contact entre les plaques i et j [mm], 0 sans contact.

    Renvoie
    -------
    V : (n, 4) une ligne par plaque, colonnes dans l'ordre de VOISINAGE.
    """
    src = next(i for i, p in enumerate(assembly.plates) if p.q > 0)   # indice de la source
    touche = (A[:, src] > 0).astype(float)                             # A[src, src] = 0 : la source vaut 0
    distance = shortest_path(A > 0, unweighted=True, indices=src)      # plus court chemin, en contacts
    contact = A[:, src] / CM                                           # mm -> cm

    # Moyenne des log(k e) des voisines, pondérée par la longueur de chaque contact
    log_ke = np.log([p.k * p.e * LENGTH_UNIT for p in assembly.plates])  # e en mm -> m, k e en W/K
    poids = A.sum(axis=1)                                                # contact total de chaque plaque
    log_ke_voisins = np.divide(A @ log_ke, poids, out=np.zeros_like(log_ke), where=poids > 0)

    return np.column_stack([touche, distance, contact, log_ke_voisins])


def build_features(assembly: Assembly, voisinage: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Construit les entrées du réseau : une ligne de caractéristiques par plaque.

    X = [19 caractéristiques de graph.build_graph, 4 caractéristiques de VOISINAGE].
    Les 19 premières (FEATURES) viennent du code de Fares :
      - 14 sur la plaque elle-même : taille, contacts, matériau, source, nombre de Biot ;
      - 5 sur tout l'assemblage, recopiées sur chaque plaque : h, T_crit - T_inf,
        puissance totale, nombre de plaques et un rapport qui dit si un dépassement
        de T_crit est seulement possible.

    Paramètres
    ----------
    assembly  : l'assemblage.
    voisinage : si faux, X ne garde que les 19 caractéristiques de FEATURES, sans les 4 de
                VOISINAGE. Sert au test « le voisinage sert-il à quelque chose ? ».

    Renvoie
    -------
    A : (n, n) matrice d'adjacence (longueurs de contact). Le réseau ne s'en sert pas ; on la
        renvoie pour garder la même interface que graph.build_graph, ce qui permet de
        réutiliser l'entraînement PPO de src/train.py.
    X : (n, 23) caractéristiques brutes (non standardisées), ou (n, 19) sans voisinage.
    """
    A, X = build_graph(assembly)
    if not voisinage:  # test d'ablation : seulement les caractéristiques de Fares
        return A, X
    return A, np.hstack([X, neighborhood_features(assembly, A)])


# Réseau
class MLPPolicy(nn.Module):
    """Réseau à deux couches cachées, appliqué à chaque plaque séparément : x_i -> 3 scores.

    Architecture : entrée (23) -> 64 -> 64 -> 3, avec ReLU entre les couches
    (5 891 paramètres avec les 23 caractéristiques).

    Les entrées sont d'abord standardisées : (X - moyenne) / écart-type, avec la moyenne et
    l'écart-type du jeu d'entraînement (voir `set_normalization`). Ces deux vecteurs sont
    enregistrés avec les poids : on donne donc toujours au réseau les X bruts.

    Paramètres
    ----------
    in_dim    : nombre de caractéristiques par plaque (23, ou 19 sans voisinage).
    hidden    : nombre de neurones de chaque couche cachée.
    voisinage : vrai si le réseau attend les caractéristiques de VOISINAGE (voir `build_features`).
    """

    def __init__(self, in_dim: int, hidden: int = 64, voisinage: bool = True):
        """Crée les trois couches, avec des poids tirés au hasard (graine de torch)."""
        super().__init__()
        self.voisinage = voisinage
        # Moyenne et écart-type des entrées : enregistrés avec les poids, mais pas appris
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 3),  # 3 scores : fin, grossier, un nœud
        )
        # Dernière couche presque nulle : au départ, chaque niveau a une probabilité proche de 1/3
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def set_normalization(self, x_mean, x_std) -> None:
        """Fixe la moyenne et l'écart-type utilisés pour standardiser les entrées.

        À appeler une fois avant l'entraînement, avec les statistiques du jeu d'entraînement.
        Un écart-type presque nul (caractéristique constante) est remplacé par 1e-6, pour
        éviter une division par zéro.

        Paramètres
        ----------
        x_mean : (in_dim,) moyenne de chaque caractéristique.
        x_std  : (in_dim,) écart-type de chaque caractéristique.
        """
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(x_std, dtype=torch.float32).clamp_min(1e-6))

    def logits(self, X: torch.Tensor) -> torch.Tensor:
        """Calcule les scores bruts du réseau (avant softmax), une ligne par plaque.

        Paramètres
        ----------
        X : (n, in_dim) caractéristiques brutes des n plaques.

        Renvoie
        -------
        scores : (n, 3) colonnes dans l'ordre fin, grossier, un nœud.
        """
        return self.net((X - self.x_mean) / self.x_std)  # standardisation, puis réseau

    def log_probs(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """Calcule le log des probabilités de chaque niveau pour chaque plaque (utilisé par PPO).

        Paramètres
        ----------
        A : adjacence, ignorée. Elle est acceptée pour avoir la même interface que le GNN de
            Fares (policy.GNNPolicy), ce qui permet de réutiliser train.ppo_iteration.
        X : (n, in_dim) caractéristiques brutes des n plaques.

        Renvoie
        -------
        log_P : (3, n) log P[niveau, plaque].
        """
        return torch.log_softmax(self.logits(X), dim=1).T  # plus précis que log(softmax(...))

    def forward(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """Calcule les probabilités de chaque niveau pour chaque plaque ; appelée par policy(A, X).

        Paramètres
        ----------
        A : adjacence, ignorée (même interface que le GNN).
        X : (n, in_dim) caractéristiques brutes des n plaques.

        Renvoie
        -------
        P : (3, n) la colonne i est la loi du niveau de la plaque i (elle somme à 1) :
            P[0, i] = fin, P[1, i] = grossier, P[2, i] = un nœud.
        """
        return torch.softmax(self.logits(X), dim=1).T  # .T : forme (3, n), comme le GNN


# Utilisation d'un réseau entraîné
def choose_levels(policy: MLPPolicy, assembly: Assembly) -> list[int]:
    """Donne le choix de maillage du réseau : le niveau le plus probable pour chaque plaque.

    C'est le choix déterministe, utilisé pour l'évaluation. Pendant l'entraînement, au
    contraire, les niveaux sont tirés au hasard selon P, pour essayer d'autres choix.

    Paramètres
    ----------
    policy   : la politique MLP (par exemple chargée par `load_mlp`).
    assembly : l'assemblage à mailler.

    Renvoie
    -------
    levels : niveau de chaque plaque, dans l'ordre de `assembly.plates`
             (0 = fin, 1 = grossier, 2 = un nœud, comme dans mesh.py).
    """
    A, X = build_features(assembly, policy.voisinage)
    with torch.no_grad():  # pas d'apprentissage ici : inutile de garder les gradients
        P = policy(torch.tensor(A, dtype=torch.float32), torch.tensor(X, dtype=torch.float32))
    return P.argmax(0).tolist()  # pour chaque plaque (colonne), le niveau le plus probable


def load_mlp(path: Path) -> MLPPolicy:
    """Recharge une politique enregistrée par src/train_mlp.py (fichier model.pt).

    Le fichier contient les poids, la standardisation et la taille du réseau : on recrée
    un réseau de la bonne taille, puis on y copie les poids.

    Paramètres
    ----------
    path : chemin du fichier, par exemple results/mlp/graine_0/model.pt.

    Renvoie
    -------
    policy : la politique, prête à l'emploi (mode évaluation).
    """
    m = torch.load(path, weights_only=False)
    policy = MLPPolicy(m["in_dim"], m["hidden"], m.get("voisinage", True))  # sans la clé : avec voisinage
    policy.load_state_dict(m["state_dict"])
    return policy.eval()
