"""Politique MLP par plaque (v3) : le même petit réseau choisit le niveau de maillage de chaque plaque.

En apprentissage par renforcement, la « politique » est la règle qui choisit l'action. Ici,
l'action est le choix de maillage : un niveau par plaque, parmi les L niveaux de
config/v3.json (1 mm, 2 mm, 4 mm, 8 mm, un nœud ; le niveau 0 est la référence).

Pour chaque plaque i :
  1. on décrit la plaque par 29 nombres, ses caractéristiques x_i (voir `build_features`) ;
  2. le réseau transforme x_i en L scores, un par niveau ;
  3. un softmax change ces scores en L probabilités, rangées dans la colonne i de P (forme (L, n)).
Le même réseau, avec les mêmes poids, sert pour toutes les plaques.

Différence avec le GNN de Fares (src/policy.py) :
  - aucun passage de messages entre plaques : chaque plaque est traitée seule ;
  - le voisinage n'entre que par 5 caractéristiques calculées à la main (VOISINAGE),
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

from assembly import Assembly
from graph import CM, FEATURES, build_graph


# Caractéristiques d'entrée : les 24 de graph.FEATURES (code de Fares) + 5 de voisinage
VOISINAGE = [
    "distance_porteuse",     # nombre de contacts jusqu'à la plaque à composant la plus proche (0 si elle en porte un)
    "contact_porteuses_cm",  # longueur de contact avec les voisines qui portent un composant [cm]
    "puissance_voisines_W",  # puissance totale des composants posés sur les voisines [W]
    "danger_max_voisines",   # plus grand indicateur de danger (log1p_danger) parmi les voisines
    "log_ke_voisins",        # moyenne de log(k e) des voisines, pondérée par la longueur de contact
]
ALL_FEATURES = FEATURES + VOISINAGE  # 29 noms, dans l'ordre des colonnes de X


def neighborhood_features(assembly: Assembly, A: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Calcule les 5 caractéristiques de voisinage de chaque plaque (liste VOISINAGE).

    Le MLP traite chaque plaque seule : ces 5 nombres lui disent ce qui l'entoure. En v3, la
    chaleur vient des composants, posés sur plusieurs plaques (les « porteuses ») :
      - distance_porteuse    : nombre de contacts à traverser pour arriver à une porteuse
                               (0 pour une porteuse, 1 pour sa voisine...) ;
      - contact_porteuses_cm : longueur totale de contact avec les voisines porteuses [cm] ;
      - puissance_voisines_W : puissance des composants des voisines, qui peut chauffer la plaque ;
      - danger_max_voisines  : plus grand indicateur de danger des voisines
                               (colonne log1p_danger de graph.FEATURES, 0 sans composant) ;
      - log_ke_voisins       : moyenne des log(k e) des voisines, pondérée par la longueur de
                               chaque contact. k e [W/K] dit à quel point une plaque conduit
                               la chaleur dans son plan.
    Aucune ne demande de résolution.

    Paramètres
    ----------
    assembly : l'assemblage.
    A        : matrice d'adjacence (n, n) de graph.build_graph : A[i, j] = longueur du
               contact entre les plaques i et j [mm], 0 sans contact.
    X        : (n, 24) caractéristiques de graph.build_graph (on y lit log1p_danger et log_ke).

    Renvoie
    -------
    V : (n, 5) une ligne par plaque, colonnes dans l'ordre de VOISINAGE.
    """
    voisin = A > 0
    puissance = assembly.plate_powers()  # puissance portée par chaque plaque [W]
    porteuse = puissance > 0

    # Distance (en contacts) à la porteuse la plus proche
    if porteuse.any():
        distance = shortest_path(voisin, unweighted=True, indices=np.flatnonzero(porteuse)).min(axis=0)
    else:  # assemblage sans composant (construit à la main) : rien ne chauffe
        distance = np.zeros(len(A))

    contact = A[:, porteuse].sum(axis=1) / CM  # mm -> cm
    puissance_voisines = voisin @ puissance

    # Plus grand danger parmi les voisines (le danger vaut au moins 0)
    danger = X[:, FEATURES.index("log1p_danger")]
    danger_voisines = np.where(voisin, danger[None, :], 0.0).max(axis=1)

    # Moyenne des log(k e) des voisines, pondérée par la longueur de chaque contact
    log_ke = X[:, FEATURES.index("log_ke")]
    poids = A.sum(axis=1)  # contact total de chaque plaque
    log_ke_voisins = np.divide(A @ log_ke, poids, out=np.zeros_like(log_ke), where=poids > 0)

    return np.column_stack([distance, contact, puissance_voisines, danger_voisines, log_ke_voisins])


def build_features(assembly: Assembly, voisinage: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Construit les entrées du réseau : une ligne de caractéristiques par plaque.

    X = [24 caractéristiques de graph.build_graph, 5 caractéristiques de VOISINAGE].
    Les 24 premières (FEATURES) viennent du code de Fares :
      - 19 sur la plaque elle-même : taille, contacts, matériau, composants portés
        (nombre, puissance, densité), h moyen et position dans l'écoulement, nombre de Biot,
        plus petit ΔT_crit de ses composants et indicateur de danger ;
      - 5 sur tout l'assemblage, recopiées sur chaque plaque : n, puissance totale,
        nombre de composants, h0 et s0.

    Paramètres
    ----------
    assembly  : l'assemblage.
    voisinage : si faux, X ne garde que les 24 caractéristiques de FEATURES, sans les 5 de
                VOISINAGE. Sert au test « le voisinage sert-il à quelque chose ? ».

    Renvoie
    -------
    A : (n, n) matrice d'adjacence (longueurs de contact). Le réseau ne s'en sert pas ; on la
        renvoie pour garder la même interface que graph.build_graph.
    X : (n, 29) caractéristiques brutes (non standardisées), ou (n, 24) sans voisinage.
    """
    A, X = build_graph(assembly)
    if not voisinage:  # test d'ablation : seulement les caractéristiques de Fares
        return A, X
    return A, np.hstack([X, neighborhood_features(assembly, A, X)])


# Réseau
class MLPPolicy(nn.Module):
    """Réseau à deux couches cachées, appliqué à chaque plaque séparément : x_i -> L scores.

    Architecture : entrée (29) -> 64 -> 64 -> L, avec ReLU entre les couches
    (6 405 paramètres avec 29 caractéristiques et L = 5).

    Les entrées sont d'abord standardisées : (X - moyenne) / écart-type, avec la moyenne et
    l'écart-type du jeu d'entraînement (voir `set_normalization`). Ces deux vecteurs sont
    enregistrés avec les poids : on donne donc toujours au réseau les X bruts.

    Paramètres
    ----------
    in_dim    : nombre de caractéristiques par plaque (29, ou 24 sans voisinage).
    hidden    : nombre de neurones de chaque couche cachée.
    L         : nombre de niveaux de maillage (sorties du réseau).
    voisinage : vrai si le réseau attend les caractéristiques de VOISINAGE (voir `build_features`).
    """

    def __init__(self, in_dim: int, hidden: int = 64, L: int = 5, voisinage: bool = True):
        """Crée les trois couches, avec des poids tirés au hasard (graine de torch)."""
        super().__init__()
        self.L, self.voisinage = L, voisinage
        # Moyenne et écart-type des entrées : enregistrés avec les poids, mais pas appris
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, L),  # un score par niveau
        )
        # Dernière couche presque nulle : au départ, chaque niveau a une probabilité proche de 1/L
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
        scores : (n, L) une colonne par niveau, du plus fin au plus grossier.
        """
        return self.net((X - self.x_mean) / self.x_std)  # standardisation, puis réseau

    def log_probs(self, A, X: torch.Tensor) -> torch.Tensor:
        """Calcule le log des probabilités de chaque niveau pour chaque plaque (utilisé par PPO).

        Paramètres
        ----------
        A : adjacence, ignorée. Elle est acceptée pour avoir la même interface que le GNN de
            Fares (policy.GNNPolicy) ; on peut passer None.
        X : (n, in_dim) caractéristiques brutes des n plaques.

        Renvoie
        -------
        log_P : (L, n) log P[niveau, plaque].
        """
        return torch.log_softmax(self.logits(X), dim=1).T  # plus précis que log(softmax(...))

    def forward(self, A, X: torch.Tensor) -> torch.Tensor:
        """Calcule les probabilités de chaque niveau pour chaque plaque ; appelée par policy(A, X).

        Paramètres
        ----------
        A : adjacence, ignorée (même interface que le GNN ; on peut passer None).
        X : (n, in_dim) caractéristiques brutes des n plaques.

        Renvoie
        -------
        P : (L, n) la colonne i est la loi du niveau de la plaque i (elle somme à 1).
        """
        return torch.softmax(self.logits(X), dim=1).T  # .T : forme (L, n), comme le GNN


# Utilisation d'un réseau entraîné
def choose_levels(policy: MLPPolicy, assembly: Assembly) -> tuple[int, ...]:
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
             (indices dans config["niveaux"]["tailles_mm"] : 0 = le plus fin).
    """
    _, X = build_features(assembly, policy.voisinage)
    with torch.no_grad():  # pas d'apprentissage ici : inutile de garder les gradients
        P = policy(None, torch.tensor(X, dtype=torch.float32))
    return tuple(P.argmax(0).tolist())  # pour chaque plaque (colonne), le niveau le plus probable


def load_mlp(path: Path) -> MLPPolicy:
    """Recharge une politique enregistrée par src/train_mlp.py (fichier model.pt).

    Le fichier contient les poids, la standardisation et la taille du réseau : on recrée
    un réseau de la bonne taille, puis on y copie les poids.

    Paramètres
    ----------
    path : chemin du fichier, par exemple results/v3/mlp/graine_0/model.pt.

    Renvoie
    -------
    policy : la politique, prête à l'emploi (mode évaluation).
    """
    m = torch.load(path, weights_only=False)
    policy = MLPPolicy(m["in_dim"], m["hidden"], m["L"], m["voisinage"])
    policy.load_state_dict(m["state_dict"])
    return policy.eval()
