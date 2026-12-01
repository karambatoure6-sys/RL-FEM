"""Graphe de contact d'un assemblage : (A, X) pour la politique GNN (consignes F5, F6, §4.1).

A[i, j] = longueur du contact entre les plaques i et j [mm], 0 sans contact, diagonale nulle.
X[i]    = caractéristiques brutes de la plaque i, puis grandeurs globales de l'assemblage copiées
          dans chaque ligne. Aucune ne dépend de la numérotation des plaques ; la standardisation
          est faite par la politique (policy.GNNPolicy.set_normalization).

Unités : les longueurs géométriques sont en cm (= 10 mm) pour garder des valeurs brutes d'ordre 1 ;
les grandeurs physiques (Biot, k e) sont en SI, longueurs converties avec LENGTH_UNIT.
"""

from collections import deque

import numpy as np

from assembly import LENGTH_UNIT, Assembly
from generator import contact_length

CM = 10.0  # mm

FEATURES = [
    # propres à la plaque
    "largeur_cm", "hauteur_cm", "aire_cm2", "perimetre_cm", "bord_libre_cm",
    "degre", "contact_total_cm",
    "log_k", "e_mm", "log_ke",
    "source", "log1p_q", "puissance_W",
    "log_biot",
    # globales, copiées dans chaque ligne
    "log_h", "dT_crit_K", "puissance_totale_W", "n", "log_danger",
]


def adjacency(assembly: Assembly) -> np.ndarray:
    """Matrice d'adjacence pondérée par la longueur de contact [mm]."""
    rects = [(p.x, p.y, p.width, p.height) for p in assembly.plates]
    n = len(rects)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            c = contact_length(rects[i], rects[j]) or 0
            A[i, j] = A[j, i] = float(c)
    return A


def diameter(A: np.ndarray) -> int:
    """Plus grande distance (en nombre d'arêtes) entre deux sommets d'un graphe connexe."""
    n = len(A)
    diam = 0
    for s in range(n):
        dist = {s: 0}
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in np.flatnonzero(A[u] > 0):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        if len(dist) != n:
            raise ValueError("graphe de contact non connexe")
        diam = max(diam, max(dist.values()))
    return diam


def build_graph(assembly: Assembly) -> tuple[np.ndarray, np.ndarray]:
    """(A, X) : adjacence (n, n) et caractéristiques brutes (n, len(FEATURES))."""
    A = adjacency(assembly)
    plates = assembly.plates
    h = assembly.h
    dT_crit = assembly.T_crit - assembly.T_inf

    w = np.array([p.width for p in plates], dtype=float)
    ht = np.array([p.height for p in plates], dtype=float)
    k = np.array([p.k for p in plates])
    e = np.array([p.e for p in plates])                       # mm
    q = np.array([p.q for p in plates])                       # W/m²
    area_m2 = w * ht * LENGTH_UNIT**2
    ke = k * e * LENGTH_UNIT                                  # W/K
    perimeter = 2 * (w + ht)
    contact = A.sum(axis=1)
    power = q * area_m2
    biot = 2 * h * area_m2 / ke                               # 2 h L² / (k e), L² = aire

    own = np.column_stack([
        w / CM, ht / CM, w * ht / CM**2, perimeter / CM, (perimeter - contact) / CM,
        (A > 0).sum(axis=1), contact / CM,
        np.log(k), e, np.log(ke),
        (q > 0).astype(float), np.log1p(q), power,
        np.log(biot),
    ])
    glob = np.array([np.log(h), dT_crit, power.sum(), len(plates),
                     np.log(q.max() / (2 * h * dT_crit))])
    X = np.hstack([own, np.tile(glob, (len(plates), 1))])
    return A, X
