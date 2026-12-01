"""Environnement du bandit : récompense d'une action (un niveau de maillage par plaque).

    r = -(alpha Tps + beta Err + gamma Seuil)          docs/recompense.md, §9

avec les choix de docs/consignes_nuit.md (§3.1) :
  - Tps = (N(a) / N_f)^(3/2), N = nombre de nœuds du maillage ;
  - Err = moyenne sur les pièces de E_i (NV01), E_i = moyenne de |T_f - T_g| sur les nœuds
    fins de la pièce i, un nœud d'interface étant compté dans chaque pièce qui le contient (NV04) ;
  - Seuil = somme sur les pièces de |S(M_i^g) - S(M_i^f)|, non normalisé (NV05), M_i = maximum
    nodal de T sur la pièce i, dans le maillage où T est calculé.

Les poids et (delta, tau) sont lus dans config/nuit.json. T_g est évalué aux nœuds fins par
interpolation P1 exacte (comme basis.probes de scikit-fem, mais en localisant les points pièce
par pièce avec un arbre k-d : probes compare tous les points à tous les triangles candidats,
ce qui demande plus d'un gigaoctet dès 4 plaques en maillage fin).
"""

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from skfem import solve

from assembly import Assembly
from heat import assemble_heat
from mesh import FINE, build_mesh

CONFIG = Path(__file__).resolve().parents[1] / "config" / "nuit.json"

# heat.to_skfem passe des tableaux non contigus : scikit-fem le signale à chaque résolution
logging.getLogger("skfem").setLevel(logging.ERROR)


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


@dataclass
class Solution:
    """Champ P1 calculé pour une action : nœuds [mm], triangles, T [°C], nœuds de chaque pièce."""

    nodes: np.ndarray
    triangles: np.ndarray
    piece: np.ndarray
    T: np.ndarray
    piece_nodes: list[np.ndarray]

    @property
    def maxima(self) -> np.ndarray:
        """M_i : maximum nodal de T sur chaque pièce."""
        return np.array([self.T[idx].max() for idx in self.piece_nodes])


def solve_levels(assembly: Assembly, levels) -> Solution:
    """Maille avec les niveaux donnés, assemble et résout."""
    levels = [int(lv) for lv in levels]
    mesh = build_mesh(assembly, levels)
    problem = assemble_heat(assembly, mesh)
    T = solve(problem.A, problem.b)
    piece_nodes = [np.unique(mesh.triangles[mesh.piece == i]) for i in range(len(assembly.plates))]
    return Solution(mesh.nodes, mesh.triangles, mesh.piece, T, piece_nodes)


# Référence fine : calculée une fois par assemblage
_FINE_CACHE: dict[str, Solution] = {}
_FINE_CACHE_SIZE = 32


def _key(assembly: Assembly) -> str:
    """Identifiant d'un assemblage : sa graine ne suffit pas (même graine, autre n_range)."""
    return repr(assembly)


def fine_reference(assembly: Assembly) -> Solution:
    """T_f, avec un petit cache en mémoire indexé par l'assemblage (graine et contenu)."""
    key = _key(assembly)
    if key not in _FINE_CACHE:
        if len(_FINE_CACHE) >= _FINE_CACHE_SIZE:
            _FINE_CACHE.pop(next(iter(_FINE_CACHE)))
        _FINE_CACHE[key] = solve_levels(assembly, [FINE] * len(assembly.plates))
    return _FINE_CACHE[key]


def fine_reference_disk(assembly: Assembly, cache_dir) -> Solution:
    """T_f lu sur disque s'il a déjà été calculé (par n'importe quel processus), sinon calculé
    et écrit. Seuls les nœuds, T et les nœuds de chaque pièce sont gardés (pas les triangles)."""
    path = Path(cache_dir) / f"fine_{hashlib.sha1(_key(assembly).encode()).hexdigest()[:20]}.npz"
    if path.exists():
        with np.load(path) as d:
            pieces = np.split(d["piece_nodes"], np.cumsum(d["sizes"])[:-1])
            return Solution(d["nodes"], None, None, d["T"], pieces)
    sol = fine_reference(assembly)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, nodes=sol.nodes, T=sol.T, sizes=np.array([len(p) for p in sol.piece_nodes]),
                 piece_nodes=np.concatenate(sol.piece_nodes).astype(np.int32))
    os.replace(tmp, path)
    return sol


# Interpolation P1 aux nœuds fins
def _local_coords(tri: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Coordonnées barycentriques de p dans les triangles tri (..., 3, 2) -> (..., 3)."""
    a, b, c = tri[..., 0, :], tri[..., 1, :], tri[..., 2, :]
    j00, j01 = b[..., 0] - a[..., 0], c[..., 0] - a[..., 0]
    j10, j11 = b[..., 1] - a[..., 1], c[..., 1] - a[..., 1]
    dx, dy = p[..., 0] - a[..., 0], p[..., 1] - a[..., 1]
    det = j00 * j11 - j01 * j10
    x0 = (j11 * dx - j01 * dy) / det
    x1 = (-j10 * dx + j00 * dy) / det
    return np.stack([1.0 - x0 - x1, x0, x1], axis=-1)


def _interpolate_in(nodes, triangles, values, points, k=8):
    """Valeurs du champ P1 (nodes, triangles, values) aux points, tous dans le maillage."""
    tri = nodes[triangles]                                  # (M, 3, 2)
    k = min(k, len(triangles))
    cand = cKDTree(tri.mean(axis=1)).query(points, k)[1].reshape(len(points), k)
    lam = _local_coords(tri[cand], points[:, None, :])      # (P, k, 3)
    best = lam.min(axis=2).argmax(axis=1)                   # le triangle le plus « intérieur »
    rows = np.arange(len(points))
    chosen, lam_best = cand[rows, best], lam[rows, best]

    lost = np.flatnonzero(lam_best.min(axis=1) < -1e-9)    # pas trouvé parmi les k voisins
    if len(lost):
        chunk = max(1, 2_000_000 // len(triangles))
        for s in range(0, len(lost), chunk):
            idx = lost[s:s + chunk]
            lam_all = _local_coords(tri[None, :, :, :], points[idx, None, :])   # (p, M, 3)
            b = lam_all.min(axis=2).argmax(axis=1)
            chosen[idx], lam_best[idx] = b, lam_all[np.arange(len(idx)), b]
    return (lam_best * values[triangles[chosen]]).sum(axis=1)


def interpolate_on(sol: Solution, ref: Solution) -> np.ndarray:
    """T de `sol` évalué aux nœuds de `ref`, pièce par pièce (les deux maillages ont les
    mêmes plaques, donc un nœud de la pièce i de ref est dans les triangles de la pièce i de sol)."""
    out = np.empty(len(ref.nodes))
    for i, idx in enumerate(ref.piece_nodes):
        out[idx] = _interpolate_in(sol.nodes, sol.triangles[sol.piece == i], sol.T, ref.nodes[idx])
    return out


# Récompense
def danger(T, T_crit: float, delta: float, tau: float):
    """S(T) = sigma((T - (T_crit - delta)) / tau), docs/recompense.md §6.1."""
    return expit((np.asarray(T) - (T_crit - delta)) / tau)


def components(assembly: Assembly, levels, ref: Solution | None = None, cfg: dict | None = None) -> dict:
    """Les trois termes de la pénalité et ce qui sert à l'évaluation (M_i^f, M_i^g, N)."""
    c = (cfg or load_config())["recompense"]
    ref = ref if ref is not None else fine_reference(assembly)
    levels = [int(lv) for lv in levels]
    n = len(assembly.plates)
    Mf = ref.maxima
    if all(lv == FINE for lv in levels):            # l'action de référence, par définition
        return {"tps": 1.0, "err": 0.0, "seuil": 0.0, "Mf": Mf, "Mg": Mf.copy(),
                "N": len(ref.nodes), "N_f": len(ref.nodes)}

    sol = solve_levels(assembly, levels)
    tps = (len(sol.nodes) / len(ref.nodes)) ** c["exposant_tps"]
    Tg = interpolate_on(sol, ref)
    E = np.array([np.abs(ref.T[idx] - Tg[idx]).mean() for idx in ref.piece_nodes])
    err = float(E.mean()) if c["err_normalise_par_n"] else float(E.sum())
    Mg = sol.maxima
    S = lambda T: danger(T, assembly.T_crit, c["delta_K"], c["tau_K"])  # noqa: E731
    seuil = float(np.abs(S(Mg) - S(Mf)).sum())
    if c["seuil_normalise_par_n"]:
        seuil /= n
    return {"tps": float(tps), "err": err, "seuil": seuil, "Mf": Mf, "Mg": Mg,
            "N": len(sol.nodes), "N_f": len(ref.nodes)}


def combine(tps: float, err: float, seuil: float, cfg: dict | None = None) -> float:
    """r = -(alpha Tps + beta Err + gamma Seuil)."""
    c = (cfg or load_config())["recompense"]
    return -(c["alpha"] * tps + c["beta"] * err + c["gamma"] * seuil)


def components_task(args) -> list[tuple]:
    """Pour un pool : args = (assembly, actions, cache_dir) -> [(tps, err, seuil, Mg), ...],
    une seule référence fine pour toutes les actions de l'assemblage."""
    assembly, actions, cache_dir = args
    cfg = load_config()
    ref = fine_reference_disk(assembly, cache_dir) if cache_dir else fine_reference(assembly)
    out = []
    for a in actions:
        d = components(assembly, a, ref=ref, cfg=cfg)
        out.append((d["tps"], d["err"], d["seuil"], tuple(float(m) for m in d["Mg"])))
    return out


def reward(assembly: Assembly, levels) -> tuple[float, float, float, float]:
    """(r, Tps, Err, Seuil) de l'action `levels` sur `assembly`."""
    cfg = load_config()
    d = components(assembly, levels, cfg=cfg)
    return combine(d["tps"], d["err"], d["seuil"], cfg), d["tps"], d["err"], d["seuil"]
