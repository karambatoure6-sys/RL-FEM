"""Comparaison des choix de maillage sur le problème v3 : temps de calcul, erreur, coût mémoire.

Problème v3 (Fares, branche complexification-modele) : 10 à 12 plaques, chauffées par de petits
composants posés sur certaines plaques (chacun avec sa puissance et sa température critique
T_crit), refroidies par de l'air dont le coefficient d'échange h(s) décroît le long de
l'écoulement. Chaque plaque reçoit un des L = 5 niveaux de maillage de config/v3.json :
1 mm, 2 mm, 4 mm, 8 mm ou « un nœud ». Le niveau 0 (1 mm partout) est la référence.

Pour chaque assemblage tiré et chaque choix (un niveau par plaque) :
  1. on maille avec `build_mesh` ;
  2. on résout la chaleur stationnaire en P1 avec le solveur v3 de Fares (src/heat.py) ;
  3. on compare à la référence : erreur sur le champ, température max de chaque composant,
     verdict « le composant dépasse-t-il T_crit ? », et récompense r de Fares (src/env.py).

Équation sur chaque plaque (convection sur les deux faces et par la tranche du bord extérieur) :
    -div(k e grad T) + 2 h(s) (T - T_inf) = q,   q = puissance des composants par unité d'aire

Lancer depuis la racine du projet :  uv run python src/benchmark.py
Résultats : results/v3/benchmark.csv (détail) et results/v3/benchmark_resume.csv (moyennes).
"""

import csv
import time
import tracemalloc
from pathlib import Path

import numpy as np
from skfem import solve

import env
from assembly import Assembly
from config import load_config, results_dir
from generator import generate_assembly
from graph import adjacency
from heat import assemble_heat
from mesh import REFERENCE_LEVEL, build_mesh, level_names, level_sizes

# Niveaux de maillage (indices dans config["niveaux"]["tailles_mm"] = [1, 2, 4, 8, 1000] mm)
SIZES = level_sizes()                # taille de maille de chaque niveau [mm]
L = len(SIZES)                       # nombre de niveaux
FIN = SIZES.index(2.0)               # 2 mm : le plus fin après la référence (1 mm)
MOYEN = SIZES.index(4.0)             # 4 mm
GROSSIER = SIZES.index(8.0)          # 8 mm
UN_NOEUD = L - 1                     # taille plus grande que le domaine : « un nœud »


# Solveur
def solve_heat(assembly: Assembly, levels) -> tuple[env.Solution, int, dict]:
    """Maille et résout l'équation de la chaleur, en mesurant le coût de chaque étape.

    Le temps de maillage (Gmsh) et le temps de résolution (assemblage + solveur) sont mesurés
    séparément. Le pic mémoire est mesuré par `tracemalloc` pendant la résolution seulement :
    il ne voit que les allocations Python et numpy, pas celles de Gmsh ni de la factorisation
    creuse (code C).

    Paramètres
    ----------
    assembly : l'assemblage (plaques, composants, écoulement).
    levels   : niveau de chaque plaque (0 = 1 mm, ..., L - 1 = un nœud).

    Renvoie
    -------
    sol  : la solution (nœuds, triangles, plaque de chaque triangle, température T aux nœuds).
    nnz  : nombre de coefficients non nuls de la matrice résolue.
    cout : temps de maillage t_mesh [s], de résolution t_solve [s], pic mémoire peak_mb [Mo].
    """
    t0 = time.perf_counter()
    mesh = build_mesh(assembly, list(levels), SIZES)
    t1 = time.perf_counter()

    tracemalloc.start()  # suivi mémoire limité à la résolution
    problem = assemble_heat(assembly, mesh)
    T = solve(problem.A, problem.b)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t2 = time.perf_counter()

    sol = env.Solution(mesh.nodes, mesh.triangles, mesh.piece, T)
    return sol, problem.A.nnz, {"t_mesh": t1 - t0, "t_solve": t2 - t1, "peak_mb": peak / 1e6}


def compare(assembly: Assembly, sol: env.Solution, ref: env.Reference) -> tuple[float, np.ndarray]:
    """Compare une solution à la référence, comme la récompense de Fares (src/env.py).

    Paramètres
    ----------
    assembly : l'assemblage.
    sol      : la solution à comparer.
    ref      : la référence (tout au niveau 0), donnée par env.make_reference.

    Renvoie
    -------
    err_K : erreur moyenne [K] : pour chaque plaque, moyenne de |T_ref - T| sur ses nœuds de
            référence, puis moyenne sur les plaques ;
    Mg    : (m,) température maximale de chaque composant avec cette solution [°C].
    """
    Tg = env.interpolate_on(sol, ref)  # T de la solution, aux nœuds du maillage de référence
    err_K = float(np.mean([np.abs(ref.T[idx] - Tg[idx]).mean() for idx in ref.piece_nodes]))
    return err_K, env.component_maxima(assembly, sol, ref.comp_nodes, Tg)


# Choix de maillage : assemblage -> un niveau par plaque
def heuristic(assembly: Assembly) -> tuple[int, ...]:
    """Choix de maillage heuristique, écrit à la main (base de comparaison pour le RL).

    Règles, appliquées dans cet ordre pour chaque plaque :
      1. les plaques qui portent un composant                 -> FIN (2 mm)
         (c'est là que la chaleur entre et qu'on compare la température à T_crit) ;
      2. les plaques qui touchent une plaque à composant      -> MOYEN (4 mm)
         (la chaleur y passe encore avec de forts gradients) ;
      3. les autres plaques bonnes conductrices (k >= 50)     -> UN_NOEUD
         (température quasi uniforme loin des composants) ;
      4. toutes les autres plaques                            -> GROSSIER (8 mm).
    Le niveau 0 (1 mm) n'est jamais utilisé : c'est la référence, trop coûteuse.

    Paramètres
    ----------
    assembly : l'assemblage à mailler.

    Renvoie
    -------
    levels : niveau choisi pour chaque plaque, dans l'ordre de `assembly.plates`.
    """
    porteuses = {c.plate for c in assembly.components}  # plaques qui portent un composant
    A = adjacency(assembly)                             # A[i, j] > 0 : les plaques i et j se touchent
    levels = []
    for i, p in enumerate(assembly.plates):
        if i in porteuses:
            levels.append(FIN)        # règle 1 : porte un composant
        elif any(A[i, j] > 0 for j in porteuses):
            levels.append(MOYEN)      # règle 2 : touche une plaque à composant
        elif p.k >= 50:
            levels.append(UN_NOEUD)   # règle 3 : bon conducteur
        else:
            levels.append(GROSSIER)   # règle 4 : le reste
    return tuple(levels)


# Tous les choix de maillage comparés : nom -> fonction (assemblage, rng) -> niveaux.
# "tout 1 mm" (la référence) reste en premier.
POLICIES = {
    **{f"tout {name}": (lambda a, rng, lv=lv: tuple([lv] * len(a.plates)))
       for lv, name in enumerate(level_names(SIZES))},
    "aléatoire": lambda a, rng: tuple(rng.integers(L, size=len(a.plates)).tolist()),
    "heuristique": lambda a, rng: heuristic(a),
}


# Colonnes du CSV détaillé ; METRICS = celles qu'on moyenne dans le résumé
COLUMNS = ["seed", "politique", "n_plaques", "n_composants", "niveaux", "t_maillage_s", "t_solveur_s",
           "noeuds", "non_zeros", "pic_memoire_mo", "err_moy_K", "err_relative", "err_composants_K",
           "decisions_fausses", "recompense"]
METRICS = COLUMNS[5:]


def benchmark(seeds, cfg: dict) -> list[dict]:
    """Évalue tous les choix de maillage de `POLICIES` sur plusieurs assemblages.

    Pour chaque graine, on génère un assemblage, on calcule la référence (tout au niveau 0),
    puis on applique chaque choix de maillage et on le compare à la référence :
      - err_moy_K         : erreur moyenne sur le champ de température [K] (voir `compare`) ;
      - err_relative      : err_moy_K / (max T_ref - T_inf), c.-à-d. rapportée à
                            l'échauffement maximal (c'est le terme Err de la récompense) ;
      - err_composants_K  : plus grand écart |M_j - M_j_ref| sur les composants [K] ;
      - decisions_fausses : nombre de composants dont le verdict « M_j > T_crit,j »
                            diffère de celui de la référence ;
      - recompense        : r = -(alpha Tps + beta Err + gamma Seuil), poids de config/v3.json.

    Paramètres
    ----------
    seeds : graines des assemblages (ex. range(10)). Même graine = même assemblage.
    cfg   : configuration (config/v3.json) : générateur et poids de la récompense.

    Renvoie
    -------
    rows : une ligne (dict) par couple (assemblage, choix de maillage), avec les
           clés de `COLUMNS`. Prêt à être écrit par `write_csv`.
    """
    rc = cfg["recompense"]
    rows = []
    for seed in seeds:
        assembly = generate_assembly(seed, cfg["generateur"])
        rng = np.random.default_rng(seed)  # pour le choix aléatoire, reproductible
        ref = env.make_reference(assembly, SIZES)
        info = ref.info(assembly)          # N_f, échauffement, M_j de référence, T_crit,j
        for name, policy in POLICIES.items():
            levels = policy(assembly, rng)
            sol, nnz, cout = solve_heat(assembly, levels)
            if all(lv == REFERENCE_LEVEL for lv in levels):  # la référence elle-même : aucune erreur
                err_K, Mg = 0.0, ref.Mf.copy()
            else:
                err_K, Mg = compare(assembly, sol, ref)
            tps, err, seuil = env.reward_terms(len(sol.nodes), err_K, Mg, info, rc)
            rows.append({
                "seed": seed,
                "politique": name,
                "n_plaques": len(levels),
                "n_composants": len(assembly.components),
                "niveaux": "".join(str(lv) for lv in levels),  # un chiffre par plaque, 0 = 1 mm
                "t_maillage_s": cout["t_mesh"],
                "t_solveur_s": cout["t_solve"],
                "noeuds": len(sol.nodes),
                "non_zeros": nnz,
                "pic_memoire_mo": cout["peak_mb"],
                "err_moy_K": err_K,
                "err_relative": float(err),
                "err_composants_K": float(np.abs(Mg - info.Mf).max()),  # pire composant
                # verdicts « dépasse T_crit ? » différents de la référence
                "decisions_fausses": int(np.sum((Mg > info.T_crit) != (info.Mf > info.T_crit))),
                "recompense": float(env.combine(tps, err, seuil, rc)),
            })
        print(f"assemblage {seed} terminé")
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Calcule la moyenne de chaque métrique par choix de maillage.

    Paramètres
    ----------
    rows : lignes produites par `benchmark`.

    Renvoie
    -------
    summary : une ligne par choix de maillage, avec "politique", "n_assemblages"
              (nombre de lignes moyennées) et la moyenne de chaque colonne
              de `METRICS`.
    """
    summary = []
    for name in POLICIES:
        rs = [r for r in rows if r["politique"] == name]  # lignes de ce choix de maillage
        summary.append({"politique": name, "n_assemblages": len(rs),
                        **{m: float(np.mean([r[m] for r in rs])) for m in METRICS}})
    return summary


def write_csv(rows: list[dict], path: Path) -> None:
    """Écrit une liste de dictionnaires dans un fichier CSV (UTF-8).

    Les noms de colonnes sont les clés de la première ligne. Le dossier
    parent est créé s'il n'existe pas ; un fichier existant est écrasé.

    Paramètres
    ----------
    rows : lignes à écrire (toutes avec les mêmes clés).
    path : chemin du fichier CSV.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# Programme principal : 10 assemblages, résultats dans results/v3/
if __name__ == "__main__":
    cfg = load_config()
    rows = benchmark(range(10), cfg)
    out = results_dir(cfg)
    write_csv(rows, out / "benchmark.csv")                   # détail
    write_csv(summarize(rows), out / "benchmark_resume.csv")  # moyennes par choix de maillage
    print(f"Résultats écrits dans {out / 'benchmark.csv'} et {out / 'benchmark_resume.csv'}")
