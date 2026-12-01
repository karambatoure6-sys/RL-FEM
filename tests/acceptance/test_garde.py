"""T2 et garde-fous permanents : valeurs figées, graines disjointes, K >= diamètre (F7)."""

import math
from collections import deque

from _commun import SEEDS_ACCEPTANCE, load_cfg, load_json
from generator import contact_length, generate_assembly


def test_recompense_figee():
    c = load_cfg()["recompense"]
    assert c["alpha"] == 1.0 and c["gamma"] == 2.0          # NV07, non ajustables
    assert c["delta_K"] == 5.0 and c["tau_K"] == 2.0        # NV06
    assert c["exposant_tps"] == 1.5                         # validé, NV03
    assert c["err_normalise_par_n"] is True                 # NV01
    assert c["seuil_normalise_par_n"] is False              # NV05
    # beta : 0,1 au départ, au plus deux facteurs 3 (§3.3), toujours le plus petit (validé)
    assert any(math.isclose(c["beta"], 0.1 * 3**k, rel_tol=1e-9) for k in range(-2, 3))
    assert c["beta"] < c["alpha"] < c["gamma"]


def test_ppo_fige():
    p = load_cfg()["ppo"]
    assert (p["B"], p["G"], p["epochs"], p["minibatch"]) == (16, 8, 4, 32)
    assert p["clip"] == 0.2 and p["grad_clip"] == 0.5
    assert 0 < p["lr"] <= 3e-3 and 0 <= p["entropie"] <= 0.1   # ajustables (§4.4)


def _plage(r) -> range:
    assert isinstance(r, list) and len(r) == 2 and r[0] < r[1], f"plage invalide : {r}"
    return range(int(r[0]), int(r[1]))


def test_graines_disjointes():
    g = load_cfg()["graines"]
    plages = [_plage(g[k]) for k in ("entrainement", "calibration", "test")] + [SEEDS_ACCEPTANCE]
    for i, a in enumerate(plages):
        for b in plages[i + 1:]:
            assert a.stop <= b.start or b.stop <= a.start, f"graines non disjointes : {a} et {b}"


def _diametre(assembly) -> int:
    rects = [(p.x, p.y, p.width, p.height) for p in assembly.plates]
    n = len(rects)
    voisins = [[j for j in range(n) if j != i and (contact_length(rects[i], rects[j]) or 0) > 0]
               for i in range(n)]
    diam = 0
    for s in range(n):
        dist = {s: 0}
        file = deque([s])
        while file:
            u = file.popleft()
            for v in voisins[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    file.append(v)
        assert len(dist) == n, "graphe de contact non connexe"
        diam = max(diam, max(dist.values()))
    return diam


def test_K_couvre_le_diametre():
    cfg = load_cfg()
    n_range = tuple(cfg["n_range"])
    seeds = _plage(cfg["graines"]["entrainement"])[:3000]
    dmax = max(_diametre(generate_assembly(n_range, s)) for s in seeds)
    declare = load_json("graphes.json")["diametre_max"]
    assert declare >= dmax, f"results/graphes.json annonce {declare}, mesuré {dmax}"
    assert cfg["K"] >= declare, f"K = {cfg['K']} < diamètre max {declare} (F7)"


def test_budget_rempli():
    cfg = load_cfg()
    lo, hi = cfg["n_range"]
    assert 2 <= lo <= hi
    b = cfg["budget"]
    assert all(v is not None for v in b.values()), f"budget incomplet : {b}"
    assert b["jeu"] in ("fixe", "au_fil")
    assert b["minutes_entrainement"] > 0 and b["iterations"] > 0 and b["processus"] >= 1
