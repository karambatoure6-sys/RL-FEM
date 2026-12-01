"""T1, T4, T7, T8 : contenu des fichiers de résultats (les champs supplémentaires sont permis).

Formats attendus :
- results/bench.json : {"mesures": [{"n", "niveaux" ("F", "G", "U" ou "mixte"), "N",
  "t_maillage_s", "t_assemblage_s", "t_resolution_s"}], "exposant_tps_mesure", "r2"}
- results/calibration.json : {"graines", "n_assemblages", "n_max", "essais": [{"beta",
  "frac_tout_F", "frac_tout_U", "degenere"}], "beta_final", "degenere_final",
  "repartition_niveaux_optimaux": {"F", "G", "U"}, "echelle_err": {"min", "mediane", "max"}}
- results/train_log.csv : une ligne par itération, colonnes COLONNES_LOG au moins.
- results/train_summary.json : {"iterations", "minutes" (total, relances comprises), "arret",
  "relances", "changements_hyperparametres", "r_politique", "r_aleatoire",
  "signal_apprentissage", "entropie_fin"}
- results/eval.json : {"graines_test", "n_assemblages", "n_max_exhaustif",
  "methodes": {nom: {MESURES}}, "ecart_optimum": {nom: r(optimum) - r(nom), sous-ensemble exhaustif}}
"""

import csv
import math

import pytest

from _commun import FIGURES, RESULTS, load_cfg, load_json

COLONNES_LOG = {"iter", "r_moy", "tps", "err", "seuil", "entropie", "frac_F", "frac_G", "frac_U"}
METHODES = {"gnn", "tout_F", "tout_G", "tout_U", "aleatoire", "optimum"}
MESURES = {"r", "tps", "err", "seuil", "taux_depassements_manques", "taux_fausses_alertes",
           "justesse_verdict"}
TAUX = ("taux_depassements_manques", "taux_fausses_alertes", "justesse_verdict")


def _fini(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def test_bench():
    b = load_json("bench.json")
    m = b["mesures"]
    assert len({e["n"] for e in m}) >= 3
    assert {"F", "G", "U", "mixte"} <= {e["niveaux"] for e in m}
    for e in m:
        assert e["N"] > 0
        assert all(_fini(e[k]) and e[k] >= 0 for k in ("t_maillage_s", "t_assemblage_s", "t_resolution_s"))
    assert _fini(b["exposant_tps_mesure"]) and 0 < b["exposant_tps_mesure"] < 4
    assert 0 <= b["r2"] <= 1


def test_calibration():
    c, cfg = load_json("calibration.json"), load_cfg()
    assert c["graines"] == cfg["graines"]["calibration"]
    assert c["n_assemblages"] >= 20 and c["n_max"] <= 4
    essais = c["essais"]
    assert 1 <= len(essais) <= 3 and essais[0]["beta"] == pytest.approx(0.1)
    for e in essais:
        assert 0 <= e["frac_tout_F"] <= 1 and 0 <= e["frac_tout_U"] <= 1
        assert e["degenere"] == (max(e["frac_tout_F"], e["frac_tout_U"]) > 0.8)
    for e, suivant in zip(essais, essais[1:]):     # on n'ajuste que si c'est dégénéré (§3.3)
        assert e["degenere"]
        facteur = 1 / 3 if e["frac_tout_F"] > 0.8 else 3
        assert suivant["beta"] == pytest.approx(e["beta"] * facteur)
    assert c["beta_final"] == pytest.approx(cfg["recompense"]["beta"])
    if c["degenere_final"]:
        assert essais[-1]["degenere"] and c["beta_final"] == pytest.approx(0.1)
    else:
        assert not essais[-1]["degenere"] and c["beta_final"] == pytest.approx(essais[-1]["beta"])
    rep = c["repartition_niveaux_optimaux"]
    assert set(rep) == {"F", "G", "U"} and sum(rep.values()) == pytest.approx(1.0, abs=1e-6)
    e = c["echelle_err"]
    assert 0 <= e["min"] <= e["mediane"] <= e["max"]


def test_train():
    s, cfg = load_json("train_summary.json"), load_cfg()
    with open(RESULTS / "train_log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 10 and COLONNES_LOG <= set(rows[0])
    assert (RESULTS / "model.pt").stat().st_size > 0
    assert s["arret"] in ("fin", "budget") and s["iterations"] >= 10
    assert 0 <= s["relances"] <= 2
    assert s["minutes"] <= cfg["budget"]["minutes_entrainement"] + 10
    assert all(_fini(s[k]) for k in ("r_politique", "r_aleatoire", "entropie_fin"))
    assert s["signal_apprentissage"] == (s["r_politique"] > s["r_aleatoire"])


def test_eval():
    e, cfg = load_json("eval.json"), load_cfg()
    assert e["graines_test"] == cfg["graines"]["test"]
    assert e["n_assemblages"] >= 50 and e["n_max_exhaustif"] >= 3
    assert METHODES <= set(e["methodes"])
    for nom, v in e["methodes"].items():
        assert MESURES <= set(v), nom
        assert all(_fini(v[k]) for k in MESURES), nom
        assert all(0 <= v[k] <= 1 for k in TAUX), nom
    F = e["methodes"]["tout_F"]                     # contrôle de cohérence : tout F est la référence
    assert F["tps"] == pytest.approx(1.0) and F["err"] == pytest.approx(0.0, abs=1e-9)
    assert F["seuil"] == pytest.approx(0.0, abs=1e-9) and F["justesse_verdict"] == 1
    assert F["taux_depassements_manques"] == 0 and F["taux_fausses_alertes"] == 0
    assert METHODES - {"optimum"} <= set(e["ecart_optimum"])
    assert all(v >= -1e-9 for v in e["ecart_optimum"].values())
    for f in ("courbes_entrainement.png", "erreur_cout.png"):
        assert (FIGURES / f).stat().st_size > 0
