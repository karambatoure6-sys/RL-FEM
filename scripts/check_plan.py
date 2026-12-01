#!/usr/bin/env python3
"""État du plan de nuit : dit quelle tâche faire et relance les vérifications.

  uv run python scripts/check_plan.py            état complet (relance les verif des tâches faites)
  uv run python scripts/check_plan.py --rapide   sans relancer les verif
  uv run python scripts/check_plan.py --rapport  vérifie seulement docs/rapport_nuit.md
  uv run python scripts/check_plan.py --init     à lancer une fois, juste avant de démarrer

Codes de sortie : 0 = PLAN COMPLET, 1 = PLAN INCOMPLET, 3 = ARRET (budget de temps dépassé).
Le vérificateur ne bloque jamais définitivement : toute tâche peut être marquée "bloque"
avec une raison, et après budget_total_h il répond ARRET.
"""

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "PLAN.json"
STATE = ROOT / ".nuit" / "etat.json"
RAPPORT = ROOT / "docs" / "rapport_nuit.md"


def now():
    return dt.datetime.now().astimezone()


def sh(cmd, timeout=900):
    try:
        p = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        return 124, f"délai dépassé ({timeout} s)"


def check_rapport(plan):
    """Liste des problèmes du rapport (vide si conforme)."""
    if not RAPPORT.exists():
        return ["docs/rapport_nuit.md absent"]
    lines = RAPPORT.read_text(encoding="utf-8").splitlines()
    pos, errs = [], []
    for title in plan["rapport_sections"]:
        idx = [k for k, l in enumerate(lines) if l.strip() == title]
        if not idx:
            errs.append(f"titre manquant : {title}")
        else:
            pos.append(idx[0])
    if errs:
        return errs
    if pos != sorted(pos):
        return ["sections dans le mauvais ordre"]
    sections = ["\n".join(lines[a:b]) for a, b in zip(pos, pos[1:] + [len(lines)])]
    for nv in plan["points_non_valides"]:
        if nv["id"] not in sections[2]:
            errs.append(f"section 3 : {nv['id']} absent")
    for t in plan["taches"]:
        if t["passes"] == "bloque" and t["id"] not in sections[0]:
            errs.append(f"section 1 : tâche bloquée {t['id']} non signalée")
    if not any(l.lstrip().startswith("|") for l in sections[4].splitlines()):
        errs.append("section 5 : pas de tableau d'évaluation")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--rapide", action="store_true")
    ap.add_argument("--rapport", action="store_true")
    args = ap.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))

    if args.rapport:
        errs = check_rapport(plan)
        print("\n".join(errs) or "RAPPORT CONFORME")
        return 1 if errs else 0

    if args.init:
        STATE.parent.mkdir(exist_ok=True)
        base = sh("git rev-parse HEAD")[1].strip()
        STATE.write_text(json.dumps({"debut": now().isoformat(), "base_commit": base}, indent=2))
        print(f"Début enregistré : {now():%H:%M}, commit de base {base[:8]}")
        return 0

    if not STATE.exists():
        print("ERREUR : lancer d'abord  uv run python scripts/check_plan.py --init")
        return 1
    state = json.loads(STATE.read_text())
    debut = dt.datetime.fromisoformat(state["debut"])
    restant = plan["budget_total_h"] * 60 - (now() - debut).total_seconds() / 60
    print(f"Heure {now():%H:%M} | écoulé {(now() - debut).total_seconds() / 3600:.1f} h | "
          f"restant {max(restant, 0):.0f} min")

    # Avertissements seulement : le plan n'est pas immuable, les écarts se justifient dans le rapport.
    figes = "docs/recompense.md docs/reglage_generateur.md docs/caracteristiques_assemblage.md " \
            "tests/test_heat.py tests/acceptance scripts/check_plan.py"
    modifies = sh(f"git diff --name-only {state['base_commit']} -- {figes}")[1].split()
    if modifies:
        print("AVERTISSEMENT : fichiers de référence modifiés (à justifier dans le rapport, section 1) : "
              + ", ".join(modifies))

    prochaine, complet = None, True
    for t in plan["taches"]:
        p = t["passes"]
        if p is True:
            etat = "fait"
            if not args.rapide:
                rc, out = sh(t["verif"])
                if rc != 0:
                    etat, complet = "RÉGRESSION (verif échoue)", False
                    prochaine = prochaine or t
        elif p == "bloque":
            etat = "bloquée : " + (t.get("raison") or "RAISON MANQUANTE")
            if not t.get("raison"):
                complet, prochaine = False, prochaine or t
        else:
            etat, complet = "à faire", False
            prochaine = prochaine or t
        print(f"  {t['id']:<3} {etat:<28} {t['titre']}")

    if complet:
        print("PLAN COMPLET")
        return 0
    if restant <= 0:
        print("ARRET : budget de temps dépassé. Terminer le rapport avec ce qui existe, committer, s'arrêter.")
        return 3
    if restant < plan["fin_de_nuit_min"]:
        print("MODE FIN DE NUIT : arrêter d'améliorer ; finir T8 et T9 avec ce qui existe ; "
              "marquer \"bloque\" (avec raison) ce qui reste.")
    print(f"PLAN INCOMPLET — prochaine tâche : {prochaine['id']} ({prochaine['titre']})")
    print(f"  verif : {prochaine['verif']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
