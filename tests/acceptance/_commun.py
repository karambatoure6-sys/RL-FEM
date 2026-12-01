"""Outils communs aux tests d'acceptation (fichier figé pour la nuit)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

CONFIG = ROOT / "config" / "nuit.json"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Graines réservées aux tests d'acceptation : disjointes des graines de la nuit.
SEEDS_ACCEPTANCE = range(10_000_000, 10_001_000)


def load_cfg() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))
