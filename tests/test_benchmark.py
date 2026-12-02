"""Vérifications de l'heuristique v3 de src/benchmark.py.

Lancer avec : uv run pytest tests/test_benchmark.py
"""

from benchmark import FIN, GROSSIER, L, MOYEN, UN_NOEUD, heuristic
from generator import generate_assembly
from graph import adjacency


def test_heuristique_suit_ses_regles():
    """Chaque plaque reçoit le niveau prévu par les 4 règles, et jamais la référence (niveau 0)."""
    for seed in range(20):
        asm = generate_assembly(seed)
        levels = heuristic(asm)
        assert len(levels) == len(asm.plates)
        assert all(0 < lv < L for lv in levels)  # jamais 1 mm : c'est la référence

        porteuses = {c.plate for c in asm.components}
        A = adjacency(asm)
        for i, (p, lv) in enumerate(zip(asm.plates, levels)):
            if i in porteuses:
                assert lv == FIN
            elif any(A[i, j] > 0 for j in porteuses):
                assert lv == MOYEN
            else:
                assert lv == (UN_NOEUD if p.k >= 50 else GROSSIER)
