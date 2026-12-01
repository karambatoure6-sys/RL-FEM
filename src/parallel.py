"""Processus de calcul pour les résolutions.

À importer avant numpy dans les scripts d'entrée : avec ses 12 fils par défaut, OpenBLAS engage
~1 Go de mémoire par processus (53 Mo avec un seul fil, à vitesse égale ; mesure du 1er décembre).
"""

import multiprocessing as mp
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")


def make_pool(processes: int):
    """Pool de processus « spawn » (les fils héritent de l'environnement à un fil BLAS)."""
    return mp.get_context("spawn").Pool(processes)
