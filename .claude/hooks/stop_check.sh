#!/usr/bin/env bash
# Hook Stop : relance Claude tant que le plan est incomplet. Ne bloque jamais indéfiniment.
cd "$CLAUDE_PROJECT_DIR" || exit 0
cat > /dev/null
# Entraînement en cours : laisser le tour finir (/goal réveille Claude à la fin du processus).
if [ -f results/train.pid ] && kill -0 "$(cat results/train.pid)" 2>/dev/null; then exit 0; fi
out=$(timeout 1500 uv run python scripts/check_plan.py 2>&1); rc=$?
if [ "$rc" -eq 1 ]; then
  printf '%s\n' "$out" | tail -n 20 >&2
  echo "Si un point bloque, applique l'option la plus simple, note-la (NDxx) et continue." >&2
  exit 2
fi
exit 0   # complet (0), ARRET (3), ou erreur du vérificateur : on laisse s'arrêter
