# Nuit PPO-GNN (IFT 6162) : règles pour Claude Code

Consignes complètes : `docs/consignes_nuit.md` (à lire en entier au début). Plan exécutable : `PLAN.json`.

## Principe : avancer plutôt que rester bloqué
Le plan n'est pas immuable. Fares préfère que tu continues en t'écartant d'un détail plutôt que
de rester bloqué parce qu'un point ne peut pas être respecté à la lettre.
- Si une tâche, un test d'acceptation, une interface ou un format ne tient pas (test faux,
  hypothèse fausse sur le code, temps insuffisant) : choisis l'option la plus simple qui respecte
  l'esprit des consignes, applique-la, et continue.
- Tu peux corriger un test d'acceptation manifestement faux, découper ou réordonner une tâche,
  ou marquer une tâche `"passes": "bloque"` avec une `raison`.
- Chaque écart reçoit un identifiant NDxx dans `PROGRESS.md` puis dans le rapport (section 1 et
  section 3), avec la raison et la mesure qui l'appuie. Un écart non signalé est le seul vrai problème.
- Ne t'arrête jamais pour attendre une réponse : personne ne répondra avant le matin.

## Ce qui reste à respecter
- Les points marqués VALIDÉ PAR FARES dans les consignes : formules de la récompense, exposant 3/2,
  beta le plus petit des poids, PPO, loi produit, GNN équivariant, K >= diamètre. S'en écarter
  seulement si c'est impossible, et le mettre en tête des alertes.
- Ne pas modifier la récompense, beta (hors calibration §3.3) ni le jeu de test pour améliorer les
  chiffres. Battre les bases de comparaison n'est pas un critère de fin : on mesure et on rapporte.
- Ne pas pousser, ne pas toucher `main`. Ne pas modifier les documents existants de `docs/`.

## Boucle de travail
1. `uv run python scripts/check_plan.py --rapide` : indique la prochaine tâche.
2. Faire cette tâche.
3. Lancer sa commande `verif` et afficher la sortie.
4. Si elle passe : `"passes": true` dans PLAN.json, une entrée dans PROGRESS.md, un commit `Tk: ...`.
5. Revenir en 1. Avant de t'arrêter : `uv run python scripts/check_plan.py` (version complète).

## Interfaces prévues (utilisées par tests/acceptance/, modifiables si elles gênent : le noter)
- `src/env.py` : `reward(assembly, levels) -> (r, Tps, Err, Seuil)`, poids lus dans `config/nuit.json`.
- `src/exhaustive.py` : `optimum(assembly) -> (levels, r)`.
- `src/graph.py` : `build_graph(assembly) -> (A, X)` en numpy, caractéristiques brutes.
- `src/policy.py` : `make_policy(in_dim, K)`, attribut `K`, `forward(A, X) -> P` de forme (3, n).
- `src/ppo.py` : `joint_logprob(P, levels)`, `advantages(R)` (R de forme B x G),
  `ppo_loss(logp_new, logp_old, adv, clip)` (moyenne sur les échantillons, à minimiser).
- Assemblages d'entraînement : `generate_assembly(tuple(n_range), graine)`.
- Formats des résultats : docstring de `tests/acceptance/test_resultats.py`.

## Calculs longs
- Entraînement par tranches de 60 min au plus, checkpoint à chaque tranche, reprise avec `--resume`.
- Lancer chaque tranche avec l'option arrière-plan de l'outil Bash (pas `nohup ... &`) et écrire
  le PID dans `results/train.pid`. Pendant ce temps, écrire et tester `src/evaluate.py`.

## Fin de nuit
Quand `check_plan.py` affiche `MODE FIN DE NUIT` : finir T8 et T9 avec ce qui existe.
Quand il affiche `ARRET` : committer et s'arrêter.
