# Progression de la nuit

Une entrée par tâche terminée, bloquée ou modifiée.

## Tk : titre (heure)
- Fait :
- Preuve : commande verif et dernière ligne de sa sortie
- Écarts au plan (NDxx) : quoi, pourquoi, mesure qui l'appuie

## T0 : Environnement (00:22)
- Fait : branche `nuit-ppo-gnn` créée ; consignes uploadées committées comme base ; `check_plan.py --init` (début 00:19) ; installation de torch 2.15.0+cpu (`uv add torch`) et pytest 9.2.0 (`uv add --dev pytest`).
- Preuve : `uv run python -c "import torch, skfem, gmsh, pytest" && uv run pytest -q tests/test_heat.py` → `5 passed in 0.81s`
- Écarts au plan (ND01) : T0 supposait torch et pytest installés par Fares ; ils ne l'étaient pas (`ModuleNotFoundError`). Installés avec uv, ce qui modifie `pyproject.toml` et `uv.lock`. Machine : 12 cœurs logiques, ~5,8 Go de RAM, pas de GPU (torch CPU).

## T1 : Tests préalables, temps de résolution et exposant de Tps (00:29)
- Fait : `scripts/bench.py` → `results/bench.json`. n ∈ {3, 4, 5, 6, 8}, 2 graines chacun (9 000 000+), niveaux F, G, U et 2 mélanges ; médiane de 3 appels.
- Mesures : maillage fin 0,12–0,25 s, assemblage 0,03–0,05 s, résolution 0,009–0,019 s (N_f de 3 200 à 6 400 nœuds) ; tout G : ~0,02 s au total (N ≈ N_f/18) ; tout U : ~0,01 s (13 à 37 nœuds). Évaluation de T_g aux nœuds fins : 3 à 19 ms.
- Exposant de Tps (NV03) : pente de log(t_résolution) en fonction de log(N) = **1,21** (R² 0,999) sur un même assemblage maillé de N = 301 à 19 838 nœuds ; 1,17 sur les mesures standard avec N ≥ 500 ; temps total (maillage + assemblage + résolution) : 0,95. La récompense garde 3/2, comme demandé.
- Bilan d'énergie : écart relatif max 5,5e-12 sur les 50 résolutions.
- Preuve : `uv run pytest -q tests/acceptance/test_resultats.py -k bench` → `1 passed, 3 deselected`
- Écarts au plan (ND02) : `tests/acceptance/_reference.py` modifié. `basis.probes` y était appelé en un seul bloc, ce qui alloue un tableau (2, triangles, points) : 0,78 Go et 0,53 Go pour les actions mélangées des graines 10000001 et 10000002, exactement les deux cas qui ont échoué par manque de mémoire lors du premier passage de test_env (il reste ~2,4 Go allouables sur la machine). L'appel est maintenant fait par paquets de 256 points : calcul identique, mémoire bornée (test_env : 12 passed en 6,7 s).
- Écart (ND03) : `src/env.py` n'utilise pas `probes` mais une interpolation P1 maison (localisation pièce par pièce par arbre k-d, coordonnées barycentriques), pour la même raison ; elle est vérifiée contre la référence par test_env (rel 1e-6).

## T2 : Budget, graines, plage de n et K (00:33)
- Fait : `config/nuit.json` rempli ; `scripts/graphes.py` → `results/graphes.json` ; `src/graph.py` (adjacence pondérée, diamètre, caractéristiques).
- Plage de n : [3, 6] (suggestion des consignes). Diamètres sur les 2 000 graphes d'entraînement : 1 → 14, 2 → 691, 3 → 794, 4 → 434, 5 → 67 ; **diamètre max 5, donc K = 5** (F7).
- Graines [début, fin) : entraînement [0, 2000) (jeu fixe de 2 000 assemblages, n uniforme sur 3..6 : 462/501/515/522), calibration [500000, 500030) avec n ∈ [3, 4], test [600000, 600100) avec n ∈ [3, 6] ; banc d'essai 9 000 000+ ; acceptation 10 000 000+.
- Budget : 3 000 itérations au plus, 150 min d'entraînement au plus (relances comprises), 5 processus de calcul. Mesure qui l'appuie : 60 évaluations d'actions aléatoires à n = 6 en 8,8 s sur un cœur (0,15 s chacune, références fines comprises), actions G/U ~0,02–0,03 s ; une itération (128 récompenses) prend donc ~3 s au début et < 1 s ensuite avec 5 processus et le cache. Entraînement lancé vers 00:50 → fini avant 03:30 → plus de 75 min pour T8 et T9.
- Mémoire : avec OpenBLAS par défaut (12 fils), un processus qui importe gmsh/scikit-fem engage 1 030 Mo (74 Mo utilisés) et torch 560 Mo, pour ~2,4 Go engageables sur la machine. Avec `OPENBLAS_NUM_THREADS=1` : 53 Mo (pic 143 Mo après 60 résolutions) et 188 Mo, à vitesse égale. Les scripts d'entrée fixent donc un fil BLAS (ND05).
- Preuve : `uv run pytest -q tests/acceptance/test_garde.py` → `5 passed in 2.92s`
- Écarts au plan (ND04) : champs ajoutés à `config/nuit.json` : `n_range_calibration` = [3, 4], `n_max_exhaustif` = 6, `politique` (taille cachée, activations). Le format permettait des champs supplémentaires.

## T3 : Environnement de récompense (00:34)
- Fait : `src/env.py` : `reward(assembly, levels) -> (r, Tps, Err, Seuil)` (poids lus dans config/nuit.json à chaque appel) ; `components()` renvoie aussi M_i^f, M_i^g, N, N_f (pour l'évaluation) ; `combine()` recalcule r pour d'autres poids sans nouvelle résolution (calibration). Tests propres : `tests/test_env.py` (champ affine reproduit exactement, égalité avec `probes` à 1e-10, cache, bilan d'énergie d'une action mélangée).
- Preuve : `uv run pytest -q tests/acceptance/test_env.py` → `12 passed in 6.18s` ; `tests/test_env.py` → `4 passed`.
- Écarts au plan (ND06) : le cache de T_f est indexé par l'assemblage entier (`repr` : graine, plaques, h, T_inf, T_crit) et non par la graine seule, car une même graine donne des assemblages différents selon `n_range` (test `test_cache_distingue_les_assemblages`). Cache borné à 32 assemblages par processus.
- Écart (ND07) : pour l'action tout fin, `components` renvoie directement Tps = 1, Err = 0, Seuil = 0 (c'est la référence par définition) au lieu de remailler.

## T4 : Recherche exhaustive et calibration de beta (00:36)
- Fait : `src/exhaustive.py` (`optimum`, `evaluate_all` sur les 3^n actions) ; `src/calibration.py` → `results/calibration.json` ; `src/parallel.py` (pool « spawn », un fil BLAS).
- Calibration (30 assemblages, graines [500000, 500030), n ∈ [3, 4], 48 s avec 5 processus) : **non dégénérée dès beta = 0,1** (tout F optimal : 0 %, tout U : 0 %), donc un seul essai et beta_final = 0,1 (config inchangée). Tout G est optimal dans 9/30 assemblages (30 %), cas non visé par la règle du §3.3.
- Répartition des niveaux dans les actions optimales : F 5,7 %, G 64,2 %, U 30,2 %. Écart moyen à l'optimum : tout G 0,044, tout U 0,543, tout F 0,938. r optimal : médiane −0,027 (de −0,375 à −0,005).
- Échelle de Err (action tout U) : min 0,033 K, médiane 1,41 K, max 49,7 K ; tout G : 0,004 / 0,16 / 12,9 K. Échauffement ΔT_f : 1,6 / 26 / 679 K. Corrélation entre log Err(tout U) et log ΔT_f : 0,91, ce qui confirme la limite connue (beta pèse plus sur les assemblages chauds) ; non corrigée, comme demandé.
- Preuve : `uv run pytest -q tests/acceptance/test_exhaustif.py` → `2 passed` ; `test_resultats.py -k calibration` → `1 passed, 3 deselected`.
- Écarts au plan : aucun.

## T5 : Graphe (A, X) et politique GNN (00:37)
- Fait : `src/graph.py` : `build_graph(assembly) -> (A, X)`, A = longueurs de contact [mm], X = 19 caractéristiques brutes (14 propres à la plaque, 5 globales copiées dans chaque ligne, liste `FEATURES`). `src/policy.py` : `GNNPolicy` / `make_policy(in_dim, K)`, couche de F5, msg_k et rho = MLP à une couche cachée ReLU, upd_k = MLP suivi de tanh, taille cachée 64, dernière couche de rho initialisée petite (loi presque uniforme au départ). Standardisation de X et échelle de A en tampons du module (`set_normalization`), donc la politique prend les (A, X) bruts. Tests propres : `tests/test_graph.py`.
- Preuve : `uv run pytest -q tests/acceptance/test_graph_policy.py` → `5 passed in 2.74s` ; `tests/test_graph.py` → `2 passed`.
- Choix (NV09, NV15, NV17), détaillés au rapport : longueurs géométriques en cm ; q entré sous la forme log(1 + q) (q = 0 hors de la source) ; rapport de danger entré en log ; tanh en sortie de upd_k pour borner Z, par précaution (A non normalisé est une somme sur les voisins). Vérifié après coup : il n'est pas nécessaire aux tests, car sans tanh, avec la petite initialisation de rho, min P = 0,14 sur 4 graphes × 5 initialisations (aucune probabilité nulle).
- Écarts au plan : aucun.

## T6 : PPO pour un bandit contextuel (00:39)
- Fait : `src/ppo.py` : `joint_logprob` (loi produit), `joint_logprob_from_log` (même chose depuis log P, pour l'entraînement), `advantages` (leave-one-out sur G tirages puis moyenne 0 / écart-type 1 sur le lot, eps = 1e-8), `ppo_loss` (objectif écrêté, moyenne, à minimiser).
- Preuve : `uv run pytest -q tests/acceptance/test_ppo.py` → `5 passed, 1 warning in 30.95s` (bandit synthétique appris à ≥ 80 %).
- Écarts au plan (ND08) : `tests/acceptance/test_ppo.py` n'importe pas `_commun`, donc lancé seul (sa commande verif) il ne trouvait pas `policy` (`ModuleNotFoundError`). Correction sans toucher au test : `[tool.pytest.ini_options] pythonpath = ["src"]` dans `pyproject.toml`.

## T7 : Entraînement (en cours, lancé à 00:51)
- Fait : `src/train.py` (tranches de 55 min, point de reprise toutes les 25 itérations, `--resume`, `--relance`), cache des récompenses par (graine, action) gardé dans le point de reprise, références fines sur disque (`results/cache/fine/`, partagées par les processus), PID MSYS dans `results/train.pid` (`kill -0` du hook ne marche qu'avec ce PID, vérifié). Suivi : `results/train_log.csv` (une ligne par itération), `results/train_eval.csv` (politique déterministe sur 50 assemblages d'entraînement toutes les 50 itérations).
- Test de fumée (1,5 min, 42 itérations, 1,3 s par itération) : la chaîne tourne, mais **l'entropie s'effondre** : 1,10 → 0,011 en 42 itérations, politique « tout G ».
- Réglages comparés sur 80 itérations (même graine) : bonus moyenné par plaque, (lr, entropie) = (3e-4, 0,01), (1e-4, 0,05), (1e-4, 0,1), (3e-4, 0,1) → entropie < 0,035 dès l'itération 40 dans tous les cas. Avec l'entropie de la loi jointe : (3e-4, 0,01) → 0,004 ; (3e-4, 0,1) → 0,41 à 0,58 ; (1e-4, 0,1) → 0,054.
- Écart (ND09) : le bonus d'entropie porte sur l'entropie de la loi jointe pi(.|s) = somme des entropies des plaques (moyenne sur les assemblages du lot), et non sur la moyenne par plaque. C'est l'entropie de la loi dont PPO écrête le ratio ; moyennée sur ~72 plaques, elle pesait ~40 fois moins que le terme PPO pour chaque plaque.
- Écart (ND10, permis par le §4.4 car l'entropie s'effondre) : bonus d'entropie 0,01 → **0,1** (maximum permis par test_garde), lr inchangé (3e-4). Noté dans `config/nuit.json` (`changements_hyperparametres`) et repris dans `train_summary.json`.
- Écart (ND11) : `budget.iterations` 3 000 → 5 000, car une itération prend ~1 à 1,7 s au lieu des ~3 s estimés ; le plafond de 150 min reste.
- Remarque : à l'initialisation, l'argmax de la politique est déjà « tout G » sur les 50 assemblages de suivi (r = −0,087) ; le critère « r(politique déterministe) > r(aléatoire) » serait donc rempli sans apprentissage. À garder en tête pour lire le signal d'apprentissage.
