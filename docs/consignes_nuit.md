# Consignes pour Claude Code : politique GNN entraînée par PPO (projet IFT 6162)

> **Règle de lecture, à respecter strictement.**
> Seuls les points marqués **[✔ VALIDÉ PAR FARES]** ont été décidés ou validés par Fares.
> Tout ce qui porte la marque **[⚠ NON VALIDÉ PAR FARES]** vient de Claude (la conversation avec Fares) ou est laissé à ton choix. Fares ne l'a pas validé et n'en a pas forcément connaissance.
> Une marque placée dans le titre d'une section vaut pour toute la section, sauf mention contraire à l'intérieur.
> Dans ton rapport, **liste à part tous les points non validés que tu as appliqués ou choisis**, pour que Fares les relise.

Ce document a été rédigé le 30 novembre 2026. Il est prévu pour une exécution sans surveillance pendant la nuit.

## 0. Les marques utilisées

- **[✔ VALIDÉ PAR FARES]** : décidé ou validé par Fares. Ne pas modifier. Si un point est impossible à respecter, s'arrêter sur ce point, l'expliquer dans le rapport et passer à la suite.
- **[⚠ NON VALIDÉ PAR FARES — choix de Claude]** : Fares a délégué la décision à Claude, qui l'a fixée ici. Fares n'a pas validé ce choix. Appliquer tel quel. Quand un ajustement est permis, la règle est donnée. Noter tout changement dans le rapport.
- **[⚠ NON VALIDÉ PAR FARES — à choisir par Claude Code]** : Fares a délégué ce choix à Claude Code. Le choix lui-même n'est pas validé. Le justifier dans le rapport, avec les mesures qui l'appuient.

Deux règles générales **[⚠ NON VALIDÉ PAR FARES — règles proposées par Claude]** :

- si un cas n'est pas couvert, choisir l'option la plus simple qui respecte les points validés, et la noter dans le rapport ;
- c'est le code du dépôt qui fait foi : si une description ci-dessous ne correspond pas au code (noms de fonctions, plages du générateur), suivre le code et signaler l'écart.

## 1. Contexte et notations

Dépôt : `hadFares/RL-FEM`. Lire d'abord `docs/recompense.md`, `docs/reglage_generateur.md` et `docs/caracteristiques_assemblage.md`, puis le code de `src/`.

Le problème : on considère un assemblage plan de plaques rectangulaires en contact. Une des plaques porte une source de chaleur, et l'ensemble est refroidi par convection. On résout l'équation de la chaleur stationnaire par éléments finis P1 (scikit-fem). Une politique choisit pour chaque plaque un niveau de maillage, puis on fait une seule résolution. Le but est d'aller plus vite que le maillage fin uniforme, tout en gardant le bon verdict à la question « chaque pièce reste-t-elle sous $T_{\mathrm{crit}}$ ? ».

Notations :

- $s$ : un assemblage (objet `Assembly`). $n$ : son nombre de plaques.
- $a = (a_1, \dots, a_n)$ : l'action, avec $a_i \in \{\mathrm F, \mathrm G, \mathrm U\}$, soit `FINE`, `COARSE`, `ONE_NODE` (valeurs 0, 1, 2 dans `src/mesh.py`). Il y a $3^n$ actions possibles.
- $r(s, a)$ : la récompense.
- $P(s; w) \in \mathbb R^{3 \times n}$ : la colonne $i$ est la loi du niveau de la plaque $i$. Les lignes sont rangées dans l'ordre 0, 1, 2 des constantes de `mesh.py`.
- $\pi_w(a \mid s) = \prod_i P_{a_i, i}(s; w)$ : la politique, de paramètres $w$.

Code existant à réutiliser :

- `generator.generate_assembly(n_range, seed)` : assemblage connexe. Une même graine redonne le même assemblage.
- `generator.contact_length(a, b)` : longueur du bord commun de deux rectangles `(x, y, w, h)`.
- `mesh.build_mesh(assembly, levels)` et `mesh.check_contacts`.
- `heat.assemble_heat(assembly, mesh)`, puis `skfem.solve(problem.A, problem.b)`. `heat.heat_balance` fournit un test par bilan d'énergie.

## 2. Décisions de Fares [✔ VALIDÉ PAR FARES]

Les quelques ajouts de Claude glissés dans cette section sont marqués un par un.

**F1. Décision en une fois.** Les niveaux de toutes les plaques sont choisis en une seule fois, puis on fait une seule résolution. C'est un bandit contextuel : une seule étape, sans actualisation.

**F2. Récompense.** $r = -(\alpha\,\mathrm{Tps} + \beta\,\mathrm{Err} + \gamma\,\mathrm{Seuil})$, avec les définitions de `docs/recompense.md` (§9). $\beta$ est le plus petit des trois coefficients. Fares a demandé de « normaliser par le nombre de plaques ».

> **[⚠ NON VALIDÉ PAR FARES — interprétation de Claude]** Fares a dit « normaliser par le nombre de plaques » en réponse à une question sur la normalisation de Err. Claude l'a appliqué à Err seulement :
> $$\mathrm{Err}(a) = \frac{1}{n} \sum_{i=1}^n E_i(a).$$
> Seuil n'est pas normalisé (§3.1). Fares en a été informé après coup, mais ne l'a pas validé explicitement.

**F3. Algorithme : PPO.** La politique est stochastique pendant l'entraînement. Au déploiement, on prend l'action la plus probable.

**F4. Loi produit.** $\pi_w(a \mid s) = \prod_i P_{a_i, i}(s; w)$. Une loi autorégressive est prévue en repli si l'entraînement se bloque.

> **[⚠ NON VALIDÉ PAR FARES — choix de Claude]** Ne pas implémenter la loi autorégressive cette nuit. Signaler dans le rapport si l'entraînement semble bloqué pour cette raison.

Conséquence mathématique, présentée à Fares : avec la loi produit, l'action la plus probable s'obtient plaque par plaque, $a_i^\star = \arg\max_c P_{c,i}(s; w)$. Il n'est pas nécessaire de parcourir les $3^n$ actions.

**F5. Réseau : un GNN à passage de messages.**

- Graphe : un sommet par plaque (son numéro est son indice dans `assembly.plates`) et une arête par contact. Les contacts par un coin sont exclus par construction (`MIN_CONTACT` dans le générateur).
- La matrice d'adjacence est pondérée par la longueur de contact : $A_{ij}$ vaut la longueur du contact entre $i$ et $j$, $A_{ij} = 0$ s'il n'y a pas de contact, et $A_{ii} = 0$. Elle est symétrique. La mise à l'échelle des longueurs n'est pas validée (§5.6).
- Couche $k$, pour $k = 1, \dots, K$, avec deux MLP propres à la couche :
  $$Z^{(k)} = \mathrm{upd}_k\big(\big[\, Z^{(k-1)} \;\; A\,\mathrm{msg}_k(Z^{(k-1)}) \,\big]\big), \qquad Z^{(0)} = X.$$
  $\mathrm{msg}_k$ et $\mathrm{upd}_k$ s'appliquent ligne par ligne, et $[\cdot \;\; \cdot]$ désigne la concaténation par colonnes.
- Sortie : un MLP $\rho$, commun à tous les sommets, envoie $z_i^{(K)}$ sur 3 scores. Un softmax appliqué à chaque sommet donne la colonne $i$ de $P$.
- Les entrées ne contiennent aucune information sur la numérotation des plaques (pas d'indice de plaque dans $x_i$). Le réseau doit rester équivariant : permuter les plaques doit simplement permuter les colonnes de $P$.

**F6. Données de sommet.** On met dans chaque $x_i$ tout ce qui est utile. Les grandeurs globales de l'assemblage sont copiées dans chaque $x_i$, comme une partie commune à tous les sommets. La liste précise des grandeurs n'est pas validée (§4.1).

**F7. Profondeur.** $K$ doit être au moins égal au plus grand diamètre des graphes d'entraînement. Le diamètre d'un graphe est la plus grande distance, en nombre d'arêtes, entre deux de ses sommets. Fares veut garder ce diamètre petit.

**F8. Nombre de plaques variable** à l'entraînement, ce que le GNN permet.

**F9. Budget de calcul** : choisi par Claude Code après des tests préalables (§5).

**F10. Ligne de base de PPO** : « la plus simple ». Le choix concret n'est pas validé (§4.3).

**F11. Délégations.** Fares a délégué l'architecture et l'implémentation à Claude Code, et le détail de la récompense ainsi que les hyperparamètres d'entraînement à Claude.

## 3. Récompense : détails

### 3.1 Formules

- $\mathrm{Tps}(a) = (N(a)/N_f)^{3/2}$, comme dans `recompense.md` **[✔ VALIDÉ PAR FARES]**.
  **[⚠ NON VALIDÉ PAR FARES — choix de Claude]** Garder l'exposant $3/2$ pendant toute la nuit. Le mesurer (§5.1) et indiquer la valeur mesurée dans le rapport, sans modifier la récompense.
- Err : voir F2.
  **[⚠ NON VALIDÉ PAR FARES — choix de Claude]** Un nœud d'interface est compté dans chacune des pièces qui le contiennent, ce qui suit la définition pièce par pièce et reste le plus simple. `recompense.md` laissait ce point ouvert.
- $\mathrm{Seuil}(a) = \sum_i |S(M_i^g) - S(M_i^f)|$, comme dans `recompense.md` **[✔ VALIDÉ PAR FARES]**.
  **[⚠ NON VALIDÉ PAR FARES — choix de Claude]** Seuil n'est pas normalisé par $n$. Détecter les dépassements est l'objectif central : un dépassement manqué doit coûter autant quel que soit $n$.
- $S(T) = \sigma\big((T - (T_{\mathrm{crit}} - \delta))/\tau\big)$, comme dans `recompense.md` **[✔ VALIDÉ PAR FARES]**.
  **[⚠ NON VALIDÉ PAR FARES — choix de Claude]** $\delta = 5$ K et $\tau = 2$ K. Ce sont les valeurs d'exemple de `recompense.md`, qui les laissait à régler.

### 3.2 Poids

$\beta$ est le plus petit des trois **[✔ VALIDÉ PAR FARES]**.

**[⚠ NON VALIDÉ PAR FARES — choix de Claude]** $\alpha = 1$, $\gamma = 2$, $\beta = 0{,}1\ \mathrm K^{-1}$.

Justification :

- $\mathrm{Tps} \in \,]0, 1]$, et vaut 1 quand tout est fin. Donc $P(\text{tout fin}) = \alpha = 1$, et le terme de temps ne peut jamais faire gagner plus que $\alpha$.
- Le tableau du §6.4 de `recompense.md` donne un dépassement manqué typique : $M_i^f = T_{\mathrm{crit}} + 2$ K et $M_i^g = T_{\mathrm{crit}} - 10$ K. Il coûte $0{,}89\,\gamma \approx 1{,}78$. Toute action qui commet une telle erreur a donc une pénalité d'au moins $1{,}78 > 1 = P(\text{tout fin})$ : elle est pire que « tout fin ».
- On a bien $\beta < \alpha < \gamma$. Avec cette valeur de $\beta$, une erreur moyenne de 1 K par plaque coûte 0,1, soit 10 % du coût de « tout fin ».

### 3.3 Contrôle de calibration, avant l'entraînement [⚠ NON VALIDÉ PAR FARES — choix de Claude]

Fares sait seulement qu'un contrôle de dégénérescence est prévu, et que seul $\beta$ peut être ajusté. Le détail ci-dessous n'est pas validé.

Sur une trentaine d'assemblages avec $n \leq 4$ (graines réservées à cet usage), calculer les $3^n$ récompenses et l'optimum exhaustif. On dit que le problème est dégénéré si une même action uniforme (tout F ou tout U) est optimale dans plus de 80 % des assemblages. Dans ce cas :

- si « tout F » domine, diviser $\beta$ par 3 ; si « tout U » domine, multiplier $\beta$ par 3, sans dépasser $\alpha$ ;
- faire au plus deux ajustements, sans toucher à $\alpha$ ni à $\gamma$ ;
- si le problème reste dégénéré, revenir aux valeurs par défaut, continuer, et le signaler en tête du rapport.

Indiquer aussi dans le rapport la répartition des niveaux dans les actions optimales, et l'échelle de Err d'un assemblage à l'autre (point 2 de la liste « À vérifier » du §9 de `recompense.md`).

Limite connue, signalée par Claude : diviser par $n$ n'enlève pas la dépendance de Err à la puissance de la source, puisque Err est en kelvins. $\beta$ pèse donc plus sur les assemblages chauds. Ne pas corriger cette nuit, mais mesurer l'effet.

## 4. Politique et entraînement [⚠ NON VALIDÉ PAR FARES — choix de Claude]

Seuls les principes rappelés en section 2 sont validés (F3, F5, F6, F10). Tout le détail de cette section est un choix de Claude.

### 4.1 Contenu de $x_i$ (précise F6)

Fares a été informé de l'ajout du nombre de Biot, de $\Delta T_{\mathrm{crit}}$, du rapport de danger, et de l'exclusion des coordonnées absolues. Il n'a pas validé la liste.

Grandeurs propres à la plaque $i$. Les longueurs sont converties en mètres avec `heat.LENGTH_UNIT` quand elles entrent dans une grandeur physique.

- Largeur, hauteur, aire, périmètre.
- Longueur de bord libre : le périmètre moins la somme des longueurs de contact. C'est sur ce bord qu'agit la convection par la tranche.
- Degré du sommet et longueur totale de contact.
- $\log k_i$, $e_i$, $\log(k_i e_i)$.
- Indicateur de source $\mathbb 1[q_i > 0]$, $q_i$, et puissance $P_i = q_i \times \text{aire}$.
- Nombre de Biot de la plaque, sous la forme $\log \mathrm{Bi}_i$, avec $\mathrm{Bi}_i = 2 h L_i^2 / (k_i e_i)$ et $L_i$ la racine carrée de l'aire, en mètres. Il est petit quand la plaque est presque isotherme, c'est-à-dire précisément quand un nœud unique suffit.

Grandeurs globales, copiées dans chaque $x_i$ :

- $\log h$, $\Delta T_{\mathrm{crit}} = T_{\mathrm{crit}} - T_\infty$, la puissance totale et $n$.
- Le rapport de danger $\max_i q_i / (2 h\, \Delta T_{\mathrm{crit}})$. D'après le principe du maximum (Proposition de `recompense.md`), une pièce ne peut dépasser $T_{\mathrm{crit}}$ que si ce rapport est supérieur à 1.

Grandeurs exclues volontairement :

- les coordonnées absolues $(x, y)$ : la physique est invariante par translation, et la géométrie relative est portée par $A$ ;
- $T_\infty$ seul : par linéarité, $u = T - T_\infty$ ne dépend pas de $T_\infty$, et seul $\Delta T_{\mathrm{crit}}$ compte ;
- l'indice de la plaque (F5, validé).

Claude Code peut ajouter une grandeur si un test le justifie. Le noter dans le rapport.

### 4.2 PPO dans le cas d'un bandit

- Il n'y a ni actualisation ni GAE, puisqu'il n'y a qu'une étape : l'avantage est $r - b(s)$.
- Le ratio d'importance porte sur l'action jointe : $\exp\big(\sum_i [\log P^{\text{nouv}}_{a_i, i} - \log P^{\text{anc}}_{a_i, i}]\big)$, avec l'objectif écrêté standard.

### 4.3 Ligne de base (précise F10)

Fares a été informé de ce choix, sans le valider explicitement.

Pour chaque assemblage du lot, tirer $G = 8$ actions avec la politique courante. L'avantage de l'action $g$ est
$$A_g = r_g - \frac{1}{G - 1} \sum_{g' \neq g} r_{g'},$$
c'est-à-dire sa récompense moins la moyenne des autres tirages du même assemblage. Ensuite, normaliser les avantages sur le lot (moyenne 0, écart-type 1). Il n'y a pas de critique. La référence fine $T_f$ est calculée une seule fois par assemblage et sert aux $G$ tirages.

### 4.4 Hyperparamètres de départ

- $B = 16$ assemblages par itération et $G = 8$, soit 128 récompenses par itération.
- 4 passes (epochs) sur chaque lot, avec des mini-lots de 32.
- Écrêtage $\varepsilon = 0{,}2$ ; Adam avec un taux d'apprentissage de $3 \cdot 10^{-4}$ ; bonus d'entropie 0,01 ; écrêtage de la norme du gradient à 0,5.

Claude Code peut ajuster le taux d'apprentissage et le bonus d'entropie si l'entraînement stagne ou si l'entropie s'effondre. Noter tout changement.

## 5. Choix délégués à Claude Code [⚠ NON VALIDÉ PAR FARES — à choisir par Claude Code]

La délégation est validée par Fares (F9, F11). Les choix eux-mêmes ne le sont pas, et les suggestions ci-dessous viennent de Claude.

### 5.1 Tests préalables, à faire en premier

- Mesurer le temps de `build_mesh` + `assemble_heat` + `solve` pour chaque niveau uniforme et pour des niveaux mélangés, avec plusieurs valeurs de $n$.
- Mesurer l'exposant de Tps : ajuster une droite au log du temps de résolution en fonction du log de $N$, sur quelques maillages.
- Vérifier la récompense : en tout fin, on doit avoir Err = 0, Seuil = 0 et Tps = 1. Vérifier aussi que le bilan d'énergie (`heat_balance`) est cohérent.

### 5.2 Budget et données

À partir des temps mesurés, choisir :

- le nombre d'assemblages d'entraînement et le nombre d'itérations, de sorte que tout (entraînement, évaluation, rapport) tienne dans la nuit, avec une marge. La durée d'environ 7 h est une estimation de Claude, que Fares n'a pas donnée ;
- entre un jeu fixe d'assemblages, avec un cache des récompenses indexé par (graine, action), et une génération au fil de l'entraînement ;
- la façon de répartir les résolutions sur les cœurs disponibles (Gmsh s'initialise une fois par processus).

Les graines d'entraînement, de calibration et de test doivent être disjointes.

### 5.3 Plage de $n$

Contrainte validée (F7) : des diamètres petits. Contrainte ajoutée par Claude : des $n$ assez petits pour permettre la recherche exhaustive. Point de départ suggéré par Claude : $n \in [3, 6]$. Calculer le plus grand diamètre effectif sur le jeu d'entraînement et en déduire $K$ (F7). **Mettre la plage retenue en tête du rapport : Fares doit la valider.**

### 5.4 Architecture

$K$ (au moins le plus grand diamètre, F7), dimensions des couches, taille et activation des MLP $\mathrm{msg}_k$, $\mathrm{upd}_k$ et $\rho$. Suggestion de Claude : rester petit, car il y a peu de données et les graphes sont petits.

### 5.5 Implémentation

PyTorch seul avec $A$ dense (suffisant pour de petits $n$), ou PyTorch Geometric. Pour traiter ensemble des graphes de tailles différentes, une option simple consiste à former une matrice diagonale par blocs : un bloc par assemblage, sans arête entre blocs.

### 5.6 Mise à l'échelle

Standardiser chaque composante de $x_i$, avec la moyenne et l'écart-type calculés sur le jeu d'entraînement. Prendre le log des grandeurs qui varient sur plusieurs ordres de grandeur. Mettre les longueurs de contact de $A$ à l'échelle, par exemple en les divisant par une longueur de référence, en gardant $A_{ij} > 0$ exactement quand il y a contact.

## 6. Déroulé de la nuit [⚠ NON VALIDÉ PAR FARES — proposé par Claude]

Priorité : obtenir d'abord une chaîne complète qui tourne de bout en bout sur de petits $n$, avant de passer à des assemblages plus grands.

1. Tests préalables (§5.1), puis choix du budget (§5.2) et de la plage de $n$ (§5.3).
2. Environnement : une fonction `reward(assembly, levels) -> (r, Tps, Err, Seuil)`, avec un cache de $T_f$ par graine. Tests unitaires.
3. Recherche exhaustive sur les petits $n$. Elle sert à la calibration (§3.3) et à l'évaluation (§7).
4. Construction du couple $(A, X)$ à partir d'un `Assembly`, puis de la politique GNN. Tests : formes des tenseurs, colonnes de $P$ de somme 1, et équivariance (permuter les plaques doit permuter les colonnes de $P$).
5. Entraînement PPO. Enregistrer à chaque itération la récompense moyenne, les moyennes de Tps, Err et Seuil, l'entropie moyenne par plaque et la fraction de chaque niveau.
6. Évaluation (§7).
7. Rapport (§8).

Committer régulièrement sur une branche dédiée, jamais sur `main`.

## 7. Évaluation [⚠ NON VALIDÉ PAR FARES — proposé par Claude]

Fares a seulement validé le principe : un test contre la recherche exhaustive sur de petits assemblages, des bases de comparaison et une courbe erreur–coût. Le protocole ci-dessous est de Claude.

Sur le jeu de test (graines disjointes), comparer :

- la politique GNN en mode déterministe (argmax plaque par plaque) ;
- les actions uniformes : tout F (le maillage fin uniforme du pilote), tout G, tout U ;
- une politique aléatoire uniforme ;
- l'optimum exhaustif, pour les $n$ où il est calculable.

Mesures :

- la récompense moyenne et les moyennes de Tps, Err et Seuil ;
- le taux de dépassements manqués (plaques avec $M_i^f > T_{\mathrm{crit}}$ et $M_i^g \leq T_{\mathrm{crit}}$) et le taux de fausses alertes ;
- la justesse du verdict par assemblage, c'est-à-dire de la réponse à « au moins une pièce dépasse-t-elle ? » ;
- l'écart à l'optimum exhaustif.

Courbe erreur–coût : placer chaque méthode dans le plan (Tps, Err), avec le front de Pareto obtenu par la recherche exhaustive sur les petits $n$.

> **⚠ Écart au pilote, non validé par Fares.** Le pilote prévoit aussi comme bases de comparaison le raffinement par estimateur, une heuristique de regroupement et un planificateur. Claude les a mis hors du périmètre de cette nuit, parce qu'ils demandent chacun un développement à part. Le rappeler dans le rapport.

## 8. Livrables attendus au réveil [⚠ NON VALIDÉ PAR FARES — proposé par Claude]

- Le code dans `src/` (environnement, construction des graphes, politique, entraînement, évaluation) et ses tests.
- Un fichier de configuration contenant toutes les valeurs utilisées : poids, hyperparamètres, plage de $n$, $K$, graines.
- Les poids du modèle entraîné.
- Les figures : courbes d'entraînement et courbe erreur–coût.
- Un fichier `docs/rapport_nuit.md` contenant, dans cet ordre :
  1. les alertes : dégénérescence, échecs, écarts au présent document ;
  2. la plage de $n$ retenue, à faire valider par Fares ;
  3. **la liste de tous les points non validés par Fares qui ont été appliqués ou choisis**, ceux de ce document comme ceux décidés pendant la nuit, chacun avec sa justification et les mesures qui l'appuient ;
  4. les valeurs mesurées : temps de résolution, exposant de Tps, échelle de Err, résultat de la calibration, $K$ ;
  5. le tableau d'évaluation et son interprétation ;
  6. ce qui reste à faire.

Ne pas modifier les documents existants de `docs/`. Le présent document peut être copié dans `docs/`.