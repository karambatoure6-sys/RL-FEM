# Construction de la récompense

Ce document garde la trace des choix faits pour définir la récompense du projet
(idéaliser un modèle thermique par RL) : leurs justifications, les options écartées
et ce qu'il reste à vérifier.

## 0. Notations

Toutes les notations du document sont définies ici.

- Un assemblage comporte $n$ pièces (des plaques), numérotées $i = 1, \dots, n$.
- $T_\infty$ est la température de l'air ambiant (`Assembly.T_inf`, [src/assembly.py](../src/assembly.py)).
- $T_{\text{crit}}$ est la température critique à ne pas dépasser, fixée pour chaque
  assemblage (`Assembly.T_crit`).
- L'action est $a = (a_1, \dots, a_n)$, où $a_i$ ∈ {fin, grossier, un nœud}
  (`FINE`, `COARSE`, `ONE_NODE` dans [src/mesh.py](../src/mesh.py)) est le niveau
  d'idéalisation choisi pour la pièce $i$.
- $T_f$ est le champ de température calculé avec toutes les pièces en fin. C'est la
  référence, et il ne dépend pas de $a$.
- $T_g$ est le champ de température calculé avec l'idéalisation $a$. Il dépend de $a$.
- $M_i^f = \max_{\text{pièce } i} T_f$ et $M_i^g = \max_{\text{pièce } i} T_g$ sont les
  températures maximales de la pièce $i$ avec la référence et avec le modèle idéalisé.
- $N(a)$ est le nombre de nœuds du maillage construit pour l'action $a$, et $N_f$ ce
  nombre quand toutes les pièces sont en fin.
- $n_i$ est le nombre de nœuds du maillage fin situés dans la pièce $i$, et $x_j$
  désigne ces nœuds.
- $\sigma(x) = 1/(1 + e^{-x})$ est la sigmoïde.
- $\alpha, \beta, \gamma > 0$ sont les poids des trois termes de la pénalité.
- $\delta \ge 0$ et $\tau > 0$, tous deux en K, sont les paramètres de la fonction de
  seuil (section 6).

Dans le code, les températures sont en °C. $\delta$, $\tau$ et toutes les erreurs sont
des écarts de température : ils valent la même chose en K et en °C.

## 1. Ce que l'on veut

- **Objectif.** Une politique qui choisit en une seule fois un niveau d'idéalisation
  pour chaque pièce. Le modèle obtenu doit être plus rapide à résoudre que le maillage
  fin uniforme et garder l'information importante.
- **Ce que veut dire « garder l'information importante ».** Aucun modèle idéalisé ne
  garde toute l'information du maillage fin : un nœud unique perd forcément la forme
  du champ dans la pièce. On exige donc seulement que le modèle idéalisé mène à la
  même décision que le maillage fin. La décision visée est : chaque pièce reste-t-elle
  sous $T_{\text{crit}}$ ?
- **Objectif central du terme de seuil.** Pénaliser un modèle idéalisé qui ne détecte
  pas un dépassement de $T_{\text{crit}}$ que le maillage fin détecte.

## 2. Forme générale

On pénalise une action $a$ par

$$P(a) = \alpha\,\text{Tps}(a) + \beta\,\text{Err}(a) + \gamma\,\text{Seuil}(a),$$

et la récompense est $r(a) = -P(a)$. Chaque terme a un rôle :

| terme | rôle |
| --- | --- |
| $\text{Tps}$ | coût de calcul |
| $\text{Err}$ | fidélité du champ de température, partout |
| $\text{Seuil}$ | fidélité de la décision « dépasse ou non $T_{\text{crit}}$ » |

**Pourquoi garder à la fois Err et Seuil.** Loin du seuil, Seuil est nul quelle que
soit l'erreur, et la politique n'y reçoit aucun signal. Err donne un signal partout,
alors que Seuil concentre la pénalité là où la décision est en jeu. Par ailleurs, on
ne sait pas si l'utilisateur final a besoin du champ ou seulement du verdict, puisqu'on
n'est pas en contact avec Maya HTT. On garde donc les deux.

**Pourquoi un terme de coût est indispensable.** Sans lui, le meilleur choix est
toujours « tout fin », puisque la référence est justement le maillage fin.

## 3. Décision tout d'un coup

- **Retenu.** L'action est choisie en une fois pour toutes les pièces, et on fait une
  seule résolution à la fin. C'est la formulation la plus simple : un problème à une
  seule étape (un bandit contextuel).
- **Limite.** Les choix des différentes pièces sont tirés indépendamment sachant
  l'assemblage. La politique ne peut pas les coordonner, par exemple « regrouper cette
  pièce seulement si sa voisine reste fine ».
- **Gardé en réserve.**
  - *Pièce par pièce, sans calcul intermédiaire.* Il y a toujours une seule
    résolution, et la politique peut coordonner les pièces. Cette forme est la plus
    générale de la précédente (règle de la chaîne). Questions à régler : l'ordre des
    pièces, et la répartition de la récompense finale sur $n$ décisions.
  - *Pièce par pièce, avec un calcul après chaque choix.* C'est un vrai MDP d'horizon
    $n$. Mais il faut $n$ résolutions par épisode, y compris au déploiement. Cette
    forme est proche du planificateur demandé par le prof comme base de comparaison.
- **Remarque.** « One shot » peut vouloir dire « une seule résolution » ou « toutes
  les décisions en même temps ». Le critère « plus rapide que le maillage fin » n'a
  besoin que du premier sens.

## 4. Terme de temps

$$\text{Tps}(a) = \left(\frac{N(a)}{N_f}\right)^{3/2}.$$

- **Un indicateur fixe plutôt que le temps réel.** Le temps réel est bruité : charge
  de la machine, coûts fixes de Python et de Gmsh, qui peuvent dominer sur de petits
  maillages. Ce bruit s'ajoute à la variance de l'estimateur REINFORCE.
- **Normalisation par $N_f$.** Le terme vaut 1 quand tout est fin, ce qui le rend
  comparable d'un assemblage à l'autre.
- **Exposant $3/2$.** On admet qu'en 2D, avec une renumérotation par dissection
  emboîtée, le coût d'une factorisation creuse croît comme $N^{3/2}$. *À vérifier :*
  le solveur de SciPy (SuperLU) utilise une autre renumérotation, donc son exposant
  réel peut différer. Une mesure du temps sur quelques maillages suffit pour trancher.
- **Indicateurs considérés et non retenus.**
  - Le nombre de coefficients non nuls de la matrice : il vaut environ $7N$ en P1 sur
    des triangles, donc il est redondant avec $N$.
  - La largeur de bande : elle dépend de la numérotation des nœuds, qui est arbitraire
    chez Gmsh. Elle est pertinente pour un solveur bande, mais le solveur par défaut
    réordonne lui-même les inconnues.

## 5. Terme d'erreur

$$E_i(a) = \frac{1}{n_i} \sum_{x_j \in \text{pièce } i} |T_f(x_j) - T_g(x_j)|, \qquad
\text{Err}(a) = \sum_{i=1}^n E_i(a).$$

- **Choix.** L'erreur est calculée pièce par pièce, normalisée par $n_i$ (ce qui
  retire la dépendance à la taille de la pièce), puis sommée sur les pièces.
- **Mise en œuvre.** On évalue $T_g$ aux nœuds du maillage fin. Les maillages ne sont
  pas emboîtés, il faut donc retrouver le triangle grossier qui contient chaque nœud
  fin (`basis.probes` de scikit-fem). L'évaluation est exacte, puisque $T_g$ est une
  fonction P1 définie partout.
- **Points ouverts.**
  - Les nœuds d'interface appartiennent à deux pièces : faut-il les compter dans les
    deux ?
  - $\text{Err}$ est en kelvins. Son ordre de grandeur change d'un assemblage à l'autre
    avec la puissance de la source et la convection, donc $\beta$ n'a pas le même effet
    sur tous les assemblages. Si on normalise, on divise par l'élévation globale de la
    référence, $\Delta_f = \max T_f - T_\infty$ : un seul nombre par assemblage, et
    pas l'élévation de chaque pièce, qui est proche de 0 pour une pièce froide et
    ferait exploser le rapport (voir aussi section 7).

## 6. Terme de seuil

### 6.1 Traduire une température en niveau de danger

Ce qui compte pour la décision, c'est la position du maximum par rapport à
$T_{\text{crit}}$, pas sa valeur. On définit donc, pour une température $T$,

$$S(T) = \sigma\!\left(\frac{T - (T_{\text{crit}} - \delta)}{\tau}\right).$$

- $\delta$ décale la courbe vers la gauche : $S(T_{\text{crit}} - \delta) = 1/2$, donc
  $S$ commence à monter avant le seuil.
- $\tau$ règle la largeur de la montée.
- On a $S(T_{\text{crit}}) = \sigma(\delta/\tau) > 1/2$, $S \approx 0$ loin sous le
  seuil et $S \approx 1$ au-dessus.
- Exemple : avec $\delta = 5$ K et $\tau = 2$ K, $S(T_{\text{crit}}) \approx 0{,}92$.

On lit $S(T)$ comme le niveau de danger d'une pièce dont la température maximale
vaut $T$.

### 6.2 Quelles températures mettre dans $S$ : deux exigences

- **A. Le terme doit dépendre de l'action.** Le terme $\sum_i S(M_i^f)$ a la même
  valeur pour toutes les actions, puisque $T_f$ ne dépend pas de $a$. Il ajoute la
  même constante à la pénalité de toutes les actions, donc il ne change pas laquelle
  est la plus petite. Il ne sert à rien.
- **B. Le terme ne doit pas récompenser la sous-estimation.** Le terme
  $\sum_i S(M_i^g)$ satisfait A. Prenons une pièce réellement au-dessus du seuil, avec
  $M_i^f = T_{\text{crit}} + 2$ K (et $\delta = 5$ K, $\tau = 2$ K) :
  - une action qui donne la bonne valeur est pénalisée de
    $S(T_{\text{crit}} + 2) \approx 0{,}97$ ;
  - une action qui sous-estime, avec $M_i^g = T_{\text{crit}} - 10$ K, est pénalisée
    de $S(T_{\text{crit}} - 10) \approx 0{,}08$.

  Le terme pousse donc vers l'erreur la plus dangereuse.

### 6.3 Formule retenue : comparer les deux niveaux de danger

$$\text{Seuil}(a) = \sum_{i=1}^n \big|S(M_i^g) - S(M_i^f)\big|.$$

Le terme dépend de $a$ à travers $M_i^g$ (exigence A). Dans l'exemple ci-dessus, la
sous-estimation est pénalisée de $|0{,}08 - 0{,}97| = 0{,}89$, et la bonne action de 0
(exigence B).

### 6.4 Comportement, avec $\delta = 5$ K et $\tau = 2$ K

Les températures sont données par rapport à $T_{\text{crit}}$ (valeurs recalculées,
arrondies à 0,01).

| situation | $M_i^f$ | $M_i^g$ | $S(M_i^f)$ | $S(M_i^g)$ | pénalité |
| --- | --- | --- | --- | --- | --- |
| loin sous le seuil | $T_{\text{crit}} - 30$ | $T_{\text{crit}} - 20$ | 0,00 | 0,00 | 0,00 |
| dépassement non détecté | $T_{\text{crit}} + 2$ | $T_{\text{crit}} - 10$ | 0,97 | 0,08 | 0,89 |
| fausse alerte | $T_{\text{crit}} - 10$ | $T_{\text{crit}} + 2$ | 0,08 | 0,97 | 0,89 |
| près du seuil, sans franchissement | $T_{\text{crit}} - 1$ | $T_{\text{crit}} - 6$ | 0,88 | 0,38 | 0,50 |
| grosse erreur qui franchit | $T_{\text{crit}} - 40$ | $T_{\text{crit}} + 10$ | 0,00 | 1,00 | 1,00 |

- **Quand la pénalité est nulle.** Ce n'est pas la distance au seuil qui l'annule. La
  pénalité est nulle quand les deux maxima tombent du même côté de la zone où $S$
  monte : tous deux bien en dessous, ou tous deux au-dessus. La dernière ligne le
  montre : la référence est loin du seuil, mais la pénalité vaut 1.
- **Propriétés gardées volontairement.** Le terme est symétrique, donc les fausses
  alertes sont pénalisées aussi. Et les désaccords près du seuil sont pénalisés même
  sans franchissement, grâce au décalage $\delta$ et à la forme progressive de $S$.
- **Pourquoi une sigmoïde plutôt qu'une marche.** Une marche (0 sous
  $T_{\text{crit}}$, 1 au-dessus) annulerait aussi la pénalité quand les deux valeurs
  sont du même côté. La sigmoïde ajoute une transition progressive au lieu d'un saut.

### 6.5 Alternative notée, non retenue

On note $\mathbb 1\{A\}$ la fonction qui vaut 1 si la condition $A$ est vraie et 0
sinon. La traduction littérale de l'objectif central est

$$\text{Seuil}(a) = \sum_{i=1}^n \mathbb 1\{M_i^f > T_{\text{crit}}\}\,\mathbb 1\{M_i^g \le T_{\text{crit}}\}.$$

Elle ne pénalise que les dépassements non détectés, sans graduation. Une variante
graduée remplace le second facteur par $1 - S(M_i^g)$.

## 7. Options écartées et pourquoi

| option | raison |
| --- | --- |
| indicateur de seuil seul comme récompense | réagit rarement (signal nul loin du seuil), et ne fait pas de différence entre une petite et une grosse erreur |
| quantités globales (puissance totale évacuée) | le bilan d'énergie est exact pour tout maillage ($v = 1$ est une fonction test P1, cf. `heat_balance` dans [src/heat.py](../src/heat.py)) : même valeur pour toutes les actions |
| moyenne par pièce comme quantité suivie | un modèle à un nœud représente une moyenne, donc regrouper serait presque toujours bon marché ; le max ne l'autorise que si la pièce est presque isotherme |
| élévation $T - T_\infty$ au lieu de $T$ | inutile : comparer $\max(T - T_\infty)$ à $T_{\text{crit}} - T_\infty$ revient à comparer $\max T$ à $T_{\text{crit}}$, et $T_\infty$ s'annule dans $T_f - T_g$. Elle ne servirait que pour une erreur relative, car une température en °C ou en K contient un décalage arbitraire |

## 8. Le seuil doit être atteignable : calibrer le générateur

Notations de cette section, tirées de [src/heat.py](../src/heat.py) :

- $k_i$ est la conductivité de la pièce $i$ et $e_i$ son épaisseur ;
- $h > 0$ est le coefficient de convection ;
- $q \ge 0$ est la puissance surfacique de la source (W/m²), constante par pièce et
  non nulle sur la seule pièce source ;
- $u = T - T_\infty$.

Sur chaque pièce, $u$ vérifie $-\operatorname{div}(k_i e_i \nabla u) + 2h\,u = q$. Sur
le bord extérieur, on a $-k e\,\partial_n u = h e\,u$, et aux interfaces, $u$ et le
flux sont continus.

> **Proposition.** Soit $u \in H^1$ la solution exacte de ce problème, avec $h > 0$,
> $q \ge 0$ et $k_i e_i > 0$. Alors $u \le \max q / (2h)$ sur tout l'assemblage.
>
> *Preuve.* On pose $c = \max q / (2h)$ et on teste la forme faible avec
> $v = (u - c)^+ \in H^1$. Comme $u\,v = v^2 + c\,v$, on obtient
> $$\int k e\,|\nabla v|^2 + \int 2h\,v^2 + \oint h e\,u\,v = \int (q - 2hc)\,v.$$
> Le membre de droite est $\le 0$. À gauche, chaque terme est $\ge 0$, car là où
> $v > 0$ on a $u > c > 0$. Donc $\int 2h\,v^2 = 0$, et $v = 0$.

**Conséquence.** Une pièce ne peut dépasser $T_{\text{crit}}$ que si
$\max q / (2h) > T_{\text{crit}} - T_\infty$. Avec les premières plages du générateur
(`Q_RANGE = (1, 10)`, `H_RANGE = (5, 50)`), on avait $T - T_\infty \le 10/(2 \cdot 5) = 1$ K,
alors que $T_{\text{crit}} - T_\infty \ge 20$ K (`DT_CRIT_RANGE = (20, 80)`) : Seuil
valait toujours zéro. Le principe du maximum n'est pas garanti exactement pour la
solution P1, mais elle ne s'en écarte pas d'un facteur 20.

**État actuel : réglé.** [src/generator.py](../src/generator.py) tire maintenant une
puissance totale de source `POWER_RANGE = (0.2, 5.0)` W (avec $q = P / \text{aire}$)
et `DT_CRIT_RANGE = (15.0, 60.0)`. Le seuil est dépassé dans environ 45 % des
assemblages (voir [reglage_generateur.md](reglage_generateur.md)). Seules 7 % des
pièces sont près du seuil : si Seuil donne trop peu de signal, resserrer
`POWER_RANGE` augmenterait cette part.

## 9. Récompense complète

$$P(a) = \alpha \left(\frac{N(a)}{N_f}\right)^{3/2}
+ \beta \sum_{i=1}^n \frac{1}{n_i} \sum_{x_j \in \text{pièce } i} |T_f(x_j) - T_g(x_j)|
+ \gamma \sum_{i=1}^n \big|S(M_i^g) - S(M_i^f)\big|, \qquad r(a) = -P(a),$$

avec $S(T) = \sigma\big((T - (T_{\text{crit}} - \delta))/\tau\big)$.

**Paramètres à régler :** $\alpha$, $\beta$, $\gamma$ (poids), puis $\delta$ et $\tau$
(forme de $S$).

**À vérifier :**

1. Vérifier l'exposant $3/2$ du terme de temps par une mesure (section 4).
2. Surveiller l'échelle de Err d'un assemblage à l'autre (section 5).
