# Réglage du générateur d'assemblages

Ce document explique comment les paramètres physiques du générateur
([src/generator.py](../src/generator.py)) ont été réglés pour que les assemblages
tirés au hasard soient **utiles au projet**. Il suit le raisonnement dans l'ordre :
le problème observé, ce qu'on attend du générateur, l'outil physique qui guide les
choix, la mesure, puis les réglages retenus et leurs limites.

## 1. Le problème observé

En traçant un même assemblage de 10 plaques avec quatre tirages de matériaux
différents, on obtient la figure ci-dessous (anciens réglages).

![Quatre tirages de matériaux, anciens réglages](figures/tirages_avant.png)

Dans les tirages 1 et 3, la source est en plastique (ABS, polycarbonate). La chaleur
reste piégée dans la source, qui monte à plus de 300 °C, et **toutes les autres
pièces restent à la température de l'air**. Dans le tirage 2, la source est en laiton
mais sa seule voisine conduit mal : même résultat, la chaleur ne va pas plus loin.

Pour notre projet, ces assemblages sont sans intérêt. La politique n'a rien à
apprendre : maillage fin sur la source, un seul nœud partout ailleurs, et c'est fini.

## 2. Ce qu'on attend du générateur

Rappel du pilote : la politique choisit pour chaque pièce un niveau de maillage
(fin, grossier, un nœud). La récompense met en balance l'erreur sur les températures
et le coût du calcul, et on veut savoir si chaque pièce dépasse T_crit.

Le problème n'est intéressant que si **le bon niveau change d'une pièce à l'autre**.
Pour en juger, on range chaque pièce dans une de trois classes :

| Classe | Ce qui se passe | Niveau suffisant |
| --- | --- | --- |
| **froide** | la chaleur n'arrive pas, T ≈ T_inf | un nœud |
| **chaude uniforme** | la chaleur arrive, mais T varie peu dans la pièce | un nœud |
| **à gradient** | la chaleur arrive et T varie fortement dans la pièce | fin ou grossier |

Un bon générateur donne **un mélange des trois classes**, dans chaque assemblage.
Les deux cas extrêmes sont aussi mauvais l'un que l'autre :

- presque tout froid : la politique « un nœud partout sauf sur la source » gagne toujours ;
- presque tout à gradient : la politique « tout fin » gagne toujours.

Il faut aussi que **le seuil T_crit soit utile**. S'il n'est jamais dépassé, ou
toujours, on connaît la réponse sans calculer. On vise un seuil dépassé dans environ
la moitié des assemblages.

## 3. L'outil physique : la longueur de diffusion

### D'où elle vient

Prenons une plaque mince et regardons comment la température s'atténue quand on
s'éloigne d'une zone chaude. Loin de la source, l'équation de la plaque
([src/heat.py](../src/heat.py)) se réduit, à une dimension, à :

```
-k e T'' + 2 h (T - T_inf) = 0
```

- `k e T''` : la chaleur que la conduction apporte dans le plan ;
- `2 h (T - T_inf)` : la chaleur perdue par les deux faces vers l'air.

La solution est une exponentielle décroissante :

```
T - T_inf ∝ exp(-x / L)     avec     L = √( k e / 2h )
```

**L est la distance sur laquelle la chaleur s'éteint.** À 3L de la zone chaude, il ne
reste que 5 % de l'échauffement.

### Ce qu'elle dit sur chaque pièce

Il faut comparer L à la taille des plaques, qui va de 10 à 100 mm :

| Comparaison | Ce qui se passe | Classe typique |
| --- | --- | --- |
| L ≪ taille | la chaleur s'éteint près du contact ; la pièce bloque tout ce qui est derrière | froide (ou à gradient si c'est la source) |
| L ~ taille | la température varie dans la pièce | à gradient |
| L ≫ taille | la pièce est presque uniforme et transmet bien la chaleur | chaude uniforme |

### Les valeurs du catalogue

Avec k et e au milieu de leur plage :

| Matériau | k [W/(m·K)] | e [mm] | L pour h = 5 | h = 20 | h = 50 |
| --- | --- | --- | --- | --- | --- |
| ABS, polycarbonate | 0.2 | 3.0 | 8 mm | 4 mm | 2 mm |
| nylon PA6, PEEK | 0.3 | 3.0 | 9 mm | 5 mm | 3 mm |
| FR-4 nu | 0.3 | 1.6 | 7 mm | 3 mm | 2 mm |
| PCB cuivré | 22 | 1.6 | 60 mm | 30 mm | 19 mm |
| acier inox | 16 | 3.0 | 68 mm | 34 mm | 22 mm |
| acier carbone | 48 | 3.0 | 121 mm | 60 mm | 38 mm |
| laiton | 115 | 3.0 | 186 mm | 93 mm | 59 mm |
| alliage alu | 150 | 3.0 | 212 mm | 106 mm | 67 mm |
| aluminium pur | 228 | 3.0 | 262 mm | 131 mm | 83 mm |
| cuivre | 390 | 3.0 | 342 mm | 171 mm | 108 mm |

On voit trois familles :

- **les isolants** (plastiques, FR-4 nu) : L de 2 à 9 mm, **plus petit que le plus petit
  côté autorisé** (10 mm). Un isolant sur le chemin de la chaleur coupe tout ce qui est
  derrière ;
- **les conducteurs moyens** (PCB, aciers) : L de 20 à 120 mm, de l'ordre de la taille
  des plaques. Ce sont eux qui créent les gradients, donc les pièces où le maillage compte ;
- **les très bons conducteurs** (laiton, alu, cuivre) : L de 60 à 340 mm. Ils
  transportent la chaleur loin, mais sont presque uniformes.

Avec les anciennes probabilités, **un tiers des plaques (33 %) étaient des isolants**.
Une seule plaque isolante suffit à bloquer la chaleur. Avec 8 à 12 plaques par
assemblage, il y en avait 3 en moyenne. C'est la cause du problème du §1.

La table montre aussi que **h compte** : entre h = 5 et h = 50, L change d'un facteur
√10 ≈ 3. C'est un deuxième levier.

## 4. Mesurer plutôt que deviner

La table donne l'intuition, mais un assemblage mélange des matériaux, des contacts de
longueurs variées et une source de puissance variable. Pour juger un réglage, on le
mesure sur beaucoup d'assemblages. C'est le rôle de
[plots/generator_diagnostic.py](../plots/generator_diagnostic.py) :

1. on tire 300 assemblages de 8 à 12 plaques (graines 0 à 299) ;
2. on résout la chaleur en maillage fin, qui sert de référence ;
3. on note ΔT = max(T) − T_inf l'échauffement de l'assemblage, atteint sur la source ;
4. pour chaque pièce, on calcule son maximum et son écart max − min, puis on la classe :
   - **froide** si son maximum dépasse T_inf de moins de 10 % de ΔT ;
   - **à gradient** si elle est chauffée et que son écart max − min dépasse 10 % de ΔT ;
   - **chaude uniforme** sinon ;
5. on regarde aussi sa **marge au seuil**, (T_max − T_crit) / (T_crit − T_inf). On dit
   qu'une pièce est « près du seuil » si cette marge est comprise entre −0.2 et +0.2 :
   c'est là que la décision est difficile.

Le seuil de 10 % est arbitraire, mais il suffit pour comparer des réglages entre eux.
Il sert à classer, pas à décider du maillage.

## 5. Les leviers testés

Chaque ligne du tableau ci-dessous est mesurée sur les mêmes 300 géométries. Seuls les
réglages physiques changent. Ces mesures viennent d'un script d'exploration, où la règle
« source non isolante » était simulée par un tirage à part. Cela explique les petits
écarts avec les chiffres finaux du §7, mesurés avec le code définitif.

| Réglage | Pièces chauffées | Source seule chaude | Froide / uniforme / gradient | ΔT médian [10 %, 90 %] | Pièce > T_crit (dont autre que la source) |
| --- | --- | --- | --- | --- | --- |
| anciens réglages | 48 % | 10 % | 52 / 16 / 32 % | 52 °C [12, 197] | 54 % (34 %) |
| source non isolante | 60 % | 0 % | 40 / 21 / 38 % | 39 °C [11, 124] | 42 % (35 %) |
| isolants à 12 % | 62 % | 5 % | 38 / 25 / 37 % | 36 °C [9, 113] | 37 % (24 %) |
| **isolants à 12 % + source non isolante** | **69 %** | **0 %** | **31 / 30 / 40 %** | **33 °C [9, 91]** | 34 % (26 %) |
| isolants à 12 % + h de 5 à 25 | 69 % | 4 % | 31 / 33 / 36 % | 52 °C [14, 168] | 54 % (39 %) |
| isolants à 12 % + h de 5 à 25 + source non isolante | 76 % | 0 % | 24 / 37 / 38 % | 47 °C [13, 137] | 49 % (42 %) |

Lecture, levier par levier :

- **Source non isolante.** C'est le levier le plus efficace : il supprime à lui seul
  les cas « seule la source chauffe », et l'échauffement extrême (90e centile) passe
  de 197 °C à 124 °C. Il est aussi réaliste : un composant électronique est soudé sur
  un PCB ou vissé sur une pièce métallique, rarement posé sur du plastique nu.
- **Moins d'isolants.** Il complète le précédent : les isolants qui ne sont pas la
  source bloquent aussi la chaleur en chemin. À 12 %, on obtient le mélange le plus
  équilibré des trois classes (31 / 30 / 40 %).
- **Réduire h (de 5 à 50 vers 5 à 25).** Il étale encore plus la chaleur, mais
  **trop** : les pièces froides tombent à 24 %, et l'échauffement repart vers des
  valeurs peu réalistes (137 à 168 °C au 90e centile). On garde donc h de 5 à 50, qui
  couvre de la convection naturelle à une ventilation forcée et donne plus de diversité
  à la politique.

Avec les nouveaux matériaux, les températures baissent : le seuil n'est plus dépassé
que dans 34 % des assemblages. On règle alors la plage de T_crit
(T_crit = T_inf + un écart tiré dans DT_CRIT_RANGE), avec isolants à 12 % et source non
isolante :

| DT_CRIT_RANGE | Pièce > T_crit | dont autre que la source | Pièces près du seuil |
| --- | --- | --- | --- |
| (20, 80) | 34 % | 26 % | 6 % |
| **(15, 60)** | **46 %** | **37 %** | **7 %** |
| (10, 50) | 53 % | 46 % | 8 % |
| (10, 40) | 62 % | 54 % | 10 % |

On retient **(15, 60)** : le seuil est dépassé dans presque la moitié des assemblages,
et, comme T_inf va de 15 à 35 °C, T_crit va de 30 à 95 °C. Ce sont des seuils
plausibles : ramollissement de certains plastiques, limite de contact avec la peau
(45 à 60 °C), limite de fonctionnement de composants (85 °C). La plage (10, 50) serait
encore plus proche de 50 %, mais elle autorise un T_crit à seulement 10 °C au-dessus
de l'air, ce qui a peu de sens physique.

## 6. Les réglages retenus

| Paramètre | Avant | Après |
| --- | --- | --- |
| probabilité des isolants (ABS, PC, PA6, PEEK, FR-4 nu) | 0.33 | **0.12** |
| probabilité des conducteurs moyens (PCB, inox, acier carbone) | 0.30 | **0.46** |
| probabilité des très bons conducteurs (laiton, alu, cuivre) | 0.37 | **0.42** |
| matériau de la source | tout le catalogue | **sans les isolants** (k ≥ 1 W/(m·K)) |
| DT_CRIT_RANGE | (20, 80) °C | **(15, 60) °C** |
| h, T_inf, puissance, épaisseurs | — | inchangés |

Dans le code :

- les probabilités sont dans la liste `MATERIALS`, regroupée par famille ;
- `INSULATOR_K = 1.0` définit un isolant ; `draw_material(rng, conductive=True)` tire un
  matériau hors isolants, en renormalisant les probabilités des autres. C'est utilisé
  pour la source, dans `generate_assembly` et dans `redraw_materials` ;
- `DT_CRIT_RANGE = (15.0, 60.0)`.

On n'a **pas supprimé les isolants**. Avec 12 %, un assemblage en contient environ un.
Une pièce isolante qui bloque la chaleur reste un cas utile : la politique doit
apprendre que, derrière elle, un seul nœud suffit.

## 7. Résultat

Diagnostic sur 300 assemblages, avant puis après :

![Diagnostic avec les anciens réglages](figures/diagnostic_avant.png)

![Diagnostic avec les nouveaux réglages](figures/diagnostic_apres.png)

| Indicateur | Avant | Après |
| --- | --- | --- |
| pièces chauffées par assemblage | 48 % | 69 % |
| assemblages où seule la source chauffe | 10 % | 0 % |
| froide / chaude uniforme / à gradient | 53 / 16 / 32 % | 32 / 28 / 40 % |
| assemblages avec une pièce > T_crit | 54 % | 45 % |
| dont une pièce autre que la source | 34 % | 37 % |
| pièces près du seuil | 5 % | 7 % |

Les trois classes sont maintenant équilibrées. Le seuil est dépassé dans environ la
moitié des assemblages, et plus souvent par une pièce **autre que la source**. C'est le
cas le plus intéressant : la politique doit comprendre par où passe la chaleur.

Le même assemblage de 10 plaques qu'au §1, avec les nouveaux réglages :

![Quatre tirages de matériaux, nouveaux réglages](figures/tirages_apres.png)

La chaleur traverse maintenant l'assemblage. On retrouve les trois classes : des pièces
froides (0 et 5 dans les tirages 0 et 2), uniformes (la plupart des pièces du tirage 1)
et à gradient (la pièce 1 dans les tirages 0 et 2, la pièce 2 dans le tirage 2). Les
tirages 1 et 3 illustrent la première limite du §8 : toutes les pièces y sont chauffées.

## 8. Limites et pistes

- **Un tiers des assemblages sont presque entièrement chauffés.** C'est la barre de
  droite du premier histogramme « après ». La part de pièces froides (32 %) reste
  correcte globalement, mais si la politique a besoin de plus de cas « chaleur bloquée »,
  le levier est la probabilité des isolants. Mesuré : à 33 % d'isolants (avec source non
  isolante), on a 40 % de pièces froides ; à 12 %, 31 %.
- **Peu de pièces près du seuil (7 %).** C'est attendu : T_crit est tiré indépendamment
  de la solution, et l'échauffement varie d'un facteur 10 entre assemblages (la
  puissance va de 0.2 à 5 W). Resserrer la plage de puissance augmenterait cette part,
  au prix de la diversité.
- **Le seuil de 10 % des classes est arbitraire.** Il sert à comparer des réglages. La
  vraie mesure de l'intérêt d'un assemblage sera l'écart d'erreur entre les niveaux de
  maillage, une fois la récompense définie.
- **Les graines ne redonnent plus les mêmes assemblages.** Pour une même graine, la
  géométrie, la position et la puissance de la source, h et T_inf sont identiques
  (le nombre de tirages aléatoires n'a pas changé), mais les matériaux et T_crit
  changent. Les figures produites avant ce réglage ne se reproduisent donc plus à
  l'identique.

## 9. Pour refaire ce réglage

```
uv run python plots/generator_diagnostic.py
```

Le script affiche le résumé chiffré et les trois histogrammes (environ 2 minutes pour
300 assemblages ; `N` en haut du script pour en tirer moins). Pour tester un réglage,
on modifie `MATERIALS`, `H_RANGE` ou `DT_CRIT_RANGE` dans
[src/generator.py](../src/generator.py), puis on relance et on compare au tableau du §7.
