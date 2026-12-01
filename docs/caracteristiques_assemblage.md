# Caractéristiques d'un assemblage

Ce document récapitule tout ce qui définit un assemblage tiré par
[src/generator.py](../src/generator.py) : ce qui est tiré au hasard, dans quelles
plages, et ce qui est fixé. Les valeurs sont celles du code actuel. Le pourquoi de
certains réglages (probabilités des matériaux, source, T_crit) est expliqué dans
[reglage_generateur.md](reglage_generateur.md).

## 1. Tableau récapitulatif

| Catégorie | Caractéristique | Comment elle est tirée | Plage ou valeurs | Unité | Dans le code |
| --- | --- | --- | --- | --- | --- |
| Domaine | zone de l'assemblage | fixe | carré 100 × 100 | mm | `DOMAIN` |
| Assemblage | nombre de plaques n | uniforme (entier) entre n_min et n_max | choisi par l'appelant, ex. (8, 12) | — | argument `n_range` |
| Plaque | largeur et hauteur | entiers uniformes, rejetés tant que les contraintes ne sont pas respectées | de 10 à 100 | mm | `MIN_SIDE`, `DOMAIN` |
| Plaque | allongement | contrainte | grand côté ≤ 4 × petit côté | — | `MAX_ASPECT` |
| Plaque | aire | contrainte | ≤ 1.5 × 100² / n (voir §3) | mm² | `AREA_FACTOR` |
| Plaque | position | 1re plaque : au hasard dans le carré ; suivantes : collées contre un côté d'une plaque déjà posée, avec un décalage aléatoire | coordonnées entières | mm | `_draw_attached` |
| Contact | longueur d'un contact | contrainte | ≥ 5 (pas de contact par un coin) | mm | `MIN_CONTACT` |
| Plaque | matériau | tiré dans le catalogue selon des probabilités | 12 matériaux (voir §2) | — | `MATERIALS` |
| Plaque | conductivité k | uniforme dans la plage du matériau | de 0.17 (ABS) à 400 (cuivre) | W/(m·K) | `Material.k_range` |
| Plaque | épaisseur e | uniforme dans la plage du matériau, sinon plage par défaut | de 0.8 à 2.4 (FR-4, PCB), de 1 à 5 (autres) | mm | `Material.e_range`, `E_RANGE` |
| Source | plaque qui chauffe | une seule, choisie uniformément | — | — | `generate_assembly` |
| Source | matériau de la source | comme les autres plaques, mais **sans les isolants** (k < 1) | 7 matériaux (voir §2) | — | `INSULATOR_K` |
| Source | puissance totale P | uniforme | de 0.2 à 5 | W | `POWER_RANGE` |
| Source | puissance surfacique q | calculée : q = P / aire, uniforme sur la plaque | ~20 à ~50 000 | W/m² | `Plate.q` |
| Air | coefficient de convection h | uniforme, le même pour toutes les plaques | de 5 à 50 | W/(m²·K) | `H_RANGE` |
| Air | température de l'air T_inf | uniforme | de 15 à 35 | °C | `T_INF_RANGE` |
| Seuil | température critique T_crit | T_inf + un écart uniforme, la même pour toutes les plaques | écart de 15 à 60, soit T_crit de 30 à 95 | °C | `DT_CRIT_RANGE` |
| Tirage | graine | donnée par l'appelant ; même graine = même assemblage | entier | — | argument `seed` |

## 2. Catalogue des matériaux

| Famille | Matériau | k [W/(m·K)] | e [mm] | Probabilité (plaque) | Probabilité (source) |
| --- | --- | --- | --- | --- | --- |
| Isolants | ABS | 0.17 – 0.21 | 1 – 5 | 0.03 | 0 |
| Isolants | polycarbonate | 0.19 – 0.22 | 1 – 5 | 0.03 | 0 |
| Isolants | nylon PA6 | 0.24 – 0.30 | 1 – 5 | 0.02 | 0 |
| Isolants | PEEK | 0.25 – 0.29 | 1 – 5 | 0.01 | 0 |
| Isolants | FR-4 nu | 0.25 – 0.35 | 0.8 – 2.4 | 0.03 | 0 |
| Conducteurs moyens | PCB cuivré (k dans le plan) | 15 – 30 | 0.8 – 2.4 | 0.20 | 0.227 |
| Conducteurs moyens | acier inox | 14 – 17 | 1 – 5 | 0.14 | 0.159 |
| Conducteurs moyens | acier carbone | 43 – 54 | 1 – 5 | 0.12 | 0.136 |
| Très bons conducteurs | laiton | 105 – 125 | 1 – 5 | 0.08 | 0.091 |
| Très bons conducteurs | alliage alu | 130 – 170 | 1 – 5 | 0.22 | 0.250 |
| Très bons conducteurs | aluminium pur | 220 – 237 | 1 – 5 | 0.05 | 0.057 |
| Très bons conducteurs | cuivre | 380 – 400 | 1 – 5 | 0.07 | 0.080 |
| | **Total** | | | **1** | **1** |

Par famille : isolants 12 %, conducteurs moyens 46 %, très bons conducteurs 42 %. Pour la
source, on retire les isolants et on renormalise les autres probabilités (on les divise
par 0.88).

## 3. Taille des plaques selon n

L'aire maximale d'une plaque diminue quand le nombre de plaques augmente, pour que
l'assemblage tienne dans le carré. Avec l'allongement limité à 4, cela borne aussi le
grand côté.

| n | Aire max [mm²] | Grand côté max [mm] | Exemple de plus grande plaque carrée |
| --- | --- | --- | --- |
| 4 | 3750 | 100 (limité par le domaine) | 61 × 61 |
| 10 | 1500 | 77 | 38 × 38 |
| 20 | 750 | 54 | 27 × 27 |

Le plus petit côté vaut toujours au moins 10 mm, donc une plaque fait au moins
10 × 10 mm.

## 4. Ce qui est fixé (pas tiré)

| Hypothèse | Valeur | Où |
| --- | --- | --- |
| Régime | stationnaire (pas de temps) | [src/heat.py](../src/heat.py) |
| Plaques | minces : T ne varie pas dans l'épaisseur | [src/heat.py](../src/heat.py) |
| Contact entre plaques | parfait : T et flux continus, pas de résistance de contact | [src/heat.py](../src/heat.py) |
| Échange avec l'air | convection sur les deux faces, et par la tranche sur le bord extérieur | [src/heat.py](../src/heat.py) |
| Air | non maillé : la convection est un terme de l'équation | [src/mesh.py](../src/mesh.py) |
| Unités | coordonnées et épaisseurs en mm, k, h et q en SI, températures en °C | [src/assembly.py](../src/assembly.py) |

## 5. Structure dans le code

Un assemblage est un objet `Assembly` qui contient une liste de `Plate`
([src/assembly.py](../src/assembly.py)). L'indice d'une plaque dans la liste est son
identifiant : `plates[i]` correspond au groupe physique `piece_i` du maillage.

| Objet | Champ | Signification | Unité |
| --- | --- | --- | --- |
| `Plate` | `x`, `y` | coin bas-gauche | mm |
| `Plate` | `width`, `height` | largeur (selon x), hauteur (selon y) | mm |
| `Plate` | `k` | conductivité | W/(m·K) |
| `Plate` | `e` | épaisseur | mm |
| `Plate` | `q` | puissance surfacique (0 sauf pour la source) | W/m² |
| `Plate` | `material` | nom du matériau | — |
| `Assembly` | `plates` | liste des plaques | — |
| `Assembly` | `h` | coefficient de convection | W/(m²·K) |
| `Assembly` | `T_inf` | température de l'air | °C |
| `Assembly` | `T_crit` | seuil critique | °C |
| `Assembly` | `seed` | graine qui a servi au tirage | — |

Ordre des tirages dans `generate_assembly`, utile pour comprendre ce qu'une graine
fixe : géométrie (n, tailles, positions), puis la plaque source, puis pour chaque
plaque son matériau, k et e (et P pour la source), puis T_inf, h et T_crit.

## 6. Exemple

Graine 50666, n entre 8 et 12 : `generate_assembly((8, 12), seed=50666)`.
On obtient h = 19.9 W/(m²·K), T_inf = 30.8 °C et T_crit = 62.4 °C.

| Plaque | Coin (x, y) [mm] | Taille [mm] | Matériau | k [W/(m·K)] | e [mm] | Source |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 26, 78 | 50 × 15 | acier inox | 14.25 | 3.91 | — |
| 1 | 52, 54 | 19 × 24 | PCB cuivré | 15.28 | 1.02 | — |
| 2 | 34, 48 | 18 × 30 | cuivre | 386.78 | 2.97 | — |
| 3 | 53, 17 | 10 × 37 | alliage alu | 147.64 | 2.62 | — |
| 4 | 39, 4 | 14 × 30 | cuivre | 398.43 | 2.13 | — |
| 5 | 27, 19 | 12 × 15 | acier inox | 14.78 | 1.34 | — |
| 6 | 14, 22 | 13 × 34 | acier inox | 16.27 | 1.31 | — |
| 7 | 5, 56 | 29 × 15 | polycarbonate | 0.21 | 3.17 | — |
| 8 | 76, 79 | 18 × 12 | ABS | 0.19 | 2.65 | — |
| 9 | 53, 2 | 46 × 15 | PCB cuivré | 29.29 | 1.60 | P = 3.47 W (q = 5036 W/m²) |

Pour le voir avec son champ de température, on peut adapter
[plots/heat_random_assemblies.py](../plots/heat_random_assemblies.py) en fixant cette
graine.
