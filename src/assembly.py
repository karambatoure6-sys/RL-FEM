from dataclasses import dataclass

LENGTH_UNIT = 1e-3  # 1 unité du générateur = 1 mm (coordonnées et épaisseurs)


@dataclass
class Plate:
    """Une plaque rectangulaire de l'assemblage.

    Longueurs en unités du générateur (mm, voir LENGTH_UNIT) ; k et q en SI.
    """

    x: float        # coin bas-gauche, abscisse [mm]
    y: float        # coin bas-gauche, ordonnée [mm]
    width: float    # largeur, selon x [mm]
    height: float   # hauteur, selon y [mm]
    k: float        # conductivité thermique du matériau [W/(m·K)]
    e: float        # épaisseur de la plaque [mm]
    q: float = 0.0  # puissance surfacique de la source [W/m²] (0 si pas de source)
    material: str = ""  # nom du matériau (voir generator.MATERIALS)


@dataclass
class Assembly:
    """Un assemblage de plaques en contact, refroidi par convection.

    L'indice d'une plaque dans `plates` sert d'identifiant :
    plates[i] correspond au groupe physique "piece_i" du maillage.
    """

    plates: list[Plate]
    h: float        # coefficient de convection avec l'air [W/(m²·K)]
    T_inf: float    # température de l'air ambiant [°C]
    T_crit: float   # seuil critique de température [°C]
    seed: int       # graine aléatoire ayant servi à générer l'assemblage
