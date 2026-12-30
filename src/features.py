import numpy as np
import pandas as pd

# Coordonnees du but StatsBomb (Terrain 120 x 80)
GOAL_X = 120.0
GOAL_Y_CENTER = 40.0
GOAL_POST_LEFT = 36.0  # (120, 36)
GOAL_POST_RIGHT = 44.0  # (120, 44)
GOAL_WIDTH = 8.0  # Largeur du but en unites StatsBomb (7.32m normalise)


def calculate_distance_to_goal(x: pd.Series, y: pd.Series) -> pd.Series:
    """
    Calcule la distance euclidienne entre la position du tir (x, y)
    et le centre de la ligne de but adverse (120, 40).
    """
    dx = GOAL_X - x
    dy = GOAL_Y_CENTER - y
    return np.sqrt(dx**2 + dy**2)


def calculate_shot_angle(x: pd.Series, y: pd.Series) -> pd.Series:
    """
    Calcule l'angle d'ouverture du tir par rapport aux deux poteaux du but (en degres)
    selon la formule du theoreme d'Al-Kashi (loi des cosinus) :
    cos(theta) = (a^2 + b^2 - c^2) / (2 * a * b)
    avec c = largeur du but (8), a et b les distances aux deux poteaux.
    """
    # Distance au poteau gauche (120, 36)
    d_left = np.sqrt((GOAL_X - x) ** 2 + (GOAL_POST_LEFT - y) ** 2)
    # Distance au poteau droit (120, 44)
    d_right = np.sqrt((GOAL_X - x) ** 2 + (GOAL_POST_RIGHT - y) ** 2)

    # Largeur du but c = 8
    c = GOAL_WIDTH

    # Eviter division par zero
    denom = 2 * d_left * d_right
    denom = np.where(denom == 0, 1e-6, denom)

    cos_angle = (d_left**2 + d_right**2 - c**2) / denom
    # Clamping pour eviter les erreurs numeriques en dehors de [-1, 1]
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    angle_rad = np.arccos(cos_angle)
    return np.degrees(angle_rad)


def extract_shots_features(events_df: pd.DataFrame) -> pd.DataFrame:
    """
    Filtre les tirs (hors seances de tirs au but) et extrait
    les variables predictives indispensables au modele xG (Module 2).
    """
    # Filtrer uniquement les tirs
    shots = events_df[events_df["type.name"] == "Shot"].copy()

    # Exclure les seances de tirs au but (period == 5 dans StatsBomb)
    if "period" in shots.columns:
        shots = shots[shots["period"] != 5].copy()

    if shots.empty:
        return pd.DataFrame()

    # Variables geometriques
    shots["distance_to_goal"] = calculate_distance_to_goal(shots["x"], shots["y"])
    shots["shot_angle_deg"] = calculate_shot_angle(shots["x"], shots["y"])

    # Parties du corps (Tete, Pied droit, Pied gauche, Autre)
    body_part_col = "shot.body_part.name"
    if body_part_col in shots.columns:
        shots["body_part"] = shots[body_part_col].fillna("Other")
        shots["is_header"] = (shots["body_part"] == "Head").astype(int)
    else:
        shots["body_part"] = "Foot"
        shots["is_header"] = 0

    # Contexte de jeu (Open Play, Free Kick, Corner, Penalty)
    play_pattern_col = "play_pattern.name"
    if play_pattern_col in shots.columns:
        shots["play_pattern"] = shots[play_pattern_col].fillna("Regular Play")
    else:
        shots["play_pattern"] = "Regular Play"

    # Type de tir (Open Play vs Set Piece vs Penalty)
    shot_type_col = "shot.type.name"
    if shot_type_col in shots.columns:
        shots["shot_type"] = shots[shot_type_col].fillna("Open Play")
        shots["is_penalty"] = (shots["shot_type"] == "Penalty").astype(int)
    else:
        shots["shot_type"] = "Open Play"
        shots["is_penalty"] = 0

    # Cible binaire (Target): 1 si But, 0 sinon
    if "shot.outcome.name" in shots.columns:
        shots["is_goal"] = (shots["shot.outcome.name"] == "Goal").astype(int)
    else:
        shots["is_goal"] = 0

    # Garder les colonnes pertinentes
    cols_order = [
        "id",
        "index",
        "period",
        "minute",
        "second",
        "match_id",
        "team.name",
        "player.name",
        "x",
        "y",
        "distance_to_goal",
        "shot_angle_deg",
        "body_part",
        "is_header",
        "play_pattern",
        "shot_type",
        "is_penalty",
        "shot.outcome.name",
        "is_goal",
        "shot.statsbomb_xg",
    ]

    available_cols = [c for c in cols_order if c in shots.columns]
    return shots[available_cols].reset_index(drop=True)
