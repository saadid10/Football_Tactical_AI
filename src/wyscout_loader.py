import json
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WYSCOUT = ROOT / "wyscout_data"
_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")


def decode_wyscout_text(value):
    """Decode literal \\uXXXX escape sequences stored in Wyscout JSON strings."""
    if not isinstance(value, str) or "\\u" not in value:
        return value
    return _UNICODE_ESCAPE_RE.sub(lambda match: chr(int(match.group(1), 16)), value)


def load_wyscout_players() -> pd.DataFrame:
    """Charge la liste des 3600+ joueurs Wyscout et aplatit les informations."""
    players_path = WYSCOUT / "players.json"
    if not players_path.is_file():
        raise FileNotFoundError(f"Fichier players.json introuvable dans {WYSCOUT}")

    with players_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for p in data:
        rows.append(
            {
                "player_id": p.get("wyId"),
                "short_name": decode_wyscout_text(p.get("shortName")),
                "first_name": decode_wyscout_text(p.get("firstName")),
                "last_name": decode_wyscout_text(p.get("lastName")),
                "birth_date": p.get("birthDate"),
                "height": p.get("height"),
                "weight": p.get("weight"),
                "foot": p.get("foot"),
                "role": decode_wyscout_text(p.get("role", {}).get("name")),
                "role_code": p.get("role", {}).get("code2"),
                "passport_country": decode_wyscout_text(p.get("passportArea", {}).get("name")),
                "current_team_id": p.get("currentTeamId"),
            }
        )
    return pd.DataFrame(rows)


def load_wyscout_teams() -> pd.DataFrame:
    """Charge les équipes des championnats Wyscout."""
    teams_path = WYSCOUT / "teams.json"
    if not teams_path.is_file():
        raise FileNotFoundError(f"Fichier teams.json introuvable dans {WYSCOUT}")

    with teams_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for t in data:
        rows.append(
            {
                "team_id": t.get("wyId"),
                "team_name": decode_wyscout_text(t.get("name")),
                "official_name": decode_wyscout_text(t.get("officialName")),
                "country": decode_wyscout_text(t.get("area", {}).get("name")),
                "type": t.get("type"),
            }
        )
    return pd.DataFrame(rows)


def normalize_wyscout_to_statsbomb(df_events: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise les coordonnees Wyscout (0-100) vers le referentiel StatsBomb (120 x 80)
    comme exige dans le Module 1 du cahier des charges :
    x_std = x * 1.2
    y_std = y * 0.8
    """
    df = df_events.copy()
    if "x" in df.columns:
        df["x_std"] = df["x"] * 1.2
    if "y" in df.columns:
        df["y_std"] = df["y"] * 0.8
    if "end_x" in df.columns:
        df["end_x_std"] = df["end_x"] * 1.2
    if "end_y" in df.columns:
        df["end_y_std"] = df["end_y"] * 0.8
    return df
