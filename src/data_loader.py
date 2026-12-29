import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

# Force UTF-8 on Windows terminals
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Racine du projet
ROOT = Path(__file__).resolve().parents[1]
STATSBOMB = ROOT / "open-data" / "data"
PROCESSED = ROOT / "data" / "processed"


def read_json(path: Path):
    """Lecture securisee d'un fichier JSON en UTF-8."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_match_catalog(statsbomb_root=None) -> pd.DataFrame:
    """
    Parcourt le dossier matches de StatsBomb et retourne un DataFrame
    contenant uniquement les matchs dont les evenements existent.
    """
    source = Path(statsbomb_root) if statsbomb_root is not None else STATSBOMB
    matches_dir = source / "matches"
    if not matches_dir.is_dir():
        raise FileNotFoundError(
            f"Dossier introuvable : {matches_dir}\n" "Verifiez que le dossier open-data est bien present."
        )

    rows = []
    for comp_season_file in sorted(matches_dir.glob("*/*.json")):
        matches = read_json(comp_season_file)
        for m in matches:
            match_id = m.get("match_id")
            events_path = source / "events" / f"{match_id}.json"
            if not events_path.is_file():
                continue

            rows.append(
                {
                    "match_id": match_id,
                    "match_date": m.get("match_date"),
                    "competition": m.get("competition", {}).get("competition_name"),
                    "country_name": m.get("competition", {}).get("country_name"),
                    "season": m.get("season", {}).get("season_name"),
                    "home_team": m.get("home_team", {}).get("home_team_name"),
                    "away_team": m.get("away_team", {}).get("away_team_name"),
                    "home_score": m.get("home_score"),
                    "away_score": m.get("away_score"),
                    "label": f"{m.get('match_date', '')} | {m.get('home_team', {}).get('home_team_name')} {m.get('home_score')} - {m.get('away_score')} {m.get('away_team', {}).get('away_team_name')}",
                }
            )

    if not rows:
        raise ValueError("Aucun match avec evenements trouve dans open-data/data/matches.")

    df = pd.DataFrame(rows)
    return df


def load_events(match_id: int, statsbomb_root=None) -> pd.DataFrame:
    """
    Charge les evenements d'un match StatsBomb et extrait les coordonnees x, y
    ainsi que les informations cles pour les tirs et les passes.
    """
    source = Path(statsbomb_root) if statsbomb_root is not None else STATSBOMB
    events_path = source / "events" / f"{match_id}.json"
    if not events_path.is_file():
        raise FileNotFoundError(f"Fichier evenements introuvable pour match_id={match_id} : {events_path}")

    raw_events = read_json(events_path)
    df = pd.json_normalize(raw_events)
    df["match_id"] = int(match_id)

    # Extraction securisee des coordonnees de depart (location: [x, y])
    if "location" in df.columns:
        df["x"] = df["location"].apply(lambda loc: loc[0] if isinstance(loc, list) and len(loc) >= 2 else np.nan)
        df["y"] = df["location"].apply(lambda loc: loc[1] if isinstance(loc, list) and len(loc) >= 2 else np.nan)
    else:
        df["x"] = np.nan
        df["y"] = np.nan

    # Extraction des coordonnees de fin de passe (pass.end_location: [x, y])
    if "pass.end_location" in df.columns:
        df["pass_end_x"] = df["pass.end_location"].apply(
            lambda loc: loc[0] if isinstance(loc, list) and len(loc) >= 2 else np.nan
        )
        df["pass_end_y"] = df["pass.end_location"].apply(
            lambda loc: loc[1] if isinstance(loc, list) and len(loc) >= 2 else np.nan
        )
    else:
        df["pass_end_x"] = np.nan
        df["pass_end_y"] = np.nan

    # Extraction des coordonnees de tir (shot.end_location: [x, y, z])
    if "shot.end_location" in df.columns:
        df["shot_end_x"] = df["shot.end_location"].apply(
            lambda loc: loc[0] if isinstance(loc, list) and len(loc) >= 2 else np.nan
        )
        df["shot_end_y"] = df["shot.end_location"].apply(
            lambda loc: loc[1] if isinstance(loc, list) and len(loc) >= 2 else np.nan
        )
    else:
        df["shot_end_x"] = np.nan
        df["shot_end_y"] = np.nan

    # Indicateur de but
    if "shot.outcome.name" in df.columns:
        df["is_goal"] = (df["shot.outcome.name"] == "Goal").astype(int)
    else:
        df["is_goal"] = 0

    return df


if __name__ == "__main__":
    print("=== Verification de l'acces aux donnees StatsBomb ===")
    print(f"Chemin racine: {ROOT}")
    print(f"Chemin StatsBomb: {STATSBOMB}")

    try:
        catalog = load_match_catalog()
        print("[+] Catalogue charge avec succes !")
        print(f"Nombre de matchs avec evenements prets : {len(catalog)}")
        print("\n--- Apercu des matchs disponibles ---")
        print(catalog[["match_id", "competition", "season", "label"]])

        # Tester le chargement du premier match
        test_match_id = int(catalog.iloc[0]["match_id"])
        print(f"\nChargement des evenements pour le match : {test_match_id} ...")
        events_df = load_events(test_match_id)
        print(f"[+] Evenements charges : {len(events_df)} lignes, {len(events_df.columns)} colonnes")

        # Apercu des types d'evenements
        if "type.name" in events_df.columns:
            print("\nTop 5 des types d'evenements :")
            print(events_df["type.name"].value_counts().head())

        # Export test vers data/processed
        PROCESSED.mkdir(parents=True, exist_ok=True)
        sample_path = PROCESSED / f"sample_match_{test_match_id}.csv"
        cols_preview = [
            c
            for c in [
                "id",
                "index",
                "period",
                "minute",
                "second",
                "type.name",
                "team.name",
                "player.name",
                "x",
                "y",
                "pass_end_x",
                "pass_end_y",
                "shot.outcome.name",
                "is_goal",
                "shot.statsbomb_xg",
            ]
            if c in events_df.columns
        ]
        events_df[cols_preview].to_csv(sample_path, index=False)
        print(f"\n[+] Fichier CSV de test exporte dans : {sample_path}")
        print("=== Tout fonctionne parfaitement ! ===")

    except Exception as e:
        print(f"\n[!] Information / Erreur : {e}")
