from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICA = ROOT / "sample-data" / "data"


def available_metrica_games():
    """List games with the two CSV files supported by this loader."""
    games = []
    for folder in METRICA.glob("Sample_Game_*"):
        suffix = folder.name.removeprefix("Sample_Game_")
        if suffix.isdigit() and all(
            (folder / f"Sample_Game_{suffix}_RawTrackingData_{team}_Team.csv").is_file()
            for team in ("Home", "Away")
        ):
            games.append(int(suffix))
    return sorted(games)


def load_metrica_frame(game_id: int = 1, frame_idx: int = 100):
    """
    Charge les positions des joueurs et du ballon pour une frame donnee
    depuis le dataset Metrica Sports Sample Game.
    Retourne deux DataFrames (home_players, away_players) et la position du ballon.
    """
    if frame_idx < 0:
        raise ValueError("frame_idx doit être positif ou nul.")
    game_dir = METRICA / f"Sample_Game_{game_id}"
    home_file = game_dir / f"Sample_Game_{game_id}_RawTrackingData_Home_Team.csv"
    away_file = game_dir / f"Sample_Game_{game_id}_RawTrackingData_Away_Team.csv"
    
    for tracking_file in (home_file, away_file):
        if not tracking_file.is_file():
            raise FileNotFoundError(f"Fichier tracking introuvable : {tracking_file}")
        
    # Lire l'entête
    df_home_raw = pd.read_csv(home_file, skiprows=2, nrows=frame_idx + 1)
    df_away_raw = pd.read_csv(away_file, skiprows=2, nrows=frame_idx + 1)
    if frame_idx >= min(len(df_home_raw), len(df_away_raw)):
        raise ValueError(f"Frame {frame_idx} indisponible dans le match {game_id}.")
    
    row_h = df_home_raw.iloc[frame_idx]
    row_a = df_away_raw.iloc[frame_idx]
    
    home_positions = []
    # Parcourir les colonnes Home
    cols = df_home_raw.columns
    for i in range(3, len(cols) - 2, 2):
        p_name = cols[i]
        x_val = row_h.iloc[i]
        y_val = row_h.iloc[i+1]
        if not np.isnan(x_val) and not np.isnan(y_val):
            # Normalisation vers 120 x 80
            home_positions.append({
                "team": "Home",
                "player": p_name,
                "x": float(x_val) * 120.0,
                "y": float(y_val) * 80.0
            })
            
    away_positions = []
    cols_a = df_away_raw.columns
    for i in range(3, len(cols_a) - 2, 2):
        p_name = cols_a[i]
        x_val = row_a.iloc[i]
        y_val = row_a.iloc[i+1]
        if not np.isnan(x_val) and not np.isnan(y_val):
            away_positions.append({
                "team": "Away",
                "player": p_name,
                "x": float(x_val) * 120.0,
                "y": float(y_val) * 80.0
            })
            
    # Ballon (deux dernières colonnes)
    bx = float(row_h.iloc[-2]) * 120.0
    by = float(row_h.iloc[-1]) * 80.0
    
    columns = ["team", "player", "x", "y"]
    return pd.DataFrame(home_positions, columns=columns), pd.DataFrame(away_positions, columns=columns), (bx, by)


def load_metrica_frame_with_velocities(game_id: int = 1, frame_idx: int = 100, fps: float = 25.0, lookback_frames: int = 8):
    """Load Metrica 25 FPS positions plus finite-difference smoothed velocities (vx, vy, speed_kmh)."""
    home_now, away_now, ball_now = load_metrica_frame(game_id=game_id, frame_idx=frame_idx)
    prev_idx = max(0, int(frame_idx) - int(lookback_frames))
    dt = max((int(frame_idx) - prev_idx) / max(fps, 1.0), 0.04)

    if prev_idx < int(frame_idx):
        home_prev, away_prev, _ = load_metrica_frame(game_id=game_id, frame_idx=prev_idx)
    else:
        home_prev, away_prev = home_now.copy(), away_now.copy()

    def _attach_vel(curr_df: pd.DataFrame, prev_df: pd.DataFrame) -> pd.DataFrame:
        out = curr_df.copy()
        if out.empty:
            out["vx"] = []
            out["vy"] = []
            out["speed_kmh"] = []
            return out
        prev_map = {r["player"]: (float(r["x"]), float(r["y"])) for _, r in prev_df.iterrows()}
        vxs, vys, kmhs = [], [], []
        for _, r in out.iterrows():
            px, py = prev_map.get(r["player"], (float(r["x"]), float(r["y"])))
            vx = (float(r["x"]) - px) / dt if int(frame_idx) > prev_idx else 0.0
            vy = (float(r["y"]) - py) / dt if int(frame_idx) > prev_idx else 0.0
            # Physical speed in km/h on 105m x 68m UEFA pitch
            speed_mps = float(np.hypot(vx * (105.0 / 120.0), vy * (68.0 / 80.0)))
            if speed_mps > 10.8:
                scale = 10.8 / speed_mps
                vx *= scale
                vy *= scale
                speed_mps = 10.8
            vxs.append(round(vx, 3))
            vys.append(round(vy, 3))
            kmhs.append(round(speed_mps * 3.6, 1))
        out["vx"] = vxs
        out["vy"] = vys
        out["speed_kmh"] = kmhs
        return out

    return _attach_vel(home_now, home_prev), _attach_vel(away_now, away_prev), ball_now
