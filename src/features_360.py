"""StatsBomb 360 spatial context extraction for shots and freeze-frame inspection."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import STATSBOMB
from src.features import GOAL_POST_LEFT, GOAL_POST_RIGHT, GOAL_X, GOAL_Y_CENTER
from src.models_xg import FEATURE_COLUMNS

THREE_SIXTY_FEATURES = [
    "defenders_in_cone",
    "nearest_defender_dist",
    "opponents_within_3m",
    "gk_in_cone",
    "gk_dist_to_goal",
]
FEATURE_COLUMNS_360 = FEATURE_COLUMNS + THREE_SIXTY_FEATURES


def _cross_2d(ox: float, oy: float, ax: float, ay: float, bx: float, by: float) -> float:
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def point_in_triangle(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    tol: float = 1e-9,
) -> bool:
    """Return True if point (px, py) lies inside or on the boundary of triangle ABC."""
    area2 = abs(_cross_2d(ax, ay, bx, by, cx, cy))
    if area2 <= tol:
        return False
    d1 = _cross_2d(ax, ay, bx, by, px, py)
    d2 = _cross_2d(bx, by, cx, cy, px, py)
    d3 = _cross_2d(cx, cy, ax, ay, px, py)
    has_neg = (d1 < -tol) or (d2 < -tol) or (d3 < -tol)
    has_pos = (d1 > tol) or (d2 > tol) or (d3 > tol)
    return not (has_neg and has_pos)


def load_three_sixty_map(match_id: int, statsbomb_root=None) -> dict:
    """Load StatsBomb 360 frames for a match keyed by event_uuid."""
    root = Path(statsbomb_root) if statsbomb_root is not None else STATSBOMB
    ts_path = root / "three-sixty" / f"{int(match_id)}.json"
    if not ts_path.is_file():
        return {}
    frames = json.loads(ts_path.read_text(encoding="utf-8"))
    if not isinstance(frames, list):
        raise ValueError(f"Format 360 invalide pour match_id={match_id}")
    return {frame["event_uuid"]: frame for frame in frames if isinstance(frame, dict) and frame.get("event_uuid")}


def _summarize_shot_frame(sx: float, sy: float, frame: dict | None) -> dict:
    """Compute geometric pressure and blocking features from a 360 freeze_frame."""
    if frame is None or not (math.isfinite(sx) and math.isfinite(sy)):
        return {
            "has_360": 0,
            "defenders_in_cone": np.nan,
            "nearest_defender_dist": np.nan,
            "opponents_within_3m": np.nan,
            "gk_in_cone": np.nan,
            "gk_dist_to_goal": np.nan,
            "visible_opponents": np.nan,
            "visible_teammates": np.nan,
        }

    freeze_frame = frame.get("freeze_frame") or []
    outfield_opp_dists = []
    defenders_in_cone = 0
    opponents_within_3m = 0
    gk_in_cone = np.nan
    gk_dist_to_goal = np.nan
    visible_opponents = 0
    visible_teammates = 0

    for player in freeze_frame:
        loc = player.get("location")
        if not (isinstance(loc, list) and len(loc) >= 2):
            continue
        px, py = float(loc[0]), float(loc[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            continue
        if player.get("actor"):
            continue
        if player.get("teammate"):
            visible_teammates += 1
            continue

        visible_opponents += 1
        in_cone = point_in_triangle(
            px, py, sx, sy, GOAL_X, GOAL_POST_LEFT, GOAL_X, GOAL_POST_RIGHT
        )
        if player.get("keeper"):
            gk_dist_to_goal = math.hypot(GOAL_X - px, GOAL_Y_CENTER - py)
            gk_in_cone = 1.0 if in_cone else 0.0
        else:
            dist = math.hypot(px - sx, py - sy)
            outfield_opp_dists.append(dist)
            if dist <= 3.0:
                opponents_within_3m += 1
            if in_cone:
                defenders_in_cone += 1

    nearest_defender_dist = min(outfield_opp_dists) if outfield_opp_dists else np.nan
    return {
        "has_360": 1,
        "defenders_in_cone": float(defenders_in_cone),
        "nearest_defender_dist": float(nearest_defender_dist) if math.isfinite(nearest_defender_dist) else np.nan,
        "opponents_within_3m": float(opponents_within_3m),
        "gk_in_cone": gk_in_cone,
        "gk_dist_to_goal": gk_dist_to_goal,
        "visible_opponents": float(visible_opponents),
        "visible_teammates": float(visible_teammates),
    }


def extract_360_shot_context(shots_df: pd.DataFrame, statsbomb_root=None) -> pd.DataFrame:
    """Attach StatsBomb 360 spatial context columns to a shots DataFrame."""
    if shots_df.empty:
        out = shots_df.copy()
        for col in ["has_360"] + THREE_SIXTY_FEATURES + ["visible_opponents", "visible_teammates"]:
            out[col] = pd.Series(dtype=float)
        return out

    if "match_id" not in shots_df or "id" not in shots_df:
        raise ValueError("shots_df doit contenir match_id et id pour joindre les donnees 360.")

    frames_by_match = {
        int(mid): load_three_sixty_map(int(mid), statsbomb_root=statsbomb_root)
        for mid in shots_df["match_id"].dropna().unique()
    }

    records = []
    for row in shots_df.itertuples(index=False):
        mid = int(getattr(row, "match_id"))
        eid = getattr(row, "id")
        sx = float(getattr(row, "x"))
        sy = float(getattr(row, "y"))
        frame = frames_by_match.get(mid, {}).get(eid)
        records.append(_summarize_shot_frame(sx, sy, frame))

    context_df = pd.DataFrame(records, index=shots_df.index)
    out = shots_df.copy()
    for col in context_df.columns:
        out[col] = context_df[col]
    return out
