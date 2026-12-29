"""Cross-Source Entity Resolution Bridge (StatsBomb Match Players <-> Wyscout Per-90 Scouting)
and Standardized 120x80 Adapter for SkillCorner 10 FPS Broadcast Tracking.

Eliminates dataset silos by:
  1. Matching StatsBomb match actors (World Cup 2022 & Premier League 2015/16) to their
     multi-season Wyscout Per-90 Tactical Role & Cosine Similarity profiles via accent-folded
     surname + initial + alias resolution.
  2. Projecting SkillCorner center-origin meter coordinates ([-52.5..52.5] x [-34..34]) onto
     the unified Football Tactical AI 120 x 80 pitch with instantaneous velocity vectors.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from src.skillcorner_loader import (
    DEFAULT_DATA_ROOT as SKILLCORNER_DATA_ROOT,
    build_tracking_index,
    load_match_metadata,
    load_skillcorner_catalog,
    load_tracking_frame,
    nearest_available_frame,
    tracking_player_rows,
)
from src.wyscout_loader import decode_wyscout_text

ROOT = Path(__file__).resolve().parents[1]

# High-precision canonical aliases for players whose full StatsBomb legal names differ from Wyscout shortName
STATSBOMB_TO_WYSCOUT_SHORT: dict[str, str] = {
    "kylian mbappe lottin": "k. mbappe",
    "lionel andres messi cuccittini": "l. messi",
    "cristiano ronaldo dos santos aveiro": "cristiano ronaldo",
    "neymar da silva santos junior": "neymar",
    "achraf hakimi mouh": "a. hakimi",
    "hakim ziyech": "h. ziyech",
    "youssef en nesyri": "y. en-nesyri",
    "sofiane boufal": "s. boufal",
    "sofyan amrabat": "s. amrabat",
    "yassine bounou": "bounou",
    "antoine griezmann": "a. griezmann",
    "olivier giroud": "o. giroud",
    "ousmane dembele": "o. dembele",
    "raphael varane": "r. varane",
    "theo bernard francois hernandez": "t. hernandez",
    "lucas francois bernard hernandez": "l. hernandez",
    "luka modric": "l. modric",
    "ivan perisic": "i. perisic",
    "mateo kovacic": "m. kovacic",
    "marcelo brozovic": "m. brozovic",
    "kevin de bruyne": "k. de bruyne",
    "eden hazard": "e. hazard",
    "romelu lukaku menama": "r. lukaku",
    "harry kane": "h. kane",
    "raheem sterling": "r. sterling",
    "marcus rashford": "m. rashford",
    "riyad mahrez": "r. mahrez",
    "jamie vardy": "j. vardy",
    "ngolo kante": "n. kante",
    "mesut ozil": "m. ozil",
    "alexis alejandro sanchez sanchez": "a. sanchez",
    "sergio leonel aguero del castillo": "s. aguero",
    "angel fabian di maria hernandez": "a. di maria",
    "nicolas hernan otamendi": "n. otamendi",
    "rodrigo hernandez cascante": "rodri",
    "sergio busquets i burgos": "sergio busquets",
    "jordi alba ramos": "jordi alba",
    "alvaro borja morata martin": "alvaro morata",
    "robert lewandowski": "r. lewandowski",
    "ilkay gundogan": "i. gundogan",
    "thomas muller": "t. muller",
    "joshua kimmich": "j. kimmich",
    "virgil van dijk": "v. van dijk",
    "memphis depay": "m. depay",
    "bruno miguel borges fernandes": "bruno fernandes",
    "bernardo mota veiga de carvalho e silva": "bernardo silva",
    "raphael guerreiro": "r. guerreiro",
    "pepe kepler laveran lima ferreira": "pepe",
    "carlos henrique casimiro": "casemiro",
    "thiago emiliano da silva": "thiago silva",
    "marcos aoas correa": "marquinhos",
}


def _fold(text: Any) -> str:
    raw = unicodedata.normalize("NFKD", str(text or ""))
    clean = "".join(ch for ch in raw if not unicodedata.combining(ch)).casefold()
    for ch in ("'", "’", "-", ".", ","):
        clean = clean.replace(ch, " ")
    return " ".join(clean.split())


@lru_cache(maxsize=1)
def _load_per90_index(csv_mtime_ns: int) -> tuple[pd.DataFrame, dict[str, list[int]], dict[tuple[str, str], list[int]]]:
    path = ROOT / "reports/scouting_per90_roles.csv"
    df = pd.read_csv(path)
    df["clean_short"] = df["short_name"].map(decode_wyscout_text)
    df["clean_teams"] = df["observed_teams"].map(decode_wyscout_text)

    exact_short_map: dict[str, list[int]] = {}
    init_surname_map: dict[tuple[str, str], list[int]] = {}

    for idx, row in df.iterrows():
        folded = _fold(row["clean_short"])
        exact_short_map.setdefault(folded, []).append(int(idx))
        tokens = folded.split()
        if len(tokens) >= 2:
            init_surname_map.setdefault((tokens[0][0], tokens[-1]), []).append(int(idx))
            if len(tokens) >= 3:
                init_surname_map.setdefault((tokens[0][0], f"{tokens[-2]} {tokens[-1]}"), []).append(int(idx))
    return df, exact_short_map, init_surname_map


def resolve_statsbomb_players_to_wyscout(player_names: list[str]) -> list[dict[str, Any]]:
    """Match a list of StatsBomb match player names to Wyscout Per-90 Tactical Role profiles."""
    per90_path = ROOT / "reports/scouting_per90_roles.csv"
    if not per90_path.is_file():
        return []
    df, exact_map, init_map = _load_per90_index(per90_path.stat().st_mtime_ns)

    linked: list[dict[str, Any]] = []
    seen_profiles: set[str] = set()

    for sb_name in sorted({str(n).strip() for n in player_names if n and pd.notna(n)}):
        folded_sb = _fold(sb_name)
        if not folded_sb:
            continue

        cand_indices: list[int] = []
        alias_target = STATSBOMB_TO_WYSCOUT_SHORT.get(folded_sb)
        if alias_target:
            cand_indices = exact_map.get(_fold(alias_target), [])

        if not cand_indices and folded_sb in exact_map:
            cand_indices = exact_map[folded_sb]

        if not cand_indices:
            tokens = folded_sb.split()
            if len(tokens) >= 2:
                first_init = tokens[0][0]
                # Try last token and two-word compound surname (e.g. "de bruyne", "van dijk", "en nesyri")
                cand_indices = init_map.get((first_init, tokens[-1]), [])
                if not cand_indices and len(tokens) >= 3:
                    cand_indices = init_map.get((first_init, f"{tokens[-2]} {tokens[-1]}"), [])

        if len(cand_indices) == 1 or (len(cand_indices) > 1 and alias_target is not None):
            # Pick profile with most official minutes if player transferred mid-season across 2 leagues
            best_idx = max(cand_indices, key=lambda i: float(df.loc[i, "official_minutes"]))
            row = df.loc[best_idx]
            pid = str(row["profile_id"])
            if pid in seen_profiles:
                continue
            seen_profiles.add(pid)
            linked.append(
                {
                    "statsbomb_name": sb_name,
                    "profile_id": pid,
                    "wyscout_name": str(row["clean_short"]),
                    "competition": str(row["competition"]),
                    "clubs_2017_18": str(row["clean_teams"]),
                    "tactical_role": str(row["tactical_role"]),
                    "official_minutes": float(row["official_minutes"]),
                    "passes_per90": round(float(row["passes_per90"]), 2),
                    "progressive_passes_per90": round(float(row["progressive_passes_per90"]), 2),
                    "shots_per90": round(float(row["shots_per90"]), 2),
                    "accelerations_per90": round(float(row["accelerations_per90"]), 2),
                }
            )

    return linked


def load_skillcorner_120x80_frame(
    match_id: int,
    requested_frame: int | None = None,
    period_number: int = 1,
    lookback_frames: int = 5,
    data_root: str | Path = SKILLCORNER_DATA_ROOT,
) -> dict[str, Any]:
    """Load a SkillCorner 10 FPS frame projected onto standardized 120x80 coordinates with velocities."""
    cat = load_skillcorner_catalog(data_root)
    hit = cat.loc[cat["match_id"].eq(int(match_id))]
    if hit.empty:
        raise KeyError(f"Match SkillCorner introuvable : {match_id}")
    row = hit.iloc[0]
    t_path = Path(row["tracking_path"])
    metadata = load_match_metadata(int(match_id), data_root)
    idx_tuple = build_tracking_index(t_path)
    all_frames, _, all_periods = idx_tuple

    p_frames = [f for f, p in zip(all_frames, all_periods) if int(p) == int(period_number)]
    if not p_frames:
        p_frames = list(all_frames)

    if requested_frame is None:
        target_f = p_frames[min(120, len(p_frames) - 1)]
    else:
        target_f = nearest_available_frame(p_frames, int(requested_frame))

    cur_pos_idx = p_frames.index(target_f) if target_f in p_frames else 0
    prev_f = p_frames[max(0, cur_pos_idx - lookback_frames)]
    dt = max((target_f - prev_f) * 0.10, 0.10)  # SkillCorner = 10 FPS

    cur_rec = load_tracking_frame(t_path, target_f, idx_tuple)
    prev_rec = load_tracking_frame(t_path, prev_f, idx_tuple) if prev_f != target_f else cur_rec

    # SkillCorner coordinates: x in [-52.5..52.5], y in [-34..34] -> StatsBomb [0..120] x [0..80]
    def _to_sb(xm: float, ym: float) -> tuple[float, float]:
        sb_x = float(np.clip((xm + 52.5) * (120.0 / 105.0), 0.0, 120.0))
        sb_y = float(np.clip((34.0 - ym) * (80.0 / 68.0), 0.0, 80.0))
        return sb_x, sb_y

    prev_rows = {int(r["player_id"]): _to_sb(r["x"], r["y"]) for r in tracking_player_rows(prev_rec, metadata)}
    cur_rows = tracking_player_rows(cur_rec, metadata)

    home_meta = metadata.get("home_team") or {}
    away_meta = metadata.get("away_team") or {}
    home_id = int(home_meta.get("id", -1))
    home_name = str(home_meta.get("short_name") or home_meta.get("name") or "Domicile")
    away_name = str(away_meta.get("short_name") or away_meta.get("name") or "Extérieur")

    home_list, away_list = [], []
    for r in cur_rows:
        sx, sy = _to_sb(r["x"], r["y"])
        pid = int(r["player_id"])
        if prev_f != target_f and pid in prev_rows:
            px, py = prev_rows[pid]
            vx, vy = (sx - px) / dt, (sy - py) / dt
        else:
            vx, vy = 0.0, 0.0
        sp_mps = math.hypot(vx * (105.0 / 120.0), vy * (68.0 / 80.0))
        if sp_mps > 10.8:
            sc = 10.8 / sp_mps
            vx *= sc
            vy *= sc
            sp_mps = 10.8
        entry = {
            "player_id": pid,
            "player": str(r["name"]),
            "role": str(r["role"] or ""),
            "x": sx,
            "y": sy,
            "vx": round(vx, 3),
            "vy": round(vy, 3),
            "speed_kmh": round(sp_mps * 3.6, 1),
            "is_detected": bool(r["is_detected"]),
        }
        if int(r["team_id"] or -2) == home_id:
            entry["team"] = "Home"
            home_list.append(entry)
        else:
            entry["team"] = "Away"
            away_list.append(entry)

    ball = cur_rec.get("ball_data") or {}
    ball_sb = (math.nan, math.nan)
    if ball.get("x") is not None and ball.get("y") is not None:
        try:
            bx_m, by_m = float(ball["x"]), float(ball["y"])
            if math.isfinite(bx_m) and math.isfinite(by_m):
                ball_sb = _to_sb(bx_m, by_m)
        except (TypeError, ValueError):
            pass

    return {
        "match_id": int(match_id),
        "label": str(row["label"]),
        "home_name": home_name,
        "away_name": away_name,
        "actual_frame": int(target_f),
        "min_frame": int(p_frames[0]),
        "max_frame": int(p_frames[-1]),
        "timestamp": str(cur_rec.get("timestamp") or "N/D"),
        "home_df": pd.DataFrame(home_list),
        "away_df": pd.DataFrame(away_list),
        "ball_xy": ball_sb,
    }
