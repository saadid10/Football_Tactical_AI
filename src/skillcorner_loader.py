"""Read-only loaders for the public SkillCorner Open Data sample."""

from __future__ import annotations

import bisect
import json
import math
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "corpora" / "skillcorner_open_data" / "data"
_LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"
_FRAME_RE = re.compile(rb'^\s*\{\s*"frame"\s*:\s*(-?\d+)')
_PERIOD_RE = re.compile(rb'"period"\s*:\s*(\d+|null)')

EVENT_COLUMNS = (
    "event_id",
    "frame_start",
    "frame_end",
    "time_start",
    "time_end",
    "minute_start",
    "second_start",
    "period",
    "event_type",
    "event_subtype",
    "player_id",
    "player_name",
    "team_id",
    "team_shortname",
    "x_start",
    "y_start",
    "x_end",
    "y_end",
    "lead_to_shot",
    "lead_to_goal",
    "xthreat",
    "dangerous",
    "pass_ahead",
)

PHASE_COLUMNS = (
    "index",
    "match_id",
    "frame_start",
    "frame_end",
    "time_start",
    "time_end",
    "period",
    "team_in_possession_shortname",
    "team_in_possession_phase_type",
    "team_out_of_possession_phase_type",
    "team_possession_lead_to_shot",
    "team_possession_lead_to_goal",
)


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def is_lfs_pointer(path: str | Path) -> bool:
    """Return True when a working-tree file is still a Git LFS pointer."""
    try:
        with Path(path).open("rb") as source:
            return source.readline(128).startswith(_LFS_PREFIX)
    except OSError:
        return False


def load_match_metadata(match_id: int, data_root: str | Path = DEFAULT_DATA_ROOT) -> dict:
    path = Path(data_root) / "matches" / str(int(match_id)) / f"{int(match_id)}_match.json"
    if not path.is_file():
        raise FileNotFoundError(f"SkillCorner metadata missing for match {match_id}: {path}")
    return _read_json(path)


def load_skillcorner_catalog(data_root: str | Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    """Return catalogue matches whose tracking payloads are actually present."""
    data_root = Path(data_root)
    catalogue_path = data_root / "matches.json"
    if not catalogue_path.is_file():
        raise FileNotFoundError(f"SkillCorner catalogue not found: {catalogue_path}")

    rows = []
    for item in _read_json(catalogue_path):
        match_id = int(item["id"])
        folder = data_root / "matches" / str(match_id)
        tracking_path = folder / f"{match_id}_tracking_extrapolated.jsonl"
        metadata_path = folder / f"{match_id}_match.json"
        events_path = folder / f"{match_id}_dynamic_events.csv"
        phases_path = folder / f"{match_id}_phases_of_play.csv"
        if not metadata_path.is_file() or not tracking_path.is_file():
            continue
        if tracking_path.stat().st_size < 1_000_000 or is_lfs_pointer(tracking_path):
            continue

        metadata = _read_json(metadata_path)
        home = metadata.get("home_team") or {}
        away = metadata.get("away_team") or {}
        edition = metadata.get("competition_edition") or {}
        competition = (edition.get("competition") or {}).get("name", "Compétition inconnue")
        season = (edition.get("season") or {}).get("name", "")
        date_value = pd.to_datetime(metadata.get("date_time"), utc=True, errors="coerce")
        date_label = date_value.strftime("%Y-%m-%d") if pd.notna(date_value) else "Date inconnue"
        home_name = home.get("short_name") or home.get("name") or "Domicile"
        away_name = away.get("short_name") or away.get("name") or "Extérieur"
        home_score = metadata.get("home_team_score")
        away_score = metadata.get("away_team_score")
        score = f"{home_score}–{away_score}" if home_score is not None and away_score is not None else "score N/D"
        label = f"{date_label} · {home_name} {score} {away_name} · {competition} {season}".strip()
        rows.append(
            {
                "match_id": match_id,
                "date_time": metadata.get("date_time"),
                "home_team": home_name,
                "away_team": away_name,
                "home_score": home_score,
                "away_score": away_score,
                "competition": competition,
                "season": season,
                "label": label,
                "tracking_path": str(tracking_path),
                "events_path": str(events_path) if events_path.is_file() else None,
                "phases_path": str(phases_path) if phases_path.is_file() else None,
            }
        )

    if not rows:
        raise ValueError(
            "Aucun match SkillCorner avec un fichier tracking complet. "
            "Vérifiez que les objets Git LFS ont bien été téléchargés."
        )
    return pd.DataFrame(rows).sort_values(["date_time", "match_id"]).reset_index(drop=True)


def build_tracking_index(path: str | Path) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Index JSONL byte offsets so a frame can be read without loading a whole match."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Tracking file not found: {path}")
    if is_lfs_pointer(path):
        raise ValueError(f"Tracking file is only an LFS pointer, not downloaded data: {path}")

    frames: list[int] = []
    offsets: list[int] = []
    periods: list[int] = []
    with path.open("rb") as source:
        while True:
            offset = source.tell()
            line = source.readline()
            if not line:
                break
            frame_match = _FRAME_RE.search(line)
            if frame_match is None:
                continue
            period_match = _PERIOD_RE.search(line)
            period_value = -1
            if period_match is not None and period_match.group(1) != b"null":
                period_value = int(period_match.group(1))
            frames.append(int(frame_match.group(1)))
            offsets.append(offset)
            periods.append(period_value)

    if not frames:
        raise ValueError(f"No frame records found in tracking file: {path}")
    if any(current < previous for previous, current in zip(frames, frames[1:])):
        raise ValueError(f"Tracking frame numbers are not in increasing order: {path}")
    return tuple(frames), tuple(offsets), tuple(periods)


def nearest_available_frame(frame_numbers, target: int) -> int:
    """Return the closest frame number present in a period."""
    if not frame_numbers:
        raise ValueError("No frames are available for this period.")
    target = int(target)
    position = bisect.bisect_left(frame_numbers, target)
    if position == 0:
        return int(frame_numbers[0])
    if position >= len(frame_numbers):
        return int(frame_numbers[-1])
    before, after = int(frame_numbers[position - 1]), int(frame_numbers[position])
    return before if target - before <= after - target else after


def load_tracking_frame(
    path: str | Path,
    frame_number: int,
    frame_index: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
) -> dict:
    """Read one JSONL record by its indexed frame number."""
    frames, offsets, _periods = frame_index
    position = bisect.bisect_left(frames, int(frame_number))
    if position >= len(frames) or frames[position] != int(frame_number):
        raise KeyError(f"Frame {frame_number} is not present in this tracking file.")
    with Path(path).open("rb") as source:
        source.seek(offsets[position])
        return json.loads(source.readline())


def tracking_player_rows(frame: dict, metadata: dict) -> list[dict]:
    """Join tracking object IDs to player/team names from match metadata."""
    home = metadata.get("home_team") or {}
    away = metadata.get("away_team") or {}
    team_names = {
        int(home["id"]): home.get("short_name") or home.get("name") or "Domicile",
        int(away["id"]): away.get("short_name") or away.get("name") or "Extérieur",
    }
    roster = {}
    for player in metadata.get("players") or []:
        try:
            roster[int(player["id"])] = player
        except (KeyError, TypeError, ValueError):
            continue

    rows = []
    for player in frame.get("player_data") or []:
        try:
            player_id = int(player["player_id"])
            x, y = float(player["x"]), float(player["y"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(x) or not math.isfinite(y):
            continue
        roster_player = roster.get(player_id, {})
        try:
            team_id = int(roster_player["team_id"])
        except (KeyError, TypeError, ValueError):
            team_id = None
        role = roster_player.get("player_role") or {}
        rows.append(
            {
                "player_id": player_id,
                "name": roster_player.get("short_name") or f"#{player_id}",
                "team_id": team_id,
                "team_name": team_names.get(team_id, "Équipe inconnue"),
                "role": role.get("acronym", ""),
                "x": x,
                "y": y,
                "is_detected": bool(player.get("is_detected", False)),
            }
        )
    return rows


def summarize_tracking_match(
    path: str | Path,
    metadata: dict,
    bins_x: int = 14,
    bins_y: int = 9,
) -> dict:
    """Stream one match once and produce cautious player occupancy and team-shape summaries."""
    path = Path(path)
    if is_lfs_pointer(path):
        raise ValueError(f"Tracking file is only an LFS pointer, not downloaded data: {path}")
    if bins_x < 1 or bins_y < 1:
        raise ValueError("Heatmap bin counts must be positive.")

    pitch_length = float(metadata.get("pitch_length") or 105.0)
    pitch_width = float(metadata.get("pitch_width") or 68.0)
    half_length, half_width = pitch_length / 2.0, pitch_width / 2.0
    home = metadata.get("home_team") or {}
    away = metadata.get("away_team") or {}
    team_names = {
        int(home["id"]): home.get("short_name") or home.get("name") or "Domicile",
        int(away["id"]): away.get("short_name") or away.get("name") or "Extérieur",
    }

    players = {}
    for player in metadata.get("players") or []:
        try:
            player_id = int(player["id"])
            team_id = int(player["team_id"])
        except (KeyError, TypeError, ValueError):
            continue
        playing_time = player.get("playing_time") or {}
        total_time = playing_time.get("total") or {}
        role = player.get("player_role") or {}
        histogram = [[0 for _ in range(bins_x)] for _ in range(bins_y)]
        players[player_id] = {
            "player_id": player_id,
            "name": player.get("short_name") or f"#{player_id}",
            "team_id": team_id,
            "team_name": team_names.get(team_id, "Équipe inconnue"),
            "role": role.get("acronym", ""),
            "minutes_played": total_time.get("minutes_played"),
            "observations": 0,
            "detected": 0,
            "sum_x": 0.0,
            "sum_y": 0.0,
            "heatmap": histogram,
        }

    period_frames: dict[int, int] = {}
    team_shapes = {
        team_id: {"team_id": team_id, "team_name": team_name, "length_sum": 0.0, "width_sum": 0.0, "frames": 0}
        for team_id, team_name in team_names.items()
    }
    out_of_pitch_observations = 0
    indexed_frames = 0
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            try:
                frame = json.loads(line)
                period_number = int(frame.get("period"))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            if period_number not in (1, 2):
                continue
            indexed_frames += 1
            period_frames[period_number] = period_frames.get(period_number, 0) + 1
            positions_by_team: dict[int, list[tuple[float, float]]] = {}

            for item in frame.get("player_data") or []:
                try:
                    player_id = int(item["player_id"])
                    x, y = float(item["x"]), float(item["y"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not math.isfinite(x) or not math.isfinite(y):
                    continue
                player = players.get(player_id)
                if player is None:
                    continue
                if x < -half_length or x > half_length or y < -half_width or y > half_width:
                    out_of_pitch_observations += 1
                    continue

                player["observations"] += 1
                player["detected"] += int(bool(item.get("is_detected", False)))
                player["sum_x"] += x
                player["sum_y"] += y
                x_bin = min(bins_x - 1, int((x + half_length) / pitch_length * bins_x))
                y_bin = min(bins_y - 1, int((y + half_width) / pitch_width * bins_y))
                player["heatmap"][y_bin][x_bin] += 1
                positions_by_team.setdefault(player["team_id"], []).append((x, y))

            for team_id, positions in positions_by_team.items():
                if len(positions) < 8:
                    continue
                shape = team_shapes.get(team_id)
                if shape is None:
                    continue
                xs = [point[0] for point in positions]
                ys = [point[1] for point in positions]
                shape["length_sum"] += max(xs) - min(xs)
                shape["width_sum"] += max(ys) - min(ys)
                shape["frames"] += 1

    player_rows = []
    for player in players.values():
        observations = player["observations"]
        player_rows.append(
            {
                "player_id": player["player_id"],
                "name": player["name"],
                "team_id": player["team_id"],
                "team_name": player["team_name"],
                "role": player["role"],
                "minutes_played": player["minutes_played"],
                "observations": observations,
                "detected_pct": 100.0 * player["detected"] / observations if observations else None,
                "mean_x": player["sum_x"] / observations if observations else None,
                "mean_y": player["sum_y"] / observations if observations else None,
                "heatmap": player["heatmap"],
            }
        )

    team_rows = []
    for shape in team_shapes.values():
        count = shape["frames"]
        team_rows.append(
            {
                "team_id": shape["team_id"],
                "team_name": shape["team_name"],
                "mean_length_m": shape["length_sum"] / count if count else None,
                "mean_width_m": shape["width_sum"] / count if count else None,
                "frames_with_8plus_players": count,
            }
        )

    return {
        "indexed_frames": indexed_frames,
        "period_frames": period_frames,
        "players": player_rows,
        "teams": team_rows,
        "out_of_pitch_observations": out_of_pitch_observations,
        "pitch_length": pitch_length,
        "pitch_width": pitch_width,
    }


def load_dynamic_events(match_id: int, data_root: str | Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    path = Path(data_root) / "matches" / str(int(match_id)) / f"{int(match_id)}_dynamic_events.csv"
    if not path.is_file():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    wanted = set(EVENT_COLUMNS)
    events = pd.read_csv(path, usecols=lambda column: column in wanted)
    for column in (
        "frame_start",
        "frame_end",
        "minute_start",
        "second_start",
        "period",
        "player_id",
        "team_id",
        "xthreat",
    ):
        if column in events:
            events[column] = pd.to_numeric(events[column], errors="coerce")
    return events


def load_phases_of_play(match_id: int, data_root: str | Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    path = Path(data_root) / "matches" / str(int(match_id)) / f"{int(match_id)}_phases_of_play.csv"
    if not path.is_file():
        return pd.DataFrame(columns=PHASE_COLUMNS)
    wanted = set(PHASE_COLUMNS)
    phases = pd.read_csv(path, usecols=lambda column: column in wanted)
    for column in ("frame_start", "frame_end", "period"):
        if column in phases:
            phases[column] = pd.to_numeric(phases[column], errors="coerce")
    return phases
