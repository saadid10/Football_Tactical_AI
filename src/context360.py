"""Event-ID aligned StatsBomb 360 context; visible players are not all players.

All lengths are in the provider's normalized 120 x 80 reference, not metres.
Only information at the action's own UUID is used. Missing coverage stays missing.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import ROOT
from src.models_xg import FEATURE_COLUMNS
from src.season_corpus import sha256

CORPUS_360 = ROOT / "data/corpora/statsbomb_360_men"
REPORTS_360 = ROOT / "reports/context_360"
MODEL_360 = ROOT / "models/xg_context_360.joblib"
CONTEXT_FEATURES = [
    "nearest_visible_defender_distance",
    "visible_defenders_within_5",
    "visible_defenders_in_shot_triangle",
    "visible_keeper_distance_to_goal",
    "keeper_visible",
    "visible_pitch_fraction",
    "local_radius_5_fully_visible",
]
FEATURES_360 = FEATURE_COLUMNS + CONTEXT_FEATURES
PARTICLE_TOLERANCE = 1e-8


def polygon_vertices(flat):
    if not isinstance(flat, list) or len(flat) < 6 or len(flat) % 2:
        return []
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in flat):
        return []
    points = [(float(flat[i]), float(flat[i + 1])) for i in range(0, len(flat), 2)]
    if points[0] == points[-1]:
        points.pop()
    return points if len(set(points)) >= 3 else []


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))) / 2


def pitch_clipped_polygon(points):
    """Sutherland-Hodgman clipping to the pitch rectangle; no source mutation."""
    vertices = list(points)
    for axis, bound, lower in [(0, 0, True), (0, 120, False), (1, 0, True), (1, 80, False)]:
        if not vertices:
            break
        output = []
        for a, b in zip(vertices[-1:] + vertices[:-1], vertices):
            inside_a = a[axis] >= bound if lower else a[axis] <= bound
            inside_b = b[axis] >= bound if lower else b[axis] <= bound
            if inside_a != inside_b:
                t = (bound - a[axis]) / (b[axis] - a[axis])
                output.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if inside_b:
                output.append(b)
        vertices = output
    return vertices


def distance_to_segment(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    norm = dx * dx + dy * dy
    t = max(0, min(1, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / norm)) if norm else 0
    return math.hypot(point[0] - a[0] - t * dx, point[1] - a[1] - t * dy)


def point_in_polygon(point, vertices):
    if len(vertices) < 3:
        return False
    inside = False
    x, y = point
    for a, b in zip(vertices, vertices[1:] + vertices[:1]):
        if distance_to_segment(point, a, b) <= PARTICLE_TOLERANCE:
            return True
        if (a[1] > y) != (b[1] > y) and x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            inside = not inside
    return inside


def point_in_shot_triangle(point, actor):
    a, b, c = actor, (120.0, 36.0), (120.0, 44.0)

    def cross(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    if abs(cross(a, b, c)) <= PARTICLE_TOLERANCE:
        return False
    values = [cross(a, b, point), cross(b, c, point), cross(c, a, point)]
    return min(values) >= -PARTICLE_TOLERANCE or max(values) <= PARTICLE_TOLERANCE


def validate_frames(frames, event_ids):
    if not isinstance(frames, list) or not frames:
        raise ValueError("360 file must contain a non-empty list of frames.")
    ids = [frame.get("event_uuid") for frame in frames if isinstance(frame, dict)]
    if len(ids) != len(frames) or any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Missing or duplicate 360 event UUID.")
    empty_polygons = bad_actor_count = 0
    for frame in frames:
        players = frame.get("freeze_frame")
        if not isinstance(players, list):
            raise ValueError("Missing freeze_frame player list.")
        for player in players:
            if not isinstance(player, dict) or any(
                type(player.get(flag)) is not bool for flag in ["actor", "teammate", "keeper"]
            ):
                raise ValueError("Invalid player flags in freeze frame.")
            loc = player.get("location")
            if not (
                isinstance(loc, list)
                and len(loc) == 2
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in loc)
            ):
                raise ValueError("Invalid 360 player coordinates.")
        empty_polygons += not bool(polygon_vertices(frame.get("visible_area")))
        bad_actor_count += sum(player["actor"] for player in players) != 1
    orphans = set(ids) - set(event_ids)
    return {
        "frames": len(frames),
        "orphan_event_uuids": len(orphans),
        "frames_without_visible_polygon": int(empty_polygons),
        "frames_without_single_actor": int(bad_actor_count),
    }


def load_frame_index(match_id, corpus=CORPUS_360):
    path = Path(corpus) / "three-sixty" / f"{int(match_id)}.json"
    if not path.is_file():
        return {}
    frames = json.loads(path.read_text(encoding="utf-8"))
    ids = [frame["event_uuid"] for frame in frames]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate 360 event UUID; ambiguous alignment.")
    return dict(zip(ids, frames))


def context_for_event(event, frame):
    """Return visible-context measurements and an explicit eligibility reason.

    Zero visible opponents is an observed count, never proof of zero opponents.
    Nearest defender / keeper distances stay NaN when not observed.
    """
    result = {name: np.nan for name in CONTEXT_FEATURES}
    result.update(
        {
            "has_360": False,
            "context_eligible": False,
            "context_reason": "no_matching_frame",
            "visible_defenders": np.nan,
            "actor_alignment_error": np.nan,
        }
    )
    if frame is None:
        return result
    if str(event.get("id")) != frame.get("event_uuid"):
        raise ValueError("360 frame UUID does not match its event.")
    result["has_360"] = True
    actor = (event.get("x"), event.get("y"))
    if not all(isinstance(v, (int, float, np.number)) and math.isfinite(v) for v in actor):
        result["context_reason"] = "missing_event_location"
        return result
    if not (0 <= actor[0] <= 120 and 0 <= actor[1] <= 80):
        result["context_reason"] = "event_outside_pitch"
        return result
    players = frame.get("freeze_frame", [])
    actors = [p for p in players if p.get("actor")]
    if len(actors) != 1 or not actors[0].get("teammate"):
        result["context_reason"] = "actor_not_uniquely_visible"
        return result
    alignment = math.dist(actor, actors[0]["location"])
    result["actor_alignment_error"] = alignment
    if alignment > 1.0:
        result["context_reason"] = "actor_event_misaligned"
        return result
    polygon = pitch_clipped_polygon(polygon_vertices(frame.get("visible_area")))
    area = polygon_area(polygon)
    if area <= 0 or not point_in_polygon(actor, polygon):
        result["context_reason"] = "actor_not_in_visible_area"
        return result
    opponents = [p for p in players if not p.get("teammate")]
    defenders = [p for p in opponents if not p.get("keeper")]
    keepers = [p for p in opponents if p.get("keeper")]
    if len(keepers) > 1:
        result["context_reason"] = "ambiguous_opponent_keeper"
        return result
    distances = [math.dist(actor, p["location"]) for p in defenders]
    result.update(
        {
            "context_eligible": True,
            "context_reason": "eligible",
            "visible_defenders": len(defenders),
            "nearest_visible_defender_distance": min(distances) if distances else np.nan,
            "visible_defenders_within_5": sum(d <= 5.0 for d in distances),
            "visible_defenders_in_shot_triangle": sum(point_in_shot_triangle(p["location"], actor) for p in defenders),
            "visible_keeper_distance_to_goal": math.dist(keepers[0]["location"], (120, 40)) if keepers else np.nan,
            "keeper_visible": int(bool(keepers)),
            "visible_pitch_fraction": min(1.0, area / (120 * 80)),
            "local_radius_5_fully_visible": int(
                min(distance_to_segment(actor, a, b) for a, b in zip(polygon, polygon[1:] + polygon[:1])) >= 5.0
            ),
        }
    )
    return result


def add_context(shots, index):
    if shots.empty:
        return shots.copy()
    context = [context_for_event(row, index.get(str(row["id"]))) for row in shots.to_dict("records")]
    return pd.concat([shots.reset_index(drop=True), pd.DataFrame(context)], axis=1)


def make_360_split(matches):
    """Hold out the entire Euro 2024 before reading any event/shot outcomes."""
    if len({int(m["match_id"]) for m in matches}) != len(matches):
        raise ValueError("Duplicate fixture IDs.")

    def key(m):
        return (m["match_date"], m.get("kick_off") or "", int(m["match_id"]))

    test = sorted(
        [m for m in matches if m["competition"]["competition_id"] == 55 and m["season"]["season_id"] == 282], key=key
    )
    development = sorted([m for m in matches if m not in test], key=key)
    if len(test) != 51 or len(development) < 100:
        raise ValueError("Expected all 51 Euro 2024 fixtures and at least 100 development fixtures.")

    def timestamp(m):
        return (m["match_date"], m.get("kick_off") or "")

    if max(map(timestamp, development)) >= min(map(timestamp, test)):
        raise ValueError("Development overlaps or follows the reserved competition.")
    boundary = timestamp(development[-math.ceil(0.2 * len(development))])
    train = [m for m in development if timestamp(m) < boundary]
    calibration = [m for m in development if timestamp(m) >= boundary]
    return {
        "train_match_ids": [int(m["match_id"]) for m in train],
        "calibration_match_ids": [int(m["match_id"]) for m in calibration],
        "test_match_ids": [int(m["match_id"]) for m in test],
        "protocol": "Euro 2024 held-out competition; preceding development split chronologically, with whole kick-off groups for calibration",
        "test_policy": "Fixed comparison of baseline and +360 on identical eligible shots. Never select or tune using final Euro 2024 metrics.",
    }


def verified_360_manifest(check_hashes=True):
    manifest = json.loads((REPORTS_360 / "corpus_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or len(manifest["files"]) != 300:
        raise ValueError("The declared 300-match 360 corpus is incomplete.")
    matches = []
    for relative, digest in manifest["catalogues_sha256"].items():
        path = CORPUS_360 / relative
        if sha256(path) != digest:
            raise ValueError("360 catalogue checksum changed.")
        matches.extend(
            m for m in json.loads(path.read_text(encoding="utf-8")) if str(m["match_id"]) in manifest["files"]
        )
    if len(matches) != 300 or len({m["match_id"] for m in matches}) != 300:
        raise ValueError("360 catalogues do not cover the declared cohort exactly.")
    if check_hashes:
        for mid, item in manifest["files"].items():
            for folder in ["events", "three-sixty"]:
                if sha256(CORPUS_360 / folder / f"{mid}.json") != item[folder + "_sha256"]:
                    raise ValueError(f"Changed {folder} file for {mid}.")
    return manifest, matches
