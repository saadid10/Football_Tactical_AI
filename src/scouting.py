"""Season event profiles, exploratory style clusters and cosine similarity.

Profiles use observed event shares/rates, not biographical attributes or claimed
per-90 statistics. Minutes played are not reliably reconstructed in this version.
"""

import json
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

STYLE_FEATURES = [
    "pass_share",
    "pass_accuracy",
    "forward_pass_share",
    "progressive_pass_share",
    "cross_share",
    "shot_share",
    "defensive_duel_share",
    "aerial_duel_share",
    "acceleration_share",
    "mean_start_x",
    "wide_share",
    "final_third_share",
]


def iter_json_array(stream, chunk_size=1024 * 1024):
    """Stream a JSON array using bounded buffers; handles nested/quoted values."""
    decoder = json.JSONDecoder()
    buffer, position, eof = "", 0, False

    def fill():
        nonlocal buffer, position, eof
        data = stream.read(chunk_size)
        eof = data == ""
        buffer = buffer[position:] + data
        position = 0

    def next_char():
        nonlocal position
        while True:
            while position < len(buffer) and buffer[position].isspace():
                position += 1
            if position < len(buffer):
                return buffer[position]
            if eof:
                raise ValueError("Unexpected end of JSON array.")
            fill()

    if next_char() != "[":
        raise ValueError("Expected a JSON array.")
    position += 1
    after_comma = False
    while True:
        if next_char() == "]":
            if after_comma:
                raise ValueError("Trailing comma in JSON array.")
            position += 1
            remainder = buffer[position:] + stream.read()
            if remainder.strip():
                raise ValueError("Unexpected content after JSON array.")
            return
        while True:
            try:
                value, end = decoder.raw_decode(buffer, position)
                if end == len(buffer) and not eof:
                    fill()  # A numeric token may continue in the next chunk.
                    continue
                position = end
                break
            except json.JSONDecodeError:
                if eof:
                    raise ValueError("Invalid or truncated JSON array.")
                fill()
        yield value
        separator = next_char()
        if separator == ",":
            position += 1
            after_comma = True
        elif separator == "]":
            after_comma = False
        else:
            raise ValueError("Missing comma between JSON array items.")


def aggregate_events(events, competition):
    """One profile per player/competition; transferred clubs are retained."""
    totals = defaultdict(lambda: defaultdict(float))
    matches, teams = defaultdict(set), defaultdict(set)
    event_count, ignored = 0, 0
    for event in events:
        event_count += 1
        player = event.get("playerId", 0)
        if not player or event.get("matchPeriod") == "P":
            ignored += 1
            continue
        row = totals[int(player)]
        row["events"] += 1
        matches[player].add(event["matchId"])
        teams[player].add(event["teamId"])
        kind, subtype = event.get("eventName"), event.get("subEventName", "")
        tags = {t["id"] for t in event.get("tags", [])}
        positions = event.get("positions", [])
        valid_start = bool(positions) and all(
            isinstance(positions[0].get(axis), (int, float)) and 0 <= positions[0][axis] <= 100 for axis in ("x", "y")
        )
        if valid_start:
            x, y = positions[0]["x"], positions[0]["y"]
            row["positioned_events"] += 1
            row["sum_start_x"] += x
            row["wide"] += y < 20 or y > 80
            row["final_third"] += x >= 100 * 2 / 3
        if kind == "Pass":
            row["passes"] += 1
            row["crosses"] += subtype == "Cross"
            if 1801 in tags or 1802 in tags:
                row["passes_tagged"] += 1
                row["passes_completed"] += 1801 in tags and 1802 not in tags
            if (
                valid_start
                and len(positions) > 1
                and isinstance(positions[1].get("x"), (int, float))
                and 0 <= positions[1]["x"] <= 100
            ):
                dx = positions[1]["x"] - positions[0]["x"]
                row["passes_with_endpoints"] += 1
                row["forward_passes"] += dx > 0
                row["progressive_passes"] += dx >= 10  # percentage points, not metres
        row["shots"] += kind == "Shot"
        row["shot_goals"] += kind == "Shot" and 101 in tags
        row["defensive_duels"] += kind == "Duel" and subtype in ("Ground defending duel", "Ground loose ball duel")
        row["aerial_duels"] += kind == "Duel" and subtype == "Air duel"
        row["accelerations"] += subtype == "Acceleration"
    rows = []
    for player, counts in totals.items():
        row = {
            "player_id": player,
            "competition": competition,
            "season": "2017/18",
            "observed_matches": len(matches[player]),
            "team_ids": ";".join(map(str, sorted(teams[player]))),
            **counts,
        }

        # Missing counters have zero counts; unknown denominators stay NaN.
        def rate(numerator, denominator):
            return counts[numerator] / counts[denominator] if counts[denominator] else np.nan

        for feature, numerator in [
            ("pass_share", "passes"),
            ("cross_share", "crosses"),
            ("shot_share", "shots"),
            ("defensive_duel_share", "defensive_duels"),
            ("aerial_duel_share", "aerial_duels"),
            ("acceleration_share", "accelerations"),
        ]:
            row[feature] = rate(numerator, "events")
        row.update(
            pass_accuracy=rate("passes_completed", "passes_tagged"),
            forward_pass_share=rate("forward_passes", "passes_with_endpoints"),
            progressive_pass_share=rate("progressive_passes", "passes_with_endpoints"),
            mean_start_x=rate("sum_start_x", "positioned_events") / 100,
            wide_share=rate("wide", "positioned_events"),
            final_third_share=rate("final_third", "positioned_events"),
        )
        for column in [
            "passes",
            "passes_completed",
            "shots",
            "shot_goals",
            "defensive_duels",
            "aerial_duels",
            "accelerations",
        ]:
            row[column] = int(counts[column])
        rows.append(row)
    return pd.DataFrame(rows), {"events_read": event_count, "events_ignored": ignored}


def fit_style_profiles(profiles, min_events=300, min_matches=5):
    """Choose k by silhouette from a fixed candidate range; labels are exploratory."""
    eligible = profiles.loc[
        (profiles.events >= min_events)
        & (profiles.observed_matches >= min_matches)
        & profiles.role.ne("Goalkeeper")
        & profiles[STYLE_FEATURES].notna().all(axis=1)
    ].copy()
    if len(eligible) < 10:
        raise ValueError("At least ten eligible outfield profiles are required.")
    scaler = StandardScaler()
    features = scaler.fit_transform(eligible[STYLE_FEATURES])
    candidates = []
    fitted = {}
    for k in range(3, min(8, len(eligible) - 1) + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(features)
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(features, labels, sample_size=min(1000, len(eligible)), random_state=42))
        candidates.append({"k": k, "silhouette": score})
        fitted[k] = model
    if not candidates:
        raise ValueError("Insufficient variation to form style clusters.")
    best = max(candidates, key=lambda row: row["silhouette"])
    kmeans = fitted[best["k"]]
    eligible["cluster"] = kmeans.labels_
    eligible["profile_id"] = eligible.competition + ":" + eligible.player_id.astype(str)
    metadata = {
        "features": STYLE_FEATURES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "cluster_centers_standardized": kmeans.cluster_centers_.tolist(),
        "selected_k": best["k"],
        "silhouette": best["silhouette"],
        "candidates": candidates,
        "min_events": min_events,
        "min_matches": min_matches,
        "eligible_profiles": len(eligible),
        "limitations": "Exploratory style groups, not validated tactical roles; no minutes/per90; competitions not strength-adjusted; SHAP explains a fixed-cluster affinity score, not the KMeans assignment.",
    }
    return eligible.reset_index(drop=True), metadata, {"scaler": scaler, "kmeans": kmeans}


def similar_players(profiles, metadata, profile_id, top_n=10, same_cluster=False):
    """Cosine over standardized style features; exclude the target player everywhere."""
    target_rows = profiles.index[profiles.profile_id.eq(profile_id)]
    if len(target_rows) != 1:
        raise ValueError("Target profile must identify exactly one row.")
    matrix = (profiles[metadata["features"]].to_numpy(dtype=float) - np.asarray(metadata["mean"])) / np.asarray(
        metadata["scale"]
    )
    target_index = profiles.index.get_loc(target_rows[0])
    target = matrix[target_index]
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(target)
    scores = np.divide(matrix @ target, norms, out=np.full(len(profiles), np.nan), where=norms > 0)
    result = profiles.copy()
    result["cosine_similarity"] = scores
    target_player = profiles.iloc[target_index].player_id
    result = result.loc[result.player_id.ne(target_player) & result.cosine_similarity.notna()]
    if same_cluster:
        result = result.loc[result.cluster.eq(profiles.iloc[target_index].cluster)]
    return result.sort_values(["cosine_similarity", "profile_id"], ascending=[False, True]).head(top_n)


def load_scouting_bundle(root):
    """Load only the profiles linked to all current source files and exported model."""
    root = Path(root)
    try:
        metadata = json.loads((root / "reports/scouting_model.json").read_text(encoding="utf-8"))
        expected_sources = {"wyscout_data/events.zip", "wyscout_data/players.json", "wyscout_data/teams.json"}
        expected_outputs = {
            "reports/player_season_profiles.csv",
            "reports/scouting_profiles.csv",
            "models/scouting_style.joblib",
        }
        if (
            set(metadata["source_files_sha256"]) != expected_sources
            or set(metadata["output_files_sha256"]) != expected_outputs
        ):
            return None
        for relative, expected in {**metadata["source_files_sha256"], **metadata["output_files_sha256"]}.items():
            digest = hashlib.sha256()
            with (root / relative).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                return None
        profiles = pd.read_csv(root / "reports/scouting_profiles.csv")
        if (
            metadata["features"] != STYLE_FEATURES
            or len(profiles) != metadata["eligible_profiles"]
            or profiles.profile_id.duplicated().any()
        ):
            return None
        if not np.isfinite(profiles[STYLE_FEATURES].to_numpy()).all():
            return None
        return profiles, metadata
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
