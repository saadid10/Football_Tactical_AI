"""Validation and predeclared match partitions for a separate season corpus."""

import hashlib
import json
import math
from pathlib import Path

from src.data_loader import ROOT

CORPUS = ROOT / "data/corpora/epl_2015_16"
REPORTS = ROOT / "reports/epl_2015_16"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def chronological_partitions(matches):
    """80% development / 20% final test; calibration is inside development.

    No event labels enter this allocation. Ties use kick-off and match ID.
    A reserved match stays wholly in one partition, including all its shots.
    """
    if len(matches) < 20:
        raise ValueError("At least 20 matches are required for this season protocol.")
    ids = [int(row["match_id"]) for row in matches]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate match IDs in catalogue.")
    if any(not row.get("match_date") for row in matches):
        raise ValueError("Every match needs a date for chronological splitting.")
    ordered = sorted(matches, key=lambda m: (m["match_date"], m.get("kick_off") or "", int(m["match_id"])))
    ids = [int(row["match_id"]) for row in ordered]
    test_count = math.ceil(len(ids) * 0.2)
    development = ids[:-test_count]
    calibration_count = math.ceil(len(development) * 0.2)
    return {
        "protocol": "chronological match split: 80% development / 20% final test; last 20% of development for sigmoid calibration",
        "ordering": ["match_date", "kick_off", "match_id"],
        "train_match_ids": development[:-calibration_count],
        "calibration_match_ids": development[-calibration_count:],
        "test_match_ids": ids[-test_count:],
        "test_policy": "Final test is excluded from training, calibration, CV and model selection. Report all predeclared variants without choosing on final scores.",
    }


def validate_events(events, match):
    """Reject corrupt/non-matching files; inventory data issues explicitly."""
    if not isinstance(events, list) or not events:
        raise ValueError("Events must be a non-empty list.")
    ids = [event.get("id") for event in events if isinstance(event, dict)]
    if len(ids) != len(events) or any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Missing or duplicate event IDs.")
    team_ids = {
        int(match[side]["home_team_id" if side == "home_team" else "away_team_id"])
        for side in ["home_team", "away_team"]
    }
    shots = goals = shootouts = bad_locations = own_goals = 0
    for event in events:
        if not isinstance(event.get("type"), dict) or not event["type"].get("name"):
            raise ValueError("An event has no event type.")
        if event.get("team", {}).get("id") not in team_ids:
            raise ValueError("Event team does not match the catalogue fixture.")
        if event.get("period") not in [1, 2, 3, 4, 5]:
            raise ValueError("Invalid event period.")
        kind = event["type"]["name"]
        if kind == "Own Goal Against" and event["period"] != 5:
            own_goals += 1
        if kind != "Shot":
            continue
        if event["period"] == 5:
            shootouts += 1
            continue
        shots += 1
        goals += event.get("shot", {}).get("outcome", {}).get("name") == "Goal"
        location = event.get("location")
        if not (
            isinstance(location, list)
            and len(location) >= 2
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in location[:2])
            and 0 <= location[0] <= 120
            and 0 <= location[1] <= 80
        ):
            bad_locations += 1
    score_total = int(match["home_score"]) + int(match["away_score"])
    return {
        "events": len(events),
        "shots": shots,
        "shot_goals": int(goals),
        "own_goals_against": own_goals,
        "shootout_shots": shootouts,
        "invalid_shot_locations": bad_locations,
        "catalogue_goal_total": score_total,
        "score_reconciles": int(goals) + own_goals == score_total,
    }


def verified_manifest(corpus=CORPUS, reports=REPORTS, check_hashes=True):
    corpus, reports = Path(corpus), Path(reports)
    manifest = json.loads((reports / "corpus_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest["match_count"] != 380:
        raise ValueError("Season corpus is not complete.")
    matches = json.loads((corpus / "matches/2/27.json").read_text(encoding="utf-8"))
    expected = {str(m["match_id"]) for m in matches}
    if expected != set(manifest["files"]) or len(expected) != 380:
        raise ValueError("Season manifest does not cover the entire catalogue.")
    if sha256(corpus / "matches/2/27.json") != manifest["catalogue_sha256"]:
        raise ValueError("Catalogue checksum changed.")
    if check_hashes:
        for mid, details in manifest["files"].items():
            if sha256(corpus / "events" / f"{mid}.json") != details["sha256"]:
                raise ValueError(f"Changed event file: {mid}")
    return manifest, matches
