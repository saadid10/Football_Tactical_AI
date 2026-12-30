"""Reject malformed season fixtures and events before any model training."""

from __future__ import annotations

import json

import pytest

from src import season_corpus


def fixture():
    return {
        "match_id": 1,
        "match_date": "2015-08-01",
        "home_team": {"home_team_id": 1},
        "away_team": {"away_team_id": 2},
        "home_score": 1,
        "away_score": 0,
    }


def shot():
    return {
        "id": "shot-1",
        "type": {"name": "Shot"},
        "team": {"id": 1},
        "period": 1,
        "location": [105, 40],
        "shot": {"outcome": {"name": "Goal"}},
    }


def test_chronological_split_rejects_short_duplicate_and_undated_catalogues():
    matches = [dict(fixture(), match_id=mid) for mid in range(20)]
    with pytest.raises(ValueError, match="At least 20"):
        season_corpus.chronological_partitions(matches[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        season_corpus.chronological_partitions(matches[:-1] + [matches[0]])
    matches[0]["match_date"] = ""
    with pytest.raises(ValueError, match="date"):
        season_corpus.chronological_partitions(matches)


@pytest.mark.parametrize(
    "change,message",
    [
        ("empty", "non-empty"),
        ("duplicate_id", "duplicate event IDs"),
        ("missing_type", "event type"),
        ("wrong_team", "Event team"),
        ("bad_period", "period"),
        ("bad_location", None),
    ],
)
def test_event_validation_flags_corruption_and_bad_coordinates(change, message):
    events = [shot()]
    if change == "empty":
        events = []
    elif change == "duplicate_id":
        events.append(shot())
    elif change == "missing_type":
        events[0]["type"] = {}
    elif change == "wrong_team":
        events[0]["team"]["id"] = 99
    elif change == "bad_period":
        events[0]["period"] = 9
    elif change == "bad_location":
        events[0]["location"] = [121, 40]
    if message:
        with pytest.raises(ValueError, match=message):
            season_corpus.validate_events(events, fixture())
    else:
        result = season_corpus.validate_events(events, fixture())
        assert result["invalid_shot_locations"] == 1
        assert result["score_reconciles"] is True


def test_manifest_rejects_incomplete_cohort_without_reading_events(tmp_path):
    corpus = tmp_path / "corpus"
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "corpus_manifest.json").write_text(
        json.dumps({"status": "incomplete", "match_count": 380}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not complete"):
        season_corpus.verified_manifest(corpus=corpus, reports=reports)
