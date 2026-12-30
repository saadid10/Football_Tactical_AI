"""Render the dashboard with one lightweight local match and real shot features."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import data_loader
from src import video_pipeline


def test_dashboard_renders_synthetic_match_without_raw_provider_corpus(tmp_path, monkeypatch):
    source = tmp_path / "synthetic_statsbomb"
    matches = source / "matches/43/106.json"
    events = source / "events/99001.json"
    matches.parent.mkdir(parents=True)
    events.parent.mkdir(parents=True)
    matches.write_text(
        json.dumps(
            [
                {
                    "match_id": 99001,
                    "match_date": "2022-12-01",
                    "competition": {"competition_name": "Synthetic Cup", "country_name": "Fixtureland"},
                    "season": {"season_name": "2022"},
                    "home_team": {"home_team_name": "Home"},
                    "away_team": {"away_team_name": "Away"},
                    "home_score": 1,
                    "away_score": 0,
                }
            ]
        ),
        encoding="utf-8",
    )
    events.write_text(
        json.dumps(
            [
                {
                    "id": "shot-home",
                    "index": 1,
                    "period": 1,
                    "minute": 10,
                    "second": 0,
                    "type": {"name": "Shot"},
                    "team": {"name": "Home"},
                    "player": {"name": "Synthetic Striker"},
                    "location": [108, 40],
                    "shot": {
                        "outcome": {"name": "Goal"},
                        "statsbomb_xg": 0.35,
                        "body_part": {"name": "Right Foot"},
                        "type": {"name": "Open Play"},
                    },
                },
                {
                    "id": "shot-away",
                    "index": 2,
                    "period": 1,
                    "minute": 18,
                    "second": 0,
                    "type": {"name": "Shot"},
                    "team": {"name": "Away"},
                    "player": {"name": "Synthetic Forward"},
                    "location": [102, 38],
                    "shot": {
                        "outcome": {"name": "Saved"},
                        "statsbomb_xg": 0.12,
                        "body_part": {"name": "Head"},
                        "type": {"name": "Open Play"},
                    },
                },
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(data_loader, "STATSBOMB", source)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=120).run()
    corpus = next(item for item in app.radio if item.key == "active_corpus")
    corpus.set_value(corpus.options[-1]).run()  # The demo corpus is always appended last.
    assert not app.exception, [item.message for item in app.exception]
    assert any(item.label == "Buts du match" and item.value.startswith("1") for item in app.metric), (
        [item.value for item in app.error],
        [(item.label, item.value) for item in app.metric],
    )
    assert any(item.label == "Tirs du match" and item.value == "2" for item in app.metric)
    assert any("Synthetic Cup" in str(table.value) for table in app.dataframe)
    monkeypatch.setattr(video_pipeline, "get_pipeline_status", lambda: {"available": False, "missing": ["cv2"]})
    monkeypatch.setattr(video_pipeline, "list_saved_clips", lambda root: [])
    next(item for item in app.toggle if item.key == "open_video_studio").set_value(True).run()
    assert not app.exception, [item.message for item in app.exception]
    assert any("Aucun clip" in item.value for item in app.info)
