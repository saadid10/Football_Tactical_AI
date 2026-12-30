"""Run the 300-match 360 importer against a tiny in-memory provider fixture."""

from __future__ import annotations

import json

import pytest

from scripts import import_360
from src import context360
from src.context360 import make_360_split
from src.season_corpus import sha256


def fixture_matches():
    development = [
        {
            "match_id": i,
            "match_date": f"2023-{1 + i // 28:02d}-{1 + i % 28:02d}",
            "competition": {"competition_id": 1},
            "season": {"season_id": 1},
            "home_team": {"home_team_id": 1},
            "away_team": {"away_team_id": 2},
            "home_score": 1,
            "away_score": 0,
            "match_status_360": "available",
        }
        for i in range(1, 250)
    ]
    reserved = [
        {
            "match_id": i,
            "match_date": f"2024-06-{1 + (i - 250) // 3:02d}",
            "kick_off": f"{(i - 250) % 3:02d}:00",
            "competition": {"competition_id": 55},
            "season": {"season_id": 282},
            "home_team": {"home_team_id": 1},
            "away_team": {"away_team_id": 2},
            "home_score": 1,
            "away_score": 0,
            "match_status_360": "available",
        }
        for i in range(250, 301)
    ]
    return development, reserved


def test_import_360_uses_pinned_synthetic_cohort_and_preserves_results(tmp_path, monkeypatch):
    root = tmp_path / "project"
    reports = root / "reports/context_360"
    corpus = root / "data/corpora/statsbomb_360_men"
    source = root / "reports/epl_2015_16/source.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({"commit": "synthetic-pin", "repository": "fixture"}), encoding="utf-8")
    protected_paths = (
        "models/epl_2015_16_xg_sigmoid.joblib",
        "reports/epl_2015_16/xg_evaluation.json",
        "reports/epl_2015_16/test_predictions.csv",
        "reports/epl_2015_16/xt_model.json",
    )
    for relative in protected_paths:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"synthetic protected artifact")
    development, reserved = fixture_matches()
    competitions = [
        {"competition_gender": "female", "match_available_360": "2024", "competition_id": 99},
        {"competition_gender": "male", "match_available_360": None, "competition_id": 98},
        {
            "competition_gender": "male",
            "match_available_360": "2024",
            "competition_id": 1,
            "season_id": 1,
            "competition_name": "Synthetic development",
            "season_name": "2023",
        },
        {
            "competition_gender": "male",
            "match_available_360": "2024",
            "competition_id": 55,
            "season_id": 282,
            "competition_name": "Synthetic reserved",
            "season_name": "2024",
        },
    ]

    def fetch(url):
        if url.endswith("/data/competitions.json"):
            return json.dumps(competitions).encode()
        if url.endswith("/data/matches/1/1.json"):
            return json.dumps(development).encode()
        if url.endswith("/data/matches/55/282.json"):
            return json.dumps(reserved).encode()
        if url.endswith(("/README.md", "/LICENSE.pdf")):
            return b"synthetic provider notice"
        mid = int(url.rsplit("/", 1)[1].split(".")[0])
        if "/data/events/" in url:
            return json.dumps(
                [
                    {
                        "id": f"event-{mid}",
                        "type": {"name": "Shot"},
                        "team": {"id": 1},
                        "period": 1,
                        "location": [108, 40],
                        "shot": {"outcome": {"name": "Goal"}},
                    }
                ]
            ).encode()
        if "/data/three-sixty/" in url:
            return json.dumps(
                [
                    {
                        "event_uuid": f"event-{mid}",
                        "freeze_frame": [{"actor": True, "teammate": True, "keeper": False, "location": [108, 40]}],
                        "visible_area": [90, 20, 120, 20, 120, 60, 90, 60],
                    }
                ]
            ).encode()
        raise AssertionError(f"Unexpected synthetic fetch path: {url}")

    monkeypatch.setattr(import_360, "ROOT", root)
    monkeypatch.setattr(import_360, "REPORTS_360", reports)
    monkeypatch.setattr(import_360, "CORPUS_360", corpus)
    monkeypatch.setattr(import_360, "fetch", fetch)
    import_360.main()
    manifest = json.loads((reports / "corpus_manifest.json").read_text(encoding="utf-8"))
    split = json.loads((reports / "split.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["totals"]["events"] == 300
    assert manifest["totals"]["frames"] == 300
    assert len(manifest["files"]) == 300
    assert split["test_match_ids"] == make_360_split(development + reserved)["test_match_ids"]
    assert manifest["files"]["1"]["events_sha256"] == sha256(corpus / "events/1.json")
    import_360.main()  # Reuse the pinned local files without fetching new events.
    assert len(json.loads((reports / "corpus_manifest.json").read_text())["files"]) == 300
    monkeypatch.setattr(context360, "REPORTS_360", reports)
    monkeypatch.setattr(context360, "CORPUS_360", corpus)
    verified, cohort = context360.verified_360_manifest(check_hashes=True)
    assert verified["status"] == "complete" and len(cohort) == 300
    (corpus / "three-sixty/1.json").write_bytes(b"changed synthetic frame")
    with pytest.raises(ValueError, match="Changed three-sixty"):
        context360.verified_360_manifest(check_hashes=True)
    (root / protected_paths[0]).write_bytes(b"changed synthetic fixture")
    with pytest.raises(ValueError, match="Protected Premier League"):
        import_360.main()
