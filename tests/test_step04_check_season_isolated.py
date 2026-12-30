"""Reproduce saved EPL metrics without opening or changing the raw season corpus."""

from __future__ import annotations

from datetime import date, timedelta
import json
import shutil

from scripts import check_season


def test_saved_season_verification_in_isolated_report_directory(tmp_path, monkeypatch):
    source = check_season.REPORTS
    reports = tmp_path / "reports"
    corpus = tmp_path / "corpus"
    reports.mkdir()
    for name in (
        "corpus_manifest.json",
        "split.json",
        "xg_evaluation.json",
        "shots_features.csv",
        "train_cv_predictions.csv",
        "test_predictions.csv",
        "xt_model.json",
    ):
        shutil.copyfile(source / name, reports / name)
    split = json.loads((reports / "split.json").read_text(encoding="utf-8"))
    ordered_ids = split["train_match_ids"] + split["calibration_match_ids"] + split["test_match_ids"]
    matches = [
        {"match_id": mid, "match_date": (date(2015, 8, 1) + timedelta(days=index)).isoformat()}
        for index, mid in enumerate(ordered_ids)
    ]
    manifest = json.loads((reports / "corpus_manifest.json").read_text(encoding="utf-8"))
    excluded = json.loads((source / "data_quality.json").read_text(encoding="utf-8"))["excluded_shots"]
    assert len(excluded) == 1  # Historical excluded shot is checked, not reconstructed as a model input.
    event = excluded[0]
    event_path = corpus / "events" / f"{event['match_id']}.json"
    event_path.parent.mkdir(parents=True)
    event_path.write_text(
        json.dumps(
            [
                {
                    "id": event["id"],
                    "type": {"name": "Shot"},
                    "period": 1,
                    "location": event["location"],
                    "shot": {"outcome": {"name": event["outcome"]}},
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(check_season, "REPORTS", reports)
    monkeypatch.setattr(check_season, "CORPUS", corpus)
    monkeypatch.setattr(check_season, "verified_manifest", lambda: (manifest, matches))
    check_season.main()
    verification = json.loads((reports / "verification.json").read_text(encoding="utf-8"))
    quality = json.loads((reports / "data_quality.json").read_text(encoding="utf-8"))
    assert verification["status"] == "passed"
    assert verification["matches"] == 380
    assert quality["excluded_shots"][0]["id"] == event["id"]
    assert quality["used_shots"] > 0
