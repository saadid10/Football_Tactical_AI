"""Verify the EPL importer protocol without downloading the 380-match corpus."""

from __future__ import annotations

from datetime import date, timedelta
import json
from types import SimpleNamespace
import urllib.error

import pytest

from scripts import import_statsbomb_season as season_import
from src.season_corpus import sha256, verified_manifest


def test_fetch_retries_transient_errors_but_not_forbidden(monkeypatch):
    attempts = []
    delays = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"synthetic response"

    def urlopen(request, timeout):
        attempts.append(request.full_url)
        assert timeout == 45
        if len(attempts) < 3:
            raise urllib.error.URLError("synthetic reset")
        return Response()

    monkeypatch.setattr(season_import.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(season_import.time, "sleep", delays.append)
    assert season_import.fetch("https://example.invalid/synthetic") == b"synthetic response"
    assert len(attempts) == 3 and delays == [1, 3]

    def forbidden(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 403, "forbidden", None, None)

    monkeypatch.setattr(season_import.urllib.request, "urlopen", forbidden)
    with pytest.raises(urllib.error.HTTPError) as exc:
        season_import.fetch("https://example.invalid/forbidden")
    assert exc.value.code == 403


def test_source_pin_is_checked_before_catalogue_import(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    monkeypatch.setattr(season_import, "REPORTS", reports)
    monkeypatch.setattr(season_import, "CORPUS", tmp_path / "corpus")
    monkeypatch.setattr(
        season_import.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="a" * 40 + "\trefs/heads/master\n"),
    )
    monkeypatch.setattr(season_import, "fetch", lambda url: b"[]")
    with pytest.raises(ValueError, match="Expected 380"):
        season_import.main(workers=1)
    assert json.loads((reports / "source.json").read_text())["commit"] == "a" * 40


def test_synthetic_season_import_is_resumable_and_rejects_changed_split(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "source.json").write_text(json.dumps({"commit": "synthetic-pin"}), encoding="utf-8")
    matches = [
        {
            "match_id": mid,
            "match_date": (date(2015, 8, 1) + timedelta(days=mid - 1)).isoformat(),
            "competition": {"competition_id": 2},
            "season": {"season_id": 27},
            "home_team": {"home_team_id": 1},
            "away_team": {"away_team_id": 2},
            "home_score": 1,
            "away_score": 0,
        }
        for mid in range(1, 381)
    ]

    def fetch(url):
        if url.endswith("/data/matches/2/27.json"):
            return json.dumps(matches).encode()
        if url.endswith(("/README.md", "/LICENSE.pdf")):
            return b"synthetic provider notice"
        if "/data/events/" in url:
            mid = int(url.rsplit("/", 1)[1].split(".")[0])
            return json.dumps(
                [
                    {
                        "id": f"shot-{mid}",
                        "type": {"name": "Shot"},
                        "team": {"id": 1},
                        "period": 1,
                        "location": [105, 40],
                        "shot": {"outcome": {"name": "Goal"}},
                    }
                ]
            ).encode()
        raise AssertionError(f"Unexpected synthetic fetch path: {url}")

    monkeypatch.setattr(season_import, "CORPUS", corpus)
    monkeypatch.setattr(season_import, "REPORTS", reports)
    monkeypatch.setattr(season_import, "fetch", fetch)
    season_import.main(workers=2)
    manifest = json.loads((reports / "corpus_manifest.json").read_text(encoding="utf-8"))
    split = json.loads((reports / "split.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["totals"]["shots"] == manifest["totals"]["shot_goals"] == 380
    assert manifest["score_mismatches"] == []
    assert len(split["train_match_ids"]) == 243
    assert len(split["calibration_match_ids"]) == 61
    assert len(split["test_match_ids"]) == 76
    assert manifest["files"]["1"]["sha256"] == sha256(corpus / "events/1.json")
    season_import.main(workers=2)  # Resumes from the pinned local event files.
    assert json.loads((reports / "corpus_manifest.json").read_text())["status"] == "complete"
    verified, cohort = verified_manifest(corpus=corpus, reports=reports, check_hashes=True)
    assert verified["match_count"] == len(cohort) == 380
    (corpus / "events/1.json").write_bytes(b"changed synthetic event")
    with pytest.raises(ValueError, match="Changed event file"):
        verified_manifest(corpus=corpus, reports=reports, check_hashes=True)
    split["train_match_ids"][0] = 9999
    (reports / "split.json").write_text(json.dumps(split), encoding="utf-8")
    with pytest.raises(ValueError, match="Existing reserved split"):
        season_import.main(workers=2)
