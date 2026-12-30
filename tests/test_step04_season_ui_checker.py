"""Run the season UI checker with saved reports and tiny synthetic event files."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
import shutil

import pandas as pd
from streamlit.testing.v1 import AppTest

from scripts import check_season_dashboard
from src import artifacts, data_loader, season_corpus, tactical_simulation


def make_events(match_id, *, invalid=False):
    shots = [
        {
            "id": f"goal-{match_id}",
            "index": 1,
            "period": 1,
            "minute": 10,
            "second": 0,
            "type": {"name": "Shot"},
            "team": {"name": "Home"},
            "player": {"name": "Synthetic Player"},
            "location": [108, 40],
            "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.35},
        },
        {
            "id": f"save-{match_id}",
            "index": 2,
            "period": 1,
            "minute": 30,
            "second": 0,
            "type": {"name": "Shot"},
            "team": {"name": "Away"},
            "player": {"name": "Synthetic Player"},
            "location": [120.2, 1.0] if invalid else [101, 38],
            "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.12},
        },
    ]
    return json.dumps(shots)


def catalog(ids):
    return pd.DataFrame(
        [
            {
                "match_id": mid,
                "match_date": (date(2015, 8, 1) + timedelta(days=index)).isoformat(),
                "competition": "Premier League",
                "country_name": "England",
                "season": "2015/2016",
                "home_team": "Home",
                "away_team": "Away",
                "home_score": 1,
                "away_score": 0,
                "label": f"Fixture {mid}: Home 1 - 0 Away",
            }
            for index, mid in enumerate(ids)
        ]
    )


def test_season_ui_checker_runs_without_real_provider_corpora(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    source_reports = root / "reports/epl_2015_16"
    reports = tmp_path / "reports"
    reports.mkdir()
    for name in ("xg_evaluation.json", "split.json", "shots_features.csv", "xt_model.json"):
        shutil.copyfile(source_reports / name, reports / name)
    report = json.loads((reports / "xg_evaluation.json").read_text(encoding="utf-8"))
    demo_report = json.loads((root / "reports/xg_evaluation.json").read_text(encoding="utf-8"))
    split = report["split"]
    season_ids = split["train_match_ids"] + split["calibration_match_ids"] + split["test_match_ids"]
    season_catalog = catalog(season_ids)
    demo_ids = list(range(80001, 80011))
    demo_catalog = catalog(demo_ids)
    season_root = tmp_path / "season"
    demo_root = tmp_path / "demo"
    for mid in {split[part + "_match_ids"][0] for part in ("train", "calibration", "test")} | {3754162}:
        path = season_root / "events" / f"{mid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(make_events(mid, invalid=mid == 3754162), encoding="utf-8")
    for mid in demo_ids:
        path = demo_root / "events" / f"{mid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(make_events(mid), encoding="utf-8")

    def load_catalog(path=None):
        return season_catalog.copy() if Path(path) == season_root else demo_catalog.copy()

    def verified_report(path, *args, **kwargs):
        path = Path(path)
        if path == reports / "xg_evaluation.json":
            return report
        if path == root / "reports/xg_evaluation.json":
            return demo_report
        return None

    monkeypatch.setattr(season_corpus, "CORPUS", season_root)
    monkeypatch.setattr(season_corpus, "REPORTS", reports)
    monkeypatch.setattr(data_loader, "STATSBOMB", demo_root)
    monkeypatch.setattr(data_loader, "load_match_catalog", load_catalog)
    monkeypatch.setattr(tactical_simulation, "STATSBOMB", demo_root)
    monkeypatch.setattr(tactical_simulation, "load_match_catalog", load_catalog)
    monkeypatch.setattr(artifacts, "load_verified_report", verified_report)
    from_string = AppTest.from_string

    def from_file(script_path, default_timeout=60):
        script = Path(script_path).read_text(encoding="utf-8")
        script = script.replace("ROOT = Path(__file__).resolve().parent", f"ROOT = Path({str(root)!r})")
        script = script.replace(
            'WC2022_REPORTS = ROOT / "reports" / "wc_2022"',
            f"WC2022_REPORTS = Path({str(tmp_path / 'absent_wc_reports')!r})",
        )
        return from_string(script, default_timeout=default_timeout)

    monkeypatch.setattr(AppTest, "from_file", staticmethod(from_file))
    check_season_dashboard.main()
    verification = json.loads((reports / "dashboard_verification.json").read_text(encoding="utf-8"))
    assert verification["status"] == "passed"
    assert verification["app_sha256"] == season_corpus.sha256(root / "app.py")
