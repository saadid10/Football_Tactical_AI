"""Render the validated season view with a tiny match fixture and saved reports."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src import artifacts, data_loader, season_corpus


def test_season_dashboard_uses_frozen_report_and_synthetic_first_match(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "reports/epl_2015_16/xg_evaluation.json").read_text(encoding="utf-8"))
    split = report["split"]
    ordered = split["train_match_ids"] + split["calibration_match_ids"] + split["test_match_ids"]
    catalog = pd.DataFrame(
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
            for index, mid in enumerate(ordered)
        ]
    )
    corpus = tmp_path / "synthetic_season"
    event_path = corpus / "events" / f"{ordered[0]}.json"
    event_path.parent.mkdir(parents=True)
    event_path.write_text(
        json.dumps(
            [
                {
                    "id": "synthetic-goal",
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
                    "id": "synthetic-save",
                    "index": 2,
                    "period": 1,
                    "minute": 25,
                    "second": 0,
                    "type": {"name": "Shot"},
                    "team": {"name": "Away"},
                    "player": {"name": "Synthetic Player"},
                    "location": [99, 36],
                    "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.09},
                },
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(season_corpus, "CORPUS", corpus)
    monkeypatch.setattr(data_loader, "load_match_catalog", lambda path=None: catalog.copy())
    original_verified_report = artifacts.load_verified_report

    def verified_report(report_path, *args, **kwargs):
        if Path(report_path).name == "xg_evaluation.json":
            return report
        return original_verified_report(report_path, *args, **kwargs)

    monkeypatch.setattr(artifacts, "load_verified_report", verified_report)
    app = AppTest.from_file(str(root / "app.py"), default_timeout=120).run()
    corpus_selector = next(item for item in app.radio if item.key == "active_corpus")
    corpus_selector.set_value(corpus_selector.options[1]).run()
    assert not app.exception, [item.message for item in app.exception]
    assert any(item.label == "Buts du match" and item.value.startswith("1") for item in app.metric)
    assert any(item.label == "ROC-AUC test réservé" for item in app.metric)
    assert any(item.label == "Tirs du match" and item.value == "2" for item in app.metric)
    query = next(item for item in app.text_input if item.key == "global_search_query")
    query.set_value(f"Fixture {ordered[0]}")
    next(item for item in app.button if item.label == "Chercher").click().run()
    assert not app.exception, [item.message for item in app.exception]
    assert any(item.label == "Résultats" for item in app.selectbox)
    assert any(item.label == "xG du tir expliqué" for item in app.metric)
    result = next(item for item in app.selectbox if item.label == "Résultats")
    result.set_value(result.options[1]).run()
    assert not app.exception, [item.message for item in app.exception]
    assert any("Match présélectionné" in item.value for item in app.success)
    query = next(item for item in app.text_input if item.key == "global_search_query")
    query.set_value("nonexistent-synthetic-fixture")
    next(item for item in app.button if item.label == "Chercher").click().run()
    assert not app.exception, [item.message for item in app.exception]
    assert any("Aucun résultat trouvé" in item.value for item in app.info)
