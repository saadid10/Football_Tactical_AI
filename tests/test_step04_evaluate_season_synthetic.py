"""Run the EPL evaluation protocol on a small synthetic, match-disjoint corpus."""

from __future__ import annotations

from datetime import date, timedelta
import json

import pandas as pd
import pytest

from scripts import evaluate_season
from src.models_xg import FEATURE_COLUMNS
from src.season_corpus import sha256


def test_synthetic_season_training_and_verified_reuse(tmp_path, monkeypatch):
    root = tmp_path / "project"
    reports = root / "reports/epl_2015_16"
    reports.mkdir(parents=True)
    split = {
        "train_match_ids": list(range(1, 11)),
        "calibration_match_ids": [11, 12],
        "test_match_ids": [13, 14],
        "test_policy": "Synthetic final test reserved before fitting",
    }
    split_path = reports / "split.json"
    split_path.write_text(json.dumps(split), encoding="utf-8")
    matches = [
        {"match_id": mid, "match_date": (date(2015, 8, 1) + timedelta(days=mid)).isoformat()} for mid in range(1, 15)
    ]
    manifest = {
        "split_sha256": sha256(split_path),
        "source": {"commit": "synthetic-fixture"},
        "files": {str(mid): {"sha256": f"synthetic-event-{mid}"} for mid in range(1, 15)},
        "totals": {"events": 168},
    }

    def extract(events):
        mid = events[0]["match_id"]
        rows = []
        for shot in range(12):
            goal = int(shot % 4 == 0)
            rows.append(
                {
                    "id": f"shot-{mid}-{shot}",
                    "match_id": mid,
                    "player.name": "Synthetic Player",
                    "team.name": "Synthetic Team",
                    "is_goal": goal,
                    "x": 95.0 + shot,
                    "y": 35.0 + shot,
                    "distance_to_goal": 25.0 - shot * 2 + mid / 100,
                    "shot_angle_deg": 8.0 + shot * 5,
                    "is_header": int(shot == 2),
                    "is_penalty": int(shot == 0),
                    "shot.statsbomb_xg": 0.4 if goal else 0.1,
                }
            )
        return pd.DataFrame(rows)

    monkeypatch.setattr(evaluate_season, "ROOT", root)
    monkeypatch.setattr(evaluate_season, "REPORTS", reports)
    monkeypatch.setattr(evaluate_season, "CORPUS", root / "synthetic_corpus")
    monkeypatch.setattr(evaluate_season, "MODEL_PATH", root / "models/synthetic_epl.joblib")
    monkeypatch.setattr(evaluate_season, "verified_manifest", lambda: (manifest, matches))
    monkeypatch.setattr(evaluate_season, "load_events", lambda mid, corpus: [{"match_id": mid}])
    monkeypatch.setattr(evaluate_season, "extract_shots_features", extract)
    monkeypatch.setattr(
        evaluate_season,
        "prepare_xt_actions",
        lambda events: pd.DataFrame(
            [{"type.name": "Pass", "start_cell": 1, "end_cell": 2, "successful_move": True, "goal": False}]
        ),
    )
    monkeypatch.setattr(evaluate_season, "fit_xt", lambda actions: {"values": [0.1, 0.2], "converged": True})
    report = evaluate_season.main()
    assert report["primary_variant"] == "logistic_sigmoid"
    assert report["deployment_model"]["final_test_excluded"] is True
    assert report["inventory"]["partitions"]["test"]["matches"] == 2
    assert report["inventory"]["shots_dropped"] == 0
    assert set(report["metrics"]) == {"logistic", "logistic_sigmoid", "constant_train_prevalence"}
    assert set(report["features"]) == set(FEATURE_COLUMNS)
    assert (reports / "xg_calibration.png").stat().st_size > 0
    assert (root / report["deployment_model"]["path"]).is_file()
    report_sha = sha256(reports / "xg_evaluation.json")
    assert evaluate_season.main() == report
    assert sha256(reports / "xg_evaluation.json") == report_sha
    (reports / "test_predictions.csv").write_bytes(b"changed synthetic output")
    with pytest.raises(ValueError, match="Completed experiment changed"):
        evaluate_season.main()
