"""Cover PDF HTTP inference on a synthetic match without provider downloads."""

import json

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api import main
from src.features_360 import FEATURE_COLUMNS_360


def test_match_pdf_route_scores_shot_and_xt_from_synthetic_match(tmp_path, monkeypatch):
    fixture = pd.DataFrame(
        [
            {
                "match_id": 17,
                "label": "Synthetic fixture",
                "home_team": "Home",
                "away_team": "Away",
                "home_score": 1,
                "away_score": 0,
            }
        ]
    )
    shot = {column: 1.0 for column in FEATURE_COLUMNS_360}
    shot.update({"x": 108.0, "y": 40.0, "team.name": "Home", "player.name": "Alice", "is_goal": 1})
    model_path = tmp_path / "synthetic.joblib"
    model_path.write_bytes(b"synthetic placeholder")
    xt_path = tmp_path / "xt.json"
    xt_path.write_text(json.dumps({"nx": 12, "ny": 8}), encoding="utf-8")
    metric_path = tmp_path / "metrics.json"
    metric_path.write_text(
        json.dumps({"primary_variant": "gbdt", "metrics": {"gbdt": {"roc_auc": 0.81, "brier_score": 0.08}}}),
        encoding="utf-8",
    )
    cfg = {
        "corpus_key": "wc_2022",
        "data_root": tmp_path,
        "uses_360": True,
        "model_path": model_path,
        "xt_path": xt_path,
        "metrics_path": metric_path,
        "label": "Synthetic",
    }
    monkeypatch.setattr(main, "corpus_paths", lambda key: cfg)
    monkeypatch.setattr(main, "load_match_catalog", lambda root: fixture)
    monkeypatch.setattr(main, "load_events", lambda match_id, root: pd.DataFrame([{"id": "synthetic-shot"}]))
    monkeypatch.setattr(main, "extract_shots_features", lambda events: pd.DataFrame([shot]))
    monkeypatch.setattr(main, "extract_360_shot_context", lambda shots, root: shots)
    monkeypatch.setattr(main, "prepare_xt_actions", lambda *args: pd.DataFrame([{"id": "synthetic-move"}]))
    monkeypatch.setattr(
        main,
        "score_xt_moves",
        lambda *args: pd.DataFrame([{"player.name": "Alice", "team.name": "Home", "xt_added": 0.13}]),
    )

    class SyntheticModel:
        def predict_proba(self, frame):
            assert list(frame.columns) == list(FEATURE_COLUMNS_360)
            return np.array([[0.8, 0.2]])

    monkeypatch.setattr(main.joblib, "load", lambda path: SyntheticModel())
    observed = {}

    def build_pdf(**kwargs):
        observed.update(kwargs)
        return b"%PDF-synthetic-test"

    monkeypatch.setattr(main, "build_match_pdf_bytes", build_pdf)
    response = TestClient(main.app).get("/reports/match/17/pdf", params={"corpus": "wc_2022"})
    assert response.status_code == 200
    assert response.content == b"%PDF-synthetic-test"
    assert observed["shots_df"].iloc[0]["custom_xg"] == 0.2
    assert observed["player_xt_df"].iloc[0]["xT_net"] == 0.13
    assert observed["uses_360"] is True
    assert "0.810" in observed["kpi_metric_value"]


def test_match_pdf_route_falls_back_to_provider_xg_and_skips_invalid_report(tmp_path, monkeypatch):
    fixture = pd.DataFrame(
        [
            {
                "match_id": 18,
                "label": "Synthetic fallback",
                "home_team": "Home",
                "away_team": "Away",
                "home_score": 0,
                "away_score": 0,
            }
        ]
    )
    shot = {column: 1.0 for column in FEATURE_COLUMNS_360}
    shot.update({"x": 108.0, "y": 40.0, "shot.statsbomb_xg": 0.17})
    report_path = tmp_path / "invalid-metrics.json"
    report_path.write_text("not JSON", encoding="utf-8")
    cfg = {
        "corpus_key": "wc_2022",
        "data_root": tmp_path,
        "uses_360": False,
        "model_path": tmp_path / "missing.joblib",
        "xt_path": tmp_path / "missing-xt.json",
        "metrics_path": report_path,
        "label": "Synthetic",
    }
    monkeypatch.setattr(main, "corpus_paths", lambda key: cfg)
    monkeypatch.setattr(main, "load_match_catalog", lambda root: fixture)
    monkeypatch.setattr(main, "load_events", lambda match_id, root: pd.DataFrame([{"id": "shot-18"}]))
    monkeypatch.setattr(main, "extract_shots_features", lambda events: pd.DataFrame([shot]))
    observed = {}

    def build_pdf(**kwargs):
        observed.update(kwargs)
        return b"%PDF-fallback-test"

    monkeypatch.setattr(main, "build_match_pdf_bytes", build_pdf)
    response = TestClient(main.app).get("/reports/match/18/pdf", params={"corpus": "wc_2022"})
    assert response.status_code == 200
    assert observed["shots_df"].iloc[0]["custom_xg"] == 0.17
    assert observed["player_xt_df"] is None
    assert observed["kpi_metric_value"] == "Géométrique"


def test_match_pdf_route_reports_optional_corpus_unavailable(tmp_path, monkeypatch):
    cfg = {"corpus_key": "wc_2022", "data_root": tmp_path / "missing-corpus"}
    monkeypatch.setattr(main, "corpus_paths", lambda key: cfg)
    response = TestClient(main.app).get("/reports/match/19/pdf", params={"corpus": "wc_2022"})
    assert response.status_code == 503
    assert "indisponible" in response.json()["detail"]
    assert TestClient(main.app).get("/reports/match/19/pdf").status_code == 404


def test_match_pdf_route_rejects_unknown_corpus_and_unreadable_catalog(tmp_path, monkeypatch):
    def unknown_corpus(_key):
        raise ValueError("Unknown synthetic corpus")

    monkeypatch.setattr(main, "corpus_paths", unknown_corpus)
    client = TestClient(main.app)
    unknown = client.get("/reports/match/20/pdf", params={"corpus": "unknown"})
    assert unknown.status_code == 400
    assert unknown.json()["detail"] == "Unknown synthetic corpus"

    monkeypatch.setattr(main, "corpus_paths", lambda key: {"data_root": tmp_path})

    def unreadable(_root):
        raise ValueError("Malformed synthetic catalog")

    monkeypatch.setattr(main, "load_match_catalog", unreadable)
    unreadable_response = client.get("/reports/match/20/pdf", params={"corpus": "wc_2022"})
    assert unreadable_response.status_code == 404
