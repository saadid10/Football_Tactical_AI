"""Synthetic fixtures exercise optional API paths without downloading raw corpora."""

from __future__ import annotations

import json

import pandas as pd
from fastapi.testclient import TestClient

from api import main


def test_synthetic_match_catalog_and_detail(monkeypatch, tmp_path):
    fixture = pd.DataFrame(
        [
            {
                "match_id": 17,
                "label": "Team A - Team B",
                "match_date": "2022-01-01",
                "competition": "WC",
                "season": "2022",
                "home_team": "Team A",
                "away_team": "Team B",
                "home_score": 1,
                "away_score": 0,
            }
        ]
    )
    monkeypatch.setattr(main, "corpus_paths", lambda key: {"corpus_key": "wc_2022", "data_root": tmp_path})
    monkeypatch.setattr(main, "load_match_catalog", lambda root: fixture)
    client = TestClient(main.app)
    match_list = client.get("/matches", params={"team": "Team A", "limit": 1})
    assert match_list.status_code == 200
    assert match_list.json()["total_matches"] == 1
    assert client.get("/matches", params={"team": "Unknown"}).json()["total_matches"] == 0

    summary = {
        **fixture.iloc[0].to_dict(),
        "corpus_key": "wc_2022",
        "uses_360": False,
        "total_shots": 0,
        "home_xg": 0.0,
        "away_xg": 0.0,
        "total_xg": 0.0,
        "top_shots": [],
        "top_xt_players": [],
    }
    monkeypatch.setattr(main, "get_match_analysis_summary", lambda **kwargs: summary)
    assert client.get("/matches/17", params={"corpus": "wc_2022"}).status_code == 200
    assert client.get("/matches/17", params={"corpus": "wc_2022"}).json()["match_id"] == 17

    def missing(**kwargs):
        raise KeyError("not found")

    monkeypatch.setattr(main, "get_match_analysis_summary", missing)
    assert client.get("/matches/999").status_code == 404


def test_synthetic_scouting_routes(monkeypatch):
    monkeypatch.setattr(main, "get_cached_scouting_bundle", lambda: (pd.DataFrame(), {}))
    monkeypatch.setattr(main, "search_scouting_players", lambda **kwargs: [])
    client = TestClient(main.app)
    assert client.get("/players/search", params={"q": "Test"}).json()["count"] == 0
    assert client.get("/players/search", params={"q": " "}).status_code == 400

    target = {
        "profile_id": "Synthetic:1",
        "short_name": "Synthetic",
        "competition": "Test",
        "observed_teams": "A",
        "cluster": 0,
        "observed_matches": 1,
        "events": 10,
        "top_cluster_shap_traits": [],
    }
    payload = {"target": target, "same_cluster_only": False, "similar_players": []}
    monkeypatch.setattr(main, "get_similar_scouting_profiles", lambda **kwargs: payload)
    assert client.get("/players/Synthetic:1/similar").status_code == 200
    assert client.get("/scouting/similar", params={"profile_id": "Synthetic:1"}).status_code == 200

    def missing(**kwargs):
        raise KeyError("absent")

    monkeypatch.setattr(main, "get_similar_scouting_profiles", missing)
    assert client.get("/players/absent/similar").status_code == 404


def test_synthetic_pdf_route_without_raw_corpus(monkeypatch, tmp_path):
    fixture = pd.DataFrame([{"match_id": 17, "label": "Synthetic match"}])
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"metrics": {"logistic": {"roc_auc": 0.8, "brier_score": 0.09}}}), encoding="utf-8")
    xt = tmp_path / "xt.json"
    xt.write_text(json.dumps({"nx": 12, "ny": 8}), encoding="utf-8")
    cfg = {
        "corpus_key": "wc_2022",
        "data_root": tmp_path,
        "uses_360": False,
        "model_path": tmp_path / "no_model.joblib",
        "xt_path": xt,
        "metrics_path": metrics,
        "label": "Synthetic corpus",
    }
    monkeypatch.setattr(main, "corpus_paths", lambda key: cfg)
    monkeypatch.setattr(main, "load_match_catalog", lambda root: fixture)
    monkeypatch.setattr(main, "load_events", lambda match_id, root: pd.DataFrame())
    monkeypatch.setattr(main, "extract_shots_features", lambda events: pd.DataFrame())
    monkeypatch.setattr(main, "prepare_xt_actions", lambda *args: pd.DataFrame())
    monkeypatch.setattr(
        main, "score_xt_moves", lambda *args: pd.DataFrame(columns=["player.name", "team.name", "xt_added"])
    )
    monkeypatch.setattr(main, "build_match_pdf_bytes", lambda **kwargs: b"%PDF-synthetic")
    client = TestClient(main.app)
    response = client.get("/reports/match/17/pdf", params={"corpus": "wc_2022"})
    assert response.status_code == 200
    assert response.content == b"%PDF-synthetic"
    assert client.get("/reports/match/999/pdf", params={"corpus": "wc_2022"}).status_code == 404
