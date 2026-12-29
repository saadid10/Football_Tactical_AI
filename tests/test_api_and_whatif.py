"""Automated tests for the FastAPI REST service, What-If simulator, and 1-page PDF exporter."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from api.main import app
from src.data_loader import load_events, load_match_catalog
from src.features import extract_shots_features
from src.pdf_export import build_match_pdf_bytes, build_player_pdf_bytes
from src.scouting import load_scouting_bundle, similar_players
from src.tactical_simulation import (
    ROOT,
    STYLE_FEATURE_LABELS_FR,
    WC2022_CORPUS,
)
from src.wyscout_loader import decode_wyscout_text

_HAS_WC2022_RAW = (WC2022_CORPUS / "events" / "3857276.json").is_file()
_HAS_WYSCOUT_RAW = (ROOT / "wyscout_data" / "players.json").is_file()
_SKIP_NO_WC2022 = pytest.mark.skipif(
    not _HAS_WC2022_RAW,
    reason="Raw WC 2022 StatsBomb JSON absent (run: python -m scripts.setup_project --download-data)",
)
_SKIP_NO_WYSCOUT = pytest.mark.skipif(
    not _HAS_WYSCOUT_RAW,
    reason="Raw Wyscout dataset absent (run: python -m scripts.setup_project --download-data)",
)


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("FOOTBALL_AI_WATCHLIST_PATH", str(tmp_path / "test_watchlist.json"))
    client = TestClient(app)
    token = client.post("/auth/login", json={"username": "analyst", "password": "analyst123"}).json()["access_token"]
    client.headers.update({"Authorization": f"Bearer {token}"})
    return client


def test_health_and_models_endpoints(api_client: TestClient) -> None:
    root_resp = api_client.get("/")
    assert root_resp.status_code == 200
    assert "/docs" in root_resp.text

    health = api_client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] >= 3

    models = api_client.get("/models")
    assert models.status_code == 200
    model_ids = {m["model_id"] for m in models.json()}
    assert "demo" not in model_ids or _HAS_WC2022_RAW
    assert "wc_2022_360" in model_ids


@_SKIP_NO_WC2022
def test_matches_endpoints_and_errors(api_client: TestClient) -> None:
    res = api_client.get("/matches", params={"corpus": "wc_2022", "team": "Morocco"})
    assert res.status_code == 200
    data = res.json()
    assert data["total_matches"] == 7
    assert any(m["match_id"] == 3857276 for m in data["matches"])

    bad_corpus = api_client.get("/matches", params={"corpus": "unknown_league"})
    assert bad_corpus.status_code == 400

    detail = api_client.get("/matches/3857276")
    assert detail.status_code == 200
    d_json = detail.json()
    assert d_json["home_team"] == "Canada"
    assert d_json["away_team"] == "Morocco"
    assert d_json["total_shots"] > 0
    assert len(d_json["top_shots"]) > 0
    assert d_json["top_shots"][0]["player"] != ""
    assert len(d_json["top_xt_players"]) > 0
    assert d_json["top_xt_players"][0]["player"] != ""

    missing = api_client.get("/matches/99999999")
    assert missing.status_code == 404


@_SKIP_NO_WYSCOUT
def test_players_search_and_similarity_endpoints(api_client: TestClient) -> None:
    unaccented = api_client.get("/players/search", params={"q": "Mbappe"})
    accented = api_client.get("/players/search", params={"q": "Mbappé"})
    assert unaccented.status_code == 200
    assert accented.status_code == 200
    ids_1 = [p["profile_id"] for p in unaccented.json()["results"]]
    ids_2 = [p["profile_id"] for p in accented.json()["results"]]
    assert "France:353833" in ids_1
    assert ids_1 == ids_2

    sim = api_client.get("/players/France:353833/similar", params={"top_k": 5})
    assert sim.status_code == 200
    sim_body = sim.json()
    assert sim_body["target"]["profile_id"] == "France:353833"
    assert len(sim_body["similar_players"]) == 5
    assert all(item["profile_id"] != "France:353833" for item in sim_body["similar_players"])

    not_found = api_client.get("/players/Atlantis:000/similar")
    assert not_found.status_code == 404


def test_predict_xg_and_xt_endpoints_with_validation(api_client: TestClient) -> None:
    open_shot = api_client.post(
        "/predict/xg",
        json={
            "x": 108.0,
            "y": 40.0,
            "is_header": False,
            "is_penalty": False,
            "model_key": "wc_2022_360",
            "defenders_in_cone": 0,
            "nearest_defender_dist": 4.5,
            "opponents_within_3m": 0,
            "gk_in_cone": True,
            "gk_dist_to_goal": 2.0,
        },
    )
    blocked_shot = api_client.post(
        "/predict/xg",
        json={
            "x": 108.0,
            "y": 40.0,
            "is_header": False,
            "is_penalty": False,
            "model_key": "wc_2022_360",
            "defenders_in_cone": 4,
            "nearest_defender_dist": 1.0,
            "opponents_within_3m": 3,
            "gk_in_cone": True,
            "gk_dist_to_goal": 2.0,
        },
    )
    assert open_shot.status_code == 200
    assert blocked_shot.status_code == 200
    open_body = open_shot.json()
    blocked_body = blocked_shot.json()
    assert 0.0 < blocked_body["xg_probability"] < open_body["xg_probability"] < 1.0
    assert len(open_body["shap_factors"]) == 9
    assert open_body["xg_without_360"] is not None

    # Partial 360 override without hidden default conflict (200 OK)
    partial_360 = api_client.post(
        "/predict/xg",
        json={"x": 108.0, "y": 40.0, "nearest_defender_dist": 5.0, "model_key": "wc_2022_360"},
    )
    assert partial_360.status_code == 200

    # Domain rule error (400): header penalty
    bad_header_pen = api_client.post(
        "/predict/xg",
        json={"x": 108.0, "y": 40.0, "is_header": True, "is_penalty": True, "model_key": "demo"},
    )
    assert bad_header_pen.status_code == 400

    # Domain rule error (400): penalty far from penalty spot
    bad_spot_pen = api_client.post(
        "/predict/xg",
        json={"x": 20.0, "y": 40.0, "is_header": False, "is_penalty": True, "model_key": "wc_2022_360"},
    )
    assert bad_spot_pen.status_code == 400

    # Domain rule error (400): penalty with defenders inside cone
    bad_crowded_pen = api_client.post(
        "/predict/xg",
        json={"x": 108.0, "y": 40.0, "is_penalty": True, "defenders_in_cone": 2, "model_key": "wc_2022_360"},
    )
    assert bad_crowded_pen.status_code == 400

    # Domain rule error (400): nearest defender <= 3.0 but opponents_within_3m == 0
    bad_360 = api_client.post(
        "/predict/xg",
        json={
            "x": 106.0,
            "y": 40.0,
            "model_key": "wc_2022_360",
            "defenders_in_cone": 1,
            "nearest_defender_dist": 1.5,
            "opponents_within_3m": 0,
        },
    )
    assert bad_360.status_code == 400

    # Pydantic bounds error (422): x outside [0, 120]
    off_pitch = api_client.post("/predict/xg", json={"x": 145.0, "y": 40.0, "model_key": "demo"})
    assert off_pitch.status_code == 422

    # xT progressive pass
    xt_ok = api_client.post(
        "/predict/xt",
        json={
            "start_x": 70.0,
            "start_y": 25.0,
            "end_x": 106.0,
            "end_y": 40.0,
            "action_type": "Pass",
            "corpus_key": "wc_2022",
        },
    )
    assert xt_ok.status_code == 200
    assert xt_ok.json()["xt_added"] > 0.0

    # xT zero-displacement error (400)
    xt_zero = api_client.post(
        "/predict/xt",
        json={"start_x": 60.0, "start_y": 40.0, "end_x": 60.0, "end_y": 40.0},
    )
    assert xt_zero.status_code == 400


def test_watchlist_crud_lifecycle(api_client: TestClient) -> None:
    assert api_client.get("/watchlist").json() == []

    created = api_client.post(
        "/watchlist",
        json={
            "item_type": "player",
            "title": "A. Hakimi — Latéral offensif",
            "reference": "Spain:281412",
            "note": "Projection rapide dans le couloir droit.",
            "metric_value": 0.89,
        },
    )
    assert created.status_code == 201
    item_id = created.json()["id"]

    listed = api_client.get("/watchlist")
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    deleted = api_client.delete(f"/watchlist/{item_id}")
    assert deleted.status_code == 200
    assert api_client.get("/watchlist").json() == []

    deleted_again = api_client.delete(f"/watchlist/{item_id}")
    assert deleted_again.status_code == 404

    blank_wl = api_client.post(
        "/watchlist",
        json={"item_type": "player", "title": "   ", "reference": "   "},
    )
    assert blank_wl.status_code == 422

    bad_metric_wl = api_client.post(
        "/watchlist",
        json={"item_type": "shot_scenario", "title": "Tir test", "reference": "108,40", "metric_value": -9999.0},
    )
    assert bad_metric_wl.status_code == 422


@_SKIP_NO_WC2022
@_SKIP_NO_WYSCOUT
def test_one_page_match_and_player_pdf_exports() -> None:
    cat = load_match_catalog(WC2022_CORPUS)
    fixture = cat.loc[cat["match_id"].eq(3857276)].iloc[0]
    events = load_events(3857276, WC2022_CORPUS)
    shots = extract_shots_features(events)
    shots["custom_xg"] = shots["shot.statsbomb_xg"]

    match_pdf = build_match_pdf_bytes(
        match_label=str(fixture["label"]),
        fixture=fixture,
        shots_df=shots,
        player_xt_df=pd.DataFrame(
            [{"player.name": "Hakim Ziyech", "team.name": "Morocco", "actions_reussies": 32, "xT_net": 0.1842}]
        ),
        corpus_label="Mondial 2022",
        kpi_metric_label="ROC-AUC test (360)",
        kpi_metric_value="0.820",
        uses_360=True,
    )
    assert match_pdf.startswith(b"%PDF-")
    assert b"%%EOF" in match_pdf[-64:]
    assert len(match_pdf) > 5000
    assert re.search(rb"/Type\s*/Pages\b[^>]*?/Count\s+1\b", match_pdf, flags=re.DOTALL) is not None

    bundle = load_scouting_bundle(ROOT)
    assert bundle is not None
    profiles, meta = bundle
    target_row = profiles.loc[profiles["profile_id"].eq("France:353833")].iloc[0].copy()
    target_row["short_name"] = decode_wyscout_text(target_row["short_name"])
    target_row["observed_teams"] = decode_wyscout_text(target_row["observed_teams"])
    sim_df = similar_players(profiles, meta, "France:353833", top_n=7).copy()
    sim_df["short_name"] = sim_df["short_name"].map(decode_wyscout_text)
    sim_df["observed_teams"] = sim_df["observed_teams"].map(decode_wyscout_text)

    player_pdf = build_player_pdf_bytes(
        target_row=target_row,
        similar_df=sim_df,
        scouting_metadata=meta,
        style_names_fr=STYLE_FEATURE_LABELS_FR,
    )
    assert player_pdf.startswith(b"%PDF-")
    assert b"%%EOF" in player_pdf[-64:]
    assert len(player_pdf) > 5000
    assert re.search(rb"/Type\s*/Pages\b[^>]*?/Count\s+1\b", player_pdf, flags=re.DOTALL) is not None


@_SKIP_NO_WC2022
@_SKIP_NO_WYSCOUT
def test_api_pdf_and_scouting_alias_endpoints(api_client: TestClient) -> None:
    pdf_ok = api_client.get("/reports/match/3857276/pdf")
    assert pdf_ok.status_code == 200
    assert pdf_ok.headers["content-type"].startswith("application/pdf")
    assert pdf_ok.content.startswith(b"%PDF-")

    pdf_404 = api_client.get("/reports/match/9999999/pdf")
    assert pdf_404.status_code == 404

    sim_alias = api_client.get("/scouting/similar", params={"profile_id": "France:353833", "top_k": 3})
    assert sim_alias.status_code == 200
    assert sim_alias.json()["target"]["profile_id"] == "France:353833"
    assert len(sim_alias.json()["similar_players"]) == 3


def test_jwt_auth_rbac_and_sqlite_history(api_client: TestClient) -> None:
    # 1. Protected routes reject missing token (401 Unauthorized)
    unauth = TestClient(app)
    assert unauth.get("/auth/me").status_code == 401
    assert unauth.get("/auth/users").status_code == 401
    assert unauth.delete("/history").status_code == 401

    # 2. Invalid credentials rejected (401)
    bad_login = api_client.post("/auth/login", json={"username": "admin", "password": "wrong"})
    assert bad_login.status_code == 401

    # 3. Login as analyst (200) & verify /auth/me via Authorization Bearer header
    analyst_login = api_client.post("/auth/login", json={"username": "analyst", "password": "analyst123"})
    assert analyst_login.status_code == 200
    analyst_token = analyst_login.json()["access_token"]
    assert analyst_login.json()["role"] == "analyst"
    analyst_headers = {"Authorization": f"Bearer {analyst_token}"}

    me_analyst = api_client.get("/auth/me", headers=analyst_headers)
    assert me_analyst.status_code == 200
    assert me_analyst.json()["username"] == "analyst"
    assert me_analyst.json()["role"] == "analyst"

    # 4. Analyst is forbidden (403) on admin-only routes
    assert api_client.get("/auth/users", headers=analyst_headers).status_code == 403
    assert api_client.delete("/history", headers=analyst_headers).status_code == 403

    # 5. Tampered JWT rejected (401)
    assert api_client.get("/auth/me", headers={"Authorization": f"Bearer {analyst_token}tampered"}).status_code == 401

    # 6. Login as admin (200) & verify admin-only /auth/users works
    admin_login = api_client.post("/auth/login", json={"username": "admin", "password": "admin123"})
    assert admin_login.status_code == 200
    admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}
    users_resp = api_client.get("/auth/users", headers=admin_headers)
    assert users_resp.status_code == 200
    usernames = {u["username"] for u in users_resp.json()}
    assert {"admin", "analyst"}.issubset(usernames)

    # 7. Register new user (201) + duplicate conflict (409)
    reg = api_client.post(
        "/auth/register",
        json={"username": "scout1", "full_name": "Scout Demo", "password": "test-password-123", "role": "analyst"},
    )
    assert reg.status_code == 201
    dup = api_client.post(
        "/auth/register",
        json={"username": "scout1", "full_name": "Scout Demo", "password": "test-password-123", "role": "analyst"},
    )
    assert dup.status_code == 409

    # 8. Authenticated prediction is automatically logged in SQLite prediction_logs
    pred = api_client.post(
        "/predict/xg",
        headers=analyst_headers,
        json={"x": 108.0, "y": 40.0, "model_key": "wc_2022_360"},
    )
    assert pred.status_code == 200

    hist = api_client.get("/history", params={"endpoint": "/predict/xg"})
    assert hist.status_code == 200
    hist_body = hist.json()
    assert hist_body["database"] == "sqlite"
    assert hist_body["total_returned"] >= 1
    assert hist_body["logs"][0]["username"] == "analyst"

    # 9. Admin can purge SQLite prediction history (200)
    cleared = api_client.delete("/history", headers=admin_headers)
    assert cleared.status_code == 200
    assert cleared.json()["cleared_by"] == "admin"
    assert api_client.get("/history").json()["total_returned"] == 0
