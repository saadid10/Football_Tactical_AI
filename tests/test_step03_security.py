"""Security contracts and verified, opt-in champion inference."""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.auth import create_access_token
from api.config import cors_origins, demo_accounts_enabled, jwt_expire_minutes, jwt_secret, validate_security_config
from api.database import create_user, get_connection, init_db
from api.main import app
from src.champion_artifact import ChampionUnavailable, load_champion, verify_champion
from src.features_360 import FEATURE_COLUMNS_360
from scripts.bootstrap_admin import main as bootstrap_admin

CHAMPION = Path(__file__).resolve().parents[1] / "artifacts/champion_wc2022_v1"
EXPECTED_SHA = "1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870"


@pytest.fixture()
def isolated_client(tmp_path, monkeypatch):
    monkeypatch.setenv("FOOTBALL_AI_DB_PATH", str(tmp_path / "security.db"))
    monkeypatch.setenv("FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS", "1")
    monkeypatch.setenv("FOOTBALL_AI_ALLOW_PUBLIC_REGISTRATION", "1")
    init_db()
    return TestClient(app)


def auth(client, username="analyst", password="analyst123"):
    result = client.post("/auth/login", json={"username": username, "password": password})
    assert result.status_code == 200
    return {"Authorization": f"Bearer {result.json()['access_token']}"}


def test_public_admin_creation_blocked_and_admin_rbac(isolated_client):
    client = isolated_client
    attempt = client.post(
        "/auth/register",
        json={"username": "eviladmin", "full_name": "Evil Admin", "password": "long-password-123", "role": "admin"},
    )
    assert attempt.status_code == 403
    assert (
        client.post("/auth/login", json={"username": "eviladmin", "password": "long-password-123"}).status_code == 401
    )
    assert client.get("/auth/users", headers=auth(client)).status_code == 403
    assert client.get("/auth/users", headers=auth(client, "admin", "admin123")).status_code == 200


def test_jwt_missing_expired_tampered_and_disabled(isolated_client):
    client = isolated_client
    assert client.get("/auth/me").status_code == 401
    assert client.post("/auth/login", json={"username": "analyst", "password": "wrongpassword"}).status_code == 401
    headers = auth(client)
    assert client.get("/auth/me", headers=headers).status_code == 200
    assert client.get("/auth/me", headers={"Authorization": headers["Authorization"] + "x"}).status_code == 401
    expired = create_access_token("analyst", "analyst", "Analyst", expires_minutes=-1)
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
    with get_connection() as conn:
        conn.execute("UPDATE users SET is_active = 0 WHERE username = 'analyst'")
    assert client.get("/auth/me", headers=headers).status_code == 401
    assert client.post("/auth/login", json={"username": "analyst", "password": "analyst123"}).status_code == 401


def test_watchlist_and_history_are_owner_scoped(isolated_client):
    client = isolated_client
    create_user("analyst2", "Second Analyst", "long-password-123")
    a = auth(client)
    b = auth(client, "analyst2", "long-password-123")
    assert client.get("/watchlist").status_code == 401
    assert client.get("/history").status_code == 401
    assert (
        client.post(
            "/predict/xt", json={"start_x": 70, "start_y": 25, "end_x": 106, "end_y": 40}, headers=a
        ).status_code
        == 200
    )
    created = client.post("/watchlist", json={"item_type": "player", "title": "Private", "reference": "one"}, headers=a)
    assert created.status_code == 201
    item_id = created.json()["id"]
    assert len(client.get("/watchlist", headers=a).json()) == 1
    assert client.get("/watchlist", headers=b).json() == []
    assert client.delete(f"/watchlist/{item_id}", headers=b).status_code == 404
    assert client.get("/history", headers=b).json()["total_returned"] == 0
    assert client.get("/history", headers=a).json()["total_returned"] == 1
    assert client.delete("/history", headers=b).status_code == 403
    assert client.delete(f"/watchlist/{item_id}", headers=a).status_code == 200


def test_production_configuration_rejects_defaults(monkeypatch):
    monkeypatch.setenv("FOOTBALL_AI_ENV", "production")
    monkeypatch.delenv("FOOTBALL_AI_JWT_SECRET", raising=False)
    with pytest.raises(ValueError, match="JWT_SECRET"):
        validate_security_config()
    monkeypatch.setenv("FOOTBALL_AI_JWT_SECRET", "change-me-to-a-strong-random-32-byte-secret")
    with pytest.raises(ValueError, match="JWT_SECRET"):
        jwt_secret()
    monkeypatch.setenv("FOOTBALL_AI_JWT_SECRET", secrets.token_urlsafe(48))
    monkeypatch.setenv("FOOTBALL_AI_CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="CORS"):
        cors_origins()
    monkeypatch.setenv("FOOTBALL_AI_CORS_ORIGINS", "https://example.org")
    monkeypatch.setenv("FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS", "1")
    with pytest.raises(ValueError, match="Demo"):
        demo_accounts_enabled()
    monkeypatch.setenv("FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS", "0")
    monkeypatch.setenv("FOOTBALL_AI_DB_PATH", "isolated.db")
    validate_security_config()


def test_invalid_environment_and_expiration(monkeypatch):
    monkeypatch.setenv("FOOTBALL_AI_ENV", "unknown")
    with pytest.raises(ValueError, match="FOOTBALL_AI_ENV"):
        validate_security_config()
    monkeypatch.setenv("FOOTBALL_AI_ENV", "development")
    monkeypatch.setenv("FOOTBALL_AI_JWT_EXPIRE_MINUTES", "0")
    with pytest.raises(ValueError, match="EXPIRE_MINUTES"):
        jwt_expire_minutes()
    monkeypatch.setenv("FOOTBALL_AI_JWT_EXPIRE_MINUTES", "120")
    monkeypatch.delenv("FOOTBALL_AI_DB_PATH", raising=False)
    monkeypatch.delenv("FOOTBALL_AI_WATCHLIST_PATH", raising=False)
    with pytest.raises(ValueError, match="isolated"):
        demo_accounts_enabled()


def test_first_admin_bootstrap_is_one_time(tmp_path, monkeypatch):
    monkeypatch.setenv("FOOTBALL_AI_ENV", "test")
    monkeypatch.setenv("FOOTBALL_AI_DB_PATH", str(tmp_path / "bootstrap.db"))
    monkeypatch.setenv("FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS", "0")
    answers = iter(["firstadmin", "First Administrator"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr("getpass.getpass", lambda prompt: "long-password-123")
    bootstrap_admin()
    with get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0] == 1
    with pytest.raises(SystemExit, match="already exists"):
        bootstrap_admin()


def test_optional_raw_data_and_input_errors(isolated_client):
    client = isolated_client
    assert client.get("/health").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/matches").status_code == 503
    assert "demo" not in {m["model_id"] for m in client.get("/models").json()}
    assert client.post("/predict/xg", json={"x": 108, "y": 40}).status_code == 401
    assert client.post("/predict/xg", json={"x": 140, "y": 40}, headers=auth(client)).status_code == 422
    assert (
        client.post(
            "/predict/xt", json={"start_x": 300, "start_y": 0, "end_x": 50, "end_y": 20}, headers=auth(client)
        ).status_code
        == 422
    )


def test_champion_integrity_and_http_probability(isolated_client, monkeypatch, tmp_path):
    client = isolated_client
    monkeypatch.setenv("FOOTBALL_AI_CHAMPION_PACKAGE", str(CHAMPION))
    monkeypatch.setenv("FOOTBALL_AI_CHAMPION_SHA256", EXPECTED_SHA)
    path, metadata = verify_champion()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED_SHA
    assert metadata["features"] == list(FEATURE_COLUMNS_360)
    assert "mlflow_champion" in {m["model_id"] for m in client.get("/models").json()}
    payload = {
        "x": 106,
        "y": 41,
        "model_key": "mlflow_champion",
        "defenders_in_cone": 1,
        "nearest_defender_dist": 2.5,
        "opponents_within_3m": 1,
        "gk_in_cone": True,
        "gk_dist_to_goal": 2.0,
    }
    response = client.post("/predict/xg", json=payload, headers=auth(client))
    assert response.status_code == 200
    values = {factor["feature"]: factor["raw_value"] for factor in response.json()["shap_factors"]}
    direct = load_champion().predict_proba(
        pd.DataFrame([[values[name] for name in FEATURE_COLUMNS_360]], columns=FEATURE_COLUMNS_360)
    )[0, 1]
    assert response.json()["xg_probability"] == pytest.approx(direct, abs=5e-6)

    monkeypatch.setenv("FOOTBALL_AI_CHAMPION_SHA256", "0" * 64)
    assert client.post("/predict/xg", json=payload, headers=auth(client)).status_code == 503
    monkeypatch.setenv("FOOTBALL_AI_CHAMPION_SHA256", EXPECTED_SHA)
    monkeypatch.setenv("FOOTBALL_AI_CHAMPION_PACKAGE", str(tmp_path / "missing"))
    assert client.post("/predict/xg", json=payload, headers=auth(client)).status_code == 503


def test_champion_rejects_corruption_and_metadata(tmp_path, monkeypatch):
    for name in ("model.joblib", "model.sha256", "model_metadata.json", "validation_report.json"):
        (tmp_path / name).write_bytes((CHAMPION / name).read_bytes())
    monkeypatch.setenv("FOOTBALL_AI_CHAMPION_SHA256", EXPECTED_SHA)
    (tmp_path / "model.joblib").write_bytes(b"corrupt")
    with pytest.raises(ChampionUnavailable, match="SHA-256"):
        verify_champion(tmp_path)
    (tmp_path / "model.joblib").write_bytes((CHAMPION / "model.joblib").read_bytes())
    meta = json.loads((tmp_path / "model_metadata.json").read_text(encoding="utf-8"))
    meta["features"] = list(reversed(meta["features"]))
    (tmp_path / "model_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ChampionUnavailable, match="S9"):
        verify_champion(tmp_path)
    (tmp_path / "model_metadata.json").write_bytes((CHAMPION / "model_metadata.json").read_bytes())
    report = json.loads((tmp_path / "validation_report.json").read_text(encoding="utf-8"))
    report["test_metrics_chosen_only"]["brier_score"] = 0.5
    (tmp_path / "validation_report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ChampionUnavailable, match="Quality Gate"):
        verify_champion(tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("quality_gate", "FAIL", "Quality Gate"),
        ("feature_types", {}, "Types des features"),
        ("architecture", "LogisticRegression", "Architecture"),
        ("preprocessing", "none", "Preprocessing"),
        ("dataset_sha256", "0" * 64, "Dataset"),
        ("candidate", "other", "Run MLflow"),
    ],
)
def test_champion_rejects_bad_metadata_fields(tmp_path, monkeypatch, field, value, expected):
    for name in ("model.joblib", "model.sha256", "model_metadata.json", "validation_report.json"):
        (tmp_path / name).write_bytes((CHAMPION / name).read_bytes())
    monkeypatch.setenv("FOOTBALL_AI_CHAMPION_SHA256", EXPECTED_SHA)
    metadata_path = tmp_path / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[field] = value
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ChampionUnavailable, match=expected):
        verify_champion(tmp_path)


def test_champion_rejects_missing_or_invalid_metrics(tmp_path, monkeypatch):
    for name in ("model.joblib", "model.sha256", "model_metadata.json", "validation_report.json"):
        (tmp_path / name).write_bytes((CHAMPION / name).read_bytes())
    monkeypatch.setenv("FOOTBALL_AI_CHAMPION_SHA256", EXPECTED_SHA)
    report_path = tmp_path / "validation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.pop("test_metrics_chosen_only")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ChampionUnavailable, match="absentes"):
        verify_champion(tmp_path)
    report["test_metrics_chosen_only"] = {"roc_auc": float("nan"), "brier_score": 0.08, "log_loss": 0.3}
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ChampionUnavailable, match="Quality Gate"):
        verify_champion(tmp_path)
    report["test_metrics_chosen_only"].pop("roc_auc")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ChampionUnavailable, match="invalides"):
        verify_champion(tmp_path)


def test_champion_rejects_bad_estimator(monkeypatch):
    monkeypatch.setenv("FOOTBALL_AI_CHAMPION_SHA256", EXPECTED_SHA)
    monkeypatch.setattr("src.champion_artifact.joblib.load", lambda path: object())
    with pytest.raises(ChampionUnavailable, match="Estimateur"):
        load_champion(CHAMPION)
