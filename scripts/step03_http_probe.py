"""Temporary local Uvicorn probe; output deliberately excludes tokens and passwords."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from src.champion_artifact import load_champion
from src.features_360 import FEATURE_COLUMNS_360

probe_password = os.environ.get("FOOTBALL_AI_PROBE_PASSWORD")
if not probe_password:
    raise RuntimeError("FOOTBALL_AI_PROBE_PASSWORD must be provided for the isolated demo probe")

root = Path(__file__).resolve().parents[1]
evidence_dir = root / "tmp/step03"
evidence_dir.mkdir(parents=True, exist_ok=True)
package = root / "artifacts/champion_wc2022_v1"
env = os.environ.copy()
env.update(
    {
        "FOOTBALL_AI_ENV": "test",
        "FOOTBALL_AI_DB_PATH": str(evidence_dir / f"http_probe_{uuid.uuid4().hex[:8]}.db"),
        "FOOTBALL_AI_ENABLE_DEMO_ACCOUNTS": "1",
        "FOOTBALL_AI_ALLOW_PUBLIC_REGISTRATION": "1",
        "FOOTBALL_AI_CHAMPION_PACKAGE": str(package),
        "FOOTBALL_AI_CHAMPION_SHA256": "1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870",
    }
)
os.environ["FOOTBALL_AI_CHAMPION_SHA256"] = env["FOOTBALL_AI_CHAMPION_SHA256"]
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
base = f"http://127.0.0.1:{port}"


def call(method, path, data=None, token=None):
    body = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"Content-Type": "application/json"} if body else {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = Request(base + path, data=body, headers=headers, method=method)
    start = time.perf_counter()
    try:
        response = urlopen(req, timeout=30)
        status = response.status
        raw = response.read()
    except HTTPError as exc:
        status = exc.code
        raw = exc.read()
    payload = json.loads(raw) if raw and path not in {"/", "/docs"} else {}
    return {"status": status, "latency_ms": round((time.perf_counter() - start) * 1000, 2), "body": payload}


results = {}
log = (evidence_dir / "uvicorn.log").open("w", encoding="utf-8")
proc = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "api.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ],
    cwd=root,
    env=env,
    stdout=log,
    stderr=subprocess.STDOUT,
    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
)
try:
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError("Uvicorn terminated before ready")
        try:
            if call("GET", "/health")["status"] == 200:
                break
        except (URLError, TimeoutError):
            time.sleep(0.25)
    else:
        raise RuntimeError("Uvicorn readiness timed out")
    results["port"] = port
    for name, method, path in (
        ("root", "GET", "/"),
        ("health", "GET", "/health"),
        ("docs", "GET", "/docs"),
        ("models", "GET", "/models"),
        ("matches_absent", "GET", "/matches"),
        ("watchlist_without_token", "GET", "/watchlist"),
        ("history_without_token", "GET", "/history"),
    ):
        result = call(method, path)
        if name == "models":
            result["body"] = [item["model_id"] for item in result["body"]]
        elif name in {"root", "docs"}:
            result.pop("body")
        results[name] = result
    login = call("POST", "/auth/login", {"username": "analyst", "password": probe_password})
    analyst = login["body"]["access_token"]
    results["login"] = {"status": login["status"], "latency_ms": login["latency_ms"]}
    results["admin_register_attack"] = call(
        "POST",
        "/auth/register",
        {"username": "eviladmin", "full_name": "Evil Admin", "password": "long-password-123", "role": "admin"},
    )
    results["me"] = call("GET", "/auth/me", token=analyst)
    results["analyst_users"] = call("GET", "/auth/users", token=analyst)
    results["watchlist_before"] = call("GET", "/watchlist", token=analyst)
    created = call(
        "POST", "/watchlist", {"item_type": "player", "title": "Synthetic private", "reference": "test"}, token=analyst
    )
    results["watchlist_create"] = {"status": created["status"], "latency_ms": created["latency_ms"]}
    reg2 = call(
        "POST",
        "/auth/register",
        {"username": "analyst2", "full_name": "Second Analyst", "password": "long-password-123", "role": "analyst"},
    )
    second = call("POST", "/auth/login", {"username": "analyst2", "password": "long-password-123"})["body"][
        "access_token"
    ]
    results["analyst2_register"] = {"status": reg2["status"]}
    results["analyst2_watchlist"] = call("GET", "/watchlist", token=second)
    results["analyst2_delete_other"] = call("DELETE", "/watchlist/" + created["body"]["id"], token=second)
    shot = {
        "x": 106.0,
        "y": 41.0,
        "model_key": "mlflow_champion",
        "defenders_in_cone": 1,
        "nearest_defender_dist": 2.5,
        "opponents_within_3m": 1,
        "gk_in_cone": True,
        "gk_dist_to_goal": 2.0,
    }
    champion = call("POST", "/predict/xg", shot, token=analyst)
    values = {factor["feature"]: factor["raw_value"] for factor in champion["body"]["shap_factors"]}
    direct = float(
        load_champion(package).predict_proba(
            pd.DataFrame([[values[f] for f in FEATURE_COLUMNS_360]], columns=FEATURE_COLUMNS_360)
        )[0, 1]
    )
    results["champion_predict"] = {
        "status": champion["status"],
        "latency_ms": champion["latency_ms"],
        "model_key": champion["body"]["model_key"],
        "http_probability": champion["body"]["xg_probability"],
        "python_probability": direct,
        "difference": abs(champion["body"]["xg_probability"] - direct),
    }
    historic = call("POST", "/predict/xg", {"x": 108.0, "y": 40.0}, token=analyst)
    results["historic_default_predict"] = {"status": historic["status"], "model_key": historic["body"].get("model_key")}
    results["xt_predict"] = {
        "status": call("POST", "/predict/xt", {"start_x": 70, "start_y": 25, "end_x": 106, "end_y": 40}, token=analyst)[
            "status"
        ]
    }
    results["invalid_xg"] = {"status": call("POST", "/predict/xg", {"x": 200, "y": 40}, token=analyst)["status"]}
    results["analyst2_history"] = call("GET", "/history", token=second)
    results["analyst_history"] = call("GET", "/history", token=analyst)
    results["analyst_delete_history"] = call("DELETE", "/history", token=analyst)
    results["uvicorn_stopped"] = False
finally:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    log.close()
    results["uvicorn_stopped"] = proc.poll() is not None
    (evidence_dir / "http_evidence.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
print(json.dumps(results, indent=2, ensure_ascii=False))
