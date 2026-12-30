"""Repeat the isolated security and champion HTTP probe under coverage."""

from __future__ import annotations

import json
from pathlib import Path
import runpy


def test_local_http_probe_isolated_and_champion_matches_python(monkeypatch, capsys):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("FOOTBALL_AI_PROBE_PASSWORD", "analyst123")
    runpy.run_path(str(root / "scripts/step03_http_probe.py"))
    capsys.readouterr()
    evidence = json.loads((root / "tmp/step03/http_evidence.json").read_text(encoding="utf-8"))
    assert evidence["uvicorn_stopped"] is True
    assert evidence["health"]["status"] == 200
    assert evidence["watchlist_without_token"]["status"] == 401
    assert evidence["admin_register_attack"]["status"] == 403
    assert evidence["analyst_users"]["status"] == 403
    assert evidence["analyst2_delete_other"]["status"] == 404
    assert evidence["champion_predict"]["status"] == 200
    assert evidence["champion_predict"]["difference"] <= 5e-6  # API rounds xG to 5 decimals.
    assert evidence["xt_predict"]["status"] == 200
    assert evidence["invalid_xg"]["status"] == 422
