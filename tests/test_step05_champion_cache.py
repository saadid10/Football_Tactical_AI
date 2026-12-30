"""The champion cache reuses deserialization without bypassing integrity checks."""

import os
from pathlib import Path

import pytest

from src import champion_artifact, tactical_simulation


def test_champion_loaded_once_but_reverified_on_every_request(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "artifacts/champion_wc2022_v1"
    for name in ("model.joblib", "model.sha256", "model_metadata.json", "validation_report.json"):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    monkeypatch.setenv("FOOTBALL_AI_CHAMPION_PACKAGE", str(tmp_path))
    monkeypatch.setenv(
        "FOOTBALL_AI_CHAMPION_SHA256", "1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870"
    )
    original = champion_artifact.load_champion
    calls = []

    def counted_load(package):
        calls.append(package)
        return original(package)

    monkeypatch.setattr(champion_artifact, "load_champion", counted_load)
    tactical_simulation._cached_champion_model.cache_clear()
    try:
        first, *_ = tactical_simulation.load_xg_model_and_background("mlflow_champion")
        second, *_ = tactical_simulation.load_xg_model_and_background("mlflow_champion")
        assert first is second
        assert len(calls) == 1

        model_path = tmp_path / "model.joblib"
        before = model_path.stat()
        damaged = bytearray(model_path.read_bytes())
        damaged[0] ^= 1
        model_path.write_bytes(damaged)
        os.utime(model_path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(champion_artifact.ChampionUnavailable, match="SHA-256"):
            tactical_simulation.load_xg_model_and_background("mlflow_champion")
        assert len(calls) == 1
    finally:
        tactical_simulation._cached_champion_model.cache_clear()
