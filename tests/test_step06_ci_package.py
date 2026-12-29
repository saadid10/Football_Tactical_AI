"""The CI handoff must reject an invalid MLflow package without touching history."""

import json
from pathlib import Path
import sys

import pytest

from scripts import ci_verify_package
from scripts.ci_verify_package import verify_package
from src.champion_artifact import ChampionUnavailable

SHA = "1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870"
SOURCE = Path(__file__).resolve().parents[1] / "artifacts/champion_wc2022_v1"


def test_versioned_champion_package_is_verifiable():
    result = verify_package(SOURCE, SHA)
    assert result["model_sha256"] == SHA
    assert result["features"] == 9


def test_package_rejects_wrong_expected_sha():
    with pytest.raises(ChampionUnavailable, match="SHA-256"):
        verify_package(SOURCE, "0" * 64)


def test_package_rejects_missing_metrics(tmp_path):
    for file in SOURCE.iterdir():
        if file.name != "training_metrics.json":
            (tmp_path / file.name).write_bytes(file.read_bytes())
    with pytest.raises(ValueError, match="five regular export files"):
        verify_package(tmp_path, SHA)


def test_package_rejects_corrupted_model(tmp_path):
    for file in SOURCE.iterdir():
        (tmp_path / file.name).write_bytes(file.read_bytes())
    model = tmp_path / "model.joblib"
    data = bytearray(model.read_bytes())
    data[0] ^= 1
    model.write_bytes(data)
    with pytest.raises(ChampionUnavailable, match="SHA-256"):
        verify_package(tmp_path, SHA)


def test_package_rejects_malformed_expected_hash():
    with pytest.raises(ValueError, match="64 lowercase"):
        verify_package(SOURCE, "not-a-sha")


def test_package_rejects_unexpected_file(tmp_path):
    for file in SOURCE.iterdir():
        (tmp_path / file.name).write_bytes(file.read_bytes())
    (tmp_path / "extra.txt").write_text("synthetic", encoding="utf-8")
    with pytest.raises(ValueError, match="five regular"):
        verify_package(tmp_path, SHA)


def test_package_rejects_wrong_training_csv(tmp_path, monkeypatch):
    wrong_csv = tmp_path / "shots_features_360.csv"
    wrong_csv.write_text("synthetic wrong dataset\n", encoding="utf-8")
    monkeypatch.setattr(ci_verify_package, "DATASET", wrong_csv)
    with pytest.raises(ValueError, match="Training CSV differs"):
        verify_package(SOURCE, SHA)


def test_package_rejects_invalid_training_metrics(tmp_path):
    for file in SOURCE.iterdir():
        (tmp_path / file.name).write_bytes(file.read_bytes())
    (tmp_path / "training_metrics.json").write_text(json.dumps({"cv_oof": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="metrics export"):
        verify_package(tmp_path, SHA)


def test_package_cli_prints_verified_public_digest(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ci_verify_package", "--package", str(SOURCE), "--expected-sha", SHA])
    assert ci_verify_package.main() == 0
    assert json.loads(capsys.readouterr().out)["model_sha256"] == SHA
