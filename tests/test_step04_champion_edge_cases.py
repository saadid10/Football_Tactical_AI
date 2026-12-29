"""Cover remaining champion integrity guards using an isolated package copy."""

import json
from pathlib import Path

import pytest

from src import champion_artifact


@pytest.fixture
def package_copy(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "artifacts/champion_wc2022_v1"
    for name in ("model.joblib", "model.sha256", "model_metadata.json", "validation_report.json"):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    monkeypatch.setenv(
        "FOOTBALL_AI_CHAMPION_SHA256", "1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870"
    )
    return tmp_path


def test_champion_requires_configured_package(monkeypatch):
    monkeypatch.delenv("FOOTBALL_AI_CHAMPION_PACKAGE", raising=False)
    with pytest.raises(champion_artifact.ChampionUnavailable, match="configuré"):
        champion_artifact.champion_package()


def test_champion_rejects_non_object_metadata(package_copy):
    (package_copy / "model_metadata.json").write_text("[]", encoding="utf-8")
    with pytest.raises(champion_artifact.ChampionUnavailable, match="Métadonnées"):
        champion_artifact.verify_champion(package_copy)


def test_champion_rejects_invalid_feature_type_value(package_copy):
    path = package_copy / "model_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    first_feature = metadata["features"][0]
    metadata["feature_types"][first_feature] = "object"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(champion_artifact.ChampionUnavailable, match="Types des features"):
        champion_artifact.verify_champion(package_copy)


def test_champion_rejects_deserialization_error(package_copy, monkeypatch):
    def corrupt(_path):
        raise ValueError("synthetic deserialization failure")

    monkeypatch.setattr(champion_artifact.joblib, "load", corrupt)
    with pytest.raises(champion_artifact.ChampionUnavailable, match="illisible"):
        champion_artifact.load_champion(package_copy)
