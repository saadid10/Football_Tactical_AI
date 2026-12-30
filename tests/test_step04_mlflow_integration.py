"""Exercise the full MLflow orchestration with synthetic shots and isolated SQLite.

These tests never connect to or mutate the historical MLflow database or champion.
"""

from __future__ import annotations

import json

import mlflow
from mlflow import MlflowClient
import numpy as np
import pandas as pd
import pytest

from scripts import mlops_xg_wc2022 as pipeline


def synthetic_frames():
    rows = []
    split = {}
    for part, ids in (("train", range(101, 111)), ("calibration", range(201, 205)), ("test", range(301, 305))):
        split[f"{part}_match_ids"] = list(ids)
        for match_id in ids:
            for shot in range(16):
                goal = int(shot % 5 == 0)
                rows.append(
                    {
                        "id": f"{part}-{match_id}-{shot}",
                        "partition": part,
                        "match_id": match_id,
                        "is_goal": goal,
                        "distance_to_goal": 8.0 + shot * 1.5 + match_id / 1000,
                        "shot_angle_deg": 35.0 - shot * 0.8,
                        "is_header": int(shot % 7 == 0),
                        "is_penalty": int(shot == 0),
                        "defenders_in_cone": float(shot % 3),
                        "nearest_defender_dist": float(2 + shot % 4),
                        "opponents_within_3m": float(shot % 2),
                        "gk_in_cone": int(shot % 4 != 0),
                        "gk_dist_to_goal": float(1 + shot % 5),
                    }
                )
    full = pd.DataFrame(rows)
    return {
        name: full.loc[full.partition.eq(name)].reset_index(drop=True) for name in ("train", "calibration", "test")
    }, split


@pytest.fixture
def isolated_pipeline(tmp_path, monkeypatch):
    frames, split = synthetic_frames()
    root = tmp_path / "synthetic_project"
    root.mkdir()
    work = root / "mlflow_work"
    uri = f"sqlite:///{(root / 'tracking.db').as_posix()}"
    previous_uri = mlflow.get_tracking_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(pipeline, "ROOT", root)
    monkeypatch.setattr(pipeline, "WORK", work)
    monkeypatch.setattr(pipeline, "DATA_SHA", "synthetic-dataset")
    monkeypatch.setattr(pipeline, "SPLIT_SHA", "synthetic-split")
    monkeypatch.setattr(pipeline, "historic_hashes", lambda: {"synthetic_fixture": "unchanged"})
    monkeypatch.setattr(pipeline, "load_verified_dataset", lambda: (frames, split))
    monkeypatch.setattr(pipeline, "_version_tag", lambda: {"git_commit": "synthetic-fixture", "git_dirty": "false"})
    yield work, uri, frames
    mlflow.set_tracking_uri(previous_uri)


def test_synthetic_pipeline_rejects_without_registry_promotion(isolated_pipeline):
    work, uri, frames = isolated_pipeline
    assert len(frames["train"]) == 160
    report = pipeline.run({"roc_auc": 1.0, "brier_score": 0.0, "log_loss": 0.0})
    assert report["gate"] == "FAIL"
    assert report["reasons"]
    assert report["selection_uses_test"] is False
    assert len(report["run_ids"]) == 3
    assert not (work / "validated").exists()
    assert len(list((work / "rejections").glob("*.json"))) == 1
    client = MlflowClient(tracking_uri=uri)
    assert len(client.search_model_versions(f"name='{pipeline.REGISTERED_MODEL}'")) == 0


def test_synthetic_pipeline_passes_and_registry_keeps_exact_joblib(isolated_pipeline):
    work, uri, _ = isolated_pipeline
    report = pipeline.run({"roc_auc": 0.0, "brier_score": 1.0, "log_loss": 10.0})
    assert report["gate"] == "PASS"
    assert report["selection_uses_test"] is False
    assert len(report["run_ids"]) == 3
    assert str(report["registered_version"]) == "1"
    package = work / "validated" / report["run_ids"][report["winner"]]
    assert package.is_dir()
    digest = pipeline.sha256_file(package / "model.joblib")
    assert digest == report["model_sha256"] == (package / "model.sha256").read_text().strip()
    assert json.loads((package / "validation_report.json").read_text())["gate"] == "PASS"
    client = MlflowClient(tracking_uri=uri)
    version = client.get_model_version_by_alias(pipeline.REGISTERED_MODEL, "champion")
    assert str(version.version) == "1"
    assert version.run_id == report["run_ids"][report["winner"]]
    assert version.tags["model_sha256"] == digest
    assert np.isfinite(report["test_metrics_chosen_only"]["brier_score"])
