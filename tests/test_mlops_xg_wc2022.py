"""Focused tests for the new local xG MLOps pipeline; no historical artifacts are written."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts.mlops_xg_wc2022 import (
    DATA_SHA,
    DATA,
    G4,
    S9,
    checked_metrics,
    gate_metrics,
    historic_hashes,
    load_verified_dataset,
    promote_if_passed,
    select_candidate,
    sha256_file,
    validate_split_frame,
    verify_external_process,
)
from src.season_evaluation import new_baseline


def synthetic_partitions() -> tuple[pd.DataFrame, dict]:
    rows = []
    split = {}
    for part, mid in (("train", 101), ("calibration", 202), ("test", 303)):
        split[f"{part}_match_ids"] = [mid]
        for label in (0, 1):
            row = {feature: float(label + 1) for feature in S9}
            rows.append({**row, "id": f"{part}-{label}", "partition": part, "match_id": mid, "is_goal": label})
    return pd.DataFrame(rows), split


def test_frozen_dataset_integrity_and_order() -> None:
    frames, split = load_verified_dataset()
    assert DATA_SHA == sha256_file(DATA)
    assert [len(frames[p]) for p in ("train", "calibration", "test")] == [871, 271, 311]
    assert [len(split[f"{p}_match_ids"]) for p in ("train", "calibration", "test")] == [40, 11, 13]
    assert G4 == ("distance_to_goal", "shot_angle_deg", "is_header", "is_penalty")
    assert S9[:4] == G4
    assert S9[4:] == (
        "defenders_in_cone",
        "nearest_defender_dist",
        "opponents_within_3m",
        "gk_in_cone",
        "gk_dist_to_goal",
    )
    assert len(historic_hashes()) == 7


def test_synthetic_tampered_dataset_sha_rejected(tmp_path, monkeypatch) -> None:
    from scripts import mlops_xg_wc2022

    modified = tmp_path / "shots_features_360.csv"
    modified.write_bytes(DATA.read_bytes() + b"\n")
    monkeypatch.setattr(mlops_xg_wc2022, "DATA", modified)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_dataset()


def test_synthetic_match_overlap_rejected() -> None:
    df, split = synthetic_partitions()
    validate_split_frame(df, split)
    df.loc[df.partition.eq("test"), "match_id"] = 101
    split["test_match_ids"] = [101]
    with pytest.raises(ValueError, match="leakage"):
        validate_split_frame(df, split)


def test_synthetic_missing_feature_rejected() -> None:
    df, split = synthetic_partitions()
    with pytest.raises(ValueError, match="Missing dataset columns"):
        validate_split_frame(df.drop(columns=[S9[-1]]), split)


def test_metric_validation() -> None:
    result = checked_metrics([0, 1, 0, 1], [0.1, 0.8, 0.2, 0.7])
    assert result["roc_auc"] == 1.0
    assert 0 < result["brier_score"] < 1
    assert 0 < result["log_loss"]
    with pytest.raises(ValueError):
        checked_metrics([0, 1], [0.1, float("nan")])


@pytest.mark.parametrize(
    "value",
    [
        {"roc_auc": 0.77, "brier_score": 0.08, "log_loss": 0.3},
        {"roc_auc": 0.81, "brier_score": 0.096, "log_loss": 0.3},
        {"roc_auc": 0.81, "brier_score": 0.08, "log_loss": 0.321},
        {"roc_auc": float("nan"), "brier_score": 0.08, "log_loss": 0.3},
        {"roc_auc": 0.81, "brier_score": 0.08},
        {"roc_auc": 1.1, "brier_score": 0.08, "log_loss": 0.3},
        {"roc_auc": 0.81, "brier_score": -0.1, "log_loss": 0.3},
    ],
)
def test_synthetic_gate_failure_has_no_promotion(tmp_path, value: dict) -> None:
    model = tmp_path / "model.joblib"
    model.write_bytes(b"synthetic fixture only")
    passed, reasons = gate_metrics(
        value, model, sha256_file(model), {"roc_auc": 0.78, "brier_score": 0.095, "log_loss": 0.320}
    )
    calls = []
    assert not passed and reasons
    with pytest.raises(ValueError, match="promotion forbidden"):
        promote_if_passed(passed, lambda: calls.append("promoted"))
    assert calls == []


def test_synthetic_gate_accepts_valid_model(tmp_path) -> None:
    model = tmp_path / "model.joblib"
    model.write_bytes(b"synthetic fixture only")
    passed, reasons = gate_metrics(
        {"roc_auc": 0.81, "brier_score": 0.09, "log_loss": 0.31},
        model,
        sha256_file(model),
        {"roc_auc": 0.78, "brier_score": 0.095, "log_loss": 0.320},
    )
    assert passed and reasons == []
    assert promote_if_passed(passed, lambda: "promoted") == "promoted"


def test_synthetic_wrong_sha_rejected(tmp_path) -> None:
    model = tmp_path / "model.joblib"
    model.write_bytes(b"synthetic fixture only")
    passed, reasons = gate_metrics(
        {"roc_auc": 0.81, "brier_score": 0.09, "log_loss": 0.31},
        model,
        "0" * 64,
        {"roc_auc": 0.78, "brier_score": 0.095, "log_loss": 0.320},
    )
    assert not passed and "model artifact SHA-256 mismatch" in reasons


def test_selection_order_uses_brier_then_logloss_then_auc() -> None:
    scores = {
        "logistic_g4_sigmoid": {"brier_score": 0.09, "log_loss": 0.31, "roc_auc": 0.8},
        "logistic_s9_sigmoid": {"brier_score": 0.08, "log_loss": 0.32, "roc_auc": 0.81},
        "gbdt_s9_monotone": {"brier_score": 0.08, "log_loss": 0.30, "roc_auc": 0.79},
    }
    assert select_candidate(scores) == "gbdt_s9_monotone"


def test_synthetic_joblib_reloads_in_new_process(tmp_path) -> None:
    x = pd.DataFrame(
        [
            [4.0, 30.0, 0.0, 0.0],
            [20.0, 5.0, 1.0, 0.0],
            [10.0, 20.0, 0.0, 0.0],
            [40.0, 2.0, 1.0, 0.0],
        ],
        columns=G4,
    )
    estimator = new_baseline().fit(x, np.asarray([1, 0, 1, 0]))
    path = tmp_path / "synthetic.joblib"
    joblib.dump(estimator, path)
    expected = float(estimator.predict_proba(x.iloc[[0]])[0, 1])
    verify_external_process(path, G4, x.iloc[[0]], expected)
