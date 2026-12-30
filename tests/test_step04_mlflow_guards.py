"""Negative controls for split integrity and the MLOps command entry point."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from scripts import mlops_xg_wc2022 as pipeline


def synthetic_partitions():
    rows = []
    split = {}
    for part, mid in (("train", 101), ("calibration", 202), ("test", 303)):
        split[f"{part}_match_ids"] = [mid]
        for label in (0, 1):
            rows.append(
                {
                    "id": f"{part}-{label}",
                    "match_id": mid,
                    "partition": part,
                    "is_goal": label,
                    **{key: float(label + 1) for key in pipeline.S9},
                }
            )
    return pd.DataFrame(rows), split


@pytest.mark.parametrize(
    "change,message",
    [
        ("missing_id", "Shot IDs"),
        ("duplicate_id", "Shot IDs"),
        ("unknown_partition", "partition labels"),
        ("missing_match", "Invalid match IDs"),
        ("bad_label", "Invalid match IDs"),
        ("duplicate_split_id", "Match list mismatch"),
        ("single_class", "Both labels"),
        ("missing_g4", "Invalid G4"),
        ("infinite_s9", "Infinite S9"),
    ],
)
def test_synthetic_split_guards(change, message):
    frame, split = synthetic_partitions()
    if change == "missing_id":
        frame.loc[0, "id"] = None
    elif change == "duplicate_id":
        frame.loc[1, "id"] = frame.loc[0, "id"]
    elif change == "unknown_partition":
        frame.loc[0, "partition"] = "unknown"
    elif change == "missing_match":
        frame.loc[0, "match_id"] = np.nan
    elif change == "bad_label":
        frame.loc[0, "is_goal"] = 2
    elif change == "duplicate_split_id":
        split["train_match_ids"].append(101)
    elif change == "single_class":
        frame.loc[frame.partition.eq("test"), "is_goal"] = 1
    elif change == "missing_g4":
        frame.loc[0, pipeline.G4[0]] = np.nan
    elif change == "infinite_s9":
        frame.loc[0, pipeline.S9[-1]] = np.inf
    with pytest.raises(ValueError, match=message):
        pipeline.validate_split_frame(frame, split)


@pytest.mark.parametrize("gate,exit_code", [("PASS", 0), ("FAIL", 2)])
def test_cli_returns_gate_status_without_training(monkeypatch, capsys, gate, exit_code):
    called = []
    monkeypatch.setattr(sys, "argv", ["mlops_xg_wc2022"])
    monkeypatch.setattr(pipeline, "run", lambda thresholds: called.append(thresholds) or {"gate": gate})
    assert pipeline.main() == exit_code
    assert called == [pipeline.DEFAULT_THRESHOLDS]
    assert gate in capsys.readouterr().out


def test_cli_rejects_invalid_threshold_before_running(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mlops_xg_wc2022", "--gate-max-brier", "nan"])
    monkeypatch.setattr(pipeline, "run", lambda thresholds: pytest.fail("No training should be started"))
    with pytest.raises(SystemExit) as exc:
        pipeline.main()
    assert exc.value.code == 2
