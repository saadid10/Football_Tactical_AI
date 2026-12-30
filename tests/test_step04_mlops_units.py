"""Small synthetic checks for the MLOps paths without touching historical runs."""

from __future__ import annotations

from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts import mlops_xg_wc2022 as pipeline
from src.season_evaluation import new_baseline


def synthetic_shots(match_ids: range) -> pd.DataFrame:
    """Each match has both labels; no real match or model is written."""
    rows = []
    for match_id in match_ids:
        for label in (0, 1) * 6:
            rows.append(
                {
                    "match_id": match_id,
                    "is_goal": label,
                    "distance_to_goal": 20.0 - 10.0 * label + match_id / 100.0,
                    "shot_angle_deg": 10.0 + 15.0 * label,
                    "is_header": float(label),
                    "is_penalty": 0.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("calibration", ["sigmoid", "none"])
def test_synthetic_grouped_cv_fills_each_prediction(calibration):
    train = synthetic_shots(range(101, 111))
    spec = {"features": pipeline.G4, "factory": new_baseline, "calibration": calibration}
    scores, out_of_fold, elapsed = pipeline.cross_validate(train, spec)
    assert len(out_of_fold) == len(train)
    assert np.isfinite(out_of_fold).all()
    assert np.logical_and(out_of_fold >= 0, out_of_fold <= 1).all()
    assert scores["roc_auc"] >= 0.5
    assert np.isfinite(scores["brier_score"])
    assert elapsed >= 0


@pytest.mark.parametrize("calibration", ["sigmoid", "none"])
def test_synthetic_final_fit_keeps_calibration_separate(calibration):
    train = synthetic_shots(range(101, 111))
    calibration_frame = synthetic_shots(range(201, 204))
    assert set(train.match_id).isdisjoint(calibration_frame.match_id)
    spec = {"features": pipeline.G4, "factory": new_baseline, "calibration": calibration}
    model, scores, elapsed = pipeline.fit_final(train, calibration_frame, spec)
    assert scores["calibration_raw_holdout"]["brier_score"] >= 0
    assert (scores["calibration_fit_in_sample"] is None) == (calibration == "none")
    assert model.predict_proba(calibration_frame[list(pipeline.G4)]).shape == (len(calibration_frame), 2)
    assert elapsed >= 0


def test_synthetic_plots_and_registry_flavor_use_same_joblib(tmp_path):
    train = synthetic_shots(range(101, 111))
    x = train[list(pipeline.G4)]
    model = new_baseline().fit(x, train.is_goal)
    model_path = tmp_path / "synthetic.joblib"
    joblib.dump(model, model_path)
    flavor = pipeline.XGProbabilityModel()
    flavor.load_context(SimpleNamespace(artifacts={"model_joblib": str(model_path)}))
    assert np.allclose(flavor.predict(None, x.iloc[:3]), model.predict_proba(x.iloc[:3])[:, 1])
    output = tmp_path / "synthetic_plots"
    pipeline.plot_predictions(train.is_goal, model.predict_proba(x)[:, 1], output, "synthetic")
    assert {path.name for path in output.iterdir()} == {"roc.png", "calibration.png", "xg_distribution.png"}
    assert all(path.stat().st_size > 0 for path in output.iterdir())


def test_synthetic_experiment_preparation_uses_isolated_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "WORK", tmp_path)

    class Client:
        def __init__(self):
            self.created_location = None
            self.existing = False

        def get_experiment_by_name(self, name):
            assert name == pipeline.EXPERIMENT
            return SimpleNamespace(experiment_id="existing") if self.existing else None

        def create_experiment(self, name, artifact_location):
            self.created_location = artifact_location
            return "created"

    client = Client()
    assert pipeline.prepare_experiment(client) == "created"
    assert client.created_location == (tmp_path / "artifacts").resolve().as_uri()
    client.existing = True
    assert pipeline.prepare_experiment(client) == "existing"


def test_synthetic_selection_rejects_missing_or_nonfinite_cv():
    with pytest.raises(ValueError, match="Missing candidate"):
        pipeline.select_candidate({})
    scores = {name: {"roc_auc": 0.8, "brier_score": 0.09, "log_loss": 0.3} for name in pipeline.CANDIDATES}
    scores["logistic_g4_sigmoid"]["brier_score"] = float("nan")
    with pytest.raises(ValueError, match="Invalid CV"):
        pipeline.select_candidate(scores)
