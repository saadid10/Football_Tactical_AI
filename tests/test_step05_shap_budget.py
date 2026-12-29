"""Guard probability and additivity when the exact SHAP background is sampled."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features_360 import FEATURE_COLUMNS_360
from src.models_gbdt import explain_nonlinear_xg_shapley
from src import tactical_simulation


def test_deterministic_background_budget_preserves_prediction_and_additivity():
    root = Path(__file__).resolve().parents[1]
    package = root / "artifacts/champion_wc2022_v1"
    model = joblib.load(package / "model.joblib")
    frame = pd.read_csv(root / "reports/wc_2022/shots_features_360.csv")
    background = frame.loc[frame["partition"].eq("train"), FEATURE_COLUMNS_360]
    deviations = []
    for index in np.linspace(0, len(background) - 1, 12, dtype=int):
        observation = background.iloc[[int(index)]]
        reference = explain_nonlinear_xg_shapley(model, background, observation, FEATURE_COLUMNS_360, max_background=64)
        optimized = explain_nonlinear_xg_shapley(model, background, observation, FEATURE_COLUMNS_360, max_background=32)
        historical_default = explain_nonlinear_xg_shapley(model, background, observation, FEATURE_COLUMNS_360)
        assert abs(historical_default.baseline_log_odds - reference.baseline_log_odds) < 1e-12
        assert abs(reference.predicted_probability - optimized.predicted_probability) < 1e-12
        assert abs(optimized.reconstructed_probability - optimized.predicted_probability) < 1e-12
        assert tuple(optimized.feature_names) == tuple(FEATURE_COLUMNS_360)
        deviations.extend(abs(reference.contributions - optimized.contributions))
    assert float(np.mean(deviations)) < 0.06


def test_champion_budget_does_not_change_historical_gbdt(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv(
        "FOOTBALL_AI_CHAMPION_PACKAGE",
        str(root / "artifacts/champion_wc2022_v1"),
    )
    monkeypatch.setenv(
        "FOOTBALL_AI_CHAMPION_SHA256",
        "1787d51e89ec0164a3224e7a79b1704c8c26e2e52933cbc65b5435afe029c870",
    )
    observed_budgets = []
    original = tactical_simulation.explain_nonlinear_xg_shapley

    def recording_explanation(*args, **kwargs):
        observed_budgets.append(kwargs["max_background"])
        return original(*args, **kwargs)

    monkeypatch.setattr(tactical_simulation, "explain_nonlinear_xg_shapley", recording_explanation)
    for model_key in ("mlflow_champion", "wc_2022_360_gbdt", "epl_2015_16_gbdt"):
        result = tactical_simulation.simulate_shot_xg(x=100.0, y=40.0, model_key=model_key)
        assert 0.0 <= result["xg_probability"] <= 1.0
    assert observed_budgets == [32, 64, 64]
