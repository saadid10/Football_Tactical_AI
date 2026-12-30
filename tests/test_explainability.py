import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.cluster import KMeans
from src.explainability import (
    explain_cosine_pair,
    explain_linear_xg,
    explain_scouting_cluster,
    format_xg_feature_value,
    global_linear_shap_importance,
    global_scouting_shap_importance,
    summarize_xg_contributions,
    verify_training_background_file,
)


@pytest.fixture
def calibrated_model_data():
    rng = np.random.default_rng(17)
    names = ["distance_to_goal", "shot_angle_deg", "defenders_in_cone"]
    raw = rng.normal(size=(500, len(names)))
    raw[:, 0] = np.abs(raw[:, 0]) * 12 + 8
    raw[:, 1] = np.abs(raw[:, 1]) * 10 + 5
    raw[:, 2] = np.abs(raw[:, 2]) * 2
    logits = 1.8 - 0.11 * raw[:, 0] + 0.09 * raw[:, 1] - 0.23 * raw[:, 2]
    y = rng.binomial(1, 1 / (1 + np.exp(-logits)))
    frame = pd.DataFrame(raw, columns=names)
    frame.loc[::13, "defenders_in_cone"] = np.nan
    train, calibration = frame.iloc[:350].copy(), frame.iloc[350:].copy()
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=17),
    )
    model.fit(train, y[:350])
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
    calibrated.fit(calibration, y[350:])
    return calibrated, train, calibration, names


def test_calibrated_linear_shap_is_additive_with_missing_context(calibrated_model_data):
    model, background, observations, names = calibrated_model_data
    explanation = explain_linear_xg(model, background, observations.iloc[[0]], names)

    assert explanation.feature_names == tuple(names)
    assert np.isfinite(explanation.contributions).all()
    assert explanation.reconstructed_probability == pytest.approx(
        model.predict_proba(observations.iloc[[0]])[0, 1], abs=1e-9
    )
    assert explanation.predicted_probability == pytest.approx(explanation.reconstructed_probability)
    assert explanation.background_means.shape == (len(names),)


def test_xg_shap_summary_labels_binary_values_and_separates_imputed_context():
    names = ["is_header", "is_penalty", "defenders_in_cone", "distance_to_goal"]
    values = [0, 0, np.nan, 14.0]
    contributions = [0.21, -0.08, 0.50, -0.12]
    labels = {
        "is_header": "Tir de la tête",
        "is_penalty": "Penalty",
        "defenders_in_cone": "Défenseurs dans le cône",
        "distance_to_goal": "Distance au but",
    }

    summary = summarize_xg_contributions(names, values, contributions, labels)

    assert summary["increase"] == ("Tir de la tête [0 — pied / autre] (+0.210 log-odds)",)
    assert summary["decrease"] == (
        "Distance au but [14.000] (-0.120 log-odds)",
        "Penalty [0 — hors penalty] (-0.080 log-odds)",
    )
    assert summary["imputed"] == ("Défenseurs dans le cône",)
    assert format_xg_feature_value("is_header", 1) == "1 — tir de la tête"
    assert format_xg_feature_value("is_penalty", 1) == "1 — penalty"
    assert format_xg_feature_value("gk_in_cone", 1) == "1 — gardien dans le cône"
    assert format_xg_feature_value("gk_in_cone", 0) == "0 — gardien hors cône"
    assert format_xg_feature_value("defenders_in_cone", 2.0) == "2"
    assert "médiane train" in format_xg_feature_value("defenders_in_cone", np.nan)


def test_xg_shap_summary_requires_aligned_inputs():
    with pytest.raises(ValueError, match="must align"):
        summarize_xg_contributions(["is_header"], [0, 1], [0.1])


def test_global_importance_uses_additive_values_and_is_ranked(calibrated_model_data):
    model, background, _, names = calibrated_model_data
    importance = global_linear_shap_importance(model, background, names)

    assert list(importance.columns) == ["feature", "mean_abs_shap_log_odds"]
    assert set(importance.feature) == set(names)
    assert (importance.mean_abs_shap_log_odds >= 0).all()
    assert importance.mean_abs_shap_log_odds.is_monotonic_decreasing


def test_linear_shap_rejects_empty_background(calibrated_model_data):
    model, background, _, names = calibrated_model_data
    with pytest.raises(ValueError, match="at least one row"):
        explain_linear_xg(model, background.iloc[:0], background.iloc[[0]], names)


def test_training_background_file_requires_matching_checksum(tmp_path):
    source = tmp_path / "training.csv"
    source.write_text("feature\n1\n", encoding="utf-8")
    digest = __import__("hashlib").sha256(source.read_bytes()).hexdigest()
    assert verify_training_background_file(source, digest) == source
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_training_background_file(source, "wrong")
    with pytest.raises(ValueError, match="No expected SHA-256"):
        verify_training_background_file(source, None)


def test_scouting_cluster_shap_and_cosine_decomposition_are_exact():
    from pathlib import Path
    import joblib
    from src.scouting import STYLE_FEATURES, similar_players, load_scouting_bundle

    rng = np.random.default_rng(42)
    names = ["f1", "f2", "f3", "f4"]
    X = pd.DataFrame(rng.normal(size=(90, 4)), columns=names)
    scaler = StandardScaler().fit(X)
    z = scaler.transform(X)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit(z)
    scouting_model = {"scaler": scaler, "kmeans": kmeans}

    expl = explain_scouting_cluster(scouting_model, X, X.iloc[[0]], names)
    assert expl.reconstructed_score == pytest.approx(expl.predicted_score, abs=1e-10)
    assert expl.baseline_score + float(np.sum(expl.contributions)) == pytest.approx(expl.predicted_score, abs=1e-10)

    glob = global_scouting_shap_importance(scouting_model, X, names)
    assert list(glob.columns) == ["feature", "mean_abs_shap_affinity"]
    assert glob.mean_abs_shap_affinity.is_monotonic_decreasing

    cos_df = explain_cosine_pair(scouting_model, X.iloc[[0]], X.iloc[[1]], names)
    z0, z1 = z[0], z[1]
    expected_cos = float((z0 @ z1) / (np.linalg.norm(z0) * np.linalg.norm(z1)))
    assert float(cos_df["cosine_contribution"].sum()) == pytest.approx(expected_cos, abs=1e-10)

    root = Path(__file__).resolve().parents[1]
    bundle = load_scouting_bundle(root)
    if bundle is not None:
        profiles, metadata = bundle
        real_model = joblib.load(root / "models/scouting_style.joblib")
        target = profiles.iloc[[0]]
        real_expl = explain_scouting_cluster(
            real_model, profiles[STYLE_FEATURES], target[STYLE_FEATURES], STYLE_FEATURES
        )
        assert real_expl.assigned_cluster == int(target["cluster"].iloc[0])
        assert real_expl.reconstructed_score == pytest.approx(real_expl.predicted_score, abs=1e-9)
        matches = similar_players(profiles, metadata, target["profile_id"].iloc[0], top_n=1)
        cand = profiles.loc[profiles["profile_id"].eq(matches["profile_id"].iloc[0]), STYLE_FEATURES]
        real_cos = explain_cosine_pair(real_model, target[STYLE_FEATURES], cand, STYLE_FEATURES)
        assert float(real_cos["cosine_contribution"].sum()) == pytest.approx(
            float(matches["cosine_similarity"].iloc[0]), abs=1e-9
        )
