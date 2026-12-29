"""Additive SHAP explanations for the project's linear xG models.

The implementation uses the exact interventional SHAP solution for a linear
model: beta_j * (x_j - E[X_j]).  For sigmoid-calibrated models, contributions
are scaled by the calibration slope so that they add up exactly on calibrated
log-odds.  This avoids adding a dependency while keeping the interpretation
explicit and testable.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def verify_training_background_file(path: str | Path, expected_sha256: str | None) -> Path:
    """Reject a SHAP training CSV that is absent from or differs from its manifest."""
    source = Path(path)
    if not expected_sha256:
        raise ValueError(f"No expected SHA-256 recorded for the SHAP background: {source.name}")
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual.lower() != str(expected_sha256).lower():
        raise ValueError(f"SHAP background checksum mismatch: {source.name}")
    return source


@dataclass(frozen=True)
class LinearShapExplanation:
    """Explanation values and the model output's additive baseline."""

    feature_names: tuple[str, ...]
    baseline_log_odds: float
    predicted_probability: float | np.ndarray
    reconstructed_probability: float | np.ndarray
    contributions: np.ndarray
    explained_values: np.ndarray
    background_means: np.ndarray


@dataclass(frozen=True)
class ScoutingClusterShapExplanation:
    """Exact additive SHAP values for one fixed KMeans cluster-affinity score.

    This decomposes the continuous score for the assigned cluster. It does not
    explain the discrete nearest-centroid (argmin) decision itself.
    """

    feature_names: tuple[str, ...]
    assigned_cluster: int
    baseline_score: float
    predicted_score: float
    reconstructed_score: float
    contributions: np.ndarray
    explained_values: np.ndarray
    background_means: np.ndarray


def format_xg_feature_value(feature: str, value: float) -> str:
    """Render an xG input without hiding the meaning of binary, count, or missing values."""
    if pd.isna(value):
        return "Manquante — médiane train utilisée"
    if feature == "is_header":
        return "1 — tir de la tête" if float(value) >= 0.5 else "0 — pied / autre"
    if feature == "is_penalty":
        return "1 — penalty" if float(value) >= 0.5 else "0 — hors penalty"
    if feature == "gk_in_cone":
        return "1 — gardien dans le cône" if float(value) >= 0.5 else "0 — gardien hors cône"
    if feature in ("defenders_in_cone", "opponents_within_3m"):
        return f"{int(round(float(value)))}"
    return f"{float(value):.3f}"


def summarize_xg_contributions(
    feature_names: tuple[str, ...] | list[str],
    observed_values,
    contributions,
    feature_labels: dict[str, str] | None = None,
    top_n: int = 3,
) -> dict[str, tuple[str, ...]]:
    """Summarize only observed inputs; report imputed features separately.

    Missing inputs remain in the numerical SHAP table, but are excluded from
    claims about observed match context because their values were imputed.
    """
    names = tuple(feature_names)
    values = np.asarray(observed_values, dtype=object).reshape(-1)
    phi = np.asarray(contributions, dtype=float).reshape(-1)
    if top_n < 1 or len(names) != len(values) or len(names) != len(phi):
        raise ValueError("Feature names, values and contributions must align; top_n must be positive.")
    labels = feature_labels or {}
    rows = []
    missing = []
    for name, value, contribution in zip(names, values, phi):
        label = labels.get(name, name)
        if pd.isna(value):
            missing.append(label)
            continue
        value_text = format_xg_feature_value(name, value)
        rows.append((label, value_text, float(contribution)))

    rises = sorted((row for row in rows if row[2] > 0), key=lambda row: row[2], reverse=True)[:top_n]
    falls = sorted((row for row in rows if row[2] < 0), key=lambda row: row[2])[:top_n]

    def render(row):
        return f"{row[0]} [{row[1]}] ({row[2]:+.3f} log-odds)"

    return {
        "increase": tuple(render(row) for row in rises),
        "decrease": tuple(render(row) for row in falls),
        "imputed": tuple(missing),
    }


def _as_frame(values, feature_names: tuple[str, ...] | list[str] | None) -> pd.DataFrame:
    if isinstance(values, pd.DataFrame):
        frame = values.copy()
        if feature_names is not None:
            missing = set(feature_names) - set(frame.columns)
            if missing:
                raise ValueError(f"Missing model features: {sorted(missing)}")
            frame = frame.loc[:, list(feature_names)]
        return frame
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError("Features must be a 1D or 2D array.")
    if feature_names is None:
        feature_names = tuple(f"feature_{i}" for i in range(array.shape[1]))
    if len(feature_names) != array.shape[1]:
        raise ValueError("Feature names do not match the feature count.")
    return pd.DataFrame(array, columns=list(feature_names))


def _unwrap_model(model):
    if hasattr(model, "calibrated_classifiers_"):
        calibrated = model.calibrated_classifiers_
        if len(calibrated) != 1:
            raise ValueError("Only a single frozen logistic estimator is supported.")
        fitted = calibrated[0]
        if list(getattr(fitted, "classes", [])) != [0, 1]:
            raise ValueError("The calibrated model must use binary classes [0, 1].")
        if len(getattr(fitted, "calibrators", [])) != 1:
            raise ValueError("Expected one sigmoid calibrator for binary xG.")
        calibrator = fitted.calibrators[0]
        if not hasattr(calibrator, "a_") or not hasattr(calibrator, "b_"):
            raise ValueError("Only sigmoid calibration is supported.")
        # sklearn's sigmoid calibrator returns expit(-(a * margin + b)).
        calibration_slope = -float(calibrator.a_)
        calibration_intercept = -float(calibrator.b_)
        estimator = getattr(fitted.estimator, "estimator", fitted.estimator)
    else:
        calibration_slope = 1.0
        calibration_intercept = 0.0
        estimator = model

    if hasattr(estimator, "steps"):
        if len(estimator.steps) < 2:
            raise ValueError("A pipeline must have preprocessing and a classifier step.")
        transformer = estimator[:-1]
        classifier = estimator.steps[-1][1]
        transform = transformer.transform
    else:
        classifier = estimator

        def transform(frame):
            return frame.to_numpy(dtype=float)

    if not isinstance(classifier, LogisticRegression):
        raise TypeError("SHAP linear explanation is supported only for LogisticRegression.")
    if classifier.coef_.shape[0] != 1 or classifier.coef_.shape[1] != classifier.n_features_in_:
        raise ValueError("Expected a fitted binary logistic regression model.")
    return classifier, transform, calibration_slope, calibration_intercept


def explain_linear_xg(
    model,
    background,
    observations,
    feature_names: tuple[str, ...] | list[str] | None = None,
) -> LinearShapExplanation:
    """Explain one or more xG predictions with exact additive linear SHAP.

    The background must come from the model's training partition. Contributions
    are in calibrated log-odds (or raw log-odds for an uncalibrated estimator),
    not percentage-point changes in xG. Missing input values are handled by the
    model's own preprocessing pipeline.
    """
    if feature_names is None:
        feature_names = tuple(getattr(model, "feature_names_in_", ())) or None
    background_frame = _as_frame(background, feature_names)
    observation_frame = _as_frame(observations, feature_names)
    names = tuple(background_frame.columns)
    if tuple(observation_frame.columns) != names:
        raise ValueError("Background and observations must use the same feature order.")
    if background_frame.empty or observation_frame.empty:
        raise ValueError("Background and observations must each contain at least one row.")
    background_values = background_frame.to_numpy(dtype=float)
    observation_values = observation_frame.to_numpy(dtype=float)
    if np.isinf(background_values).any():
        raise ValueError("Background features contain infinite values.")
    if np.isinf(observation_values).any():
        raise ValueError("Observation features contain infinite values.")

    classifier, transform, calibration_slope, calibration_intercept = _unwrap_model(model)
    if len(names) != classifier.n_features_in_:
        raise ValueError("Feature count does not match the fitted classifier.")
    train_z = np.asarray(transform(background_frame), dtype=float)
    explained_z = np.asarray(transform(observation_frame), dtype=float)
    if train_z.ndim != 2 or explained_z.ndim != 2 or train_z.shape[1] != len(names):
        raise ValueError("Preprocessing changed feature count; transformed names are required.")
    if not np.isfinite(train_z).all() or not np.isfinite(explained_z).all():
        raise ValueError("Preprocessing produced non-finite model inputs.")

    mean_z = train_z.mean(axis=0)
    coefficients = classifier.coef_[0]
    raw_baseline = float(np.dot(coefficients, mean_z) + classifier.intercept_[0])
    baseline = calibration_slope * raw_baseline + calibration_intercept
    contributions = (explained_z - mean_z) * coefficients * calibration_slope
    reconstructed = expit(baseline + contributions.sum(axis=1))
    predicted = model.predict_proba(observation_frame)[:, 1]
    if not np.allclose(reconstructed, predicted, rtol=1e-7, atol=1e-9):
        raise ValueError("Additive explanation does not reconstruct the model's predicted xG.")

    return LinearShapExplanation(
        feature_names=names,
        baseline_log_odds=float(baseline),
        predicted_probability=float(predicted[0]) if len(predicted) == 1 else np.asarray(predicted),
        reconstructed_probability=float(reconstructed[0]) if len(reconstructed) == 1 else np.asarray(reconstructed),
        contributions=contributions[0] if len(contributions) == 1 else contributions,
        explained_values=explained_z[0] if len(explained_z) == 1 else explained_z,
        background_means=mean_z,
    )


def global_linear_shap_importance(
    model,
    training_background,
    feature_names: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Return mean absolute SHAP value by feature on training rows only."""
    frame = _as_frame(training_background, feature_names)
    if frame.empty:
        raise ValueError("Training background is empty.")
    # Process in bounded chunks to avoid materializing a second full season
    # matrix when a season-wide global summary is requested.
    absolute_sum = np.zeros(len(frame.columns), dtype=float)
    n_rows = 0
    for start in range(0, len(frame), 4096):
        values = explain_linear_xg(
            model,
            frame,
            frame.iloc[start : start + 4096],
            feature_names=tuple(frame.columns),
        ).contributions
        values = np.asarray(values, dtype=float)
        absolute_sum += np.abs(values).sum(axis=0)
        n_rows += len(values)
    importance = pd.DataFrame(
        {
            "feature": list(frame.columns),
            "mean_abs_shap_log_odds": absolute_sum / n_rows,
        }
    )
    return importance.sort_values("mean_abs_shap_log_odds", ascending=False, ignore_index=True)


def _unwrap_scouting_model(scouting_model):
    if not isinstance(scouting_model, dict) or "scaler" not in scouting_model or "kmeans" not in scouting_model:
        raise ValueError("Expected a scouting model dict with 'scaler' and 'kmeans'.")
    scaler = scouting_model["scaler"]
    kmeans = scouting_model["kmeans"]
    if not hasattr(scaler, "transform") or not hasattr(kmeans, "cluster_centers_"):
        raise TypeError("Scouting model must expose fitted 'scaler' and 'kmeans'.")
    centers = np.asarray(kmeans.cluster_centers_, dtype=float)
    if centers.ndim != 2 or centers.shape[0] < 2:
        raise ValueError("KMeans must contain at least two style clusters.")
    return scaler, kmeans, centers


def explain_scouting_cluster(
    scouting_model,
    background,
    observation,
    feature_names: tuple[str, ...] | list[str],
) -> ScoutingClusterShapExplanation:
    """Explain one fixed KMeans cluster-affinity score with exact linear SHAP.

    Cluster affinity relative to the mean centroid is:
        s_c(z) = 0.5 * (mean_m ||z - mu_m||^2 - ||z - mu_c||^2)
               = (mu_c - mu_bar) . z + 0.5 * (mean_m ||mu_m||^2 - ||mu_c||^2)
    The centroid mean is unweighted: every cluster center contributes equally,
    irrespective of cluster size. Because the quadratic ||z||^2 term cancels,
    s_c(z) is linear in standardized features and has exact SHAP contributions
    phi_j = (mu_{c,j} - mu_bar_j) * (z_j - E[Z_j]). This explains the score for
    the already-assigned cluster; it does not explain KMeans' argmin decision.
    """
    scaler, kmeans, centers = _unwrap_scouting_model(scouting_model)
    bg_frame = _as_frame(background, feature_names)
    obs_frame = _as_frame(observation, feature_names)
    names = tuple(bg_frame.columns)
    if bg_frame.empty or len(obs_frame) != 1:
        raise ValueError("Scouting SHAP requires non-empty background and a single observation.")
    if not np.isfinite(bg_frame.to_numpy(dtype=float)).all() or not np.isfinite(obs_frame.to_numpy(dtype=float)).all():
        raise ValueError("Scouting features must be finite.")

    z_bg = np.asarray(scaler.transform(bg_frame), dtype=float)
    z_obs = np.asarray(scaler.transform(obs_frame), dtype=float)[0]
    assigned = int(kmeans.predict(z_obs.reshape(1, -1))[0])

    mu_c = centers[assigned]
    mu_bar = centers.mean(axis=0)
    weights = mu_c - mu_bar
    mean_z = z_bg.mean(axis=0)
    constant = 0.5 * (float(np.mean(np.sum(centers**2, axis=1))) - float(np.sum(mu_c**2)))

    baseline_score = float(np.dot(weights, mean_z) + constant)
    contributions = weights * (z_obs - mean_z)
    reconstructed = float(baseline_score + np.sum(contributions))

    dists_sq = np.sum((centers - z_obs) ** 2, axis=1)
    predicted = float(0.5 * (np.mean(dists_sq) - dists_sq[assigned]))
    if not np.isclose(reconstructed, predicted, rtol=1e-7, atol=1e-9):
        raise ValueError("Scouting SHAP explanation does not reconstruct KMeans affinity.")

    return ScoutingClusterShapExplanation(
        feature_names=names,
        assigned_cluster=assigned,
        baseline_score=baseline_score,
        predicted_score=predicted,
        reconstructed_score=reconstructed,
        contributions=contributions,
        explained_values=z_obs,
        background_means=mean_z,
    )


def global_scouting_shap_importance(
    scouting_model,
    background,
    feature_names: tuple[str, ...] | list[str],
) -> pd.DataFrame:
    """Mean absolute linear SHAP contribution across assigned clusters on the corpus."""
    scaler, kmeans, centers = _unwrap_scouting_model(scouting_model)
    frame = _as_frame(background, feature_names)
    if frame.empty or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Scouting background must be non-empty and finite.")

    z = np.asarray(scaler.transform(frame), dtype=float)
    mean_z = z.mean(axis=0)
    labels = kmeans.predict(z)
    mu_bar = centers.mean(axis=0)
    weights = centers[labels] - mu_bar
    contributions = weights * (z - mean_z)
    importance = pd.DataFrame(
        {
            "feature": list(frame.columns),
            "mean_abs_shap_affinity": np.abs(contributions).mean(axis=0),
        }
    )
    return importance.sort_values("mean_abs_shap_affinity", ascending=False, ignore_index=True)


def explain_cosine_pair(
    scouting_model,
    target_row: pd.DataFrame,
    candidate_row: pd.DataFrame,
    feature_names: tuple[str, ...] | list[str],
) -> pd.DataFrame:
    """Algebraically decompose cosine similarity; these are not SHAP values.

    The per-feature terms are the normalized dot-product components. They sum
    to cosine similarity, but are not Shapley values because the normalization
    denominator depends on the complete feature vectors.
    """
    scaler, _, _ = _unwrap_scouting_model(scouting_model)
    t_frame = _as_frame(target_row, feature_names)
    c_frame = _as_frame(candidate_row, feature_names)
    if len(t_frame) != 1 or len(c_frame) != 1:
        raise ValueError("Target and candidate must each contain one row.")
    z_t = np.asarray(scaler.transform(t_frame), dtype=float)[0]
    z_c = np.asarray(scaler.transform(c_frame), dtype=float)[0]
    denom = float(np.linalg.norm(z_t) * np.linalg.norm(z_c))
    if denom <= 0:
        raise ValueError("Zero-norm feature vector cannot be decomposed.")
    contribs = (z_t * z_c) / denom
    return pd.DataFrame(
        {
            "feature": list(t_frame.columns),
            "z_target": z_t,
            "z_candidate": z_c,
            "cosine_contribution": contribs,
        }
    ).sort_values("cosine_contribution", ascending=False, ignore_index=True)
