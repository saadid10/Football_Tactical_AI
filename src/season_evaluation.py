"""Predeclared season evaluation, with match-disjoint fitting/calibration/test."""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models_xg import FEATURE_COLUMNS


def validate_partitions(split, all_match_ids):
    names = ["train_match_ids", "calibration_match_ids", "test_match_ids"]
    groups = [set(split[name]) for name in names]
    if any(not group for group in groups):
        raise ValueError("Every partition must contain matches.")
    if any(len(split[name]) != len(group) for name, group in zip(names, groups)):
        raise ValueError("Duplicate match ID within a partition.")
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Match leakage between training, calibration and final test.")
    if set.union(*groups) != set(int(mid) for mid in all_match_ids):
        raise ValueError("Partitions do not cover exactly the corpus.")


def clean_shots(shots):
    required = FEATURE_COLUMNS + ["x", "y", "is_goal", "match_id"]
    missing = set(required) - set(shots)
    if missing:
        raise ValueError(f"Missing shot columns: {sorted(missing)}")
    numeric = shots[required].apply(lambda column: np.asarray(column, dtype=float))
    valid = np.isfinite(numeric.to_numpy()).all(axis=1)
    valid &= shots.x.between(0, 120) & shots.y.between(0, 80)
    valid &= shots.is_goal.isin([0, 1]) & shots.is_header.isin([0, 1]) & shots.is_penalty.isin([0, 1])
    return shots.loc[valid].reset_index(drop=True)


def new_baseline():
    # Scaling is fitted separately inside each training fold, never on held-out rows.
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42))


def new_baseline_360():
    # Imputation and scaling are fitted strictly on training rows.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42),
    )


def fit_models(train, calibration, feature_columns=FEATURE_COLUMNS, model_factory=new_baseline):
    if set(train.match_id) & set(calibration.match_id):
        raise ValueError("Training and calibration matches must be disjoint.")
    if train.is_goal.nunique() != 2 or calibration.is_goal.nunique() != 2:
        raise ValueError("Both outcomes are needed in training and calibration.")
    base = model_factory().fit(train[feature_columns], train.is_goal.astype(int))
    # FrozenEstimator prevents the base model being refit on calibration examples.
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
    calibrated.fit(calibration[feature_columns], calibration.is_goal.astype(int))
    return base, calibrated


def metrics(y, probabilities):
    y, probabilities = np.asarray(y), np.asarray(probabilities, dtype=float)
    if not len(y) or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Invalid probability predictions.")
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)) if len(np.unique(y)) == 2 else None,
        "brier_score": float(brier_score_loss(y, probabilities)),
        "log_loss": float(log_loss(y, probabilities, labels=[0, 1])),
    }


def bootstrap_matches(predictions, column="logistic_sigmoid", iterations=1000):
    rng = np.random.default_rng(42)
    indices = [np.flatnonzero(predictions.match_id.to_numpy() == mid) for mid in sorted(predictions.match_id.unique())]
    labels = predictions.is_goal.to_numpy()
    probabilities = predictions[column].to_numpy()
    scores = {key: [] for key in ["roc_auc", "brier_score", "log_loss"]}
    for _ in range(iterations):
        sample = np.concatenate([indices[i] for i in rng.integers(0, len(indices), len(indices))])
        for key, value in metrics(labels[sample], probabilities[sample]).items():
            if value is not None:
                scores[key].append(value)
    return {
        "method": f"95% percentile intervals; {iterations} whole-match bootstrap draws; seed=42",
        "limitations": "Within-season uncertainty only; cross-match dependence and domain shift are not modelled.",
        "intervals": {
            key: {"lower": float(np.quantile(values, 0.025)), "upper": float(np.quantile(values, 0.975))}
            for key, values in scores.items()
        },
    }
