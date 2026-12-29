"""Non-linear Monotonic Gradient Boosting (HistGBDT) xG models & Exact Coalition Shapley engine.

Addresses linear logistic regression limitations by capturing non-linear spatial interactions
(distance × angle × goalkeeper positioning) while enforcing strict football domain monotonicity:
  - distance_to_goal      : -1 (farther -> lower or equal xG)
  - shot_angle_deg        : +1 (wider angle -> higher or equal xG)
  - is_header             : -1 (header -> lower or equal xG than foot at identical coordinates)
  - is_penalty            : +1 (penalty -> higher or equal xG)
  - defenders_in_cone     : -1 (more blockers in cone -> lower or equal xG)
  - nearest_defender_dist : +1 (more space -> higher or equal xG)
  - opponents_within_3m   : -1 (more close pressure -> lower or equal xG)
  - gk_in_cone            : -1 (goalkeeper blocking cone -> lower or equal xG; open net -> higher xG)
  - gk_dist_to_goal       :  0 (unconstrained non-linear U-curve: rushing 1v1 vs caught off-line)

Also provides exact game-theoretic interventional Shapley attributions over all 2^M coalitions
(M = 4 -> 16 coalitions; M = 9 -> 512 coalitions) in vectorized NumPy (~10 ms per shot).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from src.features_360 import FEATURE_COLUMNS_360
from src.models_xg import FEATURE_COLUMNS

MONOTONIC_CST_BASELINE: tuple[int, ...] = (-1, 1, -1, 1)
MONOTONIC_CST_360: tuple[int, ...] = (-1, 1, -1, 1, -1, 1, -1, -1, 0)


@dataclass(frozen=True)
class ExactShapleyExplanation:
    """Exact additive coalition Shapley explanation on the log-odds scale."""

    feature_names: tuple[str, ...]
    baseline_log_odds: float
    baseline_probability: float
    predicted_probability: float
    reconstructed_probability: float
    contributions: np.ndarray
    explained_values: np.ndarray


def build_monotonic_gbdt(
    uses_360: bool = True,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    max_iter: int = 160,
    min_samples_leaf: int = 20,
    l2_regularization: float = 1.5,
    random_state: int = 42,
) -> HistGradientBoostingClassifier:
    """Construct a monotonic HistGradientBoostingClassifier with native NaN handling."""
    cst = MONOTONIC_CST_360 if uses_360 else MONOTONIC_CST_BASELINE
    return HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        monotonic_cst=list(cst),
        early_stopping=False,
        random_state=random_state,
    )


def select_and_fit_monotonic_gbdt(
    train_df: pd.DataFrame,
    uses_360: bool = True,
    n_splits: int = 5,
) -> tuple[HistGradientBoostingClassifier, dict]:
    """Select regularization strictly via GroupKFold Brier score on training matches only."""
    feat_cols = list(FEATURE_COLUMNS_360 if uses_360 else FEATURE_COLUMNS)
    X_train = train_df[feat_cols]
    y_train = train_df["is_goal"].astype(int).to_numpy()
    groups = train_df["match_id"].to_numpy()

    candidates = [
        {"max_depth": 3, "learning_rate": 0.045, "max_iter": 140, "min_samples_leaf": 8, "l2_regularization": 2.2},
        {"max_depth": 3, "learning_rate": 0.05, "max_iter": 160, "min_samples_leaf": 10, "l2_regularization": 1.5},
        {"max_depth": 4, "learning_rate": 0.04, "max_iter": 150, "min_samples_leaf": 10, "l2_regularization": 2.5},
        {"max_depth": 4, "learning_rate": 0.05, "max_iter": 170, "min_samples_leaf": 12, "l2_regularization": 1.8},
    ]

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X_train, y_train, groups=groups))

    best_cfg = candidates[0]
    best_brier = float("inf")
    best_oof = np.zeros(len(train_df), dtype=float)
    grid_results = []

    for cfg in candidates:
        oof = np.zeros(len(train_df), dtype=float)
        for fit_idx, val_idx in splits:
            est = build_monotonic_gbdt(uses_360=uses_360, **cfg)
            est.fit(X_train.iloc[fit_idx], y_train[fit_idx])
            oof[val_idx] = est.predict_proba(X_train.iloc[val_idx])[:, 1]
        brier = float(np.mean((y_train - oof) ** 2))
        eps = 1e-12
        p_clip = np.clip(oof, eps, 1.0 - eps)
        logloss = float(-np.mean(y_train * np.log(p_clip) + (1 - y_train) * np.log(1 - p_clip)))
        grid_results.append({"params": cfg, "cv_brier": brier, "cv_log_loss": logloss})
        if brier < best_brier:
            best_brier = brier
            best_cfg = cfg
            best_oof = oof

    final_model = build_monotonic_gbdt(uses_360=uses_360, **best_cfg)
    final_model.fit(X_train, y_train)
    return final_model, {
        "selected_params": best_cfg,
        "cv_brier": best_brier,
        "oof_predictions": best_oof,
        "grid_search_train_only": grid_results,
    }


def _coalition_masks_and_weights(n_features: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute all 2^M binary coalition masks and Shapley kernel weights per feature."""
    n_coalitions = 1 << n_features
    ar = np.arange(n_coalitions, dtype=np.uint32)[:, None]
    bits = ((ar >> np.arange(n_features, dtype=np.uint32)[None, :]) & 1).astype(bool)
    sizes = bits.sum(axis=1)

    fact = np.array([math.factorial(k) for k in range(n_features + 1)], dtype=float)
    m_fact = fact[n_features]

    # For feature j: pairs (s_without, s_with) where s_with = s_without | (1 << j)
    without_idx = np.zeros((n_features, n_coalitions // 2), dtype=np.int32)
    with_idx = np.zeros((n_features, n_coalitions // 2), dtype=np.int32)
    weights = np.zeros((n_features, n_coalitions // 2), dtype=float)

    all_ids = np.arange(n_coalitions, dtype=np.int32)
    for j in range(n_features):
        bit_j = 1 << j
        mask_no_j = (all_ids & bit_j) == 0
        s_no = all_ids[mask_no_j]
        s_yes = s_no | bit_j
        sz = sizes[s_no]
        w = (fact[sz] * fact[n_features - sz - 1]) / m_fact
        without_idx[j] = s_no
        with_idx[j] = s_yes
        weights[j] = w

    return bits, without_idx, with_idx, weights


_COALITION_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def explain_nonlinear_xg_shapley(
    model,
    background: pd.DataFrame,
    observation: pd.DataFrame,
    feature_names: Sequence[str],
    max_background: int = 64,
) -> ExactShapleyExplanation:
    """Compute exact interventional Shapley values over all 2^M coalitions on log-odds.

    Satisfies exact efficiency: baseline_log_odds + sum(contributions) == predicted_log_odds.
    """
    names = tuple(feature_names)
    m = len(names)
    if m == 0 or m > 11:
        raise ValueError(f"Exact coalition Shapley supports 1..11 features, got {m}.")
    if len(background) == 0:
        raise ValueError("Background DataFrame must contain at least one row.")

    bg_df = background.loc[:, list(names)]
    if len(bg_df) > max_background:
        # Deterministic evenly spaced quantile/index subsample for exact reproducibility
        idx = np.linspace(0, len(bg_df) - 1, max_background, dtype=int)
        bg_arr = bg_df.iloc[idx].to_numpy(dtype=float)
    else:
        bg_arr = bg_df.to_numpy(dtype=float)

    obs_arr = observation.loc[:, list(names)].iloc[0].to_numpy(dtype=float)
    k_bg = bg_arr.shape[0]

    if m not in _COALITION_CACHE:
        _COALITION_CACHE[m] = _coalition_masks_and_weights(m)
    bits, without_idx, with_idx, weights = _COALITION_CACHE[m]
    n_coal = bits.shape[0]

    # Build tensor (n_coal, k_bg, m): select obs_arr[j] where bits[c, j] is True else bg_arr[b, j]
    synth = np.where(bits[:, None, :], obs_arr[None, None, :], bg_arr[None, :, :])
    flat_df = pd.DataFrame(synth.reshape(n_coal * k_bg, m), columns=list(names))

    probs = np.clip(model.predict_proba(flat_df)[:, 1], 1e-6, 1.0 - 1e-6)
    log_odds_matrix = logit(probs).reshape(n_coal, k_bg)

    # Interventional coalition value v(S) = E_bg[ log_odds(x_S, X_{~S}) ]
    v_s = log_odds_matrix.mean(axis=1)

    baseline_lo = float(v_s[0])  # S = empty set -> E_bg[f(X)]
    predicted_lo = float(v_s[n_coal - 1])  # S = full set -> f(x)

    diffs = v_s[with_idx] - v_s[without_idx]  # shape (m, 2^(m-1))
    phi = np.sum(weights * diffs, axis=1)  # shape (m,)

    reconstructed_prob = float(expit(baseline_lo + float(np.sum(phi))))
    predicted_prob = float(expit(predicted_lo))
    baseline_prob = float(expit(baseline_lo))

    return ExactShapleyExplanation(
        feature_names=names,
        baseline_log_odds=baseline_lo,
        baseline_probability=baseline_prob,
        predicted_probability=predicted_prob,
        reconstructed_probability=reconstructed_prob,
        contributions=phi,
        explained_values=obs_arr,
    )


def global_nonlinear_shapley_importance(
    model,
    background: pd.DataFrame,
    feature_names: Sequence[str],
    max_eval_rows: int = 120,
    max_background: int = 48,
) -> pd.DataFrame:
    """Compute global mean(|Shapley|) importance across training shots."""
    names = tuple(feature_names)
    bg_df = background.loc[:, list(names)].reset_index(drop=True)
    if len(bg_df) > max_eval_rows:
        eval_idx = np.linspace(0, len(bg_df) - 1, max_eval_rows, dtype=int)
        eval_df = bg_df.iloc[eval_idx].reset_index(drop=True)
    else:
        eval_df = bg_df

    phis = np.vstack(
        [
            explain_nonlinear_xg_shapley(
                model, bg_df, eval_df.iloc[[i]], names, max_background=max_background
            ).contributions
            for i in range(len(eval_df))
        ]
    )
    mean_abs = np.mean(np.abs(phis), axis=0)
    return (
        pd.DataFrame({"feature": list(names), "mean_abs_shap_log_odds": mean_abs})
        .sort_values("mean_abs_shap_log_odds", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
