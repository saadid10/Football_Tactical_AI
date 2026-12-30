"""Train & benchmark Non-Linear Monotonic HistGradientBoosting xG models vs Linear Logistic.

Preserves all existing frozen logistic artifacts and SHA-256 chains untouched,
exporting companion non-linear monotonic models and reserved-test benchmark reports:
  - models/wc_2022_xg_360_gbdt.joblib
  - models/epl_2015_16_xg_gbdt.joblib
  - reports/wc_2022/xg_gbdt_benchmark.json
  - reports/epl_2015_16/xg_gbdt_benchmark.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import pandas as pd

from src.data_loader import ROOT
from src.features_360 import FEATURE_COLUMNS_360
from src.models_gbdt import (
    MONOTONIC_CST_360,
    MONOTONIC_CST_BASELINE,
    explain_nonlinear_xg_shapley,
    select_and_fit_monotonic_gbdt,
)
from src.models_xg import FEATURE_COLUMNS
from src.season_corpus import sha256, write_json
from src.season_evaluation import bootstrap_matches, metrics


def run_corpus_benchmark(
    corpus_name: str,
    features_csv: Path,
    logistic_eval_json: Path,
    out_model_path: Path,
    out_report_path: Path,
    uses_360: bool,
) -> dict:
    df = pd.read_csv(features_csv)
    train_df = df.loc[df["partition"].eq("train")].reset_index(drop=True)
    cal_df = df.loc[df["partition"].eq("calibration")].reset_index(drop=True)
    test_df = df.loc[df["partition"].eq("test")].reset_index(drop=True)

    feat_cols = list(FEATURE_COLUMNS_360 if uses_360 else FEATURE_COLUMNS)
    cst = list(MONOTONIC_CST_360 if uses_360 else MONOTONIC_CST_BASELINE)

    # Fit & select strictly on train partition via 5-fold GroupKFold
    gbdt_model, cv_info = select_and_fit_monotonic_gbdt(train_df, uses_360=uses_360, n_splits=5)

    # Evaluate on separate calibration & untouched final test partitions
    cal_probs = gbdt_model.predict_proba(cal_df[feat_cols])[:, 1]
    test_probs = gbdt_model.predict_proba(test_df[feat_cols])[:, 1]

    train_cv_metrics = metrics(train_df["is_goal"], cv_info["oof_predictions"])
    cal_metrics = metrics(cal_df["is_goal"], cal_probs)
    test_metrics = metrics(test_df["is_goal"], test_probs)

    pred_frame = test_df[["id", "match_id", "is_goal"]].copy()
    pred_frame["gbdt_monotone"] = test_probs
    boot = bootstrap_matches(pred_frame, column="gbdt_monotone")

    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(gbdt_model, out_model_path)

    log_eval = json.loads(logistic_eval_json.read_text(encoding="utf-8"))
    primary_log_key = log_eval.get("primary_variant", "logistic_sigmoid")
    log_test_metrics = log_eval["metrics"][primary_log_key]
    raw_log_key = "logistic_360" if uses_360 else "logistic"
    raw_log_metrics = log_eval["metrics"][raw_log_key]

    # Tactical counterfactual sanity audit (Penalty & Open-Goal Monotonicity)
    pen_row = pd.DataFrame(
        [
            {
                "distance_to_goal": 12.0,
                "shot_angle_deg": 36.87,
                "is_header": 0.0,
                "is_penalty": 1.0,
                "defenders_in_cone": 0.0,
                "nearest_defender_dist": 9.5,
                "opponents_within_3m": 0.0,
                "gk_in_cone": 1.0,
                "gk_dist_to_goal": 0.4,
            }
        ]
    )[feat_cols]
    open_play_gk_in = pd.DataFrame(
        [
            {
                "distance_to_goal": 12.0,
                "shot_angle_deg": 36.87,
                "is_header": 0.0,
                "is_penalty": 0.0,
                "defenders_in_cone": 1.0,
                "nearest_defender_dist": 2.4,
                "opponents_within_3m": 1.0,
                "gk_in_cone": 1.0,
                "gk_dist_to_goal": 2.2,
            }
        ]
    )[feat_cols]
    open_play_gk_out = open_play_gk_in.copy()
    if uses_360:
        open_play_gk_out["gk_in_cone"] = 0.0

    penalty_xg = float(gbdt_model.predict_proba(pen_row)[0, 1])
    xg_gk_in = float(gbdt_model.predict_proba(open_play_gk_in)[0, 1])
    xg_gk_out = float(gbdt_model.predict_proba(open_play_gk_out)[0, 1])

    shap_check = explain_nonlinear_xg_shapley(gbdt_model, train_df[feat_cols], open_play_gk_in, feat_cols)

    report = {
        "corpus": corpus_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "HistGradientBoostingClassifier (Non-Linear Monotonic Constraints + Native NaN Split)",
        "uses_360": uses_360,
        "features": feat_cols,
        "monotonic_constraints": dict(zip(feat_cols, cst)),
        "selected_hyperparameters": cv_info["selected_params"],
        "partitions": {
            "train_shots": int(len(train_df)),
            "calibration_shots": int(len(cal_df)),
            "test_shots": int(len(test_df)),
        },
        "metrics": {
            "train_5fold_groupkfold_cv": train_cv_metrics,
            "calibration_holdout": cal_metrics,
            "reserved_final_test_gbdt_monotone": test_metrics,
            "reserved_final_test_logistic_calibrated": log_test_metrics,
            "reserved_final_test_logistic_raw": raw_log_metrics,
            "statsbomb_provider_reference": log_eval.get("provider_reference", {}).get("metrics"),
        },
        "uncertainty_95pct_bootstrap": boot,
        "domain_monotonicity_audit": {
            "penalty_spot_xg": round(penalty_xg, 5),
            "shot_12m_with_gk_in_cone_xg": round(xg_gk_in, 5),
            "shot_12m_open_goal_gk_out_xg": round(xg_gk_out, 5),
            "gk_removal_increases_xg": bool(xg_gk_out >= xg_gk_in),
            "exact_shapley_reconstruction_error": abs(
                shap_check.predicted_probability - shap_check.reconstructed_probability
            ),
        },
        "artifacts": {
            "model_path": str(out_model_path.relative_to(ROOT)),
            "model_sha256": sha256(out_model_path),
            "features_csv_sha256": sha256(features_csv),
        },
    }
    write_json(out_report_path, report)
    return report


def main() -> None:
    wc_rep = run_corpus_benchmark(
        corpus_name="wc_2022_360",
        features_csv=ROOT / "reports/wc_2022/shots_features_360.csv",
        logistic_eval_json=ROOT / "reports/wc_2022/xg_evaluation.json",
        out_model_path=ROOT / "models/wc_2022_xg_360_gbdt.joblib",
        out_report_path=ROOT / "reports/wc_2022/xg_gbdt_benchmark.json",
        uses_360=True,
    )
    epl_rep = run_corpus_benchmark(
        corpus_name="epl_2015_16",
        features_csv=ROOT / "reports/epl_2015_16/shots_features.csv",
        logistic_eval_json=ROOT / "reports/epl_2015_16/xg_evaluation.json",
        out_model_path=ROOT / "models/epl_2015_16_xg_gbdt.joblib",
        out_report_path=ROOT / "reports/epl_2015_16/xg_gbdt_benchmark.json",
        uses_360=False,
    )
    print("=== WC 2022 + 360 GBDT MONOTONE ===")
    print(json.dumps(wc_rep["metrics"], indent=2))
    print("Audit:", wc_rep["domain_monotonicity_audit"])
    print("=== EPL 2015/16 GBDT MONOTONE ===")
    print(json.dumps(epl_rep["metrics"], indent=2))
    print("Audit:", epl_rep["domain_monotonicity_audit"])


if __name__ == "__main__":
    main()
