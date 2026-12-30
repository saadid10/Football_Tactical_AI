"""Evaluate frozen four-feature xG models on the other competition's held-out test.

This is a transfer diagnostic, not a model-selection or Understat benchmark.
No target-competition labels are used for fitting or calibration.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.models_xg import FEATURE_COLUMNS
from src.season_evaluation import bootstrap_matches, metrics

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

CORPORA = {
    "wc_2022": {
        "report_dir": REPORTS / "wc_2022",
        "csv_name": "shots_features_360.csv",
        "model_path": MODELS / "wc_2022_xg_baseline_sigmoid.joblib",
        "model_key": "baseline_model",
        "display": "Mondial 2022",
    },
    "epl_2015_16": {
        "report_dir": REPORTS / "epl_2015_16",
        "csv_name": "shots_features.csv",
        "model_path": MODELS / "epl_2015_16_xg_sigmoid.joblib",
        "model_key": "deployment_model",
        "display": "Premier League 2015/16",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_verified_corpus(key: str):
    config = CORPORA[key]
    directory = config["report_dir"]
    evaluation_path = directory / "xg_evaluation.json"
    split_path = directory / "split.json"
    csv_path = directory / config["csv_name"]
    native_predictions_path = directory / "test_predictions.csv"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))

    expected_split_hash = evaluation["experiment"]["split_sha256"]
    if sha256(split_path) != expected_split_hash:
        raise ValueError(f"Split checksum mismatch for {key}.")
    expected_csv_hash = evaluation["output_files_sha256"][config["csv_name"]]
    if sha256(csv_path) != expected_csv_hash:
        raise ValueError(f"Feature CSV checksum mismatch for {key}.")
    expected_predictions_hash = evaluation["output_files_sha256"]["test_predictions.csv"]
    if sha256(native_predictions_path) != expected_predictions_hash:
        raise ValueError(f"Native test-predictions checksum mismatch for {key}.")

    model_spec = evaluation[config["model_key"]]
    model_path = config["model_path"]
    if sha256(model_path) != model_spec["sha256"]:
        raise ValueError(f"Model checksum mismatch for {key}.")
    if not model_spec.get("final_test_excluded"):
        raise ValueError(f"Source model for {key} was not marked as test-excluded.")
    if set(model_spec["fit_match_ids"]) != set(split["train_match_ids"]):
        raise ValueError(f"Source model training matches do not match the declared split for {key}.")
    if set(model_spec["calibration_match_ids"]) != set(split["calibration_match_ids"]):
        raise ValueError(f"Source model calibration matches do not match the declared split for {key}.")

    frame = pd.read_csv(csv_path)
    required = set(FEATURE_COLUMNS + ["id", "x", "y", "is_goal", "match_id", "partition", "shot.statsbomb_xg"])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing cross-competition fields in {key}: {sorted(missing)}")
    for part in ("train", "calibration", "test"):
        ids = set(int(v) for v in split[f"{part}_match_ids"])
        part_rows = frame.loc[frame["partition"].eq(part)]
        if set(part_rows["match_id"].dropna().astype(int)) != ids:
            raise ValueError(f"{key} {part} rows do not match the declared match split.")

    model = joblib.load(model_path)
    model_features = tuple(getattr(model, "feature_names_in_", ()))
    if model_features != tuple(FEATURE_COLUMNS):
        raise ValueError(f"The source model for {key} does not use the common four xG features.")

    # Guard inference across scikit-learn versions: reproduce the source model's
    # already-recorded native test predictions before using it on a new league.
    native_test = frame.loc[frame["partition"].eq("test")].copy()
    saved_predictions = pd.read_csv(native_predictions_path)
    native_ids = native_test["id"].astype(str)
    saved_ids = saved_predictions["id"].astype(str)
    if native_ids.duplicated().any() or saved_ids.duplicated().any():
        raise ValueError(f"Shot IDs are not unique in the native test artifacts for {key}.")
    if set(native_ids) != set(saved_ids):
        raise ValueError(f"Native test shot IDs do not match saved predictions for {key}.")
    saved_by_id = saved_predictions.set_index(saved_ids)
    expected_native = saved_by_id.loc[native_ids, "logistic_sigmoid"].to_numpy(dtype=float)
    actual_native = model.predict_proba(native_test[FEATURE_COLUMNS])[:, 1]
    max_native_prediction_delta = float(np.max(np.abs(actual_native - expected_native)))
    if not np.allclose(actual_native, expected_native, rtol=0.0, atol=1e-12):
        raise ValueError(
            f"Loaded {key} model does not reproduce its original native-test predictions "
            f"(max absolute difference {max_native_prediction_delta:.3g})."
        )
    native_inference_parity = {
        "verified": True,
        "n_shots": int(len(native_test)),
        "max_absolute_probability_difference": max_native_prediction_delta,
        "tolerance": 1e-12,
        "saved_predictions_sha256": expected_predictions_hash,
    }

    input_hashes = {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
        for path in (evaluation_path, split_path, csv_path, native_predictions_path, model_path)
    }
    return evaluation, split, frame, model, input_hashes, native_inference_parity


def _score_variant(frame: pd.DataFrame, probabilities, column: str, iterations: int = 1000):
    scored = pd.DataFrame(
        {
            "match_id": frame["match_id"].astype(int).to_numpy(),
            "is_goal": frame["is_goal"].astype(int).to_numpy(),
            column: np.asarray(probabilities, dtype=float),
        }
    )
    return {
        "metrics": metrics(scored["is_goal"], scored[column]),
        "whole_match_bootstrap_95pct": bootstrap_matches(scored, column=column, iterations=iterations),
        "n_shots": int(len(scored)),
        "n_matches": int(scored["match_id"].nunique()),
    }


def _transfer(source_key: str, target_key: str, source_assets, target_assets, iterations: int):
    source_eval, source_split, source_frame, model, source_hashes, source_parity = source_assets
    target_eval, target_split, target_frame, _, target_hashes, target_parity = target_assets
    source_test_ids = set(int(v) for v in source_split["test_match_ids"])
    target_test_ids = set(int(v) for v in target_split["test_match_ids"])
    source_fit_cal_ids = set(int(v) for part in ("train", "calibration") for v in source_split[f"{part}_match_ids"])
    if source_fit_cal_ids & target_test_ids:
        raise ValueError("Target test matches overlap source training or calibration matches.")
    if source_test_ids & target_test_ids:
        raise ValueError("The two final test partitions contain overlapping match IDs.")

    target = target_frame.loc[target_frame["partition"].eq("test")].copy()
    numeric = target[FEATURE_COLUMNS + ["x", "y", "is_goal", "shot.statsbomb_xg"]].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(numeric[FEATURE_COLUMNS + ["x", "y", "is_goal"]].to_numpy(dtype=float)).all(axis=1)
    valid &= numeric["x"].between(0, 120).to_numpy() & numeric["y"].between(0, 80).to_numpy()
    valid &= numeric["is_goal"].isin([0, 1]).to_numpy()
    target = target.loc[valid].copy()
    target[FEATURE_COLUMNS] = numeric.loc[valid, FEATURE_COLUMNS].astype(float)
    target["is_goal"] = numeric.loc[valid, "is_goal"].astype(int)
    target["shot.statsbomb_xg"] = numeric.loc[valid, "shot.statsbomb_xg"].astype(float)
    if set(target["match_id"].astype(int)) != target_test_ids:
        raise ValueError(f"Clean target test rows do not cover every held-out match in {target_key}.")
    if target["is_goal"].nunique() != 2:
        raise ValueError(f"Target test set for {target_key} must contain both shot outcomes.")

    source_train = source_frame.loc[source_frame["partition"].eq("train")]
    source_prevalence = float(source_train["is_goal"].mean())
    transferred_probability = model.predict_proba(target[FEATURE_COLUMNS])[:, 1]
    results = {
        "transferred_source_model": _score_variant(target, transferred_probability, "probability", iterations),
        "source_train_prevalence_constant": _score_variant(
            target, np.full(len(target), source_prevalence), "probability", iterations
        ),
    }

    provider_valid = target["shot.statsbomb_xg"].notna().to_numpy()
    if provider_valid.any():
        provider_rows = target.loc[provider_valid]
        results["statsbomb_provider_reference_same_rows"] = _score_variant(
            provider_rows,
            provider_rows["shot.statsbomb_xg"].to_numpy(dtype=float),
            "probability",
            iterations,
        )
    else:
        results["statsbomb_provider_reference_same_rows"] = None

    source_variant = "logistic_sigmoid"
    native_source_test = source_eval.get("metrics", {}).get(source_variant)
    return {
        "source_competition": CORPORA[source_key]["display"],
        "target_competition": CORPORA[target_key]["display"],
        "source_model_training_scikit_learn_version": source_eval["experiment"]["sklearn_version"],
        "target_model_training_scikit_learn_version": target_eval["experiment"]["sklearn_version"],
        "source_training_matches": len(source_split["train_match_ids"]),
        "source_calibration_matches": len(source_split["calibration_match_ids"]),
        "target_heldout_test_matches": len(target_test_ids),
        "target_clean_test_shots": int(len(target)),
        "target_test_goals": int(target["is_goal"].sum()),
        "target_shots_excluded_for_invalid_geometry_or_label": int(
            len(target_frame.loc[target_frame["partition"].eq("test")]) - len(target)
        ),
        "source_model_native_test_metrics_reference": native_source_test,
        "source_train_goal_prevalence": source_prevalence,
        "variants": results,
        "data_integrity": {
            "source_training_and_calibration_match_ids_disjoint_from_target_test": True,
            "source_and_target_test_match_ids_disjoint": True,
            "target_final_test_used_for_no_fit_calibration_or_model_selection": True,
        },
        "source_model_native_inference_parity": source_parity,
        "target_model_native_inference_parity": target_parity,
        "input_sha256": {**source_hashes, **target_hashes},
    }


def _format_metric(result, key: str) -> str:
    value = result["metrics"].get(key)
    if value is None:
        return "N/D"
    interval = result["whole_match_bootstrap_95pct"]["intervals"].get(key)
    if interval:
        return f"{value:.4f} [{interval['lower']:.4f}, {interval['upper']:.4f}]"
    return f"{value:.4f}"


def main():
    wc_assets = _load_verified_corpus("wc_2022")
    epl_assets = _load_verified_corpus("epl_2015_16")
    iterations = 1000
    transfers = [
        _transfer("epl_2015_16", "wc_2022", epl_assets, wc_assets, iterations),
        _transfer("wc_2022", "epl_2015_16", wc_assets, epl_assets, iterations),
    ]
    all_input_hashes = {}
    for transfer in transfers:
        all_input_hashes.update(transfer["input_sha256"])
    report = {
        "status": "exploratory_cross_competition_transfer",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": (
            "Apply each frozen four-feature sigmoid-logistic model to the other competition's pre-reserved final test. "
            "Do not refit, recalibrate, tune, or select on target-competition data."
        ),
        "features": FEATURE_COLUMNS,
        "input_sha256": all_input_hashes,
        "runtime_versions": {
            "python": __import__("sys").version.split()[0],
            "scikit_learn": sklearn.__version__,
        },
        "bootstrap": "1,000 whole-match bootstrap draws; seed 42; percentile 95% intervals",
        "limitations": [
            "Only one season of each of two competitions is tested; this is a transfer diagnostic, not universal external validation.",
            "StatsBomb xG is a provider reference on the same test shots, not an independent Understat benchmark; provider training data are unknown.",
            "The source model is calibrated in its own competition and is intentionally not recalibrated in the target competition.",
            "Results must not be used to tune or select a model on these target test sets.",
        ],
        "transfers": transfers,
    }

    output_dir = REPORTS / "cross_competition"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "xg_transfer_evaluation.json"
    md_path = output_dir / "xg_transfer_evaluation.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    lines = [
        "# Cross-competition xG transfer check",
        "",
        "Exploratory transfer of frozen four-feature models to the other competition's held-out final test.",
        "No target test data were used for fitting, calibration, tuning, or selection.",
        "Whole-match bootstrap 95% intervals use 1,000 draws (seed 42).",
        f"Runtime scikit-learn version: {sklearn.__version__}; both frozen models reproduced their saved native-test predictions within 1e-12 before transfer.",
        "",
        "| Source model | Target held-out test | Variant | Shots / matches | ROC-AUC | Brier | Log-Loss |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for transfer in transfers:
        for variant_key, label in [
            ("transferred_source_model", "Transferred model"),
            ("source_train_prevalence_constant", "Source train-rate constant"),
            ("statsbomb_provider_reference_same_rows", "StatsBomb provider xG"),
        ]:
            value = transfer["variants"].get(variant_key)
            if value is None:
                continue
            lines.append(
                f"| {transfer['source_competition']} | {transfer['target_competition']} test "
                f"({transfer['target_heldout_test_matches']} matches) | {label} | "
                f"{value['n_shots']} / {value['n_matches']} | "
                f"{_format_metric(value, 'roc_auc')} | {_format_metric(value, 'brier_score')} | "
                f"{_format_metric(value, 'log_loss')} |"
            )
    lines.extend(
        [
            "",
            "## Reading this result",
            "",
            "The transferred model is evaluated without adapting it to the target competition. The source-train prevalence is a simple probability baseline. StatsBomb xG is provided only as a same-shot provider reference; it is not an independent benchmark because its training data are unknown.",
            "",
            "These two seasons provide an initial transfer check, not proof that xG generalizes to all leagues, seasons, or providers. Do not use the target-test scores to select or tune the model.",
            "Understat was not used in this report.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "report": str(json_path.relative_to(ROOT)),
                "markdown": str(md_path.relative_to(ROOT)),
                "transfers": [
                    {
                        "source": item["source_competition"],
                        "target": item["target_competition"],
                        "matches": item["target_heldout_test_matches"],
                        "shots": item["target_clean_test_shots"],
                        "transferred_metrics": item["variants"]["transferred_source_model"]["metrics"],
                        "provider_metrics": item["variants"]["statsbomb_provider_reference_same_rows"]["metrics"],
                    }
                    for item in transfers
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
