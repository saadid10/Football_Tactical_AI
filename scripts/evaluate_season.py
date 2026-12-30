"""Evaluate the predeclared PL 2015/16 experiment; preserve the original demo.

    python -m scripts.evaluate_season

The primary model (logistic + sigmoid calibration) is specified before reading
the final test. No best variant is chosen using final-test metrics. Running a
completed unchanged experiment again reuses its verified artifacts.
"""

from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.model_selection import GroupKFold
import sklearn

from src.data_loader import ROOT, load_events
from src.features import extract_shots_features
from src.models_xg import FEATURE_COLUMNS
from src.models_xt import prepare_xt_actions, fit_xt
from src.season_corpus import CORPUS, REPORTS, sha256, verified_manifest, write_json
from src.season_evaluation import validate_partitions, clean_shots, new_baseline, fit_models, metrics, bootstrap_matches

MODEL_PATH = ROOT / "models/epl_2015_16_xg_sigmoid.joblib"


def main():
    manifest, matches = verified_manifest()
    split_path = REPORTS / "split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if sha256(split_path) != manifest["split_sha256"]:
        raise ValueError("Reserved split changed since import.")
    validate_partitions(split, [m["match_id"] for m in matches])
    report_path = REPORTS / "xg_evaluation.json"
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            previous["split_sha256"] == sha256(split_path)
            and previous["event_files_sha256"] == {mid: item["sha256"] for mid, item in manifest["files"].items()}
            and MODEL_PATH.exists()
            and previous["deployment_model"]["sha256"] == sha256(MODEL_PATH)
            and all(
                (REPORTS / name).is_file() and sha256(REPORTS / name) == digest
                for name, digest in previous.get("output_files_sha256", {}).items()
            )
            and set(previous.get("output_files_sha256", {}))
            == {"shots_features.csv", "train_cv_predictions.csv", "test_predictions.csv", "xt_model.json"}
        ):
            print("Existing completed experiment verified and reused; final test not rerun.", flush=True)
            return previous
        raise ValueError("Completed experiment changed. Do not silently overwrite final-test results.")
    experiment = {
        "primary_variant": "logistic_sigmoid",
        "base_algorithm": "StandardScaler (training rows only) + LogisticRegression(C=1, unweighted, lbfgs, seed=42)",
        "calibration": "sigmoid fitted on separate calibration matches using FrozenEstimator",
        "cv": "5-fold GroupKFold, training partition only, diagnostic, no hyperparameter search",
        "test_comparisons": ["logistic", "logistic_sigmoid", "constant_train_prevalence", "statsbomb_reference"],
        "test_policy": split["test_policy"],
        "features": FEATURE_COLUMNS,
        "sklearn_version": sklearn.__version__,
        "split_sha256": sha256(split_path),
        "source_commit": manifest["source"]["commit"],
    }
    experiment_path = REPORTS / "experiment.json"
    if experiment_path.exists():
        if json.loads(experiment_path.read_text(encoding="utf-8")) != experiment:
            raise ValueError("Predeclared experiment changed; refusing an implicit new experiment.")
    else:
        write_json(experiment_path, experiment)
    train_ids = set(split["train_match_ids"])
    extracted, xt_actions = [], []
    xt_columns = ["type.name", "start_cell", "end_cell", "successful_move", "goal"]
    for index, match in enumerate(sorted(matches, key=lambda m: m["match_id"]), 1):
        mid = int(match["match_id"])
        events = load_events(mid, CORPUS)
        shots = extract_shots_features(events)
        if not shots.empty:
            extracted.append(shots)
        if mid in train_ids:
            xt_actions.append(prepare_xt_actions(events)[xt_columns])
        if index % 25 == 0 or index == len(matches):
            print(f"Extracted shots {index}/{len(matches)} matches", flush=True)
    raw_shots = pd.concat(extracted, ignore_index=True)
    shots = clean_shots(raw_shots)
    partitions = {
        name: shots.loc[shots.match_id.isin(split[name + "_match_ids"])].reset_index(drop=True)
        for name in ["train", "calibration", "test"]
    }
    if any(set(frame.match_id) != set(split[name + "_match_ids"]) for name, frame in partitions.items()):
        raise ValueError("A partition includes a fixture without usable shots; inspect inventory before proceeding.")
    train, calibration, test = (partitions[name] for name in ["train", "calibration", "test"])
    features_export = shots.copy()
    role_by_match = {mid: name for name in partitions for mid in split[name + "_match_ids"]}
    features_export["partition"] = features_export.match_id.map(role_by_match)
    features_export.to_csv(REPORTS / "shots_features.csv", index=False)
    folds = []
    cv_probabilities = np.full(len(train), np.nan)
    for fold, (fit, held) in enumerate(
        GroupKFold(n_splits=5).split(train[FEATURE_COLUMNS], train.is_goal, groups=train.match_id), 1
    ):
        fitted = new_baseline().fit(train.iloc[fit][FEATURE_COLUMNS], train.iloc[fit].is_goal.astype(int))
        cv_probabilities[held] = fitted.predict_proba(train.iloc[held][FEATURE_COLUMNS])[:, 1]
        folds.append(
            {
                "fold": fold,
                "train_match_ids": sorted(int(v) for v in train.iloc[fit].match_id.unique()),
                "validation_match_ids": sorted(int(v) for v in train.iloc[held].match_id.unique()),
            }
        )
    cv_output = train[["id", "match_id", "is_goal"]].copy()
    cv_output["logistic"] = cv_probabilities
    cv_output.to_csv(REPORTS / "train_cv_predictions.csv", index=False)
    base, calibrated = fit_models(train, calibration)
    calibration_metrics = {
        "raw": metrics(calibration.is_goal, base.predict_proba(calibration[FEATURE_COLUMNS])[:, 1]),
        "note": "Sigmoid uses calibration labels; scores after calibration on these rows would be in-sample.",
    }
    predictions = test[["id", "match_id", "player.name", "team.name", "is_goal"]].copy()
    predictions["logistic"] = base.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    predictions["logistic_sigmoid"] = calibrated.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    predictions["constant_train_prevalence"] = float(train.is_goal.mean())
    predictions["statsbomb_reference"] = test["shot.statsbomb_xg"]
    scores = {name: metrics(test.is_goal, predictions[name]) for name in experiment["test_comparisons"][:3]}
    reference_mask = np.isfinite(predictions.statsbomb_reference.to_numpy(dtype=float))
    reference = {
        "available_shots": int(reference_mask.sum()),
        "total_test_shots": len(test),
        "caveat": "Provider estimates on the same shots; its training data are unknown. This is not an independent Understat benchmark.",
    }
    if reference_mask.any():
        reference["metrics"] = metrics(
            test.loc[reference_mask, "is_goal"], predictions.loc[reference_mask, "statsbomb_reference"]
        )
        reference["our_metrics_on_identical_rows"] = metrics(
            test.loc[reference_mask, "is_goal"], predictions.loc[reference_mask, "logistic_sigmoid"]
        )
    predictions.to_csv(REPORTS / "test_predictions.csv", index=False)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(calibrated, MODEL_PATH)
    hashes = {mid: item["sha256"] for mid, item in manifest["files"].items()}
    inventory = {
        "matches": len(matches),
        "events": manifest["totals"]["events"],
        "shots_extracted": len(raw_shots),
        "shots_evaluated": len(shots),
        "shots_dropped": len(raw_shots) - len(shots),
        "goals": int(shots.is_goal.sum()),
        "partitions": {
            name: {"matches": len(split[name + "_match_ids"]), "shots": len(frame), "goals": int(frame.is_goal.sum())}
            for name, frame in partitions.items()
        },
    }
    report = {
        "protocol": "chronological_80_20_calibrated",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "primary_variant": "logistic_sigmoid",
        "features": FEATURE_COLUMNS,
        "inventory": inventory,
        "metrics": scores,
        "provider_reference": reference,
        "train_cv": {"metrics": metrics(train.is_goal, cv_probabilities), "folds": folds},
        "calibration": calibration_metrics,
        "split": split,
        "split_sha256": sha256(split_path),
        "match_ids": [int(m["match_id"]) for m in matches],
        "event_files_sha256": hashes,
        "deployment_model": {
            "path": str(MODEL_PATH.relative_to(ROOT)),
            "sha256": sha256(MODEL_PATH),
            "fit_match_ids": split["train_match_ids"],
            "calibration_match_ids": split["calibration_match_ids"],
            "final_test_excluded": True,
        },
        "uncertainty": bootstrap_matches(predictions),
        "limitations": [
            "One historical league season; not proof of validity for all competitions or present-day football.",
            "Only four shot features; no 360, pressure density, shot-assist context or learned player effects.",
            "The fixed primary variant is reported even if calibration degrades final scores.",
            "Understat external benchmark and prospective coach/analyst review remain outstanding.",
        ],
    }
    # xT never sees reserved calibration/final-test actions during fitting.
    xt = fit_xt(pd.concat(xt_actions, ignore_index=True))
    xt.update(
        {
            "match_ids": report["match_ids"],
            "fit_match_ids": split["train_match_ids"],
            "event_files_sha256": hashes,
            "created_at_utc": report["created_at_utc"],
            "limitations": "Descriptive xT fitted only on the training partition. No independent predictive validity is claimed.",
        }
    )
    write_json(REPORTS / "xt_model.json", xt)
    report["output_files_sha256"] = {
        name: sha256(REPORTS / name)
        for name in ["shots_features.csv", "train_cv_predictions.csv", "test_predictions.csv", "xt_model.json"]
    }
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Alignement idéal")
    report["calibration_bins"] = {}
    for name, label in [("logistic", "Logistique brute"), ("logistic_sigmoid", "Logistique + sigmoid")]:
        observed, predicted = calibration_curve(test.is_goal, predictions[name], n_bins=8, strategy="quantile")
        report["calibration_bins"][name] = {
            "mean_predicted": predicted.tolist(),
            "fraction_positive": observed.tolist(),
        }
        ax.plot(predicted, observed, "o-", label=label)
    ax.set(
        xlabel="Probabilité moyenne prévue",
        ylabel="Fréquence de buts observée",
        title=f"Calibration sur le test réservé ({len(test)} tirs)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "xg_calibration.png", dpi=160)
    plt.close(fig)
    write_json(report_path, report)
    print(
        json.dumps(
            {
                "inventory": inventory,
                "final_test_metrics": scores,
                "provider_reference": reference,
                "uncertainty": report["uncertainty"],
            },
            indent=2,
        ),
        flush=True,
    )
    return report


if __name__ == "__main__":
    main()
