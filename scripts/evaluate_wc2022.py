"""Evaluate predeclared World Cup 2022 xG models (without vs with StatsBomb 360) and xT.

    python -m scripts.evaluate_wc2022

Strict chronological match isolation:
- 40 train matches: feature imputation, scaling, logistic weights, 5-fold GroupKFold CV, xT
- 11 calibration matches: FrozenEstimator sigmoid calibration
- 13 chronological test matches: untouched during fitting/calibration/selection
"""

from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.model_selection import GroupKFold

from src.data_loader import ROOT, load_events
from src.features import extract_shots_features
from src.features_360 import FEATURE_COLUMNS_360, THREE_SIXTY_FEATURES, extract_360_shot_context
from src.models_xg import FEATURE_COLUMNS
from src.models_xt import fit_xt, prepare_xt_actions
from src.season_corpus import chronological_partitions, sha256, write_json
from src.season_evaluation import (
    bootstrap_matches,
    clean_shots,
    fit_models,
    metrics,
    new_baseline,
    new_baseline_360,
    validate_partitions,
)

CORPUS = ROOT / "data/corpora/wc_2022"
REPORTS = ROOT / "reports/wc_2022"
MODEL_360_PATH = ROOT / "models/wc_2022_xg_360_sigmoid.joblib"
MODEL_BASE_PATH = ROOT / "models/wc_2022_xg_baseline_sigmoid.joblib"


def verified_wc2022_manifest(check_hashes=True):
    manifest = json.loads((REPORTS / "corpus_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest["match_count"] != 64:
        raise ValueError("Le corpus Mondial 2022 n'est pas complet.")
    cat_path = CORPUS / "matches/43/106.json"
    matches = json.loads(cat_path.read_text(encoding="utf-8"))
    if sha256(cat_path) != manifest["catalogue_sha256"]:
        raise ValueError("Empreinte du catalogue Mondial 2022 modifiee.")
    expected = {str(m["match_id"]) for m in matches}
    if expected != set(manifest["files"]) or len(expected) != 64:
        raise ValueError("Manifest Mondial 2022 incomplet.")
    if check_hashes:
        for mid, details in manifest["files"].items():
            if sha256(CORPUS / f"events/{mid}.json") != details["events_sha256"]:
                raise ValueError(f"Fichier events modifie : {mid}")
            if details.get("has_360"):
                if sha256(CORPUS / f"three-sixty/{mid}.json") != details["three_sixty_sha256"]:
                    raise ValueError(f"Fichier 360 modifie : {mid}")
    return manifest, matches


def main():
    manifest, matches = verified_wc2022_manifest()
    split_path = REPORTS / "split.json"
    expected_split = chronological_partitions(matches)
    expected_split.update(
        {
            "created_before_event_evaluation": True,
            "source_commit": manifest["source"]["commit"],
            "catalogue_sha256": manifest["catalogue_sha256"],
        }
    )
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        if split != expected_split:
            raise ValueError("Le split Mondial 2022 existant ne correspond pas au catalogue.")
    else:
        split = expected_split
        write_json(split_path, split)
    validate_partitions(split, [m["match_id"] for m in matches])

    report_path = REPORTS / "xg_evaluation.json"
    ev_hashes = {mid: item["events_sha256"] for mid, item in manifest["files"].items()}
    ts_hashes = {mid: item.get("three_sixty_sha256") for mid, item in manifest["files"].items()}
    required_outputs = {
        "shots_features_360.csv",
        "train_cv_predictions.csv",
        "test_predictions.csv",
        "xt_model.json",
    }
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            previous.get("split_sha256") == sha256(split_path)
            and previous.get("event_files_sha256") == ev_hashes
            and previous.get("three_sixty_files_sha256") == ts_hashes
            and MODEL_360_PATH.exists()
            and previous.get("deployment_model", {}).get("sha256") == sha256(MODEL_360_PATH)
            and MODEL_BASE_PATH.exists()
            and previous.get("baseline_model", {}).get("sha256") == sha256(MODEL_BASE_PATH)
            and set(previous.get("output_files_sha256", {})) == required_outputs
            and all(
                (REPORTS / n).is_file() and sha256(REPORTS / n) == d for n, d in previous["output_files_sha256"].items()
            )
        ):
            print("Existing WC 2022 360 experiment verified and reused; test not rerun.", flush=True)
            return previous
        raise ValueError("Completed WC 2022 experiment changed. Refusing silent overwrite.")

    experiment = {
        "primary_variant": "logistic_360_sigmoid",
        "baseline_variant": "logistic_sigmoid",
        "base_algorithm_without_360": "StandardScaler(train) + LogisticRegression(C=1, unweighted, lbfgs, seed=42)",
        "base_algorithm_with_360": "SimpleImputer(median, train) + StandardScaler(train) + LogisticRegression(C=1, unweighted, lbfgs, seed=42)",
        "calibration": "sigmoid fitted on 11 separate calibration matches using FrozenEstimator",
        "cv": "5-fold GroupKFold on the 40 training matches only, diagnostic, no hyperparameter search",
        "test_comparisons": [
            "logistic",
            "logistic_sigmoid",
            "logistic_360",
            "logistic_360_sigmoid",
            "constant_train_prevalence",
            "statsbomb_reference",
        ],
        "test_policy": split["test_policy"],
        "features_baseline": FEATURE_COLUMNS,
        "features_360": FEATURE_COLUMNS_360,
        "added_360_features": THREE_SIXTY_FEATURES,
        "sklearn_version": sklearn.__version__,
        "split_sha256": sha256(split_path),
        "source_commit": manifest["source"]["commit"],
    }
    experiment_path = REPORTS / "experiment.json"
    if experiment_path.exists():
        if json.loads(experiment_path.read_text(encoding="utf-8")) != experiment:
            raise ValueError("Predeclared WC 2022 experiment changed.")
    else:
        write_json(experiment_path, experiment)

    train_ids = set(split["train_match_ids"])
    extracted, xt_actions = [], []
    xt_columns = ["type.name", "start_cell", "end_cell", "successful_move", "goal"]
    for idx, match in enumerate(sorted(matches, key=lambda m: m["match_id"]), 1):
        mid = int(match["match_id"])
        events = load_events(mid, CORPUS)
        shots = extract_shots_features(events)
        if not shots.empty:
            shots = extract_360_shot_context(shots, CORPUS)
            extracted.append(shots)
        if mid in train_ids:
            xt_actions.append(prepare_xt_actions(events)[xt_columns])
        if idx % 16 == 0 or idx == len(matches):
            print(f"Extracted WC 2022 shots + 360: {idx}/{len(matches)} matches", flush=True)

    raw_shots = pd.concat(extracted, ignore_index=True)
    shots = clean_shots(raw_shots)
    partitions = {
        name: shots.loc[shots.match_id.isin(split[name + "_match_ids"])].reset_index(drop=True)
        for name in ["train", "calibration", "test"]
    }
    if any(set(df.match_id) != set(split[name + "_match_ids"]) for name, df in partitions.items()):
        raise ValueError("Every WC 2022 match must provide usable shots.")
    train, calibration, test = partitions["train"], partitions["calibration"], partitions["test"]

    role_by_match = {mid: name for name in partitions for mid in split[name + "_match_ids"]}
    features_export = shots.copy()
    features_export["partition"] = features_export.match_id.map(role_by_match)
    features_export.to_csv(REPORTS / "shots_features_360.csv", index=False)

    # 5-fold GroupKFold on training matches only
    folds = []
    cv_base = np.full(len(train), np.nan)
    cv_360 = np.full(len(train), np.nan)
    for fold, (fit_idx, held_idx) in enumerate(
        GroupKFold(n_splits=5).split(train[FEATURE_COLUMNS_360], train.is_goal, groups=train.match_id), 1
    ):
        m_base = new_baseline().fit(train.iloc[fit_idx][FEATURE_COLUMNS], train.iloc[fit_idx].is_goal.astype(int))
        m_360 = new_baseline_360().fit(
            train.iloc[fit_idx][FEATURE_COLUMNS_360], train.iloc[fit_idx].is_goal.astype(int)
        )
        cv_base[held_idx] = m_base.predict_proba(train.iloc[held_idx][FEATURE_COLUMNS])[:, 1]
        cv_360[held_idx] = m_360.predict_proba(train.iloc[held_idx][FEATURE_COLUMNS_360])[:, 1]
        folds.append(
            {
                "fold": fold,
                "train_match_ids": sorted(int(v) for v in train.iloc[fit_idx].match_id.unique()),
                "validation_match_ids": sorted(int(v) for v in train.iloc[held_idx].match_id.unique()),
            }
        )

    cv_df = train[["id", "match_id", "is_goal"]].copy()
    cv_df["logistic"] = cv_base
    cv_df["logistic_360"] = cv_360
    cv_df.to_csv(REPORTS / "train_cv_predictions.csv", index=False)

    base_raw, base_cal = fit_models(train, calibration, FEATURE_COLUMNS, new_baseline)
    m360_raw, m360_cal = fit_models(train, calibration, FEATURE_COLUMNS_360, new_baseline_360)

    calibration_metrics = {
        "logistic_raw_on_cal": metrics(calibration.is_goal, base_raw.predict_proba(calibration[FEATURE_COLUMNS])[:, 1]),
        "logistic_360_raw_on_cal": metrics(
            calibration.is_goal, m360_raw.predict_proba(calibration[FEATURE_COLUMNS_360])[:, 1]
        ),
        "note": "Sigmoid calibration uses calibration labels; post-calibration scores on calibration rows would be in-sample.",
    }

    predictions = test[["id", "match_id", "player.name", "team.name", "is_goal", "has_360"]].copy()
    predictions["logistic"] = base_raw.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    predictions["logistic_sigmoid"] = base_cal.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    predictions["logistic_360"] = m360_raw.predict_proba(test[FEATURE_COLUMNS_360])[:, 1]
    predictions["logistic_360_sigmoid"] = m360_cal.predict_proba(test[FEATURE_COLUMNS_360])[:, 1]
    predictions["constant_train_prevalence"] = float(train.is_goal.mean())
    predictions["statsbomb_reference"] = test["shot.statsbomb_xg"]

    scores = {name: metrics(test.is_goal, predictions[name]) for name in experiment["test_comparisons"][:5]}

    ref_mask = np.isfinite(predictions.statsbomb_reference.to_numpy(dtype=float))
    reference = {
        "available_shots": int(ref_mask.sum()),
        "total_test_shots": len(test),
        "caveat": "Provider estimates on the same shots; its training data are unknown.",
    }
    if ref_mask.any():
        reference["metrics"] = metrics(test.loc[ref_mask, "is_goal"], predictions.loc[ref_mask, "statsbomb_reference"])
        reference["our_360_on_identical_rows"] = metrics(
            test.loc[ref_mask, "is_goal"], predictions.loc[ref_mask, "logistic_360_sigmoid"]
        )
        reference["our_baseline_on_identical_rows"] = metrics(
            test.loc[ref_mask, "is_goal"], predictions.loc[ref_mask, "logistic_sigmoid"]
        )

    predictions.to_csv(REPORTS / "test_predictions.csv", index=False)
    MODEL_360_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(m360_cal, MODEL_360_PATH)
    joblib.dump(base_cal, MODEL_BASE_PATH)

    # Extract standardized coefficients fitted strictly on training partition
    lr_360 = m360_raw.named_steps["logisticregression"]
    coef_360 = {feat: float(w) for feat, w in zip(FEATURE_COLUMNS_360, lr_360.coef_[0])}

    inventory = {
        "matches": len(matches),
        "matches_with_360": int(manifest["totals"]["matches_with_360"]),
        "frames_360": int(manifest["totals"]["frames_360"]),
        "events": int(manifest["totals"]["events"]),
        "shots_extracted": len(raw_shots),
        "shots_evaluated": len(shots),
        "shots_dropped": len(raw_shots) - len(shots),
        "shots_with_360": int(shots["has_360"].sum()),
        "shots_missing_360": int((1 - shots["has_360"]).sum()),
        "goals": int(shots.is_goal.sum()),
        "partitions": {
            name: {
                "matches": len(split[name + "_match_ids"]),
                "shots": len(frame),
                "shots_with_360": int(frame["has_360"].sum()),
                "goals": int(frame.is_goal.sum()),
            }
            for name, frame in partitions.items()
        },
    }

    report = {
        "protocol": "chronological_wc2022_80_20_calibrated_with_360",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "primary_variant": "logistic_360_sigmoid",
        "features": FEATURE_COLUMNS_360,
        "features_baseline": FEATURE_COLUMNS,
        "inventory": inventory,
        "metrics": scores,
        "provider_reference": reference,
        "train_cv": {
            "metrics_without_360": metrics(train.is_goal, cv_base),
            "metrics_with_360": metrics(train.is_goal, cv_360),
            "folds": folds,
        },
        "calibration": calibration_metrics,
        "standardized_coefficients_train": coef_360,
        "split": split,
        "split_sha256": sha256(split_path),
        "match_ids": [int(m["match_id"]) for m in matches],
        "event_files_sha256": ev_hashes,
        "three_sixty_files_sha256": ts_hashes,
        "deployment_model": {
            "path": str(MODEL_360_PATH.relative_to(ROOT)),
            "sha256": sha256(MODEL_360_PATH),
            "fit_match_ids": split["train_match_ids"],
            "calibration_match_ids": split["calibration_match_ids"],
            "final_test_excluded": True,
        },
        "baseline_model": {
            "path": str(MODEL_BASE_PATH.relative_to(ROOT)),
            "sha256": sha256(MODEL_BASE_PATH),
            "fit_match_ids": split["train_match_ids"],
            "calibration_match_ids": split["calibration_match_ids"],
            "final_test_excluded": True,
        },
        "uncertainty": bootstrap_matches(predictions, column="logistic_360_sigmoid"),
        "uncertainty_without_360": bootstrap_matches(predictions, column="logistic_sigmoid"),
        "limitations": [
            "64 matches across one tournament (40 train / 11 calibration / 13 knockout-heavy chronological test).",
            "41 shots without matching three-sixty frame and frames missing the goalkeeper rely on training-median imputation.",
            "Static 360 snapshot features do not capture player velocities or ball speed.",
            "All predeclared variants are reported without selecting a winner from test scores.",
        ],
    }

    xt = fit_xt(pd.concat(xt_actions, ignore_index=True))
    xt.update(
        {
            "match_ids": report["match_ids"],
            "fit_match_ids": split["train_match_ids"],
            "event_files_sha256": ev_hashes,
            "created_at_utc": report["created_at_utc"],
            "limitations": "Descriptive xT fitted on the 40 World Cup training matches only.",
        }
    )
    write_json(REPORTS / "xt_model.json", xt)

    report["output_files_sha256"] = {
        name: sha256(REPORTS / name)
        for name in ["shots_features_360.csv", "train_cv_predictions.csv", "test_predictions.csv", "xt_model.json"]
    }

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Alignement idéal")
    report["calibration_bins"] = {}
    for name, label in [("logistic_sigmoid", "Sans 360 + sigmoid"), ("logistic_360_sigmoid", "Avec 360 + sigmoid")]:
        observed, predicted = calibration_curve(test.is_goal, predictions[name], n_bins=6, strategy="quantile")
        report["calibration_bins"][name] = {
            "mean_predicted": predicted.tolist(),
            "fraction_positive": observed.tolist(),
        }
        ax.plot(predicted, observed, "o-", label=label)
    ax.set(
        xlabel="Probabilité moyenne prévue",
        ylabel="Fréquence de buts observée",
        title=f"Mondial 2022 — Sans 360 vs Avec 360 ({len(test)} tirs test)",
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
                "train_cv": {
                    "without_360": report["train_cv"]["metrics_without_360"],
                    "with_360": report["train_cv"]["metrics_with_360"],
                },
                "final_test_metrics": scores,
                "standardized_coefficients_train": coef_360,
            },
            indent=2,
        ),
        flush=True,
    )
    return report


if __name__ == "__main__":
    main()
