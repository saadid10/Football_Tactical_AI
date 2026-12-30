"""Independently reproduce the season inventory, predictions and reserved metrics."""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

from src.data_loader import ROOT
from src.artifacts import resolve_report_path
from src.models_xg import FEATURE_COLUMNS
from src.season_corpus import CORPUS, REPORTS, verified_manifest, sha256, chronological_partitions, write_json
from src.season_evaluation import validate_partitions


def main():
    manifest, matches = verified_manifest()
    report = json.loads((REPORTS / "xg_evaluation.json").read_text(encoding="utf-8"))
    split = json.loads((REPORTS / "split.json").read_text(encoding="utf-8"))
    validate_partitions(split, [m["match_id"] for m in matches])
    expected_split = chronological_partitions(matches)
    for key in ["train_match_ids", "calibration_match_ids", "test_match_ids"]:
        assert split[key] == expected_split[key], f"Chronological split changed: {key}"
    assert sha256(REPORTS / "split.json") == manifest["split_sha256"] == report["split_sha256"]
    assert report["event_files_sha256"] == {mid: item["sha256"] for mid, item in manifest["files"].items()}
    for name, digest in report["output_files_sha256"].items():
        assert sha256(REPORTS / name) == digest, f"Changed output: {name}"
    model_path = resolve_report_path(ROOT, report["deployment_model"]["path"])
    assert sha256(model_path) == report["deployment_model"]["sha256"]
    features = pd.read_csv(REPORTS / "shots_features.csv")
    predictions = pd.read_csv(REPORTS / "test_predictions.csv")
    assert features.id.is_unique and predictions.id.is_unique
    assert set(features.match_id) == {m["match_id"] for m in matches}
    for role in ["train", "calibration", "test"]:
        actual = features.loc[features.partition.eq(role)]
        assert set(actual.match_id) == set(split[role + "_match_ids"])
        assert len(actual) == report["inventory"]["partitions"][role]["shots"]
    assert set(predictions.match_id) == set(split["test_match_ids"])
    assert set(predictions.id) == set(features.loc[features.partition.eq("test"), "id"])
    cv = pd.read_csv(REPORTS / "train_cv_predictions.csv")
    assert cv.id.is_unique and set(cv.id) == set(features.loc[features.partition.eq("train"), "id"])
    assert np.isfinite(cv.logistic).all()
    validation_ids = []
    for fold in report["train_cv"]["folds"]:
        fit, held = set(fold["train_match_ids"]), set(fold["validation_match_ids"])
        assert not fit & held and fit | held == set(split["train_match_ids"])
        validation_ids += fold["validation_match_ids"]
    assert len(validation_ids) == len(set(validation_ids)) == len(split["train_match_ids"])
    model = joblib.load(model_path)
    held_features = predictions[["id"]].merge(features, on="id", validate="one_to_one")
    np.testing.assert_array_equal(held_features.is_goal, predictions.is_goal)
    np.testing.assert_allclose(
        model.predict_proba(held_features[FEATURE_COLUMNS])[:, 1], predictions.logistic_sigmoid, atol=1e-12, rtol=1e-12
    )
    train_features = features.loc[features.partition.eq("train")]
    base = model.calibrated_classifiers_[0].estimator.estimator
    assert base[0].n_samples_seen_ == len(train_features)
    np.testing.assert_allclose(base[0].mean_, train_features[FEATURE_COLUMNS].mean(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(predictions.constant_train_prevalence, train_features.is_goal.mean(), atol=1e-14)
    for name, expected in report["metrics"].items():
        probability = predictions[name]
        reproduced = {
            "roc_auc": roc_auc_score(predictions.is_goal, probability),
            "brier_score": brier_score_loss(predictions.is_goal, probability),
            "log_loss": log_loss(predictions.is_goal, probability, labels=[0, 1]),
        }
        for metric, value in reproduced.items():
            np.testing.assert_allclose(value, expected[metric], rtol=1e-12, atol=1e-12)
    xt = json.loads((REPORTS / "xt_model.json").read_text(encoding="utf-8"))
    assert set(xt["fit_match_ids"]) == set(split["train_match_ids"])
    assert not set(xt["fit_match_ids"]) & set(split["test_match_ids"])
    assert xt["converged"] and np.isfinite(xt["values"]).all()
    invalid_shots = []
    for mid, details in manifest["files"].items():
        if details["invalid_shot_locations"]:
            raw = json.loads((CORPUS / "events" / f"{mid}.json").read_text(encoding="utf-8"))
            for event in raw:
                if event["type"]["name"] != "Shot" or event["period"] == 5:
                    continue
                if event["id"] not in set(features.id):
                    invalid_shots.append(
                        {
                            "match_id": int(mid),
                            "id": event["id"],
                            "location": event.get("location"),
                            "outcome": event.get("shot", {}).get("outcome", {}).get("name"),
                            "reason": "Missing/nonfinite shot features or coordinates outside the 120 x 80 reference.",
                        }
                    )
    assert len(invalid_shots) == report["inventory"]["shots_dropped"]
    assert not manifest["score_mismatches"]
    quality = {
        "raw_shots": manifest["totals"]["shots"],
        "used_shots": len(features),
        "excluded_shots": invalid_shots,
        "raw_shot_goals": manifest["totals"]["shot_goals"],
        "used_shot_goals": int(features.is_goal.sum()),
        "own_goals_counted_in_match_scores_only": manifest["totals"]["own_goals_against"],
        "score_mismatches": manifest["score_mismatches"],
    }
    write_json(REPORTS / "data_quality.json", quality)
    result = {
        "status": "passed",
        "matches": len(matches),
        "partition_matches": {key: len(split[key + "_match_ids"]) for key in ["train", "calibration", "test"]},
        "checks": [
            "380 event checksums",
            "complete chronological split",
            "no calibration/test overlap",
            "CV uses training matches only",
            "frozen base scaler fitted only on training rows",
            "all final predictions reproduced from saved model",
            "all final metrics reproduced from CSV",
            "constant baseline fitted on training only",
            "xT fitted on training only",
            "output checksums",
            "every excluded shot identified and recorded",
            "all catalogue scores reconcile",
        ],
        "report_sha256": sha256(REPORTS / "xg_evaluation.json"),
    }
    write_json(REPORTS / "verification.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
