"""Reproducible leave-one-match-out evaluation; no downloads are required.

Run from the project root: python -m scripts.evaluate_xg
Every held-out shot is predicted by a model trained on other matches only.
The exported deployment model is subsequently refit on all available shots.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

from src.data_loader import ROOT, load_events, load_match_catalog
from src.features import extract_shots_features
from src.models_xg import FEATURE_COLUMNS, prepare_xg_dataset, train_baseline_xg, save_model, evaluate_xg_model
from src.wyscout_loader import load_wyscout_players, load_wyscout_teams


def probability_metrics(y, probabilities):
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)) if len(np.unique(y)) > 1 else None,
        "brier_score": float(brier_score_loss(y, probabilities)),
        "log_loss": float(log_loss(y, probabilities, labels=[0, 1])),
    }


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate_grouped(shots):
    X, y, groups, clean = prepare_xg_dataset(shots)
    X, y, clean = X.reset_index(drop=True), y.reset_index(drop=True), clean.reset_index(drop=True)
    if clean["match_id"].nunique() < 2:
        raise ValueError("At least two different matches are required for grouped evaluation.")
    names = ["logistic", "logistic_balanced", "constant_train_prevalence"]
    predictions = {name: np.full(len(y), np.nan) for name in names}
    folds = []
    for train, test in LeaveOneGroupOut().split(X, y, groups=clean["match_id"]):
        train_matches = sorted(int(v) for v in clean.iloc[train]["match_id"].unique())
        test_matches = sorted(int(v) for v in clean.iloc[test]["match_id"].unique())
        if set(train_matches) & set(test_matches):
            raise AssertionError("Match leakage between training and evaluation.")
        if y.iloc[train].nunique() != 2:
            raise ValueError("A training fold contains only one class; enlarge the corpus.")
        for name, weight in [("logistic", None), ("logistic_balanced", "balanced")]:
            model = train_baseline_xg(X.iloc[train], y.iloc[train], class_weight=weight)
            predictions[name][test] = model.predict_proba(X.iloc[test])[:, 1]
        predictions["constant_train_prevalence"][test] = float(y.iloc[train].mean())
        folds.append(
            {
                "train_match_ids": train_matches,
                "test_match_ids": test_matches,
                "train_shots": len(train),
                "test_shots": len(test),
                "train_goals": int(y.iloc[train].sum()),
                "test_goals": int(y.iloc[test].sum()),
                "metrics": {name: probability_metrics(y.iloc[test], p[test]) for name, p in predictions.items()},
            }
        )
    if not all(np.isfinite(p).all() for p in predictions.values()):
        raise AssertionError("Incomplete out-of-fold predictions.")
    result = {
        "protocol": "LeaveOneGroupOut by match_id (one match held out per fold)",
        "aggregation": "Pooled out-of-fold predictions, each shot predicted exactly once",
        "features": FEATURE_COLUMNS,
        "folds": folds,
        "metrics": {name: probability_metrics(y, p) for name, p in predictions.items()},
        "deployment_variant": "logistic",
        "deployment_rationale": "Unweighted logistic regression preserves observed class prevalence; no hyperparameter search.",
        "limitations": "Small corpus; exploratory cross-validation, not an external final test.",
    }
    output = clean[[c for c in ["id", "match_id", "player.name", "team.name", "is_goal"] if c in clean]].copy()
    for name, p in predictions.items():
        output[name] = p
    return result, output, X, y


def run_pipeline():
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    catalog = load_match_catalog().sort_values("match_id").reset_index(drop=True)
    events = [load_events(int(mid)) for mid in catalog["match_id"]]
    shots = pd.concat([extract_shots_features(e) for e in events], ignore_index=True)
    result, predictions, X, y = evaluate_grouped(shots)
    result["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["inventory"] = {
        "matches": len(catalog),
        "events": sum(len(e) for e in events),
        "shots_extracted": len(shots),
        "shots_evaluated": len(y),
        "shots_dropped": len(shots) - len(y),
        "goals": int(y.sum()),
        "players": len(load_wyscout_players()),
        "teams": len(load_wyscout_teams()),
        "statsbomb_360_files": len(list((ROOT / "open-data/data/three-sixty").glob("*.json"))),
    }
    result["matches"] = json.loads(catalog[["match_id", "label"]].to_json(orient="records"))
    result["event_files_sha256"] = {
        str(mid): file_sha256(ROOT / f"open-data/data/events/{mid}.json") for mid in catalog["match_id"]
    }
    model = train_baseline_xg(X, y)
    model_path = save_model(model)
    result["deployment_model"] = {
        "path": str(model_path.relative_to(ROOT)),
        "sha256": file_sha256(model_path),
        "training_shots": len(y),
        "evaluation_is_out_of_fold": True,
    }
    predictions.to_csv(reports / "xg_oof_predictions.csv", index=False)

    # Calibration is examined descriptively; no calibrator is fit on held-out labels.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Ideal")
    result["calibration_bins"] = {}
    for name in ["logistic", "logistic_balanced"]:
        observed, predicted = calibration_curve(y, predictions[name], n_bins=4, strategy="quantile")
        ax.plot(predicted, observed, "o-", label=name)
        result["calibration_bins"][name] = {
            "mean_predicted": predicted.tolist(),
            "fraction_positive": observed.tolist(),
        }
    ax.set(
        xlabel="Mean predicted probability (held-out matches)",
        ylabel="Observed goal fraction",
        title=f"xG calibration: exploratory, {len(y)} shots",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports / "xg_calibration.png", dpi=160)
    plt.close(fig)
    (reports / "xg_evaluation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    # Keep the earlier filename usable, with the same protocol and no stale scores.
    in_sample, _ = evaluate_xg_model(model, X, y)
    primary = result["metrics"]["logistic"]
    constant = result["metrics"]["constant_train_prevalence"]
    compatible = {
        **{f"in_sample_{k}": v for k, v in in_sample.items()},
        **{f"cv_{k}": v for k, v in primary.items()},
        "constant_baseline_brier": constant["brier_score"],
        "constant_baseline_log_loss": constant["log_loss"],
        "protocol": result["protocol"],
        "n_samples": len(y),
        "n_goals": int(y.sum()),
        "goal_rate": float(y.mean()),
        "source": "xg_evaluation.json",
        "model_sha256": result["deployment_model"]["sha256"],
    }
    (reports / "metrics_xg.json").write_text(json.dumps(compatible, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    report = run_pipeline()
    print(json.dumps({"inventory": report["inventory"], "metrics": report["metrics"]}, indent=2))
