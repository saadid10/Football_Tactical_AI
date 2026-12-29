"""CPU-only WC 2022 xG training, MLflow tracking, gate, and local Registry export.

The selection rule is fixed before test evaluation: minimum five-fold grouped
out-of-fold Brier, then log-loss, then maximum ROC-AUC, then candidate name.
The external calibration matches are reserved for fitting the final sigmoid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow import MlflowClient
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import roc_curve
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.features_360 import FEATURE_COLUMNS_360
from src.models_gbdt import build_monotonic_gbdt
from src.models_xg import FEATURE_COLUMNS
from src.season_evaluation import metrics, new_baseline, new_baseline_360

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reports/wc_2022/shots_features_360.csv"
SPLIT = ROOT / "reports/wc_2022/split.json"
WORK = ROOT / "tmp/step02"
EXPERIMENT = "Football-Tactical-AI-xG-WC2022"
REGISTERED_MODEL = "FootballTacticalXG-WC2022"
DATA_SHA = "ca158ec00879829d8b0f087cb294b9e8c71f98a991ab01650e624b69354f260c"
SPLIT_SHA = "4417d354ca0a1996da75c805cefda9fb21ab99c1c25f31e6403669771f5fbf32"
G4 = tuple(FEATURE_COLUMNS)
S9 = tuple(FEATURE_COLUMNS_360)
FOLDS = 5
SEED = 42
DEFAULT_THRESHOLDS = {"roc_auc": 0.78, "brier_score": 0.095, "log_loss": 0.320}
CANDIDATES = {
    "logistic_g4_sigmoid": {"features": G4, "factory": new_baseline, "calibration": "sigmoid"},
    "logistic_s9_sigmoid": {"features": S9, "factory": new_baseline_360, "calibration": "sigmoid"},
    "gbdt_s9_monotone": {
        "features": S9,
        "factory": lambda: build_monotonic_gbdt(
            uses_360=True,
            max_depth=3,
            learning_rate=0.05,
            max_iter=120,
            min_samples_leaf=12,
            l2_regularization=1.5,
            random_state=SEED,
        ),
        "calibration": "none",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def historic_hashes() -> dict[str, str]:
    manifest = json.loads((ROOT / "reports/mlops_artifacts_manifest.json").read_text(encoding="utf-8"))
    expected = {item["path"]: item["sha256"] for item in manifest["artifacts"] if item["path"].endswith(".joblib")}
    actual = {name: sha256_file(ROOT / name) for name in expected}
    if actual != expected:
        raise ValueError("Historical joblib files differ from their manifest before training")
    return actual


def validate_split_frame(df: pd.DataFrame, split: dict[str, Any]) -> dict[str, pd.DataFrame]:
    required = {"id", "match_id", "partition", "is_goal", *S9}
    if required - set(df.columns):
        raise ValueError(f"Missing dataset columns: {sorted(required - set(df.columns))}")
    if df.id.isna().any() or df.id.duplicated().any():
        raise ValueError("Shot IDs must be present and unique")
    if df.partition.isna().any() or set(df.partition.unique()) != {"train", "calibration", "test"}:
        raise ValueError("Unexpected partition labels")
    if df.match_id.isna().any() or df.is_goal.isna().any() or not df.is_goal.isin([0, 1]).all():
        raise ValueError("Invalid match IDs or labels")
    frames = {part: df.loc[df.partition.eq(part)].reset_index(drop=True) for part in ("train", "calibration", "test")}
    sets = []
    for part, frame in frames.items():
        ids = set(int(v) for v in split[f"{part}_match_ids"])
        if len(ids) != len(split[f"{part}_match_ids"]) or set(frame.match_id.astype(int)) != ids:
            raise ValueError(f"Match list mismatch: {part}")
        if frame.is_goal.nunique() != 2:
            raise ValueError(f"Both labels required in {part}")
        sets.append(ids)
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Match leakage across partitions")
    for part, frame in frames.items():
        if frame[list(G4)].isna().any().any() or not np.isfinite(frame[list(G4)].to_numpy(dtype=float)).all():
            raise ValueError(f"Invalid G4 features in {part}")
        spatial = frame[list(S9[4:])].to_numpy(dtype=float)
        if np.isinf(spatial).any():
            raise ValueError(f"Infinite S9 features in {part}")
    return frames


def load_verified_dataset() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    if sha256_file(DATA) != DATA_SHA or sha256_file(SPLIT) != SPLIT_SHA:
        raise ValueError("Dataset or declared split SHA-256 mismatch")
    if G4 != ("distance_to_goal", "shot_angle_deg", "is_header", "is_penalty"):
        raise ValueError("Historical G4 feature order changed")
    if S9 != G4 + (
        "defenders_in_cone",
        "nearest_defender_dist",
        "opponents_within_3m",
        "gk_in_cone",
        "gk_dist_to_goal",
    ):
        raise ValueError("Historical S9 feature order changed")
    df = pd.read_csv(DATA)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    frames = validate_split_frame(df, split)
    if (
        df.shape != (1453, 29)
        or {k: len(v) for k, v in frames.items()}
        != {
            "train": 871,
            "calibration": 271,
            "test": 311,
        }
        or [len(split[f"{p}_match_ids"]) for p in frames] != [40, 11, 13]
    ):
        raise ValueError("Unexpected frozen WC 2022 inventory")
    return frames, split


def checked_metrics(y: Any, p: Any) -> dict[str, float]:
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    if len(y) != len(p) or len(y) == 0 or set(np.unique(y)) != {0, 1}:
        raise ValueError("Metrics need aligned binary labels with both classes")
    result = metrics(y, p)
    if any(v is None or not np.isfinite(v) for v in result.values()):
        raise ValueError("Metrics must be finite")
    return result


def gate_metrics(
    values: dict[str, Any], artifact: Path, expected_sha: str, thresholds: dict[str, float]
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for key in ("roc_auc", "brier_score", "log_loss"):
        value = values.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            reasons.append(f"{key}: missing or non-finite")
        elif value < 0 or (key != "log_loss" and value > 1):
            reasons.append(f"{key}: outside valid range")
        elif key == "roc_auc" and value < thresholds[key]:
            reasons.append(f"{key}: {value:.6f} < {thresholds[key]:.6f}")
        elif key != "roc_auc" and value > thresholds[key]:
            reasons.append(f"{key}: {value:.6f} > {thresholds[key]:.6f}")
    if not artifact.is_file() or sha256_file(artifact) != expected_sha:
        reasons.append("model artifact SHA-256 mismatch")
    return not reasons, reasons


def promote_if_passed(passed: bool, promote: Callable[[], Any]) -> Any:
    if not passed:
        raise ValueError("Quality Gate failed: promotion forbidden")
    return promote()


def select_candidate(scores: dict[str, dict[str, float]]) -> str:
    if set(scores) != set(CANDIDATES):
        raise ValueError("Missing candidate CV scores")
    for value in scores.values():
        for key in ("roc_auc", "brier_score", "log_loss"):
            v = value.get(key)
            if v is None or not np.isfinite(v):
                raise ValueError(f"Invalid CV {key}")
    return min(
        scores, key=lambda name: (scores[name]["brier_score"], scores[name]["log_loss"], -scores[name]["roc_auc"], name)
    )


def cross_validate(train: pd.DataFrame, spec: dict[str, Any]) -> tuple[dict[str, float], np.ndarray, float]:
    start = time.perf_counter()
    features = list(spec["features"])
    x = train[features]
    y = train.is_goal.astype(int).to_numpy()
    groups = train.match_id.to_numpy()
    oof = np.full(len(train), np.nan)
    for fold, (fit_idx, val_idx) in enumerate(GroupKFold(n_splits=FOLDS).split(x, y, groups)):
        if spec["calibration"] == "sigmoid":
            inner_fit, inner_cal = next(
                GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED + fold).split(
                    x.iloc[fit_idx], y[fit_idx], groups[fit_idx]
                )
            )
            fit_rows, cal_rows = fit_idx[inner_fit], fit_idx[inner_cal]
            base = spec["factory"]().fit(x.iloc[fit_rows], y[fit_rows])
            model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
            model.fit(x.iloc[cal_rows], y[cal_rows])
        else:
            model = spec["factory"]().fit(x.iloc[fit_idx], y[fit_idx])
        oof[val_idx] = model.predict_proba(x.iloc[val_idx])[:, 1]
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete out-of-fold predictions")
    return checked_metrics(y, oof), oof, time.perf_counter() - start


def fit_final(
    train: pd.DataFrame, calibration: pd.DataFrame, spec: dict[str, Any]
) -> tuple[Any, dict[str, Any], float]:
    start = time.perf_counter()
    features = list(spec["features"])
    x_train = train[features]
    y_train = train.is_goal.astype(int)
    base = spec["factory"]().fit(x_train, y_train)
    x_cal = calibration[features]
    y_cal = calibration.is_goal.astype(int)
    raw_cal = checked_metrics(y_cal, base.predict_proba(x_cal)[:, 1])
    if spec["calibration"] == "sigmoid":
        model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
        model.fit(x_cal, y_cal)
        cal_fit = checked_metrics(y_cal, model.predict_proba(x_cal)[:, 1])
    else:
        model = base
        cal_fit = None
    return (
        model,
        {"calibration_raw_holdout": raw_cal, "calibration_fit_in_sample": cal_fit},
        time.perf_counter() - start,
    )


def plot_predictions(y: Any, p: Any, output: Path, label: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y)
    p = np.asarray(p)
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "roc.png", dpi=120)
    plt.close(fig)
    observed, predicted = calibration_curve(y, p, n_bins=6, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(predicted, observed, "o-", label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set(xlabel="Predicted probability", ylabel="Observed goal rate", title="Calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "calibration.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(p[y == 0], bins=20, alpha=0.6, label="No goal")
    ax.hist(p[y == 1], bins=20, alpha=0.6, label="Goal")
    ax.set(xlabel="xG probability", ylabel="Shots", title="Predicted xG distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "xg_distribution.png", dpi=120)
    plt.close(fig)


def _version_tag() -> dict[str, str]:
    changed = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    return {"git_commit": commit.stdout.strip(), "git_dirty": str(bool(changed.stdout.strip())).lower()}


class XGProbabilityModel(mlflow.pyfunc.PythonModel):
    """Registry flavor loads the exact joblib bytes passed as an MLflow artifact."""

    def load_context(self, context: Any) -> None:
        self.estimator = joblib.load(context.artifacts["model_joblib"])

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> np.ndarray:
        return self.estimator.predict_proba(model_input)[:, 1]


def verify_external_process(path: Path, features: tuple[str, ...], row: pd.DataFrame, expected: float) -> None:
    payload = {key: (None if pd.isna(row.iloc[0][key]) else float(row.iloc[0][key])) for key in features}
    program = (
        "import json,joblib,pandas as pd,sys; "
        "x=json.loads(sys.stdin.read()); "
        "m=joblib.load(sys.argv[1]); "
        "print(float(m.predict_proba(pd.DataFrame([x],columns=json.loads(sys.argv[2])))[:,1][0]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(path), json.dumps(features)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
        cwd=ROOT,
    )
    if not np.isclose(float(result.stdout.strip()), expected, atol=1e-12, rtol=0):
        raise ValueError("Exported model changed its prediction in a fresh Python process")


def prepare_experiment(client: MlflowClient) -> str:
    found = client.get_experiment_by_name(EXPERIMENT)
    if found:
        return found.experiment_id
    artifact_root = (WORK / "artifacts").resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    return client.create_experiment(EXPERIMENT, artifact_location=artifact_root.as_uri())


def run(thresholds: dict[str, float]) -> dict[str, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    WORK.mkdir(parents=True, exist_ok=True)
    before = historic_hashes()
    write_json(WORK / "historical_sha_before.json", before)
    frames, split = load_verified_dataset()
    uri = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(WORK / 'mlflow.db').resolve().as_posix()}"
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    experiment_id = prepare_experiment(client)
    run_ids: dict[str, str] = {}
    cv_scores: dict[str, dict[str, float]] = {}
    local: dict[str, dict[str, Any]] = {}
    git = _version_tag()
    versions = {
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
        "mlflow": mlflow.__version__,
    }
    for name, spec in CANDIDATES.items():
        with mlflow.start_run(experiment_id=experiment_id, run_name=name) as active:
            run_id = active.info.run_id
            run_ids[name] = run_id
            folder = WORK / "runs" / run_id
            folder.mkdir(parents=True, exist_ok=False)
            mlflow.set_tags({"candidate": name, "dataset_sha256": DATA_SHA, "split_sha256": SPLIT_SHA, **git})
            cv, oof, cv_seconds = cross_validate(frames["train"], spec)
            cv_scores[name] = cv
            model, calibration_results, fit_seconds = fit_final(frames["train"], frames["calibration"], spec)
            model_path = folder / "model.joblib"
            joblib.dump(model, model_path)
            model_sha = sha256_file(model_path)
            loaded = joblib.load(model_path)
            row = frames["calibration"].iloc[[0]][list(spec["features"])]
            single = float(loaded.predict_proba(row)[0, 1])
            start = time.perf_counter()
            for _ in range(20):
                loaded.predict_proba(row)
            latency_ms = 1000 * (time.perf_counter() - start) / 20
            params = loaded.get_params(deep=False)
            metadata = {
                "candidate": name,
                "architecture": type(loaded).__name__,
                "features": list(spec["features"]),
                "feature_count": len(spec["features"]),
                "feature_types": {key: "float64 (binary 0/1 for indicators)" for key in spec["features"]},
                "preprocessing": "embedded StandardScaler or SimpleImputer+StandardScaler for logistic; native NaN for GBDT",
                "calibration": spec["calibration"],
                "training_seed": SEED,
                "cv": "GroupKFold(5) by match_id; sigmoid fitted on inner GroupShuffleSplit(20% of outer-fit matches, seed=42+fold)",
                "dataset_sha256": DATA_SHA,
                "split_sha256": SPLIT_SHA,
                "model_sha256": model_sha,
                "model_size_bytes": model_path.stat().st_size,
                "partitions": {
                    key: {"shots": len(frame), "matches": len(split[f"{key}_match_ids"])}
                    for key, frame in frames.items()
                },
                "versions": versions,
                **git,
            }
            write_json(folder / "model_metadata.json", metadata)
            write_json(folder / "features.json", list(spec["features"]))
            write_json(folder / "partitions.json", metadata["partitions"])
            write_json(folder / "versions.json", versions)
            write_json(
                folder / "evaluation.json",
                {
                    "cv_oof_deployable": cv,
                    "calibration": calibration_results,
                    "fit_seconds": fit_seconds,
                    "cv_seconds": cv_seconds,
                },
            )
            (folder / "model.sha256").write_text(model_sha + "\n", encoding="ascii")
            plot_predictions(frames["train"].is_goal, oof, folder / "cv_plots", f"{name} grouped OOF")
            mlflow.log_params(
                {
                    "architecture": metadata["architecture"],
                    "features": json.dumps(metadata["features"]),
                    "feature_count": len(spec["features"]),
                    "calibration": spec["calibration"],
                    "cv_method": metadata["cv"],
                    "seed": SEED,
                    "hyperparameters": json.dumps({k: str(v) for k, v in params.items()}),
                    "python_version": versions["python"],
                    "sklearn_version": versions["scikit_learn"],
                    "joblib_version": versions["joblib"],
                    "train_shots": len(frames["train"]),
                    "calibration_shots": len(frames["calibration"]),
                    "test_shots": len(frames["test"]),
                }
            )
            mlflow.log_metrics(
                {
                    **{f"cv_oof_{key}": val for key, val in cv.items()},
                    **{
                        f"calibration_raw_holdout_{key}": val
                        for key, val in calibration_results["calibration_raw_holdout"].items()
                    },
                    "cv_seconds": cv_seconds,
                    "fit_seconds": fit_seconds,
                    "inference_latency_ms": latency_ms,
                    "artifact_size_bytes": model_path.stat().st_size,
                }
            )
            if calibration_results["calibration_fit_in_sample"] is not None:
                mlflow.log_metrics(
                    {
                        f"calibration_fit_in_sample_{key}": val
                        for key, val in calibration_results["calibration_fit_in_sample"].items()
                    }
                )
            mlflow.log_artifacts(str(folder), artifact_path="candidate")
            local[name] = {
                "run_id": run_id,
                "path": model_path,
                "sha": model_sha,
                "single_cal_probability": single,
                "metadata": metadata,
            }
    winner = select_candidate(cv_scores)
    chosen = local[winner]
    test = frames["test"]
    validated_model = joblib.load(chosen["path"])
    probability = validated_model.predict_proba(test[list(CANDIDATES[winner]["features"])])[:, 1]
    test_metrics = checked_metrics(test.is_goal, probability)
    passed, reasons = gate_metrics(test_metrics, chosen["path"], chosen["sha"], thresholds)
    report = {
        "selection_rule": "minimum grouped OOF Brier, then Log-Loss, then maximum ROC-AUC, then name",
        "selection_uses_test": False,
        "winner": winner,
        "run_ids": run_ids,
        "cv_scores": cv_scores,
        "test_metrics_chosen_only": test_metrics,
        "test_is_historical_non_regression_only": True,
        "thresholds": thresholds,
        "gate": "PASS" if passed else "FAIL",
        "reasons": reasons,
        "model_sha256": chosen["sha"],
        "dataset_sha256": DATA_SHA,
        **git,
    }
    run_folder = chosen["path"].parent
    write_json(run_folder / "validation_report.json", report)
    with mlflow.start_run(run_id=chosen["run_id"]):
        mlflow.log_metrics({f"test_{key}": value for key, value in test_metrics.items()})
        mlflow.set_tags({"selection": "winner", "quality_gate": report["gate"]})
        plot_predictions(test.is_goal, probability, run_folder / "test_plots", f"{winner} historical test")
        mlflow.log_artifact(str(run_folder / "validation_report.json"), artifact_path="validation")
        mlflow.log_artifacts(str(run_folder / "test_plots"), artifact_path="validation/test_plots")
    if not passed:
        write_json(WORK / "rejections" / f"{chosen['run_id']}.json", report)
        if historic_hashes() != before:
            raise RuntimeError("Historical model changed during rejected run")
        return report

    staging = WORK / "staging" / chosen["run_id"]
    staging.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(chosen["path"], staging / "model.joblib")
    if sha256_file(staging / "model.joblib") != chosen["sha"]:
        raise ValueError("Staged model differs from evaluated model")
    (staging / "model.sha256").write_text(chosen["sha"] + "\n", encoding="ascii")
    winner_metadata = {**chosen["metadata"], "run_id": chosen["run_id"], "quality_gate": "PASS"}
    write_json(staging / "model_metadata.json", winner_metadata)
    write_json(staging / "training_metrics.json", {"cv_oof": cv_scores[winner], "test": test_metrics})
    write_json(staging / "validation_report.json", report)
    sample = test.iloc[[0]][list(CANDIDATES[winner]["features"])]
    expected = float(validated_model.predict_proba(sample)[0, 1])
    verify_external_process(staging / "model.joblib", CANDIDATES[winner]["features"], sample, expected)

    with mlflow.start_run(run_id=chosen["run_id"]):
        info = mlflow.pyfunc.log_model(
            name="validated_xg",
            python_model=XGProbabilityModel(),
            artifacts={"model_joblib": str(chosen["path"])},
            pip_requirements=[
                f"mlflow=={mlflow.__version__}",
                f"scikit-learn=={sklearn.__version__}",
                f"numpy=={np.__version__}",
                f"pandas=={pd.__version__}",
                f"joblib=={joblib.__version__}",
            ],
        )
    registered = mlflow.register_model(info.model_uri, REGISTERED_MODEL)
    download = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{REGISTERED_MODEL}/{registered.version}",
            dst_path=str(WORK / "registry_downloads" / chosen["run_id"]),
        )
    )
    matches = list(download.rglob("model.joblib"))
    if len(matches) != 1 or sha256_file(matches[0]) != chosen["sha"]:
        raise ValueError("Registry model contains a different joblib artifact")
    loaded_registry = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL}/{registered.version}")
    registry_p = float(np.asarray(loaded_registry.predict(sample))[0])
    if not np.isclose(registry_p, expected, atol=1e-12, rtol=0):
        raise ValueError("Registry flavor changed the model prediction")
    client.set_model_version_tag(REGISTERED_MODEL, registered.version, "model_sha256", chosen["sha"])
    client.set_model_version_tag(REGISTERED_MODEL, registered.version, "dataset_sha256", DATA_SHA)
    client.set_model_version_tag(REGISTERED_MODEL, registered.version, "quality_gate", "PASS")
    client.set_model_version_tag(
        REGISTERED_MODEL, registered.version, "features", json.dumps(chosen["metadata"]["features"])
    )
    client.set_model_version_tag(REGISTERED_MODEL, registered.version, "run_id", chosen["run_id"])
    client.set_model_version_tag(REGISTERED_MODEL, registered.version, "test_metrics", json.dumps(test_metrics))
    promote_if_passed(
        passed, lambda: client.set_registered_model_alias(REGISTERED_MODEL, "champion", registered.version)
    )
    if client.get_model_version_by_alias(REGISTERED_MODEL, "champion").version != registered.version:
        raise ValueError("Champion alias did not resolve to validated version")
    package = WORK / "validated" / chosen["run_id"]
    package.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(package)
    report.update(
        {
            "registered_model": REGISTERED_MODEL,
            "registered_version": registered.version,
            "package": str(package.relative_to(ROOT)),
        }
    )
    write_json(package / "validation_report.json", report)
    write_json(WORK / "last_success.json", report)
    if historic_hashes() != before:
        raise RuntimeError("Historical model changed during accepted run")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-max-brier", type=float, default=DEFAULT_THRESHOLDS["brier_score"])
    args = parser.parse_args()
    if not np.isfinite(args.gate_max_brier) or not 0 <= args.gate_max_brier <= 1:
        parser.error("--gate-max-brier must be between 0 and 1")
    thresholds = {**DEFAULT_THRESHOLDS, "brier_score": args.gate_max_brier}
    result = run(thresholds)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["gate"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
