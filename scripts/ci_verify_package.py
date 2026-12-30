"""Verify the exact MLflow export before passing it between CI jobs or into Docker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

from src.champion_artifact import load_champion, verify_champion

REQUIRED_FILES = {
    "model.joblib",
    "model.sha256",
    "model_metadata.json",
    "training_metrics.json",
    "validation_report.json",
}
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "reports/wc_2022/shots_features_360.csv"


def verify_package(package: Path, expected_sha: str) -> dict[str, str | int]:
    """Fail closed on missing files, mismatched bytes, or an invalid ML gate."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("Expected model SHA-256 must be 64 lowercase hex digits")
    package = package.resolve(strict=True)
    names = {item.name for item in package.iterdir()}
    if names != REQUIRED_FILES or any(
        not (package / name).is_file() or (package / name).is_symlink() for name in names
    ):
        raise ValueError("Champion package must contain exactly the five regular export files")
    if not DATASET.is_file():
        raise ValueError("Versioned WC 2022 training CSV is missing")
    with patch.dict(os.environ, {"FOOTBALL_AI_CHAMPION_SHA256": expected_sha}):
        model_path, metadata = verify_champion(package)
        load_champion(package)
    actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError("Model bytes differ from the expected SHA-256")
    dataset_sha = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    if metadata.get("dataset_sha256") != dataset_sha:
        raise ValueError("Training CSV differs from the validated dataset")
    metrics = json.loads((package / "training_metrics.json").read_text(encoding="utf-8"))
    if (
        not isinstance(metrics, dict)
        or not isinstance(metrics.get("cv_oof"), dict)
        or not isinstance(metrics.get("test"), dict)
    ):
        raise ValueError("Training metrics export is invalid")
    return {"model_sha256": actual_sha, "dataset_sha256": dataset_sha, "features": metadata["feature_count"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--expected-sha", required=True)
    args = parser.parse_args()
    result = verify_package(args.package, args.expected_sha)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
