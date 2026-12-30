"""Prevent Git line-ending filters from invalidating published SHA-256 values."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def _record(expected: dict[str, str], path: str, digest: str) -> None:
    path = path.replace("\\", "/")
    assert path not in expected or expected[path] == digest, f"Conflicting SHA-256 for {path}"
    expected[path] = digest


def test_recorded_artifact_bytes_match_checkout_and_git_index():
    expected: dict[str, str] = {}
    manifest = json.loads((ROOT / "reports/mlops_artifacts_manifest.json").read_text(encoding="utf-8"))
    for artifact in manifest["artifacts"]:
        if artifact["distribution"] == "git_tracked":
            _record(expected, artifact["path"], artifact["sha256"])
    for corpus in ("wc_2022", "epl_2015_16"):
        directory = f"reports/{corpus}"
        report = json.loads((ROOT / directory / "xg_evaluation.json").read_text(encoding="utf-8"))
        _record(expected, f"{directory}/split.json", report["experiment"]["split_sha256"])
        for filename, digest in report["output_files_sha256"].items():
            _record(expected, f"{directory}/{filename}", digest)
        for key in ("deployment_model", "baseline_model"):
            model = report.get(key)
            if model and model.get("path"):
                _record(expected, model["path"], model["sha256"])
    transfer = json.loads((ROOT / "reports/cross_competition/xg_transfer_evaluation.json").read_text(encoding="utf-8"))
    for path, digest in transfer["input_sha256"].items():
        _record(expected, path, digest)
    scouting = json.loads((ROOT / "reports/scouting_model.json").read_text(encoding="utf-8"))
    for path, digest in scouting["output_files_sha256"].items():
        _record(expected, path, digest)
    roles = json.loads((ROOT / "reports/scouting_per90_roles.json").read_text(encoding="utf-8"))
    _record(expected, "reports/scouting_per90_roles.csv", roles["output_csv_sha256"])

    for path, digest in sorted(expected.items()):
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
        blob = subprocess.run(["git", "show", f":{path}"], cwd=ROOT, capture_output=True, check=True).stdout
        assert hashlib.sha256(blob).hexdigest() == digest, f"Git index differs: {path}"
        attribute = subprocess.run(
            ["git", "check-attr", "text", "--", path],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert attribute.endswith("text: unset"), f"Git may convert line endings: {path}"
