"""Fail the GitHub job unless Azure Run Command reports the exact deployment marker."""

from __future__ import annotations

import json
from pathlib import Path
import sys


def validate_result(payload: dict, commit: str, image_ref: str, model_sha: str) -> None:
    values = payload.get("value")
    if not isinstance(values, list):
        raise ValueError("Azure Run Command returned no result values")
    output = "\n".join(str(value.get("message", "")) for value in values if isinstance(value, dict))
    marker = f"FOOTBALL_DEPLOY_OK {commit} {image_ref} {model_sha}"
    if "FOOTBALL_DEPLOY_FAILED" in output or "FOOTBALL_ROLLBACK_OK" in output or marker not in output:
        raise ValueError("Deployment success marker is absent or a failure was reported")


def main() -> int:
    if len(sys.argv) != 5:
        raise SystemExit("usage: check_run_command.py result.json commit image-ref model-sha")
    result = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    validate_result(result, *sys.argv[2:])
    print("Azure Run Command confirmed the exact commit, image digest and model SHA-256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
