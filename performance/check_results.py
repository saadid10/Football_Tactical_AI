"""Fail a CI job when the unchanged JMeter scenario misses its performance gate."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

EXPECTED_COUNTS = {"Login JWT": 20, "Predict xG": 200, "Predict xT": 200}
TOTAL_COUNT = 420
MAX_P95_MS = 500.0
MAX_ERROR_PCT = 1.0


def percentile95(values: list[float]) -> float:
    """Return the linearly interpolated 95th percentile of the raw JTL times."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("No samples for P95")
    index = (len(ordered) - 1) * 0.95
    low = math.floor(index)
    high = math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def nonnegative_count(value: object, field: str) -> int:
    """Reject fractional, boolean and non-finite JMeter counters."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid JMeter {field}")
    number = float(value)
    if not math.isfinite(number) or number < 0 or not number.is_integer():
        raise ValueError(f"Invalid JMeter {field}")
    return int(number)


def check_run(run_dir: Path) -> dict:
    """Cross-check JTL and JMeter HTML statistics before applying fixed gates."""
    with (run_dir / "html" / "statistics.json").open(encoding="utf-8") as stream:
        summary = json.load(stream)
    if not isinstance(summary, dict):
        raise ValueError("statistics.json must contain an object")
    with (run_dir / "results.jtl").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"label", "elapsed", "success", "responseCode"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("JTL is missing required columns")
        rows = list(reader)

    findings = []
    counts = {label: 0 for label in EXPECTED_COUNTS}
    errors = {label: 0 for label in EXPECTED_COUNTS}
    latencies = {label: [] for label in EXPECTED_COUNTS}
    for row in rows:
        label = row["label"]
        if label not in counts:
            findings.append(f"Unexpected JTL label: {label}")
            continue
        counts[label] += 1
        elapsed = float(row["elapsed"])
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("JTL contains invalid latency")
        if not isinstance(row["success"], str) or row["success"].lower() not in {"true", "false"}:
            raise ValueError("JTL contains invalid success flag")
        latencies[label].append(elapsed)
        if row["success"].lower() == "false" or row["responseCode"] != "200":
            errors[label] += 1

    if len(rows) != TOTAL_COUNT:
        findings.append(f"Total requests {len(rows)} != {TOTAL_COUNT}")
    for label, expected in EXPECTED_COUNTS.items():
        if counts[label] != expected:
            findings.append(f"{label} requests {counts[label]} != {expected}")

    metrics = {}
    for label in (*EXPECTED_COUNTS, "Total"):
        item = summary.get(label)
        if not isinstance(item, dict):
            raise ValueError(f"Missing JMeter statistics for {label}")
        count = len(rows) if label == "Total" else counts[label]
        error_count = sum(errors.values()) if label == "Total" else errors[label]
        if (
            nonnegative_count(item["sampleCount"], "sampleCount") != count
            or nonnegative_count(item["errorCount"], "errorCount") != error_count
        ):
            findings.append(f"JTL/statistics count or error mismatch for {label}")
        error_pct = 100.0 * error_count / count if count else math.inf
        report_error_pct = float(item["errorPct"])
        if not math.isfinite(report_error_pct) or abs(report_error_pct - error_pct) > 0.02:
            findings.append(f"JTL/statistics error rate mismatch for {label}")
        if error_pct > MAX_ERROR_PCT:
            findings.append(f"{label} error rate {error_pct:.3f}% > {MAX_ERROR_PCT}%")
        if label == "Total":
            metrics[label] = {"count": count, "errors": error_count, "error_pct": error_pct}
            continue
        report_p95 = float(item["pct2ResTime"])
        raw_p95 = percentile95(latencies[label])
        if not math.isfinite(report_p95) or report_p95 < 0:
            raise ValueError(f"Invalid JMeter P95 for {label}")
        metrics[label] = {
            "count": count,
            "errors": error_count,
            "error_pct": error_pct,
            "jmeter_p95_ms": report_p95,
            "jtl_p95_ms": raw_p95,
        }
        if label.startswith("Predict") and max(report_p95, raw_p95) > MAX_P95_MS:
            findings.append(f"{label} P95 {max(report_p95, raw_p95):.2f} ms > {MAX_P95_MS:.0f} ms")

    return {"run": str(run_dir), "passed": not findings, "metrics": metrics, "findings": findings}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing results.jtl and html/statistics.json")
    args = parser.parse_args(argv)
    try:
        result = check_run(args.run_dir)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        result = {"run": str(args.run_dir), "passed": False, "findings": [str(exc)]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
