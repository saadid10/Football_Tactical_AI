"""Positive and negative fixtures for the fixed JMeter CI gate."""

import csv
import json

import pytest

from performance.check_results import check_run, main


def synthetic_run(tmp_path, *, xg_elapsed=120, errors=0, drop_last=False):
    report_dir = tmp_path / "html"
    report_dir.mkdir()
    counts = {"Login JWT": 20, "Predict xG": 200, "Predict xT": 200}
    labels = [label for label, count in counts.items() for _ in range(count)]
    if drop_last:
        labels.pop()
    with (tmp_path / "results.jtl").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["label", "elapsed", "success", "responseCode"])
        writer.writeheader()
        for index, label in enumerate(labels):
            failed = index < errors
            writer.writerow(
                {
                    "label": label,
                    "elapsed": xg_elapsed if label == "Predict xG" else 80,
                    "success": str(not failed).lower(),
                    "responseCode": "500" if failed else "200",
                }
            )
    summary = {}
    for label, count in counts.items():
        actual_count = labels.count(label)
        error_count = errors if label == "Login JWT" else 0
        summary[label] = {
            "sampleCount": actual_count,
            "errorCount": error_count,
            "errorPct": 100 * error_count / actual_count if actual_count else 0,
            "pct2ResTime": xg_elapsed if label == "Predict xG" else 80,
        }
    summary["Total"] = {
        "sampleCount": len(labels),
        "errorCount": errors,
        "errorPct": 100 * errors / len(labels),
        "pct2ResTime": xg_elapsed,
    }
    (report_dir / "statistics.json").write_text(json.dumps(summary), encoding="utf-8")
    return tmp_path


def test_gate_passes_complete_fast_run(tmp_path, capsys):
    run = synthetic_run(tmp_path)
    assert check_run(run)["passed"] is True
    assert main([str(run)]) == 0
    assert '"passed": true' in capsys.readouterr().out


def test_gate_rejects_slow_prediction(tmp_path):
    run = synthetic_run(tmp_path, xg_elapsed=501)
    result = check_run(run)
    assert not result["passed"]
    assert any("Predict xG P95" in finding for finding in result["findings"])
    assert main([str(run)]) == 1


def test_gate_rejects_missing_request(tmp_path):
    result = check_run(synthetic_run(tmp_path, drop_last=True))
    assert not result["passed"]
    assert any("Total requests" in finding for finding in result["findings"])


def test_gate_rejects_error_rate_above_one_percent(tmp_path):
    result = check_run(synthetic_run(tmp_path, errors=5))
    assert not result["passed"]
    assert any("error rate" in finding for finding in result["findings"])


def test_gate_rejects_missing_or_invalid_metrics(tmp_path):
    run = synthetic_run(tmp_path)
    summary_path = run / "html" / "statistics.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["Predict xG"]["pct2ResTime"] = float("nan")
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    assert main([str(run)]) == 1


@pytest.mark.parametrize("counter", [200.5, -1, float("nan"), None, True])
def test_gate_rejects_invalid_report_counters(tmp_path, counter):
    run = synthetic_run(tmp_path)
    report = run / "html" / "statistics.json"
    summary = json.loads(report.read_text(encoding="utf-8"))
    summary["Predict xG"]["sampleCount"] = counter
    report.write_text(json.dumps(summary), encoding="utf-8")
    assert main([str(run)]) == 1


def test_gate_rejects_missing_files_and_columns(tmp_path):
    assert main([str(tmp_path)]) == 1
    run = synthetic_run(tmp_path)
    (run / "results.jtl").write_text("label,elapsed,success\nPredict xG,5,true\n", encoding="utf-8")
    assert main([str(run)]) == 1


@pytest.mark.parametrize("bad_value", ["nan", "-1", "not-a-number"])
def test_gate_rejects_invalid_jtl_latencies(tmp_path, bad_value):
    run = synthetic_run(tmp_path)
    jtl = run / "results.jtl"
    text = jtl.read_text(encoding="utf-8")
    jtl.write_text(text.replace("Predict xG,120,true,200", f"Predict xG,{bad_value},true,200", 1), encoding="utf-8")
    assert main([str(run)]) == 1


def test_gate_rejects_inconsistent_jtl_and_statistics(tmp_path):
    run = synthetic_run(tmp_path)
    report = run / "html" / "statistics.json"
    summary = json.loads(report.read_text(encoding="utf-8"))
    summary["Predict xT"]["errorCount"] = 1
    report.write_text(json.dumps(summary), encoding="utf-8")
    result = check_run(run)
    assert not result["passed"]
    assert any("mismatch" in finding for finding in result["findings"])
