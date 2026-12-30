"""Confirm the legacy verifier reports missing optional raw corpora honestly."""

import runpy

import pytest


def test_legacy_verifier_reports_missing_optional_data(capsys):
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("scripts.verify_project", run_name="__main__")
    output = capsys.readouterr().out
    assert "RESULTAT FINAL" in output
    assert "PASS :" in output and "FAIL :" in output
    assert "DONNEES STATSBOMB" in output
    assert exc.value.code > 0  # The optional raw provider corpus is not installed.
