import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.artifacts import load_verified_report


class ArtifactIntegrityTests(unittest.TestCase):
    def test_every_match_requires_a_fresh_event_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            event = root / "1.json"
            event.write_text("[]", encoding="utf-8")
            report = {"match_ids": [1], "event_files_sha256": {"1": hashlib.sha256(event.read_bytes()).hexdigest()}}
            path = root / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertIsNotNone(load_verified_report(path, root, [1]))
            report["event_files_sha256"] = {}
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertIsNone(load_verified_report(path, root, [1]))
            event.write_text("[{}]", encoding="utf-8")
            report["event_files_sha256"] = {"1": hashlib.sha256(b"[]").hexdigest()}
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertIsNone(load_verified_report(path, root, [1]))

    def test_model_hash_and_match_inventory_must_agree(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "1.json").write_bytes(b"[]")
            model = root / "model.bin"
            model.write_bytes(b"model")
            report = {"matches": [{"match_id": 1}], "event_files_sha256": {"1": hashlib.sha256(b"[]").hexdigest()},
                      "deployment_model": {"sha256": hashlib.sha256(b"model").hexdigest()}}
            path = root / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertIsNotNone(load_verified_report(path, root, [1], model))
            self.assertIsNone(load_verified_report(path, root, [1, 2], model))
            model.write_bytes(b"different model")
            self.assertIsNone(load_verified_report(path, root, [1], model))
