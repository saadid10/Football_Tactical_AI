import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.artifacts import load_verified_cross_competition_report, load_verified_report, resolve_report_path


class ArtifactIntegrityTests(unittest.TestCase):
    def test_historical_windows_paths_resolve_without_escaping_project(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / "models" / "model.joblib"
            model.parent.mkdir()
            model.write_bytes(b"frozen model")
            self.assertEqual(resolve_report_path(root, r"models\model.joblib"), model)
            self.assertEqual(resolve_report_path(root, "models/model.joblib"), model)
            for unsafe in (r"..\outside.joblib", r"C:\outside.joblib", "/outside.joblib"):
                with self.subTest(unsafe=unsafe), self.assertRaises(ValueError):
                    resolve_report_path(root, unsafe)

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
            report = {
                "matches": [{"match_id": 1}],
                "event_files_sha256": {"1": hashlib.sha256(b"[]").hexdigest()},
                "deployment_model": {"sha256": hashlib.sha256(b"model").hexdigest()},
            }
            path = root / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertIsNotNone(load_verified_report(path, root, [1], model))
            self.assertIsNone(load_verified_report(path, root, [1, 2], model))
            model.write_bytes(b"different model")
            self.assertIsNone(load_verified_report(path, root, [1], model))

    def test_report_match_id_cannot_escape_event_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            events = root / "events"
            events.mkdir()
            outside = root / "outside.json"
            outside.write_bytes(b"[]")
            report = {
                "match_ids": ["../outside"],
                "event_files_sha256": {"../outside": hashlib.sha256(outside.read_bytes()).hexdigest()},
            }
            path = root / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertIsNone(load_verified_report(path, events, ["../outside"]))

    def test_cross_competition_report_requires_matching_hashes_and_parity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src_file = root / "artifact.json"
            src_file.write_text("{}", encoding="utf-8")
            report_path = root / "transfer.json"
            report = {
                "status": "exploratory_cross_competition_transfer",
                "input_sha256": {"artifact.json": hashlib.sha256(src_file.read_bytes()).hexdigest()},
                "transfers": [
                    {
                        "data_integrity": {"disjoint": True},
                        "source_model_native_inference_parity": {"verified": True},
                        "target_model_native_inference_parity": {"verified": True},
                    }
                ],
            }
            report_path.write_text(json.dumps(report), encoding="utf-8")
            loaded, err = load_verified_cross_competition_report(report_path, root)
            self.assertIsNotNone(loaded)
            self.assertIsNone(err)

            tampered = dict(report, input_sha256={"artifact.json": "badhash"})
            report_path.write_text(json.dumps(tampered), encoding="utf-8")
            loaded, err = load_verified_cross_competition_report(report_path, root)
            self.assertIsNone(loaded)
            self.assertIn("changé", err)

            bad_parity = dict(
                report,
                transfers=[
                    {
                        "data_integrity": {"disjoint": True},
                        "source_model_native_inference_parity": {"verified": False},
                        "target_model_native_inference_parity": {"verified": True},
                    }
                ],
            )
            report_path.write_text(json.dumps(bad_parity), encoding="utf-8")
            loaded, err = load_verified_cross_competition_report(report_path, root)
            self.assertIsNone(loaded)
            self.assertIn("échoué", err)

    def test_cross_competition_accepts_historical_backslashes_and_rejects_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "reports" / "shot.csv"
            source.parent.mkdir()
            source.write_bytes(b"id,is_goal\r\n1,0\r\n")
            report = {
                "status": "exploratory_cross_competition_transfer",
                "input_sha256": {r"reports\shot.csv": hashlib.sha256(source.read_bytes()).hexdigest()},
                "transfers": [
                    {
                        "data_integrity": {"disjoint": True},
                        "source_model_native_inference_parity": {"verified": True},
                        "target_model_native_inference_parity": {"verified": True},
                    }
                ],
            }
            report_path = root / "transfer.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            loaded, error = load_verified_cross_competition_report(report_path, root)
            self.assertIsNone(error)
            self.assertIsNotNone(loaded)
            report["input_sha256"] = {r"..\outside.csv": hashlib.sha256(source.read_bytes()).hexdigest()}
            report_path.write_text(json.dumps(report), encoding="utf-8")
            loaded, error = load_verified_cross_competition_report(report_path, root)
            self.assertIsNone(loaded)
            self.assertIn("inside the project", error)
