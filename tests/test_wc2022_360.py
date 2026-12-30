import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.artifacts import load_verified_report, resolve_report_path
from src.data_loader import ROOT
from src.features_360 import (
    FEATURE_COLUMNS_360,
    extract_360_shot_context,
    point_in_triangle,
)
from src.player_labels import player_label
from src.season_corpus import sha256
from src.season_evaluation import fit_models, metrics, new_baseline_360


class ThreeSixtyFeatureTests(unittest.TestCase):
    def test_point_in_triangle_cone_geometry(self):
        # Shooter at (108, 40) facing posts (120, 36) and (120, 44)
        self.assertTrue(point_in_triangle(114.0, 40.0, 108.0, 40.0, 120.0, 36.0, 120.0, 44.0))
        self.assertFalse(point_in_triangle(114.0, 50.0, 108.0, 40.0, 120.0, 36.0, 120.0, 44.0))
        # Degenerate shot right on goal line should not crash or mark anything inside
        self.assertFalse(point_in_triangle(118.0, 40.0, 120.0, 40.0, 120.0, 36.0, 120.0, 44.0))

    def test_extract_360_shot_context_and_missing_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "three-sixty").mkdir(parents=True)
            frames = [
                {
                    "event_uuid": "s1",
                    "freeze_frame": [
                        {"teammate": True, "actor": True, "keeper": False, "location": [108.0, 40.0]},
                        {"teammate": True, "actor": False, "keeper": False, "location": [110.0, 30.0]},
                        {
                            "teammate": False,
                            "actor": False,
                            "keeper": False,
                            "location": [114.0, 40.0],
                        },  # inside cone, d=6
                        {
                            "teammate": False,
                            "actor": False,
                            "keeper": False,
                            "location": [109.0, 41.0],
                        },  # d=sqrt(2) <= 3
                        {"teammate": False, "actor": False, "keeper": True, "location": [119.0, 40.0]},
                    ],
                }
            ]
            (root / "three-sixty" / "10.json").write_text(json.dumps(frames), encoding="utf-8")
            shots = pd.DataFrame(
                [
                    {"id": "s1", "match_id": 10, "x": 108.0, "y": 40.0},
                    {"id": "s_missing", "match_id": 10, "x": 105.0, "y": 35.0},
                ]
            )
            enriched = extract_360_shot_context(shots, statsbomb_root=root)
            self.assertEqual(enriched["has_360"].tolist(), [1, 0])
            self.assertEqual(enriched.loc[0, "defenders_in_cone"], 1.0)
            self.assertEqual(enriched.loc[0, "opponents_within_3m"], 1.0)
            self.assertAlmostEqual(enriched.loc[0, "nearest_defender_dist"], np.sqrt(2.0))
            self.assertEqual(enriched.loc[0, "gk_in_cone"], 1.0)
            self.assertAlmostEqual(enriched.loc[0, "gk_dist_to_goal"], 1.0)
            self.assertTrue(np.isnan(enriched.loc[1, "defenders_in_cone"]))
            self.assertTrue(np.isnan(enriched.loc[1, "nearest_defender_dist"]))

    def test_360_pipeline_handles_missing_values_without_leakage(self):
        rng = np.random.default_rng(7)
        rows = []
        for match_id in [1, 2, 3, 4]:
            for i in range(15):
                rows.append(
                    {
                        "match_id": match_id,
                        "distance_to_goal": 10.0 + i,
                        "shot_angle_deg": 45.0 - i,
                        "is_header": i % 2,
                        "is_penalty": 0,
                        "defenders_in_cone": np.nan if i == 0 else float(i % 3),
                        "nearest_defender_dist": np.nan if i == 0 else float(1.5 + i * 0.4),
                        "opponents_within_3m": np.nan if i == 0 else float(i % 2),
                        "gk_in_cone": np.nan if i == 1 else 1.0,
                        "gk_dist_to_goal": np.nan if i == 1 else float(rng.uniform(0.5, 4.0)),
                        "is_goal": int(i < 3),
                    }
                )
        df = pd.DataFrame(rows)
        train = df[df.match_id.isin([1, 2])]
        cal = df[df.match_id.isin([3, 4])]
        base, cal_model = fit_models(train, cal, FEATURE_COLUMNS_360, new_baseline_360)
        probs = cal_model.predict_proba(cal[FEATURE_COLUMNS_360])[:, 1]
        self.assertTrue(np.isfinite(probs).all())
        self.assertEqual(base.named_steps["simpleimputer"].n_features_in_, len(FEATURE_COLUMNS_360))

    def test_three_sixty_hash_check_and_player_label_none(self):
        self.assertEqual(player_label(None), "Joueur sans nom")
        self.assertEqual(player_label(float("nan")), "Joueur sans nom")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "events").mkdir()
            (root / "three-sixty").mkdir()
            (root / "events/1.json").write_bytes(b"[]")
            (root / "three-sixty/1.json").write_bytes(b"[]")
            report = {
                "match_ids": [1],
                "event_files_sha256": {"1": hashlib.sha256(b"[]").hexdigest()},
                "three_sixty_files_sha256": {"1": hashlib.sha256(b"[]").hexdigest()},
            }
            rpath = root / "report.json"
            rpath.write_text(json.dumps(report), encoding="utf-8")
            self.assertIsNotNone(
                load_verified_report(rpath, root / "events", [1], three_sixty_directory=root / "three-sixty")
            )
            (root / "three-sixty/1.json").write_bytes(b"[{}]")
            self.assertIsNone(
                load_verified_report(rpath, root / "events", [1], three_sixty_directory=root / "three-sixty")
            )

    def test_exported_wc2022_360_artifacts_reproduce_metrics(self):
        reports_dir = ROOT / "reports/wc_2022"
        report_path = reports_dir / "xg_evaluation.json"
        if not report_path.is_file():
            self.skipTest("WC 2022 360 evaluation not generated yet.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        preds = pd.read_csv(reports_dir / "test_predictions.csv")
        features = pd.read_csv(reports_dir / "shots_features_360.csv")
        self.assertEqual(len(features), report["inventory"]["shots_evaluated"])
        self.assertEqual(len(preds), report["inventory"]["partitions"]["test"]["shots"])
        model = joblib.load(resolve_report_path(ROOT, report["deployment_model"]["path"]))
        held = preds[["id"]].merge(features, on="id", validate="one_to_one")
        np.testing.assert_allclose(
            model.predict_proba(held[FEATURE_COLUMNS_360])[:, 1], preds["logistic_360_sigmoid"], atol=1e-12
        )
        self.assertEqual(
            sha256(resolve_report_path(ROOT, report["deployment_model"]["path"])),
            report["deployment_model"]["sha256"],
        )
        for variant, expected in report["metrics"].items():
            reproduced = metrics(preds["is_goal"], preds[variant])
            for k, v in expected.items():
                self.assertAlmostEqual(v, reproduced[k], places=10)


if __name__ == "__main__":
    unittest.main()
