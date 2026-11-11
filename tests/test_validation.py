import json
import unittest

import numpy as np
import pandas as pd

from scripts.evaluate_xg import evaluate_grouped, file_sha256, probability_metrics
from src.data_loader import ROOT
from src.models_xg import evaluate_xg_model, train_baseline_xg


class GroupedValidationTests(unittest.TestCase):
    def test_held_out_constant_uses_training_labels_only(self):
        # Different goal rates expose accidentally using held-out labels.
        rows = []
        for match, goals in [(10, 1), (20, 2), (30, 3)]:
            for i in range(4):
                rows.append(dict(match_id=match, distance_to_goal=5 + 10 * i,
                                 shot_angle_deg=50 - 10 * i, is_header=i % 2,
                                 is_penalty=0, is_goal=int(i < goals)))
        report, output, _, _ = evaluate_grouped(pd.DataFrame(rows))
        self.assertEqual(len(output), len(rows))
        self.assertFalse(output.isna().any().any())
        for fold in report["folds"]:
            self.assertTrue(set(fold["train_match_ids"]).isdisjoint(fold["test_match_ids"]))
            actual = output.loc[output.match_id.isin(fold["test_match_ids"]), "constant_train_prevalence"]
            np.testing.assert_allclose(actual, fold["train_goals"] / fold["train_shots"])

    def test_single_class_test_fold_has_defined_probability_metrics(self):
        result = probability_metrics(np.array([0, 0]), np.array([0.2, 0.3]))
        self.assertIsNone(result["roc_auc"])
        self.assertTrue(np.isfinite(result["log_loss"]))
        X = pd.DataFrame({"x": [0, 1, 2, 3]})
        model = train_baseline_xg(X, pd.Series([0, 0, 1, 1]))
        metrics, _ = evaluate_xg_model(model, X.iloc[:2], pd.Series([0, 0]))
        self.assertTrue(np.isfinite(metrics["log_loss"]))

    def test_exported_predictions_reproduce_published_metrics(self):
        report = json.loads((ROOT / "reports/xg_evaluation.json").read_text(encoding="utf-8"))
        predictions = pd.read_csv(ROOT / "reports/xg_oof_predictions.csv")
        self.assertEqual(len(predictions), report["inventory"]["shots_evaluated"])
        self.assertFalse(predictions.duplicated(["match_id", "id"]).any())
        held_out = []
        for fold in report["folds"]:
            self.assertTrue(set(fold["train_match_ids"]).isdisjoint(fold["test_match_ids"]))
            held_out.extend(fold["test_match_ids"])
        self.assertCountEqual(held_out, predictions.match_id.unique().tolist())
        for variant, expected in report["metrics"].items():
            measured = probability_metrics(predictions.is_goal, predictions[variant])
            for metric in expected:
                self.assertAlmostEqual(expected[metric], measured[metric], places=10)
        self.assertEqual(file_sha256(ROOT / report["deployment_model"]["path"]), report["deployment_model"]["sha256"])


if __name__ == "__main__":
    unittest.main()
