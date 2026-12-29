from copy import deepcopy
from datetime import date, timedelta
import unittest

import numpy as np
import pandas as pd

from src.season_corpus import chronological_partitions, validate_events
from src.season_evaluation import validate_partitions, clean_shots, fit_models


class SeasonIsolationTests(unittest.TestCase):
    def test_complete_temporal_split_keeps_every_match_in_one_partition(self):
        matches = [
            {"match_id": i + 1, "match_date": str(date(2015, 1, 1) + timedelta(days=i)), "kick_off": "15:00"}
            for i in range(380)
        ]
        split = chronological_partitions(matches[::-1])
        validate_partitions(split, range(1, 381))
        self.assertEqual([len(split[name + "_match_ids"]) for name in ["train", "calibration", "test"]], [243, 61, 76])
        self.assertLess(max(split["train_match_ids"]), min(split["calibration_match_ids"]))
        self.assertLess(max(split["calibration_match_ids"]), min(split["test_match_ids"]))
        split["calibration_match_ids"][0] = split["test_match_ids"][0]
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_partitions(split, range(1, 381))

    def test_duplicate_fixture_catalogues_are_rejected(self):
        matches = [{"match_id": 1, "match_date": "2015-01-01"} for _ in range(20)]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            chronological_partitions(matches)

    def test_wrong_match_events_and_duplicate_events_are_rejected(self):
        fixture = {"home_team": {"home_team_id": 1}, "away_team": {"away_team_id": 2}, "home_score": 1, "away_score": 0}
        event = {
            "id": "a",
            "type": {"name": "Shot"},
            "team": {"id": 1},
            "period": 1,
            "location": [110, 40],
            "shot": {"outcome": {"name": "Goal"}},
        }
        self.assertTrue(validate_events([event], fixture)["score_reconciles"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_events([event, event], fixture)
        wrong = deepcopy(event)
        wrong["team"]["id"] = 9
        with self.assertRaisesRegex(ValueError, "team"):
            validate_events([wrong], fixture)

    def test_own_goals_are_reconciled_separately_from_shot_goals(self):
        fixture = {"home_team": {"home_team_id": 1}, "away_team": {"away_team_id": 2}, "home_score": 1, "away_score": 0}
        own = {"id": "own", "type": {"name": "Own Goal Against"}, "team": {"id": 2}, "period": 1}
        result = validate_events([own], fixture)
        self.assertEqual(result["shot_goals"], 0)
        self.assertEqual(result["own_goals_against"], 1)
        self.assertTrue(result["score_reconciles"])

    def test_invalid_geometry_is_not_silently_fed_to_the_model(self):
        rows = pd.DataFrame(
            {
                "distance_to_goal": [10, np.inf, 20, 30],
                "shot_angle_deg": [20] * 4,
                "is_header": [0] * 4,
                "is_penalty": [0] * 4,
                "x": [110, 110, 121, 90],
                "y": [40] * 4,
                "is_goal": [1, 0, 0, 0],
                "match_id": [1, 2, 3, 4],
            }
        )
        self.assertEqual(clean_shots(rows).match_id.tolist(), [1, 4])

    def test_calibration_cannot_refit_or_overlap_the_base_training(self):
        rows = pd.DataFrame(
            {
                "distance_to_goal": [5, 10, 20, 30] * 10,
                "shot_angle_deg": [60, 40, 20, 10] * 10,
                "is_header": [0, 0, 1, 0] * 10,
                "is_penalty": [0] * 40,
                "is_goal": [1, 0, 0, 0] * 10,
                "match_id": [1] * 20 + [2] * 20,
            }
        )
        base, calibrated = fit_models(rows.iloc[:20], rows.iloc[20:])
        self.assertTrue(np.isfinite(calibrated.predict_proba(rows.iloc[20:][base.feature_names_in_])).all())
        np.testing.assert_array_equal(
            base[-1].coef_, calibrated.calibrated_classifiers_[0].estimator.estimator[-1].coef_
        )
        with self.assertRaisesRegex(ValueError, "disjoint"):
            fit_models(rows.iloc[:20], rows.iloc[:20])


if __name__ == "__main__":
    unittest.main()
