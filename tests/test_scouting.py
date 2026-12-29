import io
import json
import unittest

import numpy as np
import pandas as pd

from src.scouting import STYLE_FEATURES, aggregate_events, iter_json_array, similar_players, load_scouting_bundle
from src.wyscout_loader import decode_wyscout_text, load_wyscout_players, load_wyscout_teams


class ScoutingTests(unittest.TestCase):
    def test_generated_profiles_and_clusters_are_consistent(self):
        from pathlib import Path
        import joblib

        root = Path(__file__).resolve().parents[1]
        if not (root / "reports/scouting_model.json").is_file() or not (root / "wyscout_data/players.json").is_file():
            self.skipTest("Run python -m scripts.setup_project --download-data && python -m scripts.build_scouting.")
        bundle = load_scouting_bundle(root)
        self.assertIsNotNone(bundle)
        profiles, metadata = bundle
        self.assertTrue(profiles.role.ne("Goalkeeper").all())
        self.assertTrue((profiles.events >= metadata["min_events"]).all())
        self.assertTrue((profiles.observed_matches >= metadata["min_matches"]).all())
        model = joblib.load(root / "models/scouting_style.joblib")
        scaled = model["scaler"].transform(profiles[STYLE_FEATURES])
        np.testing.assert_array_equal(model["kmeans"].predict(scaled), profiles.cluster)
        self.assertFalse(profiles.profile_id.duplicated().any())

    def test_json_stream_handles_arbitrary_chunk_boundaries(self):
        values = [{"name": 'A } " B', "nested": [{"tag": 1801}]}, 123456, [], True, "é"]
        raw = json.dumps(values, ensure_ascii=False)
        for chunk in [1, 2, 7, 100]:
            self.assertEqual(list(iter_json_array(io.StringIO(raw), chunk)), values)
        for malformed in ["[{},]", "[{} {}]", "[{}", "{}", "[] garbage"]:
            with self.assertRaises(ValueError):
                list(iter_json_array(io.StringIO(malformed), 2))

    def test_profile_denominators_and_unknown_accuracy(self):
        events = []
        for i, accurate in enumerate([True, False]):
            events.append(
                {
                    "playerId": 1,
                    "teamId": 5,
                    "matchId": 10,
                    "matchPeriod": "1H",
                    "eventName": "Pass",
                    "subEventName": "Simple pass",
                    "tags": [{"id": 1801 if accurate else 1802}],
                    "positions": [{"x": 30, "y": 50}, {"x": 50 if accurate else 20, "y": 50}],
                }
            )
        events.append(
            {
                "playerId": 1,
                "teamId": 5,
                "matchId": 10,
                "matchPeriod": "2H",
                "eventName": "Shot",
                "tags": [{"id": 101}],
                "positions": [{"x": 90, "y": 50}],
            }
        )
        events.append(
            {
                "playerId": 2,
                "teamId": 5,
                "matchId": 10,
                "matchPeriod": "1H",
                "eventName": "Pass",
                "tags": [],
                "positions": [{"x": 30, "y": 50}],
            }
        )
        profiles, inventory = aggregate_events(events, "Test")
        first = profiles.set_index("player_id").loc[1]
        self.assertAlmostEqual(first.pass_accuracy, 0.5)
        self.assertAlmostEqual(first.pass_share, 2 / 3)
        self.assertAlmostEqual(first.forward_pass_share, 0.5)
        self.assertAlmostEqual(first.progressive_pass_share, 0.5)
        self.assertEqual(first.shot_goals, 1)
        self.assertEqual(first.observed_matches, 1)
        self.assertTrue(np.isnan(profiles.set_index("player_id").loc[2].pass_accuracy))
        self.assertEqual(inventory["events_read"], 4)

    def test_similarity_excludes_same_player_in_all_competitions(self):
        profiles = pd.DataFrame(
            {
                "profile_id": ["A:1", "B:1", "A:2", "A:3"],
                "player_id": [1, 1, 2, 3],
                "cluster": [0, 0, 0, 1],
                "x": [1.0, 1.0, 0.9, -1.0],
                "y": [0.0, 0.0, 0.1, 0.0],
            }
        )
        metadata = {"features": ["x", "y"], "mean": [0, 0], "scale": [1, 1]}
        result = similar_players(profiles, metadata, "A:1")
        self.assertEqual(result.player_id.tolist(), [2, 3])
        self.assertLess(result.iloc[1].cosine_similarity, 0)
        self.assertEqual(similar_players(profiles, metadata, "A:1", same_cluster=True).player_id.tolist(), [2])

    def test_decode_wyscout_text_handles_literal_unicode_escapes(self):
        from pathlib import Path

        self.assertEqual(decode_wyscout_text(r"I. Konat\u00e9"), "I. Konaté")
        self.assertEqual(decode_wyscout_text(r"M. \u00d6zil"), "M. Özil")
        self.assertEqual(decode_wyscout_text("Éric Bailly"), "Éric Bailly")
        self.assertIsNone(decode_wyscout_text(None))
        root = Path(__file__).resolve().parents[1]
        if (root / "wyscout_data" / "players.json").is_file():
            players = load_wyscout_players()
            self.assertFalse(players["short_name"].astype(str).str.contains(r"\\u", regex=True).any())
        if (root / "wyscout_data" / "teams.json").is_file():
            teams = load_wyscout_teams()
            self.assertFalse(teams["team_name"].astype(str).str.contains(r"\\u", regex=True).any())
