import unittest

import numpy as np
import pandas as pd

from src.models_xt import grid_cells, prepare_xt_actions, fit_xt, score_xt_moves


class ExpectedThreatTests(unittest.TestCase):
    def actions(self, rows):
        return pd.DataFrame(rows, columns=["type.name", "start_cell", "end_cell", "successful_move", "goal"])

    def test_pitch_edges_and_invalid_coordinates(self):
        cells = grid_cells([0, 120, 119.9, -1, np.nan, 121], [0, 80, 0, 40, 20, 40])
        np.testing.assert_array_equal(cells, [0, 95, 11, -1, -1, -1])

    def test_two_cell_chain_has_known_solution_and_loss_probability(self):
        # A -> B succeeds once, fails once. At B, one of two shots scores.
        actions = self.actions(
            [
                ("Pass", 0, 1, True, False),
                ("Pass", 0, -1, False, False),
                ("Shot", 1, -1, False, True),
                ("Shot", 1, -1, False, False),
            ]
        )
        model = fit_xt(actions, nx=2, ny=1)
        np.testing.assert_allclose(model["values"], [[0.25, 0.5]], atol=1e-9)
        self.assertAlmostEqual(np.sum(model["move_success_transition"][0]), 0.5)
        self.assertLessEqual(model["bellman_residual"], model["tolerance"])
        scored = score_xt_moves(actions, model)
        self.assertEqual(len(scored), 1)
        self.assertAlmostEqual(scored.iloc[0].xt_added, 0.25)

    def test_same_cell_loop_converges_to_analytical_probability(self):
        actions = self.actions(
            [("Carry", 0, 0, True, False), ("Shot", 0, -1, False, True), ("Shot", 0, -1, False, False)]
        )
        model = fit_xt(actions, nx=1, ny=1)
        self.assertAlmostEqual(model["values"][0][0], 0.5, places=8)
        with self.assertRaises(RuntimeError):
            fit_xt(actions, nx=1, ny=1, max_iter=1)

    def test_signed_value_preserves_backward_moves(self):
        actions = self.actions([("Pass", 1, 0, True, False)])
        scored = score_xt_moves(actions, {"values": [[0.1, 0.4]]})
        self.assertAlmostEqual(scored.iloc[0].xt_added, -0.3)

    def test_shootouts_and_unsuccessful_moves_are_not_scored(self):
        events = pd.DataFrame(
            {
                "type.name": ["Shot", "Shot", "Pass", "Carry", "Pass"],
                "period": [5, 1, 1, 1, 1],
                "match_id": [1] * 5,
                "x": [110, 110, 20, 30, 20],
                "y": [40] * 5,
                "shot.outcome.name": ["Goal", "Goal", None, None, None],
                "pass.outcome.name": [None, None, "Incomplete", None, None],
                "pass.end_location": [None, None, [40, 40], None, [121, 40]],
                "carry.end_location": [None, None, None, [50, 40], None],
            }
        )
        actions = prepare_xt_actions(events)
        self.assertEqual(len(actions), 4)
        self.assertEqual(int(actions.goal.sum()), 1)
        self.assertEqual(int(actions.successful_move.sum()), 1)
        model = fit_xt(actions)
        self.assertEqual(model["move_attempts"], 3)
        self.assertEqual(len(score_xt_moves(actions, model)), 1)
        with self.assertRaisesRegex(ValueError, "Pass outcomes"):
            prepare_xt_actions(events.drop(columns="pass.outcome.name"))


if __name__ == "__main__":
    unittest.main()
