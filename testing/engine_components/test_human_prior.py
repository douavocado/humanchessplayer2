"""Guards the winning-position-gated soft human-probability prior.

In already-decided winning positions (best_eval >= HUMAN_PRIOR_MIN_EVAL, e.g.
+550..+750cp), Stockfish evals for all winning moves saturate within ~5-10cp of
each other. Without a human prior, random Gaussian noise regularly picked 1-3%
sidelines (Bh4 over Bxd8, h6 over Kxg2, Kg1 over Qe7+). Gating the prior to
best_eval >= HUMAN_PRIOR_MIN_EVAL fixes those flat winning ties while leaving
equal/tactical/losing positions 100% untouched.
"""
import unittest

import numpy as np

from common.constants import (
    HUMAN_PRIOR_MIN_EVAL,
    HUMAN_PRIOR_MIN_LOG_RATIO,
    HUMAN_PRIOR_WEIGHT,
)
from engine_components.human_move_logic import compute_human_prior_adjustments


class TestWinningHumanPrior(unittest.TestCase):

    def test_inactive_below_min_eval(self):
        move_evals = {"e2e4": [HUMAN_PRIOR_MIN_EVAL - 1, 1], "d2d4": [200, 1]}
        raw_probs = {"e2e4": 0.60, "d2d4": 0.05}
        self.assertEqual(compute_human_prior_adjustments(move_evals, raw_probs), {})

    def test_inactive_when_liquidation_active(self):
        move_evals = {"e7d8": [617, 0], "e7h4": [611, 0]}
        raw_probs = {"e7d8": 0.343, "e7h4": 0.034}
        self.assertEqual(
            compute_human_prior_adjustments(move_evals, raw_probs, liq_urgency=0.5),
            {},
        )

    def test_penalises_low_prob_sidelines_in_winning_positions(self):
        # Logged Game 8 Move 33: Bxd8 (34.3%) vs Bh4 (3.4%) at +617cp
        move_evals = {"e7d8": [617, 0], "e7h4": [611, 0]}
        raw_probs = {"e7d8": 0.34259, "e7h4": 0.03445}
        adj = compute_human_prior_adjustments(move_evals, raw_probs)
        self.assertNotIn("e7d8", adj)  # top shortlisted human move gets 0.0
        expected_bh4 = HUMAN_PRIOR_WEIGHT * np.log(0.03445 / 0.34259)
        self.assertAlmostEqual(adj["e7h4"], expected_bh4, places=6)
        self.assertLess(adj["e7h4"], -30.0)

    def test_caps_penalty_at_min_log_ratio(self):
        # Logged Move 52: Kxg2 (79.5%) vs h6 (0.95%) -> ratio < exp(-3.5)
        move_evals = {"g3g2": [552, 2], "h7h6": [547, 2]}
        raw_probs = {"g3g2": 0.79534, "h7h6": 0.00955}
        adj = compute_human_prior_adjustments(move_evals, raw_probs)
        self.assertNotIn("g3g2", adj)
        self.assertAlmostEqual(
            adj["h7h6"],
            HUMAN_PRIOR_WEIGHT * HUMAN_PRIOR_MIN_LOG_RATIO,
            places=6,
        )

    def test_zero_weight_disables(self):
        move_evals = {"e7d8": [617, 0], "e7h4": [611, 0]}
        raw_probs = {"e7d8": 0.343, "e7h4": 0.034}
        self.assertEqual(
            compute_human_prior_adjustments(move_evals, raw_probs, weight=0.0),
            {},
        )


if __name__ == "__main__":
    unittest.main()
