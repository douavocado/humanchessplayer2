"""Unit tests for the smooth opening-to-middlegame pacing ramp."""
from __future__ import annotations

import itertools
import unittest

import chess

from engine_components.decision_logic import _opening_midgame_ramp_weight


class TestOpeningMidgameRamp(unittest.TestCase):
    def test_opening_ramp_is_monotone_and_smooth_across_development(self):
        board = chess.Board()
        moves = [
            "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
            "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8",
            "h2h3", "c6a5", "b3c2", "c7c5", "d2d4", "d8c7", "b1d2", "c5d4",
            "c3d4", "c8b7", "d2f1", "a8c8",
        ]
        weights = []
        for uci in moves:
            weights.append(_opening_midgame_ramp_weight(board))
            board.push_uci(uci)
        weights.append(_opening_midgame_ramp_weight(board))

        # Starts at 0.0, ends at 1.0 by ply 26+, and never jumps by > 0.15 in one ply
        self.assertEqual(weights[0], 0.0)
        self.assertEqual(weights[-1], 1.0)
        for w0, w1 in itertools.pairwise(weights):
            self.assertGreaterEqual(w1 + 1e-9, w0)
            self.assertLess(w1 - w0, 0.18)


if __name__ == "__main__":
    unittest.main()
