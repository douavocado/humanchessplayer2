"""Tests for the general premove channel (outside the scramble)."""
from __future__ import annotations

import types
import unittest
from unittest.mock import patch

import chess

from common.clock_conditions import is_ultrabullet_time_control
from common.constants import (
    SCRAMBLE_FULL_PREMOVE_PROB,
    ULTRABULLET_OWN_PLAN_PREMOVE_PROB,
    ULTRABULLET_PREMOVE_PROPENSITY_FLOOR,
    ULTRABULLET_PREMOVE_SAFE_TOLERANCE,
)
from engine_components import premover


class TestUltrabulletPremoveDefaults(unittest.TestCase):
    def test_ultrabullet_channel_is_as_aggressive_as_the_scramble(self):
        self.assertGreaterEqual(
            ULTRABULLET_OWN_PLAN_PREMOVE_PROB, SCRAMBLE_FULL_PREMOVE_PROB
        )
        self.assertGreaterEqual(ULTRABULLET_PREMOVE_PROPENSITY_FLOOR, 1.0)
        self.assertGreater(ULTRABULLET_PREMOVE_SAFE_TOLERANCE, 1.5)

    def test_ultrabullet_time_control_detection(self):
        self.assertTrue(is_ultrabullet_time_control({"base_initial_time": 15}))
        self.assertTrue(is_ultrabullet_time_control({"self_initial_time": 15}))
        self.assertFalse(is_ultrabullet_time_control({"base_initial_time": 30}))
        self.assertFalse(is_ultrabullet_time_control({"self_initial_time": 60}))
        self.assertFalse(is_ultrabullet_time_control(
            {"base_initial_time": 15, "increment_seconds": 1}
        ))
    def test_safe_premove_tolerance_is_loose_from_move_one_in_ultrabullet(self):
        eng_ultra = types.SimpleNamespace(
            input_info={"base_initial_time": 15.0, "self_clock_times": [14.0]}
        )
        eng_bullet = types.SimpleNamespace(
            input_info={"base_initial_time": 60.0, "self_clock_times": [50.0]}
        )
        self.assertEqual(
            premover._scramble_premove_safe_tolerance(eng_ultra),
            ULTRABULLET_PREMOVE_SAFE_TOLERANCE,
        )
        self.assertEqual(
            premover._scramble_premove_safe_tolerance(eng_bullet),
            premover.SCRAMBLE_PREMOVE_SAFE_TOL_BASE,
        )

    def test_follow_on_own_plan_channel_works_outside_scramble_for_fast_games(self):
        board = chess.Board("8/7k/8/8/8/8/6K1/6NR b - - 0 45")
        eng = types.SimpleNamespace(
            log="",
            mood="confident",
            game_premove_sf=0.5,
            input_info={
                "side": chess.WHITE,
                "self_initial_time": 15.0,
                "opp_initial_time": 15.0,
                "self_clock_times": [14.0],
                "opp_clock_times": [14.0],
                "fens": [board.fen()],
                "last_moves": ["g1g2"],
                "self_rating": 2400,
                "opp_rating": 2400,
            },
        )
        with patch.object(premover, "is_time_scramble_frenzy", return_value=False), \
             patch.object(premover, "_find_takeback_premove", return_value=None), \
             patch.object(premover, "get_own_plan_premove", return_value="h1f2") as own, \
             patch.object(premover.np.random, "random", return_value=0.0):
            pm = premover.get_follow_on_premove(
                eng,
                board,
                info_dic={
                    "fens": [board.fen()],
                    "last_moves": ["g1g2"],
                    "self_clock_times": [14.0],
                    "opp_clock_times": [14.0],
                },
                consecutive_count=1,
            )
        self.assertEqual(pm, "h1f2")
        own.assert_called_once()
        self.assertIn("Follow-on own-plan premove", eng.log)

    def test_follow_on_own_plan_skipped_for_slow_time_control(self):
        board = chess.Board("8/7k/P7/8/8/8/6K1/8 b - - 0 45")
        eng = types.SimpleNamespace(
            log="",
            mood="confident",
            game_premove_sf=1.0,
            input_info={
                "side": chess.WHITE,
                "self_initial_time": 180.0,
                "opp_initial_time": 180.0,
                "self_clock_times": [30.0],
                "opp_clock_times": [30.0],
                "fens": [board.fen()],
                "last_moves": ["a5a6"],
                "self_rating": 2400,
                "opp_rating": 2400,
            },
        )
        with patch.object(premover, "is_time_scramble_frenzy", return_value=False), \
             patch.object(premover, "_find_takeback_premove", return_value=None), \
             patch.object(premover, "get_own_plan_premove") as own, \
             patch.object(premover.np.random, "random", return_value=0.0):
            pm = premover.get_follow_on_premove(
                eng,
                board,
                info_dic={
                    "fens": [board.fen()],
                    "last_moves": ["a5a6"],
                    "self_clock_times": [30.0],
                    "opp_clock_times": [30.0],
                },
                consecutive_count=1,
            )
        self.assertIsNone(pm)
        own.assert_not_called()


if __name__ == "__main__":
    unittest.main()
