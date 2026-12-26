from __future__ import annotations

import types
import unittest

import chess
from common.board_information import practical_bait_move_info
from common.clock_conditions import (
    is_time_scramble_frenzy,
    scramble_urgency,
    time_scramble_threshold_seconds,
)
from engine_components.human_search import _scan_bait_candidates


def _info(own, opp, initial=60.0, fullmove=1, side="w"):
    fen = f"8/8/8/8/8/8/8/K6k {side} - - 0 {fullmove}"
    return types.SimpleNamespace(input_info={
        "self_clock_times": [own],
        "opp_clock_times": [opp],
        "self_initial_time": initial,
        "opp_initial_time": initial,
        "fens": [fen],
    })


class TestTimeScrambleConditions(unittest.TestCase):
    def test_both_clocks_low_is_condition_not_time_control(self):
        self.assertTrue(is_time_scramble_frenzy(_info(14.9, 14.8, 15.0)))
        self.assertTrue(is_time_scramble_frenzy(_info(5.0, 9.0, 60.0)))
        self.assertFalse(is_time_scramble_frenzy(_info(5.0, 20.0, 60.0)))
        self.assertFalse(is_time_scramble_frenzy(_info(30.0, 30.0, 60.0)))
        self.assertFalse(is_time_scramble_frenzy({"self_clock_times": [5.0]}))
        self.assertTrue(is_time_scramble_frenzy({"self_clock_times": [5.0], "opp_clock_times": [4.0]}))

    def test_threshold_scales_with_expected_moves_left(self):
        # 15+0 move 1: ~37 moves left -> full 15s scramble threshold.
        start = _info(14.0, 14.0, initial=15.0, fullmove=1)
        self.assertAlmostEqual(time_scramble_threshold_seconds(start), 15.0, places=2)
        # Same starting clock late in the game: far fewer moves left -> lower threshold.
        late15 = _info(8.0, 8.0, initial=15.0, fullmove=25)
        t_late15 = time_scramble_threshold_seconds(late15)
        self.assertLess(t_late15, 10.0)
        self.assertGreater(t_late15, 2.0)
        self.assertFalse(is_time_scramble_frenzy(late15))
        self.assertTrue(is_time_scramble_frenzy(_info(3.0, 3.0, initial=15.0, fullmove=25)))
        # 60+0 when both clocks first drop low late in the game: threshold is
        # much lower than the ultrabullet start threshold.
        late60 = _info(5.0, 5.0, initial=60.0, fullmove=30)
        t_late60 = time_scramble_threshold_seconds(late60)
        self.assertLess(t_late60, t_late15)
        self.assertFalse(is_time_scramble_frenzy(late60))
        self.assertTrue(is_time_scramble_frenzy(_info(2.5, 2.5, initial=60.0, fullmove=30)))
        # Floor keeps flag-race moments counted as scramble even at move 50+.
        very_late = _info(2.0, 2.0, initial=60.0, fullmove=55)
        self.assertGreaterEqual(time_scramble_threshold_seconds(very_late), 2.0)

    def test_scramble_urgency_gates_opponent_clock_and_both_sides(self):
        self.assertEqual(scramble_urgency(_info(5.0, 20.0), max_clock=12.0), 0.0)
        self.assertEqual(scramble_urgency(_info(20.0, 5.0), max_clock=12.0), 0.0)
        self.assertEqual(scramble_urgency(_info(5.0, 13.0), max_clock=12.0), 0.0)
        u12 = scramble_urgency(_info(5.0, 12.0), max_clock=12.0, floor_clock=1.0)
        u3 = scramble_urgency(_info(5.0, 3.0), max_clock=12.0, floor_clock=1.0)
        self.assertAlmostEqual(u12, 0.35)
        self.assertGreater(u3, u12)
        self.assertLessEqual(u3, 1.0)

    def test_bait_detector_and_candidate_scan(self):
        board = chess.Board("4k3/8/1r6/4p3/8/2B5/8/4K3 w - - 0 1")
        is_bait, info = practical_bait_move_info(board, chess.Move.from_uci("c3d4"))
        self.assertTrue(is_bait)
        self.assertGreater(info["moved_threat"], 0.0)
        self.assertGreater(info["created_opp_hang"], 0.0)
        self.assertFalse(practical_bait_move_info(board, chess.Move.from_uci("e1d2"))[0])

        low = _info(6.0, 5.0, 15.0)
        high = _info(25.0, 25.0, 60.0)
        probs = {"c3d4": 0.4, "e1d2": 0.3}
        self.assertEqual(_scan_bait_candidates(low, board, probs), ["c3d4"])
        self.assertEqual(_scan_bait_candidates(high, board, probs), [])


if __name__ == "__main__":
    unittest.main()
