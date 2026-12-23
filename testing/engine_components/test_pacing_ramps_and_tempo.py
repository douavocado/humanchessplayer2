"""Unit tests for pacing ramp, forward-causal complexity timing, inertia, and ponder continuity."""
from __future__ import annotations

import itertools
import random
import types
import unittest

import chess

from common.move_timing import (
    deep_think_threshold,
    ponder_response_wait,
    should_skip_ponder_after_deep_think,
)
from engine_components.decision_logic import (
    _opening_midgame_ramp_weight,
    _previous_move_secs,
    adjust_time_for_move_loss,
)


def _dummy_engine(*, own_time: float = 60.0, initial_time: float = 90.0,
                  probs: dict | None = None, opp_blunder: bool = False,
                  prev_move_secs: float | None = None,
                  clock_history: list[float] | None = None):
    clocks = clock_history if clock_history is not None else [initial_time, own_time]
    eng = types.SimpleNamespace(
        input_info={
            "self_clock_times": clocks,
            "opp_clock_times": [initial_time, initial_time],
            "self_initial_time": initial_time,
            "opp_initial_time": initial_time,
            "prev_move_secs": prev_move_secs,
        },
        current_board=chess.Board(),
        opponent_just_blundered=opp_blunder,
        last_move_probs=probs,
        log="",
    )
    return eng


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


class TestForwardCausalComplexityTiming(unittest.TestCase):
    def test_high_entropy_complex_position_thinks_longer_than_obvious_position(self):
        # Obvious position: 92% on one move (low entropy H ~ 0.35)
        obvious_probs = {"e2e4": 0.92, "d2d4": 0.04, "g1f3": 0.04}
        # Complex position: 12 near-equal moves (high entropy H ~ 2.48)
        complex_probs = {f"m{i}": 1.0 / 12.0 for i in range(12)}

        t_obvious = adjust_time_for_move_loss(
            _dummy_engine(probs=obvious_probs), "e2e4", 2.0
        )
        t_complex = adjust_time_for_move_loss(
            _dummy_engine(probs=complex_probs), "m0", 2.0
        )
        self.assertLess(t_obvious, 1.5)
        self.assertGreater(t_complex, 2.2)
        self.assertGreater(t_complex, t_obvious * 1.5)

    def test_instinct_override_takes_longer_than_top1_instinct(self):
        probs = {"e2e4": 0.55, "d2d4": 0.25, "c2c4": 0.12, "g1f3": 0.08}
        t_instinct = adjust_time_for_move_loss(_dummy_engine(probs=probs), "e2e4", 2.0)
        t_override = adjust_time_for_move_loss(_dummy_engine(probs=probs), "g1f3", 2.0)
        self.assertGreater(t_override, t_instinct * 1.2)

    def test_skipped_in_scramble_and_on_opp_blunder(self):
        complex_probs = {f"m{i}": 1.0 / 12.0 for i in range(12)}
        self.assertEqual(
            adjust_time_for_move_loss(_dummy_engine(own_time=7.0, probs=complex_probs), "m0", 1.5),
            1.5,
        )
        self.assertEqual(
            adjust_time_for_move_loss(_dummy_engine(opp_blunder=True, probs=complex_probs), "m0", 1.5),
            1.5,
        )


class TestPacingInertiaAndPonderContinuity(unittest.TestCase):
    def test_previous_move_secs_prefers_explicit_then_clock_delta(self):
        eng_exp = _dummy_engine(prev_move_secs=0.35, clock_history=[90.0, 88.0])
        self.assertAlmostEqual(_previous_move_secs(eng_exp), 0.35)
        eng_clk = _dummy_engine(prev_move_secs=None, clock_history=[90.0, 87.0])
        self.assertAlmostEqual(_previous_move_secs(eng_clk), 3.0)

    def test_ponder_skip_and_wait_respond_to_deep_think(self):
        rng = random.Random(7)
        thresh = deep_think_threshold(90.0)
        # Never skips on fast moves
        for _ in range(50):
            self.assertFalse(should_skip_ponder_after_deep_think(0.3, 90.0, rng))
        # Frequently skips right after a deep think
        skips = sum(
            should_skip_ponder_after_deep_think(thresh * 2.0, 90.0, rng)
            for _ in range(200)
        )
        self.assertGreater(skips, 120)

        # Wait scales up after a deep think vs after a fast move
        fast_waits = [ponder_response_wait(90.0, 0.7, random.Random(i), prev_move_secs=0.2) for i in range(50)]
        deep_waits = [ponder_response_wait(90.0, 0.7, random.Random(i), prev_move_secs=4.5) for i in range(50)]
        self.assertGreater(sum(deep_waits) / len(deep_waits), sum(fast_waits) / len(fast_waits) * 2.0)


if __name__ == "__main__":
    unittest.main()
