"""Tests for the general premove channel defaults and short-TC opening pace."""
from __future__ import annotations

import types
import unittest

import chess
import numpy as np

from common.constants import (
    GENERAL_OWN_PLAN_PREMOVE_PROB,
    GENERAL_PREMOVE_MAX_INITIAL_SECONDS,
    GENERAL_PREMOVE_PROPENSITY_FLOOR,
    SCRAMBLE_FULL_PREMOVE_PROB,
    SHORT_TC_OPENING_MAX_PLY,
)
from engine_components import decision_logic

_OPENING_MOVES = [
    "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6",
    "b5a4", "g8f6", "e1g1", "f8e7", "f1e1", "b7b5",
    "a4b3", "d7d6", "c2c3", "e8g8", "h2h3", "c6a5",
    "b3c2", "c7c5", "d2d4", "d8c7", "b1d2", "c5d4",
    "c3d4", "c8b7", "d2f1", "a8c8",
]


def _stub_engine(board: chess.Board, *, initial_time: float = 15.0, quickness: float = 4.5):
    eng = types.SimpleNamespace(
        stockfish_engine=None,
        log="",
        quickness=quickness,
        mood="cocky",
        sharpness=0.15,
        ambiguity=2,
        ambiguity_forced_snap_delta=0.12,
        ambiguity_messy_snap_delta=0.12,
        game_snap_gate=0.75,
        game_premove_sf=1.5,
        game_scramble_skill=0.85,
        midgame_premove_veto_p=1.0,
        opponent_just_blundered=False,
        just_blundered=False,
        current_board=board,
        stockfish_analysis=[],
        input_info={
            "side": chess.WHITE,
            "self_initial_time": initial_time,
            "opp_initial_time": initial_time,
            "self_clock_times": [initial_time - 1.0],
            "opp_clock_times": [initial_time - 1.0],
            "last_moves": [],
            "fens": [],
            "self_rating": 2400,
            "opp_rating": 2400,
        },
    )
    return eng


def _board_at_ply(ply: int) -> chess.Board:
    board = chess.Board()
    for uci in _OPENING_MOVES[:ply]:
        board.push_uci(uci)
    return board


class TestGeneralPremoveDefaults(unittest.TestCase):
    def test_general_channel_is_as_aggressive_as_the_scramble(self):
        self.assertGreaterEqual(GENERAL_OWN_PLAN_PREMOVE_PROB, SCRAMBLE_FULL_PREMOVE_PROB)
        self.assertGreaterEqual(GENERAL_PREMOVE_PROPENSITY_FLOOR, 1.0)
        self.assertGreaterEqual(GENERAL_PREMOVE_MAX_INITIAL_SECONDS, 60.0)


class TestShortTCOpeningPace(unittest.TestCase):
    def _time(self, board, *, enable_scale: bool) -> tuple[float, str]:
        eng = _stub_engine(board)
        old = decision_logic.SHORT_TC_OPENING_BASE_TIME_SCALE
        if not enable_scale:
            decision_logic.SHORT_TC_OPENING_BASE_TIME_SCALE = 1.0
        try:
            np.random.seed(0)
            t = decision_logic.get_time_taken(eng, obvious=False, human_filters=True)
        finally:
            decision_logic.SHORT_TC_OPENING_BASE_TIME_SCALE = old
        return t, eng.log

    def test_opening_plies_are_compressed_for_short_controls(self):
        board = _board_at_ply(12)
        self.assertLessEqual(board.ply(), SHORT_TC_OPENING_MAX_PLY)
        with_scale, log = self._time(board, enable_scale=True)
        without_scale, _ = self._time(board, enable_scale=False)
        self.assertIn("Short-TC opening pace scale", log)
        self.assertLess(with_scale, without_scale * 0.75)

    def test_later_plies_keep_full_quickness(self):
        board = _board_at_ply(24)
        self.assertGreater(board.ply(), SHORT_TC_OPENING_MAX_PLY)
        with_scale, log = self._time(board, enable_scale=True)
        without_scale, _ = self._time(board, enable_scale=False)
        self.assertNotIn("Short-TC opening pace scale", log)
        self.assertAlmostEqual(with_scale, without_scale, places=6)


if __name__ == "__main__":
    unittest.main()
