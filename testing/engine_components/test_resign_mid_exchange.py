"""Regression: decide_resign must not resign mid-exchange before a recapture.

Incident 2026-12-18 00:14:12 (Game 1, move 36): after White played 36. Rxd6
initiating a rook trade in ``8/p4p2/1p1Rrk2/3P1p1p/3R1K2/7P/PP3PP1/8 b - - 0 36``,
Black's forced recapture 36... Rxd6 leaves a normal rook endgame down only one
pawn (material diff 1.0). Because decide_resign measured static board material
before recapturing, it saw a temporary 6.5-point deficit (> 5) and resigned on
Black's turn instead of recapturing.
"""

import types
import unittest

import chess

from engine_components.simple_decisions import decide_resign


def _fake_engine(fen: str, side: bool, win_prob: float, pv_ucis: list[str] | None):
    board = chess.Board(fen)
    analysis = (
        [{"pv": [chess.Move.from_uci(u) for u in pv_ucis]}]
        if pv_ucis is not None
        else None
    )
    return types.SimpleNamespace(
        log="",
        analytics_updated=True,
        current_board=board,
        input_info={
            "side": side,
            "self_clock_times": [29],
            "opp_clock_times": [24],
            "self_initial_time": 60,
        },
        lucas_analytics={"win_prob": win_prob},
        stockfish_analysis=analysis,
    )


class TestResignMidExchange(unittest.TestCase):
    def test_does_not_resign_before_forced_rook_recapture(self):
        # Exact logged position from 2026-12-18 00:14:12 Game 1, move 36
        fen = "8/p4p2/1p1Rrk2/3P1p1p/3R1K2/7P/PP3PP1/8 b - - 0 36"
        eng = _fake_engine(fen, side=chess.BLACK, win_prob=0.0019, pv_ucis=["e6d6", "f4g3"])
        self.assertFalse(decide_resign(eng))

    def test_still_resigns_when_opponent_recaptures_back(self):
        # White's d4 rook defends d6, so after e6d6 d4d6 Black is still down a full rook + pawn
        fen = "8/p4p2/1p1Rrk2/5p1p/3R1K2/7P/PP3PP1/8 b - - 0 36"
        eng = _fake_engine(fen, side=chess.BLACK, win_prob=0.0005, pv_ucis=["e6d6", "d4d6"])
        self.assertTrue(decide_resign(eng))

    def test_still_resigns_when_genuinely_down_a_rook_on_quiet_pv(self):
        fen = "8/p4p2/1p3k2/3P1p1p/3R1K2/7P/PP3PP1/8 b - - 0 36"
        eng = _fake_engine(fen, side=chess.BLACK, win_prob=0.0005, pv_ucis=["f6e7"])
        self.assertTrue(decide_resign(eng))

    def test_handles_missing_stockfish_analysis_gracefully(self):
        fen = "8/p4p2/1p3k2/3P1p1p/3R1K2/7P/PP3PP1/8 b - - 0 36"
        eng = _fake_engine(fen, side=chess.BLACK, win_prob=0.0005, pv_ucis=None)
        self.assertTrue(decide_resign(eng))


if __name__ == "__main__":
    unittest.main()
