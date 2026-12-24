"""Tests for the widened takeback-premove net.

The old candidate filter (`victim_value - attacker_value > -0.6`) skipped
captures where the opponent's moving piece was worth more than the piece it
took (Nxe4 or Rxa2 on a defended pawn/unit). Since a recapture premove is
queued only for the capture square itself, it is automatically cancelled when
the opponent plays anything else; the real safety gate is that the
recapture must be Stockfish's top move. These tests pin the widened candidate
list, the post-capture recapture prefilter, and the relaxed best-move margin.
"""
from __future__ import annotations

import unittest

import chess
import chess.engine

from common.board_information import check_best_takeback_exists
from engine_components.premover import _takeback_capture_candidates


class _StubAnalysisEngine:
    def __init__(self, top_cp: int, second_cp: int, best_uci: str):
        self._top = top_cp
        self._second = second_cp
        self._best_uci = best_uci

    def analyse(self, board, limit=None, multipv=2):
        turn = board.turn
        return [
            {
                "score": chess.engine.PovScore(chess.engine.Cp(self._top), turn),
                "pv": [chess.Move.from_uci(self._best_uci)],
            },
            {
                "score": chess.engine.PovScore(chess.engine.Cp(self._second), turn),
                "pv": [next(iter(board.legal_moves))],
            },
        ]


class TestTakebackCaptureCandidates(unittest.TestCase):
    # Black Nf6 can take the defended white e4 pawn; d3xe4 is a legal
    # recapture. victim 1 - attacker 3 = -2, which the old filter rejected.
    WIDENED_FEN = "4k3/8/5n2/8/4P3/3P4/8/4K3 b - - 0 1"

    def test_includes_favourable_opponent_capture_that_leaves_recapture(self):
        board = chess.Board(self.WIDENED_FEN)
        candidates = _takeback_capture_candidates(board, chess.WHITE)
        self.assertIn(chess.Move.from_uci("f6e4"), candidates)

    def test_skips_capture_with_no_legal_recapture(self):
        # Same knight capture, but no d3 pawn defending e4.
        board = chess.Board("4k3/8/5n2/8/4P3/8/8/4K3 b - - 0 1")
        candidates = _takeback_capture_candidates(board, chess.WHITE)
        self.assertNotIn(chess.Move.from_uci("f6e4"), candidates)

    def test_candidates_are_ordered_by_opponent_attractiveness(self):
        # Black can take a queen (Rxa5, victim 9 - attacker 5 = +4) or a pawn
        # (Nxe4, victim 1 - attacker 3 = -2); the queen capture comes first.
        board = chess.Board(
            "r3k3/8/5n2/Q7/1P2P3/3P4/8/4K3 b - - 0 1"
        )
        candidates = _takeback_capture_candidates(board, chess.WHITE)
        self.assertEqual(candidates[0].to_square, chess.A5)
        self.assertIn(chess.E4, [m.to_square for m in candidates])


class TestRelaxedTakebackMargin(unittest.TestCase):
    FEN = "4k3/8/5n2/8/4P3/3P4/8/4K3 b - - 0 1"

    def test_accepts_takeback_best_by_small_margin(self):
        prev = chess.Board(self.FEN)
        stub = _StubAnalysisEngine(top_cp=50, second_cp=40, best_uci="d3e4")
        exists, move_uci = check_best_takeback_exists(
            prev, "f6e4", engine=stub
        )
        self.assertTrue(exists)
        self.assertEqual(move_uci, "d3e4")

    def test_rejects_takeback_when_second_move_is_better(self):
        prev = chess.Board(self.FEN)
        stub = _StubAnalysisEngine(top_cp=40, second_cp=50, best_uci="d3e4")
        exists, move_uci = check_best_takeback_exists(
            prev, "f6e4", engine=stub
        )
        self.assertFalse(exists)
        self.assertIsNone(move_uci)


if __name__ == "__main__":
    unittest.main()
