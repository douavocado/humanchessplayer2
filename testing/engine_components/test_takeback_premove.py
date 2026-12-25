"""Tests for takeback-premove candidate filtering and same-square safety.

Takeback premoves must only trigger on plausible opponent captures (not absurd
blunders like Queen/Rook/Knight taking a defended pawn or cheaper piece) and
must remain safe when the opponent has multiple plausible captures onto the
same target square.
"""
from __future__ import annotations

import unittest

import chess
import chess.engine

from common.board_information import check_best_takeback_exists
from engine_components.premover import _takeback_capture_candidates, get_premove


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


class _MappingAnalysisEngine:
    """Returns a scripted (best_uci, top_cp, second_cp) keyed by board FEN."""

    def __init__(self, responses: dict[str, tuple[str, int, int]]):
        self._responses = responses

    def analyse(self, board, limit=None, multipv=2):
        key = board.board_fen()
        best_uci, top_cp, second_cp = self._responses[key]
        turn = board.turn
        alt = next(
            (m for m in board.legal_moves if m.uci() != best_uci),
            chess.Move.from_uci(best_uci),
        )
        return [
            {
                "score": chess.engine.PovScore(chess.engine.Cp(top_cp), turn),
                "pv": [chess.Move.from_uci(best_uci)],
            },
            {
                "score": chess.engine.PovScore(chess.engine.Cp(second_cp), turn),
                "pv": [alt],
            },
        ]


class _DummyEngine:
    def __init__(self, stockfish_engine):
        self.stockfish_engine = stockfish_engine
        self.log = ""


class TestTakebackCaptureCandidates(unittest.TestCase):
    def test_rejects_absurd_blunder_capture_of_defended_pawn(self):
        # Black Nf6 taking defended e4 pawn (victim 1 - attacker 3 = -2) is an
        # unrealistic blunder capture and must not be queued as a takeback.
        board = chess.Board("4k3/8/5n2/8/4P3/3P4/8/4K3 b - - 0 1")
        candidates = _takeback_capture_candidates(board, chess.WHITE)
        self.assertNotIn(chess.Move.from_uci("f6e4"), candidates)

    def test_rejects_queen_blunder_capture_on_defended_bishop(self):
        # Exact position after 13...Bxc3+ from live game e8079c9fe55e:
        # White has bxc3 (+2) and Qxc3 (-6). Only bxc3 is plausible.
        board = chess.Board(
            "rnb1r1k1/p4p1p/3p2p1/q1pP4/4BP2/2b2N2/PPQ3PP/R1B1K2R w KQ - 0 14"
        )
        candidates = _takeback_capture_candidates(board, chess.BLACK)
        self.assertIn(chess.Move.from_uci("b2c3"), candidates)
        self.assertNotIn(chess.Move.from_uci("c2c3"), candidates)

    def test_includes_bishop_takes_knight_equal_trade(self):
        # Bishop (3.5) taking Knight (3) has to - from = -0.5 > -0.6.
        board = chess.Board("4k3/8/2b5/8/4N3/3P4/8/4K3 b - - 0 1")
        candidates = _takeback_capture_candidates(board, chess.WHITE)
        self.assertIn(chess.Move.from_uci("c6e4"), candidates)

    def test_skips_capture_with_no_legal_recapture(self):
        # Pawn takes undefended pawn: no legal recapture exists.
        board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 b - - 0 1")
        candidates = _takeback_capture_candidates(board, chess.WHITE)
        self.assertNotIn(chess.Move.from_uci("d5e4"), candidates)

    def test_candidates_are_ordered_by_opponent_attractiveness(self):
        # Black can take a queen (Rxa5, +4) or a knight (Bxe4, -0.5); queen
        # capture comes first.
        board = chess.Board(
            "r3k3/8/2b5/Q7/1P2N3/3P4/8/4K3 b - - 0 1"
        )
        candidates = _takeback_capture_candidates(board, chess.WHITE)
        self.assertEqual(candidates[0], chess.Move.from_uci("a8a5"))
        self.assertIn(chess.Move.from_uci("c6e4"), candidates)


class TestSameSquareMultiCaptureSafety(unittest.TestCase):
    def test_does_not_fall_through_to_second_capture_on_same_square(self):
        # Black's queen on c3 can be taken by BOTH bxc3 (+8) and Qxc3 (0).
        # After bxc3, Rxc3 blunders the rook to Qxc3 (best move is e.g. Rxc3? No, Kf8).
        # After Qxc3, Rxc3 is overwhelmingly best. We must NOT premove Rxc3
        # because White will play bxc3 and Rxc3 will still execute!
        board = chess.Board("2r3k1/8/8/8/8/2q5/1PQ5/6K1 w - - 0 1")
        after_bxc3 = board.copy()
        after_bxc3.push_uci("b2c3")
        after_qxc3 = board.copy()
        after_qxc3.push_uci("c2c3")

        stub = _MappingAnalysisEngine({
            after_bxc3.board_fen(): ("g8f8", -400, -900),
            after_qxc3.board_fen(): ("c8c3", 500, -500),
        })
        eng = _DummyEngine(stub)
        premove = get_premove(eng, board, chess.BLACK, takeback_only=True)
        self.assertIsNone(premove)

    def test_accepts_multi_capture_when_same_recapture_is_best_for_all(self):
        # Black can capture White's knight on d5 with either c6xd5 or Nf6xd5.
        # In both cases, e4xd5 is White's best recapture.
        board = chess.Board("4k3/8/2p2n2/3N4/4P3/8/8/4K3 b - - 0 1")
        after_cxd5 = board.copy()
        after_cxd5.push_uci("c6d5")
        after_nxd5 = board.copy()
        after_nxd5.push_uci("f6d5")

        stub = _MappingAnalysisEngine({
            after_cxd5.board_fen(): ("e4d5", 50, -100),
            after_nxd5.board_fen(): ("e4d5", 300, -100),
        })
        eng = _DummyEngine(stub)
        premove = get_premove(eng, board, chess.WHITE, takeback_only=True)
        self.assertEqual(premove, "e4d5")

    def test_rejects_multi_capture_when_second_capture_disagrees(self):
        # Same board, but after Nf6xd5 the best move is NOT e4xd5.
        board = chess.Board("4k3/8/2p2n2/3N4/4P3/8/8/4K3 b - - 0 1")
        after_cxd5 = board.copy()
        after_cxd5.push_uci("c6d5")
        after_nxd5 = board.copy()
        after_nxd5.push_uci("f6d5")

        stub = _MappingAnalysisEngine({
            after_cxd5.board_fen(): ("e4d5", 50, -100),
            after_nxd5.board_fen(): ("e1d2", 50, -100),
        })
        eng = _DummyEngine(stub)
        premove = get_premove(eng, board, chess.WHITE, takeback_only=True)
        self.assertIsNone(premove)

    def test_live_game_qxc3_regression(self):
        # Exact position after 13...Bxc3+ from live game e8079c9fe55e:
        # bxc3 is the only plausible capture; after bxc3, Black's best move is
        # Bf5 (not Qxc3), so no takeback premove should be returned.
        board = chess.Board(
            "rnb1r1k1/p4p1p/3p2p1/q1pP4/4BP2/2b2N2/PPQ3PP/R1B1K2R w KQ - 0 14"
        )
        after_bxc3 = board.copy()
        after_bxc3.push_uci("b2c3")
        stub = _MappingAnalysisEngine({
            after_bxc3.board_fen(): ("c8f5", 100, -50),
        })
        eng = _DummyEngine(stub)
        premove = get_premove(eng, board, chess.BLACK, takeback_only=True)
        self.assertIsNone(premove)


class TestRelaxedTakebackMargin(unittest.TestCase):
    FEN = "4k3/8/8/3p4/4P3/3P4/8/4K3 b - - 0 1"

    def test_accepts_takeback_best_by_small_margin(self):
        prev = chess.Board(self.FEN)
        stub = _StubAnalysisEngine(top_cp=50, second_cp=40, best_uci="d3e4")
        exists, move_uci = check_best_takeback_exists(
            prev, "d5e4", engine=stub
        )
        self.assertTrue(exists)
        self.assertEqual(move_uci, "d3e4")

    def test_rejects_takeback_when_second_move_is_better(self):
        prev = chess.Board(self.FEN)
        stub = _StubAnalysisEngine(top_cp=40, second_cp=50, best_uci="d3e4")
        exists, move_uci = check_best_takeback_exists(
            prev, "d5e4", engine=stub
        )
        self.assertFalse(exists)
        self.assertIsNone(move_uci)


if __name__ == "__main__":
    unittest.main()
