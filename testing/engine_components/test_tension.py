"""Unit tests for common.tension (Barthélemy fragility + Active/Passive SEE + King/Swing tension)."""
from __future__ import annotations

import unittest

import chess

from common.tension import barthelemy_fragility, compute_tension, fast_see


class TestBoardTension(unittest.TestCase):
    def test_quiet_positions_are_settled_independent_of_obvious_moves(self):
        # Starting board
        t_start = compute_tension(chess.Board())
        self.assertTrue(t_start.is_settled)
        self.assertEqual(t_start.fragility, 0.0)
        self.assertEqual(t_start.active_see_gain, 0.0)
        self.assertEqual(t_start.passive_see_threat, 0.0)

        # Quiet Italian Game where O-O is an 85%+ policy-net move, zero tactical tension
        italian = chess.Board("r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQ - 6 6")
        t_it = compute_tension(italian)
        self.assertTrue(t_it.is_settled)
        self.assertLess(t_it.score, 0.20)

    def test_fast_see_distinguishes_real_en_pris_from_defended_suicide_capture(self):
        # Lone White Queen on f3 attacks Black f7 pawn defended by King on e8 -> SEE = 1 - 9.25 = -8.25
        b_lone_q = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/5Q2/PPPP1PPP/RNB1KBNR w KQkq - 2 3")
        self.assertLess(fast_see(b_lone_q, chess.F3, chess.F7), -5.0)
        self.assertTrue(compute_tension(b_lone_q).is_settled)

        # With Bishop on c4 ALSO attacking f7 (Scholar's Mate battery: Q+B vs K), Qxf7/Bxf7 wins!
        b_battery = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 2 3")
        self.assertGreaterEqual(fast_see(b_battery, chess.C4, chess.F7), 1.0)
        self.assertGreaterEqual(fast_see(b_battery, chess.F3, chess.F7), 1.0)
        t_bat = compute_tension(b_battery)
        self.assertFalse(t_bat.is_settled)
        self.assertGreaterEqual(t_bat.active_see_gain, 1.0)

    def test_pinned_defender_ignored_in_see_and_fragility(self):
        # Black knight on d7 is pinned to Black king on e8 by White bishop on b5,
        # so d7 knight CANNOT defend e5 pawn from White Nxe5!
        b_pin = chess.Board("r1bqkbnr/pp1n1ppp/8/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 5")
        self.assertGreaterEqual(fast_see(b_pin, chess.F3, chess.E5), 0.9)
        t_pin = compute_tension(b_pin)
        self.assertFalse(t_pin.is_settled)

    def test_center_fork_trick_rises_then_settles_after_resolution(self):
        # 1. Mid-exchange after 4.Bc4 Nxe4 (e4 knight en-pris) -> unsettled
        b1 = chess.Board("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5")
        t1 = compute_tension(b1)
        self.assertFalse(t1.is_settled)
        self.assertGreater(t1.active_see_gain, 2.5)

        # 2. After 5.Nxe4 d5! (quiet fork! White has 0 winning captures, but Beal passive SEE > 3!)
        b2 = chess.Board("r1bqkb1r/ppp2ppp/2n5/3pp3/2B1N3/5N2/PPPP1PPP/R1BQK2R w KQkq - 0 6")
        t2 = compute_tension(b2)
        self.assertFalse(t2.is_settled)
        self.assertEqual(t2.active_see_gain, 0.0)
        self.assertGreater(t2.passive_see_threat, 2.5)

        # 3. After 6.Bxd5 Qxd5 7.Nc3 Qd8 (tactical dust resolved -> settled!)
        b3 = chess.Board("r1bqkb1r/ppp2ppp/2n5/4p3/8/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 2 8")
        t3 = compute_tension(b3)
        self.assertTrue(t3.is_settled)
        self.assertLess(t3.score, t2.score)

    def test_barthelemy_fragility_positive_on_cross_attacked_hub(self):
        b_hub = chess.Board("r2q1rk1/pp2bppp/2n2n2/3pp3/4P3/2NP1N2/PPP1BPPP/R1BQ1RK1 w - - 0 8")
        f_hub = barthelemy_fragility(b_hub)
        self.assertGreater(f_hub, 0.0)

    def test_large_eval_swing_marks_node_unsettled(self):
        calm = chess.Board("r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQ - 6 6")
        self.assertTrue(compute_tension(calm, eval_swing_cp=10.0).is_settled)
        self.assertFalse(compute_tension(calm, eval_swing_cp=160.0).is_settled)


if __name__ == "__main__":
    unittest.main()
