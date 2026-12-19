"""Tests for flag-insurance / opponent-piece liquidation in winning scrambles.

Covers:
  1. Clock & position gates (time threshold, deficit, ratio, eval, M1/M2 bypass,
     opponent piece-count bounds).
  2. Time-dependent post-move eval floors (last-piece draw floor ramps down to
     0cp under extreme clock pressure; multi-piece floor preserves a winning lead).
  3. Capture/sac bonuses, stalemate guard, and hunting-attack tiebreaker.
  4. End-to-end integration with real Stockfish in get_stockfish_move() and
     get_human_move() (including probing a rook sac missed by normal ranking).
"""
import unittest

import chess

from common.constants import (
    LIQUIDATE_LAST_PIECE_FLOOR_LO,
    LIQUIDATE_LAST_PIECE_FLOOR_HI,
    LIQUIDATE_MULTI_PIECE_FLOOR_LO,
)
from engine_components.liquidation import (
    is_liquidation_active,
    liquidation_eval_floors,
    liquidation_urgency,
    material_lead,
    opp_non_king_count,
    probe_missing_captures,
    score_liquidation_moves,
)


class TestLiquidationGatesAndFloors(unittest.TestCase):

    def test_urgency_off_when_not_in_scramble_or_majorly_ahead_on_time(self):
        # Not in time scramble (> 12s)
        self.assertEqual(liquidation_urgency(15, 40), 0.0)
        # Majorly up on time (> 2x opponent's clock)
        self.assertEqual(liquidation_urgency(8, 3), 0.0)
        self.assertEqual(liquidation_urgency(5, 2), 0.0)
        self.assertEqual(liquidation_urgency(3, 0), 0.0)

    def test_urgency_on_for_mutual_and_behind_scrambles(self):
        # Equal / mutual low-clock scrambles still trigger
        self.assertGreater(liquidation_urgency(6, 6), 0.0)
        self.assertGreater(liquidation_urgency(4, 3), 0.0)
        # Sub-2s mutual flag race (e.g. 1s vs 0s) triggers strongly
        self.assertGreater(liquidation_urgency(1, 0), 0.8)
        # Behind on clock triggers more strongly than equal/slightly ahead
        self.assertGreater(liquidation_urgency(4, 15), liquidation_urgency(4, 4))
        self.assertGreater(liquidation_urgency(4, 4), liquidation_urgency(4, 2))

    def test_urgency_monotonic_with_clock_pressure(self):
        mild = liquidation_urgency(11, 10)
        medium = liquidation_urgency(6, 10)
        critical = liquidation_urgency(2, 20)
        self.assertGreater(mild, 0.0)
        self.assertGreater(medium, mild)
        self.assertGreater(critical, medium)
        self.assertAlmostEqual(critical, 1.0)

    def test_eval_floors_scale_with_urgency(self):
        mild = liquidation_urgency(11, 10)
        critical = liquidation_urgency(2, 20)
        last_mild, multi_mild = liquidation_eval_floors(mild)
        last_crit, multi_crit = liquidation_eval_floors(critical)

        # At critical clock: willing to sac last piece down to 0cp (guaranteed draw),
        # while multi-piece still preserves a decisive +250cp lead.
        self.assertAlmostEqual(last_crit, LIQUIDATE_LAST_PIECE_FLOOR_LO)
        self.assertAlmostEqual(multi_crit, LIQUIDATE_MULTI_PIECE_FLOOR_LO)
        # At mild clock pressure: both floors are noticeably stricter.
        self.assertGreater(last_mild, last_crit + 100)
        self.assertLess(last_mild, LIQUIDATE_LAST_PIECE_FLOOR_HI)
        self.assertGreater(multi_mild, multi_crit + 50)

    def test_position_gates(self):
        # White Q+R vs Black K+P (1 opponent non-king piece, +13 material lead)
        board_1p = chess.Board("8/1kp5/8/8/8/8/1R4K1/3Q4 w - - 0 50")
        self.assertEqual(opp_non_king_count(board_1p, chess.WHITE), 1)
        self.assertGreaterEqual(material_lead(board_1p, chess.WHITE), 3.0)
        self.assertGreater(is_liquidation_active(board_1p, 4, 20, 800), 0.0)
        self.assertGreater(is_liquidation_active(board_1p, 1, 0, 800), 0.0)

        # Eval not decisively winning -> off
        self.assertEqual(is_liquidation_active(board_1p, 4, 20, 200), 0.0)

        # Winning eval (+500) but NOT ahead enough in material (equal K+P vs K+P) -> off
        equal_mat = chess.Board("8/1kp5/8/8/8/P7/6K1/8 w - - 0 50")
        self.assertEqual(material_lead(equal_mat, chess.WHITE), 0.0)
        self.assertEqual(is_liquidation_active(equal_mat, 4, 20, 500), 0.0)

        # Immediate M1 / M2 -> bypassed so we just checkmate; M3+ stays active
        self.assertEqual(is_liquidation_active(board_1p, 4, 20, 3899, mate_in=1), 0.0)
        self.assertEqual(is_liquidation_active(board_1p, 4, 20, 3798, mate_in=2), 0.0)
        self.assertGreater(is_liquidation_active(board_1p, 4, 20, 3697, mate_in=3), 0.0)

        # Opponent already bare king -> off (flag insurance already secured)
        bare_king = chess.Board("8/1k6/8/8/8/8/1R4K1/3Q4 w - - 0 50")
        self.assertEqual(opp_non_king_count(bare_king, chess.WHITE), 0)
        self.assertEqual(is_liquidation_active(bare_king, 4, 20, 800), 0.0)

        # Opponent still has 5 non-king pieces -> off (too many to strip)
        many_opp = chess.Board("4r3/pppp4/6k1/8/8/8/1R4K1/3Q4 w - - 0 40")
        self.assertEqual(opp_non_king_count(many_opp, chess.WHITE), 5)
        self.assertEqual(is_liquidation_active(many_opp, 4, 20, 800), 0.0)


class TestLiquidationScoring(unittest.TestCase):

    def test_last_piece_sac_earns_top_bonus(self):
        # White rook can sac on c7 (Kxc7 leaves bare Black king, still Q vs K).
        board = chess.Board("8/1kp5/8/8/8/8/2R3K1/3Q4 w - - 0 50")
        urgency = liquidation_urgency(3, 20)
        evals = {"c2c7": 650, "d1d4": 900, "g2f2": 900}
        bonuses = score_liquidation_moves(board, evals, urgency, mode="appeal")
        self.assertIn("c2c7", bonuses)
        self.assertGreater(bonuses["c2c7"], bonuses.get("d1d4", 0.0) + 3.0)
        self.assertNotIn("g2f2", bonuses)

    def test_last_piece_draw_sac_allowed_only_at_critical_clock(self):
        # White has only a rook vs Black's protected pawn; Rxc7 Kxc7 is 0cp draw.
        board = chess.Board("8/1kp5/8/8/8/8/2R3K1/8 w - - 0 50")
        evals = {"c2c7": 0, "c2d2": 500}

        # At 2s vs 20s (urgency=1.0): 0cp bare-king draw sac IS rewarded.
        crit_bonuses = score_liquidation_moves(board, evals, liquidation_urgency(2, 20), mode="cp")
        self.assertIn("c2c7", crit_bonuses)

        # At 11s vs 20s (mild urgency): floor > 0, so throwing +500 to 0cp is rejected.
        mild_bonuses = score_liquidation_moves(board, evals, liquidation_urgency(11, 20), mode="cp")
        self.assertNotIn("c2c7", mild_bonuses)

    def test_multi_piece_sac_respects_winning_lead_floor(self):
        # Black has TWO pawns (c7 and g6). Taking c7 leaves 1 pawn still alive.
        board = chess.Board("8/1kp5/6p1/8/8/8/2R3K1/3Q4 w - - 0 50")
        urgency = liquidation_urgency(3, 20)

        # If Rxc7 preserves a big lead (+550), it gets rewarded.
        good = score_liquidation_moves(board, {"c2c7": 550, "g2f3": 850}, urgency, mode="cp")
        self.assertIn("c2c7", good)

        # If a sac drops eval to +100 while opponent still has mating material, rejected.
        bad = score_liquidation_moves(board, {"c2c7": 100, "g2f3": 850}, urgency, mode="cp")
        self.assertNotIn("c2c7", bad)

    def test_hunting_attack_tiebreaker_and_safety(self):
        # White Q+R vs Black K on b7 + P on a6; no immediate capture of a6.
        # d1d6 newly attacks a6 along rank 6 -> hunting attack bonus.
        # c2c5 steps closer to a6 (dist 4 -> 2) without attacking -> smaller approach bonus.
        # g2h1 steps away -> no bonus.
        board = chess.Board("8/1k6/p7/8/8/8/2R3K1/3Q4 w - - 0 50")
        urgency = liquidation_urgency(4, 20)
        evals = {
            "d1d6": 800,  # newly attacks a6
            "c2c5": 800,  # steps closer without attacking a6
            "g2h1": 800,  # steps away
            "d1a4": 100,  # pretends to hang the queen -> must NOT get hunt bonus
        }
        bonuses = score_liquidation_moves(board, evals, urgency, mode="appeal")
        self.assertGreater(bonuses.get("d1d6", 0.0), bonuses.get("c2c5", 0.0))
        self.assertGreater(bonuses.get("c2c5", 0.0), 0.0)
        self.assertEqual(bonuses.get("g2h1", 0.0), 0.0)
        self.assertEqual(bonuses.get("d1a4", 0.0), 0.0)

    def test_stalemate_capture_deprioritised(self):
        # Black king trapped on h8 with pawn on g7: Qxg7 is stalemate? Wait:
        # Kh8, pg7; White Kf6, Qg6 -> Qxg7 is checkmate! Use Kh8, pg6, White Kf7, Qg5:
        # No, Kh8, pf7; White Kf6, Qh5, Rf1 -> Rxf7 is not stalemate (Kg8).
        # Clean stalemate capture: Black Ka8, pb7; White Kc6, Qa5 -> Qxa5 not legal.
        # Black Ka8, pb7; White Kb6, Qa6 -> Qxb7# is mate.
        # Black Ka8, pc7; White Kc6, Qb6 -> Rxc7 (with Rb7?):
        # Black Ka8, pb6; White Kc6, Qd4 -> Qxb6 leaves Ka8 with no legal moves (b8/a7/b7 covered)!
        board = chess.Board("k7/8/1pK5/8/3Q4/8/8/8 w - - 0 60")
        after = board.copy()
        after.push_uci("d4b6")
        self.assertTrue(after.is_stalemate())

        # Moderate urgency (< 0.85): stalemate capture gets 0 bonus.
        mod_u = liquidation_urgency(8, 10)
        self.assertLess(mod_u, 0.85)
        self.assertNotIn("d4b6", score_liquidation_moves(board, {"d4b6": 0}, mod_u, mode="cp"))

        # Extreme urgency (>= 0.85): stalemate gets half-bonus, strictly less than a non-stalemate capture.
        crit_u = liquidation_urgency(2, 20)
        crit_bonuses = score_liquidation_moves(board, {"d4b6": 0}, crit_u, mode="cp")
        self.assertIn("d4b6", crit_bonuses)


class TestLiquidationEngineIntegration(unittest.TestCase):
    """End-to-end integration tests using the real Stockfish engine."""

    @classmethod
    def setUpClass(cls):
        from engine import Engine
        cls.engine = Engine(playing_level=3)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close_engines()

    def test_probe_missing_captures_finds_rook_sac_for_last_pawn(self):
        # White Q+R vs Black K+P (protected by king on b7 -> c7).
        # Rxc7 sacs the rook for Black's last pawn; White remains up a full Queen!
        board = chess.Board("8/1kp5/8/8/8/8/2R3K1/3Q4 w - - 0 50")
        probed = probe_missing_captures(self.engine, board, existing_moves={"d1d4", "g2f3"})
        self.assertIn("c2c7", probed)
        self.assertGreater(probed["c2c7"], 400)

    def test_get_stockfish_move_plays_rook_sac_in_winning_flag_scramble(self):
        # White Q+R vs Black K+P on c7, own_time=3s vs opp_time=25s.
        # Even if Stockfish's multipv sample didn't include Rxc7 (because it
        # drops a rook), liquidation probes Rxc7 and plays it to guarantee at
        # least a draw on time while staying up a queen!
        fen = "8/1kp5/8/8/8/8/2R3K1/3Q4 w - - 0 50"
        info = {
            "fens": [fen],
            "self_clock_times": [3],
            "opp_clock_times": [25],
            "last_moves": [],
            "side": chess.WHITE,
            "self_initial_time": 60,
            "opp_initial_time": 60,
            "opp_rating": 2500,
            "self_rating": 2500,
        }
        self.engine.update_info(info)
        self.engine.game_scramble_skill = 1.0  # disable blind-move randomness
        self.engine.mood = "hurry"

        # Verify over 15 draws that Rxc7 is overwhelmingly chosen (even when we
        # strip it from the initial analysis list to test capture probing!).
        filtered_analysis = [
            entry for entry in self.engine.stockfish_analysis
            if entry["pv"][0].uci() != "c2c7"
        ]
        sac_count = 0
        for _ in range(15):
            move = self.engine.get_stockfish_move(analysis=filtered_analysis, log=False)
            if move == "c2c7":
                sac_count += 1
        self.assertGreaterEqual(sac_count, 12)

    def test_get_human_move_plays_rook_sac_in_winning_flag_scramble(self):
        # Same position through the human-filter path (e.g. own_time=5s vs 25s).
        fen = "8/1kp5/8/8/8/8/2R3K1/3Q4 w - - 0 50"
        info = {
            "fens": [fen],
            "self_clock_times": [5],
            "opp_clock_times": [25],
            "last_moves": [],
            "side": chess.WHITE,
            "self_initial_time": 60,
            "opp_initial_time": 60,
            "opp_rating": 2500,
            "self_rating": 2500,
        }
        self.engine.update_info(info)
        self.engine.mood = "hurry"
        sac_count = 0
        for _ in range(10):
            move = self.engine.get_human_move(target_time=0.25)
            if move == "c2c7":
                sac_count += 1
        self.assertGreaterEqual(sac_count, 8)

    def test_m1_on_board_bypasses_liquidation(self):
        # White has Qg7# (M1) AND can also sac Rxc7. Must play Qg7#!
        fen = "6k1/2p2Q2/5K2/8/8/8/2R5/8 w - - 0 55"
        # Wait: make sure Qg7# is legal and not already check!
        # Black Kh8, pc7; White Kf6, Qg5, Rc2 -> Qg7# is M1!
        fen = "7k/2p5/5K2/6Q1/8/8/2R5/8 w - - 0 55"
        board = chess.Board(fen)
        test_after = board.copy()
        test_after.push_uci("g5g7")
        self.assertTrue(test_after.is_checkmate())

        info = {
            "fens": [fen],
            "self_clock_times": [3],
            "opp_clock_times": [25],
            "last_moves": [],
            "side": chess.WHITE,
            "self_initial_time": 60,
            "opp_initial_time": 60,
            "opp_rating": 2500,
            "self_rating": 2500,
        }
        self.engine.update_info(info)
        top_pov = self.engine.stockfish_analysis[0]["score"].pov(chess.WHITE)
        top_raw = top_pov.score(mate_score=2500)
        self.assertEqual(is_liquidation_active(board, 3, 25, top_raw, mate_in=top_pov.mate()), 0.0)


if __name__ == "__main__":
    unittest.main()
