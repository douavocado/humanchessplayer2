"""Unit tests for the contingent reaction-floor classifier, TC/remaining-clock
curve, low-time startle fix, and SimClient enforcement."""

from __future__ import annotations

import random
import types
import unittest
from unittest.mock import MagicMock

import chess

from common.board_information import (
    assess_move_contingency,
    was_move_pre_legal_before_opp,
)
from common.constants import OPP_BLUNDER_STARTLE_MULTIPLIER_LOW_TIME
from common.move_timing import (
    CONTINGENT_FLOOR_HARD_MIN,
    contingent_reaction_floor_for_move,
    contingent_reaction_floor_median,
    sample_contingent_reaction_floor,
)
from engine_components import decision_logic
from simulation.client_model import SimClient
from simulation.latency_model import LatencyModel


class TestContingencyClassifier(unittest.TestCase):
    def test_autonomous_scramble_moves_are_not_contingent(self):
        # Endgame pawn race: Black attacks White's passed pawn from behind with Ra8-a5,
        # White pushes a6-a7 as already planned. Must NOT hit the reaction floor.
        prev = chess.Board("r5k1/8/P7/8/8/8/6K1/8 b - - 0 40")
        curr = prev.copy()
        curr.push_uci("a8a6" if False else "g8f7")
        res = assess_move_contingency(curr, "a6a7", prev_board=prev, last_moves=["g8f7"])
        self.assertFalse(res.is_contingent)
        self.assertFalse(res.requires_reaction_floor)

        # Even if Black attacks the passed pawn directly (Ra8 -> Ra5 attacking a6? No, Ra8 already attacks a6;
        # say Rd8 -> Rd6 attacking a6), pushing a6-a7 is a pawn push, not a minor/major rescue.
        prev2 = chess.Board("3r2k1/8/P7/8/8/8/6K1/8 b - - 0 40")
        curr2 = prev2.copy()
        curr2.push_uci("d8d6")
        res2 = assess_move_contingency(curr2, "a6a7", prev_board=prev2, last_moves=["d8d6"])
        self.assertFalse(res2.is_contingent)
        self.assertFalse(res2.requires_reaction_floor)

    def test_unexpected_check_evasion_is_contingent_and_newly_legal(self):
        # Black has many legal moves and plays an unexpected check Bb4+.
        prev = chess.Board("rnbqkb1r/pppp1ppp/4pn2/8/2PP4/5N2/PP2PPPP/RNBQKB1R b KQkq - 0 3")
        curr = prev.copy()
        curr.push_uci("f8b4")  # Bb4+
        self.assertTrue(curr.is_check())
        res = assess_move_contingency(curr, "b1c3", prev_board=prev, last_moves=["f8b4"])
        self.assertTrue(res.is_contingent)
        self.assertTrue(res.newly_legal)
        self.assertFalse(res.opp_predictable)
        self.assertTrue(res.requires_reaction_floor)
        self.assertFalse(was_move_pre_legal_before_opp(prev, curr, "b1c3", "f8b4"))

    def test_capturing_newly_arrived_piece_is_contingent(self):
        # Black blunders Knight onto e4 (an empty square defended by White's Nc3).
        prev = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R b KQkq - 3 3")
        curr = prev.copy()
        curr.push_uci("f6e4")
        res = assess_move_contingency(curr, "c3e4", prev_board=prev, last_moves=["f6e4"])
        self.assertTrue(res.is_contingent)
        self.assertTrue(res.newly_legal)
        self.assertTrue(res.requires_reaction_floor)
        self.assertFalse(was_move_pre_legal_before_opp(prev, curr, "c3e4", "f6e4"))

    def test_sliding_through_vacated_square_is_newly_legal_contingent(self):
        # Black rook on d5 blocks White's Rd1-d8+; Black moves Rd5-a5, unlocking Rd1-d8+.
        prev = chess.Board("6k1/5ppp/8/3r4/8/8/5PPP/3R2K1 b - - 0 25")
        curr = prev.copy()
        curr.push_uci("d5a5")
        res = assess_move_contingency(curr, "d1d8", prev_board=prev, last_moves=["d5a5"])
        self.assertTrue(res.is_contingent)
        self.assertTrue(res.newly_legal)
        self.assertTrue(res.requires_reaction_floor)
        self.assertFalse(was_move_pre_legal_before_opp(prev, curr, "d1d8", "d5a5"))

    def test_newly_safe_target_after_defender_moves_away(self):
        # Black's pawn on e5 is defended by Nc6. Black plays Nc6-a5, leaving e5 hanging to Nxe5.
        prev = chess.Board("r1bqkb1r/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2")
        curr = prev.copy()
        curr.push_uci("c6a5")
        res = assess_move_contingency(curr, "f3e5", prev_board=prev, last_moves=["c6a5"])
        self.assertTrue(res.is_contingent)
        self.assertFalse(res.newly_legal)
        self.assertTrue(res.requires_reaction_floor)
        self.assertEqual(res.reason, "contingent:newly_safe_target")

    def test_reactive_escape_from_new_threat_vs_ignoring_threat(self):
        # Black plays b5-b4 attacking White's undefended Nc3.
        prev = chess.Board("r1bqkbnr/p1pppppp/2n5/1p6/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 1 2")
        curr = prev.copy()
        curr.push_uci("b5b4")
        # Escaping with Nc3-a4 IS contingent:
        escape = assess_move_contingency(curr, "c3a4", prev_board=prev, last_moves=["b5b4"])
        self.assertTrue(escape.is_contingent)
        self.assertFalse(escape.newly_legal)
        self.assertTrue(escape.requires_reaction_floor)

        # Ignoring the threat in a scramble (e.g. developing Nf3) is NOT contingent:
        ignore = assess_move_contingency(curr, "g1f3", prev_board=prev, last_moves=["b5b4"])
        self.assertFalse(ignore.is_contingent)
        self.assertFalse(ignore.requires_reaction_floor)

    def test_intermediate_check_retreat_is_not_false_positive_escape(self):
        # White already had Ne5 attacked by d6, gave intermediate check Bb5+, Black played Bd7
        # (or Kf8), and White now retreats Ne5-f3 as pre-planned.
        prev = chess.Board("rnbqkbnr/ppp2ppp/3p4/1B2N3/4P3/8/PPPP1PPP/RNBQK2R b KQkq - 1 3")
        self.assertTrue(prev.is_check())
        curr = prev.copy()
        curr.push_uci("e8e7")
        res = assess_move_contingency(curr, "e5f3", prev_board=prev, last_moves=["e8e7"])
        self.assertFalse(res.is_contingent)


class TestOpponentPredictabilityExemptions(unittest.TestCase):
    def test_forced_one_or_two_legal_moves_exempts_floor(self):
        # Black is in a mating net with only 1 legal move (Kh8 -> Kg8), White plays Qg7#.
        prev = chess.Board("7k/3Q4/5K2/8/8/8/8/8 b - - 2 50")
        self.assertLessEqual(prev.legal_moves.count(), 2)
        curr = prev.copy()
        curr.push_uci("h8g8")
        res = assess_move_contingency(curr, "d7g7", prev_board=prev, last_moves=["h8g8"])
        self.assertFalse(res.requires_reaction_floor)

    def test_check_with_chump_blocks_counts_as_predictable(self):
        # White just played Ra8+; Black has Kh7 plus sacrificial interpositions Rb8 / Be8.
        prev = chess.Board("R5k1/1r4p1/2b4p/8/8/8/6PP/6K1 b - - 1 35")
        self.assertTrue(prev.is_check())
        self.assertGreater(prev.legal_moves.count(), 2)
        curr = prev.copy()
        curr.push_uci("g8h7")
        # Ra8-h8+ was blocked by Black's king on g8 before Kh7 (contingent:newly_legal),
        # yet Kh7 was Black's only non-sacrificial evasion -> predictable!
        res = assess_move_contingency(curr, "a8h8", prev_board=prev, last_moves=["g8h7"])
        self.assertTrue(res.is_contingent)
        self.assertTrue(res.opp_predictable)
        self.assertFalse(res.requires_reaction_floor)

    def test_obvious_opponent_recapture_after_our_capture_exempts_floor(self):
        # White captured Nxd5, Black played the unique sensible recapture cxd5, White recaptures Bxd5.
        prev_prev_unique = chess.Board(
            "r1bqkbnr/pp3ppp/2p5/3p4/2BP4/2N2N2/PPP2PPP/R1BQK2R w KQkq - 0 6"
        )
        prev_u = prev_prev_unique.copy()
        prev_u.push_uci("c3d5")
        curr_u = prev_u.copy()
        curr_u.push_uci("c6d5")
        res = assess_move_contingency(
            curr_u,
            "c4d5",
            prev_board=prev_u,
            prev_prev_board=prev_prev_unique,
            last_moves=["c3d5", "c6d5"],
        )
        self.assertTrue(res.is_contingent)
        self.assertTrue(res.opp_predictable)
        self.assertFalse(res.requires_reaction_floor)

    def test_primary_ponder_anticipated_trade_exempt_but_secondary_branch_floored(self):
        # Contested d4 square: Black captures exd4, White recaptures Nxd4.
        prev = chess.Board("r1bqkbnr/ppp2ppp/2np4/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 4")
        curr = prev.copy()
        curr.push_uci("e5d4")

        # When exd4 was our #1 primary pondered move, pre-cocked Nxd4 is exempt:
        primary_res = assess_move_contingency(
            curr, "f3d4", prev_board=prev, last_moves=["e5d4"], is_primary_ponder=True
        )
        self.assertFalse(primary_res.requires_reaction_floor)

        # When exd4 was NOT our primary pondered move (secondary branch or unpondered),
        # reacting after seeing exd4 on screen requires the reaction floor:
        secondary_res = assess_move_contingency(
            curr, "f3d4", prev_board=prev, last_moves=["e5d4"], is_primary_ponder=False
        )
        self.assertTrue(secondary_res.requires_reaction_floor)


class TestReactionFloorCurveAndSampling(unittest.TestCase):
    def test_tc_and_remaining_clock_scaling_anchors(self):
        # 1+0 full clock -> ~0.50s
        f_60 = contingent_reaction_floor_median(60.0, 60.0)
        self.assertAlmostEqual(f_60, 0.50, delta=0.03)

        # 3+0 full clock -> ~0.89s
        f_180 = contingent_reaction_floor_median(180.0, 180.0)
        self.assertGreater(f_180, 0.75)
        self.assertLess(f_180, 1.05)

        # 10+0 full clock -> ~2.00s
        f_600 = contingent_reaction_floor_median(600.0, 600.0)
        self.assertAlmostEqual(f_600, 2.00, delta=0.03)

        # 10+0 burned down to 10s left -> drops near ~0.41s (not 2.00s!)
        f_600_low = contingent_reaction_floor_median(10.0, 600.0)
        self.assertLess(f_600_low, 0.46)
        self.assertGreaterEqual(f_600_low, 0.40)

    def test_newly_legal_and_blunder_never_bypass_in_scramble(self):
        rng = random.Random(123)
        for _ in range(500):
            val_new = sample_contingent_reaction_floor(
                4.0, 60.0, newly_legal=True, opp_blundered=False, rng=rng
            )
            self.assertIsNotNone(val_new)
            self.assertGreaterEqual(val_new, CONTINGENT_FLOOR_HARD_MIN)

            val_blunder = sample_contingent_reaction_floor(
                4.0, 60.0, newly_legal=False, opp_blundered=True, rng=rng
            )
            self.assertIsNotNone(val_blunder)
            self.assertGreaterEqual(val_blunder, CONTINGENT_FLOOR_HARD_MIN)

    def test_pre_legal_scramble_has_rare_lucky_bypass(self):
        rng = random.Random(777)
        samples = [
            sample_contingent_reaction_floor(
                5.0, 60.0, newly_legal=False, opp_blundered=False, rng=rng
            )
            for _ in range(1000)
        ]
        bypasses = sum(1 for s in samples if s is None)
        # ~4% expected -> comfortably between 1.5% and 8%
        self.assertGreater(bypasses, 15)
        self.assertLess(bypasses, 80)

    def test_non_contingent_move_consumes_zero_rng_draws(self):
        prev = chess.Board("r5k1/8/P7/8/8/8/6K1/8 b - - 0 40")
        curr = prev.copy()
        curr.push_uci("g8f7")
        rng_a = random.Random(999)
        rng_b = random.Random(999)
        floor_secs, assessment = contingent_reaction_floor_for_move(
            curr, "a6a7", 8.0, 60.0, prev_board=prev, last_moves=["g8f7"], rng=rng_a
        )
        self.assertIsNone(floor_secs)
        self.assertFalse(assessment.requires_reaction_floor)
        self.assertEqual(rng_a.random(), rng_b.random())


class TestLowTimeStartleAndSimClientEnforcement(unittest.TestCase):
    def test_low_time_non_human_filter_applies_blunder_startle(self):
        def _make_stub_engine(blundered: bool):
            eng = types.SimpleNamespace(
                quickness=2.0,
                mood="hurry",
                opponent_just_blundered=blundered,
                current_board=chess.Board(),
                log="",
                input_info={
                    "self_initial_time": 60.0,
                    "opp_initial_time": 60.0,
                    "self_clock_times": [12.0, 7.0],
                    "opp_clock_times": [15.0, 14.0],
                    "self_rating": 2500,
                    "opp_rating": 2500,
                    "prev_move_secs": 0.4,
                },
            )
            return eng

        import numpy as np

        np.random.seed(42)
        t_normal = decision_logic.get_time_taken(
            _make_stub_engine(False), obvious=False, human_filters=False
        )
        np.random.seed(42)
        t_startled = decision_logic.get_time_taken(
            _make_stub_engine(True), obvious=False, human_filters=False
        )
        # Note: when base_time * 0.2 * scramble_scale sits above the 0.1s floor,
        # startle scales it by OPP_BLUNDER_STARTLE_MULTIPLIER_LOW_TIME (1.5x).
        # With larger clock/TC where it exceeds 0.1s, verify exact ratio:
        eng_a = _make_stub_engine(False)
        eng_b = _make_stub_engine(True)
        eng_a.input_info["self_initial_time"] = 180.0
        eng_b.input_info["self_initial_time"] = 180.0
        eng_a.input_info["self_clock_times"] = [12.0, 9.0]
        eng_b.input_info["self_clock_times"] = [12.0, 9.0]
        np.random.seed(42)
        t_a = decision_logic.get_time_taken(eng_a, obvious=False, human_filters=False)
        np.random.seed(42)
        t_b = decision_logic.get_time_taken(eng_b, obvious=False, human_filters=False)
        self.assertGreaterEqual(t_startled, t_normal)
        self.assertAlmostEqual(t_b / t_a, OPP_BLUNDER_STARTLE_MULTIPLIER_LOW_TIME, places=5)

    def test_sim_client_floors_secondary_contingent_ponder_hit_and_filters_stale_fires(self):
        mock_engine = MagicMock()
        mock_engine.ponder_pace_sf = 0.2
        mock_engine.game_ponder_width = 0
        mock_engine.game_scramble_fire_sf = 2.0
        mock_engine.scramble_veto_p = 0.0
        mock_engine.opponent_just_blundered = False

        rng = random.Random(101)
        latency = LatencyModel(rng, mouse_quickness=2.0, resolution_scale=1.0)
        sim = SimClient(
            engine=mock_engine,
            side=chess.WHITE,
            latency=latency,
            rng=rng,
            quickness=1.0,
            initial_time=600.0,  # 10+0
            rating=2400,
            opp_rating=2400,
        )

        # Secondary ponder hit on unexpected Nf6-e4 blunder at full 10+0 clock:
        prev = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R b KQkq - 3 3")
        curr = prev.copy()
        curr.push_uci("f6e4")
        sim.ponder_dic[curr.board_fen()] = {
            "move": "c3e4",
            "premove": None,
            "primary": False,
        }
        d = sim.decide(curr, [prev.fen(), curr.fen()], ["f6e4"], [595.0], [595.0])
        self.assertEqual(d.kind, "ponder_hit")
        self.assertEqual(d.move_uci, "c3e4")
        # At 10+0 with ~595s left, median floor is ~2.0s (min jitter 0.82 * 2.0 ≈ 1.64s)
        self.assertGreaterEqual(d.charged_secs, 1.60)

        # Stale <10s blind fire must NOT fire a move that only just became legal (c3e4),
        # falling through to Engine.make_move instead:
        sim.ponder_dic = {
            "8/8/8/8/8/8/8/8": {"move": "c3e4", "premove": None, "primary": True}
        }
        mock_engine._decide_resign.return_value = False
        mock_engine.make_move.return_value = {
            "move_made": "c3e4",
            "time_take": 0.10,
            "premove": None,
            "ponder_dic": None,
        }
        d_low = sim.decide(curr, [prev.fen(), curr.fen()], ["f6e4"], [5.0], [20.0])
        self.assertEqual(d_low.kind, "engine")
        # And even in a 5s scramble at 10+0, the newly-legal contingent reply is floored >= 0.36s:
        self.assertGreaterEqual(d_low.charged_secs, CONTINGENT_FLOOR_HARD_MIN)


if __name__ == "__main__":
    unittest.main()
