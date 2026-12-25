"""Unit tests for Option A ('recalibrated') and Option B ('myopic_tree')
human move-selection and tree-traversal prototypes."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import chess
import numpy as np

from common.search_constants import HUMAN_SEARCH_MODE, HUMAN_SEARCH_MODES
from engine import Engine
from engine_components import human_search
from simulation.game_runner import BotSpec


class TestHumanSearchHelpers(unittest.TestCase):
    def test_default_mode_is_myopic_tree(self):
        self.assertEqual(HUMAN_SEARCH_MODE, "myopic_tree")
        self.assertEqual(HUMAN_SEARCH_MODES, ("legacy", "recalibrated", "myopic_tree"))
        spec = BotSpec()
        self.assertEqual(spec.human_search_mode, "myopic_tree")
        spec_leg = BotSpec(human_search_mode="legacy")
        self.assertEqual(spec_leg.human_search_mode, "legacy")

    def test_tc_normalised_target_time_scales_down_longer_clocks(self):
        eng_60 = SimpleNamespace(input_info={"self_initial_time": 60, "base_initial_time": 60})
        eng_180 = SimpleNamespace(input_info={"self_initial_time": 180, "base_initial_time": 180})
        t60 = human_search.tc_normalised_target_time(eng_60, 0.60)
        t180 = human_search.tc_normalised_target_time(eng_180, 1.45)
        self.assertAlmostEqual(t60, 0.60, places=3)
        # A 1.45s think at 180+0 normalises close to a ~0.60s think at 60+0
        self.assertAlmostEqual(t180, 1.45 / (3.0 ** 0.80), places=3)
        self.assertLess(t180, 0.70)

    def test_sample_human_root_candidates_dominant_and_nucleus(self):
        np.random.seed(42)
        dominant = {"e2e4": 0.91, "d2d4": 0.05, "g1f3": 0.04}
        single_count = sum(
            1 for _ in range(50)
            if len(human_search.sample_human_root_candidates(dominant, 3, dominant_prob=0.84)) == 1
        )
        self.assertGreater(single_count, 20)

        spread = {"e2e4": 0.35, "d2d4": 0.30, "g1f3": 0.25, "c2c4": 0.08, "a2a3": 0.02}
        cands = human_search.sample_human_root_candidates(spread, 3, nucleus_p=0.88, min_candidates=2)
        self.assertGreaterEqual(len(cands), 2)
        self.assertLessEqual(len(cands), 3)
        for u in cands:
            self.assertIn(u, spread)

    def test_recalibrated_breadth_no_longer_pins_endgame_or_king_danger_at_diff1(self):
        endgame_board = chess.Board("8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 40")
        stub = SimpleNamespace(
            playing_level=1,
            current_board=endgame_board,
            input_info={"side": chess.WHITE, "self_initial_time": 180, "base_initial_time": 180},
            lucas_analytics={"eff_mob": 12},
            sharpness=0.15,
            moderate_sharpness_breadth_bonus=1,
            opening_breadth_strength_bonus=0,
            midgame_breadth_strength_bonus=0,
            mood="confident",
            log="",
        )
        br_d1 = human_search.decide_breadth_recalibrated(stub, total_time=1.8)
        stub.playing_level = 3
        br_d3 = human_search.decide_breadth_recalibrated(stub, total_time=1.8)
        self.assertLessEqual(br_d1, 3)
        self.assertGreater(br_d3, br_d1)


class TestHumanSearchEngineIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(playing_level=2)
        cls.input_dic = {
            "fens": [
                "r2q1rk1/pp3ppp/2p1pn2/4Q3/2P5/P7/1P3PPP/R1B2RK1 w - - 1 15",
                "r2q1rk1/pp3ppp/2p1pn2/4Q1B1/2P5/P7/1P3PPP/R4RK1 b - - 2 15",
                "rq3rk1/pp3ppp/2p1pn2/4Q1B1/2P5/P7/1P3PPP/R4RK1 w - - 3 16",
            ],
            "self_clock_times": [49, 41, 40],
            "opp_clock_times": [51, 50, 48],
            "last_moves": ["c1g5", "d8b8"],
            "side": chess.WHITE,
            "self_initial_time": 60,
            "opp_initial_time": 60,
            "opp_rating": 2500,
            "self_rating": 2500,
        }

    @classmethod
    def tearDownClass(cls):
        cls.engine.close_engines()

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.set_human_search_mode("not_a_mode")

    def test_all_modes_make_legal_moves_and_ponders(self):
        board = chess.Board(self.input_dic["fens"][-1])
        for mode in ("legacy", "recalibrated", "myopic_tree"):
            self.engine.set_human_search_mode(mode)
            self.engine.update_info(self.input_dic)
            out = self.engine.make_move(log=False, seed=12345)
            mv = chess.Move.from_uci(out["move_made"])
            self.assertIn(mv, board.legal_moves)
            self.assertGreater(float(out["time_take"]), 0.0)
            if out["ponder_dic"] is not None:
                for bfen, entry in out["ponder_dic"].items():
                    b = chess.Board()
                    b.set_board_fen(bfen)
                    b.turn = chess.WHITE
                    self.assertIn(chess.Move.from_uci(entry["move"]), b.legal_moves)


if __name__ == "__main__":
    unittest.main()
