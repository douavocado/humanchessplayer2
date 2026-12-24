"""Tests for the portable move-probability model interface.

The engine must be able to swap probability models (the legacy phase-blend
scorers + AlterMoveProbNN, or a direct policy net from the research
workspace, or anything else conforming to ProbModel) without touching
engine code. These pin the contract, a trivial fake model, factory
resolution, the legacy path's equivalence with the old functions, and the
policy-net model (when its checkpoint is present).
"""
import os
import unittest

import chess

from common.board_information import phase_of_game
from common.constants import PROB_MODEL
from common.platform_compat import REPO_ROOT
from engine_components import prob_models
from engine_components.prob_models import (
    LegacyProbModel,
    MoveContext,
    PolicyNetProbModel,
    ProbModel,
    build_prob_model,
    history_from_prev_boards,
    position_history_from_fens,
    resolve_weights,
)


# A flat policy over the legal moves: deterministic and normalised. Used to
# prove swapping works without loading any weights.
class UniformProbModel(ProbModel):
    name = "uniform"

    def predict(self, ctx):
        legal = list(ctx.board.legal_moves)
        return {m.uci(): 1.0 / len(legal) for m in legal}


# A three-FEN window from the midgame_reference scenario: HIST_FEN -> b4c3 ->
# PREV_FEN -> d4e5 -> MIDGAME_FEN. Used so the legacy alter features that
# read prev boards have a real move tail to work on.
HIST_FEN = "r2qk2r/pp3ppp/2p1pn2/4n3/1bPP4/P1N5/1P2QPPP/R1B2RK1 b kq - 1 12"
PREV_FEN = "r2qk2r/pp3ppp/2p1pn2/4n3/2PP4/P1b5/1P2QPPP/R1B2RK1 w kq - 0 13"
MIDGAME_FEN = "r2qk2r/pp3ppp/2p1pn2/4P3/2P5/P1b5/1P2QPPP/R1B2RK1 b kq - 0 13"


class TestContextAndNormalisation(unittest.TestCase):
    def test_default_context_fields(self):
        board = chess.Board()
        ctx = MoveContext(board=board, game_phase="opening")
        self.assertIs(ctx.board, board)
        self.assertEqual(ctx.game_phase, "opening")

    def test_predict_moves_normalises_and_sorts(self):
        model = UniformProbModel()
        ctx = MoveContext(board=chess.Board())
        moves = model.predict_moves(ctx)
        self.assertAlmostEqual(sum(moves.values()), 1.0, places=9)
        self.assertEqual(len(moves), chess.Board().legal_moves.count())
        values = list(moves.values())
        self.assertEqual(values, sorted(values, reverse=True))
        # every key is a legal uci move
        legal = {m.uci() for m in chess.Board().legal_moves}
        self.assertEqual(set(moves), legal)

    def test_predict_moves_collapses_a_zero_distribution_to_empty(self):
        class ZeroModel(ProbModel):
            def predict(self, ctx):
                return {"e2e4": 0.0}

        self.assertEqual(ZeroModel().predict_moves(MoveContext(board=chess.Board())), {})

    def test_post_process_runs_after_adjust(self):
        calls = []

        class AdjustModel(ProbModel):
            apply_adjust = True

            def predict(self, ctx):
                calls.append("predict")
                return {"e2e4": 0.6, "d2d4": 0.4}

            def post_process(self, ctx, move_dic):
                calls.append("post")
                return {"e2e4": move_dic["e2e4"] * 10, "d2d4": move_dic["d2d4"]}

        # stockfish_eval_cp of 800 pushes power_factor up, flattening the
        # distribution (the e4 lead shrinks); post_process then re-inflates.
        ctx = MoveContext(board=chess.Board(), stockfish_eval_cp=800,
                          pieces_left=32)
        out = AdjustModel().predict_moves(ctx)
        self.assertEqual(calls, ["predict", "post"])
        self.assertAlmostEqual(sum(out.values()), 1.0)
        self.assertGreater(out["e2e4"], 0.6)

    def test_apply_adjust_true_matches_apply_adjust_function(self):
        ctx = MoveContext(board=chess.Board(), stockfish_eval_cp=800,
                          pieces_left=32, mood="confident")
        raw = {"e2e4": 0.6, "d2d4": 0.4}
        direct = prob_models.apply_adjust(ctx, raw)
        total = sum(direct.values())
        expected = {k: float(v) / total for k, v in
                    sorted(direct.items(), key=lambda kv: kv[1], reverse=True)}

        class M(ProbModel):
            apply_adjust = True

            def predict(self, c):
                return dict(raw)

        out = M().predict_moves(ctx)
        self.assertEqual(list(out), list(expected))
        for k, v in expected.items():
            self.assertAlmostEqual(out[k], v, places=6)


class TestFactory(unittest.TestCase):
    def test_default_constant_is_transformer_checkpoint(self):
        self.assertEqual(PROB_MODEL, "policy_tr_mixed_pin_e8.pt")

    def test_build_legacy(self):
        model = build_prob_model("legacy")
        self.assertIsInstance(model, LegacyProbModel)
        self.assertEqual(model.apply_adjust, False)

    def test_build_instance_passthrough(self):
        m = UniformProbModel()
        self.assertIs(build_prob_model(m), m)

    def test_build_class_instantiates(self):
        self.assertIsInstance(build_prob_model(UniformProbModel), UniformProbModel)

    def test_unknown_raises(self):
        with self.assertRaises(ValueError):
            build_prob_model("not-a-model")

    def test_resolve_weights_finds_checkpoints(self):
        p = resolve_weights("policy_m2_mixed.pt")
        self.assertTrue(os.path.isfile(p), p)
        self.assertTrue(p.endswith(os.path.join("models", "model_weights",
                                                "policy_m2_mixed.pt")))

    def test_build_policy_by_filename(self):
        model = build_prob_model("policy_m2_mixed.pt")
        self.assertIsInstance(model, PolicyNetProbModel)
        self.assertTrue(model.uses_history)

    def test_build_policy_by_abs_path(self):
        abs_path = str(REPO_ROOT / "models" / "model_weights" /
                       "policy_m11_full.pt")
        model = PolicyNetProbModel(abs_path)
        self.assertFalse(model.uses_history)


class TestHistoryReconstruction(unittest.TestCase):
    # A real 2-ply tail from the midgame_reference scenario window.
    FENS = (
        "r2qk2r/pp3ppp/2p1pn2/4n3/1bPP4/P1N5/1P2QPPP/R1B2RK1 b kq - 1 12",
        "r2qk2r/pp3ppp/2p1pn2/4n3/2PP4/P1b5/1P2QPPP/R1B2RK1 w kq - 0 13",
        "r2qk2r/pp3ppp/2p1pn2/4P3/2P5/P1b5/1P2QPPP/R1B2RK1 b kq - 0 13",
    )

    def test_history_from_prev_boards_from_stack(self):
        b0 = chess.Board(self.FENS[0])
        b0.push(chess.Move.from_uci("b4c3"))
        prev = chess.Board(self.FENS[0])
        hist = history_from_prev_boards(b0, prev, None)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["from"], chess.B4)
        self.assertEqual(hist[0]["to"], chess.C3)

    def test_history_from_prev_boards_without_stack(self):
        prev = chess.Board(self.FENS[0])
        cur = prev.copy()
        cur.push(chess.Move.from_uci("b4c3"))
        bare = chess.Board(cur.fen())  # empty move stack
        hist = history_from_prev_boards(bare, prev, None)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["from"], chess.B4)
        self.assertEqual(hist[0]["to"], chess.C3)

    def test_position_history_from_fens(self):
        # the FEN window oldest -> newest; only reachable steps are used
        cur = chess.Board(self.FENS[-1])
        hist = position_history_from_fens(cur, self.FENS)
        self.assertEqual(len(hist), 2)
        self.assertEqual(hist[0]["from"], chess.B4)
        self.assertEqual(hist[0]["to"], chess.C3)
        self.assertEqual(hist[0]["piece"], chess.BISHOP)
        self.assertEqual(hist[1]["from"], chess.D4)
        self.assertEqual(hist[1]["to"], chess.E5)


class TestLegacyEquivalence(unittest.TestCase):
    """The legacy model through the portable interface reproduces the old
    engine_components.human_move_logic functions exactly."""

    @classmethod
    def setUpClass(cls):
        from engine import Engine
        cls.engine = Engine(log_file=None, prob_model="legacy")
        cls.engine.input_info["side"] = chess.BLACK
        cls.engine.input_info["self_clock_times"] = [30]
        cls.engine.input_info["opp_clock_times"] = [30]
        cls.engine.input_info["self_initial_time"] = 60
        cls.engine.input_info["opp_initial_time"] = 60
        # Three positions so the FEN window has a real 2-move tail behind
        # MIDGAME_FEN (alter's repeat/takeback features need prev boards that
        # actually reach the board).
        cls.engine.input_info["fens"] = [HIST_FEN, PREV_FEN, MIDGAME_FEN]
        cls.engine.stockfish_analysis = [{
            "score": chess.engine.PovScore(chess.engine.Cp(100), chess.BLACK)}]

    @classmethod
    def tearDownClass(cls):
        cls.engine.close_engines()

    def test_raw_matches_old_get_human_probabilities(self):
        from engine_components import human_move_logic
        board = chess.Board(MIDGAME_FEN)
        game_phase = phase_of_game(board)
        old = human_move_logic.get_human_probabilities(self.engine, board,
                                                       game_phase, log=False)
        new = self.engine.get_human_probabilities(board, game_phase, log=False)
        self.assertEqual(set(old), set(new))
        for k in old:
            self.assertAlmostEqual(float(old[k]), float(new[k]), places=9)

    def test_full_path_matches_old_raw_then_alter_nn(self):
        board = chess.Board(MIDGAME_FEN)
        game_phase = phase_of_game(board)
        raw = self.engine.get_human_probabilities(board, game_phase, log=False)
        old_altered = self.engine._alter_move_prob_nn(raw, board, None, None,
                                                      log=False)
        new = self.engine.get_human_move_probs(board, log=False)
        self.assertEqual(set(old_altered), set(new))
        for k in old_altered:
            self.assertAlmostEqual(float(old_altered[k]), float(new[k]),
                                   places=5)

    def test_legacy_internals_accessible(self):
        model = self.engine.prob_model
        self.assertEqual(set(model.scorers), set(model.human_scorers))
        self.assertIs(model.alter_model, model.move_prob_altering_model)

    def test_get_human_probabilities_includes_adjust(self):
        # The old get_human_probabilities output is blend + adjust_human_prob
        # (not the bare blend). Force a non-trivial power_factor: winning eval
        # and few pieces left, so the adjust step visibly reshapes it.
        from engine_components.prob_models import apply_adjust
        board = chess.Board("8/8/8/3k4/8/8/3QK3/8 w - - 0 50")
        self.engine.input_info["side"] = chess.WHITE
        self.engine.input_info["fens"] = [board.fen()]
        self.engine.stockfish_analysis = [{
            "score": chess.engine.PovScore(chess.engine.Cp(900), chess.WHITE)}]
        try:
            got = self.engine.get_human_probabilities(board, phase_of_game(board),
                                                      log=False)
            ctx = self.engine.prob_model  # via context helper below
            from engine_components.human_move_logic import _context_for
            ctx = _context_for(self.engine, board)
            blend = self.engine.prob_model.predict(ctx)
            adjusted = apply_adjust(ctx, blend)
            # the adjust must actually have done something here
            self.assertGreater(max(abs(float(adjusted[k]) - float(blend[k]))
                                   for k in blend), 1e-4)
            self.assertEqual(set(got), set(adjusted))
            for k in adjusted:
                self.assertAlmostEqual(float(got[k]), float(adjusted[k]),
                                       places=9)
        finally:
            self.engine.input_info["side"] = chess.BLACK
            self.engine.input_info["fens"] = [HIST_FEN, PREV_FEN, MIDGAME_FEN]
            self.engine.stockfish_analysis = [{
                "score": chess.engine.PovScore(chess.engine.Cp(100), chess.BLACK)}]

    def test_dists_prior_is_get_human_probabilities(self):
        board = chess.Board(MIDGAME_FEN)
        final, prior = self.engine.get_human_move_dists(board, log=False)
        self.assertEqual(prior, self.engine.get_human_probabilities(
            board, phase_of_game(board), log=False))
        self.assertEqual(final, self.engine.get_human_move_probs(board, log=False))


class TestPolicyModelInEngine(unittest.TestCase):
    """Swapping the engine to a direct policy net end-to-end."""

    @classmethod
    def setUpClass(cls):
        from engine import Engine
        cls.engine = Engine(log_file=None, prob_model="policy_m2_mixed.pt")

    @classmethod
    def tearDownClass(cls):
        cls.engine.close_engines()

    def test_prob_model_is_policy_net(self):
        self.assertIsInstance(self.engine.prob_model, PolicyNetProbModel)
        self.assertNotIsInstance(self.engine.prob_model, LegacyProbModel)

    def test_probs_cover_legal_moves_and_normalise(self):
        board = chess.Board(MIDGAME_FEN)
        probs = self.engine.get_human_move_probs(board, log=False)
        legal = {m.uci() for m in board.legal_moves}
        self.assertEqual(set(probs), legal)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertEqual(list(probs.values()),
                         sorted(probs.values(), reverse=True))

    def test_set_prob_model_swaps_at_runtime(self):
        # live swap from the Control Centre (apply_live_params -> this)
        self.engine.input_info["side"] = chess.BLACK
        self.engine.input_info["fens"] = [HIST_FEN, PREV_FEN, MIDGAME_FEN]
        try:
            desc = self.engine.set_prob_model("legacy")
            self.assertIn("legacy", desc)
            self.assertIsInstance(self.engine.prob_model, LegacyProbModel)
            board = chess.Board(MIDGAME_FEN)
            legal = {m.uci() for m in board.legal_moves}
            probs = self.engine.get_human_move_probs(board, log=False)
            self.assertEqual(set(probs), legal)
            desc2 = self.engine.set_prob_model("policy_m2_mixed.pt")
            self.assertIn("policy_m2_mixed.pt", desc2)
            self.assertIsInstance(self.engine.prob_model, PolicyNetProbModel)
        finally:
            # leave the class fixture's engine on the policy model
            self.engine.set_prob_model("policy_m2_mixed.pt")

    def test_make_move_uses_policy_model(self):
        import random

        import numpy as np
        import torch

        from testing.engine_parity.scenarios import SCENARIOS, SEEDS
        scenario = SCENARIOS["midgame_reference"]
        seed = SEEDS[0]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.engine.update_info(scenario["info_dic"])
        result = self.engine.make_move(log=False, seed=seed)
        board = self.engine.current_board
        self.assertIn(chess.Move.from_uci(result["move_made"]),
                      board.legal_moves)


class TestWipeHistoryMemory(unittest.TestCase):
    """The engine's per-game FEN memory and _context_for using it after a
    client-side history wipe (see testing/client/test_wipe_fen_history.py)."""

    class _FakeEngine:
        def __init__(self, fens, side=chess.WHITE):
            self.input_info = {"fens": list(fens), "side": side,
                               "last_moves": []}
            self._fen_history = []

    def test_splice_window_overlap_and_wipe(self):
        from engine_components.state import _splice_fen_window
        a, b, c, d = "fen-a", "fen-b", "fen-c", "fen-d"
        self.assertEqual(_splice_fen_window([a, b, c], [b, c, d]),
                         [a, b, c, d])
        # a wiped window starts a fresh history
        self.assertEqual(_splice_fen_window([a, b, c], [d]), [d])
        # unchanged window is a no-op
        self.assertEqual(_splice_fen_window([a, b, c], [a, b, c]),
                         [a, b, c])

    def test_context_for_prefers_remembered_chain_after_wipe(self):
        from engine_components.human_move_logic import _context_for
        # the full 8-fen chain from the 2026-12-23 wipe, and the wiped
        # window the client now sends (single fen)
        fens = [
            'r1bq1rk1/pp2ppbp/2p2np1/6B1/3PB3/2P2N2/PP2QPPP/R3K2R w KQ - 4 11',
            'r1bq1rk1/pp2ppbp/2p2np1/6B1/3P4/2PB1N2/PP2QPPP/R3K2R b KQ - 5 11',
            'r2q1rk1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N2/PP2QPPP/R3K2R w KQ - 6 12',
            'r2q1rk1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N2/PP2QPPP/2KR3R b - - 7 12',
            'r2qr1k1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N2/PP2QPPP/2KR3R w - - 8 13',
            'r2qr1k1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N1P/PP2QPP1/2KR3R b - - 0 13',
            'r2qr1k1/pp2ppbp/2p1bnp1/6B1/3P4/2PB1N1P/PP2QPP1/2KR3R w - - 1 14',
            'r2qr1k1/pp2ppbp/2p1bnp1/6B1/3P4/2PB1N1P/PP2QPP1/1K1R3R b - - 2 14',
        ]
        board = chess.Board(fens[-1])
        eng = self._FakeEngine([fens[-1]], side=chess.BLACK)
        eng._fen_history = list(fens)
        ctx = _context_for(eng, board)
        self.assertEqual(len(ctx.hist), 4)
        self.assertIsNotNone(ctx.prev_board)
        self.assertIsNotNone(ctx.prev_prev_board)
        # without the memory, the wiped window gives no history
        eng2 = self._FakeEngine([fens[-1]], side=chess.BLACK)
        ctx2 = _context_for(eng2, board)
        self.assertIsNone(ctx2.hist)
        self.assertIsNone(ctx2.prev_board)

    def test_update_info_remembers_the_chain_and_resets_on_new_game(self):
        from engine_components.state import update_info
        # a minimal stub engine that only supports what update_info touches
        from unittest.mock import MagicMock
        eng = MagicMock()
        eng.log = ""
        eng.input_info = {}
        eng._last_seen_ply = None
        eng.game_pace_sf = 1.0
        eng._fen_history = []
        eng.opening_book_fast_path = False

        start = chess.Board()
        mv1 = chess.Board()
        mv1.push_uci("e2e4")
        mv2 = chess.Board()
        mv2.push_uci("e2e4")
        mv2.push_uci("e7e5")
        update_info(eng, {"fens": [start.fen(), mv1.fen()],
                          "last_moves": ["e2e4"], "side": chess.BLACK},
                    auto_update_analytics=False)
        self.assertEqual(eng._fen_history, [start.fen(), mv1.fen()])
        # a wiped window of just the current position keeps the memory
        # (fens_history not set, window not a suffix overlap -> splice starts
        # over; this is the client's job via fens_history)
        update_info(eng, {"fens": [start.fen(), mv1.fen(), mv2.fen()],
                          "last_moves": ["e2e4", "e7e5"], "side": chess.WHITE},
                    auto_update_analytics=False)
        self.assertEqual(eng._fen_history,
                         [start.fen(), mv1.fen(), mv2.fen()])
        # a new game (ply goes backwards) replaces the memory
        fresh = chess.Board()
        update_info(eng, {"fens": [fresh.fen()], "last_moves": [],
                          "side": chess.WHITE},
                    auto_update_analytics=False)
        self.assertEqual(eng._fen_history, [fresh.fen()])


class TestTransformerPolicyCheckpoint(unittest.TestCase):
    """The Chessformer-style square-token transformer checkpoint loads and
    runs through the same PolicyNetProbModel / Engine path."""

    WEIGHTS = "policy_tr_mixed_pin_e8.pt"

    @classmethod
    def setUpClass(cls):
        cls.model = PolicyNetProbModel(resolve_weights(cls.WEIGHTS))

    def test_loads_transformer_body(self):
        net = self.model.model.net
        self.assertEqual(net.body, "transformer")
        self.assertEqual(net.head_type, "mlp")
        self.assertTrue(self.model.uses_history)
        self.assertEqual(self.model.model.hist_len, 4)
        self.assertTrue(self.model.model.pin_aware)
        self.assertEqual(net.transformer.in_proj.in_channels, 59)

    def test_probs_cover_legal_moves_and_normalise(self):
        board = chess.Board(MIDGAME_FEN)
        probs = self.model.predict_moves(prob_models.MoveContext(
            board=board, hist=[], mood="confident"))
        legal = {m.uci() for m in board.legal_moves}
        self.assertEqual(set(probs), legal)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertEqual(list(probs.values()),
                         sorted(probs.values(), reverse=True))

    def test_engine_instantiates_with_checkpoint(self):
        from engine import Engine
        eng = Engine(log_file=None, prob_model=self.WEIGHTS)
        try:
            self.assertIsInstance(eng.prob_model, PolicyNetProbModel)
            probs = eng.get_human_move_probs(chess.Board(MIDGAME_FEN), log=False)
            self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        finally:
            eng.close_engines()


if __name__ == "__main__":
    unittest.main()
