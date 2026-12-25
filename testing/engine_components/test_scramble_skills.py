"""Unit tests for time-scramble speed, mouse-proximity / same-piece streaks,
focused winning conversion, and follow-on premove generation.
"""
from __future__ import annotations

import random
import unittest

import chess
import chess.engine
import numpy as np

from common.board_information import (
    designated_lead_passer,
    focused_win_conversion_score,
    mouse_streak_score,
    resolve_own_last_move,
)
from common.utils import check_safe_premove
from engine_components import decision_logic, premover, stockfish_move_logic
from engine_components.human_move_logic import (
    human_endgame_progress_adjustments,
    human_scramble_mouse_adjustments,
)


class _StubSF:
    """Lightweight deterministic Stockfish stand-in returning scripted multipv lines."""

    def __init__(self, lines_by_board_fen: dict[str, list[tuple[str, chess.engine.Score]]]):
        self._lines = lines_by_board_fen

    def analyse(self, board: chess.Board, limit=None, multipv=1, root_moves=None):
        raw = self._lines.get(board.board_fen(), [])
        entries = []
        for uci, sc in raw:
            mv = chess.Move.from_uci(uci)
            if root_moves is not None and mv not in root_moves:
                continue
            entries.append({"pv": [mv], "score": chess.engine.PovScore(sc, board.turn)})
        if not entries:
            mv = next(iter(board.legal_moves))
            entries = [{"pv": [mv], "score": chess.engine.PovScore(chess.engine.Cp(0), board.turn)}]
        if multipv == 1:
            return entries[0]
        return entries[:multipv]


class _StubEngine:
    def __init__(self, sf=None, *, own_time=4.0, opp_time=10.0, initial_time=60.0, side=chess.WHITE):
        self.stockfish_engine = sf
        self.log = ""
        self.quickness = 2.2
        self.mood = "hurry"
        self.sharpness = 0.15
        self.ambiguity = 2
        self.ambiguity_forced_snap_delta = 0.12
        self.ambiguity_messy_snap_delta = 0.12
        self.game_snap_gate = 0.75
        self.game_premove_sf = 1.5
        self.game_scramble_skill = 0.85
        self.midgame_premove_veto_p = 1.0
        self.opponent_just_blundered = False
        self.just_blundered = False
        self.current_board = chess.Board()
        self._fen_history = []
        self.stockfish_analysis = []
        self.input_info = {
            "side": side,
            "self_initial_time": initial_time,
            "opp_initial_time": initial_time,
            "self_clock_times": [own_time],
            "opp_clock_times": [opp_time],
            "last_moves": [],
            "fens": [],
            "self_rating": 2400,
            "opp_rating": 2400,
        }

    @property
    def scramble_veto_p(self):
        return 0.95

    def _own_time_or_none(self):
        clocks = self.input_info.get("self_clock_times") or []
        return clocks[-1] if clocks else None

    def get_stockfish_move(self, board=None, analysis=None, last_move_uci=None, log=True):
        return stockfish_move_logic.get_stockfish_move(
            self, board=board, analysis=analysis, last_move_uci=last_move_uci, log=log
        )


class TestScrambleThinkTimeBugFix(unittest.TestCase):
    def test_non_human_filter_scramble_clamps_to_instant_floor(self):
        """Regression for the 1.0s sleep bug when obvious=False and human_filters=False."""
        eng = _StubEngine(own_time=4.0, opp_time=8.0, initial_time=60.0)
        for seed in range(10):
            np.random.seed(seed)
            t = decision_logic.get_time_taken(eng, obvious=False, human_filters=False)
            self.assertLessEqual(t, 0.20, f"Expected ~0.1s scramble move time, got {t}s")


class TestMouseProximityAndSamePieceStreaks(unittest.TestCase):
    def test_same_piece_forward_streak_beats_distant_piece_and_undo_yoyo(self):
        # White just played Rd1-d4 (cursor on d4); Black played Kg7-g8.
        # Candidates of equal eval:
        #  - Rd4-d7 (same piece forward continuation: 0 cursor travel + streak bonus)
        #  - Rd4-d1 (same piece immediate non-capture undo: penalised!)
        #  - Kh1-g2 (far corner piece: high Euclidean cursor travel cost)
        board = chess.Board("6k1/8/8/8/3R4/8/8/7K w - - 2 40")
        own_last = chess.Move.from_uci("d1d4")

        d_cont, s_cont, u_cont = mouse_streak_score(board, chess.Move.from_uci("d4d7"), own_last, own_time=4.0)
        d_undo, s_undo, u_undo = mouse_streak_score(board, chess.Move.from_uci("d4d1"), own_last, own_time=4.0)
        d_far, s_far, u_far = mouse_streak_score(board, chess.Move.from_uci("h1g2"), own_last, own_time=4.0)

        self.assertGreater(s_cont, 2.0)
        self.assertEqual(u_cont, 0.0)
        self.assertEqual(s_undo, 0.0)
        self.assertGreater(u_undo, 1.5)
        self.assertGreater(d_far, d_cont + 4.0)

        net_cont = s_cont - d_cont - u_cont
        net_undo = s_undo - d_undo - u_undo
        net_far = s_far - d_far - u_far
        self.assertGreater(net_cont, net_undo + 3.0)
        self.assertGreater(net_cont, net_far + 5.0)

    def test_capture_back_to_previous_square_is_not_penalised_as_undo(self):
        # White played Rd1-d4, Black played Bc5-d1, White recaptures Rd4xd1!
        board = chess.Board("6k1/8/8/8/3R4/8/8/3b3K w - - 0 41")
        own_last = chess.Move.from_uci("d1d4")
        _, s_cap, u_cap = mouse_streak_score(board, chess.Move.from_uci("d4d1"), own_last, own_time=4.0)
        self.assertEqual(u_cap, 0.0)
        self.assertGreater(s_cap, 0.0)

    def test_human_scramble_mouse_adjustments_inactive_above_15s_or_without_history(self):
        board = chess.Board("6k1/8/8/8/3R4/8/8/7K w - - 2 40")
        evals = {"d4d7": [50, 1], "h1g2": [50, 1]}
        # Inactive at >= 15s
        self.assertEqual(
            human_scramble_mouse_adjustments(board, evals, 20.0, {"last_moves": ["d1d4", "g7g8"]}),
            {},
        )
        # Inactive when last_moves empty (preserves parity tests)
        self.assertEqual(
            human_scramble_mouse_adjustments(board, evals, 5.0, {"last_moves": []}),
            {},
        )
        # Active at 5s with history: rewards d4d7 over h1g2 by >120cp!
        adj = human_scramble_mouse_adjustments(board, evals, 5.0, {"last_moves": ["d1d4", "g7g8"]})
        self.assertGreater(adj["d4d7"] - adj["h1g2"], 120.0)


class TestFocusedWinningScrambleConversion(unittest.TestCase):
    def test_commits_to_single_lead_passer_and_penalises_random_flank_pawn_pushes(self):
        # White is up a Rook + passed a5 pawn, plus unpassed flank pawns g2, h2.
        board = chess.Board("6k1/8/6p1/P6p/8/8/6PP/3R2K1 w - - 0 42")
        lead = designated_lead_passer(board, chess.WHITE)
        self.assertEqual(lead, chess.A5)

        b_lead, p_lead = focused_win_conversion_score(
            board, chess.Move.from_uci("a5a6"), own_time=5.0, best_eval=750
        )
        b_flank, p_flank = focused_win_conversion_score(
            board, chess.Move.from_uci("h2h3"), own_time=5.0, best_eval=750
        )
        self.assertGreater(b_lead, 4.0)
        self.assertEqual(p_lead, 0.0)
        self.assertEqual(b_flank, 0.0)
        self.assertGreater(p_flank, 1.5)

    def test_clears_own_rook_blocking_lead_passer_path(self):
        # Classic rook-in-front-of-passer position: Ra8 blocks White's a6 passer.
        board = chess.Board("R5k1/8/P7/8/8/8/8/6K1 w - - 0 50")
        b_clear, p_clear = focused_win_conversion_score(
            board, chess.Move.from_uci("a8b8"), own_time=6.0, best_eval=800
        )
        b_stay, _ = focused_win_conversion_score(
            board, chess.Move.from_uci("g1f2"), own_time=6.0, best_eval=800
        )
        self.assertEqual(p_clear, 0.0)
        self.assertGreater(b_clear, b_stay)

    def test_rewards_piece_trade_simplification_when_ahead_even_with_many_opp_pieces(self):
        # Opponent has 6 non-king pieces/pawns (> LIQUIDATE_MAX_OPP_PIECES=4)
        # and White has MORE time than Black (so sacrificial liquidation.py is inactive).
        # White is up a Queen and can trade Rooks (Rd1xd7) cleanly!
        board = chess.Board("6k1/pp1r1ppp/8/8/8/2Q5/PP4PP/3R2K1 w - - 0 28")
        b_trade, p_trade = focused_win_conversion_score(
            board, chess.Move.from_uci("d1d7"), own_time=8.0, best_eval=900
        )
        _b_flank, p_flank = focused_win_conversion_score(
            board, chess.Move.from_uci("h2h3"), own_time=8.0, best_eval=900
        )
        self.assertGreater(b_trade, 2.0)
        self.assertEqual(p_trade, 0.0)
        self.assertGreater(p_flank, 1.5)

        # Also check human midgame progress adjustments under low clock:
        evals = {"d1d7": [640, 1], "h2h3": [635, 1]}
        adj = human_endgame_progress_adjustments(
            board, evals, "midgame", liq_urgency=0.0, own_time=8.0
        )
        self.assertGreater(adj.get("d1d7", 0.0), 50.0)
        self.assertLess(adj.get("h2h3", 0.0), -40.0)

    def test_heavily_penalises_stalemate_throw_in_winning_scramble(self):
        # K+Q vs bare K on h8: Qf6-g6 is STALEMATE, Qf6-g7# is CHECKMATE!
        board = chess.Board("7k/8/5QK1/8/8/8/8/8 w - - 0 60")
        b_mate, p_mate = focused_win_conversion_score(
            board, chess.Move.from_uci("f6g7"), own_time=3.0, best_eval=2500, mate_in=1
        )
        b_stale, p_stale = focused_win_conversion_score(
            board, chess.Move.from_uci("f6g6"), own_time=3.0, best_eval=2500
        )
        self.assertGreaterEqual(b_mate, 10.0)
        self.assertEqual(p_mate, 0.0)
        self.assertEqual(b_stale, 0.0)
        self.assertGreaterEqual(p_stale, 8.0)

    def test_stockfish_move_closes_short_mate_even_when_ahead_on_clock(self):
        # White has M1 (f6g7) with own_time=5s > opp_time=3s (used to fail opp_time > own_time!).
        board = chess.Board("7k/8/5QK1/8/8/8/8/8 w - - 0 60")
        analysis = [
            {"pv": [chess.Move.from_uci("f6g7")], "score": chess.engine.PovScore(chess.engine.Mate(1), chess.WHITE)},
            {"pv": [chess.Move.from_uci("f6f7")], "score": chess.engine.PovScore(chess.engine.Mate(2), chess.WHITE)},
            {"pv": [chess.Move.from_uci("g6h5")], "score": chess.engine.PovScore(chess.engine.Cp(900), chess.WHITE)},
        ]
        eng = _StubEngine(own_time=5.0, opp_time=3.0)
        eng.game_scramble_skill = 1.0
        random.seed(7)
        np.random.seed(7)
        chosen = eng.get_stockfish_move(board=board, analysis=analysis, last_move_uci="f5f6", log=False)
        self.assertEqual(chosen, "f6g7")

    def test_short_mate_auto_close_is_gated_to_scramble_clock(self):
        from unittest.mock import patch
        board = chess.Board("7k/8/5QK1/8/8/8/8/8 w - - 0 60")
        analysis = [
            {"pv": [chess.Move.from_uci("f6g7")], "score": chess.engine.PovScore(chess.engine.Mate(1), chess.WHITE)},
            {"pv": [chess.Move.from_uci("f6f7")], "score": chess.engine.PovScore(chess.engine.Mate(2), chess.WHITE)},
            {"pv": [chess.Move.from_uci("g6h5")], "score": chess.engine.PovScore(chess.engine.Cp(900), chess.WHITE)},
        ]
        eng = _StubEngine(own_time=40.0, opp_time=40.0)
        eng.game_scramble_skill = 1.0
        with patch.object(stockfish_move_logic.np.random, "random", return_value=0.0):
            eng.get_stockfish_move(board=board, analysis=analysis, last_move_uci="f5f6", log=True)
        self.assertNotIn("Spotted mate", eng.log)

    def test_non_human_filter_time_falls_back_to_default_above_scramble_clock(self):
        eng = _StubEngine(own_time=40.0, opp_time=40.0, initial_time=60.0)
        t = decision_logic.get_time_taken(eng, obvious=False, human_filters=False)
        self.assertIn("Non-human-filter move above scramble clock", eng.log)
        # Default 1.0s before the global pace scaling (PACE_SCALE).
        self.assertGreater(t, 0.5)


class TestPremoveCursorAndFollowOnChains(unittest.TestCase):
    def test_resolve_own_last_move_guards_against_accidental_opp_move_arg(self):
        board = chess.Board("6k1/8/8/P7/8/8/6K1/8 w - - 0 40")
        board.push_uci("a5a6")  # our move
        board.push_uci("g8f7")  # opp move
        # Even if caller mistakenly passed opp's move "g8f7", resolve_own_last_move
        # recovers our own move "a5a6" from move_stack[-2]!
        resolved = resolve_own_last_move(board, last_move_uci="g8f7")
        self.assertEqual(resolved, chess.Move.from_uci("a5a6"))

    def test_get_premove_uses_our_cursor_square_and_handles_giving_check(self):
        # White just played Rb1-b7+ (giving check on Black's king on g7!).
        # Make sure get_premove does NOT crash on dummy_board_2 when board.is_check() is True,
        # and passes "b1b7" (our cursor move, not Black's king evasion) to get_stockfish_move!
        start = chess.Board("8/6k1/8/P7/8/8/6K1/1R6 w - - 0 40")
        start.push_uci("b1b7")  # White just gave check; Black to move!
        self.assertTrue(start.is_check())

        after_evasion = start.copy()
        after_evasion.push_uci("g7f6")

        sf = _StubSF({
            start.board_fen(): [("g7f6", chess.engine.Cp(-800))],
            after_evasion.board_fen(): [
                ("b7c7", chess.engine.Cp(800)),  # cursor on b7 -> 1 sq move with same rook!
                ("g2f3", chess.engine.Cp(800)),  # king far away on g2
            ],
        })
        eng = _StubEngine(sf=sf, own_time=4.0, opp_time=10.0, side=chess.WHITE)
        eng.input_info["last_moves"] = ["b1b7"]

        captured_last_uci = []
        orig_sf_move = eng.get_stockfish_move

        def spy_sf_move(board=None, analysis=None, last_move_uci=None, log=True):
            captured_last_uci.append(last_move_uci)
            return orig_sf_move(board=board, analysis=analysis, last_move_uci=last_move_uci, log=log)

        eng.get_stockfish_move = spy_sf_move
        random.seed(1)
        np.random.seed(1)
        pm = premover.get_premove(eng, start, chess.WHITE, takeback_only=False)
        self.assertEqual(captured_last_uci, ["b1b7"])
        self.assertEqual(pm, "b7c7")

    def test_follow_on_premove_chains_passed_pawn_and_rejects_unsafe_interception(self):
        # Safe passed-pawn promotion ladder: White's pawn just landed on a6 (Black king on h7).
        b_safe = chess.Board("8/7k/P7/8/8/8/6K1/8 b - - 0 45")
        b_after_opp = b_safe.copy()
        b_after_opp.push_uci("h7g7")
        sf_safe = _StubSF({
            b_safe.board_fen(): [("h7g7", chess.engine.Cp(-900))],
            b_after_opp.board_fen(): [
                ("a6a7", chess.engine.Cp(950)),
                ("g2f3", chess.engine.Cp(900)),
            ],
        })
        eng = _StubEngine(sf=sf_safe, own_time=5.0, opp_time=12.0, side=chess.WHITE)
        random.seed(3)
        np.random.seed(3)
        pm = premover.get_follow_on_premove(
            eng,
            b_safe,
            info_dic={
                "fens": [b_safe.fen()],
                "last_moves": ["a5a6"],
                "self_clock_times": [5.0],
                "opp_clock_times": [12.0],
            },
            consecutive_count=1,
        )
        self.assertEqual(pm, "a6a7")

        # Unsafe passed-pawn premove: Black has a Rook on f8 that can play Rf8-a8
        # and capture a7 for free if White premoves a6-a7!
        b_unsafe = chess.Board("5r2/7k/P7/8/8/8/6K1/8 b - - 0 45")
        b_unsafe_after_king = b_unsafe.copy()
        b_unsafe_after_king.push_uci("h7g7")
        sf_unsafe = _StubSF({
            b_unsafe.board_fen(): [("h7g7", chess.engine.Cp(-300))],
            b_unsafe_after_king.board_fen(): [("a6a7", chess.engine.Cp(600))],
        })
        eng_unsafe = _StubEngine(sf=sf_unsafe, own_time=5.0, opp_time=12.0, side=chess.WHITE)
        random.seed(3)
        np.random.seed(3)
        pm_unsafe = premover.get_follow_on_premove(
            eng_unsafe,
            b_unsafe,
            info_dic={
                "fens": [b_unsafe.fen()],
                "last_moves": ["a5a6"],
                "self_clock_times": [5.0],
                "opp_clock_times": [12.0],
            },
            consecutive_count=1,
        )
        self.assertIsNone(pm_unsafe)

    def test_follow_on_premove_skipped_below_min_clock_and_search_is_time_boxed(self):
        # Below FOLLOW_ON_PREMOVE_MIN_CLOCK the search is skipped before any
        # takeback or Stockfish work is done.
        b = chess.Board("8/7k/P7/8/8/8/6K1/8 b - - 0 45")
        sf = _StubSF({b.board_fen(): [("h7g7", chess.engine.Cp(-900))]})
        eng = _StubEngine(sf=sf, own_time=0.3, opp_time=12.0, side=chess.WHITE)
        pm = premover.get_follow_on_premove(
            eng,
            b,
            info_dic={
                "fens": [b.fen()],
                "last_moves": ["a5a6"],
                "self_clock_times": [0.3],
                "opp_clock_times": [12.0],
            },
            consecutive_count=1,
        )
        self.assertIsNone(pm)
        self.assertIn("below", eng.log)

        # Expired budget short-circuits before the expensive full premove search.
        b2 = chess.Board("8/7k/P7/8/8/8/6K1/8 b - - 0 45")
        sf2 = _StubSF({b2.board_fen(): [("h7g7", chess.engine.Cp(-900))]})
        eng2 = _StubEngine(sf=sf2, own_time=5.0, opp_time=12.0, side=chess.WHITE)
        random.seed(3)
        np.random.seed(3)
        pm2 = premover.get_follow_on_premove(
            eng2,
            b2,
            info_dic={
                "fens": [b2.fen()],
                "last_moves": ["a5a6"],
                "self_clock_times": [5.0],
                "opp_clock_times": [12.0],
            },
            consecutive_count=1,
            time_budget=0.0,
        )
        self.assertIsNone(pm2)
        self.assertIn("budget", eng2.log)

    def test_priority_entries_only_used_in_scramble(self):
        # Non-scramble sampling stays the original random 60% subsample.
        from unittest.mock import patch
        board = chess.Board("6k1/pp1r1ppp/8/8/8/2Q5/PP4PP/3R2K1 w - - 0 28")
        analysis = [
            {"pv": [chess.Move.from_uci(m)], "score": chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE)}
            for m, cp in [("d1d7", 900), ("c3c7", 880), ("h2h3", 850), ("g2g3", 840), ("a2a3", 830)]
        ]
        eng = _StubEngine(own_time=40.0, opp_time=40.0, side=chess.WHITE)
        with patch.object(stockfish_move_logic, "_priority_scramble_entries") as prio:
            random.seed(1)
            stockfish_move_logic.get_stockfish_move(eng, board=board, analysis=analysis, log=False)
        prio.assert_not_called()
        eng_low = _StubEngine(own_time=5.0, opp_time=12.0, side=chess.WHITE)
        with patch.object(stockfish_move_logic, "_priority_scramble_entries", return_value=[]) as prio_low:
            random.seed(1)
            stockfish_move_logic.get_stockfish_move(eng_low, board=board, analysis=analysis, log=False)
        prio_low.assert_called_once()


class TestDynamicScramblePremoveSafety(unittest.TestCase):
    """Safety vet tolerance loosens as the scramble clock drops."""

    # Black to move; White premoves g2-g3 onto a square attacked by the black
    # pawn on h4, newly hanging ~1 pawn after a plausible black reply.
    BOARD = chess.Board("4k3/8/8/8/7p/8/6P1/4K3 b - - 0 1")

    def test_tolerance_ramps_between_flag_race_time_and_zero(self):
        eng_high = _StubEngine(own_time=20.0, opp_time=20.0)
        self.assertEqual(
            premover._scramble_premove_safe_tolerance(eng_high),
            premover.SCRAMBLE_PREMOVE_SAFE_TOL_BASE,
        )
        eng_five = _StubEngine(own_time=5.0, opp_time=12.0)
        tol_five = premover._scramble_premove_safe_tolerance(eng_five)
        # At 5s the margin is still below 1 pawn.
        self.assertLess(tol_five, 1.0)
        self.assertGreater(tol_five, premover.SCRAMBLE_PREMOVE_SAFE_TOL_BASE)
        eng_mid = _StubEngine(own_time=2.0, opp_time=12.0)
        tol_mid = premover._scramble_premove_safe_tolerance(eng_mid)
        self.assertGreater(tol_mid, 1.5)
        self.assertLess(tol_mid, premover.SCRAMBLE_PREMOVE_SAFE_TOL_MAX)
        eng_low = _StubEngine(own_time=1.0, opp_time=12.0)
        tol_low = premover._scramble_premove_safe_tolerance(eng_low)
        self.assertAlmostEqual(tol_low, premover.SCRAMBLE_PREMOVE_SAFE_TOL_MAX)
        self.assertGreater(tol_low, tol_mid)

    def test_check_safe_premove_accepts_small_threat_when_tolerance_raised(self):
        self.assertFalse(check_safe_premove(self.BOARD, "g2g3"))
        self.assertTrue(check_safe_premove(self.BOARD, "g2g3", max_extra_threat=1.5))

    def test_get_premove_relaxes_vetting_only_in_scramble_clock(self):
        from unittest.mock import patch
        b = self.BOARD
        after_evasion = b.copy()
        after_evasion.push_uci("e8f7")
        sf = _StubSF({
            b.board_fen(): [("e8f7", chess.engine.Cp(-500))],
            after_evasion.board_fen(): [("g2g3", chess.engine.Cp(0))],
        })
        eng_low = _StubEngine(sf=sf, own_time=2.0, opp_time=12.0, side=chess.WHITE)
        random.seed(1)
        np.random.seed(1)
        with patch.object(premover.np.random, "random", return_value=0.0):
            pm_low = premover.get_premove(eng_low, b, chess.WHITE)
        self.assertEqual(pm_low, "g2g3")

        eng_high = _StubEngine(sf=sf, own_time=20.0, opp_time=12.0, side=chess.WHITE)
        random.seed(1)
        np.random.seed(1)
        pm_high = premover.get_premove(eng_high, b, chess.WHITE)
        self.assertIsNone(pm_high)

    def test_premove_propensity_floored_in_scramble_only(self):
        eng_low = _StubEngine(own_time=2.0, opp_time=12.0)
        eng_low.game_premove_sf = 0.2
        self.assertEqual(
            premover.effective_premove_sf(eng_low),
            premover.SCRAMBLE_PREMOVE_PROPENSITY_FLOOR,
        )
        eng_high = _StubEngine(own_time=20.0, opp_time=20.0)
        eng_high.game_premove_sf = 0.2
        self.assertAlmostEqual(premover.effective_premove_sf(eng_high), 0.2)

    def test_scramble_veto_roll_skip_accepts_candidate_not_midgame_strict_vet(self):
        from unittest.mock import patch
        b = self.BOARD
        after_evasion = b.copy()
        after_evasion.push_uci("e8f7")
        sf = _StubSF({
            b.board_fen(): [("e8f7", chess.engine.Cp(-500))],
            after_evasion.board_fen(): [("g2g3", chess.engine.Cp(0))],
        })

        class _NoVetoEngine(_StubEngine):
            @property
            def scramble_veto_p(self):
                return 0.0

        eng = _NoVetoEngine(sf=sf, own_time=2.0, opp_time=12.0, side=chess.WHITE)
        random.seed(1)
        np.random.seed(1)
        with patch.object(premover.np.random, "random", return_value=0.0):
            pm = premover.get_premove(eng, b, chess.WHITE)
        self.assertEqual(pm, "g2g3")


if __name__ == "__main__":
    unittest.main()
