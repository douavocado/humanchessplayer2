"""Unit and boundary-race tests for consecutive (follow-on) premoves across
the live client (`clients/mp_original.py`), vision turn-detection
(`chessimage/image_scrape_utils.py`), and simulator (`simulation/client_model.py`).
"""
from __future__ import annotations

import random
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

for mod in ("engine", "common.custom_cursor", "pyautogui"):
    sys.modules.setdefault(mod, MagicMock())

import chess

import clients.mp_original as mp
from chessimage.image_scrape_utils import STEP, check_turn_from_last_moved
from common.utils import premove_render_placement
from simulation.client_model import PREMOVE_FIRE_SECS, SimClient
from simulation.latency_model import LatencyModel


class _ClientStateGuard:
    """Context manager saving/restoring `clients.mp_original` module globals."""

    ATTRS = (
        "GAME_INFO",
        "DYNAMIC_INFO",
        "AWAITING_FRESH_SCAN",
        "BOARD_NOT_VISIBLE",
        "PREMOVE_RENDER_PLACEMENT",
        "QUEUED_PREMOVE_UCI",
        "QUEUED_PREMOVE_BASE_BOARD_FEN",
        "CONSECUTIVE_PREMOVE_COUNT",
        "LAST_FOLLOWON_PREMOVE_EPD",
        "HOVER_SQUARE",
        "LAST_MOVE_SECS",
    )

    def __enter__(self):
        self._saved = {k: getattr(mp, k) for k in self.ATTRS}
        self._saved_pos_hist = list(mp.POSITION_HISTORY)
        return self

    def __exit__(self, exc_type, exc, tb):
        for k, v in self._saved.items():
            setattr(mp, k, v)
        mp.POSITION_HISTORY[:] = self._saved_pos_hist


class TestClientConsecutivePremoveChain(unittest.TestCase):
    def test_chaining_two_follow_on_premoves_then_returning_on_our_turn(self):
        """White plays a4-a5 + premoves a5-a6.
        1) Black plays Kg7-f7 and White's premove a5-a6 fires -> still Black's turn.
           await_move detects fired premove, calls ENGINE.get_follow_on_premove (#1),
           and casts follow-on premove a6-a7.
        2) Black plays Kf7-e7 and White's follow-on premove a6-a7 fires -> still Black's turn.
           await_move calls ENGINE.get_follow_on_premove (#2) and casts a7-a8q.
        3) Black plays Ke7-d7 and a7-a8q fires; engine returns None for #3;
           Black then plays Kd7-c7 -> White's turn -> await_move clears chain and returns True.
        """
        b0 = chess.Board("8/6k1/8/P7/8/8/6K1/8 b - - 0 40")  # after White played a4-a5
        b1 = b0.copy()
        b1.push_uci("g7f7")
        b1.push_uci("a5a6")  # after premove #1 fired (Black to move)

        b2 = b1.copy()
        b2.push_uci("f7e7")
        b2.push_uci("a6a7")  # after follow-on premove #2 fired (Black to move)

        b3 = b2.copy()
        b3.push_uci("e7d7")
        b3.push_uci("a7a8q")  # after follow-on premove #3 fired (Black to move)

        b4 = b3.copy()
        b4.push_uci("d7c7")  # finally White's turn

        with _ClientStateGuard():
            mp.GAME_INFO = {
                "playing_side": chess.WHITE,
                "self_initial_time": 60,
                "opp_initial_time": 60,
                "base_initial_time": 60,
                "self_rating": 2400,
                "opp_rating": 2400,
                "bot_moves": 1,
                "caps_lock_used": False,
            }
            mp.DYNAMIC_INFO = {
                "fens": [b0.fen()],
                "self_clock_times": [6.5],
                "opp_clock_times": [12.0],
                "last_moves": ["a4a5"],
            }
            mp.AWAITING_FRESH_SCAN = False
            mp.BOARD_NOT_VISIBLE = False
            mp.QUEUED_PREMOVE_UCI = "a5a6"
            mp.QUEUED_PREMOVE_BASE_BOARD_FEN = b0.board_fen()
            mp.CONSECUTIVE_PREMOVE_COUNT = 0
            mp.LAST_FOLLOWON_PREMOVE_EPD = None

            scan_step = [0]

            def fake_fullimage():
                scan_step[0] += 1
                if scan_step[0] == 1:
                    # Still waiting on Black at b0: must NOT trigger follow-on yet!
                    return
                if scan_step[0] == 2:
                    # Black moved g7f7 and our premove a5a6 fired!
                    mp.DYNAMIC_INFO["fens"].extend([b1.fen()])
                    mp.DYNAMIC_INFO["last_moves"].extend(["g7f7", "a5a6"])
                elif scan_step[0] == 3:
                    # Black moved f7e7 and our follow-on premove a6a7 fired!
                    mp.DYNAMIC_INFO["fens"].extend([b2.fen()])
                    mp.DYNAMIC_INFO["last_moves"].extend(["f7e7", "a6a7"])
                elif scan_step[0] == 4:
                    # Black moved e7d7 and our 2nd follow-on premove a7a8q fired!
                    mp.DYNAMIC_INFO["fens"].extend([b3.fen()])
                    mp.DYNAMIC_INFO["last_moves"].extend(["e7d7", "a7a8q"])
                elif scan_step[0] == 5:
                    # Black moved d7c7 -> now White's turn!
                    mp.DYNAMIC_INFO["fens"].extend([b4.fen()])
                    mp.DYNAMIC_INFO["last_moves"].extend(["d7c7"])

            follow_calls = []

            def fake_follow_on(board, info_dic=None, consecutive_count=1):
                last_stack_uci = board.move_stack[-1].uci() if board.move_stack else None
                follow_calls.append((board.board_fen(), consecutive_count, last_stack_uci))
                if consecutive_count == 1:
                    return "a6a7"
                if consecutive_count == 2:
                    return "a7a8q"
                return None

            cast_calls = []

            def fake_make_premove(pm_uci, expected_board_fen):
                cast_calls.append((pm_uci, expected_board_fen))
                mp.QUEUED_PREMOVE_UCI = pm_uci
                mp.QUEUED_PREMOVE_BASE_BOARD_FEN = expected_board_fen
                return True

            with patch.object(mp, "check_game_end", return_value=False), \
                 patch.object(mp, "is_capslock_on", return_value=False), \
                 patch.object(mp, "update_dynamic_info_from_fullimage", side_effect=fake_fullimage), \
                 patch.object(mp, "scrape_move_change", return_value=None), \
                 patch.object(mp, "make_premove", side_effect=fake_make_premove), \
                 patch.object(mp.ENGINE, "get_follow_on_premove", side_effect=fake_follow_on), \
                 patch.object(mp, "hover"), \
                 patch.object(mp, "wander"):
                res = mp.await_move(arena=False)

            self.assertTrue(res)
            self.assertEqual(
                follow_calls,
                [
                    (b1.board_fen(), 1, "a5a6"),
                    (b2.board_fen(), 2, "a6a7"),
                    (b3.board_fen(), 3, "a7a8q"),
                ],
            )
            self.assertEqual(
                cast_calls,
                [
                    ("a6a7", b1.board_fen()),
                    ("a7a8q", b2.board_fen()),
                ],
            )
            # Once it becomes our turn on b4, chain state must be cleanly reset.
            self.assertIsNone(mp.QUEUED_PREMOVE_UCI)
            self.assertEqual(mp.CONSECUTIVE_PREMOVE_COUNT, 0)
            self.assertEqual(mp.GAME_INFO["bot_moves"], 4)


class TestMakePremoveBoundaryRaces(unittest.TestCase):
    def test_aborts_without_clicking_if_opponent_already_moved_before_preflight(self):
        """Boundary race: opponent moves while get_follow_on_premove was computing,
        so capture_board() inside make_premove already shows the new board."""
        expected_board = chess.Board("8/6k1/P7/8/8/8/6K1/8 b - - 0 41")
        opp_moved_board = expected_board.copy()
        opp_moved_board.push_uci("g7f6")

        fake_img = np.full((8 * STEP, 8 * STEP, 3), 200, dtype=np.uint8)
        with _ClientStateGuard():
            mp.GAME_INFO = {"playing_side": chess.WHITE}
            mp.DYNAMIC_INFO = {"fens": [expected_board.fen()], "self_clock_times": [5.0]}
            mp.QUEUED_PREMOVE_UCI = None

            with patch.object(mp, "is_capslock_on", return_value=False), \
                 patch.object(mp, "capture_board", return_value=fake_img), \
                 patch.object(mp, "_board_is_blank", return_value=False), \
                 patch.object(mp, "get_fen_from_image", return_value=opp_moved_board.fen()), \
                 patch.object(mp, "drag_mouse") as mock_drag:
                ok = mp.make_premove("a6a7", expected_board_fen=expected_board.board_fen())

            self.assertFalse(ok)
            mock_drag.assert_not_called()
            self.assertIsNone(mp.QUEUED_PREMOVE_UCI)

    def test_aborts_without_clicking_if_turn_already_flipped_to_us(self):
        """Boundary race: pre-flight turn check sees it is already our turn."""
        expected_board = chess.Board("8/6k1/P7/8/8/8/6K1/8 b - - 0 41")
        raw_white_fen = chess.Board(expected_board.board_fen() + " w - - 0 1").fen()
        fake_img = np.full((8 * STEP, 8 * STEP, 3), 200, dtype=np.uint8)

        with _ClientStateGuard():
            mp.GAME_INFO = {"playing_side": chess.WHITE}
            mp.DYNAMIC_INFO = {"fens": [expected_board.fen()], "self_clock_times": [5.0]}
            mp.QUEUED_PREMOVE_UCI = None

            # check_turn_from_last_moved returning True on a White-to-move raw FEN
            # means live_turn == chess.WHITE == playing_side -> abort!
            with patch.object(mp, "is_capslock_on", return_value=False), \
                 patch.object(mp, "capture_board", return_value=fake_img), \
                 patch.object(mp, "_board_is_blank", return_value=False), \
                 patch.object(mp, "get_fen_from_image", return_value=raw_white_fen), \
                 patch.object(mp, "check_turn_from_last_moved", return_value=True), \
                 patch.object(mp, "drag_mouse") as mock_drag:
                ok = mp.make_premove("a6a7", expected_board_fen=expected_board.board_fen())

            self.assertFalse(ok)
            mock_drag.assert_not_called()
            self.assertIsNone(mp.QUEUED_PREMOVE_UCI)

    def test_sets_premove_render_placement_on_chesscom_sites(self):
        """On sites that render unconfirmed premoves on the board (chess.com),
        make_premove records premove_render_placement(fen, None, premove_uci)."""
        expected_board = chess.Board("8/6k1/P7/8/8/8/6K1/8 b - - 0 41")
        raw_white_fen = chess.Board(expected_board.board_fen() + " w - - 0 1").fen()
        fake_img = np.full((8 * STEP, 8 * STEP, 3), 200, dtype=np.uint8)

        with _ClientStateGuard():
            mp.GAME_INFO = {"playing_side": chess.WHITE}
            mp.DYNAMIC_INFO = {"fens": [expected_board.fen()], "self_clock_times": [5.0]}
            mp.PREMOVE_RENDER_PLACEMENT = None

            fake_site = MagicMock()
            fake_site.renders_premoves_on_board = True

            with patch.object(mp, "SITE", fake_site), \
                 patch.object(mp, "is_capslock_on", return_value=False), \
                 patch.object(mp, "capture_board", return_value=fake_img), \
                 patch.object(mp, "_board_is_blank", return_value=False), \
                 patch.object(mp, "get_fen_from_image", return_value=raw_white_fen), \
                 patch.object(mp, "check_turn_from_last_moved", return_value=False), \
                 patch.object(mp, "premove_is_pending", return_value=True), \
                 patch.object(mp, "drag_mouse", return_value=True), \
                 patch.object(mp.time, "sleep"):
                ok = mp.make_premove("a6a7", expected_board_fen=expected_board.board_fen())

            self.assertTrue(ok)
            self.assertEqual(mp.QUEUED_PREMOVE_UCI, "a6a7")
            self.assertEqual(mp.QUEUED_PREMOVE_BASE_BOARD_FEN, expected_board.board_fen())
            self.assertEqual(
                mp.PREMOVE_RENDER_PLACEMENT,
                premove_render_placement(expected_board.fen(), None, "a6a7"),
            )

    def test_clears_state_when_site_does_not_show_premove_queued(self):
        """If the drag does not leave the premove drawn, state must not be
        marked armed (e.g. rejected click or promotion chooser)."""
        expected_board = chess.Board("8/6k1/P7/8/8/8/6K1/8 b - - 0 41")
        raw_white_fen = chess.Board(expected_board.board_fen() + " w - - 0 1").fen()
        fake_img = np.full((8 * STEP, 8 * STEP, 3), 200, dtype=np.uint8)
        with _ClientStateGuard():
            mp.GAME_INFO = {"playing_side": chess.WHITE}
            mp.DYNAMIC_INFO = {"fens": [expected_board.fen()], "self_clock_times": [5.0]}
            mp.PREMOVE_RENDER_PLACEMENT = None
            fake_site = MagicMock()
            fake_site.renders_premoves_on_board = True
            with patch.object(mp, "SITE", fake_site), \
                 patch.object(mp, "is_capslock_on", return_value=False), \
                 patch.object(mp, "capture_board", return_value=fake_img), \
                 patch.object(mp, "_board_is_blank", return_value=False), \
                 patch.object(mp, "get_fen_from_image", return_value=raw_white_fen), \
                 patch.object(mp, "check_turn_from_last_moved", return_value=False), \
                 patch.object(mp, "premove_is_pending", return_value=False), \
                 patch.object(mp, "drag_mouse", return_value=True), \
                 patch.object(mp.time, "sleep"):
                ok = mp.make_premove("a6a7", expected_board_fen=expected_board.board_fen())
            self.assertFalse(ok)
            self.assertIsNone(mp.QUEUED_PREMOVE_UCI)
            self.assertIsNone(mp.QUEUED_PREMOVE_BASE_BOARD_FEN)
            self.assertIsNone(mp.PREMOVE_RENDER_PLACEMENT)


class TestPremoveOverlayVisionEdgeCases(unittest.TestCase):
    """Lichess premove overlays covering BOTH last-move squares or targeting an
    opponent piece (capture premove)."""

    DARK_BG = np.array([181, 136, 99], dtype=np.uint8)
    PREMOVE_OVERLAY = np.array([130, 105, 115], dtype=np.uint8)  # R > 1.1 * B fails? Wait: BGR!

    @staticmethod
    def _raw_sq(name: str, bottom: str = "w") -> int:
        sq = chess.parse_square(name)
        return chess.square_mirror(sq) if bottom == "w" else (63 - chess.square_mirror(sq))

    def _lichess_premove_img(self, premove_squares: set[int]) -> np.ndarray:
        # Match test_premove_masked_turn.py's exact BGR colours:
        # normal light/dark squares have B <= R (no blue dominance), whereas
        # Lichess premove squares have B > R (blue/purple tint -> has_red False,
        # detect_premove_squares True via blue dominance).
        img = np.zeros((8 * STEP, 8 * STEP, 3), dtype=np.uint8)
        normal = np.array([136, 160, 181], dtype=np.uint8)   # BGR: R=181 > B=136
        premove = np.array([185, 120, 110], dtype=np.uint8)  # BGR: B=185 > 1.15*R
        for sq in range(64):
            r, c = divmod(sq, 8)
            img[r * STEP:(r + 1) * STEP, c * STEP:(c + 1) * STEP] = (
                premove if sq in premove_squares else normal
            )
        return img

    def test_both_last_move_squares_hidden_by_premove_still_recovers_turn(self):
        # We are Black (bottom="b"). We just played Rf8-f7 and queued Rf7-f8
        # (covering BOTH f8 and f7, so detect_last_move_from_img sees 0 squares!).
        # Raw scraped FEN always defaults to White to move, which IS right (opponent's turn).
        raw_fen = "8/5rk1/8/8/8/8/6K1/8 w - - 0 1"
        img = self._lichess_premove_img({self._raw_sq("f7", "b"), self._raw_sq("f8", "b")})
        with patch("chessimage.image_scrape_utils.detect_last_move_from_img", return_value=[]), \
             patch("chessimage.image_scrape_utils.detect_premove_squares",
                   return_value=[self._raw_sq("f7", "b"), self._raw_sq("f8", "b")]):
            self.assertIs(check_turn_from_last_moved(raw_fen, img, "b"), True)

        # And if we are White (bottom="w") and queued Rf2-f1 covering both f1 and f2,
        # raw_fen says White to move, so check_turn_from_last_moved must return False (flip to Black!).
        raw_fen_w = "8/6k1/8/8/8/8/5RK1/8 w - - 0 1"
        img_w = self._lichess_premove_img({self._raw_sq("f2", "w"), self._raw_sq("f1", "w")})
        with patch("chessimage.image_scrape_utils.detect_last_move_from_img", return_value=[]), \
             patch("chessimage.image_scrape_utils.detect_premove_squares",
                   return_value=[self._raw_sq("f2", "w"), self._raw_sq("f1", "w")]):
            self.assertIs(check_turn_from_last_moved(raw_fen_w, img_w, "w"), False)

    def test_capture_premove_with_zero_colour_tally_recovers_opponent_turn(self):
        # White (bottom="w") queued capture premove Rf2xf7 onto Black's rook on f7
        # with no uncovered last-move square: f2 (+1 White) + f7 (-1 Black) == 0!
        # Since >= 2 premove squares exist on White's screen, it MUST be Black's turn.
        raw_fen = "8/5rk1/8/8/8/8/5RK1/8 w - - 0 1"
        pm_sqs = [self._raw_sq("f2", "w"), self._raw_sq("f7", "w")]
        img = self._lichess_premove_img(set(pm_sqs))
        with patch("chessimage.image_scrape_utils.detect_last_move_from_img", return_value=[]), \
             patch("chessimage.image_scrape_utils.detect_premove_squares", return_value=pm_sqs):
            self.assertIs(check_turn_from_last_moved(raw_fen, img, "w"), False)


class TestSimulatorConsecutivePremoves(unittest.TestCase):
    def test_sim_client_chains_follow_on_premove_and_resets_when_cancelled(self):
        mock_engine = MagicMock()
        mock_engine.get_follow_on_premove.side_effect = ["a6a7", None]

        rng = random.Random(42)
        latency = LatencyModel(rng, mouse_quickness=4.0, resolution_scale=2.0)
        sim = SimClient(
            engine=mock_engine,
            side=chess.WHITE,
            latency=latency,
            rng=rng,
            quickness=2.0,
            initial_time=60.0,
            rating=2400,
            opp_rating=2400,
            site="chess_com",  # PREMOVE_FIRE_SECS=0.1; Lichess charges ~0s
        )
        sim.queued_premove = "a5a6"

        # Turn 1: White's premove a5a6 is legal -> fires and queues follow-on a6a7!
        b1 = chess.Board("8/5k2/8/P7/8/8/6K1/8 w - - 1 41")
        d1 = sim.decide(b1, [b1.fen()], ["g7f7"], [6.0], [12.0, 11.5])
        self.assertEqual(d1.kind, "premove")
        self.assertEqual(d1.move_uci, "a5a6")
        self.assertEqual(d1.charged_secs, PREMOVE_FIRE_SECS)
        self.assertEqual(sim.queued_premove, "a6a7")
        self.assertEqual(sim._consecutive_premoves, 1)

        # Turn 2: Black blocks a7 (say Ra7), making a6a7 illegal -> premove cancelled,
        # chain resets to 0, falls through to full engine make_move.
        b2 = chess.Board("8/r4k2/P7/8/8/8/6K1/8 w - - 2 42")
        mock_engine._decide_resign.return_value = False
        mock_engine.make_move.return_value = {
            "move_made": "g2f3",
            "time_take": 0.1,
            "premove": None,
            "ponder_dic": None,
        }
        d2 = sim.decide(b2, [b2.fen()], ["a8a7"], [5.9], [11.5, 11.0])
        self.assertEqual(d2.kind, "engine")
        self.assertEqual(d2.move_uci, "g2f3")
        self.assertEqual(sim._consecutive_premoves, 0)


if __name__ == "__main__":
    unittest.main()
