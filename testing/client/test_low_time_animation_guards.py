"""Regressions for low-time chess.com piece-animation stutters and fake game-end.

All five cases come from game 4935b136de2a (session 2026-12-26_11-40-59, Black
in 3+0), once own clock dropped below RESYNC_CONFIRM_MIN_TIME (15s):

  1. Move 79 (13s left): 79.Rg6 caught 1 frame off-centre and scraped as Bg6
     (unlinkable). Skipping _confirm_board_stable under 15s wiped history and
     made the engine try illegal 79...Kd6 twice (2.6s lost).
  2. Move 80 & 81 (10s/8s left): chess.com paints yellow last-move highlights
     on frame 1 before the rook sprite leaves g6, flipping turn w -> b on an
     unchanged placement (0-ply null move). Adopted unconfirmed, the engine
     reasoned from Rg6 while in check from 80.Rg7+ and tried illegal 80...Kd7
     twice (2.4s lost).
  3. Move 87 (6s left): 87.Rc8-c4+ caught mid-slide over c7 (c8c7 is legal),
     while the board highlights already marked c8 and c4. Disabling
     highlights_contradict_move under 15s adopted 87.Rc7 and tried illegal
     87...Bb2 while in check (3.2s lost).
  4. Move 90 (2.4s vs 0.1s): 90.Rc8-b8 caught straddling the c8/b8 border so
     both highlighted back-rank squares read empty. check_turn_from_last_moved
     misclassified two empty rank-8 highlights as Black castling, and the
     unlinked 1-FEN wipe (8/8/8/3K4/8/2b5/3k4/8) immediately fired
     board_outcome Termination.INSUFFICIENT_MATERIAL, abandoning a live game.
  5. Stale-board move retry: when make_move fails because the on-screen board
     has already diverged from the tracked position, blindly retrying wastes a
     second gesture + 0.5s verification timeout; matching boards (87...Kb3
     click miss) must still retry.
"""
from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch

for mod in ("engine", "common.custom_cursor", "pyautogui"):
    sys.modules.setdefault(mod, MagicMock())

import chess
import numpy as np

import chessimage.image_scrape_utils as isu
import clients.mp_original as mp
import sites.lichess as lichess_mod
from sites.chess_com import ChessComSite
from sites.lichess import LichessSite
from testing.client.test_highlight_move_crosscheck import img_squares


def _non_blank_board() -> np.ndarray:
    board = np.zeros((256, 256, 3), dtype=np.uint8)
    step = 32
    for r in range(8):
        for c in range(8):
            board[r * step:(r + 1) * step, c * step:(c + 1) * step] = (
                (214, 235, 238) if (r + c) % 2 == 0 else (86, 150, 118)
            )
    return board


class _ClientStateTestCase(unittest.TestCase):

    def setUp(self):
        self._saved_dyn = {
            k: (list(v) if isinstance(v, list) else v)
            for k, v in mp.DYNAMIC_INFO.items()
        }
        self._saved_game = dict(mp.GAME_INFO)
        self._saved_awaiting = mp.AWAITING_FRESH_SCAN
        self._saved_blank = mp.BOARD_NOT_VISIBLE
        self._saved_castling = mp.CASTLING_RIGHTS_FEN
        self._saved_premove_render = mp.PREMOVE_RENDER_PLACEMENT

        mp.GAME_INFO["playing_side"] = chess.BLACK
        mp.GAME_INFO["self_initial_time"] = 180
        mp.GAME_INFO["opp_initial_time"] = 180
        mp.CASTLING_RIGHTS_FEN = "-"
        mp.PREMOVE_RENDER_PLACEMENT = None
        mp.AWAITING_FRESH_SCAN = False
        mp.BOARD_NOT_VISIBLE = False

    def tearDown(self):
        mp.DYNAMIC_INFO.clear()
        mp.DYNAMIC_INFO.update(self._saved_dyn)
        mp.GAME_INFO.clear()
        mp.GAME_INFO.update(self._saved_game)
        mp.AWAITING_FRESH_SCAN = self._saved_awaiting
        mp.BOARD_NOT_VISIBLE = self._saved_blank
        mp.CASTLING_RIGHTS_FEN = self._saved_castling
        mp.PREMOVE_RENDER_PLACEMENT = self._saved_premove_render


class TestLowTimeAnimationConfirmation(_ClientStateTestCase):

    def test_move79_unlinkable_bg6_misread_is_discarded_under_15s(self):
        """Under 15s, an unlinkable mid-slide Bg6 misread still confirms (with
        the shorter low-time delay) and is discarded when Rg6 settles."""
        prev_fen = "8/2k5/1b6/8/6R1/5K2/8/8 w - - 41 79"
        mp.DYNAMIC_INFO["fens"] = [
            "8/3k4/1b6/8/6R1/5K2/8/8 b - - 40 78",
            prev_fen,
        ]
        mp.DYNAMIC_INFO["last_moves"] = ["d7c7"]
        mp.DYNAMIC_INFO["self_clock_times"] = [13]
        mp.DYNAMIC_INFO["opp_clock_times"] = [2]

        board = _non_blank_board()
        sleeps = []
        with patch.object(mp, "capture_all_regions", return_value=(board, None, None)), \
             patch.object(mp, "read_clock", side_effect=[13, 2]), \
             patch.object(mp, "get_fen_from_image", side_effect=[
                 "8/2k5/1b4B1/8/8/5K2/8/8 w - - 0 1",  # mid-slide Bg6 misread
                 "8/2k5/1b4R1/8/8/5K2/8/8 w - - 0 1",  # settled Rg6 on re-capture
             ]), \
             patch.object(mp, "capture_board", return_value=board), \
             patch.object(mp, "premove_is_pending", return_value=False), \
             patch.object(mp, "check_turn_from_last_moved", return_value=False), \
             patch.object(mp, "detect_last_move_from_img", return_value=[]), \
             patch.object(mp, "save_debug_screenshot", return_value=[]) as dbg_mock, \
             patch.object(mp.time, "sleep", side_effect=sleeps.append):
            mp.update_dynamic_info_from_fullimage()

        self.assertEqual(sleeps, [mp.RESYNC_CONFIRM_LOW_TIME_DELAY])
        self.assertEqual(mp.DYNAMIC_INFO["fens"][-1], prev_fen)
        self.assertEqual(mp.DYNAMIC_INFO["last_moves"], ["d7c7"])
        dbg_mock.assert_not_called()

    def test_move80_zero_ply_turn_flip_is_rejected_both_pre_animation_and_idle(self):
        """Frame 1 of 80.Rg7+ highlights g6/g7 before the rook leaves g6,
        flipping turn w -> b on an unchanged board_fen. Must not adopt."""
        prev_fen = "8/2k5/6R1/b7/8/5K2/8/8 w - - 1 80"
        mp.DYNAMIC_INFO["fens"] = [
            "8/2k5/1b4R1/8/8/5K2/8/8 b - - 0 79",
            prev_fen,
        ]
        mp.DYNAMIC_INFO["last_moves"] = ["b6a5"]
        mp.DYNAMIC_INFO["self_clock_times"] = [10]
        mp.DYNAMIC_INFO["opp_clock_times"] = [2]

        board = _non_blank_board()
        # Case A: 80ms later the rook has arrived on g7 -> placement changed -> reject.
        with patch.object(mp, "capture_all_regions", return_value=(board, None, None)), \
             patch.object(mp, "read_clock", side_effect=[10, 2]), \
             patch.object(mp, "get_fen_from_image", side_effect=[
                 "8/2k5/6R1/b7/8/5K2/8/8 w - - 0 1",
                 "8/2k3R1/8/b7/8/5K2/8/8 w - - 0 1",
             ]), \
             patch.object(mp, "capture_board", return_value=board), \
             patch.object(mp, "premove_is_pending", return_value=False), \
             patch.object(mp, "check_turn_from_last_moved", return_value=False), \
             patch.object(mp, "save_debug_screenshot", return_value=[]) as dbg_mock, \
             patch.object(mp.time, "sleep"):
            mp.update_dynamic_info_from_fullimage()

        self.assertEqual(mp.DYNAMIC_INFO["fens"][-1], prev_fen)
        self.assertEqual(mp.DYNAMIC_INFO["last_moves"], ["b6a5"])
        dbg_mock.assert_not_called()

        # Case B: idle board where placement stays Rg6 but confirmation turn reads w -> reject.
        with patch.object(mp, "capture_all_regions", return_value=(board, None, None)), \
             patch.object(mp, "read_clock", side_effect=[10, 2]), \
             patch.object(mp, "get_fen_from_image", side_effect=[
                 "8/2k5/6R1/b7/8/5K2/8/8 w - - 0 1",
                 "8/2k5/6R1/b7/8/5K2/8/8 w - - 0 1",
             ]), \
             patch.object(mp, "capture_board", return_value=board), \
             patch.object(mp, "premove_is_pending", return_value=False), \
             patch.object(mp, "check_turn_from_last_moved", side_effect=[False, True]), \
             patch.object(mp, "save_debug_screenshot", return_value=[]), \
             patch.object(mp.time, "sleep"):
            mp.update_dynamic_info_from_fullimage()

        self.assertEqual(mp.DYNAMIC_INFO["fens"][-1], prev_fen)

    def test_move87_mid_slide_legal_intermediate_caught_by_highlights_under_15s(self):
        """87.Rc8-c4+ caught passing over c7 links as c8c7, but highlights mark
        c8 and c4; highlights_contradict_move must still veto it at 6s clock."""
        prev_fen = "2R5/8/8/3K4/k7/2b5/8/8 w - - 10 87"
        mp.DYNAMIC_INFO["fens"] = [
            "2R5/8/8/3K4/kb6/8/8/8 b - - 9 86",
            prev_fen,
        ]
        mp.DYNAMIC_INFO["last_moves"] = ["b4c3"]
        mp.DYNAMIC_INFO["self_clock_times"] = [6]
        mp.DYNAMIC_INFO["opp_clock_times"] = [0]

        board = _non_blank_board()
        with patch.object(mp, "capture_all_regions", return_value=(board, None, None)), \
             patch.object(mp, "read_clock", side_effect=[6, 0]), \
             patch.object(mp, "get_fen_from_image", side_effect=[
                 "8/2R5/8/3K4/k7/2b5/8/8 w - - 0 1",     # mid-slide over c7
                 "8/8/8/3K4/k1R5/2b5/8/8 w - - 0 1",     # settled Rc4+
             ]), \
             patch.object(mp, "capture_board", return_value=board), \
             patch.object(mp, "premove_is_pending", return_value=False), \
             patch.object(mp, "check_turn_from_last_moved", return_value=False), \
             patch.object(mp, "detect_last_move_from_img",
                          return_value=img_squares("b", "c8", "c4")), \
             patch.object(mp.time, "sleep"):
            mp.update_dynamic_info_from_fullimage()

        self.assertEqual(mp.DYNAMIC_INFO["fens"][-1], prev_fen)
        self.assertEqual(mp.DYNAMIC_INFO["last_moves"], ["b4c3"])


class TestBackRankCastlingVsMidSlideTurnDetection(unittest.TestCase):

    def test_move90_empty_c8_b8_highlights_are_not_treated_as_black_castling(self):
        """90.Rc8-b8 straddling c8/b8 leaves two empty rank-8 highlights {c8,b8}
        with Black's king on d2 — must return None, not 'black castled'."""
        fen = "8/8/8/3K4/8/2b5/3k4/8 w - - 0 1"
        for bottom in ("b", "w"):
            with patch.object(isu, "detect_last_move_from_img",
                              return_value=img_squares(bottom, "c8", "b8")), \
                 patch.object(isu, "detect_premove_squares", return_value=[]):
                self.assertIsNone(
                    isu.check_turn_from_last_moved(fen, np.zeros((64, 64, 3), dtype=np.uint8), bottom)
                )

    def test_genuine_lichess_castling_highlights_still_resolve_turn(self):
        white_oo = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 0 1"
        black_ooo = "2kr1bnr/pppqpppp/2n5/3p1b2/3P1B2/2N2N2/PPPQPPPP/R3KB1R w - - 0 1"
        for bottom in ("w", "b"):
            with patch.object(isu, "detect_last_move_from_img",
                              return_value=img_squares(bottom, "e1", "h1")):
                # White just castled -> Black to move -> scraped 'w' turn is False.
                self.assertIs(
                    isu.check_turn_from_last_moved(white_oo, None, bottom), False
                )
            with patch.object(isu, "detect_last_move_from_img",
                              return_value=img_squares(bottom, "e8", "a8")):
                # Black just castled -> White to move -> scraped 'w' turn is True.
                self.assertIs(
                    isu.check_turn_from_last_moved(black_ooo, None, bottom), True
                )


class TestUnlinkedBoardOutcomeGuard(unittest.TestCase):

    WIPED_K_VS_KB = "8/8/8/3K4/8/2b5/3k4/8 w - - 0 91"
    PREV_KR_VS_KB = "8/8/8/3K4/8/2R5/2k5/8 b - - 0 90"
    LINKED_K_VS_KB = "8/8/8/3K4/8/2k5/8/8 w - - 0 91"  # after ...Kxc3 into K vs K

    def test_chess_com_ignores_board_outcome_on_unlinked_single_fen_wipe(self):
        site = ChessComSite()
        with patch.object(site, "_modal_band_scores", return_value=None), \
             patch.object(site, "_detect_post_game_panel", return_value=None):
            self.assertIsNone(site.detect_game_end(fens=[self.WIPED_K_VS_KB]))
            sig = site.detect_game_end(
                fens=["2R5/8/8/3K4/8/2b5/3k4/8 b - - 0 90", self.WIPED_K_VS_KB]
            )
            self.assertIsNotNone(sig)
            self.assertEqual(sig.method, "board_outcome")
            self.assertEqual(sig.detail["termination"], chess.Termination.INSUFFICIENT_MATERIAL)

    def test_lichess_ignores_board_outcome_on_unlinked_single_fen_wipe(self):
        site = LichessSite()
        with patch.object(lichess_mod, "capture_result", return_value=None), \
             patch.object(lichess_mod, "capture_bottom_clock", return_value=None), \
             patch.object(lichess_mod, "read_clock", return_value=10), \
             patch.object(site, "find_game_over_message", return_value=None), \
             patch.object(site, "clock_readable_at_end_positions", return_value=False), \
             patch.object(site, "_ocr_status_panel", return_value=None):
            self.assertIsNone(site.detect_game_end(fens=[self.WIPED_K_VS_KB]))
            sig = site.detect_game_end(
                fens=[self.PREV_KR_VS_KB, self.LINKED_K_VS_KB]
            )
            self.assertIsNotNone(sig)
            self.assertEqual(sig.method, "board_outcome")


class TestStaleBoardRetryGuard(_ClientStateTestCase):

    def test_skips_retry_when_screen_board_diverged_but_retries_when_matching(self):
        tracked = "8/2R5/8/3K4/k7/2b5/8/8"
        on_screen_real = "8/8/8/3K4/k1R5/2b5/8/8 w - - 0 1"
        board = _non_blank_board()

        with patch.object(mp, "capture_board", return_value=board), \
             patch.object(mp, "get_fen_from_image", return_value=on_screen_real):
            self.assertFalse(mp._should_retry_failed_move(tracked))
            self.assertTrue(mp._should_retry_failed_move("8/8/8/3K4/k1R5/2b5/8/8"))


if __name__ == "__main__":
    unittest.main()
