"""chess.com result-modal detection must not fire on a completely dark frame.

2026-12-22 Game 1: an extension onboarding tab replaced the game page mid-game
and the whole Xephyr screen went near-black (the browser chrome stayed bright).
The centre-band dark-fraction test alone read that as an all-dark modal,
declared the game over, and the bot sat out the rest of the game (which went on
for another 50 seconds and ended with a resignation the bot never made). A real
result modal sits on a still-visible board; these tests pin both sides of that.
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

import sites.chess_com as chess_com_mod
from sites.chess_com import ChessComSite

_BOARD = 824


def _bright_board() -> np.ndarray:
    """A plausible in-progress chessboard: light/dark squares."""
    board = np.zeros((_BOARD, _BOARD, 3), dtype=np.uint8)
    step = _BOARD // 8
    for r in range(8):
        for c in range(8):
            colour = (214, 235, 238) if (r + c) % 2 == 0 else (86, 150, 118)
            board[r * step:(r + 1) * step, c * step:(c + 1) * step] = colour
    return board


def _with_centre_modal(board: np.ndarray) -> np.ndarray:
    """Draw a near-black result modal over the board centre."""
    board = board.copy()
    cy, cx = _BOARD // 2, _BOARD // 2
    board[cy - 90:cy + 90, cx - 80:cx + 80] = (33, 36, 38)
    return board


class TestChessComModalDetection(unittest.TestCase):

    def test_completely_dark_frame_is_not_a_game_end(self):
        site = ChessComSite()
        black_board = np.full((_BOARD, _BOARD, 3), 22, dtype=np.uint8)
        with patch.object(chess_com_mod, "capture_board", return_value=black_board), \
             patch.object(site, "_detect_post_game_panel", return_value=None):
            self.assertIsNone(site.detect_game_end(fens=[]))
            self.assertFalse(site.game_over_screen_visible())

    def test_real_modal_on_visible_board_is_still_detected(self):
        site = ChessComSite()
        board = _with_centre_modal(_bright_board())
        with patch.object(chess_com_mod, "capture_board", return_value=board), \
             patch.object(chess_com_mod, "START_X", 316), \
             patch.object(chess_com_mod, "START_Y", 153), \
             patch.object(chess_com_mod, "STEP", 103.0):
            sig = site.detect_game_end(fens=[])
            self.assertIsNotNone(sig)
            self.assertEqual(sig.method, "modal")
            self.assertLess(sig.detail['outside_dark_fraction'], 0.60)
            self.assertTrue(site.game_over_screen_visible())

    def test_modal_band_requires_surrounding_board(self):
        """The same dark band is rejected when everything around it is dark too."""
        site = ChessComSite()
        fake_scores = (np.full((80, 80, 3), 30, dtype=np.uint8), 1.0, 1.0)
        with patch.object(site, "_modal_band_scores", return_value=fake_scores):
            self.assertIsNone(site._result_modal_band())
        fake_scores = (np.full((80, 80, 3), 30, dtype=np.uint8), 0.9, 0.05)
        with patch.object(site, "_modal_band_scores", return_value=fake_scores):
            self.assertIsNotNone(site._result_modal_band())


class TestBlankBoardGuard(unittest.TestCase):
    """A blank/dark frame must not be scanned nor acted on (see client guard)."""

    def test_board_is_blank_separates_real_board_from_dark_page(self):
        from clients import mp_original as mp
        self.assertTrue(mp._board_is_blank(np.full((_BOARD, _BOARD, 3), 22, dtype=np.uint8)))
        self.assertTrue(mp._board_is_blank(None))
        self.assertFalse(mp._board_is_blank(_bright_board()))
        self.assertFalse(mp._board_is_blank(_with_centre_modal(_bright_board())))

    def test_blank_frame_is_skipped_and_flagged(self):
        from clients import mp_original as mp
        blank = np.full((_BOARD, _BOARD, 3), 22, dtype=np.uint8)
        saved_flag = mp.BOARD_NOT_VISIBLE
        try:
            mp.BOARD_NOT_VISIBLE = False
            with patch.object(mp, "capture_all_regions", return_value=(blank, None, None)), \
                 patch.object(mp, "get_fen_from_image") as fen_mock, \
                 patch.object(mp.time, "sleep"):
                mp.update_dynamic_info_from_fullimage()
            self.assertTrue(mp.BOARD_NOT_VISIBLE)
            fen_mock.assert_not_called()
            # A real board clears the flag again.
            with patch.object(mp, "capture_all_regions", return_value=(_bright_board(), None, None)), \
                 patch.object(mp, "get_fen_from_image", return_value="8/8/8/8/8/8/8/8 w - - 0 1"), \
                 patch.object(mp, "read_clock", return_value=None), \
                 patch.object(mp, "save_debug_screenshot", return_value=[]):
                mp.update_dynamic_info_from_fullimage()
            self.assertFalse(mp.BOARD_NOT_VISIBLE)
        finally:
            mp.BOARD_NOT_VISIBLE = saved_flag


if __name__ == "__main__":
    unittest.main()
