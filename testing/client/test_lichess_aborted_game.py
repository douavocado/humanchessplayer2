"""Regression tests: Lichess aborted / "didn't move" game recovery.

In the 2026-12-19 Xephyr session, Game 2 played 1. Nf3 and Black never moved.
Lichess aborted the game with "Black didn't move" and a "NEW OPPONENT" button
in the right-hand panel, leaving the bot stuck in await_move() indefinitely:

  1. Freshly calibrated profiles (such as xephyr) have no aborted_result.png or
     didnt_move_result.png templates, so find_game_over_message() returned None
     immediately. Even when templates existed, capture_white_notation() only
     covered the narrow white-move column and clipped centred messages ("Black d").
  2. Unlike a completed game (which shows REMATCH + NEW OPPONENT + ANALYSIS
     BOARD and pushes the bottom clock down to end1), a compact post-abort
     panel leaves the bottom clock at the live play/start1 position (reading
     01:00.0), so the clock-position fallback never fired either.
  3. Even after exiting run_game(), both live_game_on_screen() and
     detect_new_game() saw a full clock at play/start1 over a start-like board
     (1. Nf3) and would block seeking or false-start onto the dead board unless
     game_over_screen_visible() recognised the aborted panel.
"""
import unittest
from pathlib import Path

import chess
import cv2
import numpy as np

import chessimage.image_scrape_utils as isu
import sites.lichess as lichess_mod
from sites.lichess import (
    GAME_OVER_OCR_STALL_DELAY,
    GAME_OVER_OCR_STALL_INTERVAL,
    GAME_OVER_OCR_START_INTERVAL,
    LichessSite,
    _parse_game_over_panel_text,
)

FIXTURE_PATH = Path(__file__).parent / "frames" / "lichess_aborted_didnt_move_panel.png"


def _fen_after(*sans):
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    return board.fen()


class ParseGameOverPanelTextTest(unittest.TestCase):
    def test_detects_didnt_move_variants(self):
        for text in (
            "1 Nf3\nBlack didn't move\nNEW OPPONENT",
            "White didn't move\nNEW OPPONENT",
            "Black didnt move",
            "White didn’t move",
        ):
            with self.subTest(text=text):
                self.assertEqual(_parse_game_over_panel_text(text), "didnt_move")

    def test_detects_aborted_variants(self):
        for text in (
            "Game aborted\nNEW OPPONENT",
            "White aborted the game",
            "Black aborted the game\nBACK TO TOURNAMENT",
        ):
            with self.subTest(text=text):
                self.assertEqual(_parse_game_over_panel_text(text), "aborted")

    def test_detects_post_game_buttons_as_fallback(self):
        self.assertEqual(_parse_game_over_panel_text("NEW OPPONENT"), "new_opponent")
        self.assertEqual(_parse_game_over_panel_text("BACK TO TOURNAMENT"), "back_to_tournament")
        self.assertEqual(_parse_game_over_panel_text("REMATCH"), "rematch")

    def test_ignores_live_game_panel_text(self):
        for text in (
            "",
            "You play the black pieces",
            "You play the white pieces",
            "1 e4 c5\n2 Nf3 d6\n3 d4 cxd4",
            "1 Nf3\nx 1/2",
        ):
            with self.subTest(text=text):
                self.assertIsNone(_parse_game_over_panel_text(text))


class FixtureOcrTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(FIXTURE_PATH.exists(), f"missing fixture {FIXTURE_PATH}")
        self.panel = cv2.imread(str(FIXTURE_PATH))
        self.assertIsNotNone(self.panel)

    def test_reads_real_xephyr_aborted_panel(self):
        site = LichessSite()
        site._capture_status_panel = lambda: self.panel
        self.assertEqual(site._ocr_status_panel(), "didnt_move")

    def test_reads_dark_theme_inverted_panel(self):
        site = LichessSite()
        dark_panel = 255 - self.panel
        site._capture_status_panel = lambda: dark_panel
        self.assertEqual(site._ocr_status_panel(), "didnt_move")


class AbortedGameLifecycleTest(unittest.TestCase):
    """End-to-end behaviour on a Lichess aborted screen without message templates."""

    def setUp(self):
        self.panel = cv2.imread(str(FIXTURE_PATH))
        self._saved_lichess = {
            name: getattr(lichess_mod, name)
            for name in (
                "capture_result",
                "capture_bottom_clock",
                "capture_board",
                "read_clock",
                "get_fen_from_image",
            )
        }
        self._saved_isu = (isu.capture_bottom_clock, isu.read_clock)

        # Simulate the real Xephyr aborted state:
        # - No result box match (empty result refs)
        # - No profile message templates (empty message refs)
        # - Bottom clock readable as 60s at play and start1, None at end1..end3
        # - Board is 1. Nf3 (start-like!)
        def fake_capture_clock(state="play"):
            return state

        def fake_read_clock(crop, return_details=False):
            if crop in ("play", "start1"):
                return (60, {"v_center": 21.0, "original_height": 42}) if return_details else 60
            return (None, {}) if return_details else None

        lichess_mod.capture_result = lambda arena=False: np.zeros((17, 82, 3), dtype=np.uint8)
        lichess_mod.capture_bottom_clock = fake_capture_clock
        lichess_mod.read_clock = fake_read_clock
        lichess_mod.capture_board = lambda: "board"
        lichess_mod.get_fen_from_image = lambda img, bottom="w", fast_mode=True: _fen_after("Nf3")
        isu.capture_bottom_clock = fake_capture_clock
        isu.read_clock = lambda crop: fake_read_clock(crop, return_details=False)

    def tearDown(self):
        for name, value in self._saved_lichess.items():
            setattr(lichess_mod, name, value)
        isu.capture_bottom_clock, isu.read_clock = self._saved_isu

    def _site(self, panel=None):
        site = LichessSite()
        site._result_refs = []
        site._message_refs = []
        site._capture_status_panel = lambda: self.panel if panel is None else panel
        return site

    def test_detect_game_end_catches_aborted_game_without_templates(self):
        site = self._site()
        sig = site.detect_game_end(fens=[chess.STARTING_FEN, _fen_after("Nf3")])
        self.assertIsNotNone(sig)
        self.assertEqual(sig.method, "message")
        self.assertEqual(sig.detail.get("message"), "didnt_move")

    def test_live_game_on_screen_allows_seeking_from_aborted_screen(self):
        site = self._site()
        self.assertTrue(site.game_over_screen_visible())
        self.assertIsNone(site.live_game_on_screen())

    def test_detect_new_game_rejects_aborted_screen(self):
        site = self._site()
        self.assertIsNone(site.detect_new_game(expected_time=60))

    def test_detect_new_game_still_accepts_live_start_screen(self):
        blank_live_panel = np.full((160, 403, 3), 255, dtype=np.uint8)
        site = self._site(panel=blank_live_panel)
        self.assertEqual(site.detect_new_game(expected_time=60), 60)


class OcrThrottleTest(unittest.TestCase):
    """Status-panel OCR must stay out of the hot path during active play."""

    def setUp(self):
        self._saved_monotonic = lichess_mod.time.monotonic
        self._saved_lichess = {
            name: getattr(lichess_mod, name)
            for name in ("capture_result", "capture_bottom_clock", "read_clock")
        }
        lichess_mod.capture_result = lambda arena=False: None
        lichess_mod.capture_bottom_clock = lambda state="play": state
        lichess_mod.read_clock = lambda crop: 60 if crop == "play" else None

    def tearDown(self):
        lichess_mod.time.monotonic = self._saved_monotonic
        for name, value in self._saved_lichess.items():
            setattr(lichess_mod, name, value)

    def _site_with_counter(self):
        calls = [0]
        site = LichessSite()
        site._result_refs = []
        site._message_refs = []

        def fake_ocr():
            calls[0] += 1

        site._ocr_status_panel = fake_ocr
        return site, calls

    def test_start_like_board_throttles_ocr_to_interval(self):
        now = [100.0]
        lichess_mod.time.monotonic = lambda: now[0]
        site, calls = self._site_with_counter()
        fens = [chess.STARTING_FEN, _fen_after("Nf3")]

        # First call runs immediately.
        site.detect_game_end(fens=fens)
        self.assertEqual(calls[0], 1)

        # Rapid polls within the interval do not invoke OCR.
        now[0] += GAME_OVER_OCR_START_INTERVAL * 0.5
        for _ in range(20):
            site.detect_game_end(fens=fens)
        self.assertEqual(calls[0], 1)

        # Once the interval elapses, OCR runs again.
        now[0] += GAME_OVER_OCR_START_INTERVAL
        site.detect_game_end(fens=fens)
        self.assertEqual(calls[0], 2)

    def test_midgame_skips_ocr_while_moves_keep_happening(self):
        now = [200.0]
        lichess_mod.time.monotonic = lambda: now[0]
        site, calls = self._site_with_counter()

        fens = [_fen_after("e4", "c5")]
        site.detect_game_end(fens=fens)
        now[0] += GAME_OVER_OCR_STALL_DELAY - 0.5
        site.detect_game_end(fens=fens)
        self.assertEqual(calls[0], 0, "OCR must not run during active midgame play")

        # Advancing the board resets the stall timer.
        fens.append(_fen_after("e4", "c5", "Nf3"))
        site.detect_game_end(fens=fens)
        now[0] += GAME_OVER_OCR_STALL_DELAY - 0.5
        site.detect_game_end(fens=fens)
        self.assertEqual(calls[0], 0)

        # Only once the position is genuinely stalled does the safety net fire.
        now[0] += 1.0
        site.detect_game_end(fens=fens)
        self.assertEqual(calls[0], 1)

        # And it stays throttled while still stalled.
        now[0] += GAME_OVER_OCR_STALL_INTERVAL * 0.5
        site.detect_game_end(fens=fens)
        self.assertEqual(calls[0], 1)


class TestThreefoldRepetitionAndBerserkPause(unittest.TestCase):
    def test_detect_game_end_catches_threefold_repetition_from_position_counts(self):
        from unittest.mock import patch
        site = LichessSite()
        fen = _fen_after("Nf3", "Nf6", "Ng1", "Ng8")
        epd = chess.Board(fen).epd()

        # Count 2 is NOT yet a threefold repetition.
        with patch.object(lichess_mod, "capture_result", return_value=None), \
             patch.object(lichess_mod, "capture_bottom_clock", return_value=None), \
             patch.object(lichess_mod, "read_clock", return_value=120), \
             patch.object(site, "find_game_over_message", return_value=None), \
             patch.object(site, "clock_readable_at_end_positions", return_value=False), \
             patch.object(site, "_ocr_status_panel", return_value=None):
            self.assertIsNone(site.detect_game_end(fens=[fen], position_counts={epd: 2}))

        # Count 3 triggers immediate board_outcome draw.
        sig = site.detect_game_end(fens=[fen], position_counts={epd: 3})
        self.assertIsNotNone(sig)
        self.assertEqual(sig.method, "board_outcome")
        self.assertEqual(sig.result, "draw")
        self.assertEqual(sig.detail.get("termination"), chess.Termination.THREEFOLD_REPETITION)

    def test_parse_game_over_panel_text_matches_draw_banners(self):
        self.assertEqual(_parse_game_over_panel_text("½-½\nDraw • Threefold repetition"), "draw_repetition")
        self.assertEqual(_parse_game_over_panel_text("1/2-1/2"), "draw_result")
        self.assertEqual(_parse_game_over_panel_text("Draw by agreement"), "draw_agreed")
        self.assertEqual(_parse_game_over_panel_text("Insufficient material"), "draw_insufficient")
        self.assertEqual(_parse_game_over_panel_text("Stalemate"), "draw_stalemate")
        self.assertEqual(_parse_game_over_panel_text("Fifty-move rule"), "draw_50_move")

    def test_berserk_pauses_naturally_after_clicking(self):
        from unittest.mock import MagicMock, patch
        site = LichessSite()
        actions = MagicMock()
        lo, hi = lichess_mod.BERSERK_POST_CLICK_DELAY_RANGE
        with patch.object(lichess_mod.SCREEN_CAPTURE, "capture", return_value=None), \
             patch.object(lichess_mod.time, "sleep") as mock_sleep:
            self.assertTrue(site.berserk(actions))
        actions.click.assert_called_once()
        mock_sleep.assert_called_once()
        slept = mock_sleep.call_args[0][0]
        self.assertGreaterEqual(slept, lo)
        self.assertLessEqual(slept, hi)


if __name__ == "__main__":
    unittest.main()
