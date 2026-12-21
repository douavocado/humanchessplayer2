"""Unit tests for chess.com Arena UI detection and interaction flows."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import cv2
import numpy as np

import sites.chess_com as chess_com_mod
from sites.chess_com import ChessComSite


class _FakeScreenCapture:
    """Serves crops out of a fixed BGR frame (emulating SCREEN_CAPTURE)."""

    def __init__(self, frame: np.ndarray):
        self.frame = frame

    def capture(self, region=None):
        if region is None:
            return self.frame.copy()
        x, y, w, h = (int(v) for v in region)
        return self.frame[y:y + h, x:x + w].copy()


class _Recorder:
    """Stands in for SiteActions, recording clicks, scrolls, URLs, and logs."""

    def __init__(self):
        self.clicks = []
        self.scrolls = []
        self.urls = []
        self.sleeps = []
        self.logs = []

    def click(self, x, y, **kwargs):
        self.clicks.append((round(x), round(y)))

    def scroll(self, clicks, x, y):
        self.scrolls.append((clicks, int(x), int(y)))

    def navigate_url(self, url):
        self.urls.append(url)

    def sleep(self, seconds):
        self.sleeps.append(seconds)

    def log(self, message):
        self.logs.append(message)


def _make_green_button(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    label: str,
) -> None:
    """Draw a chess.com action-green button with white text."""
    # BGR for chess.com green (~(65, 168, 129) -> g=168, r=129, b=65)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (65, 168, 129), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.85
    thickness = 2
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    tx = x + max(8, (w - tw) // 2)
    ty = y + (h + th) // 2
    cv2.putText(frame, label, (tx, ty), font, scale, (250, 250, 250), thickness, cv2.LINE_AA)


class ChessComArenaTextNormalizationTest(unittest.TestCase):

    def test_normalize_arena_text_handles_ocr_o_for_zero_and_spacing(self):
        self.assertEqual(
            ChessComSite._normalize_arena_text("5 + 0 Blitz Arena"),
            "5+0blitzarena",
        )
        self.assertEqual(
            ChessComSite._normalize_arena_text("5+oBlitzArena"),
            "5+0blitzarena",
        )
        self.assertEqual(
            ChessComSite._normalize_arena_text("1 + 0 Bullet Arena"),
            "1+0bulletarena",
        )


class ChessComArenaButtonsAndDetectionTest(unittest.TestCase):

    def setUp(self):
        self.start_x = 316
        self.start_y = 153
        self.step = 103.0

    def _patch_site(self, frame: np.ndarray):
        board = frame[self.start_y:self.start_y + 824, self.start_x:self.start_x + 824].copy()
        return patch.multiple(
            chess_com_mod,
            START_X=self.start_x,
            START_Y=self.start_y,
            STEP=self.step,
            SCREEN_CAPTURE=_FakeScreenCapture(frame),
            capture_board=lambda: board,
        )

    def test_supports_back_to_lobby_enabled_and_berserk_disabled(self):
        site = ChessComSite()
        self.assertTrue(site.supports_back_to_lobby)
        self.assertFalse(site.supports_berserk)

    def test_detects_next_arena_game_button_in_right_panel_and_ends_game(self):
        frame = np.full((1080, 1920, 3), (38, 36, 33), dtype=np.uint8)
        # Bright non-modal board so centre modal check does not fire
        cv2.rectangle(
            frame,
            (self.start_x, self.start_y),
            (self.start_x + 824, self.start_y + 824),
            (180, 210, 180),
            -1,
        )
        # Green 'Next Arena Game' button in the lower-right panel
        _make_green_button(frame, 1188, 872, 468, 64, "Next Arena Game")

        site = ChessComSite()
        with self._patch_site(frame):
            pos = site._find_next_arena_game_button(prefer_modal=True)
            self.assertIsNotNone(pos)
            self.assertTrue(1188 <= pos[0] <= 1188 + 468)
            self.assertTrue(872 <= pos[1] <= 872 + 64)

            sig = site._detect_post_game_panel()
            self.assertIsNotNone(sig)
            self.assertEqual(sig.method, "post_game_panel")

    def test_back_to_lobby_prefers_modal_next_arena_button_when_modal_visible(self):
        frame = np.full((1080, 1920, 3), (38, 36, 33), dtype=np.uint8)
        # Bright board with a dark centre modal + green Next Arena Game inside modal
        cv2.rectangle(
            frame,
            (self.start_x, self.start_y),
            (self.start_x + 824, self.start_y + 824),
            (180, 210, 180),
            -1,
        )
        cv2.rectangle(frame, (520, 400), (930, 720), (33, 36, 38), -1)
        _make_green_button(frame, 544, 620, 368, 64, "Next Arena Game")
        _make_green_button(frame, 1188, 872, 468, 64, "Next Arena Game")

        site = ChessComSite()
        rec = _Recorder()
        with self._patch_site(frame), patch.object(
            chess_com_mod, "capture_board",
            return_value=frame[self.start_y:self.start_y + 824, self.start_x:self.start_x + 824],
        ):
            ok = site.back_to_lobby(rec)

        self.assertTrue(ok)
        self.assertEqual(len(rec.clicks), 1)
        cx, cy = rec.clicks[0]
        # Clicked the modal button (x around 728), not the right-panel button (x around 1422)
        self.assertTrue(544 <= cx <= 544 + 368)
        self.assertTrue(620 <= cy <= 620 + 64)

    def test_arena_lobby_guard_blocks_detect_new_game_false_positive(self):
        site = ChessComSite()
        with (
            patch.object(chess_com_mod, "capture_bottom_clock", return_value=np.zeros((24, 140, 3), dtype=np.uint8)),
            patch.object(chess_com_mod, "read_clock", return_value=60),
            patch.object(site, "game_over_screen_visible", return_value=False),
            patch.object(site, "_game_controls_visible", return_value=True),
            patch.object(site, "_find_start_game_button", return_value=None),
            patch.object(site, "_is_arena_lobby_visible", return_value=True),
        ):
            self.assertIsNone(site.detect_new_game(expected_time=60))

    def test_withdraw_tournament_clicks_cancel_button(self):
        site = ChessComSite()
        rec = _Recorder()
        with patch.object(site, "_find_cancel_button", return_value=(1425, 1020)):
            ok = site.withdraw_tournament(rec)
        self.assertTrue(ok)
        self.assertEqual(rec.clicks, [(1425, 1020)])

    def test_is_tournament_finished_only_fires_on_finished_standings_panel(self):
        site = ChessComSite()
        # Live game (Moves tab) -> False
        with patch.object(site, "_panel_ocr_words", return_value=([("moves", 1200, 200, 50, 15)], None)):
            self.assertFalse(site.is_tournament_finished())

        # Active arena lobby (Standings + Cancel) -> False
        with (
            patch.object(site, "_panel_ocr_words", return_value=([("standings", 1200, 200, 80, 15), ("00:00", 1600, 190, 40, 15)], None)),
            patch.object(site, "_find_cancel_button", return_value=(1425, 1020)),
        ):
            self.assertFalse(site.is_tournament_finished())

        # Finished arena lobby (Standings + Finished, no Cancel) -> True
        with (
            patch.object(site, "_panel_ocr_words", return_value=([("standings", 1200, 200, 80, 15), ("finished", 1600, 190, 60, 15)], None)),
            patch.object(site, "_find_cancel_button", return_value=None),
        ):
            self.assertTrue(site.is_tournament_finished())

    def test_join_tournament_scrolls_modal_and_clicks_matching_join(self):
        site = ChessComSite()
        rec = _Recorder()
        modal_states = iter([
            ("not_open", None),
            ("open", None),
            ("found", (1733, 848)),
        ])
        with (
            patch.object(site, "_find_cancel_button", return_value=None),
            patch.object(site, "_find_tournaments_button", return_value=(1340, 480)),
            patch.object(site, "_get_screen_size", return_value=(1920, 1080)),
            patch.object(site, "_find_tournaments_modal_join", side_effect=lambda _name: next(modal_states)),
        ):
            ok = site.join_tournament(rec, tournament_name="1+0")

        self.assertTrue(ok)
        self.assertEqual(rec.clicks, [(1340, 480), (1733, 848)])
        self.assertEqual(len(rec.scrolls), 1)

    def test_join_tournament_short_circuits_when_already_queued(self):
        site = ChessComSite()
        rec = _Recorder()
        with patch.object(site, "_find_cancel_button", return_value=(1425, 1020)):
            ok = site.join_tournament(rec, tournament_name="1+0")
        self.assertTrue(ok)
        self.assertEqual(rec.clicks, [])


if __name__ == "__main__":
    unittest.main()
