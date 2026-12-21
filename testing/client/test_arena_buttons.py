"""Unit tests for dynamic Lichess Arena button detection (BACK TO TOURNAMENT, BERSERK)."""
from __future__ import annotations

from datetime import datetime
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from auto_calibration.button_detector import (
    find_back_to_tournament_button,
    find_berserk_button,
    find_join_tournament_button,
    find_withdraw_tournament_button,
    is_tournament_finished_screen,
)
from common.lichess_tournaments import (
    parse_tournaments_payload,
    seconds_until_local_hhmm,
)
from sites.lichess import LichessSite


def _draw_berserk_icon(
    img: np.ndarray,
    center: tuple[int, int],
    size: int = 38,
    dark_theme: bool = True,
) -> None:
    """Draw a square, multi-stroke icon resembling Lichess's berserk glyph."""
    fg = (205, 205, 205) if dark_theme else (70, 70, 70)
    cx, cy = center
    x1 = cx - size // 2
    y1 = cy - size // 2
    # Two narrow upper strokes above one wide lower shape (same component
    # layout as the real lichess font glyph).
    top_h = max(4, int(size * 0.30))
    for fx in (0.28, 0.68):
        cv2.rectangle(
            img,
            (x1 + int(size * fx), y1),
            (x1 + int(size * (fx + 0.18)), y1 + top_h),
            fg,
            -1,
        )
    cv2.rectangle(
        img,
        (x1, y1 + int(size * 0.36)),
        (x1 + size, y1 + size),
        fg,
        -1,
    )


def _make_clock_row_image(
    icon_center: tuple[int, int] | None = None,
    rank_center: tuple[int, int] | None = None,
    dark_theme: bool = False,
) -> np.ndarray:
    bg = (24, 22, 20) if dark_theme else (233, 235, 237)
    fg = (205, 205, 205) if dark_theme else (70, 70, 70)
    img = np.full((1080, 1920, 3), bg, dtype=np.uint8)
    if icon_center is not None:
        _draw_berserk_icon(img, icon_center, size=38, dark_theme=dark_theme)
    if rank_center is not None:
        cv2.putText(
            img,
            "#12",
            (rank_center[0] - 22, rank_center[1] + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            fg,
            1,
            cv2.LINE_AA,
        )
    return img


class _FakeCalibrationConfig:
    """Minimal calibration config matching the xephyr 1080p Lichess profile."""

    def get_clock_position(self, clock_type: str, state: str = "play"):
        boxes = {
            "play": (1338, 678, 219, 42),
            "start1": (1338, 692, 219, 42),
            "start2": (1338, 706, 219, 42),
        }
        return boxes.get(state, boxes["play"])

    def get_rating_position(self, rating_type: str):
        return (1684, 666, 49, 24)


def _make_panel_image(
    button_text: str,
    btn_center: tuple[int, int],
    dark_theme: bool = True,
    decoy_left_text: str = "",
) -> np.ndarray:
    """Render a synthetic 1920x1080 Lichess-like frame with a button in the right panel."""
    bg = (30, 32, 34) if dark_theme else (238, 238, 238)
    btn_bg = (52, 54, 58) if dark_theme else (218, 218, 218)
    fg = (230, 230, 230) if dark_theme else (30, 30, 30)

    img = np.full((1080, 1920, 3), bg, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.72
    thickness = 2

    if decoy_left_text:
        cv2.putText(img, decoy_left_text, (40, 260), font, scale, fg, thickness, cv2.LINE_AA)

    (tw, th), _ = cv2.getTextSize(button_text, font, scale, thickness)
    cx, cy = btn_center
    pad_x, pad_y = 26, 16
    cv2.rectangle(
        img,
        (cx - tw // 2 - pad_x, cy - th // 2 - pad_y),
        (cx + tw // 2 + pad_x, cy + th // 2 + pad_y),
        btn_bg,
        -1,
    )
    cv2.putText(
        img,
        button_text,
        (cx - tw // 2, cy + th // 2),
        font,
        scale,
        fg,
        thickness,
        cv2.LINE_AA,
    )
    return img


class TestArenaButtonDetection(unittest.TestCase):
    def test_back_to_tournament_dark_and_light(self) -> None:
        search_region = (1323, 152, 582, 824)
        for dark in (True, False):
            target = (1580, 610)
            img = _make_panel_image(
                "BACK TO TOURNAMENT",
                target,
                dark_theme=dark,
                decoy_left_text="HOURLY BULLET TOURNAMENT",
            )
            pos = find_back_to_tournament_button(image=img, search_region=search_region)
            self.assertIsNotNone(pos, f"Failed to detect BACK TO TOURNAMENT (dark={dark})")
            self.assertLess(abs(pos[0] - target[0]), 25)
            self.assertLess(abs(pos[1] - target[1]), 20)

    def test_berserk_dark_and_light(self) -> None:
        search_region = (1323, 152, 582, 824)
        for text, dark in (("GO BERSERK", True), ("BERSERK", False)):
            target = (1590, 745)
            img = _make_panel_image(text, target, dark_theme=dark)
            pos = find_berserk_button(image=img, search_region=search_region)
            self.assertIsNotNone(pos, f"Failed to detect {text!r} (dark={dark})")
            self.assertLess(abs(pos[0] - target[0]), 25)
            self.assertLess(abs(pos[1] - target[1]), 20)

    def test_berserk_icon_next_to_clock_dark_and_light(self) -> None:
        """Live Lichess renders the berserk button as an icon, not text."""
        search_region = (1557, 663, 182, 100)
        for dark in (False, True):
            target = (1629, 705)
            img = _make_clock_row_image(
                icon_center=target,
                rank_center=(1708, 712),
                dark_theme=dark,
            )
            pos = find_berserk_button(image=img, search_region=search_region)
            self.assertIsNotNone(pos, f"Failed to detect berserk icon (dark={dark})")
            self.assertLess(abs(pos[0] - target[0]), 12)
            self.assertLess(abs(pos[1] - target[1]), 12)

    def test_berserk_detector_ignores_clock_row_rank_text(self) -> None:
        """Tournament rank text beside the clock must not look like the icon."""
        search_region = (1557, 663, 182, 100)
        img = _make_clock_row_image(icon_center=None, rank_center=(1708, 712))
        self.assertIsNone(find_berserk_button(image=img, search_region=search_region))

    def test_lichess_site_uses_dynamic_then_fallback(self) -> None:
        site = LichessSite()
        actions = MagicMock()

        img_btt = _make_panel_image("BACK TO TOURNAMENT", (1600, 620), dark_theme=True)
        with patch("sites.lichess.SCREEN_CAPTURE") as mock_cap, \
             patch("sites.lichess.START_X", 547), \
             patch("sites.lichess.START_Y", 152), \
             patch("sites.lichess.STEP", 97):
            mock_cap.capture.return_value = img_btt
            self.assertTrue(site.back_to_lobby(actions))
            click_x, click_y = actions.click.call_args[0][:2]
            self.assertLess(abs(click_x - 1600), 25)
            self.assertLess(abs(click_y - 620), 20)

        actions.reset_mock()
        target = (1629, 705)
        img_berserk = _make_clock_row_image(icon_center=target, rank_center=(1708, 712))
        with patch("sites.lichess.SCREEN_CAPTURE") as mock_cap, \
             patch("auto_calibration.config.get_config", return_value=_FakeCalibrationConfig()):
            mock_cap.capture.return_value = img_berserk
            self.assertTrue(site.berserk(actions))
            click_x, click_y = actions.click.call_args[0][:2]
            self.assertLess(abs(click_x - target[0]), 12)
            self.assertLess(abs(click_y - target[1]), 12)

        actions.reset_mock()
        blank = np.full((1080, 1920, 3), 233, dtype=np.uint8)
        with patch("sites.lichess.SCREEN_CAPTURE") as mock_cap, \
             patch("auto_calibration.config.get_config", return_value=_FakeCalibrationConfig()):
            mock_cap.capture.return_value = blank
            self.assertTrue(site.berserk(actions))
            click_x, click_y = actions.click.call_args[0][:2]
            # Calibration-derived fallback inside the clock row to the right
            # of the clock, not the old hardcoded board-step offset.
            self.assertGreater(click_x, 1557)
            self.assertLess(click_x, 1700)
            self.assertGreater(click_y, 678)
            self.assertLess(click_y, 748)

    def test_join_withdraw_and_finished_detection(self) -> None:
        img_join = _make_panel_image("JOIN", (1380, 260), dark_theme=True)
        pos = find_join_tournament_button(image=img_join)
        self.assertIsNotNone(pos)
        self.assertLess(abs(pos[0] - 1380), 25)
        self.assertLess(abs(pos[1] - 260), 20)
        self.assertFalse(is_tournament_finished_screen(image=img_join))

        img_pause = _make_panel_image("PAUSE", (1380, 260), dark_theme=False)
        pos_w = find_withdraw_tournament_button(image=img_pause)
        self.assertIsNotNone(pos_w)
        self.assertLess(abs(pos_w[0] - 1380), 25)
        self.assertFalse(is_tournament_finished_screen(image=img_pause))

        img_done = _make_panel_image("TOURNAMENT COMPLETE", (980, 260), dark_theme=True)
        self.assertTrue(is_tournament_finished_screen(image=img_done))

    def test_tournament_closed_blue_banner_detection(self) -> None:
        """Lichess shows a blue info banner when arena pairings close."""
        for dark in (False, True):
            for text in (
                "The tournament pairings are now closed.",
                "All tournament pairings now closed",
            ):
                bg = (28, 28, 30) if dark else (242, 242, 242)
                img = np.full((1080, 1920, 3), bg, dtype=np.uint8)
                # Lichess blue notice bar (#3692e7 -> BGR 231, 146, 54)
                cv2.rectangle(img, (540, 260), (1325, 294), (218, 150, 78), -1)
                cv2.putText(
                    img,
                    text,
                    (740, 283),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                # Even if "PAUSE" appears elsewhere in the scan region, the
                # explicit closed-pairings banner must win.
                fg = (220, 220, 220) if dark else (40, 40, 40)
                cv2.putText(
                    img,
                    "PAUSE",
                    (1220, 420),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    fg,
                    2,
                    cv2.LINE_AA,
                )
                self.assertTrue(
                    is_tournament_finished_screen(image=img),
                    f"Failed to detect blue banner (dark={dark}, text={text!r})",
                )

        # A blue banner with unrelated text must not false-positive.
        img_other = np.full((1080, 1920, 3), 242, dtype=np.uint8)
        cv2.rectangle(img_other, (540, 260), (1325, 294), (218, 150, 78), -1)
        cv2.putText(
            img_other,
            "Waiting for next round pairing",
            (740, 283),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        self.assertFalse(is_tournament_finished_screen(image=img_other))

    def test_await_new_game_exits_early_on_stop_check(self) -> None:
        import sys

        for mod in ("engine", "common.custom_cursor", "pyautogui"):
            sys.modules.setdefault(mod, MagicMock())

        from clients import mp_original as mp

        calls = {"n": 0}

        def _stop_after_one() -> bool:
            calls["n"] += 1
            return calls["n"] >= 1

        with patch.object(mp, "new_game_found", return_value=None), \
             patch.object(mp, "save_debug_screenshot") as mock_save, \
             patch.object(mp, "play_sound") as mock_sound:
            res = mp.await_new_game(
                timeout=30,
                expected_time=180,
                stop_check=_stop_after_one,
                stop_check_interval=0.0,
            )

        self.assertIsNone(res)
        mock_save.assert_not_called()
        mock_sound.assert_not_called()

    def test_join_tournament_navigates_via_address_bar(self) -> None:
        site = LichessSite()
        actions = MagicMock()
        home_img = np.full((1080, 1920, 3), 240, dtype=np.uint8)
        tourn_img = _make_panel_image("JOIN", (1280, 280), dark_theme=False)

        with patch("sites.lichess.SCREEN_CAPTURE") as mock_cap:
            mock_cap.capture.side_effect = [home_img, tourn_img]
            ok = site.join_tournament(
                actions,
                tournament_url="https://lichess.org/tournament/11bbf9s5",
            )
        self.assertTrue(ok)
        actions.navigate_url.assert_called_once_with("https://lichess.org/tournament/11bbf9s5")
        click_x, click_y = actions.click.call_args[0][:2]
        self.assertLess(abs(click_x - 1280), 25)
        self.assertLess(abs(click_y - 280), 20)


class TestLichessTournamentsHelpers(unittest.TestCase):
    def test_parse_tournaments_payload_filters_and_sorts(self) -> None:
        now = 1_700_000_000.0
        payload = {
            "started": [
                {
                    "id": "live1",
                    "fullName": "Hourly Bullet Arena",
                    "clock": {"limit": 60, "increment": 0},
                    "minutes": 57,
                    "startsAt": int((now - 600) * 1000),
                    "finishesAt": int((now + 2400) * 1000),
                    "rated": True,
                    "variant": {"key": "standard"},
                    "nbPlayers": 420,
                    "perf": {"name": "Bullet"},
                },
                {
                    "id": "crazy1",
                    "fullName": "Crazyhouse Arena",
                    "clock": {"limit": 180, "increment": 0},
                    "minutes": 57,
                    "startsAt": int((now - 300) * 1000),
                    "finishesAt": int((now + 3000) * 1000),
                    "rated": True,
                    "variant": {"key": "crazyhouse"},
                    "nbPlayers": 50,
                },
            ],
            "created": [
                {
                    "id": "soon1",
                    "fullName": "Hourly Blitz Arena",
                    "clock": {"limit": 180, "increment": 0},
                    "minutes": 57,
                    "startsAt": int((now + 900) * 1000),
                    "finishesAt": int((now + 4500) * 1000),
                    "rated": True,
                    "variant": {"key": "standard"},
                    "nbPlayers": 80,
                    "perf": {"name": "Blitz"},
                },
                {
                    "id": "priv1",
                    "fullName": "Private Arena",
                    "private": True,
                    "clock": {"limit": 60, "increment": 0},
                    "minutes": 30,
                    "startsAt": int((now + 600) * 1000),
                    "finishesAt": int((now + 2400) * 1000),
                    "variant": {"key": "standard"},
                },
            ],
        }
        parsed = parse_tournaments_payload(payload, now_ts=now)
        self.assertEqual([t.tournament_id for t in parsed], ["live1", "soon1"])
        self.assertEqual(parsed[0].time_control_str, "1+0")
        self.assertEqual(parsed[0].url, "https://lichess.org/tournament/live1")
        self.assertIn("LIVE", parsed[0].format_label(now_ts=now))
        self.assertEqual(parsed[1].time_control_str, "3+0")

    def test_seconds_until_local_hhmm(self) -> None:
        now = datetime(2026, 12, 20, 23, 50, 0)
        self.assertAlmostEqual(seconds_until_local_hhmm("23:55", now=now), 300.0)
        # Midnight rollover (00:05 is 15 minutes away)
        self.assertAlmostEqual(seconds_until_local_hhmm("00:05", now=now), 900.0)
        # Recently passed -> join immediately (0.0)
        self.assertAlmostEqual(seconds_until_local_hhmm("23:40", now=now), 0.0)
        with self.assertRaises(ValueError):
            seconds_until_local_hhmm("25:99", now=now)


if __name__ == "__main__":
    unittest.main()
