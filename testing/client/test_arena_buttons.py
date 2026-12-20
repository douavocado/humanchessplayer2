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
        blank = np.full((1080, 1920, 3), 30, dtype=np.uint8)
        with patch("sites.lichess.SCREEN_CAPTURE") as mock_cap, \
             patch("sites.lichess.START_X", 547), \
             patch("sites.lichess.START_Y", 152), \
             patch("sites.lichess.STEP", 97):
            mock_cap.capture.return_value = blank
            self.assertTrue(site.berserk(actions))
            click_x, click_y = actions.click.call_args[0][:2]
            self.assertAlmostEqual(click_x, 547 + 10.2 * 97)
            self.assertAlmostEqual(click_y, 152 + 6.4 * 97)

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
