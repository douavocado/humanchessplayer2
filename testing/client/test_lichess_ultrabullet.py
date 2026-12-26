"""Rated UltraBullet (15s / ¼+0) seek support on Lichess."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from auto_calibration.button_detector import find_create_lobby_game_button
from common.time_control import format_time_control
from sites.lichess import LichessSite


def _make_setup_modal_image(button_center=(960, 760), dark_theme=False):
    """Synthetic Lichess lobby with the custom-seek modal open."""
    bg = (24, 22, 20) if dark_theme else (238, 238, 238)
    fg = (225, 225, 225) if dark_theme else (35, 35, 35)
    button_bg = (218, 150, 78)  # Lichess secondary blue, BGR (saturated)
    button_fg = (255, 255, 255)
    img = np.full((1080, 1920, 3), bg, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Modal heading (same text as the footer button; must NOT be clicked).
    (hw, _hh), _ = cv2.getTextSize("Create lobby game", font, 0.9, 2)
    cv2.putText(
        img, "Create lobby game",
        (960 - hw // 2, 200), font, 0.9, fg, 2, cv2.LINE_AA,
    )

    cx, cy = button_center
    scale, thickness = 0.72, 2
    (tw, th), _ = cv2.getTextSize("Create lobby game", font, scale, thickness)
    pad_x, pad_y = 28, 16
    cv2.rectangle(
        img,
        (cx - tw // 2 - pad_x, cy - th // 2 - pad_y),
        (cx + tw // 2 + pad_x, cy + th // 2 + pad_y),
        button_bg,
        -1,
    )
    cv2.putText(
        img, "Create lobby game",
        (cx - tw // 2, cy + th // 2), font, scale, button_fg, thickness,
        cv2.LINE_AA,
    )
    return img


class TestLichessUltrabulletSeek(unittest.TestCase):
    def test_time_control_string_formats_fractional_minutes(self):
        self.assertEqual(format_time_control(15, 0), "¼+0")
        self.assertEqual(format_time_control(30, 0), "½+0")
        self.assertEqual(format_time_control(45, 0), "¾+0")
        self.assertEqual(format_time_control(60, 0), "1+0")
        self.assertEqual(format_time_control(180, 2), "3+2")
        self.assertEqual(format_time_control(90, 0), "1.5+0")

    def test_custom_seek_url_only_for_sub_minute_controls(self):
        site = LichessSite()
        self.assertEqual(
            site._custom_seek_url("¼+0"),
            "https://lichess.org/?minutesPerSide=0.25&increment=0&gameMode=rated#hook",
        )
        self.assertEqual(
            site._custom_seek_url("½+0"),
            "https://lichess.org/?minutesPerSide=0.5&increment=0&gameMode=rated#hook",
        )
        self.assertIsNone(site._custom_seek_url("1+0"))
        self.assertIsNone(site._custom_seek_url("3+2"))

    def test_detector_clicks_footer_button_not_modal_heading(self):
        for dark in (False, True):
            target = (960, 760)
            img = _make_setup_modal_image(button_center=target, dark_theme=dark)
            pos = find_create_lobby_game_button(image=img)
            self.assertIsNotNone(pos, f"heading/button not detected (dark={dark})")
            self.assertLess(abs(pos[0] - target[0]), 30)
            self.assertLess(abs(pos[1] - target[1]), 25)

    def test_start_new_game_seeks_rated_ultrabullet_via_custom_modal(self):
        site = LichessSite()
        actions = MagicMock()
        actions.navigate_url = MagicMock()
        img = _make_setup_modal_image()

        with patch("sites.lichess.SCREEN_CAPTURE") as mock_cap:
            mock_cap.capture.side_effect = [img]
            ok = site.start_new_game(actions, "¼+0")

        self.assertTrue(ok)
        actions.navigate_url.assert_called_once_with(
            "https://lichess.org/?minutesPerSide=0.25&increment=0&gameMode=rated#hook"
        )
        click_x, click_y = actions.click.call_args[0][:2]
        self.assertLess(abs(click_x - 960), 30)
        self.assertLess(abs(click_y - 760), 25)

    def test_start_new_game_without_navigation_does_not_fallback_to_quick_pairing(self):
        site = LichessSite()
        actions = MagicMock()
        actions.navigate_url = None
        self.assertFalse(site.start_new_game(actions, "¼+0"))
        actions.click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
