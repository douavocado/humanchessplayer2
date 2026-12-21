"""Unit tests for dynamic Chess.com resign button detection (streamer-banner shift)."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from auto_calibration.button_detector import find_chess_com_resign_button
from sites.chess_com import ChessComSite


def _make_chess_com_panel_with_resign(resign_y: int, with_streamer_banner: bool = False) -> np.ndarray:
    img = np.full((1080, 1920, 3), (33, 36, 38), dtype=np.uint8)
    # Right-hand game panel
    cv2.rectangle(img, (1170, 90), (1670, 1065), (33, 36, 38), -1)
    cv2.putText(
        img,
        "Draw",
        (1200, resign_y + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (205, 205, 205),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "Resign",
        (1280, resign_y + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (205, 205, 205),
        1,
        cv2.LINE_AA,
    )
    if with_streamer_banner:
        # Purple streamer banner at bottom of right panel (pushes Resign up)
        cv2.rectangle(img, (1170, 1015), (1670, 1068), (85, 58, 60), -1)
        cv2.putText(
            img,
            "Schachlatan64 is streaming",
            (1220, 1048),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return img


class TestChessComResignDetection(unittest.TestCase):
    def test_detects_resign_shifted_up_by_streamer_banner(self) -> None:
        img = _make_chess_com_panel_with_resign(resign_y=994, with_streamer_banner=True)
        pos = find_chess_com_resign_button(image=img)
        self.assertIsNotNone(pos)
        x, y = pos
        self.assertLess(abs(x - 1308), 30)
        self.assertLess(abs(y - 994), 15)

    def test_site_resign_uses_dynamic_position_over_stale_calibration(self) -> None:
        site = ChessComSite()
        actions = MagicMock()
        img = _make_chess_com_panel_with_resign(resign_y=994, with_streamer_banner=True)

        fake_cfg = MagicMock()
        fake_cfg.get_resign_button_position.return_value = (1297, 1042)

        with patch("sites.chess_com.SCREEN_CAPTURE") as mock_cap, \
             patch("auto_calibration.config.get_config", return_value=fake_cfg):
            mock_cap.capture.return_value = img
            ok = site.resign(actions)

        self.assertTrue(ok)
        click_x, click_y = actions.click.call_args[0][:2]
        self.assertLess(abs(click_x - 1308), 30)
        self.assertLess(abs(click_y - 994), 15)

    def test_site_resign_falls_back_to_calibrated_position(self) -> None:
        site = ChessComSite()
        actions = MagicMock()
        blank = np.full((1080, 1920, 3), 36, dtype=np.uint8)

        fake_cfg = MagicMock()
        fake_cfg.get_resign_button_position.return_value = (1297, 1042)

        with patch("sites.chess_com.SCREEN_CAPTURE") as mock_cap, \
             patch("auto_calibration.config.get_config", return_value=fake_cfg):
            mock_cap.capture.return_value = blank
            ok = site.resign(actions)

        self.assertTrue(ok)
        click_x, click_y = actions.click.call_args[0][:2]
        self.assertEqual((click_x, click_y), (1297, 1042))


if __name__ == "__main__":
    unittest.main()
