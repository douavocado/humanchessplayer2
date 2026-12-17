"""Regression tests for calibration accuracy fixes and SIMD background removal."""

import unittest

import cv2
import numpy as np

from auto_calibration.colour_extractor import _estimate_premove_colour
from auto_calibration.panel_detector import ClockTextDetector
from auto_calibration.template_extractor import (
    remove_background_colours as te_remove_bg,
)
from auto_calibration.utils import remove_background_colours as utils_remove_bg
from chessimage.image_scrape_utils import (
    remove_background_colours as scrape_remove_bg,
)


def _reference_remove_background_colours(img: np.ndarray, thresh: float = 1.04) -> np.ndarray:
    """Original float32 reference implementation of remove_background_colours."""
    img_f = img.astype(np.float32)
    b, g, r = img_f[:, :, 0], img_f[:, :, 1], img_f[:, :, 2]
    eps = 1e-10
    t = thresh - 1.0
    mask = (
        (np.abs(b / (g + eps) - 1.0) < t)
        & (np.abs(b / (r + eps) - 1.0) < t)
        & (np.abs(g / (r + eps) - 1.0) < t)
    )
    abs_spread = np.max(img_f, axis=-1) - np.min(img_f, axis=-1)
    mask = mask | (abs_spread < 12)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return (gray * mask).astype(np.uint8)


class TestRemoveBackgroundColoursExactness(unittest.TestCase):
    def test_simd_fast_path_matches_reference_at_default_thresh(self):
        rng = np.random.default_rng(42)
        # Random BGR grid + explicit edge cases (near-black, exact grey, bright, 0-channel)
        img = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
        img[0, :50] = [0, 0, 0]
        img[1, :50] = [31, 33, 34]
        img[2, :50] = [255, 255, 255]
        img[3, :50] = [245, 255, 255]  # spread=10, ratio=0.9608 (boundary)
        img[4, :50] = [243, 255, 255]  # spread=12 (just excluded)
        img[5, :50] = [244, 255, 255]  # spread=11 (just included)

        expected = _reference_remove_background_colours(img, thresh=1.04)
        for name, fn in (
            ("image_scrape_utils", scrape_remove_bg),
            ("template_extractor", te_remove_bg),
            ("auto_calibration.utils", utils_remove_bg),
        ):
            with self.subTest(impl=name):
                actual = fn(img, thresh=1.04)
                self.assertEqual(actual.dtype, np.uint8)
                self.assertTrue(np.array_equal(actual, expected))

    def test_wider_threshold_matches_reference(self):
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        expected = _reference_remove_background_colours(img, thresh=1.6)
        self.assertTrue(np.array_equal(scrape_remove_bg(img, thresh=1.6), expected))
        self.assertTrue(np.array_equal(te_remove_bg(img, thresh=1.6), expected))


class TestPremoveColourAndClockWidth(unittest.TestCase):
    def test_lichess_premove_blend_matches_real_green_board_pixels(self):
        # Verified directly against live Lichess Xephyr screenshots (rgba(20, 30, 85, 0.5))
        self.assertEqual(_estimate_premove_colour([178, 246, 241]), [132, 138, 130])
        self.assertEqual(_estimate_premove_colour([93, 147, 89]), [89, 88, 54])

    def test_clock_width_ratio_allows_tenths_always_layout(self):
        # Lichess "Show tenths always" ("00:38.1") is ~0.28 of board width on 1080p
        self.assertGreaterEqual(ClockTextDetector.MAX_CLOCK_WIDTH_RATIO, 0.30)
        self.assertLess(ClockTextDetector.MAX_CLOCK_WIDTH_RATIO, 0.40)


if __name__ == "__main__":
    unittest.main()
