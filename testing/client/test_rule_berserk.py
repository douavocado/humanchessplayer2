"""Unit tests for rule-based arena berserk (rating edge + opponent berserk detect)."""
from __future__ import annotations

import sys
import time
import unittest
from unittest.mock import MagicMock, patch

# clients.mp_original instantiates Engine() and CustomCursor() at module level;
# stub display/torch-bound modules so the import works headless.
for mod in ("engine", "common.custom_cursor", "pyautogui"):
    sys.modules.setdefault(mod, MagicMock())

import chess  # noqa: E402

import clients.mp_original as mp  # noqa: E402
from common.berserk_rule import (  # noqa: E402
    DEFAULT_RULE_BERSERK_OPP_FACTOR_PCT,
    DEFAULT_RULE_BERSERK_RATING_GAP,
    opponent_effective_rating,
    should_rule_berserk,
)


class _Site:
    def __init__(self, supports_berserk=True):
        self.supports_berserk = supports_berserk


class TestRuleBerserkPure(unittest.TestCase):

    def test_effective_rating_scales_only_when_berserked(self):
        self.assertEqual(opponent_effective_rating(2500, False), 2500.0)
        self.assertEqual(opponent_effective_rating(2500, True), 2000.0)
        self.assertEqual(opponent_effective_rating(2500, True, 70), 1750.0)
        self.assertIsNone(opponent_effective_rating(None, True))

    def test_gap_rule_is_strictly_more_than_gap(self):
        # 2500 vs 2600: not 200 above 2600, but 200 above 2600*0.8=2080.
        self.assertFalse(should_rule_berserk(2500, 2600, False))
        self.assertTrue(should_rule_berserk(2500, 2600, True))
        # Exactly on the boundary is not "more than".
        self.assertFalse(should_rule_berserk(2200, 2500, True))  # eff 2000 + 200 = 2200
        self.assertTrue(should_rule_berserk(2201, 2500, True))
        # Configurable gap and factor: eff = 2000, so 2150 > 2100 but not > 2201.
        self.assertTrue(should_rule_berserk(2150, 2500, True, rating_gap=100, opp_factor_pct=80))
        self.assertFalse(should_rule_berserk(2150, 2500, True, rating_gap=201, opp_factor_pct=80))
        # 2500*0.70 = 1750; 2000 > 1950, 1950 not > 1950.
        self.assertTrue(
            should_rule_berserk(2000, 2500, True, rating_gap=200, opp_factor_pct=70)
        )
        self.assertFalse(
            should_rule_berserk(1950, 2500, True, rating_gap=200, opp_factor_pct=70)
        )

    def test_missing_ratings_never_qualify(self):
        self.assertFalse(should_rule_berserk(None, 2500, True))
        self.assertFalse(should_rule_berserk(2500, None, True))

    def test_defaults(self):
        self.assertEqual(DEFAULT_RULE_BERSERK_RATING_GAP, 200)
        self.assertEqual(DEFAULT_RULE_BERSERK_OPP_FACTOR_PCT, 80.0)


class TestOpponentBerserkDetection(unittest.TestCase):

    def setUp(self):
        self._site = mp.SITE
        self._game_info = dict(mp.GAME_INFO)
        self._dynamic = dict(mp.DYNAMIC_INFO)

    def tearDown(self):
        mp.SITE = self._site
        mp.GAME_INFO.clear()
        mp.GAME_INFO.update(self._game_info)
        mp.DYNAMIC_INFO.clear()
        mp.DYNAMIC_INFO.update(self._dynamic)

    def test_classify_start_clock(self):
        classify = mp._classify_opponent_start_berserk
        # Exact half accepted (3+0 berserk reads 1:30 = 90s).
        self.assertTrue(classify([180, 90, 90], 180, elapsed=5.0))
        self.assertTrue(classify([90, 89], 180, elapsed=5.0))
        # Full clock is not berserked.
        self.assertFalse(classify([180, 179], 180, elapsed=5.0))
        # Conflicting readings don't confirm.
        self.assertFalse(classify([90, 178], 180, elapsed=5.0))
        # One reading isn't enough.
        self.assertFalse(classify([90], 180, elapsed=5.0))
        # Implausibly low (truncated wrong-state OCR) rejected.
        self.assertFalse(classify([10, 10], 180, elapsed=2.0))

    def test_detect_opponent_berserked_at_start(self):
        mp.SITE = _Site(True)
        mp.GAME_INFO["game_start_wall"] = time.time() - 5.0
        with patch.object(mp, "_gather_opponent_start_clock_readings",
                          return_value=[90, 89]):
            self.assertTrue(mp.detect_opponent_berserked_at_start(180))
        with patch.object(mp, "_gather_opponent_start_clock_readings",
                          return_value=[180, 179]):
            self.assertFalse(mp.detect_opponent_berserked_at_start(180))
        with patch.object(mp, "_gather_opponent_start_clock_readings",
                          return_value=[90]):
            self.assertFalse(mp.detect_opponent_berserked_at_start(180))

    def test_chess_com_never_has_berserk(self):
        mp.SITE = _Site(False)
        with patch.object(mp, "_gather_opponent_start_clock_readings",
                          return_value=[90, 89]):
            self.assertFalse(mp.detect_opponent_berserked_at_start(180))

    def test_read_opponent_start_clock_rejects_wrong_state_crop(self):
        # start1 layout shows 180 full; wrong start2 crop reads garbage 0.
        good = MagicMock()
        good.size = 100
        bad = MagicMock()
        bad.size = 100
        mp.SITE = _Site(True)
        mp.SITE.live_clock_states = ("start1", "start2", "play")
        mp.GAME_INFO["game_start_wall"] = time.time() - 3.0
        with patch.object(mp, "capture_top_clock", side_effect=[good, bad, bad]), \
             patch.object(mp, "read_clock", side_effect=[180, 0, None]), \
             patch.object(mp, "_clock_content_vertical_error", side_effect=[0.01, 0.01, 0.01]):
            self.assertEqual(mp._read_opponent_start_clock(180), 180)


class TestMaybeRuleBerserk(unittest.TestCase):

    def setUp(self):
        self._site = mp.SITE
        self._game_info = dict(mp.GAME_INFO)
        self._dynamic = dict(mp.DYNAMIC_INFO)
        mp.SITE = _Site(True)
        mp.DYNAMIC_INFO.update({
            "fens": ["rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"],
            "last_moves": ["e2e4"],
        })
        mp.GAME_INFO.update({
            "playing_side": chess.BLACK,
            "self_rating": 2500,
            "opp_rating": 2600,
            "self_initial_time": 180,
            "opp_initial_time": 180,
            "game_start_wall": time.time() - 5.0,
        })

    def tearDown(self):
        mp.SITE = self._site
        mp.GAME_INFO.clear()
        mp.GAME_INFO.update(self._game_info)
        mp.DYNAMIC_INFO.clear()
        mp.DYNAMIC_INFO.update(self._dynamic)

    def test_clicks_when_rating_rule_qualifies(self):
        with patch.object(mp, "_opponent_has_played_first_move", return_value=True), \
             patch.object(mp, "detect_opponent_berserked_at_start", return_value=True), \
             patch.object(mp, "berserk", return_value=True) as mock_berserk, \
             patch.object(mp, "write_log"), \
             patch.object(mp.time, "sleep"):
            self.assertTrue(mp.maybe_rule_berserk(rating_gap=200, opp_factor_pct=80))
        mock_berserk.assert_called_once()
        self.assertEqual(mp.GAME_INFO["opp_initial_time"], 90.0)

    def test_does_not_click_when_rule_fails(self):
        with patch.object(mp, "_opponent_has_played_first_move", return_value=True), \
             patch.object(mp, "detect_opponent_berserked_at_start", return_value=False), \
             patch.object(mp, "berserk") as mock_berserk, \
             patch.object(mp, "write_log"):
            self.assertFalse(mp.maybe_rule_berserk(rating_gap=200, opp_factor_pct=80))
        mock_berserk.assert_not_called()

    def test_missing_rating_retry_recovers_and_clicks(self):
        mp.GAME_INFO["self_rating"] = None
        with patch.object(mp, "_opponent_has_played_first_move", return_value=True), \
             patch.object(mp, "_retry_missing_ratings_for_rule") as mock_retry, \
             patch.object(mp, "detect_opponent_berserked_at_start", return_value=True), \
             patch.object(mp, "berserk", return_value=True) as mock_berserk, \
             patch.object(mp, "write_log"):
            # Retry helper mocked; simulate it having filled self_rating.
            def fill():
                mp.GAME_INFO["self_rating"] = 2500
            mock_retry.side_effect = fill
            self.assertTrue(mp.maybe_rule_berserk(rating_gap=200, opp_factor_pct=80))
        mock_berserk.assert_called_once()

    def test_missing_rating_after_retry_does_not_click(self):
        mp.GAME_INFO["self_rating"] = None
        with patch.object(mp, "_opponent_has_played_first_move", return_value=True), \
             patch.object(mp, "_retry_missing_ratings_for_rule"), \
             patch.object(mp, "detect_opponent_berserked_at_start", return_value=True), \
             patch.object(mp, "berserk") as mock_berserk, \
             patch.object(mp, "write_log"):
            self.assertFalse(mp.maybe_rule_berserk())
        mock_berserk.assert_not_called()

    def test_rating_retry_calls_capture_rating_agreed_for_missing_side(self):
        mp.GAME_INFO["self_rating"] = 2500
        mp.GAME_INFO["opp_rating"] = None
        with patch.object(mp, "capture_rating_agreed", return_value=2600) as mock_cap, \
             patch.object(mp, "write_log"):
            mp._retry_missing_ratings_for_rule(rounds=1)
        self.assertEqual(mock_cap.call_args.kwargs["side"], "opp")
        self.assertIn("deadline", mock_cap.call_args.kwargs)
        self.assertEqual(mp.GAME_INFO["opp_rating"], 2600)

    def test_rating_retry_respects_budget_when_rating_stays_missing(self):
        # An unreadable row must not burn the clock before move 1.
        mp.GAME_INFO["self_rating"] = 2500
        mp.GAME_INFO["opp_rating"] = None
        with patch.object(mp, "capture_rating_agreed", return_value=None) as mock_cap, \
             patch.object(mp, "write_log"):
            mp._retry_missing_ratings_for_rule(rounds=2, delay=0.0,
                                               budget_seconds=0.0)
        mock_cap.assert_not_called()

    def test_black_waits_for_opponents_first_move(self):
        mp.GAME_INFO["playing_side"] = chess.BLACK
        with patch.object(mp, "_opponent_has_played_first_move", return_value=False), \
             patch.object(mp, "await_move", return_value=True) as mock_await, \
             patch.object(mp, "detect_opponent_berserked_at_start", return_value=False), \
             patch.object(mp, "berserk", return_value=True) as mock_berserk, \
             patch.object(mp, "write_log"):
            # 2500 vs 2600 non-berserk does not qualify.
            self.assertFalse(mp.maybe_rule_berserk(rating_gap=200, opp_factor_pct=80))
        mock_await.assert_called_once_with(arena=True)
        mock_berserk.assert_not_called()


if __name__ == "__main__":
    unittest.main()
