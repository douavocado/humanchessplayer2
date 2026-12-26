"""Faster move-retry behaviour under low-clock errors."""
from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch

for mod in ("engine", "common.custom_cursor", "pyautogui"):
    sys.modules.setdefault(mod, MagicMock())

from common.move_timing import (
    MOVE_RETRY_ATTEMPTS,
    MOVE_RETRY_ATTEMPTS_LOW_TIME,
    VERIFY_RETRY_DELAY,
    VERIFY_RETRY_DELAY_LOW_TIME,
    VERIFY_TIMEOUT,
    VERIFY_TIMEOUT_LOW_TIME,
    move_retry_attempts,
    move_retry_delay,
    move_verify_timeout,
)
import clients.mp_original as mp


class TestMoveRetryTiming(unittest.TestCase):
    def test_low_clock_uses_fast_verify_and_retries(self):
        for own_time in (5.0, 10.0, 15.0, 20.0):
            self.assertEqual(move_verify_timeout(own_time), VERIFY_TIMEOUT_LOW_TIME)
            self.assertEqual(move_retry_delay(own_time), VERIFY_RETRY_DELAY_LOW_TIME)
            self.assertEqual(move_retry_attempts(own_time), MOVE_RETRY_ATTEMPTS_LOW_TIME)
        self.assertEqual(move_verify_timeout(20.5), VERIFY_TIMEOUT)
        self.assertEqual(move_retry_delay(20.5), VERIFY_RETRY_DELAY)
        self.assertEqual(move_retry_attempts(20.5), MOVE_RETRY_ATTEMPTS)
        self.assertLess(VERIFY_TIMEOUT_LOW_TIME, VERIFY_TIMEOUT)
        self.assertGreater(MOVE_RETRY_ATTEMPTS_LOW_TIME, MOVE_RETRY_ATTEMPTS)


class TestExecuteMoveWithRetries(unittest.TestCase):
    def setUp(self):
        self._saved_clocks = list(mp.DYNAMIC_INFO.get("self_clock_times") or [])

    def tearDown(self):
        mp.DYNAMIC_INFO["self_clock_times"] = self._saved_clocks

    def test_retries_fast_with_same_premove_until_registered(self):
        with patch.object(mp, "make_move", side_effect=[False, False, True]) as mk, \
             patch.object(mp, "_should_retry_failed_move", return_value=True), \
             patch.object(mp.time, "sleep") as sleep:
            ok, diverged = mp._execute_move_with_retries(
                "f1g2", premove="e1g1", expected_board_fen="board", own_time=12.0
            )
        self.assertTrue(ok)
        self.assertFalse(diverged)
        self.assertEqual(mk.call_count, 3)
        for call in mk.call_args_list:
            self.assertEqual(call.args[0], "f1g2")
            self.assertEqual(call.kwargs.get("premove"), "e1g1")
        self.assertEqual(sleep.call_args_list, [
            unittest.mock.call(VERIFY_RETRY_DELAY_LOW_TIME),
            unittest.mock.call(VERIFY_RETRY_DELAY_LOW_TIME),
        ])

    def test_low_clock_caps_at_four_attempts(self):
        with patch.object(mp, "make_move", return_value=False) as mk, \
             patch.object(mp, "_should_retry_failed_move", return_value=True), \
             patch.object(mp.time, "sleep") as sleep:
            ok, diverged = mp._execute_move_with_retries(
                "f1g2", premove=None, expected_board_fen="board", own_time=10.0
            )
        self.assertFalse(ok)
        self.assertFalse(diverged)
        self.assertEqual(mk.call_count, MOVE_RETRY_ATTEMPTS_LOW_TIME)
        self.assertEqual(sleep.call_count, MOVE_RETRY_ATTEMPTS_LOW_TIME - 1)
        for call in sleep.call_args_list:
            self.assertEqual(call.args[0], VERIFY_RETRY_DELAY_LOW_TIME)

    def test_normal_clock_keeps_two_attempts_and_longer_delay(self):
        with patch.object(mp, "make_move", return_value=False) as mk, \
             patch.object(mp, "_should_retry_failed_move", return_value=True), \
             patch.object(mp.time, "sleep") as sleep:
            ok, diverged = mp._execute_move_with_retries(
                "f1g2", premove=None, expected_board_fen="board", own_time=60.0
            )
        self.assertFalse(ok)
        self.assertFalse(diverged)
        self.assertEqual(mk.call_count, MOVE_RETRY_ATTEMPTS)
        self.assertEqual(sleep.call_args.args[0], VERIFY_RETRY_DELAY)

    def test_stops_immediately_when_board_diverged(self):
        with patch.object(mp, "make_move", return_value=False) as mk, \
             patch.object(mp, "_should_retry_failed_move", return_value=False), \
             patch.object(mp.time, "sleep") as sleep:
            ok, diverged = mp._execute_move_with_retries(
                "f1g2", premove=None, expected_board_fen="board", own_time=10.0
            )
        self.assertFalse(ok)
        self.assertTrue(diverged)
        self.assertEqual(mk.call_count, 1)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
