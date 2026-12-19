"""Regression: await_move() must not return True on our own move-change highlight.

When make_move() sets AWAITING_FRESH_SCAN=True and the next full-image scan
discards a mid-drag transient frame, DYNAMIC_INFO["fens"][-1] still has our
turn. await_move() falls through into the scrape_move_change() loop, which
can pick up the highlights of our own just-completed move (legal on the
pre-move board) and adopt it via update_dynamic_info_from_screenshot(). That
flips the turn to the opponent. Returning True unconditionally handed the
opponent-to-move FEN to ENGINE.update_info(), crashing on:

    assert engine.current_board.turn == engine.input_info["side"]

Caught live in 2026-12-19 18:45:11 at t=111.2s after dragging f1a1.
"""
import sys
import unittest
from unittest.mock import MagicMock, patch

for mod in ("engine", "common.custom_cursor", "pyautogui"):
    sys.modules.setdefault(mod, MagicMock())

import chess

import clients.mp_original as mp


class TestAwaitMoveOwnMoveChange(unittest.TestCase):

    def test_own_move_change_keeps_waiting_until_opponent_replies(self):
        # Exact pre-move FEN from the 2026-12-19 18:45:11 crash: White to move,
        # we just dragged f1a1, so AWAITING_FRESH_SCAN is True and the full
        # image scan discarded a mid-drag transient frame.
        pre_move_fen = "r4r1k/ppqn2p1/7p/1PpQ4/P1P1P3/4B1PP/5PB1/b4RK1 w - - 2 27"
        opp_reply_board = chess.Board(pre_move_fen)
        opp_reply_board.push_uci("f1a1")
        opp_reply_board.push_uci("d7f6")

        saved_dynamic = mp.DYNAMIC_INFO
        saved_game = mp.GAME_INFO
        saved_awaiting = mp.AWAITING_FRESH_SCAN
        try:
            mp.GAME_INFO = {"playing_side": chess.WHITE}
            mp.DYNAMIC_INFO = {
                "fens": [pre_move_fen],
                "self_clock_times": [34],
                "opp_clock_times": [13],
                "last_moves": [],
            }
            mp.AWAITING_FRESH_SCAN = True

            # Call 1: full-image scan discards transient frame (no-op).
            # Call 2: full-image scan sees no opponent move yet (no-op).
            # Call 3: full-image scan adopts opponent's reply d7f6.
            full_calls = [0]

            def fake_fullimage():
                full_calls[0] += 1
                if full_calls[0] == 3:
                    mp.DYNAMIC_INFO["fens"].append(opp_reply_board.fen())
                    mp.DYNAMIC_INFO["last_moves"].append("d7f6")
                    mp.AWAITING_FRESH_SCAN = False

            # First move-change poll sees our own just-completed move f1a1.
            move_changes = iter([("f1a1", "a1f1"), None, None, None, None, None])

            with patch.object(mp, "check_game_end", return_value=False), \
                 patch.object(mp, "is_capslock_on", return_value=False), \
                 patch.object(mp, "update_dynamic_info_from_fullimage", side_effect=fake_fullimage), \
                 patch.object(mp, "scrape_move_change", side_effect=lambda _b: next(move_changes, None)), \
                 patch.object(mp, "capture_bottom_clock", return_value=None), \
                 patch.object(mp, "read_clock", return_value=33), \
                 patch.object(mp, "hover"), \
                 patch.object(mp, "wander"):
                result = mp.await_move(arena=False)

            self.assertTrue(result)
            self.assertEqual(full_calls[0], 3)
            self.assertFalse(mp.AWAITING_FRESH_SCAN)
            self.assertEqual(
                chess.Board(mp.DYNAMIC_INFO["fens"][-1]).turn,
                chess.WHITE,
            )
            self.assertEqual(mp.DYNAMIC_INFO["last_moves"], ["f1a1", "d7f6"])
        finally:
            mp.DYNAMIC_INFO = saved_dynamic
            mp.GAME_INFO = saved_game
            mp.AWAITING_FRESH_SCAN = saved_awaiting

    def test_opponent_move_change_still_returns_immediately(self):
        # Normal case: it is Black's turn, scrape_move_change detects d7f6,
        # which flips the turn to White (our side) -> await_move returns True
        # right away without waiting for another full-image scan.
        black_to_move_fen = "r4r1k/ppqn2p1/7p/1PpQ4/P1P1P3/4B1PP/5PB1/R5K1 b - - 0 27"
        saved_dynamic = mp.DYNAMIC_INFO
        saved_game = mp.GAME_INFO
        saved_awaiting = mp.AWAITING_FRESH_SCAN
        try:
            mp.GAME_INFO = {"playing_side": chess.WHITE}
            mp.DYNAMIC_INFO = {
                "fens": [black_to_move_fen],
                "self_clock_times": [33],
                "opp_clock_times": [13],
                "last_moves": ["f1a1"],
            }
            mp.AWAITING_FRESH_SCAN = False

            full_calls = [0]

            def fake_fullimage():
                full_calls[0] += 1

            with patch.object(mp, "check_game_end", return_value=False), \
                 patch.object(mp, "is_capslock_on", return_value=False), \
                 patch.object(mp, "update_dynamic_info_from_fullimage", side_effect=fake_fullimage), \
                 patch.object(mp, "scrape_move_change", return_value=("d7f6", "f6d7")), \
                 patch.object(mp, "capture_top_clock", return_value=None), \
                 patch.object(mp, "read_clock", return_value=12):
                result = mp.await_move(arena=False)

            self.assertTrue(result)
            self.assertEqual(full_calls[0], 1)
            self.assertEqual(
                chess.Board(mp.DYNAMIC_INFO["fens"][-1]).turn,
                chess.WHITE,
            )
            self.assertEqual(mp.DYNAMIC_INFO["last_moves"], ["f1a1", "d7f6"])
        finally:
            mp.DYNAMIC_INFO = saved_dynamic
            mp.GAME_INFO = saved_game
            mp.AWAITING_FRESH_SCAN = saved_awaiting


if __name__ == "__main__":
    unittest.main()
