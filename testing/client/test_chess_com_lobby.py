"""Regression test: the chess.com seek sequence follows the real page flow.

The first live seek attempt never reached the time-control grid. The sequence
was built from a screenshot in which hovering the left-nav "Play" entry opens
a submenu containing "Play Online", so the second click went to that submenu
position. Clicking "Play" does not hover it - it navigates to /play, and the
submenu leaves with the old page. The Play Online that is actually on screen
by then is a card on the right-hand panel, on the far side of the board.

Screenshots are gitignored, so as with the highlight colour table these
assert the invariant a working sequence has to satisfy - measured from
find_new_game_play_menu.png (the /play panel) and find_new_game_2/3.png (the
New Game panel) - rather than reading the images.
"""
import unittest

from sites.chess_com import (
    ChessComSite,
    PLAY_ONLINE_OFFSET,
    START_GAME_FALLBACK_OFFSET,
    START_GAME_SEARCH_BOX,
    TIME_CONTROL_DROPDOWN_OFFSET,
)

# The "Play Online" card on /play, in board steps from the board origin.
# Measured at 3840x2160: x 1404-1639, y 120-169 in a 1999-wide render of it.
CARD_X = (8.17, 10.10)
CARD_Y = (0.19, 0.60)


class _Recorder:
    """Stands in for SiteActions, recording the click sequence."""

    def __init__(self, panel_found):
        # what _find_start_game_button returns, in call order
        self._panel_found = list(panel_found)
        self.clicks = []
        self.sleeps = []
        self.logs = []

    def click(self, x, y, **kwargs):
        self.clicks.append((round(x, 1), round(y, 1)))

    def sleep(self, seconds):
        self.sleeps.append(seconds)

    def log(self, message):
        self.logs.append(message)

    def next_panel_result(self):
        if len(self._panel_found) > 1:
            return self._panel_found.pop(0)
        return self._panel_found[0]


class _StubbedSite(ChessComSite):
    """ChessComSite with the screen replaced by a scripted panel answer."""

    def __init__(self, recorder, play_online_cards=None, selection_results=None):
        super().__init__()
        self._recorder = recorder
        self._play_online_cards = list(play_online_cards) if play_online_cards is not None else [None]
        self.panel_probes = 0
        # One entry per time-control selection attempt; defaults to confirmed.
        self._selection_results = (
            list(selection_results) if selection_results is not None else None
        )
        self.selection_attempts = 0

    def _find_start_game_button(self):
        self.panel_probes += 1
        return self._recorder.next_panel_result()

    def _find_start_game_box(self):
        return None

    def _find_play_nav_button(self):
        return None

    def _find_play_online_card(self):
        if len(self._play_online_cards) > 1:
            return self._play_online_cards.pop(0)
        return self._play_online_cards[0]

    def _panel_ocr_words(self, top_y_offset=-0.2, height_steps=5.5):
        return [], None

    def _find_tc_cell(self, column, row, panel_x_bounds=None):
        return (150, 275)

    def _tc_grid_open(self):
        return False

    def _time_control_selected(self, time_control):
        self.selection_attempts += 1
        if self._selection_results is None:
            return True, True, True
        if len(self._selection_results) > 1:
            return self._selection_results.pop(0)
        return self._selection_results[0]


class PlayOnlineOffsetTest(unittest.TestCase):

    def test_play_online_is_on_the_right_hand_panel(self):
        """The regression itself: it was at -1.71, over the left nav."""
        self.assertGreater(PLAY_ONLINE_OFFSET[0], 8.0)

    def test_play_online_lands_inside_the_measured_card(self):
        x, y = PLAY_ONLINE_OFFSET
        self.assertTrue(CARD_X[0] < x < CARD_X[1], f"x offset {x} outside the card")
        self.assertTrue(CARD_Y[0] < y < CARD_Y[1], f"y offset {y} outside the card")

    def test_play_online_shares_the_panel_column_with_the_new_game_controls(self):
        """
        Both panels occupy the same right-hand column, so a Play Online
        offset far from it would mean one of the two was mismeasured.
        """
        self.assertLess(abs(PLAY_ONLINE_OFFSET[0] - TIME_CONTROL_DROPDOWN_OFFSET[0]), 0.5)

    def test_play_online_sits_within_the_start_game_search_box(self):
        """
        Which is why the skip guard exists: on the New Game panel that same
        point is between the time-control dropdown (0.25) and Start Game
        (0.52), so clicking it there would hit a control rather than nothing.
        """
        bx, by, bw, bh = START_GAME_SEARCH_BOX
        self.assertTrue(bx <= PLAY_ONLINE_OFFSET[0] <= bx + bw)
        self.assertTrue(by <= PLAY_ONLINE_OFFSET[1] <= by + bh)
        self.assertLess(TIME_CONTROL_DROPDOWN_OFFSET[1], PLAY_ONLINE_OFFSET[1])
        self.assertLess(PLAY_ONLINE_OFFSET[1], START_GAME_FALLBACK_OFFSET[1])


class SeekSequenceTest(unittest.TestCase):

    def _run(self, panel_found, time_control="1+0"):
        rec = _Recorder(panel_found)
        site = _StubbedSite(rec)
        ok = site.start_new_game(rec, time_control)
        return ok, rec, site

    def test_clicks_play_online_when_the_panel_is_not_up(self):
        # not up on the first probe, up once clicked
        ok, rec, _site = self._run([None, (100, 200)])
        self.assertTrue(ok)
        expected = ChessComSite._at(PLAY_ONLINE_OFFSET)
        self.assertIn((round(expected[0], 1), round(expected[1], 1)), rec.clicks)

    def test_full_sequence_is_five_clicks(self):
        """Play, Play Online, dropdown, the control, Start Game."""
        ok, rec, _site = self._run([None, (100, 200)])
        self.assertTrue(ok)
        self.assertEqual(len(rec.clicks), 5)

    def test_skips_play_online_when_already_on_the_new_game_panel(self):
        ok, rec, _site = self._run([(100, 200)])
        self.assertTrue(ok)
        expected = ChessComSite._at(PLAY_ONLINE_OFFSET)
        self.assertNotIn((round(expected[0], 1), round(expected[1], 1)), rec.clicks)
        self.assertEqual(len(rec.clicks), 4)

    def test_gives_up_rather_than_clicking_blind_when_the_panel_never_loads(self):
        """
        Every remaining click is a fixed position. On a page that is not the
        New Game panel they land on whatever is there - on /play itself the
        dropdown offset is the Play Online card - so stopping is the only
        answer that cannot start the wrong kind of game.
        """
        ok, rec, site = self._run([None])
        self.assertFalse(ok)
        self.assertEqual(len(rec.clicks), 2)   # Play, Play Online, then stop
        self.assertTrue(any("never appeared" in m for m in rec.logs))
        self.assertGreater(site.panel_probes, 2, "should have retried, not probed once")

    def test_unsupported_time_control_is_refused_before_any_click(self):
        ok, rec, _site = self._run([(100, 200)], time_control="5+3")
        self.assertFalse(ok)
        self.assertEqual(rec.clicks, [])
        self.assertTrue(any("not on the default grid" in m for m in rec.logs))

    def test_recovers_when_play_online_card_appears_after_slow_page_load(self):
        """If /play finishes loading after the initial click, clicking Play Online
        once it appears inside _wait_for_new_game_panel recovers the seek."""
        # None for the initial check, wait probe, and the re-check made just
        # before the retry click; then the panel is up on the next probe.
        rec = _Recorder([None, None, None, (100, 200)])
        site = _StubbedSite(rec, play_online_cards=[None, (1400, 220), None])
        ok = site.start_new_game(rec, "1+0")
        self.assertTrue(ok)
        self.assertIn((1400, 220), rec.clicks)
        self.assertTrue(any("slow /play load" in m for m in rec.logs))

    def test_does_not_retry_play_online_card_once_panel_is_up(self):
        """
        The Play Online card's coordinates are inside the New Game panel's
        time-control dropdown, so a retry click that lands after the first
        click navigated opens the grid unexpectedly.
        """
        rec = _Recorder([None, None, (100, 200)])
        site = _StubbedSite(rec, play_online_cards=[None, (1400, 220), None])
        ok = site.start_new_game(rec, "1+0")
        self.assertTrue(ok)
        self.assertNotIn((1400, 220), rec.clicks)
        self.assertFalse(any("slow /play load" in m for m in rec.logs))


class TimeControlSelectionTest(unittest.TestCase):

    def test_retries_when_selection_is_not_confirmed_then_proceeds(self):
        rec = _Recorder([(100, 200)])
        # Attempt 1 fails both checks; attempt 2 confirms on its first check.
        site = _StubbedSite(
            rec,
            selection_results=[
                (False, False, False), (False, False, False), (True, True, True)])
        ok = site.start_new_game(rec, "3+0")
        self.assertTrue(ok)
        self.assertEqual(
            sum("not confirmed" in m for m in rec.logs), 1)
        # Start Game click is the last click once the retry confirms.
        self.assertEqual(rec.clicks[-1], (100.0, 200.0))

    def test_refuses_to_click_start_game_if_time_control_never_takes(self):
        """
        A missed grid click leaves chess.com on its default 1+0 (60s); starting
        that would produce a game new-game detection rejects for an expected
        180s clock. Refuse rather than start the wrong control.
        """
        rec = _Recorder([(100, 200)])
        site = _StubbedSite(
            rec, selection_results=[(False, False, False)])
        ok = site.start_new_game(rec, "3+0")
        self.assertFalse(ok)
        self.assertEqual(
            sum("not confirmed" in m for m in rec.logs), 3)
        self.assertNotIn((100.0, 200.0), rec.clicks)
        self.assertTrue(any("not clicking Start Game" in m for m in rec.logs))


class TimeControlFallbackGeometryTest(unittest.TestCase):

    def test_fallback_cells_span_the_start_button_panel(self):
        """
        The lobby panel has a fixed CSS width independent of board scale, so
        fallback positions must come from the measured Start Game button box,
        not board-relative offsets (which were off by >150px at 1080p).
        """
        site = ChessComSite()
        box = (1206, 248, 432, 56)
        bx, by, bw, bh = box
        row_ys = []
        for column, expected_x in enumerate(
                (bx + bw / 6.0, bx + bw / 2.0, bx + 5.0 * bw / 6.0)):
            x, y = site._fallback_tc_cell(box, column, 'blitz')
            self.assertAlmostEqual(x, expected_x, delta=1.0)
            row_ys.append(y)
        self.assertGreater(row_ys[0], by + bh)   # expanded grid is below button
        dd = site._fallback_tc_dropdown(box)
        self.assertEqual(dd[0], bx + bw // 2)
        self.assertLess(dd[1], by + bh // 2)


class ActiveSearchAndExpandedGridRegressionTest(unittest.TestCase):
    """2026-12-26_12-26-33: 60s await_new_game timeout fired while chess.com
    was 'Still searching..', start_new_game navigated away to /play (abandoning
    the game when it paired), and an expanded dropdown pushed Start Game past
    the old 6.5*STEP search box."""

    def test_keeps_matching_active_search_alive_without_clicking_away(self):
        rec = _Recorder([(100, 200)])
        site = _StubbedSite(rec)
        site._panel_ocr_words = lambda top_y_offset=-0.2, height_steps=5.5: (
            [
                ("searching", 1210, 205, 80, 18),
                ("3min", 1410, 560, 42, 20),
                ("still", 1390, 590, 35, 16),
                ("searching..", 1430, 590, 85, 16),
                ("cancel", 1412, 642, 56, 18),
            ],
            (1200, 170, 480, 700),
        )
        site._tc_clock_matches = lambda tc: True

        ok = site.start_new_game(rec, "3+0")
        self.assertTrue(ok)
        self.assertEqual(rec.clicks, [], "must not click Play or navigate away while search is active")
        self.assertTrue(any("keeping existing seek alive" in m for m in rec.logs))

    def test_cancels_mismatched_active_search_before_reseeking(self):
        rec = _Recorder([(100, 200)])
        site = _StubbedSite(rec)
        words_calls = [0]

        def scripted_words(top_y_offset=-0.2, height_steps=5.5):
            words_calls[0] += 1
            if words_calls[0] == 1:
                return (
                    [
                        ("searching", 1210, 205, 80, 18),
                        ("cancel", 1400, 640, 60, 20),
                    ],
                    (1200, 170, 480, 700),
                )
            return [], None

        site._panel_ocr_words = scripted_words
        site._tc_clock_matches = lambda tc: False

        ok = site.start_new_game(rec, "3+0")
        self.assertTrue(ok)
        # First click must be on the Cancel button (1430, 650) before left-nav Play.
        self.assertEqual(rec.clicks[0], (1430, 650))
        self.assertTrue(any("clicking Cancel" in m for m in rec.logs))

    def test_pushed_down_expanded_start_box_preserves_collapsed_fallback_anchor(self):
        """When Attempt 1 opens the dropdown and Start Game is pushed down from
        y=248 to y=788, Attempt 2 must still anchor vertical fallbacks on the
        collapsed y=248 box (not y=788 and not None/4K offsets) and close the
        left-open grid."""
        rec = _Recorder([(1422, 276)])
        site = _StubbedSite(
            rec,
            selection_results=[(False, False, False)],
        )
        boxes = [
            (1206, 248, 432, 56),  # initial collapsed box before loop
            (1206, 248, 432, 56),  # attempt 1 start
            (1206, 788, 432, 56),  # after attempt 1 miss: pushed down by open grid
            (1206, 788, 432, 56),  # attempt 2 start: still pushed down
            (1206, 788, 432, 56),  # after attempt 2 miss
            (1206, 788, 432, 56),  # attempt 3 start
            (1206, 788, 432, 56),  # after attempt 3 miss -> closes grid
        ]
        site._find_start_game_box = lambda: boxes.pop(0) if len(boxes) > 1 else boxes[0]
        site._find_tc_cell = lambda column, row, panel_x_bounds=None: None

        ok = site.start_new_game(rec, "3+0")
        self.assertFalse(ok)
        collapsed_cell = site._fallback_tc_cell((1206, 248, 432, 56), 0, "blitz")
        pushed_cell = site._fallback_tc_cell((1206, 788, 432, 56), 0, "blitz")
        self.assertIn((round(collapsed_cell[0], 1), round(collapsed_cell[1], 1)), rec.clicks)
        self.assertNotIn((round(pushed_cell[0], 1), round(pushed_cell[1], 1)), rec.clicks)

    def test_is_search_in_progress_and_cancel_search_click_cancel_before_exit(self):
        """2026-12-26_12-41-31: after 3x60s waits the session gave up and exited
        while chess.com's 'Still searching...' seek was still active, so a game
        paired after the bot had already quit."""
        rec = _Recorder([None])
        site = _StubbedSite(rec)
        site._panel_ocr_words = lambda top_y_offset=-0.2, height_steps=5.5: (
            [
                ("searching.", 1210, 205, 80, 18),
                ("3min", 1410, 560, 42, 20),
                ("still", 1390, 590, 35, 16),
                ("searching...", 1430, 590, 92, 16),
                ("cancel", 1400, 640, 60, 20),
            ],
            (1200, 170, 480, 700),
        )
        site._tc_clock_matches = lambda tc: tc == "3+0"

        self.assertTrue(site.is_search_in_progress("3+0"))
        self.assertFalse(site.is_search_in_progress("1+0"))
        self.assertTrue(site.cancel_search(rec))
        self.assertEqual(rec.clicks, [(1430, 650)])
        self.assertTrue(any("cancelling active matchmaking search" in m for m in rec.logs))


if __name__ == "__main__":
    unittest.main()
