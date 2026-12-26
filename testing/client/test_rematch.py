"""Tests for post-game rematch detection, clicking, and client workflow."""
from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch

for mod in ("engine", "common.custom_cursor", "pyautogui"):
    sys.modules.setdefault(mod, MagicMock())

import clients.mp_original as mp
from sites.base import parse_rematch_action
from sites.chess_com import ChessComSite
from sites.lichess import LichessSite


class RematchWordParsingTest(unittest.TestCase):
    def test_prefers_accept_over_rematch(self):
        words = [
            ("REMATCH", 100, 200),
            ("ACCEPT", 150, 250),
        ]
        self.assertEqual(parse_rematch_action(words), ("accepted", (150, 250)))
        self.assertEqual(
            parse_rematch_action([("Rematch", 12, 34)]),
            ("offered", (12, 34)),
        )
        self.assertEqual(
            parse_rematch_action([("Accept rematch", 44, 55)]),
            ("accepted", (44, 55)),
        )
        self.assertIsNone(parse_rematch_action([("Game", 1, 2), ("Review", 3, 4)]))


class SiteRematchInteractionTest(unittest.TestCase):
    def test_lichess_clicks_offer_or_accept_control(self):
        site = LichessSite()
        actions = MagicMock()
        with patch.object(
            site, "_ocr_status_panel_words",
            return_value=[("REMATCH", 1538, 581)],
        ):
            self.assertEqual(site.rematch(actions), "offered")
        x, y = actions.click.call_args[0][:2]
        self.assertEqual((x, y), (1538, 581))

        actions.reset_mock()
        with patch.object(
            site, "_ocr_status_panel_words",
            return_value=[("ACCEPT", 1500, 580)],
        ):
            self.assertEqual(site.rematch(actions), "accepted")
        x, y = actions.click.call_args[0][:2]
        self.assertEqual((x, y), (1500, 580))

        actions.reset_mock()
        with (
            patch.object(site, "_ocr_status_panel_words", return_value=[("MOVES", 1, 2)]),
            patch("sites.lichess.time.sleep"),
        ):
            self.assertEqual(site.rematch(actions), "")
        actions.click.assert_not_called()

        # Transient OCR miss (e.g. panel still settling) is retried.
        actions.reset_mock()
        with (
            patch.object(
                site,
                "_ocr_status_panel_words",
                side_effect=[[("ANALYSIS", 1, 2)], [("REMATCH", 1538, 581)]],
            ),
            patch("sites.lichess.time.sleep"),
        ):
            self.assertEqual(site.rematch(actions), "offered")
        actions.click.assert_called_once()

    def test_chess_com_clicks_offer_or_accept_control(self):
        site = ChessComSite()
        actions = MagicMock()
        with patch.object(
            site, "_ocr_action_words_in_box",
            side_effect=[[("Rematch", 822, 771)], []],
        ):
            self.assertEqual(site.rematch(actions), "offered")
        x, y = actions.click.call_args[0][:2]
        self.assertEqual((x, y), (822, 771))

        actions.reset_mock()
        with patch.object(
            site, "_ocr_action_words_in_box",
            side_effect=[[], [("Accept", 1400, 900)]],
        ):
            self.assertEqual(site.rematch(actions), "accepted")
        x, y = actions.click.call_args[0][:2]
        self.assertEqual((x, y), (1400, 900))

        actions.reset_mock()
        with patch.object(site, "_ocr_action_words_in_box", side_effect=[[], []]):
            self.assertEqual(site.rematch(actions), "")
        actions.click.assert_not_called()


class MaybeRematchWorkflowTest(unittest.TestCase):
    def setUp(self):
        self._site = mp.SITE

    def tearDown(self):
        mp.SITE = self._site

    def test_zero_probability_skips_everything(self):
        site = MagicMock()
        mp.SITE = site
        with (
            patch.object(mp, "write_log"),
            patch.object(mp.random, "random") as rnd,
            patch.object(mp.time, "sleep") as sleep,
        ):
            self.assertIsNone(mp.maybe_rematch("1+0", 60, 0.0))
        rnd.assert_not_called()
        sleep.assert_not_called()
        site.rematch.assert_not_called()

    def test_missed_roll_skips_rematch(self):
        site = MagicMock()
        mp.SITE = site
        with (
            patch.object(mp, "write_log"),
            patch.object(mp.random, "random", return_value=0.8),
            patch.object(mp.time, "sleep") as sleep,
        ):
            self.assertIsNone(mp.maybe_rematch("1+0", 60, 0.5))
        sleep.assert_not_called()
        site.rematch.assert_not_called()

    def test_offer_then_new_game_returns_starting_time(self):
        site = MagicMock()
        site.rematch.return_value = "offered"
        mp.SITE = site
        with (
            patch.object(mp, "write_log"),
            patch.object(mp, "_site_actions", return_value=object()),
            patch.object(mp, "is_capslock_on", return_value=False),
            patch.object(mp.random, "random", return_value=0.1),
            patch.object(
                mp.random, "uniform", side_effect=[1.25, 4.5]
            ) as uniform,
            patch.object(mp, "new_game_found", return_value=60) as found,
            patch.object(mp, "play_sound") as sound,
            patch.object(mp.time, "sleep") as sleep,
            patch.object(mp.time, "time", side_effect=[100.0, 101.0, 101.4]),
        ):
            res = mp.maybe_rematch("1+0", 60, 0.5)
        self.assertEqual(res, 60)
        site.rematch.assert_called_once()
        found.assert_called_once_with(expected_time=60)
        sound.assert_called_once()
        sleep.assert_called_once_with(1.25)
        self.assertEqual(uniform.call_args_list[0].args, (0.5, 2.0))
        self.assertEqual(uniform.call_args_list[1].args, (4.0, 7.0))

    def test_no_response_times_out_for_fallback_search(self):
        site = MagicMock()
        site.rematch.return_value = "accepted"
        mp.SITE = site
        clock = [100.0]
        sleeps = []

        def fake_time():
            return clock[0]

        def fake_sleep(seconds):
            sleeps.append(seconds)
            clock[0] += seconds

        with (
            patch.object(mp, "write_log"),
            patch.object(mp, "_site_actions", return_value=object()),
            patch.object(mp, "is_capslock_on", return_value=False),
            patch.object(mp.random, "random", return_value=0.1),
            patch.object(mp.random, "uniform", side_effect=[1.0, 5.0]),
            patch.object(mp, "new_game_found", return_value=None) as found,
            patch.object(mp.time, "time", side_effect=fake_time),
            patch.object(mp.time, "sleep", side_effect=fake_sleep),
        ):
            res = mp.maybe_rematch("1+0", 60, 0.5)
        self.assertIsNone(res)
        site.rematch.assert_called_once()
        self.assertGreater(found.call_count, 1)
        # 1s pre-delay + 5s response wait
        self.assertAlmostEqual(sum(sleeps), 6.0, places=1)

    def test_missing_control_returns_none_without_waiting(self):
        site = MagicMock()
        site.rematch.return_value = ""
        mp.SITE = site
        with (
            patch.object(mp, "write_log"),
            patch.object(mp, "_site_actions", return_value=object()),
            patch.object(mp, "is_capslock_on", return_value=False),
            patch.object(mp.random, "random", return_value=0.1),
            patch.object(mp.random, "uniform", side_effect=[1.0]),
            patch.object(mp, "new_game_found") as found,
            patch.object(mp.time, "sleep") as sleep,
        ):
            self.assertIsNone(mp.maybe_rematch("1+0", 60, 0.5))
        found.assert_not_called()
        sleep.assert_called_once_with(1.0)


if __name__ == "__main__":
    unittest.main()
