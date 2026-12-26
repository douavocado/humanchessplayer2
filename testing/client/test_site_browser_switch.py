"""Regression tests: the browser page follows the calibration profile's site.

``calibration_info.site`` selects both the Site behaviour layer and (now) the
page the browser must be showing. If the active window title indicates the
other site, or cannot be identified, the client types the profile site's URL
into the address bar and presses Enter instead of clicking on the wrong site.
"""

from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock

for mod in ("engine", "common.custom_cursor", "pyautogui"):
    sys.modules.setdefault(mod, MagicMock())

import clients.mp_original as mp
from sites import site_from_window_title, site_url_for


class _FakeSite:
    def __init__(self, name):
        self.name = name


class SiteTitleDetectionTest(unittest.TestCase):

    def test_chess_com_window_title(self):
        self.assertEqual(
            site_from_window_title(
                "Play Chess Online for FREE - 2 Player Chess - Chess.com - Google Chrome"
            ),
            "chess_com",
        )

    def test_lichess_window_title(self):
        self.assertEqual(
            site_from_window_title(
                "Waiting for opponent - Play someone • lichess.org - Google Chrome"
            ),
            "lichess",
        )

    def test_unknown_title_is_none(self):
        self.assertIsNone(site_from_window_title("New Tab - Google Chrome"))
        self.assertIsNone(site_from_window_title(""))

    def test_profile_site_maps_to_expected_home_urls(self):
        self.assertEqual(site_url_for("lichess"), "https://lichess.org")
        self.assertEqual(
            site_url_for("chess_com"), "https://www.chess.com/play/online"
        )
        self.assertEqual(
            site_url_for("chess.com"), "https://www.chess.com/play/online"
        )


class EnsureBrowserOnSiteTest(unittest.TestCase):

    def _run(self, name, titles, caps=False):
        saved = {
            "SITE": mp.SITE,
            "active_window_title": mp.active_window_title,
            "navigate_browser_url": mp.navigate_browser_url,
            "site_url_for": mp.site_url_for,
            "site_from_window_title": mp.site_from_window_title,
            "is_capslock_on": mp.is_capslock_on,
            "write_log": mp.write_log,
            "sleep": mp.time.sleep,
        }
        calls = []

        def navigate(url, *a, **kw):
            calls.append(url)

        try:
            mp.SITE = _FakeSite(name)
            mp.site_url_for = lambda site: site_url_for(site)
            mp.site_from_window_title = site_from_window_title
            mp.is_capslock_on = lambda: caps
            mp.navigate_browser_url = navigate
            mp.write_log = lambda: None
            mp.time.sleep = lambda _s: None
            it = iter(titles)
            mp.active_window_title = lambda: next(it, titles[-1])
            ok = mp.ensure_browser_on_site(timeout=1.0)
            return ok, calls
        finally:
            mp.SITE = saved["SITE"]
            mp.active_window_title = saved["active_window_title"]
            mp.navigate_browser_url = saved["navigate_browser_url"]
            mp.site_url_for = saved["site_url_for"]
            mp.site_from_window_title = saved["site_from_window_title"]
            mp.is_capslock_on = saved["is_capslock_on"]
            mp.write_log = saved["write_log"]
            mp.time.sleep = saved["sleep"]

    def test_no_navigation_when_already_on_profile_site(self):
        ok, calls = self._run(
            "lichess",
            ["Waiting - lichess.org - Google Chrome"],
        )
        self.assertTrue(ok)
        self.assertEqual(calls, [])

    def test_switches_from_other_site_via_address_bar(self):
        ok, calls = self._run(
            "lichess",
            ["Play Chess Online - Chess.com - Google Chrome",
             "lichess.org • Free Online Chess - Google Chrome"],
        )
        self.assertTrue(ok)
        self.assertEqual(calls, ["https://lichess.org"])

    def test_switches_to_chess_com_from_lichess(self):
        ok, calls = self._run(
            "chess_com",
            ["lichess.org • Free Online Chess - Google Chrome",
             "Play Chess Online - Chess.com - Google Chrome"],
        )
        self.assertTrue(ok)
        self.assertEqual(calls, ["https://www.chess.com/play/online"])

    def test_unknown_title_also_navigates(self):
        ok, calls = self._run(
            "chess_com",
            ["New Tab - Google Chrome",
             "Play Chess Online - Chess.com - Google Chrome"],
        )
        self.assertTrue(ok)
        self.assertEqual(calls, ["https://www.chess.com/play/online"])

    def test_caps_lock_blocks_navigation(self):
        ok, calls = self._run(
            "chess_com",
            ["lichess.org • Free Online Chess - Google Chrome"],
            caps=True,
        )
        self.assertFalse(ok)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
