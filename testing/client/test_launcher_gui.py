"""Unit tests for the HumanChessPlayer GUI launcher config and process manager."""
from __future__ import annotations

import json
import queue
import sys
import tempfile
import time
import unittest
from pathlib import Path

from gui.config import (
    LauncherConfig,
    build_debug_cmd,
    build_live_calibrator_cmd,
    build_offline_fitter_cmd,
    build_play_cmd,
    build_readback_test_cmd,
    build_xephyr_cmd,
    discover_profiles,
    format_command,
    normalize_display,
)
from gui.process_manager import LogEvent, ManagedProcess


class TestLauncherConfigAndBuilders(unittest.TestCase):
    def test_config_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "launcher.json"
            original = LauncherConfig(
                xephyr_display=":3",
                xephyr_mute_audio=True,
                calibration_profile="xephyr_chess_com",
                time_seconds=180,
                increment_seconds=2,
                games=10,
                arena=True,
                berserk=True,
                rule_berserk=False,
                rule_berserk_rating_gap="250",
                rule_berserk_opp_factor="75",
                difficulty="5",
                quickness="2.2",
                target_rating="2700",
                opening_book_fast_path=True,
                reeval_order="eval",
                midgame_breadth_bonus="2",
                prob_model="policy_m2_mixed.pt",
                human_search_mode="recalibrated",
                rematch_probability=0.75,
            )
            original.save(cfg_path)
            loaded = LauncherConfig.load(cfg_path)
            self.assertEqual(loaded, original)

    def test_normalize_display(self) -> None:
        self.assertEqual(normalize_display("2"), ":2")
        self.assertEqual(normalize_display(":2"), ":2")
        self.assertEqual(normalize_display("  "), ":2")

    def test_discover_prob_models_lists_policy_checkpoints(self) -> None:
        from gui.config import discover_prob_models
        names = discover_prob_models()
        self.assertIn("policy_m2_mixed.pt", names)
        self.assertTrue(all(n.endswith(".pt") for n in names))
        cfg = LauncherConfig(prob_model="", human_search_mode="")
        cmd, _ = build_play_cmd("venv/bin/python", cfg)
        self.assertNotIn("--prob-model", cmd)
        self.assertNotIn("--human-search-mode", cmd)

    def test_discover_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "alpha.json").write_text(
                json.dumps({
                    "calibration_info": {"site": "chess_com", "timestamp": "2026-12-19T12:00:00"},
                    "coordinates": {"board": {"width": 824}},
                }),
                encoding="utf-8",
            )
            (d / "beta.json").write_text(json.dumps({"calibration_info": {}}), encoding="utf-8")
            profiles = discover_profiles(d)
            self.assertEqual([p.name for p in profiles], ["alpha", "beta"])
            self.assertEqual(profiles[0].site, "chess_com")
            self.assertEqual(profiles[0].board_size, 824)
            self.assertEqual(profiles[1].site, "lichess")

    def test_build_xephyr_cmd(self) -> None:
        cfg = LauncherConfig(
            xephyr_display="2",
            xephyr_size="1920x1080",
            xephyr_browser="chrome",
            xephyr_url="https://www.chess.com/play/online",
            xephyr_glamor="no",
            xephyr_mute_audio=True,
        )
        start_cmd = build_xephyr_cmd("start", cfg, Path("scripts/utilities/xephyr_session.sh"))
        self.assertEqual(
            start_cmd,
            [
                "bash",
                "scripts/utilities/xephyr_session.sh",
                "start",
                "--display",
                ":2",
                "--size",
                "1920x1080",
                "--browser",
                "chrome",
                "--url",
                "https://www.chess.com/play/online",
                "--no-glamor",
                "--mute",
            ],
        )
        stop_cmd = build_xephyr_cmd("stop", cfg, Path("scripts/utilities/xephyr_session.sh"))
        self.assertEqual(
            stop_cmd,
            ["bash", "scripts/utilities/xephyr_session.sh", "stop", "--display", ":2"],
        )
        open_cmd = build_xephyr_cmd(
            "open-url",
            cfg,
            Path("scripts/utilities/xephyr_session.sh"),
            url_override="https://lichess.org/tournament/abc12345",
        )
        self.assertIn("open-url", open_cmd)
        self.assertIn("https://lichess.org/tournament/abc12345", open_cmd)

    def test_build_play_cmd_full_and_validation(self) -> None:
        cfg = LauncherConfig(
            use_xephyr=True,
            xephyr_display=":2",
            calibration_profile="xephyr_chess_com",
            time_seconds=60,
            increment_seconds=0,
            games=5,
            arena=True,
            berserk=True,
            arena_auto_join=True,
            arena_join_at="21:00",
            arena_max_games=12,
            arena_tournament_url="https://lichess.org/tournament/abc12345",
            difficulty="4",
            quickness="2.25",
            mouse_quickness="3.5",
            target_rating="2700",
            opening_book_fast_path=True,
            reeval_order="human",
            midgame_breadth_bonus="1",
            prob_model="policy_m2_mixed.pt",
            human_search_mode="legacy",
            log_level="DEBUG",
            verbose=True,
        )
        cmd, env = build_play_cmd("venv/bin/python", cfg)
        self.assertEqual(env["DISPLAY"], ":2")
        self.assertIn("-a", cmd)
        self.assertIn("-b", cmd)
        self.assertIn("--auto-join", cmd)
        self.assertIn("--arena-url", cmd)
        self.assertIn("https://lichess.org/tournament/abc12345", cmd)
        self.assertIn("--join-at", cmd)
        self.assertIn("21:00", cmd)
        self.assertIn("--arena-max-games", cmd)
        self.assertIn("12", cmd)
        self.assertNotIn("--auto-start", cmd)
        self.assertIn("--calibration-profile", cmd)
        self.assertIn("xephyr_chess_com", cmd)
        self.assertIn("--opening-book-fast-path", cmd)
        self.assertIn("--target-rating", cmd)
        self.assertIn("2700", cmd)
        self.assertIn("--prob-model", cmd)
        self.assertEqual(cmd[cmd.index("--prob-model") + 1], "policy_m2_mixed.pt")
        self.assertIn("--human-search-mode", cmd)
        self.assertEqual(cmd[cmd.index("--human-search-mode") + 1], "legacy")

        casual_auto = LauncherConfig(
            arena=False, auto_start=True, rematch_probability=0.35
        )
        auto_cmd, _ = build_play_cmd("venv/bin/python", casual_auto)
        self.assertIn("--auto-start", auto_cmd)
        self.assertIn("--rematch-probability", auto_cmd)
        self.assertEqual(
            auto_cmd[auto_cmd.index("--rematch-probability") + 1], "0.35"
        )
        self.assertNotIn("--rematch-probability", cmd)  # arena mode skips rematch

        formatted = format_command(cmd, env)
        self.assertTrue(formatted.startswith("DISPLAY=:2 "))

        bad_cfg = LauncherConfig(difficulty="not-an-int")
        with self.assertRaises(ValueError):
            build_play_cmd("venv/bin/python", bad_cfg)

        rule_cfg = LauncherConfig(
            arena=True,
            rule_berserk=True,
            rule_berserk_rating_gap="250",
            rule_berserk_opp_factor="75",
        )
        rule_cmd, _ = build_play_cmd("venv/bin/python", rule_cfg)
        self.assertIn("--rule-berserk", rule_cmd)
        self.assertIn("--rule-berserk-gap", rule_cmd)
        self.assertEqual(rule_cmd[rule_cmd.index("--rule-berserk-gap") + 1], "250")
        self.assertIn("--rule-berserk-opp-factor", rule_cmd)
        self.assertEqual(rule_cmd[rule_cmd.index("--rule-berserk-opp-factor") + 1], "75")
        self.assertNotIn("-b", rule_cmd)

        both_cfg = LauncherConfig(arena=True, berserk=True, rule_berserk=True)
        with self.assertRaises(ValueError):
            build_play_cmd("venv/bin/python", both_cfg)

        bad_factor = LauncherConfig(
            arena=True, rule_berserk=True, rule_berserk_opp_factor="120"
        )
        with self.assertRaises(ValueError):
            build_play_cmd("venv/bin/python", bad_factor)

        bad_rematch = LauncherConfig(arena=False, rematch_probability=1.5)
        with self.assertRaises(ValueError):
            build_play_cmd("venv/bin/python", bad_rematch)

    def test_build_calibration_and_debug_cmds(self) -> None:
        cfg = LauncherConfig(
            use_xephyr=True,
            xephyr_display=":2",
            calib_profile="xephyr_chess_com",
            calib_site="chess_com",
            calib_interval="0.5",
            calib_fresh=True,
            offline_extract_all=True,
            offline_visualise=True,
            debug_interval="1.5",
            debug_offline=True,
        )
        live_cmd, live_env = build_live_calibrator_cmd("venv/bin/python", cfg)
        self.assertEqual(live_env["DISPLAY"], ":2")
        self.assertIn("auto_calibration.live_calibrator", live_cmd)
        self.assertIn("--fresh", live_cmd)

        off_cmd, off_env = build_offline_fitter_cmd("venv/bin/python", cfg)
        self.assertNotIn("DISPLAY", off_env)
        self.assertIn("--extract-all", off_cmd)
        self.assertIn("--visualise", off_cmd)

        rb_cmd, _ = build_readback_test_cmd("venv/bin/python", cfg)
        self.assertIn("auto_calibration.calibration_readback_test", rb_cmd)

        dbg_cmd, dbg_env = build_debug_cmd("venv/bin/python", cfg)
        self.assertNotIn("DISPLAY", dbg_env)
        self.assertIn("--debug", dbg_cmd)
        self.assertIn("--offline", dbg_cmd)


class TestManagedProcess(unittest.TestCase):
    def test_start_stream_and_exit(self) -> None:
        q: "queue.Queue[LogEvent]" = queue.Queue()
        mp = ManagedProcess(q)
        mp.start([sys.executable, "-c", "print('hello-gui')"], task_name="echo")

        events = []
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                ev = q.get(timeout=0.2)
                events.append(ev)
                if ev.kind == "exit":
                    break
            except queue.Empty:
                pass

        self.assertFalse(mp.is_running)
        self.assertTrue(any("hello-gui" in e.text for e in events))
        self.assertTrue(any(e.kind == "exit" and e.returncode == 0 for e in events))

    def test_graceful_stop_sends_sigint(self) -> None:
        q: "queue.Queue[LogEvent]" = queue.Queue()
        mp = ManagedProcess(q)
        script = (
            "import signal, sys, time\n"
            "def h(s, f):\n"
            "    print('got-sigint', flush=True)\n"
            "    sys.exit(0)\n"
            "signal.signal(signal.SIGINT, h)\n"
            "print('ready', flush=True)\n"
            "time.sleep(30)\n"
        )
        mp.start([sys.executable, "-u", "-c", script], task_name="sleeper")

        # Wait for ready
        deadline = time.monotonic() + 5.0
        ready = False
        while time.monotonic() < deadline:
            ev = q.get(timeout=2.0)
            if "ready" in ev.text:
                ready = True
                break
        self.assertTrue(ready)

        self.assertTrue(mp.stop(graceful_timeout=3.0))
        events = []
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                ev = q.get(timeout=0.2)
                events.append(ev)
                if ev.kind == "exit":
                    break
            except queue.Empty:
                pass

        self.assertFalse(mp.is_running)
        self.assertTrue(any("got-sigint" in e.text for e in events))


if __name__ == "__main__":
    unittest.main()
