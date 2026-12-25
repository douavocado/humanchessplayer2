"""Unit tests for zero-latency live parameter updates (common/live_params.py)
and ManagedProcess.send_line (gui/process_manager.py).
"""
import json
import os
import queue
import sys
import time
import types
import unittest

from common import constants, search_constants, strength_profiles
from common.live_params import apply_live_params, start_stdin_listener
from common.logging import LogLevel
from gui.process_manager import LogEvent, ManagedProcess


class _DummyChannel:
    def __init__(self, min_level=LogLevel.INFO):
        self.min_level = min_level


class _DummyLogger:
    def __init__(self):
        self._client = _DummyChannel(LogLevel.INFO)
        self._engine = _DummyChannel(LogLevel.INFO)
        self.console_output = False
        self.messages = []

    def client_info(self, msg):
        self.messages.append(msg)


class _DummyProbModel:
    def __init__(self, name):
        self.name = name

    def describe(self):
        return self.name


class _DummyEngine:
    def __init__(self):
        self.playing_level = 3
        self.quickness = 2.5
        self.target_rating = None
        self.effective_rating = None
        self.reeval_order = "human"
        self.midgame_breadth_strength_bonus = 0
        self.opening_book_fast_path = False
        self.book_fast_move = "e2e4"
        self.prob_model = _DummyProbModel("legacy")
        self.prob_model_swaps = []
        self.human_search_mode = "myopic_tree"
        self.human_search_swaps = []

    def set_prob_model(self, spec):
        self.prob_model_swaps.append(spec)
        self.prob_model = _DummyProbModel(str(spec))
        return self.prob_model.describe()

    def set_human_search_mode(self, mode):
        self.human_search_swaps.append(mode)
        self.human_search_mode = str(mode)
        return self.human_search_mode


class TestApplyLiveParams(unittest.TestCase):
    def setUp(self):
        self._saved_constants = (
            constants.DIFFICULTY,
            constants.QUICKNESS,
            constants.MOUSE_QUICKNESS,
            constants.OPENING_BOOK_FAST_PATH,
        )
        self._saved_search = (
            search_constants.REEVAL_ORDER,
            search_constants.MIDGAME_BREADTH_STRENGTH_BONUS,
            search_constants.HUMAN_SEARCH_MODE,
        )
        self.defaults = {
            "difficulty": 3,
            "quickness": 2.5,
            "mouse_quickness": 4.0,
            "reeval_order": "human",
            "midgame_breadth_bonus": 0,
            "opening_book_fast_path": False,
            "human_search_mode": "myopic_tree",
        }
        self.engine = _DummyEngine()
        self.mp = types.SimpleNamespace(DIFFICULTY=3, QUICKNESS=2.5, MOUSE_QUICKNESS=4.0)
        self.logger = _DummyLogger()

    def tearDown(self):
        (
            constants.DIFFICULTY,
            constants.QUICKNESS,
            constants.MOUSE_QUICKNESS,
            constants.OPENING_BOOK_FAST_PATH,
        ) = self._saved_constants
        (
            search_constants.REEVAL_ORDER,
            search_constants.MIDGAME_BREADTH_STRENGTH_BONUS,
            search_constants.HUMAN_SEARCH_MODE,
        ) = self._saved_search

    def test_updates_all_engine_pacing_and_logging_fields(self):
        changes = apply_live_params(
            {
                "difficulty": 6,
                "quickness": 1.25,
                "mouse_quickness": 2.0,
                "target_rating": 2700,
                "reeval_order": "eval",
                "midgame_breadth_bonus": 2,
                "opening_book_fast_path": True,
                "log_level": "DEBUG",
                "verbose": True,
            },
            engine=self.engine,
            mp_module=self.mp,
            logger=self.logger,
            defaults=self.defaults,
        )
        self.assertEqual(self.engine.playing_level, 6)
        self.assertEqual(self.engine.quickness, 1.25)  # explicit quickness beats target_rating
        self.assertEqual(self.engine.target_rating, 2700)
        self.assertEqual(self.engine.effective_rating, strength_profiles.resolve(2700)["effective_rating"])
        self.assertEqual(self.mp.MOUSE_QUICKNESS, 2.0)
        self.assertEqual(self.engine.reeval_order, "eval")
        self.assertEqual(self.engine.midgame_breadth_strength_bonus, 2)
        self.assertTrue(self.engine.opening_book_fast_path)
        self.assertEqual(self.logger._client.min_level, LogLevel.DEBUG)
        self.assertEqual(self.logger._engine.min_level, LogLevel.DEBUG)
        self.assertTrue(self.logger.console_output)
        self.assertGreaterEqual(len(changes), 8)

        # Identical re-application produces no change spam
        self.assertEqual(
            apply_live_params(
                {
                    "difficulty": 6,
                    "quickness": 1.25,
                    "mouse_quickness": 2.0,
                    "target_rating": 2700,
                    "reeval_order": "eval",
                    "midgame_breadth_bonus": 2,
                    "opening_book_fast_path": True,
                    "log_level": "DEBUG",
                    "verbose": True,
                },
                engine=self.engine,
                mp_module=self.mp,
                logger=self.logger,
                defaults=self.defaults,
            ),
            [],
        )

    def test_precedence_and_revert_to_defaults_on_none(self):
        # Target rating sets quickness when explicit quickness is None
        apply_live_params(
            {"quickness": None, "target_rating": 2850},
            engine=self.engine,
            mp_module=self.mp,
            defaults=self.defaults,
        )
        expected_q = strength_profiles.resolve(2850)["quickness"]
        self.assertAlmostEqual(self.engine.quickness, expected_q)
        self.assertEqual(self.engine.target_rating, 2850)

        # Clearing both reverts to defaults
        apply_live_params(
            {"quickness": None, "target_rating": None, "difficulty": None, "mouse_quickness": None},
            engine=self.engine,
            mp_module=self.mp,
            defaults=self.defaults,
        )
        self.assertEqual(self.engine.quickness, 2.5)
        self.assertIsNone(self.engine.target_rating)
        self.assertIsNone(self.engine.effective_rating)
        self.assertEqual(self.engine.playing_level, 3)
        self.assertEqual(self.mp.MOUSE_QUICKNESS, 4.0)

    def test_disabling_opening_book_fast_path_clears_armed_move(self):
        self.engine.opening_book_fast_path = True
        self.engine.book_fast_move = "e2e4"
        apply_live_params({"opening_book_fast_path": False}, engine=self.engine, defaults=self.defaults)
        self.assertFalse(self.engine.opening_book_fast_path)
        self.assertIsNone(self.engine.book_fast_move)

    def test_live_sounds_toggle_mutes_and_unmutes_play_sound(self):
        from unittest.mock import patch
        from common import platform_compat
        prev = platform_compat.is_sounds_enabled()
        try:
            platform_compat.set_sounds_enabled(True)
            changes = apply_live_params({"sounds_enabled": False}, engine=self.engine, defaults=self.defaults)
            self.assertEqual(changes, ["sounds=off"])
            self.assertFalse(platform_compat.is_sounds_enabled())
            with patch.object(platform_compat.os, "system") as mock_sys:
                platform_compat.play_sound("assets/audio/new_game_found.mp3")
                mock_sys.assert_not_called()
            changes = apply_live_params({"sounds_enabled": True}, engine=self.engine, defaults=self.defaults)
            self.assertEqual(changes, ["sounds=on"])
            self.assertTrue(platform_compat.is_sounds_enabled())
        finally:
            platform_compat.set_sounds_enabled(prev)

    def test_invalid_values_rejected(self):
        for bad in (
            {"difficulty": 0},
            {"quickness": -1.0},
            {"mouse_quickness": 0},
            {"reeval_order": "bogus"},
            {"human_search_mode": "bogus"},
            {"log_level": "VERBOSE"},
        ):
            with self.assertRaises(ValueError):
                apply_live_params(bad, engine=self.engine, logger=self.logger, defaults=self.defaults)

    def test_prob_model_swaps_engine_model(self):
        saved = constants.PROB_MODEL
        try:
            changes = apply_live_params(
                {"prob_model": "policy_m2_mixed.pt"},
                engine=self.engine, mp_module=self.mp, logger=self.logger,
                defaults=self.defaults)
            self.assertEqual(self.engine.prob_model_swaps, ["policy_m2_mixed.pt"])
            self.assertEqual(self.engine.prob_model.describe(), "policy_m2_mixed.pt")
            self.assertIn("prob_model=policy_m2_mixed.pt", changes)
            self.assertEqual(constants.PROB_MODEL, "policy_m2_mixed.pt")
        finally:
            constants.PROB_MODEL = saved

    def test_prob_model_none_reverts_to_default(self):
        saved = constants.PROB_MODEL
        try:
            self.engine.set_prob_model("policy_m2_mixed.pt")
            defaults = dict(self.defaults, prob_model="legacy")
            changes = apply_live_params(
                {"prob_model": None}, engine=self.engine, mp_module=self.mp,
                logger=self.logger, defaults=defaults)
            self.assertEqual(self.engine.prob_model_swaps,
                             ["policy_m2_mixed.pt", "legacy"])
            self.assertIn("prob_model=legacy", changes)
        finally:
            constants.PROB_MODEL = saved

    def test_human_search_mode_swaps_and_reverts_on_none(self):
        changes = apply_live_params(
            {"human_search_mode": "legacy"},
            engine=self.engine,
            mp_module=self.mp,
            logger=self.logger,
            defaults=self.defaults,
        )
        self.assertEqual(self.engine.human_search_mode, "legacy")
        self.assertEqual(self.engine.human_search_swaps, ["legacy"])
        self.assertIn("human_search_mode=legacy", changes)
        self.assertEqual(search_constants.HUMAN_SEARCH_MODE, "legacy")

        # Identical re-application produces no duplicate change event
        self.assertEqual(
            apply_live_params(
                {"human_search_mode": "legacy"},
                engine=self.engine,
                defaults=self.defaults,
            ),
            [],
        )

        # None reverts to captured default ("myopic_tree")
        changes = apply_live_params(
            {"human_search_mode": None},
            engine=self.engine,
            defaults=self.defaults,
        )
        self.assertEqual(self.engine.human_search_mode, "myopic_tree")
        self.assertIn("human_search_mode=myopic_tree", changes)
        self.assertEqual(search_constants.HUMAN_SEARCH_MODE, "myopic_tree")


class TestStdinListenerAndManagedProcessPipe(unittest.TestCase):
    def test_stdin_listener_applies_pipe_messages_and_exits_on_eof(self):
        r_fd, w_fd = os.pipe()
        r_stream = os.fdopen(r_fd, "r", encoding="utf-8")
        w_stream = os.fdopen(w_fd, "w", encoding="utf-8")
        engine = _DummyEngine()
        mp = types.SimpleNamespace(DIFFICULTY=3, QUICKNESS=2.5, MOUSE_QUICKNESS=4.0)
        logger = _DummyLogger()
        defaults = {
            "difficulty": 3,
            "quickness": 2.5,
            "mouse_quickness": 4.0,
            "reeval_order": "human",
            "midgame_breadth_bonus": 0,
            "opening_book_fast_path": False,
        }
        try:
            t = start_stdin_listener(
                get_engine=lambda: engine,
                mp_module=mp,
                logger=logger,
                defaults=defaults,
                stream=r_stream,
            )
            # Send valid update, malformed line (must not crash), then second update
            w_stream.write(json.dumps({"type": "update_params", "params": {"difficulty": 7, "mouse_quickness": 1.5}}) + "\n")
            w_stream.write("{not valid json\n")
            w_stream.write(json.dumps({"type": "update_params", "params": {"reeval_order": "random"}}) + "\n")
            w_stream.flush()
            w_stream.close()
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(engine.playing_level, 7)
            self.assertEqual(mp.MOUSE_QUICKNESS, 1.5)
            self.assertEqual(engine.reeval_order, "random")
            self.assertEqual(len(logger.messages), 2)
        finally:
            r_stream.close()

    def test_managed_process_send_line_reaches_child_stdin(self):
        ev_q: "queue.Queue[LogEvent]" = queue.Queue()
        proc = ManagedProcess(ev_q)
        proc.start(
            cmd=[sys.executable, "-u", "-c", "import sys; print('GOT:' + sys.stdin.readline().strip(), flush=True)"],
            task_name="echo-test",
            stdin_pipe=True,
        )
        self.assertTrue(proc.send_line('{"type":"update_params","params":{"difficulty":5}}'))
        deadline = time.time() + 3.0
        seen = []
        while time.time() < deadline:
            try:
                ev = ev_q.get(timeout=0.1)
                seen.append(ev.text)
                if ev.kind == "exit":
                    break
            except queue.Empty:
                continue
        combined = "".join(seen)
        self.assertIn('GOT:{"type":"update_params","params":{"difficulty":5}}', combined)


if __name__ == "__main__":
    unittest.main()
