"""Headless unit tests for cheat_detection.gui command builders."""

from __future__ import annotations

import unittest

from cheat_detection.gui import DiagnosticGUI


class _DummyVar:
    def __init__(self, value):
        self._v = value

    def get(self):
        return self._v

    def set(self, v):
        self._v = v


class TestGuiCommandBuilders(unittest.TestCase):
    def _make_stub_gui(self) -> DiagnosticGUI:
        gui = DiagnosticGUI.__new__(DiagnosticGUI)
        gui._baseline_map = {"bullet_1plus0_2500_2800.json": "/abs/b.json"}
        gui._disp_map = {"dispersion_2500_2800.json": "/abs/d.json"}
        gui._recent_map = {}
        # Simulation tab vars
        gui.s_games = _DummyVar("10")
        gui.s_tc = _DummyVar("60+0")
        gui.s_seed = _DummyVar("7")
        gui.s_workers = _DummyVar("2")
        gui.s_sides = _DummyVar("alternate")
        gui.s_out = _DummyVar("/tmp/sim.pgn")
        gui.s_full = _DummyVar(True)
        gui.s_seedpgn = _DummyVar("/tmp/corpus.pgn")
        gui.s_seedrmin = _DummyVar("2500")
        gui.s_seedrmax = _DummyVar("2800")
        gui.s_bplymin = _DummyVar("16")
        gui.s_bplymax = _DummyVar("30")
        gui.s_bot = {
            "a": {k: _DummyVar("") for k in ("name", "rating", "difficulty", "quickness", "mouse")},
            "b": {k: _DummyVar("") for k in ("name", "rating", "difficulty", "quickness", "mouse")},
        }
        # Session tab vars
        gui.se_last = _DummyVar("3")
        gui.se_ids = _DummyVar("2026-12-21_15-38-00")
        gui.se_commit = _DummyVar("0f71898")
        gui.se_site = _DummyVar("chess_com")
        gui.se_tc = _DummyVar("60+0")
        gui.se_ccuser = _DummyVar("myccbot")
        gui.se_since = _DummyVar("2026-12-21")
        gui.se_until = _DummyVar("")
        gui.se_workers = _DummyVar("4")
        gui.se_baseline = _DummyVar("b.json")
        gui.se_dispersion = _DummyVar("d.json")
        # Off-policy & suite vars
        gui.op_pgn = _DummyVar("c.pgn")
        gui.op_rmin = _DummyVar("2500")
        gui.op_rmax = _DummyVar("2800")
        gui.op_tc = _DummyVar("60+0")
        gui.op_units = _DummyVar("25")
        gui.op_workers = _DummyVar("4")
        gui.op_seed = _DummyVar("9")
        gui.op_from_jsonl = _DummyVar("")
        gui.op_baseline = _DummyVar("b.json")
        gui.op_dispersion = _DummyVar("d.json")
        gui.su_path = _DummyVar("suite.json")
        gui.su_draws = _DummyVar("12")
        gui.su_tc = _DummyVar("60+0")
        return gui

    def test_sim_cmd_includes_branch_rollout_and_full_flags(self):
        gui = self._make_stub_gui()
        argv, out = gui._sim_cmd()
        self.assertEqual(out, "/tmp/sim.pgn")
        self.assertIn("--simulate-full", argv)
        self.assertIn("--seed-pgn", argv)
        self.assertIn("/tmp/corpus.pgn", argv)
        self.assertIn("--branch-ply", argv)

    def test_session_cmd_includes_commit_site_and_chesscom_user(self):
        gui = self._make_stub_gui()
        argv, _out_json = gui._session_cmd()
        self.assertIn("session", argv)
        self.assertIn("--commit", argv)
        self.assertIn("0f71898", argv)
        self.assertIn("--site", argv)
        self.assertIn("chess_com", argv)
        self.assertIn("--chesscom-user", argv)
        self.assertIn("myccbot", argv)

    def test_replay_and_suite_cmds(self):
        gui = self._make_stub_gui()
        argv_r, _out_json = gui._replay_cmd()
        self.assertIn("replay", argv_r)
        self.assertIn("--max-units", argv_r)
        self.assertIn("25", argv_r)
        self.assertIn("--pgn", argv_r)

        gui.op_from_jsonl.set("/tmp/saved.jsonl")
        argv_r2, _ = gui._replay_cmd()
        self.assertIn("--from-jsonl", argv_r2)
        self.assertNotIn("--pgn", argv_r2)

        argv_s = gui._suite_cmd()
        self.assertIn("suite", argv_s)
        self.assertIn("--draws", argv_s)
        self.assertIn("12", argv_s)


if __name__ == "__main__":
    unittest.main()
