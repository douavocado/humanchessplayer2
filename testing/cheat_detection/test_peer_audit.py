"""Unit tests for cheat_detection.peer_audit and the GUI Peers & Robustness tab."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from cheat_detection.features import FEATURE_KEYS
from cheat_detection.peer_audit import (
    _fit_dispersion_from_summaries,
    _summarize_account_units,
    format_peer_audit_markdown,
    score_summary_against_dispersion,
    select_peers,
)
from cheat_detection.pipeline import Unit


def _make_fake_units(player: str, n_games: int, elo: int, offset: float) -> list[Unit]:
    units: list[Unit] = []
    for gi in range(n_games):
        jitter = ((gi % 5) - 2) * 0.015
        feats = {k: 0.35 + offset + jitter for k in FEATURE_KEYS}
        units.append(Unit(player=player, elo=elo, n_moves=35, features=feats))
    return units


class TestPeerAudit(unittest.TestCase):
    def test_lopo_scoring_and_peer_selection_and_markdown(self):
        summaries = [
            _summarize_account_units(f"Human{i}", _make_fake_units(f"Human{i}", 15, 2600 + i * 5, (i - 5) * 0.02))
            for i in range(11)
        ]
        disp = _fit_dispersion_from_summaries(summaries, min_games=12)
        self.assertIn("t1_rate", disp)
        self.assertGreater(disp["t1_rate"]["between_std"], 0.01)

        scored_corpus = [
            score_summary_against_dispersion(
                a, _fit_dispersion_from_summaries(summaries, exclude_player=a["player"], min_games=12)
            )
            for a in summaries
        ]
        bot_sum = _summarize_account_units("TestBot", _make_fake_units("TestBot", 20, 2650, 0.30), source="target")
        target = score_summary_against_dispersion(bot_sum, disp)
        self.assertGreater(target["n_outliers"], 0)

        audit = {
            "corpus_pgn": "dummy.pgn",
            "tc": "60+0",
            "initial_time": 60.0,
            "rating_band": [2500, 2800],
            "min_games": 12,
            "n_qualifying_accounts": len(scored_corpus),
            "human_account_summary": {
                "outliers_median": 0.0,
                "outliers_mean": 0.5,
                "outliers_p90": 2.0,
                "outliers_p95": 3.0,
                "mean_abs_pz_median": 0.75,
                "max_abs_pz_median": 1.6,
                "max_abs_pz_p95": 2.4,
            },
            "target": target,
            "lopo_features": [
                {
                    "key": k,
                    "label": k,
                    "n_accounts": len(scored_corpus),
                    "pop_mean": disp[k]["pop_mean"],
                    "between_std": disp[k]["between_std"],
                    "raw_std_of_means": disp[k]["raw_std_of_means"],
                    "bt_to_raw": disp[k]["between_std"] / disp[k]["raw_std_of_means"],
                    "band_2p5": disp[k]["band_2p5"],
                    "band_97p5": disp[k]["band_97p5"],
                    "fpr_2sigma_pct": 5.0,
                    "fpr_3sigma_pct": 0.0,
                    "human_account_means": [a["features"][k]["mean"] for a in scored_corpus],
                    "target_value": target["features"][k]["mean"],
                    "target_pz": target["player_z"][k],
                    "target_outlier": k in target["outliers"],
                    "target_human_pct": 100.0,
                }
                for k in FEATURE_KEYS
            ],
            "corpus_accounts": scored_corpus,
            "extra_peers": [],
        }

        peers = select_peers(audit, random_peers=3, peer_users=["Human2"], seed=99)
        self.assertEqual(len(peers), 4)
        self.assertEqual(peers[0]["player"], "Human2")
        self.assertEqual(peers[0]["peer_role"], "specified")
        audit["selected_peers"] = peers

        md = format_peer_audit_markdown(audit)
        self.assertIn("TestBot", md)
        self.assertIn("Human2", md)
        self.assertIn("LOPO FPR", md)

        # Headless Qt GUI rendering & instant resampling check
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from cheat_detection.gui import DiagnosticGUI

        app = QApplication.instance() or QApplication([])
        win = DiagnosticGUI()
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
                json.dump(audit, tmp)
                tmp_path = tmp.name
            try:
                win._load_peer_audit_json(tmp_path)
                self.assertEqual(win.peer_tree.rowCount(), len(FEATURE_KEYS))
                # Drilldown on first feature
                win._draw_peer_drilldown("t1_rate")
                # Switch to LOPO Robustness view
                win.pr_view_mode.set("Metric Robustness (LOPO FPR)")
                win._render_peer_audit()
                self.assertEqual(win.peer_tree.columnCount(), 7)
                # Instant resample
                old_seed = win.pr_seed.get()
                win._on_peers_resample()
                self.assertNotEqual(win.pr_seed.get(), old_seed)
                # Command builder check
                win.pr_corpus.set("cheat_detection/corpora/blitz_3plus0_2300_plus.pgn")
                win.pr_users.set("friomarmol, Noxalt")
                argv, _ = win._peers_cmd()
                self.assertIn("peers", argv)
                self.assertIn("--peer-users", argv)
                self.assertIn("friomarmol", argv)
                self.assertIn("Noxalt", argv)
            finally:
                os.unlink(tmp_path)
        finally:
            win.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
