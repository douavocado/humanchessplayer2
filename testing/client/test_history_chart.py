"""Offline tests for the History tab's single-graph selectors and risk charts."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from cheat_detection.auto_audit import save_audit_results
from cheat_detection.danger_score import GameAuditResult
from common.game_history import GameRecord


class TestHistoryChartSelectors(unittest.TestCase):
    def test_ultrabullet_pool_and_risk_graph_selection(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication

            import gui.history_tab as ht
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"PySide6 unavailable: {exc}")

        app = QApplication.instance() or QApplication([])
        now = time.time()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            hist = tdp / "history.jsonl"
            astore = tdp / "cheat_audit.json"
            sfile = tdp / "settings.json"

            recs = [
                GameRecord(
                    game_id="u1", started_at=now - 500, ended_at=now - 485,
                    site="lichess", time_control="15s", self_rating=2100,
                    result="win", bot_moves=20,
                ),
                GameRecord(
                    game_id="u2", started_at=now - 400, ended_at=now - 385,
                    site="lichess", time_control="15s", self_rating=2115,
                    result="loss", bot_moves=18,
                ),
                GameRecord(
                    game_id="b1", started_at=now - 300, ended_at=now - 240,
                    site="lichess", time_control="60s", self_rating=2500,
                    result="win", bot_moves=24,
                ),
            ]
            hist.write_text(
                "".join(json.dumps(r.to_dict()) + "\n" for r in recs),
                encoding="utf-8",
            )
            save_audit_results(
                [
                    GameAuditResult(
                        game_id="u1", status="ok", site="lichess", speed="ultrabullet",
                        effective_tc="15+0", n_moves=20, game_risk=40.0,
                        residuals={"acpl": -0.6}, bt_ratios={"acpl": 0.25},
                    ),
                    GameAuditResult(
                        game_id="u2", status="ok", site="lichess", speed="ultrabullet",
                        effective_tc="15+0", n_moves=18, game_risk=52.0,
                        residuals={"acpl": -1.2}, bt_ratios={"acpl": 0.25},
                    ),
                    GameAuditResult(
                        game_id="b1", status="ok", site="lichess", speed="bullet",
                        effective_tc="60+0", n_moves=24, game_risk=20.0,
                        residuals={"acpl": -0.3}, bt_ratios={"acpl": 0.25},
                    ),
                ],
                astore,
            )

            tab = ht.HistoryTab(
                get_extra_profile_dirs=list,
                history_file=hist,
                audit_store=astore,
                audit_settings_path=sfile,
                start_auto_audit=False,
            )
            tab.show()
            app.processEvents()
            try:
                speed_items = [tab.cmb_speed.itemText(i) for i in range(tab.cmb_speed.count())]
                self.assertIn("UltraBullet", speed_items)

                tc_items = [tab.cmb_chart_tc.itemData(i) for i in range(tab.cmb_chart_tc.count())]
                self.assertIn("ultrabullet", tc_items)
                self.assertIn("bullet", tc_items)

                # UltraBullet must be selected as its own separate rating pool.
                idx = tab.cmb_chart_tc.findData("ultrabullet")
                tab.cmb_chart_tc.setCurrentIndex(idx)
                app.processEvents()
                self.assertEqual(tab.chart._stat.key, "rating")
                self.assertEqual([p.record.game_id for p in tab.chart._points], ["u1", "u2"])
                self.assertEqual([p.record.self_rating for p in tab.chart._points], [2100, 2115])

                # Risk graphs: single-game risk, rolling risk, and family breakdowns.
                for key in ("game_risk", "rolling_risk", "rolling_accuracy"):
                    self.assertGreaterEqual(tab.cmb_chart_stat.findData(key), 0)
                    tab.cmb_chart_stat.setCurrentIndex(tab.cmb_chart_stat.findData(key))
                    app.processEvents()
                    self.assertEqual(tab.chart._stat.key, key)
                    self.assertEqual(
                        [p.record.game_id for p in tab.chart._points],
                        ["u1", "u2"],
                    )

                tab.cmb_chart_stat.setCurrentIndex(tab.cmb_chart_stat.findData("game_risk"))
                tab.cmb_chart_tc.setCurrentIndex(tab.cmb_chart_tc.findData("bullet"))
                app.processEvents()
                self.assertEqual([p.record.game_id for p in tab.chart._points], ["b1"])
            finally:
                tab.close()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
