from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cheat_detection import danger_score
from cheat_detection.benchmark_rebuild import (
    CorpusSource,
    discover_baseline_sources,
    load_source_spec,
    reextract_context_units,
)
from cheat_detection.context_index import IndexedUnit, load_units_store
from cheat_detection.risk_fit import fit_risk_from_cohorts, save_risk_config


def _unit(player: str, site: str, tc: str = "15+0", *, nonmate=50.0) -> IndexedUnit:
    feats = {k: None for k in __import__("cheat_detection.features", fromlist=["FEATURE_KEYS"]).FEATURE_KEYS}
    feats["acpl"] = 95.0
    feats["acpl_nonmate"] = nonmate
    return IndexedUnit(
        player=player, elo=2500, opp_elo=2500, n_moves=40,
        effective_tc=tc, berserk_mode="equal_clock",
        features=feats, site=site,
    )


class TestBenchmarkRebuild(unittest.TestCase):
    def test_discover_baseline_sources_and_spec(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            l15 = root / "lichess_15plus0"
            l15.mkdir()
            (l15 / "raw_cs.pgn").write_text("[Event \"x\"]\n\n1. e4 *\n")
            (l15 / "raw_1s.pgn").write_text("[Event \"x\"]\n\n1. e4 *\n")
            cc = root / "chess_com_180plus0"
            (cc / "pgns").mkdir(parents=True)
            p1 = cc / "pgns" / "a.pgn"
            p1.write_text("[Event \"x\"]\n\n1. e4 *\n")
            (cc / "manifest.json").write_text(json.dumps({
                "site": "chess_com", "baseline_site": "chess_com",
                "min_rating": 1700, "accounts": [{"pgn_path": str(p1)}],
            }))
            sources = discover_baseline_sources(root)
            by_name = {s.name: s for s in sources}
            self.assertIn("lichess_15plus0_cs", by_name)
            self.assertIn("lichess_15plus0_1s", by_name)
            self.assertEqual(by_name["lichess_15plus0_cs"].site, "lichess_cs")
            self.assertEqual(by_name["lichess_15plus0_1s"].site, "lichess")
            self.assertEqual(by_name["chess_com_180plus0"].site, "chess_com")
            self.assertEqual(by_name["chess_com_180plus0"].min_elo, 1700)

            spec = root / "spec.json"
            spec.write_text(json.dumps({"sources": [
                {"name": "custom", "site": "lichess_cs", "pgns": [str(l15 / "raw_cs.pgn")]},
            ]}))
            loaded = load_source_spec(spec)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].site, "lichess_cs")
            self.assertEqual(loaded[0].pgns[0].resolve(), (l15 / "raw_cs.pgn").resolve())

    def test_reextract_replaces_only_covered_site_tc_and_backs_up(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = root / "context_units.jsonl"
            index = root / "context_index.json"
            old = [
                _unit(f"oldcs{i}", "lichess_cs", "15+0", nonmate=None) for i in range(10)
            ] + [
                _unit(f"keep{i}", "lichess", "60+0", nonmate=None) for i in range(10)
            ]
            store.write_text("".join(json.dumps(u.to_dict()) + "\n" for u in old))
            index.write_text("{}")
            p = root / "raw_cs.pgn"
            p.write_text("x")
            src = CorpusSource(name="t", site="lichess_cs", pgns=[p])
            new_units = [_unit(f"newcs{i}", "lichess_cs", "15+0") for i in range(12)]
            with mock.patch(
                "cheat_detection.benchmark_rebuild.extract_indexed_units_from_pgn",
                return_value=new_units,
            ):
                summary = reextract_context_units(
                    [src], units_store=store, index_path=index, backup=True,
                )
            units = load_units_store(store)
            names = {u.player for u in units}
            self.assertNotIn("oldcs0", names)
            self.assertIn("keep0", names)
            self.assertIn("newcs0", names)
            self.assertEqual(summary["old_units_dropped"], 10)
            self.assertEqual(summary["new_units"], 12)
            self.assertEqual(summary["total_units"], 22)
            self.assertTrue(Path(summary["backups"]["units"]).is_file())
            self.assertTrue(index.is_file() and index.read_text().startswith("{"))
            self.assertIn("lichess|60+0", summary["missing_nonmate_by_site_tc"])


def _synthetic_cohort(root: Path) -> Path:
    rd = root / "cohort"
    rd.mkdir(parents=True)
    accounts = []
    feature_defs = list(danger_score.DEFAULT_RISK_FEATURES)
    for i in range(20):
        label = 1 if i < 10 else 0
        audits = []
        for g in range(12):
            residuals = {}
            for fk, fam, direction, weight, labeltxt in feature_defs:
                if label:
                    residuals[fk] = direction * (2.5 + 0.1 * ((i + g) % 3))
                else:
                    residuals[fk] = direction * (-0.2 + 0.05 * ((i + g) % 4))
            audits.append({
                "game_id": f"{i}_{g}",
                "status": "ok",
                "n_moves": 30,
                "residuals": residuals,
                "bt_ratios": {fk: 0.22 for fk, *_ in feature_defs},
                "features": {},
                "timing_stats": {},
                "timing_priors": {},
            })
        accounts.append({
            "id": f"acc{i}",
            "username": f"user{i}",
            "label": label,
            "bullet_share": 1.0,
            "audits": audits,
        })
    (rd / "scored_accounts.json").write_text(json.dumps({
        "site": "lichess", "tc": "15+0", "accounts": accounts,
    }))
    return rd


class TestRiskFit(unittest.TestCase):
    def tearDown(self):
        danger_score.reset_risk_config()

    def test_fit_writes_config_and_config_roundtrip_applies_in_place(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rd = _synthetic_cohort(root)
            danger_score.reset_risk_config()
            report = fit_risk_from_cohorts([rd], window=12, min_games=10, l2=0.3)
            fit = report["fit"]
            self.assertEqual(fit["fitted_on"]["n_banned"], 10)
            self.assertEqual(fit["fitted_on"]["n_clean"], 10)
            self.assertEqual(len(fit["risk_features"]), len(danger_score.DEFAULT_RISK_FEATURES))
            self.assertIn("rolling", fit["calibration"])
            self.assertIn("game", fit["calibration"])
            self.assertGreater(report["metrics_after_in_sample"]["roc_auc"], 0.8)

            cfg_path = save_risk_config(fit, root / "risk_calibration.json")
            loaded = danger_score.load_risk_config(cfg_path)
            assert loaded is not None
            feats_ref = danger_score.RISK_FEATURES
            reference = danger_score.DEFAULT_FAMILY_WEIGHTS.copy()
            danger_score.apply_risk_config(loaded)
            self.assertIs(danger_score.RISK_FEATURES, feats_ref)  # mutated in place
            self.assertAlmostEqual(
                danger_score.ROLLING_CALIBRATION["midpoint"],
                fit["calibration"]["rolling"]["midpoint"],
            )
            danger_score.reset_risk_config()
            self.assertEqual(danger_score.FAMILY_WEIGHTS, reference)


if __name__ == "__main__":
    unittest.main()
