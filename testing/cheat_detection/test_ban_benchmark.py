import json
import tempfile
import unittest
from pathlib import Path

from cheat_detection.ban_benchmark import (
    _load_eval_exclusions,
    _load_label_audit,
    baseline_leakage_overlap,
    bootstrap_ci,
    compute_bullet_share,
    enrich_manifest_tc_stats,
    passes_same_tc_filter,
    rebuild_context_index_with_baseline,
    select_baseline_clean_accounts,
)
from cheat_detection.context_index import IndexedUnit, load_units_store


class BanBenchmarkTest(unittest.TestCase):
    def test_compute_bullet_share_by_site(self) -> None:
        self.assertAlmostEqual(
            compute_bullet_share(
                {"bullet": 600, "blitz": 200, "rapid": 100, "classical": 100, "puzzle": 9999},
                "lichess",
            ),
            0.6,
        )
        self.assertAlmostEqual(
            compute_bullet_share(
                {
                    "chess_bullet": 300,
                    "chess_blitz": 500,
                    "chess_rapid": 200,
                    "chess_daily": 0,
                    "chess_ultrabullet": 9999,
                },
                "chess_com",
            ),
            0.3,
        )
        self.assertIsNone(compute_bullet_share({}, "lichess"))
        self.assertIsNone(compute_bullet_share({"puzzle": 50}, "lichess"))

    def test_same_tc_filter(self) -> None:
        self.assertTrue(passes_same_tc_filter({"bullet_share": 0.75}))
        self.assertTrue(passes_same_tc_filter({"bullet_share": 0.5}))
        self.assertFalse(passes_same_tc_filter({"bullet_share": 0.49}))
        # Missing metadata is passed through (old manifests remain usable).
        self.assertTrue(passes_same_tc_filter({}))

    def test_select_baseline_excludes_eval_and_is_deterministic(self) -> None:
        candidates = [
            {"id": f"u{i}", "username": f"User{i}", "rating": 2200 + (i % 10) * 100}
            for i in range(80)
        ]
        eval_clean_ratings = [2200] * 10 + [2600] * 10 + [2900] * 5
        excluded = {"user0", "u1", "u2"}
        a = select_baseline_clean_accounts(
            candidates,
            excluded_usernames=excluded,
            eval_clean_ratings=eval_clean_ratings,
            n_clean=25,
            seed=7,
        )
        b = select_baseline_clean_accounts(
            candidates,
            excluded_usernames=excluded,
            eval_clean_ratings=eval_clean_ratings,
            n_clean=25,
            seed=7,
        )
        self.assertEqual(len(a), 25)
        self.assertEqual([x["id"] for x in a], [x["id"] for x in b])
        self.assertFalse({"user0", "u1", "u2"} & {x["username"].lower() for x in a})
        self.assertEqual(len({x["id"] for x in a}), 25)

    def test_baseline_leakage_overlap(self) -> None:
        units = [
            IndexedUnit(
                player="EvalClean",
                elo=2500,
                opp_elo=2500,
                n_moves=40,
                effective_tc="60+0",
                berserk_mode="equal_clock",
                features={},
                site="lichess_cs",
            ),
            IndexedUnit(
                player="FreshBaseline",
                elo=2500,
                opp_elo=2500,
                n_moves=40,
                effective_tc="60+0",
                berserk_mode="equal_clock",
                features={},
                site="lichess_cs",
            ),
        ]
        accounts = [
            {"username": "evalclean", "id": "evalclean"},
            {"username": "other", "id": "other"},
        ]
        overlap = baseline_leakage_overlap(accounts, units=units)
        self.assertEqual(overlap, ["evalclean"])

    def test_load_label_audit_lowercases_usernames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "label_audit.json"
            p.write_text(
                json.dumps({
                    "accounts": {
                        "SomeUser": {
                            "username": "SomeUser",
                            "status": "exclude_non_engine",
                            "reason": "sandbagging",
                        }
                    }
                })
            )
            audit = _load_label_audit(Path(td))
        self.assertIn("someuser", audit)
        self.assertEqual(audit["someuser"]["status"], "exclude_non_engine")
        self.assertEqual(_load_label_audit(Path("/tmp/does-not-exist-audit-dir")), {})

    def test_bootstrap_ci_deterministic_and_contains_point(self) -> None:
        labels = [1] * 10 + [0] * 10
        scores = [0.9] * 10 + [0.1] * 10
        a = bootstrap_ci(labels, scores, n_boot=100, seed=11)
        b = bootstrap_ci(labels, scores, n_boot=100, seed=11)
        self.assertEqual(a, b)
        for key in ("roc_auc", "pr_auc", "tpr_at_5pct_fpr", "tpr_at_1pct_fpr"):
            lo, hi = a[key]
            self.assertLessEqual(lo, hi)
        self.assertEqual(a["roc_auc"], [1.0, 1.0])

    def test_load_eval_exclusions_collects_all_labels_and_clean_ratings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "manifest.json"
            p.write_text(
                json.dumps(
                    {
                        "accounts": [
                            {"username": "BanOne", "id": "BanOne", "label": 1, "rating": 2600},
                            {"username": "CleanOne", "id": "cleanone", "label": 0, "rating": 2450},
                        ]
                    }
                )
            )
            excluded, clean_ratings = _load_eval_exclusions([p])
        self.assertIn("banone", excluded)
        self.assertIn("cleanone", excluded)
        self.assertEqual(clean_ratings, [2450])

    def test_enrich_manifest_tc_stats_uses_cached_perf_games_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "manifest.json"
            p.write_text(
                json.dumps(
                    {
                        "site": "lichess",
                        "accounts": [
                            {
                                "username": "CachedUser",
                                "id": "cacheduser",
                                "perf_games": {"bullet": 300, "blitz": 100, "rapid": 100},
                            }
                        ],
                    }
                )
            )
            enrich_manifest_tc_stats(p, workers=1)
            m = json.loads(p.read_text())
            acc = m["accounts"][0]
            self.assertAlmostEqual(acc["bullet_share"], 0.6)
            self.assertEqual(acc["perf_games"]["bullet"], 300)

    def test_rebuild_context_index_drops_eval_and_replaces_site(self) -> None:
        def unit(player: str, site: str) -> IndexedUnit:
            return IndexedUnit(
                player=player,
                elo=2500,
                opp_elo=2500,
                n_moves=40,
                effective_tc="60+0",
                berserk_mode="equal_clock",
                features={"t1_rate": 0.45},
                site=site,
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            units_store = root / "units.jsonl"
            old_units = [
                unit("EvalClean", "lichess_cs"),
                unit("EvalClean", "lichess"),
                unit("OldSite", "lichess_cs"),
                unit("KeepHuman", "lichess"),
            ]
            units_store.write_text(
                "".join(json.dumps(u.to_dict()) + "\n" for u in old_units)
            )
            base_file = root / "baseline_units.jsonl"
            base_units = [unit(f"Base{i}", "lichess_cs") for i in range(10)]
            base_file.write_text(
                "".join(json.dumps(u.to_dict()) + "\n" for u in base_units)
            )
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "accounts": [
                            {"username": "EvalClean", "id": "evalclean", "label": 0},
                        ]
                    }
                )
            )
            idx_path = root / "index.json"
            summary = rebuild_context_index_with_baseline(
                baseline_units_paths=[base_file],
                exclude_manifests=[manifest],
                out_index_path=idx_path,
                units_store_path=units_store,
                replace_sites=("lichess_cs",),
            )
            kept = load_units_store(units_store)
            names = {u.player for u in kept}
            self.assertNotIn("EvalClean", names)
            self.assertNotIn("OldSite", names)
            self.assertIn("KeepHuman", names)
            self.assertIn("Base0", names)
            self.assertEqual(summary["dropped_eval"], 2)
            self.assertEqual(summary["dropped_site"], 1)
            self.assertEqual(summary["added"], 10)
            self.assertTrue(idx_path.is_file())


if __name__ == "__main__":
    unittest.main()
