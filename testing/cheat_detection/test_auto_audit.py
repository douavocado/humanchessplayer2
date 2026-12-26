"""Tests for berserk PGN parsing, multi-factor context index, danger scoring, auto-auditor, and GUI integration."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import chess.pgn

from cheat_detection.auto_audit import (
    AutoAuditSettings,
    load_audit_store,
    save_audit_results,
)
from cheat_detection.context_index import (
    ContextBaselineIndex,
    IndexedUnit,
    build_index_from_units,
    classify_diff_bucket,
    classify_self_band,
    normalize_effective_tc,
)
from cheat_detection.danger_score import (
    RISK_FEATURES,
    GameAuditResult,
    compute_rolling_series,
    compute_window_risk,
    risk_tier,
    score_game_against_index,
)
from cheat_detection.features import (
    FEATURE_KEYS,
    compute_timing_sufficient_stats,
    sum_timing_stats,
    timing_effects_from_stats,
)
from cheat_detection.pgn_loader import parse_game
from common.game_history import GameRecord as HistoryRecord

_ARENA_BERSERK_PGN = """\
[Event "Rated Blitz tournament https://lichess.org/tournament/Test1234"]
[Site "https://lichess.org/abcd1234"]
[White "Berserker"]
[Black "FullClock"]
[Result "1-0"]
[WhiteElo "2420"]
[BlackElo "1810"]
[TimeControl "180+2"]

1. e4 { [%clk 0:01:30] } 1... e5 { [%clk 0:03:00] }
2. Nf3 { [%clk 0:01:28] } 2... Nc6 { [%clk 0:02:59] }
3. Bb5 { [%clk 0:01:25] } 3... a6 { [%clk 0:02:57] } 1-0
"""


def _synthetic_human_units(n_players: int = 16, games_per_player: int = 8) -> list[IndexedUnit]:
    """Generate a deterministic multi-context synthetic human population."""
    import random

    rng = random.Random(123)
    units: list[IndexedUnit] = []
    regimes = [
        ("180+0", "equal_clock", 2400, 2380, 35.0, 0.48, 2.8, 0.85, 0.14),
        ("90+0", "self_berserk", 2420, 1800, 28.0, 0.56, 1.6, 0.78, 0.10),
        ("60+0", "equal_clock", 2550, 2540, 42.0, 0.45, 1.3, 0.75, 0.12),
    ]
    for tc, bmode, selo, oelo, base_acpl, base_t1, base_emt, base_cv, base_lag in regimes:
        for pi in range(n_players):
            p_acpl = base_acpl + rng.gauss(0, 4.0)
            p_t1 = base_t1 + rng.gauss(0, 0.03)
            p_emt = base_emt + rng.gauss(0, 0.25)
            for _ in range(games_per_player):
                feats: dict[str, float | None] = {k: None for k in FEATURE_KEYS}
                feats["t1_rate"] = max(0.1, min(0.95, p_t1 + rng.gauss(0, 0.07)))
                feats["t2_rate"] = min(0.99, (feats["t1_rate"] or 0.5) + 0.18 + rng.gauss(0, 0.04))
                feats["t1_rate_ambiguous"] = max(0.05, (feats["t1_rate"] or 0.5) - 0.14 + rng.gauss(0, 0.06))
                feats["acpl"] = max(5.0, p_acpl + rng.gauss(0, 12.0))
                feats["mean_wc_loss"] = max(0.005, 0.038 + rng.gauss(0, 0.014))
                feats["blunder_rate"] = max(0.0, 0.055 + rng.gauss(0, 0.035))
                feats["acpl_timepressure"] = max(10.0, (feats["acpl"] or 35.0) * 1.4 + rng.gauss(0, 18.0))
                feats["blunder_rate_timepressure"] = max(0.0, 0.09 + rng.gauss(0, 0.05))
                feats["scramble_same_piece_rate"] = max(0.0, min(1.0, 0.28 + rng.gauss(0, 0.12)))
                feats["movetime_mean"] = max(0.3, p_emt + rng.gauss(0, 0.45))
                feats["movetime_cv"] = max(0.25, base_cv + rng.gauss(0, 0.16))
                feats["instant_move_rate"] = max(0.0, min(1.0, 0.35 + rng.gauss(0, 0.10)))
                feats["instant_in_sharp_rate"] = max(0.0, min(1.0, 0.12 + rng.gauss(0, 0.08)))
                feats["long_think_rate"] = max(0.0, min(1.0, 0.10 + rng.gauss(0, 0.05)))
                feats["corr_time_sharpness"] = max(-0.5, min(0.8, 0.18 + rng.gauss(0, 0.14)))
                feats["calm_mistake_time_excess"] = rng.gauss(0.05, 0.30)
                feats["partial_corr_time_wcloss"] = rng.gauss(0.06, 0.15)
                feats["emt_lag1_autocorr"] = rng.gauss(base_lag, 0.16)
                feats["opening_to_mid_emt_ratio"] = max(0.1, 0.45 + rng.gauss(0, 0.15))
                feats["opening_transition_excess"] = rng.gauss(0.12, 0.25)
                units.append(
                    IndexedUnit(
                        player=f"human_{tc}_{pi}",
                        elo=selo + rng.randint(-40, 40),
                        opp_elo=oelo + rng.randint(-40, 40),
                        n_moves=28,
                        effective_tc=tc,
                        berserk_mode=bmode,
                        features=feats,
                    )
                )
    return units


class TestBerserkParsing(unittest.TestCase):
    def test_detects_arena_berserk_halved_clock_and_zero_increment(self) -> None:
        game = chess.pgn.read_game(io.StringIO(_ARENA_BERSERK_PGN))
        assert game is not None
        rec = parse_game(game)
        assert rec is not None
        self.assertTrue(rec.white_berserk)
        self.assertFalse(rec.black_berserk)
        self.assertEqual(rec.white_initial_time, 90.0)
        self.assertEqual(rec.black_initial_time, 180.0)
        self.assertEqual(rec.white_increment, 0)
        self.assertEqual(rec.black_increment, 2)
        self.assertEqual(rec.effective_tc_str(chess.WHITE), "90+0")
        self.assertEqual(rec.effective_tc_str(chess.BLACK), "180+2")
        self.assertEqual(rec.berserk_mode(chess.WHITE), "self_berserk")
        self.assertEqual(rec.berserk_mode(chess.BLACK), "opp_berserk")
        # White move 1 is 0.0s (not 90s!), move 2 is 90 - 88 = 2.0s (no +2s inc)
        self.assertAlmostEqual(rec.moves[0].emt or 0.0, 0.0, places=3)
        self.assertAlmostEqual(rec.moves[2].emt or 0.0, 2.0, places=3)
        # Black move 2: 180 - 179 + 2 = 3.0s
        self.assertAlmostEqual(rec.moves[3].emt or 0.0, 3.0, places=3)


class TestContextIndexAndDangerScore(unittest.TestCase):
    def setUp(self) -> None:
        self.units = _synthetic_human_units()
        self.index = build_index_from_units(self.units)

    def test_risk_feature_keys_all_exist_in_feature_keys(self) -> None:
        missing = [k for k, *_ in RISK_FEATURES if k not in FEATURE_KEYS]
        self.assertEqual(missing, [])

    def test_context_buckets_and_hierarchical_fallback(self) -> None:
        self.assertEqual(classify_self_band(2400), "2300_2550")
        self.assertEqual(classify_diff_bucket(2420, 1800), "heavy_mismatch")
        self.assertEqual(classify_diff_bucket(2400, 2380), "peer")
        self.assertEqual(normalize_effective_tc(89.5, 0), "90+0")

        exact = self.index.resolve(
            effective_tc="90+0",
            berserk_mode="self_berserk",
            self_elo=2410,
            opp_elo=1790,
        )
        assert exact is not None
        self.assertEqual(exact.fallback_level, 0)
        self.assertIn("90+0|self_berserk|2300_2550|heavy_mismatch", exact.matched_key)

        # Unseen TC falls back cleanly to speed category
        fb = self.index.resolve(
            effective_tc="120+1",
            berserk_mode="equal_clock",
            self_elo=2400,
            opp_elo=2400,
        )
        assert fb is not None
        self.assertGreaterEqual(fb.fallback_level, 4)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "idx.json"
            self.index.save(p)
            reloaded = ContextBaselineIndex.load(p)
            self.assertEqual(len(reloaded.cells), len(self.index.cells))

    def test_human_like_low_vs_engine_like_high_and_directional_accuracy(self) -> None:
        exp = self.index.resolve(
            effective_tc="180+0", berserk_mode="equal_clock", self_elo=2400, opp_elo=2380
        )
        assert exp is not None
        # Average human game -> Low risk
        human_feats = {k: pr.mean for k, pr in exp.features.items()}
        h_res = score_game_against_index(
            index=self.index,
            game_id="g_human",
            features=human_feats,
            n_moves=30,
            effective_tc="180+0",
            berserk_mode="equal_clock",
            self_elo=2400,
            opp_elo=2380,
        )
        self.assertEqual(h_res.status, "ok")
        assert h_res.game_risk is not None
        self.assertLess(h_res.game_risk, 30.0)

        # Bad/blunderful human game (higher ACPL, lower T1) must NOT flag as engine-like!
        sloppy_feats = dict(human_feats)
        sloppy_feats["acpl"] = 95.0
        sloppy_feats["blunder_rate"] = 0.22
        sloppy_feats["t1_rate"] = 0.25
        sloppy_feats["t1_rate_ambiguous"] = 0.15
        s_res = score_game_against_index(
            index=self.index,
            game_id="g_sloppy",
            features=sloppy_feats,
            n_moves=30,
            effective_tc="180+0",
            berserk_mode="equal_clock",
            self_elo=2400,
            opp_elo=2380,
        )
        assert s_res.game_risk is not None
        self.assertLess(s_res.game_risk, 30.0)

        # Obvious engine game -> High risk
        bot_feats = dict(human_feats)
        bot_feats["t1_rate"] = 0.88
        bot_feats["t1_rate_ambiguous"] = 0.82
        bot_feats["acpl"] = 6.0
        bot_feats["acpl_timepressure"] = 8.0
        bot_feats["movetime_cv"] = 0.18
        bot_feats["instant_in_sharp_rate"] = 0.65
        bot_feats["emt_lag1_autocorr"] = -0.35
        b_res = score_game_against_index(
            index=self.index,
            game_id="g_bot",
            features=bot_feats,
            n_moves=30,
            effective_tc="180+0",
            berserk_mode="equal_clock",
            self_elo=2400,
            opp_elo=2380,
        )
        assert b_res.game_risk is not None
        self.assertGreaterEqual(b_res.game_risk, 75.0)

        # Short game (<10 moves) -> status="short", no score
        short_res = score_game_against_index(
            index=self.index,
            game_id="g_short",
            features=bot_feats,
            n_moves=6,
            effective_tc="180+0",
        )
        self.assertEqual(short_res.status, "short")
        self.assertIsNone(short_res.game_risk)

    def test_rolling_series_separates_pools_and_accumulates_systematic_bias(self) -> None:
        exp = self.index.resolve(
            effective_tc="90+0", berserk_mode="self_berserk", self_elo=2420, opp_elo=1800
        )
        assert exp is not None
        # Mild persistent ~1.5 sigma bias across multiple families over 10 games should escalate rolling danger
        biased_feats = {k: pr.mean for k, pr in exp.features.items()}
        biased_feats["t1_rate"] = (
            exp.features["t1_rate"].mean + 1.5 * exp.features["t1_rate"].within_std
        )
        biased_feats["t1_rate_ambiguous"] = (
            exp.features["t1_rate_ambiguous"].mean + 1.5 * exp.features["t1_rate_ambiguous"].within_std
        )
        biased_feats["acpl"] = (
            exp.features["acpl"].mean - 1.5 * exp.features["acpl"].within_std
        )
        biased_feats["partial_corr_time_wcloss"] = (
            exp.features["partial_corr_time_wcloss"].mean
            - 1.5 * exp.features["partial_corr_time_wcloss"].within_std
        )
        biased_feats["movetime_cv"] = (
            exp.features["movetime_cv"].mean - 1.5 * exp.features["movetime_cv"].within_std
        )
        biased_feats["emt_lag1_autocorr"] = (
            exp.features["emt_lag1_autocorr"].mean - 1.5 * exp.features["emt_lag1_autocorr"].within_std
        )

        audit_map: dict[str, GameAuditResult] = {}
        ordered = []
        for i in range(10):
            gid = f"blitz_{i}"
            audit_map[gid] = score_game_against_index(
                index=self.index,
                game_id=gid,
                features=biased_feats,
                n_moves=28,
                effective_tc="90+0",
                berserk_mode="self_berserk",
                self_elo=2420,
                opp_elo=1800,
                site="lichess",
                speed="blitz",
            )
            ordered.append((gid, ("lichess", "", "blitz")))

        # Separate bullet pool with 1 clean game should remain Low
        b_exp = self.index.resolve(effective_tc="60+0", berserk_mode="equal_clock", self_elo=2550, opp_elo=2540)
        assert b_exp is not None
        audit_map["bullet_0"] = score_game_against_index(
            index=self.index,
            game_id="bullet_0",
            features={k: pr.mean for k, pr in b_exp.features.items()},
            n_moves=30,
            effective_tc="60+0",
            site="lichess",
            speed="bullet",
        )
        ordered.append(("bullet_0", ("lichess", "", "bullet")))

        series = compute_rolling_series(ordered, audit_map, window=10)
        blitz_last = series["blitz_9"]
        bullet_last = series["bullet_0"]
        assert blitz_last.rolling_risk is not None
        assert bullet_last.rolling_risk is not None
        self.assertGreater(blitz_last.rolling_risk, 65.0)
        self.assertLess(bullet_last.rolling_risk, 25.0)
        self.assertEqual(risk_tier(bullet_last.rolling_risk), "Low")
        self.assertGreater(blitz_last.consistency_penalty, 0.0)

        # Single-window helper agrees
        direct = compute_window_risk([audit_map[f"blitz_{i}"] for i in range(10)], window_target=10)
        self.assertEqual(direct.rolling_risk, blitz_last.rolling_risk)

    def test_window_risk_pools_timing_sufficient_stats(self) -> None:
        import math

        from cheat_detection.features import MoveFeatures

        def game_moves(offset: int) -> list[MoveFeatures]:
            out: list[MoveFeatures] = []
            for i in range(24):
                k = i + offset
                m = MoveFeatures(
                    ply=10 + i,
                    phase="middlegame",
                    rank=1,
                    within_topk=True,
                    matched_top1=True,
                    matched_top2=True,
                    matched_top3=True,
                    cp_loss=0.0,
                    wc_loss=0.0,
                    ambiguity=2,
                    sharpness=0.1,
                    n_legal=20 + (k % 7),
                    is_blunder=False,
                    emt=0.6 + 0.25 * (1 + math.sin(k * 1.7)) + 0.03 * i,
                    clock_before=40.0 - 0.2 * i,
                    is_quiet=(k % 3 != 0),
                    recapture_available=(k % 5 == 0),
                    is_recapture=False,
                    policy_entropy_ratio=0.2 + 0.5 * (1 + math.sin(k * 2.1)) / 2,
                )
                out.append(m)
            return out

        from cheat_detection.config import AnalysisConfig

        cfg = AnalysisConfig(initial_time=60.0)
        s1 = compute_timing_sufficient_stats(game_moves(0), cfg)
        s2 = compute_timing_sufficient_stats(game_moves(31), cfg)
        prior = {"mean": 0.2, "within_std": 1.1, "between_std": 0.25}
        pooled_stats = [s1, s2] * 4
        expected_beta = timing_effects_from_stats(sum_timing_stats(pooled_stats))[
            "timing_beta_policy_entropy"
        ]
        assert expected_beta is not None
        n_games = len(pooled_stats)
        expected_z = (expected_beta - prior["mean"]) / prior["within_std"] / math.sqrt(
            (prior["between_std"] / prior["within_std"]) ** 2 + 1.0 / n_games
        )

        audits = [
            GameAuditResult(
                game_id=f"pooled_{i}",
                status="ok",
                n_moves=24,
                residuals={"t1_rate": 0.0, "timing_beta_policy_entropy": 0.0},
                bt_ratios={"t1_rate": 0.2, "timing_beta_policy_entropy": 0.2},
                timing_stats=s,
                timing_priors={"timing_beta_policy_entropy": dict(prior)},
            )
            for i, s in enumerate(pooled_stats)
        ]
        snap = compute_window_risk(audits, game_id="pooled_7", window_target=n_games)
        tell = next(t for t in snap.top_tells if t.feature == "timing_beta_policy_entropy")
        self.assertAlmostEqual(tell.z, round(expected_z, 2), places=2)
        self.assertIsNotNone(snap.family_scores.get("cognitive"))

    def test_site_conditioned_resolution_isolates_clock_precision(self) -> None:
        # Build a mixed index where chess_com has 0.1s-like instant_move_rate (~0.70)
        # while lichess has 1s-like instant_move_rate (~0.35).
        cc_units: list[IndexedUnit] = []
        for u in self.units:
            if u.effective_tc == "60+0":
                f = dict(u.features)
                f["instant_move_rate"] = 0.72
                f["movetime_cv"] = 0.95
                cc_units.append(
                    IndexedUnit(
                        player=f"cc_{u.player}",
                        elo=u.elo,
                        opp_elo=u.opp_elo,
                        n_moves=u.n_moves,
                        effective_tc=u.effective_tc,
                        berserk_mode=u.berserk_mode,
                        features=f,
                        site="chess_com",
                    )
                )
        mixed_idx = build_index_from_units(self.units + cc_units)
        li_exp = mixed_idx.resolve(effective_tc="60+0", self_elo=2550, opp_elo=2540, site="lichess")
        cc_exp = mixed_idx.resolve(effective_tc="60+0", self_elo=2550, opp_elo=2540, site="chess_com")
        assert li_exp is not None and cc_exp is not None
        self.assertFalse(li_exp.matched_key.startswith("site:"))
        self.assertTrue(cc_exp.matched_key.startswith("site:chess_com|"))
        self.assertLess(li_exp.features["instant_move_rate"].mean, 0.50)
        self.assertGreater(cc_exp.features["instant_move_rate"].mean, 0.65)

        # A bullet-only site baseline (chess_com / lichess_cs) must NOT shadow an
        # exact blitz cell in the base index via its level-7 `any` catch-all.
        blitz_exp = mixed_idx.resolve(effective_tc="180+0", self_elo=2420, opp_elo=2400, site="chess_com")
        assert blitz_exp is not None
        self.assertTrue(blitz_exp.matched_key.startswith("180+0|"))

        # baseline_site lets live Lichess 0.01s games score against site:lichess_cs
        # while keeping GameAuditResult.site == "lichess".
        res = score_game_against_index(
            index=mixed_idx,
            game_id="cs_game",
            features={k: pr.mean for k, pr in cc_exp.features.items()},
            n_moves=30,
            effective_tc="60+0",
            self_elo=2550,
            opp_elo=2540,
            site="lichess",
            baseline_site="chess_com",
            speed="bullet",
        )
        self.assertEqual(res.site, "lichess")
        self.assertTrue(res.matched_cell.startswith("site:chess_com|"))

    def test_lichess_ndjson_centiseconds_and_arena_berserk(self) -> None:
        import io

        import chess
        import chess.pgn

        from cheat_detection.auto_audit import pgn_has_subsec_clocks
        from cheat_detection.fetch_lichess import ndjson_game_to_pgn
        from cheat_detection.pgn_loader import parse_game

        # Arena 180+0 game where White berserked (90.03s starting clock)
        ndjson_obj = {
            "id": "T3cI4MUt",
            "rated": True,
            "variant": "standard",
            "speed": "blitz",
            "perf": "blitz",
            "arenaTour": {"id": "abc12345"},
            "clock": {"initial": 180, "increment": 0},
            "players": {
                "white": {"user": {"name": "WhitePlayer"}, "rating": 2329, "ratingDiff": 1},
                "black": {"user": {"name": "BlackPlayer"}, "rating": 1753, "ratingDiff": -1},
            },
            "winner": "white",
            "status": "mate",
            "moves": "Nf3 d5 g3 e6",
            "clocks": [9003, 18003, 8971, 17899],
        }
        pgn_txt = ndjson_game_to_pgn(ndjson_obj)
        self.assertTrue(pgn_has_subsec_clocks(pgn_txt))
        self.assertFalse(pgn_has_subsec_clocks('1. e4 { [%clk 0:01:00] } 1... e5 { [%clk 0:01:00] }'))
        self.assertIn('[WhiteBerserk "true"]', pgn_txt)
        self.assertNotIn('[BlackBerserk "true"]', pgn_txt)

        game = chess.pgn.read_game(io.StringIO(pgn_txt))
        assert game is not None
        parsed = parse_game(game)
        assert parsed is not None
        self.assertTrue(parsed.did_berserk(chess.WHITE))
        self.assertFalse(parsed.did_berserk(chess.BLACK))
        self.assertEqual(parsed.effective_initial_time(chess.WHITE), 90.0)
        self.assertEqual(parsed.effective_initial_time(chess.BLACK), 180.0)
        # Move 1 clock is 90.03s (Lichess NDJSON +0.03s quirk): must be emt=0.0, not 89.97s
        self.assertEqual(parsed.moves[0].emt, 0.0)
        self.assertAlmostEqual(parsed.moves[2].emt or 0.0, 0.32, places=2)

    def test_sparse_cell_inherits_positive_between_std_and_broader_parent(self) -> None:
        from cheat_detection.context_index import CellFeatureStats, ContextCell

        def _make_cell(key: str, n_u: int, n_p: int, mean: float, w_sd: float, b_sd: float) -> ContextCell:
            st = CellFeatureStats(
                n_units=n_u,
                n_players=n_p,
                mean=mean,
                within_std=w_sd,
                between_std=b_sd,
                q025=mean - 2 * w_sd,
                q50=mean,
                q975=mean + 2 * w_sd,
            )
            return ContextCell(
                key=key,
                n_units=n_u,
                n_players=n_p,
                features={"opening_to_mid_emt_ratio": st},
            )

        idx = ContextBaselineIndex(
            cells={
                # Narrow small cell with noisy ANOVA between_std == 0.0
                "90+0|self_berserk|2300_2550|favorite": _make_cell(
                    "90+0|self_berserk|2300_2550|favorite", 48, 15, 0.35, 0.15, 0.0
                ),
                # Almost identical sibling cell (should be skipped as shrinkage parent)
                "90+0|any|2300_2550|favorite": _make_cell(
                    "90+0|any|2300_2550|favorite", 49, 15, 0.35, 0.15, 0.0
                ),
                # Meaningfully broader cell (n >= 120) with still-zero between_std
                "90+0|self_berserk|2300_2550|any": _make_cell(
                    "90+0|self_berserk|2300_2550|any", 141, 20, 0.43, 0.30, 0.0
                ),
                # Well-populated population anchor with positive between_std (bt_ratio = 0.50)
                "any|any|any|any": _make_cell(
                    "any|any|any|any", 10000, 1000, 0.40, 0.30, 0.15
                ),
            }
        )
        exp = idx.resolve(
            effective_tc="90+0",
            berserk_mode="self_berserk",
            self_elo=2350,
            opp_elo=2120,
        )
        assert exp is not None
        om = exp.features["opening_to_mid_emt_ratio"]
        # Shrunk toward the broader n=141 parent rather than the nearly identical n=49 cell
        self.assertGreater(om.within_std, 0.20)
        # Inherited positive between_std ratio (~0.50) from the population anchor instead of 0.0
        self.assertAlmostEqual(om.between_std / om.within_std, 0.50, places=3)


class TestAutoAuditStoreAndGui(unittest.TestCase):
    def test_settings_and_audit_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "settings.json"
            st = AutoAuditSettings(enabled=False, rolling_window=15, dynamic_expand_tc=False)
            st.save(sp)
            loaded = AutoAuditSettings.load(sp)
            self.assertEqual(loaded, st)

            ap = Path(td) / "audit.json"
            r = GameAuditResult(
                game_id="abc123",
                status="ok",
                effective_tc="90+0",
                berserk_mode="self_berserk",
                game_risk=42.5,
                residuals={"acpl": -0.5},
                bt_ratios={"acpl": 0.25},
            )
            save_audit_results([r], ap)
            amap = load_audit_store(ap)
            self.assertIn("abc123", amap)
            self.assertAlmostEqual(amap["abc123"].game_risk or 0.0, 42.5)

    def test_controller_history_tab_and_cheat_detection_gui_live_tab(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        import gui.history_tab as ht
        from cheat_detection.gui import DiagnosticGUI

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            hist = tdp / "history.jsonl"
            astore = tdp / "cheat_audit.json"
            sfile = tdp / "settings.json"
            rec = HistoryRecord(
                game_id="g1",
                started_at=time.time() - 120,
                ended_at=time.time() - 60,
                site="lichess",
                side="white",
                time_control="180s",
                self_rating=2400,
                opp_rating=1800,
                result="win",
                bot_moves=25,
                self_berserk=True,
                url="https://lichess.org/AbCdEfGh",
            )
            hist.write_text(json.dumps(rec.to_dict()) + "\n", encoding="utf-8")
            save_audit_results(
                [
                    GameAuditResult(
                        game_id="g1",
                        status="ok",
                        site="lichess",
                        speed="blitz",
                        effective_tc="90+0",
                        berserk_mode="self_berserk",
                        self_elo=2400,
                        opp_elo=1800,
                        matched_cell="90+0|self_berserk|2300_2550|heavy_mismatch",
                        n_moves=25,
                        game_risk=34.0,
                        family_scores={"accuracy": 0.8, "pacing": 0.6},
                        residuals={"acpl": -0.4, "emt_cv": -0.3},
                        bt_ratios={"acpl": 0.25, "emt_cv": 0.3},
                    )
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
            self.assertEqual(tab.table.columnCount(), 15)
            self.assertIn("34 (Low)", tab.table.item(0, 12).text())
            self.assertIn("Low", tab.table.item(0, 13).text())

            # Toggling auto-audit and changing rolling window persists cleanly
            tab.chk_auto_audit.setChecked(False)
            tab.spn_risk_window.setValue(15)
            app.processEvents()
            saved_st = AutoAuditSettings.load(sfile)
            self.assertFalse(saved_st.enabled)
            self.assertEqual(saved_st.rolling_window, 15)
            self.assertEqual(tab.table.horizontalHeaderItem(13).text(), "Rolling (15g)")
            tab.close()

            # Cheat Detection GUI Live & History tab renders cleanly
            win = DiagnosticGUI(start_auto_audit=False)
            win.show()
            app.processEvents()
            self.assertEqual(win.nb.tabText(0), "Live && History")
            win.close()
            app.processEvents()


class NoPgnRetryPolicyTest(unittest.TestCase):

    def test_retry_backoff_grows_and_caps(self):
        from cheat_detection.auto_audit import (
            NO_PGN_RETRY_MAX_DELAY,
            no_pgn_retry_delay,
        )
        self.assertEqual(no_pgn_retry_delay(1), 20.0)
        self.assertEqual(no_pgn_retry_delay(2), 40.0)
        self.assertEqual(no_pgn_retry_delay(3), 80.0)
        self.assertEqual(no_pgn_retry_delay(99), NO_PGN_RETRY_MAX_DELAY)


if __name__ == "__main__":
    unittest.main()
