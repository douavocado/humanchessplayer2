from __future__ import annotations

import unittest

import chess
from cheat_detection.config import AnalysisConfig
from cheat_detection.danger_score import (
    RISK_FEATURE_FALLBACKS,
    RISK_FEATURES,
    score_single_game,
)
from cheat_detection.engine_analysis import Candidate, PositionEval
from cheat_detection.features import (
    FEATURE_KEYS,
    MoveFeatures,
    aggregate_features,
    extract_move_features,
)
from cheat_detection.offpolicy_replay import summarize_mate_conversion_rows
from cheat_detection.pgn_loader import MoveRecord
from cheat_detection.report import FEATURE_META, summarize_mate_conversion
from cheat_detection.context_index import ResolvedFeaturePrior, ResolvedExpectation
from cheat_detection.pipeline import Unit


def _move(
    ply: int,
    *,
    cp_loss: float = 0.0,
    best_cp: int = 0,
    played_cp: int = 0,
    best_is_mate: bool = False,
    played_is_mate: bool = False,
    walked_into_mate: bool = False,
    touches_mate: bool = False,
    phase: str = "middlegame",
) -> MoveFeatures:
    return MoveFeatures(
        ply=ply,
        phase=phase,
        rank=1,
        within_topk=True,
        matched_top1=True,
        matched_top2=True,
        matched_top3=True,
        cp_loss=cp_loss,
        wc_loss=0.0,
        ambiguity=1,
        sharpness=0.1,
        n_legal=20,
        is_blunder=False,
        emt=0.5,
        clock_before=7.0,
        best_cp=best_cp,
        best_is_mate=best_is_mate,
        played_is_mate=played_is_mate,
        walked_into_mate=walked_into_mate,
        touches_mate=touches_mate,
    )


class TestMateFeatures(unittest.TestCase):
    def test_all_new_feature_keys_have_metadata(self):
        for k in FEATURE_KEYS:
            self.assertIn(k, FEATURE_META, f"missing metadata for {k}")

    def test_mate_flags_in_extract_move_features(self):
        cfg = AnalysisConfig(depth=10, multipv=5, initial_time=15.0)
        fen = chess.STARTING_FEN
        rec = MoveRecord(
            ply=1, move_number=1, fen_before=fen, move_uci="e2e4", san="e4",
            mover=chess.WHITE, mover_name="w", emt=0.2, clock_before=7.0,
            clock_after=6.8,
        )
        pe = PositionEval([Candidate("e2e4", 400)])
        mf = extract_move_features(rec, pe, 400, cfg)
        assert mf is not None
        self.assertFalse(mf.best_is_mate)
        self.assertFalse(mf.played_is_mate)
        self.assertFalse(mf.walked_into_mate)
        self.assertFalse(mf.touches_mate)

        # Missed forced mate: best is mate, played is ordinary winning eval.
        pe_mate = PositionEval([Candidate("e2e4", 9998)])
        mf2 = extract_move_features(rec, pe_mate, 500, cfg)
        assert mf2 is not None
        self.assertTrue(mf2.best_is_mate)
        self.assertTrue(mf2.touches_mate)
        self.assertFalse(mf2.played_is_mate)
        self.assertFalse(mf2.walked_into_mate)

        # Walked into mate: best was not a forced mate loss, played allows one.
        pe_lost = PositionEval([Candidate("e2e4", -300)])
        mf3 = extract_move_features(rec, pe_lost, -9998, cfg)
        assert mf3 is not None
        self.assertTrue(mf3.walked_into_mate)
        self.assertTrue(mf3.touches_mate)
        self.assertFalse(mf3.best_is_mate)

    def test_nonmate_acpl_excludes_mate_tail_and_conversion_sample_floor(self):
        cfg = AnalysisConfig(min_mate_opportunities=2)
        moves = [
            _move(0, cp_loss=40.0, best_cp=100, played_cp=60),
            _move(1, cp_loss=60.0, best_cp=100, played_cp=40),
            _move(2, cp_loss=9000.0, best_cp=9998, played_cp=200,
                  best_is_mate=True, touches_mate=True),
            _move(3, cp_loss=9000.0, best_cp=9998, played_cp=200,
                  best_is_mate=True, touches_mate=True),
            _move(4, cp_loss=8000.0, best_cp=300, played_cp=-9998,
                  walked_into_mate=True, touches_mate=True),
        ]
        agg = aggregate_features(moves, cfg)
        # Raw ACPL is inflated by the mate scores; non-mate ACPL is ordinary play only.
        self.assertAlmostEqual(agg["acpl"], (40 + 60 + 9000 + 9000 + 8000) / 5)
        self.assertAlmostEqual(agg["acpl_nonmate"], 50.0)
        self.assertAlmostEqual(agg["mate_opportunities"], 2.0)
        self.assertAlmostEqual(agg["mate_converted"], 0.0)
        self.assertAlmostEqual(agg["walked_into_mate"], 1.0)
        self.assertAlmostEqual(agg["walked_into_mate_rate"], 0.2)
        self.assertAlmostEqual(agg["mate_conversion_rate"], 0.0)
        self.assertAlmostEqual(agg["mate_miss_rate"], 1.0)

        # Below the per-unit floor, conversion is None (not a noisy 0/1).
        cfg_floor = AnalysisConfig(min_mate_opportunities=3)
        agg2 = aggregate_features(moves, cfg_floor)
        self.assertIsNone(agg2["mate_conversion_rate"])
        self.assertIsNone(agg2["mate_miss_rate"])
        self.assertAlmostEqual(agg2["mate_opportunities"], 2.0)

    def test_report_mate_summary_falls_back_when_insufficient(self):
        cfg = AnalysisConfig(min_aggregate_mate_opportunities=5)
        u = Unit(
            player="bot", elo=2600, n_moves=40,
            features={
                "mate_opportunities": 1.0,
                "mate_converted": 0.0,
                "walked_into_mate": 1.0,
            },
        )
        summ = summarize_mate_conversion([u], cfg)
        self.assertEqual(summ["status"], "insufficient")
        self.assertIsNone(summ["conversion_rate"])
        self.assertEqual(summ["fallback"], "off_policy_replay")
        # Enough pooled chances -> scored.
        u2 = Unit(
            player="bot", elo=2600, n_moves=40,
            features={
                "mate_opportunities": 5.0,
                "mate_converted": 4.0,
                "walked_into_mate": 0.0,
            },
        )
        summ2 = summarize_mate_conversion([u, u2], cfg)
        self.assertEqual(summ2["status"], "ok")
        self.assertAlmostEqual(summ2["conversion_rate"], 4.0 / 6.0)

    def test_offpolicy_mate_summary(self):
        cfg = AnalysisConfig(min_aggregate_mate_opportunities=2)
        rows = [
            {"best_cp": 9998, "h_played_is_mate": True, "b_played_is_mate": False,
             "h_walked_into_mate": False, "b_walked_into_mate": False},
            {"best_cp": 9998, "h_played_is_mate": False, "b_played_is_mate": True,
             "h_walked_into_mate": False, "b_walked_into_mate": False},
            {"best_cp": 200, "h_played_is_mate": False, "b_played_is_mate": False,
             "h_walked_into_mate": False, "b_walked_into_mate": True},
        ]
        s = summarize_mate_conversion_rows(rows, cfg)
        self.assertEqual(s["status"], "ok")
        self.assertEqual(s["opportunities"], 2)
        self.assertEqual(s["human_converted"], 1)
        self.assertEqual(s["bot_converted"], 1)
        self.assertEqual(s["bot_walked_into_mate"], 1)
        self.assertAlmostEqual(s["bot_conversion_rate"], 0.5)
        self.assertAlmostEqual(s["human_conversion_rate"], 0.5)

    def test_danger_score_falls_back_to_raw_acpl_on_legacy_priors(self):
        priors = {
            "t1_rate": ResolvedFeaturePrior(0.5, 0.05, 0.01, 0.4, 0.5, 0.6, 100, 20),
            "mean_wc_loss": ResolvedFeaturePrior(0.05, 0.01, 0.002, 0.03, 0.05, 0.07, 100, 20),
            "blunder_rate": ResolvedFeaturePrior(0.1, 0.02, 0.004, 0.06, 0.1, 0.14, 100, 20),
            "acpl_middlegame": ResolvedFeaturePrior(80.0, 20.0, 4.0, 40, 80, 120, 100, 20),
            "acpl_when_behind": ResolvedFeaturePrior(100.0, 25.0, 5.0, 50, 100, 150, 100, 20),
            "acpl": ResolvedFeaturePrior(80.0, 20.0, 4.0, 40, 80, 120, 100, 20),
        }
        exp = ResolvedExpectation(
            matched_key="any|any|any|any",
            fallback_level=7,
            effective_tc="15+0",
            berserk_mode="equal_clock",
            self_band="2550_2800",
            diff_bucket="peer",
            n_units=100,
            n_players=20,
            features=priors,
        )
        features = {
            "t1_rate": 0.5, "mean_wc_loss": 0.05, "blunder_rate": 0.1,
            "acpl": 30.0, "acpl_middlegame": 30.0, "acpl_when_behind": 50.0,
        }
        res = score_single_game(
            game_id="g", features=features, n_moves=30, expectation=exp,
            site="lichess", speed="bullet",
        )
        self.assertEqual(res.status, "ok")
        # Fallback residuals are present under the new risk feature keys.
        self.assertIn("acpl_nonmate", res.residuals)
        self.assertAlmostEqual(res.residuals["acpl_nonmate"], -2.5)
        self.assertTrue(any(k in FEATURE_KEYS for k, *_ in RISK_FEATURES))
        for old in RISK_FEATURE_FALLBACKS.values():
            self.assertIn(old, FEATURE_KEYS)


if __name__ == "__main__":
    unittest.main()
