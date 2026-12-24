"""Unit tests for the conditioned cognitive & sequential timing features."""
from __future__ import annotations

import io
import unittest

import chess
import chess.pgn

from cheat_detection.config import AnalysisConfig
from cheat_detection.engine_analysis import Candidate, PositionEval
from cheat_detection.features import (
    FEATURE_KEYS,
    MoveFeatures,
    aggregate_features,
    compute_timing_sufficient_stats,
    extract_move_features,
    sum_timing_stats,
    timing_effects_from_stats,
)
from cheat_detection.offpolicy_replay import ReplayMove, _infer_prev_squares
from cheat_detection.pgn_loader import parse_game
from cheat_detection.pipeline import units_for_game
from cheat_detection.report import FEATURE_META


def _mk_move(
    ply: int,
    *,
    phase: str = "middlegame",
    emt: float = 1.0,
    clock_before: float = 40.0,
    wc_loss: float = 0.0,
    sharpness: float = 0.10,
    ambiguity: int = 2,
    recapture_available: bool = False,
    same_piece_as_prev: bool | None = False,
) -> MoveFeatures:
    return MoveFeatures(
        ply=ply,
        phase=phase,
        rank=1 if wc_loss == 0 else 2,
        within_topk=True,
        matched_top1=(wc_loss == 0),
        matched_top2=True,
        matched_top3=True,
        cp_loss=wc_loss * 300.0,
        wc_loss=wc_loss,
        ambiguity=ambiguity,
        sharpness=sharpness,
        n_legal=25,
        is_blunder=(wc_loss >= 0.15),
        emt=emt,
        clock_before=clock_before,
        recapture_available=recapture_available,
        same_piece_as_prev=same_piece_as_prev,
    )


class FakeAnalyzer:
    def analyse(self, fen: str) -> PositionEval:
        board = chess.Board(fen)
        moves = list(board.legal_moves)
        if not moves:
            return PositionEval([])
        cands = [Candidate(m.uci(), 30 - 15 * i) for i, m in enumerate(moves[:5])]
        return PositionEval(cands)

    def eval_after_move(self, fen: str, move_uci: str) -> int:
        pe = self.analyse(fen)
        cp = pe.cp_for(move_uci)
        return cp if cp is not None else -30

    def flush(self) -> None:
        pass


class TestCognitiveFeatures(unittest.TestCase):
    def test_all_feature_keys_have_report_metadata(self):
        for k in FEATURE_KEYS:
            self.assertIn(k, FEATURE_META, f"missing FEATURE_META entry for {k}")
            label, desc = FEATURE_META[k]
            self.assertTrue(label)
            self.assertTrue(desc)

    def test_calm_mistake_excess_and_transition_and_autocorr(self):
        cfg = AnalysisConfig(initial_time=60.0)
        moves: list[MoveFeatures] = []
        # Opening plies (White: 0, 2, ..., 14): fast 0.5s moves
        for ply in range(0, 16, 2):
            moves.append(_mk_move(ply, phase="opening", emt=0.5, wc_loss=0.01, sharpness=0.08))
        # Post-boundary middlegame plies (16..40): sustained slow block then fast block
        for i, ply in enumerate(range(16, 44, 2)):
            slow_regime = i < 7
            is_err = i in (2, 5)
            emt = 3.0 if is_err else (2.0 if slow_regime else 0.8)
            wcl = 0.12 if is_err else 0.005
            moves.append(
                _mk_move(
                    ply,
                    phase="middlegame",
                    emt=emt,
                    wc_loss=wcl,
                    sharpness=0.10,
                    ambiguity=1 + (i % 2),
                    recapture_available=(i % 4 == 0),
                )
            )
        # Scramble tail (<10s clock): 3 of 4 moves continue with same piece
        for j, ply in enumerate((44, 46, 48, 50)):
            moves.append(
                _mk_move(
                    ply,
                    phase="endgame",
                    emt=0.4,
                    clock_before=6.0 - j,
                    wc_loss=0.02,
                    same_piece_as_prev=(j != 2),
                )
            )

        agg = aggregate_features(moves, cfg)
        self.assertIsNotNone(agg["calm_mistake_time_excess"])
        self.assertGreater(agg["calm_mistake_time_excess"], 0.5)
        self.assertIsNotNone(agg["partial_corr_time_wcloss"])
        self.assertGreater(agg["partial_corr_time_wcloss"], 0.2)
        self.assertIsNotNone(agg["emt_lag1_autocorr"])
        self.assertGreater(agg["emt_lag1_autocorr"], 0.2)
        self.assertIsNotNone(agg["opening_to_mid_emt_ratio"])
        self.assertLess(agg["opening_to_mid_emt_ratio"], 0.6)
        self.assertIsNotNone(agg["opening_transition_excess"])
        self.assertGreater(agg["opening_transition_excess"], 0.5)
        self.assertAlmostEqual(agg["scramble_same_piece_rate"], 0.75)

    def _pooled_timing_moves(self, n: int, offset: int) -> list[MoveFeatures]:
        import math

        moves: list[MoveFeatures] = []
        for i in range(n):
            k = i + offset
            m = _mk_move(
                10 + i,
                phase="middlegame",
                emt=0.6 + 0.3 * (1 + math.sin(k * 1.7)) + 0.04 * i,
                clock_before=40.0 - 0.2 * i,
                sharpness=0.05 + 0.15 * (1 + math.cos(k * 0.9)) / 2,
                ambiguity=1 + (k % 5),
                recapture_available=(k % 7 == 0),
            )
            m.policy_entropy_ratio = 0.2 + 0.55 * (1 + math.sin(k * 2.3 + 1.0)) / 2
            m.n_legal = 12 + (k * 3) % 17
            moves.append(m)
        return moves

    def test_timing_sufficient_stats_match_direct_regression_and_pool(self):
        cfg = AnalysisConfig(initial_time=60.0)
        game_a = self._pooled_timing_moves(24, 0)
        game_b = self._pooled_timing_moves(22, 37)

        agg_a = aggregate_features(game_a, cfg)
        stats_a = compute_timing_sufficient_stats(game_a, cfg)
        effects_a = timing_effects_from_stats(stats_a)
        for key in (
            "timing_beta_policy_entropy",
            "timing_partial_policy_entropy",
            "timing_dr2_policy_entropy",
            "timing_beta_complexity",
            "timing_partial_complexity",
            "timing_hard_minus_easy",
        ):
            self.assertIsNotNone(agg_a[key], key)
            self.assertIsNotNone(effects_a[key], key)
            self.assertAlmostEqual(agg_a[key], effects_a[key], places=6, msg=key)

        stats_b = compute_timing_sufficient_stats(game_b, cfg)
        pooled = timing_effects_from_stats(sum_timing_stats([stats_a, stats_b]))
        direct_ab = timing_effects_from_stats(
            compute_timing_sufficient_stats(game_a + game_b, cfg)
        )
        # Policy-entropy observations are not rescaled per game, so summing the
        # per-game sufficient statistics must equal one regression on both games.
        for key in (
            "timing_beta_policy_entropy",
            "timing_partial_policy_entropy",
            "timing_dr2_policy_entropy",
        ):
            self.assertIsNotNone(pooled[key], key)
            self.assertAlmostEqual(pooled[key], direct_ab[key], places=6, msg=key)

    def test_extract_move_features_recapture_and_same_piece(self):
        cfg = AnalysisConfig(initial_time=60.0)
        pgn = (
            '[White "A"]\n[Black "B"]\n[TimeControl "60+0"]\n\n'
            "1. e4 {[%clk 0:01:00]} d5 {[%clk 0:01:00]} "
            "2. exd5 {[%clk 0:00:59]} Qxd5 {[%clk 0:00:59]} "
            "3. Nc3 {[%clk 0:00:58]} Qe5+ {[%clk 0:00:58]} *"
        )
        rec = parse_game(chess.pgn.read_game(io.StringIO(pgn)))
        self.assertIsNotNone(rec)
        analyzer = FakeAnalyzer()

        # White's 2. exd5 (ply 2) has recapture_available=False (1...d5 wasn't a capture, wait:
        # 2. exd5 captures on d5 which WAS Black's destination square d5 -> recapture/capture on prev dest!)
        m_w2 = rec.moves[2]
        pe_w2 = analyzer.analyse(m_w2.fen_before)
        mf_w2 = extract_move_features(
            m_w2,
            pe_w2,
            analyzer.eval_after_move(m_w2.fen_before, m_w2.move_uci),
            cfg,
            prev_opp_to_sq=chess.D5,
            prev_own_to_sq=chess.E4,
        )
        self.assertTrue(mf_w2.recapture_available)
        self.assertTrue(mf_w2.same_piece_as_prev)  # pawn moved e2->e4, then e4->d5!

        # Black's 3...Qe5+ (ply 5) continues moving Queen from d5 (after 2...Qxd5)
        units = units_for_game(rec, analyzer, cfg, min_moves=1)
        self.assertEqual(len(units), 2)

    def test_offpolicy_infer_prev_squares(self):
        b = chess.Board()
        rm0 = ReplayMove(
            ply=0, move_number=1, fen_before=b.fen(), mover=chess.WHITE,
            human_uci="e2e4", human_san="e4", human_emt=0.5, clock_before=60.0,
            bot_uci="e2e4", bot_emt=0.5, bot_kind="engine",
        )
        b.push_uci("e2e4")
        rm_b1 = ReplayMove(
            ply=1, move_number=1, fen_before=b.fen(), mover=chess.BLACK,
            human_uci="d7d5", human_san="d5", human_emt=0.5, clock_before=60.0,
            bot_uci="d7d5", bot_emt=0.5, bot_kind="engine",
        )
        self.assertEqual(_infer_prev_squares(None, rm_b1), (chess.E4, None))
        b.push_uci("d7d5")
        rm2 = ReplayMove(
            ply=2, move_number=2, fen_before=b.fen(), mover=chess.WHITE,
            human_uci="e4d5", human_san="exd5", human_emt=0.5, clock_before=59.5,
            bot_uci="e4d5", bot_emt=0.5, bot_kind="engine",
        )
        self.assertEqual(_infer_prev_squares(rm0, rm2), (chess.D5, chess.E4))

    def test_fetch_corpus_max_per_player_and_seed_dedup(self):
        import json
        import tempfile

        from cheat_detection import fetch_corpus, outlier_check

        g_tmpl = (
            '[Event "Rated Blitz game"]\n'
            '[Site "https://lichess.org/g{gid}"]\n'
            '[White "{w}"]\n[Black "{b}"]\n'
            '[WhiteElo "{we}"]\n[BlackElo "{be}"]\n'
            '[TimeControl "180+0"]\n[Termination "Normal"]\n\n'
            "1. e4 {{[%clk 0:03:00]}} e5 {{[%clk 0:03:00]}} 1-0\n\n"
        )
        seed_txt = "".join(
            g_tmpl.format(gid=i, w="Grinder", b=f"Opp{i}", we=2600, be=2200)
            for i in range(4)
        )
        stream_txt = (
            # Duplicate site g0 + extra Grinder games (must all be rejected at cap=2)
            g_tmpl.format(gid=0, w="Grinder", b="Opp0", we=2600, be=2200)
            + g_tmpl.format(gid=9, w="Grinder", b="FreshA", we=2600, be=2550)
            # Two valid fresh games between under-cap players
            + g_tmpl.format(gid=10, w="FreshA", b="FreshB", we=2550, be=2580)
            + g_tmpl.format(gid=11, w="FreshC", b="OppX", we=2620, be=2250)
        )
        with tempfile.TemporaryDirectory() as td:
            seed_p = f"{td}/seed.pgn"
            in_p = f"{td}/in.pgn"
            out_p = f"{td}/out.pgn"
            with open(seed_p, "w") as f:
                f.write(seed_txt)
            with open(in_p, "w") as f:
                f.write(stream_txt)
            rc = fetch_corpus.main([
                "--in", in_p, "--seed-pgn", seed_p, "--out", out_p,
                "--tc", "180+0", "--any-player", "--rating", "2500", "2800",
                "--max-per-player", "2", "--max-games", "10",
            ])
            self.assertEqual(rc, 0)
            with open(out_p, encoding="utf-8") as fh:
                kept = fh.read()
            self.assertEqual(kept.count('[Event "'), 4)
            self.assertEqual(kept.count('"Grinder"'), 2)

            # Verify outlier_check finite-sample SD widens denominator at small bot_n
            rep_p = f"{td}/rep.json"
            disp_p = f"{td}/disp.json"
            with open(rep_p, "w", encoding="utf-8") as fh:
                json.dump({
                    "human_values": {}, "bot_values": {},
                    "features": [{
                        "key": "calm_mistake_time_excess",
                        "zscore": 0.5, "bot_value": 0.72, "bot_std": 0.90, "bot_n": 25,
                        "var_flagged": False,
                    }],
                }, fh)
            with open(disp_p, "w", encoding="utf-8") as fh:
                json.dump({
                    "features": {
                        "calm_mistake_time_excess": {
                            "pop_mean": 0.46, "between_std": 0.10, "raw_std_of_means": 0.18,
                            "band_2p5": 0.08, "band_97p5": 0.86,
                        }
                    }
                }, fh)
            summary, rows = outlier_check.evaluate(rep_p, disp_p)
            # Without finite-sample SD, (0.72-0.46)/0.10 = +2.60 (false positive);
            # with sqrt(0.10^2 + 0.90^2/25) = 0.206, player_z = +1.26 (not an outlier).
            self.assertEqual(summary["player_outliers"], 0)
            self.assertLess(rows[0]["player_z"], 1.5)


if __name__ == "__main__":
    unittest.main()
