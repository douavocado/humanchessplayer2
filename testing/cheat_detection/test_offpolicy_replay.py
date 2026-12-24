"""Unit tests for off-policy teacher-forcing replay and paired evaluation."""

from __future__ import annotations

import io
import os
import tempfile
import unittest

import chess
import chess.pgn

from cheat_detection.analyze import build_parser
from cheat_detection.config import AnalysisConfig
from cheat_detection.engine_analysis import Candidate, PositionEval
from cheat_detection.offpolicy_replay import (
    _summarize_bucket,
    evaluate_replays,
    format_offpolicy_markdown,
    load_replays_jsonl,
    replay_game_side,
    save_replays_jsonl,
)
from cheat_detection.pgn_loader import parse_game
from simulation.client_model import MoveDecision

_SAMPLE_PGN = """\
[Event "Rated Bullet game"]
[Site "https://lichess.org/AbCdEf12"]
[White "HumanW"]
[Black "HumanB"]
[Result "1-0"]
[WhiteElo "2600"]
[BlackElo "2580"]
[TimeControl "60+0"]

1. e4 {[%clk 0:00:59]} 1... e5 {[%clk 0:00:59]}
2. Nf3 {[%clk 0:00:58]} 2... Nc6 {[%clk 0:00:58]}
3. Bb5 {[%clk 0:00:56]} 3... a6 {[%clk 0:00:56]}
4. Ba4 {[%clk 0:00:55]} 4... Nf6 {[%clk 0:00:55]} 1-0
"""


class _FakeClient:
    """Deterministic stand-in for SimClient to test teacher forcing."""

    def __init__(self, script: list[tuple[str | None, float, str]]):
        self.script = list(script)
        self.ponder_dic: dict = {}
        self.queued_premove: str | None = None
        self.calls: list[dict] = []

    def new_game(self) -> None:
        self.ponder_dic = {}
        self.queued_premove = None

    def decide(self, board, fens, last_moves, self_clocks, opp_clocks) -> MoveDecision:
        idx = len(self.calls)
        self.calls.append({
            "fen": board.fen(),
            "last_moves": list(last_moves),
            "self_clock": self_clocks[-1],
            "opp_clock": opp_clocks[-1],
            "ponder_was_preserved": bool(self.ponder_dic),
        })
        uci, secs, kind = self.script[idx]
        # Populate ponder state after every decision so we can verify clearing.
        self.ponder_dic = {"dummy": {"move": "a2a3"}}
        self.queued_premove = "a2a3"
        return MoveDecision(move_uci=uci, charged_secs=secs, kind=kind)


class _FakeAnalyzer:
    """Zero-Stockfish analyzer returning deterministic candidate evals."""

    def __init__(self, best_by_fen: dict[str, str], eval_by_move: dict[tuple[str, str], int]):
        self.best_by_fen = best_by_fen
        self.eval_by_move = eval_by_move

    def analyse(self, fen: str) -> PositionEval:
        best_uci = self.best_by_fen[fen]
        board = chess.Board(fen)
        cands = [Candidate(move_uci=best_uci, cp=50)]
        for mv in list(board.legal_moves)[:4]:
            u = mv.uci()
            if u != best_uci:
                cands.append(Candidate(move_uci=u, cp=self.eval_by_move.get((fen, u), 10)))
        return PositionEval(candidates=cands)

    def eval_after_move(self, fen: str, move_uci: str) -> int:
        if move_uci == self.best_by_fen[fen]:
            return 50
        return self.eval_by_move.get((fen, move_uci), 10)

    def flush(self) -> None:
        pass


class TestOffPolicyReplay(unittest.TestCase):
    def test_teacher_forcing_preserves_history_and_resets_ponder_on_divergence(self):
        game = parse_game(chess.pgn.read_game(io.StringIO(_SAMPLE_PGN)))
        self.assertIsNotNone(game)

        # White's actual moves: e2e4, g1f3, f1b5, b5a4
        # Bot matches move 1 (e2e4), diverges on move 2 (d2d4 != g1f3),
        # resigns on move 3 (None), then still gets asked on move 4 (b5a4).
        client = _FakeClient([
            ("e2e4", 0.5, "engine"),
            ("d2d4", 1.2, "ponder_hit"),
            (None, 2.0, "resign"),
            ("b5a4", 0.8, "engine"),
        ])
        unit = replay_game_side(game, chess.WHITE, client, game_index=7, seed=42)

        self.assertEqual(len(unit.moves), 4)
        self.assertEqual(unit.human_player, "HumanW")
        self.assertEqual(unit.human_elo, 2600)

        # Move 2 should keep ponder state (bot matched move 1).
        self.assertTrue(client.calls[1]["ponder_was_preserved"])
        # Move 3 should have cleared ponder state (bot diverged on move 2).
        self.assertFalse(client.calls[2]["ponder_was_preserved"])
        # Teacher forcing: move 3 still sees actual human move g1f3 in last_moves!
        self.assertEqual(client.calls[2]["last_moves"], ["e2e4", "e7e5", "g1f3", "b8c6"])
        # Move 4 still runs after a counterfactual resign.
        self.assertEqual(unit.moves[2].bot_uci, None)
        self.assertEqual(unit.moves[3].bot_uci, "b5a4")

        # JSONL round-trip
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "replays.jsonl")
            save_replays_jsonl([unit], p)
            loaded = load_replays_jsonl(p)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].moves[1].bot_uci, "d2d4")
            self.assertIsNone(loaded[0].moves[2].bot_uci)

    def test_evaluate_replays_paired_metrics_and_markdown(self):
        game = parse_game(chess.pgn.read_game(io.StringIO(_SAMPLE_PGN)))
        client = _FakeClient([
            ("e2e4", 1.0, "engine"),   # exact match + top1
            ("d2d4", 2.0, "engine"),   # diverges (human g1f3 is best, bot d2d4 loses 30 cp)
            ("f1b5", 3.0, "engine"),   # exact match + top1
            ("b5a4", 1.0, "engine"),   # exact match + top1
        ])
        unit = replay_game_side(game, chess.WHITE, client)

        best_by_fen = {m.fen_before: m.human_uci for m in unit.moves}
        eval_by_move = {(unit.moves[1].fen_before, "d2d4"): 20}  # 50 - 20 = 30 cp loss
        analyzer = _FakeAnalyzer(best_by_fen, eval_by_move)

        cfg = AnalysisConfig()
        res = evaluate_replays([unit], analyzer, cfg, min_moves=2)

        self.assertEqual(res["n_positions_paired"], 4)
        self.assertEqual(res["n_qualifying_units"], 1)
        ov = res["overall"]
        self.assertAlmostEqual(ov["exact_match_rate"], 0.75)
        self.assertAlmostEqual(ov["human_t1"], 1.0)
        self.assertAlmostEqual(ov["bot_t1"], 0.75)
        self.assertAlmostEqual(ov["delta_cp_loss"]["mean"], 7.5)  # (0+30+0+0)/4
        self.assertIsNotNone(ov["emt_corr"])

        md = format_offpolicy_markdown(res)
        self.assertIn("Exact human-move match", md)
        self.assertIn("By Eval Regime", md)
        self.assertIn("75.0%", md)

    def test_long_think_rate_is_strictly_greater_than_threshold(self):
        # Matches features.aggregate_features: a 2.0s move is not a long
        # think at the 60+0 threshold. Using >= inflated 1s-PGN human rates.
        cfg = AnalysisConfig()
        row = {
            "exact_match": True, "h_t1": True, "b_t1": True,
            "h_cp_loss": 0.0, "b_cp_loss": 0.0,
            "h_wc_loss": 0.0, "b_wc_loss": 0.0,
            "h_blunder": False, "b_blunder": False,
            "h_emt": cfg.long_think_secs, "b_emt": cfg.long_think_secs,
        }
        res = _summarize_bucket([row], cfg)
        self.assertEqual(res["human_long_think_rate"], 0.0)
        self.assertEqual(res["bot_long_think_rate"], 0.0)
        row2 = dict(row, h_emt=cfg.long_think_secs + 0.01,
                    b_emt=cfg.long_think_secs + 0.01)
        res2 = _summarize_bucket([row2], cfg)
        self.assertEqual(res2["human_long_think_rate"], 1.0)
        self.assertEqual(res2["bot_long_think_rate"], 1.0)

    def test_analyze_cli_parses_replay_subcommand(self):
        parser = build_parser()
        args = parser.parse_args([
            "replay",
            "--pgn", "corpus.pgn",
            "--rating", "2500", "2800",
            "--tc", "60+0",
            "--max-units", "20",
            "--workers", "4",
        ])
        self.assertEqual(args.pgn, "corpus.pgn")
        self.assertEqual(args.rating, [2500, 2800])
        self.assertEqual(args.max_units, 20)
        self.assertEqual(args.workers, 4)


if __name__ == "__main__":
    unittest.main()
