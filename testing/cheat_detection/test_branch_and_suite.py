"""Tests for human-seeded branch rollouts and position Monte Carlo suite."""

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
from cheat_detection.pgn_loader import parse_game
from cheat_detection.pipeline import units_for_game
from cheat_detection.position_suite import (
    DEFAULT_SUITE_PATH,
    SuitePosition,
    format_suite_markdown,
    load_suite,
    run_position_suite,
    save_suite,
)
from simulation.client_model import MoveDecision
from simulation.game_runner import SimGame, SimMove
from simulation.pgn_writer import game_to_pgn
from simulation.seed_positions import sample_human_prefixes

_CORPUS_SAMPLE = """\
[Event "Rated Bullet game"]
[Site "https://lichess.org/11111111"]
[White "HumanA"]
[Black "HumanB"]
[Result "1-0"]
[WhiteElo "2600"]
[BlackElo "2590"]
[TimeControl "60+0"]

1. e4 {[%clk 0:00:59]} 1... e5 {[%clk 0:00:59]}
2. Nf3 {[%clk 0:00:58]} 2... Nc6 {[%clk 0:00:58]}
3. Bb5 {[%clk 0:00:57]} 3... a6 {[%clk 0:00:57]}
4. Ba4 {[%clk 0:00:56]} 4... Nf6 {[%clk 0:00:56]}
5. O-O {[%clk 0:00:55]} 5... Be7 {[%clk 0:00:55]}
6. Re1 {[%clk 0:00:54]} 6... b5 {[%clk 0:00:54]}
7. Bb3 {[%clk 0:00:53]} 7... d6 {[%clk 0:00:53]}
8. c3 {[%clk 0:00:52]} 8... O-O {[%clk 0:00:52]}
9. h3 {[%clk 0:00:51]} 9... Nb8 {[%clk 0:00:51]}
10. d4 {[%clk 0:00:50]} 10... Nbd7 {[%clk 0:00:50]} 1-0
"""


class _StubAnalyzer:
    def analyse(self, fen: str) -> PositionEval:
        mv = next(iter(chess.Board(fen).legal_moves))
        return PositionEval(candidates=[Candidate(move_uci=mv.uci(), cp=20)])

    def eval_after_move(self, fen: str, move_uci: str) -> int:
        return 20


class TestHumanSeededBranchRollouts(unittest.TestCase):
    def test_sample_human_prefixes_and_human_seed_skip_in_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            pgn_path = os.path.join(td, "corpus.pgn")
            with open(pgn_path, "w", encoding="utf-8") as fh:
                fh.write(_CORPUS_SAMPLE)

            prefixes = sample_human_prefixes(
                pgn_path,
                count=5,
                rating_band=(2500, 2800),
                initial_time=60.0,
                branch_ply_range=(6, 10),
                min_remaining_plies=4,
                min_clock_secs=10.0,
                seed=7,
            )
            self.assertEqual(len(prefixes), 1)
            pref = prefixes[0]
            self.assertTrue(6 <= pref.branch_ply <= 10)
            self.assertEqual(len(pref.moves_uci), pref.branch_ply)
            self.assertEqual(len(pref.clocks_after), pref.branch_ply)

        # Verify BranchPly header + human_seed moves are skipped by units_for_game.
        sim = SimGame(
            result="*",
            termination="normal",
            seed=1,
            initial_time=60.0,
            increment=0.0,
            white_name="BotW",
            black_name="BotB",
            branch_ply=2,
            moves=[
                SimMove(0, "e2e4", "e4", chess.WHITE, 1.0, 59.0, "human_seed"),
                SimMove(1, "e7e5", "e5", chess.BLACK, 1.0, 59.0, "human_seed"),
                SimMove(2, "g1f3", "Nf3", chess.WHITE, 1.0, 58.0, "engine"),
                SimMove(3, "b8c6", "Nc6", chess.BLACK, 1.0, 58.0, "engine"),
                SimMove(4, "f1b5", "Bb5", chess.WHITE, 1.0, 57.0, "engine"),
                SimMove(5, "a7a6", "a6", chess.BLACK, 1.0, 57.0, "engine"),
            ],
        )
        pgn_game = game_to_pgn(sim)
        self.assertEqual(pgn_game.headers["BranchPly"], "2")

        parsed = parse_game(chess.pgn.read_game(io.StringIO(str(pgn_game))))
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.moves[0].kind, "human_seed")
        self.assertEqual(parsed.moves[2].kind, "engine")

        units = units_for_game(
            parsed,
            _StubAnalyzer(),
            AnalysisConfig(),
            player_filter={"botw"},
            min_moves=1,
        )
        self.assertEqual(len(units), 1)
        # Only the 2 non-seed White moves (Nf3, Bb5) should be counted!
        self.assertEqual(units[0].n_moves, 2)


class TestPositionSuite(unittest.TestCase):
    def test_default_suite_has_valid_fens_and_legal_moves(self):
        positions = load_suite(DEFAULT_SUITE_PATH)
        self.assertGreaterEqual(len(positions), 5)
        for p in positions:
            board = chess.Board(p.fen)
            for uci in p.expected_moves + p.avoid_moves:
                self.assertIn(chess.Move.from_uci(uci), board.legal_moves)
            if p.human_move:
                self.assertIn(chess.Move.from_uci(p.human_move), board.legal_moves)

    def test_run_position_suite_detects_regressions_and_formats_md(self):
        pos = SuitePosition(
            id="win_bxd8_vs_bh4",
            tag="winning_conversion",
            fen="3r4/p3B3/2B1n1k1/1p2P3/3p4/2P3P1/PP5P/5R1K w - - 0 33",
            expected_moves=["e7d8"],
            avoid_moves=["e7h4"],
            human_move="e7d8",
            max_avoid_rate=0.25,
        )
        draws_seq = ["e7d8", "e7d8", "e7h4", "e7h4"]
        call_i = {"i": 0}

        class _MockClient:
            def new_game(self):
                pass

            def decide(self, *_a, **_k):
                uci = draws_seq[call_i["i"] % len(draws_seq)]
                call_i["i"] += 1
                return MoveDecision(move_uci=uci, charged_secs=0.8, kind="engine")

        res = run_position_suite(
            [pos],
            draws=4,
            _client_factory=lambda _s, _r, _t: _MockClient(),
        )
        self.assertEqual(res["n_positions"], 1)
        self.assertEqual(res["n_regressions"], 1)  # avoid_rate=0.50 > 0.25
        p0 = res["positions"][0]
        self.assertAlmostEqual(p0["expected_rate"], 0.5)
        self.assertAlmostEqual(p0["avoid_rate"], 0.5)
        self.assertAlmostEqual(p0["entropy_bits"], 1.0)

        md = format_suite_markdown(res)
        self.assertIn("REGRESSION", md)
        self.assertIn("win_bxd8_vs_bh4", md)

        # Save/load round-trip
        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "s.json")
            save_suite([pos], sp)
            loaded = load_suite(sp)
            self.assertEqual(loaded[0].id, pos.id)

    def test_cli_parses_suite_subcommand(self):
        args = build_parser().parse_args([
            "suite", "--draws", "8", "--tc", "60+0",
        ])
        self.assertEqual(args.draws, 8)
        self.assertEqual(args.tc, "60+0")


if __name__ == "__main__":
    unittest.main()
