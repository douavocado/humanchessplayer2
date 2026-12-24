"""Tests for the updated Model Explorer GUI (policy models, legacy fallback, multi-move history)."""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
import chess.pgn
from PySide6.QtWidgets import QApplication

from common.constants import PROB_MODEL
from model_gui.app import (
    DEFAULT_FEN,
    LEGACY_SPEC,
    ModelExplorerWindow,
    build_arg_parser,
    build_history_from_fens,
    discover_explorer_models,
    parse_move_sequence,
)
from model_gui.log_loader import (
    discover_logged_sessions,
    list_past_games,
    load_logged_game,
    stitch_fen_windows,
)


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class TestModelExplorerHelpers(unittest.TestCase):
    def test_discover_explorer_models_default_first_and_legacy_last(self) -> None:
        entries = discover_explorer_models()
        specs = [spec for _, spec in entries]
        self.assertEqual(specs[0], PROB_MODEL)
        self.assertEqual(specs[-1], LEGACY_SPEC)
        self.assertIn("policy_m11_full.pt", specs)
        self.assertIn("policy_m2_hist8.pt", specs)
        self.assertIn("policy_m2b_full.pt", specs)

    def test_parse_move_sequence_san_and_uci(self) -> None:
        base = chess.Board()
        final_b, h_boards, h_moves, h_dicts = parse_move_sequence(
            base, "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O"
        )
        self.assertEqual(len(h_boards), 9)
        self.assertEqual(len(h_moves), 9)
        self.assertEqual(len(h_dicts), 9)
        self.assertEqual(h_boards[0].board_fen(), base.board_fen())
        self.assertEqual(final_b.turn, chess.BLACK)

        # UCI also works
        b2, hb2, hm2, _ = parse_move_sequence(base, "e2e4 e7e5 g1f3")
        self.assertEqual(len(hm2), 3)
        self.assertEqual(hb2[-1].san(hm2[-1]), "Nf3")
        self.assertEqual(b2.turn, chess.BLACK)

    def test_parse_move_sequence_invalid_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_move_sequence(chess.Board(), "e4 Zz9")

    def test_build_history_from_fens_preserves_eight_plus_moves(self) -> None:
        b = chess.Board()
        fens = [b.fen()]
        for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7"]:
            b.push_san(san)
            fens.append(b.fen())

        final_b, h_boards, h_moves, h_dicts = build_history_from_fens(fens)
        self.assertEqual(final_b.board_fen(), b.board_fen())
        self.assertEqual(len(h_boards), 10)
        self.assertEqual(len(h_moves), 10)
        self.assertEqual(len(h_dicts), 10)
        self.assertEqual(h_boards[0].san(h_moves[0]), "e4")
        self.assertEqual(h_boards[-1].san(h_moves[-1]), "Be7")

    def test_build_history_from_fens_non_adjacent_raises(self) -> None:
        b1 = chess.Board()
        b2 = chess.Board()
        b2.push_san("e4")
        b2.push_san("e5")
        with self.assertRaises(ValueError):
            build_history_from_fens([b1.fen(), b2.fen()])


class TestModelExplorerWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = _ensure_qapp()

    def setUp(self) -> None:
        self.win = ModelExplorerWindow()

    def tearDown(self) -> None:
        self.win.close()

    def test_defaults_to_policy_model_and_hides_legacy_controls(self) -> None:
        self.assertEqual(self.win.current_model_spec(), PROB_MODEL)
        self.assertFalse(self.win.is_legacy_mode())
        self.assertTrue(self.win.legacy_controls_widget.isHidden())
        self.assertFalse(self.win.use_history_check.isHidden())
        self.assertGreater(len(self.win.current_move_probs), 0)
        self.assertAlmostEqual(sum(self.win.current_move_probs.values()), 1.0, places=5)

    def test_history_less_model_hides_history_toggle(self) -> None:
        self.assertTrue(self.win.select_model_spec("policy_m11_full.pt"))
        self.assertFalse(self.win.is_legacy_mode())
        self.assertTrue(self.win.legacy_controls_widget.isHidden())
        self.assertTrue(self.win.use_history_check.isHidden())
        self.assertIn("N/A", self.win.history_pill.text())
        self.assertAlmostEqual(sum(self.win.current_move_probs.values()), 1.0, places=5)

    def test_multi_move_history_changes_transformer_and_hist8_predictions(self) -> None:
        # Reach a position with a real multi-move history (recapture / developing sequence)
        self.win.moves_input.setText("1. e4 e5 2. Nf3 Nc6 3. d4 exd4 4. Nxd4 Bc5")
        self.win.on_play_moves_from_start()
        self.assertEqual(len(self.win.history_moves), 8)
        self.assertEqual(self.win.history_table.rowCount(), 8)
        probs_with_hist = dict(self.win.current_move_probs)

        # Toggle history off -> cold position should differ from history-conditioned distribution
        self.win.use_history_check.setChecked(False)
        probs_cold = dict(self.win.current_move_probs)
        max_diff = max(
            abs(probs_with_hist.get(m, 0.0) - probs_cold.get(m, 0.0))
            for m in set(probs_with_hist) | set(probs_cold)
        )
        self.assertGreater(max_diff, 1e-4)

        # Re-enable history and test 8-move history & prev-board models
        self.win.use_history_check.setChecked(True)
        for ckpt, expected_window in [
            ("policy_m2_hist8.pt", 8),
            ("policy_m2b_full.pt", 4),
        ]:
            self.assertTrue(self.win.select_model_spec(ckpt))
            self.assertEqual(self.win._active_history_window(), expected_window)
            self.assertIn(f"/{expected_window} moves", self.win.history_pill.text())
            self.assertAlmostEqual(sum(self.win.current_move_probs.values()), 1.0, places=5)

    def test_fen_sequence_and_step_back(self) -> None:
        b = chess.Board()
        fens = [b.fen()]
        for san in ["d4", "d5", "c4", "e6", "Nc3", "Nf6"]:
            b.push_san(san)
            fens.append(b.fen())

        self.win.fen_sequence_edit.setPlainText("\n".join(fens))
        self.win.on_apply_fen_sequence()
        self.assertEqual(len(self.win.history_moves), 6)
        self.assertEqual(self.win.current_board.board_fen(), b.board_fen())

        self.win.step_back_history()
        self.assertEqual(len(self.win.history_moves), 5)

        self.win.clear_history()
        self.assertEqual(len(self.win.history_moves), 0)

    def test_pgn_navigation_populates_full_history(self) -> None:
        pgn = io.StringIO("1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6 *")
        game = chess.pgn.read_game(pgn)
        self.assertIsNotNone(game)
        self.win.load_pgn_game(game, "Test Sicilian")
        self.assertEqual(len(self.win.history_moves), 0)

        self.win.safe_navigate("last")
        self.assertEqual(len(self.win.history_moves), 10)
        self.assertEqual(self.win.history_boards[-1].san(self.win.history_moves[-1]), "a6")

    def test_legacy_mode_shows_phase_and_alter_controls(self) -> None:
        self.assertTrue(self.win.select_model_spec(LEGACY_SPEC))
        self.assertTrue(self.win.is_legacy_mode())
        self.assertFalse(self.win.legacy_controls_widget.isHidden())
        self.assertGreater(len(self.win.current_move_probs), 0)

        self.win.alter_check.setChecked(True)
        self.assertGreater(len(self.win.current_move_probs), 0)

    def test_cli_args_policy_moves_and_legacy_backcompat(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--model", "policy_m2_mixed.pt", "--moves", "e4 e5 Nf3"])
        self.win.apply_cli_args(args)
        self.assertEqual(self.win.current_model_spec(), "policy_m2_mixed.pt")
        self.assertEqual(len(self.win.history_moves), 3)

        # Legacy CLI flags without --model automatically select legacy
        legacy_args = parser.parse_args(["--weight-type", "opening", "--fen", DEFAULT_FEN])
        self.win.apply_cli_args(legacy_args)
        self.assertTrue(self.win.is_legacy_mode())
        self.assertEqual(self.win.weight_combo.currentText(), "opening")


def _make_synthetic_logs_dir(root: Path) -> Path:
    """Create a synthetic logs/ dir with game_history.jsonl + session logs."""
    logs_dir = root / "logs"
    sess_dir = logs_dir / "sessions" / "2026-12-20_12-00-00"
    sess_dir.mkdir(parents=True, exist_ok=True)

    b = chess.Board()
    fens = [b.fen()]
    for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6"]:
        b.push_san(san)
        fens.append(b.fen())

    # Sliding windows of size 4 overlapping cleanly
    w1 = fens[0:4]
    w2 = fens[2:6]
    w3 = fens[4:9]

    client_lines = [
        "  GAME 1 STARTED",
        "[  1.0s] [INFO ] Game information updated to: {\"playing_side\": true, \"game_start_wall\": 1700000000.0}",
        f"[  2.0s] [INFO ] {{'fens': {w1!r}, 'last_moves': []}}",
        f"[  4.0s] [INFO ] {{'fens': {w2!r}, 'last_moves': []}}",
        f"[  6.0s] [INFO ] {{'fens': {w3!r}, 'last_moves': []}}",
        "  GAME 1 ENDED",
    ]
    engine_lines = [
        "  GAME 1 STARTED",
        "[  1.0s] [INFO ] 'game_start_wall': 1700000000.0",
        f"[  2.1s] [INFO ] {{'fens': {fens[0:3]!r}}}",
        "[  2.2s] [INFO ] Received output_dic from engine: {'move_made': 'g1f3'}",
        f"[  4.1s] [INFO ] {{'fens': {fens[1:5]!r}}}",
        "[  4.2s] [INFO ] Received output_dic from engine: {'move_made': 'f1b5'}",
        "  GAME 1 ENDED",
    ]
    (sess_dir / "client.log").write_text("\n".join(client_lines) + "\n", encoding="utf-8")
    (sess_dir / "engine.log").write_text("\n".join(engine_lines) + "\n", encoding="utf-8")

    rec = {
        "game_id": "testgame1234",
        "started_at": 1700000000.0,
        "ended_at": 1700000060.0,
        "site": "lichess",
        "side": "white",
        "time_control": "60s",
        "result": "win",
        "bot_moves": 4,
        "final_fen": fens[-1],
        "session_dir": str(sess_dir),
    }
    (logs_dir / "game_history.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    return logs_dir


class TestPastGamesLogLoader(unittest.TestCase):
    def test_stitch_fen_windows_merges_overlaps_and_skips_duplicates(self) -> None:
        b = chess.Board()
        fens = [b.fen()]
        for san in ["d4", "d5", "c4", "e6", "Nc3"]:
            b.push_san(san)
            fens.append(b.fen())
        stitched = stitch_fen_windows([fens[0:3], fens[1:5], fens[2:5], fens[3:6]])
        self.assertEqual([f.split()[0] for f in stitched], [f.split()[0] for f in fens])

    def test_list_and_load_logged_game_with_bot_moves_and_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = _make_synthetic_logs_dir(Path(tmp))
            sessions = discover_logged_sessions(logs_dir)
            self.assertEqual(len(sessions), 1)

            games = list_past_games(logs_dir=logs_dir)
            self.assertEqual(len(games), 1)
            self.assertEqual(games[0].game_id, "testgame1234")

            reconstructed = load_logged_game(games[0])
            self.assertEqual(len(reconstructed.steps), 9)
            # Bot played White: every White-to-move ply (0, 2, 4, 6) has bot_move_san
            # even when engine.log only logged move_made for plies 2 and 4
            # (simulating book fast-path / ponder / premove turns).
            self.assertEqual(reconstructed.steps[0].bot_move_san, "e4")
            self.assertEqual(reconstructed.steps[2].bot_move_san, "Nf3")
            self.assertEqual(reconstructed.steps[4].bot_move_san, "Bb5")
            self.assertEqual(reconstructed.steps[6].bot_move_san, "Ba4")
            self.assertEqual(reconstructed.steps[1].bot_move_san, "")

            # History chain at ply 6 has 6 preceding moves
            final_b, h_boards, h_moves, h_dicts = reconstructed.history_chain_for_index(6)
            self.assertEqual(len(h_boards), 6)
            self.assertEqual(len(h_moves), 6)
            self.assertEqual(len(h_dicts), 6)
            self.assertEqual(final_b.board_fen(), chess.Board(reconstructed.steps[6].fen).board_fen())

    def test_gui_past_games_tab_loads_and_navigates(self) -> None:
        _ensure_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = _make_synthetic_logs_dir(Path(tmp))
            win = ModelExplorerWindow()
            try:
                win.refresh_past_games_sources(logs_dir=logs_dir)
                self.assertEqual(win.log_game_combo.count(), 1)

                # Filter miss then match
                win.log_filter_input.setText("chess_com")
                self.assertEqual(win.log_game_combo.count(), 0)
                win.log_filter_input.setText("lichess win")
                self.assertEqual(win.log_game_combo.count(), 1)

                # Load game -> jumps to first bot move (ply 0: e4)
                win.on_load_selected_log_game()
                self.assertEqual(win.log_positions_table.rowCount(), 9)
                self.assertEqual(win.current_log_step_idx, 0)
                self.assertEqual(len(win.history_moves), 0)
                self.assertIn("Logged bot move: e4", win.log_view.toPlainText())

                # Jump to next bot move (ply 2: Nf3)
                win.navigate_log_game("next_bot")
                self.assertEqual(win.current_log_step_idx, 2)
                self.assertEqual(len(win.history_moves), 2)
                self.assertIn("Logged bot move: Nf3", win.log_view.toPlainText())

                # Jump to next bot move (ply 4: Bb5)
                win.navigate_log_game("next_bot")
                self.assertEqual(win.current_log_step_idx, 4)
                self.assertEqual(len(win.history_moves), 4)
                self.assertIn("Logged bot move: Bb5", win.log_view.toPlainText())

                # Copy FEN sequence to History tab
                win.copy_log_sequence_to_history_tab()
                copied_lines = [
                    ln for ln in win.fen_sequence_edit.toPlainText().splitlines() if ln.strip()
                ]
                self.assertEqual(len(copied_lines), 5)

                # Copy Scenario Context button -> JSON payload + clipboard + repro round-trip
                payload_text = win.copy_scenario_context()
                ctx = json.loads(payload_text)
                self.assertEqual(ctx["fen"], win.current_board.fen())
                self.assertEqual(ctx["history"]["count"], 4)
                self.assertEqual(len(ctx["history"]["fens"]), 5)
                self.assertEqual(ctx["history"]["moves_san"], ["e4", "e5", "Nf3", "Nc6"])
                self.assertEqual(ctx["source"]["type"], "past_game_log")
                self.assertEqual(ctx["source"]["game_number"], 1)
                self.assertEqual(ctx["source"]["step_index"], 4)
                self.assertEqual(ctx["source"]["bot_move_san"], "Bb5")
                self.assertTrue(len(ctx["predictions"]["top_moves"]) > 0)
                self.assertEqual(win.btn_copy_context.text(), "Copied!")

                # Verify repro_cmd round-trips cleanly via build_arg_parser
                import shlex
                cmd_tokens = shlex.split(ctx["repro_cmd"])
                cli_args = build_arg_parser().parse_args(cmd_tokens[2:])
                win2 = ModelExplorerWindow()
                try:
                    win2.apply_cli_args(cli_args)
                    self.assertEqual(win2.current_board.fen(), ctx["fen"])
                    self.assertEqual(len(win2.history_moves), 4)
                finally:
                    win2.close()
            finally:
                win.close()


if __name__ == "__main__":
    unittest.main()
