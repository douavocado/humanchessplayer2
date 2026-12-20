"""Unit tests for 100% local game history tracking and Chrome SQLite URL matching."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import chess

from common.game_history import (
    GameRecord,
    _CHROME_EPOCH_OFFSET_SEC,
    append_game_record,
    canonicalize_game_url,
    infer_rating_deltas,
    interpret_game_result,
    load_game_history,
    match_url_for_game,
    read_local_chrome_game_urls,
    record_completed_game,
)
from sites.base import GameEndSignal


class TestGameHistory(unittest.TestCase):
    def test_canonicalize_game_url(self) -> None:
        self.assertEqual(
            canonicalize_game_url("https://www.chess.com/game/190128461660?move=66"),
            ("chess_com", "https://www.chess.com/game/190128461660"),
        )
        self.assertEqual(
            canonicalize_game_url("https://www.chess.com/game/live/190128461660?move=12"),
            ("chess_com", "https://www.chess.com/game/live/190128461660"),
        )
        self.assertEqual(
            canonicalize_game_url("https://lichess.org/AbCdEf12xxxx/black#45"),
            ("lichess", "https://lichess.org/AbCdEf12"),
        )
        self.assertEqual(
            canonicalize_game_url("https://lichess.org/game/E73ZUhJcl8Ov"),
            ("lichess", "https://lichess.org/E73ZUhJc"),
        )
        self.assertIsNone(canonicalize_game_url("https://lichess.org/"))
        self.assertIsNone(canonicalize_game_url("https://lichess.org/training"))
        self.assertIsNone(canonicalize_game_url("https://www.chess.com/play/online"))

    def test_interpret_game_result_signals_and_board(self) -> None:
        # Scholar's mate: White wins
        mate_fen = "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
        self.assertEqual(
            interpret_game_result(chess.WHITE, final_fen=mate_fen),
            ("win", "board_outcome"),
        )
        self.assertEqual(
            interpret_game_result(chess.BLACK, final_fen=mate_fen),
            ("loss", "board_outcome"),
        )

        # Bot resign always marks loss
        self.assertEqual(
            interpret_game_result(chess.WHITE, resigned_by_bot=True),
            ("loss", "bot_resign"),
        )

        # Chess.com modal result
        sig_win = GameEndSignal(method="modal", result="white_win")
        self.assertEqual(interpret_game_result(chess.WHITE, signal=sig_win), ("win", "modal"))
        self.assertEqual(interpret_game_result(chess.BLACK, signal=sig_win), ("loss", "modal"))

        # Lichess notation message
        sig_msg = GameEndSignal(method="message", detail={"message": "Black time out"})
        self.assertEqual(interpret_game_result(chess.WHITE, signal=sig_msg), ("win", "message"))
        self.assertEqual(interpret_game_result(chess.BLACK, signal=sig_msg), ("loss", "message"))

        # Aborted
        sig_abort = GameEndSignal(method="modal", result="aborted")
        self.assertEqual(interpret_game_result(chess.WHITE, signal=sig_abort), ("aborted", "modal"))

    def test_infer_rating_deltas_and_outlier_guard(self) -> None:
        r1 = GameRecord(
            game_id="1", started_at=100, ended_at=150, site="chess_com",
            time_control="60s", self_rating=2500, result="unknown",
        )
        r2 = GameRecord(
            game_id="2", started_at=200, ended_at=250, site="chess_com",
            time_control="60s", self_rating=2508, result="unknown",
        )
        # Simulate OCR misread (1208 instead of 2501) -> delta > 150 ignored
        r3 = GameRecord(
            game_id="3", started_at=300, ended_at=350, site="chess_com",
            time_control="60s", self_rating=1208, result="unknown",
        )
        recs = [r1, r2, r3]
        infer_rating_deltas(recs)

        self.assertEqual(r1.rating_delta, 8)
        self.assertEqual(r1.result, "win")
        self.assertEqual(r1.result_source, "rating_delta")
        self.assertIsNone(r2.rating_delta)
        self.assertEqual(r2.result, "unknown")

    def test_chrome_sqlite_url_matching_and_jsonl_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "History"
            hist_file = tmp_dir / "game_history.jsonl"

            # Create a minimal Chrome History SQLite DB
            con = sqlite3.connect(db_path)
            con.execute("CREATE TABLE urls (id INTEGER PRIMARY KEY, url LONGVARCHAR, title LONGVARCHAR, last_visit_time INTEGER)")
            t_game = 1_766_180_000.0
            chrome_us = int((t_game + 45.0 + _CHROME_EPOCH_OFFSET_SEC) * 1_000_000)
            con.execute(
                "INSERT INTO urls (url, title, last_visit_time) VALUES (?, ?, ?)",
                ("https://www.chess.com/game/999999999999?move=42", "Chess.com", chrome_us),
            )
            con.commit()
            con.close()

            visits = read_local_chrome_game_urls(history_paths=[db_path], since_unix=t_game - 60)
            self.assertEqual(len(visits), 1)
            self.assertEqual(visits[0][1], "chess_com")
            self.assertEqual(visits[0][2], "https://www.chess.com/game/999999999999")

            rec = GameRecord(
                game_id="abc",
                started_at=t_game,
                ended_at=t_game + 50.0,
                site="chess_com",
                side="white",
                time_control="60s",
                self_rating=2600,
                opp_rating=2580,
                result="win",
                caps_lock_used=True,
                bot_moves=24,
            )
            append_game_record(rec, history_file=hist_file)

            loaded = load_game_history(
                history_file=hist_file,
                enrich_urls=True,
                extra_profile_dirs=[str(tmp_dir)],
            )
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].url, "https://www.chess.com/game/999999999999")
            self.assertTrue(loaded[0].caps_lock_used)
            self.assertEqual(loaded[0].bot_moves, 24)


if __name__ == "__main__":
    unittest.main()
