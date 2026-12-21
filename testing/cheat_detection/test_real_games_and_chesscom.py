"""Tests for Chess.com game fetching, Lichess ID export, and session slicing."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from datetime import UTC

import chess.pgn

from cheat_detection.analyze import build_parser
from cheat_detection.fetch_chesscom import (
    _archive_overlaps_window,
    _parse_chesscom_tc,
    fetch_chesscom_user_games,
)
from cheat_detection.fetch_lichess import (
    extract_lichess_game_id,
    fetch_games_by_ids,
)
from cheat_detection.fetch_session import (
    export_session_games,
    filter_history_records,
    infer_bot_players,
)
from cheat_detection.pgn_loader import parse_game
from common.game_history import GameRecord

_SAMPLE_CHESSCOM_PGN = """\
[Event "Live Chess"]
[Site "Chess.com"]
[Date "2026.12.21"]
[White "MyChessComBot"]
[Black "HumanOpp"]
[Result "1-0"]
[WhiteElo "2550"]
[BlackElo "2510"]
[TimeControl "60"]
[Link "https://www.chess.com/game/live/123456789"]

1. e4 {[%clk 0:00:59.9]} 1... e5 {[%clk 0:00:59.4]}
2. Nf3 {[%clk 0:00:59.1]} 2... Nc6 {[%clk 0:00:58.2]}
3. Bb5 {[%clk 0:00:58.0]} 1-0
"""

_SAMPLE_DAILY_PGN = """\
[Event "Let's Play!"]
[Site "Chess.com"]
[White "PlayerA"]
[Black "PlayerB"]
[Result "1-0"]
[TimeControl "1/259200"]

1. e4 e5 1-0
"""

_SAMPLE_LICHESS_PGN = """\
[Event "Rated Bullet game"]
[Site "https://lichess.org/8JYt2A66"]
[White "MyLichessBot"]
[Black "RealHuman"]
[Result "1-0"]
[WhiteElo "2578"]
[BlackElo "2393"]
[TimeControl "60+0"]

1. e4 {[%clk 0:01:00]} 1... e5 {[%clk 0:01:00]}
2. Nf3 {[%clk 0:00:59]} 2... Nc6 {[%clk 0:00:59]} 1-0
"""


class TestChessComPgnParsing(unittest.TestCase):
    def test_parses_chesscom_tenths_clocks_and_base_tc(self):
        game = chess.pgn.read_game(io.StringIO(_SAMPLE_CHESSCOM_PGN))
        rec = parse_game(game)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.base_secs, 60)
        self.assertEqual(rec.increment, 0)
        self.assertEqual(rec.white, "MyChessComBot")
        self.assertAlmostEqual(rec.moves[0].emt, 0.1, places=3)
        self.assertAlmostEqual(rec.moves[1].emt, 0.6, places=3)
        self.assertAlmostEqual(rec.moves[2].emt, 0.8, places=3)
        self.assertAlmostEqual(rec.moves[2].clock_before, 59.9, places=3)
        self.assertAlmostEqual(rec.moves[2].clock_after, 59.1, places=3)

    def test_daily_tc_is_not_misparsed_as_one_second(self):
        game = chess.pgn.read_game(io.StringIO(_SAMPLE_DAILY_PGN))
        rec = parse_game(game)
        self.assertIsNotNone(rec)
        self.assertIsNone(rec.base_secs)
        self.assertIsNone(rec.increment)
        self.assertIsNone(_parse_chesscom_tc("1/259200"))


class TestFetchChessCom(unittest.TestCase):
    def test_archive_window_filtering(self):
        from datetime import datetime
        url = "https://api.chess.com/pub/player/bot/games/2026/11"
        dec_ts = datetime(2026, 12, 1, tzinfo=UTC).timestamp()
        self.assertFalse(_archive_overlaps_window(url, since=dec_ts, until=None))
        self.assertTrue(_archive_overlaps_window(url, since=None, until=dec_ts))

    def test_fetch_filters_tc_rules_rated_and_game_ids(self):
        archives = {
            "https://api.chess.com/pub/player/mychesscombot/games/archives": {
                "archives": [
                    "https://api.chess.com/pub/player/mychesscombot/games/2026/11",
                    "https://api.chess.com/pub/player/mychesscombot/games/2026/12",
                ]
            },
            "https://api.chess.com/pub/player/mychesscombot/games/2026/12": {
                "games": [
                    {
                        "url": "https://www.chess.com/game/live/111",
                        "rules": "chess",
                        "rated": True,
                        "time_class": "bullet",
                        "time_control": "180+0",
                        "end_time": 1797857000,
                        "pgn": _SAMPLE_CHESSCOM_PGN.replace("123456789", "111"),
                    },
                    {
                        "url": "https://www.chess.com/game/live/222",
                        "rules": "chess960",
                        "rated": True,
                        "time_class": "bullet",
                        "time_control": "60",
                        "end_time": 1797857100,
                        "pgn": _SAMPLE_CHESSCOM_PGN.replace("123456789", "222"),
                    },
                    {
                        "url": "https://www.chess.com/game/live/123456789",
                        "rules": "chess",
                        "rated": True,
                        "time_class": "bullet",
                        "time_control": "60",
                        "end_time": 1797857200,
                        "pgn": _SAMPLE_CHESSCOM_PGN,
                    },
                ]
            },
            "https://api.chess.com/pub/player/mychesscombot/games/2026/11": {
                "games": []
            },
        }

        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "cc.pgn")
            n = fetch_chesscom_user_games(
                "MyChessComBot",
                out,
                max_games=10,
                perf_type="bullet",
                rated=True,
                time_control="60+0",
                _get_json=lambda u: archives[u],
            )
            self.assertEqual(n, 1)
            with open(out, "r", encoding="utf-8") as fh:
                content = fh.read()
            self.assertIn("123456789", content)
            self.assertNotIn("111", content)
            self.assertNotIn("222", content)

            # Targeted game_ids fetch should match by ID even without perf_type.
            out2 = os.path.join(td, "cc_id.pgn")
            n2 = fetch_chesscom_user_games(
                "MyChessComBot",
                out2,
                max_games=10,
                perf_type=None,
                rated=False,
                game_ids=["https://www.chess.com/game/live/123456789"],
                _get_json=lambda u: archives[u],
            )
            self.assertEqual(n2, 1)


class TestFetchLichessByIds(unittest.TestCase):
    def test_extract_and_batch_export(self):
        self.assertEqual(
            extract_lichess_game_id("https://lichess.org/8JYt2A66/white"),
            "8JYt2A66",
        )
        self.assertEqual(extract_lichess_game_id("8JYt2A66abcd"), "8JYt2A66")
        self.assertIsNone(extract_lichess_game_id(""))

        seen_batches = []

        def fake_post(batch):
            seen_batches.append(list(batch))
            return _SAMPLE_LICHESS_PGN

        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "li.pgn")
            n = fetch_games_by_ids(
                ["https://lichess.org/8JYt2A66", "8JYt2A66"],
                out,
                time_control="60+0",
                _post_ids=fake_post,
            )
            self.assertEqual(n, 1)
            self.assertEqual(seen_batches, [["8JYt2A66"]])


class TestSessionExport(unittest.TestCase):
    def _make_records(self) -> list[GameRecord]:
        return [
            GameRecord(
                game_id="g1", started_at=1000.0, ended_at=1060.0,
                site="lichess", side="white", time_control="60s",
                result="win", bot_moves=20,
                url="https://lichess.org/8JYt2A66",
                session_dir="/tmp/logs/sessions/2026-12-21_13-44-39",
            ),
            GameRecord(
                game_id="g2", started_at=1100.0, ended_at=1105.0,
                site="lichess", side="white", time_control="60s",
                result="aborted", bot_moves=1,
                url="https://lichess.org/AbOrTeD1",
                session_dir="/tmp/logs/sessions/2026-12-21_13-44-39",
            ),
            GameRecord(
                game_id="g3", started_at=2000.0, ended_at=2060.0,
                site="chess_com", side="white", time_control="60s",
                result="win", bot_moves=25,
                url="https://www.chess.com/game/live/123456789",
                session_dir="/tmp/logs/sessions/2026-12-21_15-38-00",
            ),
        ]

    def test_filter_history_last_sessions_and_aborted(self):
        recs = self._make_records()
        kept = filter_history_records(recs, last_sessions=1)
        self.assertEqual([r.game_id for r in kept], ["g3"])
        kept_all = filter_history_records(recs, time_control="60+0")
        self.assertEqual([r.game_id for r in kept_all], ["g1", "g3"])

    def test_export_session_combines_sites_and_infers_players(self):
        recs = self._make_records()
        with tempfile.TemporaryDirectory() as td:
            hist = os.path.join(td, "game_history.jsonl")
            with open(hist, "w", encoding="utf-8") as fh:
                fh.writelines(json.dumps(r.to_dict()) + "\n" for r in recs)

            out_pgn = os.path.join(td, "session.pgn")

            def fake_li(ids, path, **_kw):
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(_SAMPLE_LICHESS_PGN)
                return len(ids)

            def fake_cc(user, path, game_ids=None, **_kw):
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(_SAMPLE_CHESSCOM_PGN)
                return len(game_ids or [])

            res = export_session_games(
                out_pgn,
                history_path=hist,
                time_control="60+0",
                chesscom_user="MyChessComBot",
                _fetch_lichess_ids=fake_li,
                _fetch_chesscom=fake_cc,
            )
            self.assertEqual(res.exported_games, 2)
            self.assertEqual(res.lichess_games, 1)
            self.assertEqual(res.chesscom_games, 1)
            self.assertEqual(
                set(res.inferred_players), {"MyLichessBot", "MyChessComBot"}
            )
            self.assertEqual(
                set(infer_bot_players(out_pgn, recs)),
                {"MyLichessBot", "MyChessComBot"},
            )


class TestAnalyzeCliExtensions(unittest.TestCase):
    def test_cli_parses_site_and_session_subcommand(self):
        parser = build_parser()
        args_fetch = parser.parse_args([
            "fetch-games", "--user", "hikaru", "--site", "chess_com",
            "--tc", "60+0", "--out", "/tmp/x.pgn",
        ])
        self.assertEqual(args_fetch.site, "chess_com")

        args_sess = parser.parse_args([
            "session", "--last-sessions", "2", "--commit", "937a5be",
            "--baseline", "b.json", "--dispersion", "d.json",
            "--tc", "60+0", "--chesscom-user", "mybot",
        ])
        self.assertEqual(args_sess.last_sessions, 2)
        self.assertEqual(args_sess.commit, "937a5be")
        self.assertEqual(args_sess.chesscom_user, "mybot")
        self.assertEqual(args_sess.dispersion, "d.json")

    def test_version_stamping_and_commit_filter(self):
        from common.logging import SessionLogger
        from common.version_info import format_version_banner, get_bot_version_info

        info = get_bot_version_info()
        self.assertTrue(info["git_commit"])
        banner = format_version_banner(info)
        self.assertIn(f"git={info['git_commit']}", banner)

        with tempfile.TemporaryDirectory() as td:
            logger = SessionLogger(base_dir=td, console_output=False)
            logger.close()
            info_txt = (logger.session_dir / "session_info.txt").read_text(encoding="utf-8")
            client_log = (logger.session_dir / "client.log").read_text(encoding="utf-8")
            engine_log = (logger.session_dir / "engine.log").read_text(encoding="utf-8")
            self.assertIn("Git Commit:", info_txt)
            self.assertIn("Bot Config:", info_txt)
            self.assertIn("[VERSION]", client_log)
            self.assertIn("[VERSION]", engine_log)

        recs = [
            GameRecord(
                game_id="a", started_at=1.0, ended_at=2.0, bot_moves=10,
                git_commit="937a5be",
            ),
            GameRecord(
                game_id="b", started_at=3.0, ended_at=4.0, bot_moves=10,
                git_commit="bfd4eb7",
            ),
        ]
        kept = filter_history_records(recs, commit="937a")
        self.assertEqual([r.game_id for r in kept], ["a"])


if __name__ == "__main__":
    unittest.main()
