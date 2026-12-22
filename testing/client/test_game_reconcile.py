"""Guards the session-vs-site reconciliation used to catch board desyncs.

The reconciler compares what the bot's logs say it did (engine moves, the FENs
it reasoned from, the final position, the result) against the ground-truth
PGN fetched from Lichess or Chess.com. These tests use synthetic logs/PGNs so
they need no network; the network fetchers are exercised only through the
injected ``get`` callable.
"""
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

import chess

from common.game_history import GameRecord
from common.game_reconcile import (
    LoggedGame,
    _align_moves,
    _check_engine_moves,
    fetch_chesscom_games,
    fetch_lichess_games,
    find_session_for_record,
    parse_pgn,
    reconcile_game,
    reconcile_session,
    session_summary,
)


# A tiny game: 1.e4 e5 2.Nf3 Nc6. White is "us".
_PGN = """[Event "Test"]
[Site "https://www.chess.com/game/live/123456"]
[White "Us"]
[Black "Them"]
[Result "1-0"]
[Termination "Us won by checkmate"]

1. e4 e5 2. Nf3 Nc6 1-0
"""
_MOVES = ["e2e4", "e7e5", "g1f3", "b8c6"]


def _gt(pgn=_PGN, moves=None):
    g = parse_pgn(pgn)
    assert g is not None
    if moves is not None:
        g.moves = list(moves)
    return g


def _final_fen(moves=_MOVES):
    b = chess.Board()
    for u in moves:
        b.push_uci(u)
    return b.fen()


def _record(**over):
    base = dict(
        game_id="gid1",
        started_at=0.0,
        ended_at=1.0,
        site="chess_com",
        side="white",
        url="https://www.chess.com/game/live/123456",
        result="win",
        final_fen=_final_fen(),
        bot_moves=2,
        session_dir="",
    )
    base.update(over)
    return GameRecord(**base)


def _logged(engine_moves=None, fens=None, side="white"):
    g = LoggedGame(number=1)
    g.side = side
    g.engine_moves = list(engine_moves or [])
    g.engine_fens = list(fens or [])
    return g


def _codes(rec):
    return [f.code for f in rec.findings]


class TestParsePgn(unittest.TestCase):

    def test_reads_moves_and_result(self):
        gt = parse_pgn(_PGN)
        self.assertEqual(gt.moves, _MOVES)
        self.assertEqual(gt.result, "1-0")
        self.assertEqual(gt.termination, "Us won by checkmate")
        b = chess.Board()
        for u in gt.moves:
            b.push_uci(u)
        self.assertEqual(gt.final_fen, b.fen())

    def test_garbage_is_none(self):
        self.assertIsNone(parse_pgn(""))
        self.assertIsNone(parse_pgn("not a pgn at all"))


class TestReconcileGame(unittest.TestCase):

    def test_clean_game_has_no_errors(self):
        gt = _gt()
        # Engine saw the position before each of our moves and chose both.
        fens = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"] * 2
        rec = reconcile_game(_logged(["e2e4", "g1f3"], fens), _record(), gt)
        self.assertTrue(rec.status == "ok", rec.findings)
        self.assertFalse(rec.has_errors)

    def test_engine_move_not_in_pgn_is_error(self):
        gt = _gt(moves=["e2e4", "e7e5", "g1f3", "b8c6", "f3e5", "g8f6", "d2d4", "d7d6"])
        # The engine never picks another PGN move after the first divergence,
        # and the divergence is not a simple substitution (several "missing"
        # that do not form one removable extra move): list them as desync.
        rec = reconcile_game(_logged(["e2e4", "b1c3", "a2a3"]), _record(), gt)
        self.assertTrue(rec.has_errors)

    def test_substituted_move_named_as_such(self):
        # Engine chose d2d4 at move 2, but the PGN shows g1f3 was played and
        # the game carried on (later engine moves match the PGN again).
        gt_pgn_ours = ["e2e4", "g1f3", "f3e5"]
        rec0 = reconcile_game(None, None, None)
        logged = _logged(["e2e4", "d2d4", "g1f3", "f3e5"])
        _check_engine_moves(rec0, logged, gt_pgn_ours)
        self.assertIn("engine_move_substituted", _codes(rec0))

    def test_fen_not_in_game_is_error(self):
        gt = _gt()
        bad_fen = "rnbqkbnr/pppppppp/8/8/8/7N/PPPPPPPP/RNBQKB1R w KQkq - 0 1"
        rec = reconcile_game(_logged(["e2e4", "g1f3"], [bad_fen]), _record(), gt)
        self.assertIn("engine_fen_not_in_pgn", _codes(rec))

    def test_final_fen_mismatch_is_error(self):
        gt = _gt()
        wrong = chess.Board()
        wrong.push_uci("d2d4")
        rec = reconcile_game(
            _logged(["e2e4", "g1f3"]), _record(final_fen=wrong.fen()), gt)
        self.assertIn("final_fen_mismatch", _codes(rec))

    def test_result_mismatch_is_error(self):
        gt = _gt()
        rec = reconcile_game(
            _logged(["e2e4", "g1f3"]), _record(result="loss"), gt)
        self.assertIn("result_mismatch", _codes(rec))

    def test_unknown_result_is_warning_not_error(self):
        gt = _gt()
        rec = reconcile_game(
            _logged(["e2e4", "g1f3"]), _record(result="unknown"), gt)
        self.assertFalse(rec.has_errors)
        self.assertIn("result_unknown", _codes(rec))

    def test_unexplained_resignation_is_error(self):
        pgn = _PGN.replace('Termination "Us won by checkmate"',
                           'Termination "Them won by resignation"')
        pgn = pgn.replace('Result "1-0"', 'Result "0-1"')
        gt = parse_pgn(pgn)
        rec = reconcile_game(
            _logged(["e2e4", "g1f3"]), _record(result="loss", resigned_by_bot=False), gt)
        self.assertIn("unexplained_resignation", _codes(rec))

    def test_explained_bot_resignation_is_fine(self):
        pgn = _PGN.replace('Termination "Us won by checkmate"',
                           'Termination "Them won by resignation"')
        pgn = pgn.replace('Result "1-0"', 'Result "0-1"')
        gt = parse_pgn(pgn)
        rec = reconcile_game(
            _logged(["e2e4", "g1f3"]),
            _record(result="loss", resigned_by_bot=True), gt)
        self.assertNotIn("unexplained_resignation", _codes(rec))

    def test_missing_ground_truth_is_flagged_not_crashed(self):
        rec = reconcile_game(_logged(["e2e4"]), _record(), None)
        self.assertEqual(rec.status, "missing_ground_truth")
        self.assertIn("no_ground_truth", _codes(rec))

    def test_missing_log_is_flagged(self):
        rec = reconcile_game(None, _record(), _gt())
        self.assertEqual(rec.status, "no_log")

    def test_final_fen_one_ply_behind_is_info(self):
        gt = _gt()
        # Logged final position is the board after 1...e5 (before 2.Nf3),
        # i.e. the game ended on the move we never rescanned.
        behind = chess.Board()
        behind.push_uci("e2e4")
        behind.push_uci("e7e5")
        rec = reconcile_game(
            _logged(["e2e4", "g1f3"]), _record(final_fen=behind.fen()), gt)
        self.assertFalse(rec.has_errors)
        self.assertIn("final_fen_behind_game_end", _codes(rec))

    def test_move_after_game_end_is_info_only(self):
        gt = _gt()
        # Engine produced one extra move past the PGN's last one.
        rec = reconcile_game(
            _logged(["e2e4", "g1f3", "e4e5"]), _record(), gt)
        self.assertFalse(rec.has_errors)
        self.assertIn("move_after_game_end", _codes(rec))


class TestAlignMoves(unittest.TestCase):

    def test_alignment_skips_fast_path_moves(self):
        # PGN has ours: a, b, c, d; engine only logged a, c, d (b was a book move).
        cursor, missing, matched = _align_moves(["a", "b", "c", "d"], ["a", "c", "d"])
        self.assertEqual(missing, [])
        self.assertEqual(matched, 3)
        self.assertEqual(cursor, 4)

    def test_divergent_lists_report_missing(self):
        # Once the cursor is past the head of the PGN, nothing left can match.
        cursor, missing, matched = _align_moves(["a", "b", "c"], ["a", "x", "c"])
        self.assertEqual(missing[0], (1, "x"))
        self.assertTrue(all(u == "x" or u == "c" for _, u in missing))


class TestFetchers(unittest.TestCase):

    def test_chesscom_archive_lookup(self):
        payload = (
            b'{"games":[{"url":"https://www.chess.com/game/live/123456",'
            b'"pgn":"[Event \\"x\\"]\\n\\n1. e4 e5 1/2-1/2"}]}'
        )
        calls = []

        def get(url):
            calls.append(url)
            return payload

        out = fetch_chesscom_games(
            ["https://www.chess.com/game/live/123456"], account="Someone", get=get)
        self.assertIn("123456", out)
        self.assertIn("1. e4 e5", out["123456"])
        self.assertTrue(all("api.chess.com/pub/player/someone/games/" in u for u in calls))

    def test_chesscom_without_account_returns_empty(self):
        self.assertEqual(
            fetch_chesscom_games(["https://www.chess.com/game/live/123456"], account=None),
            {},
        )

    def test_lichess_by_id_parses_gameid_header(self):
        pgn_block = (
            '[Event "Arena"]\n[Site "https://lichess.org/game/6fMRQorS"]\n'
            '[GameId "6fMRQorS"]\n[Result "1-0"]\n\n1. e4 e5 1-0\n'
        ).encode()

        def get(url_or_none, ids):
            return pgn_block

        out = fetch_lichess_games(["https://lichess.org/6fMRQorS"], get=get)
        self.assertIn("6fMRQorS", out)
        self.assertIn('[Result "1-0"]', out["6fMRQorS"])


class TestReconcileSession(unittest.TestCase):

    def _make_session(self, tmp_path):
        session_dir = tmp_path / "2026-01-01_10-00-00"
        session_dir.mkdir(parents=True)
        wall = 1767250000.0
        start = datetime.fromtimestamp(wall).strftime("%Y-%m-%d %H:%M:%S")
        (session_dir / "session_info.txt").write_text(f"Session ID: x\nStarted: {start}\n")
        block = (
            "══════════════════════════════════════════════════════════════════\n"
            "  GAME 1 STARTED\n"
            "  Mode: Arena\n"
            "══════════════════════════════════════════════════════════════════\n"
            f"[ 1.0s] [INFO ] Received and updating info_dic: \n"
            "x\n"
            f"[ 1.1s] [INFO ] {{'fens': ['rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', "
            f"'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'], "
            f"'side': True, 'game_start_wall': {wall!r}, 'opp_rating': 1500, 'self_rating': 2500}}\n"
            "[ 2.0s] [INFO ] {'time_take': 0.2, 'move_made': 'e2e4', 'premove': None}\n"
            "──────────────────────────────────────────────────────────────────────\n"
            "  GAME 1 ENDED\n"
        )
        (session_dir / "engine.log").write_text(block)
        (session_dir / "client.log").write_text(block)
        # 1. e4 only (the mock engine logged one move before the block ended).
        final = chess.Board()
        final.push_uci("e2e4")
        rec = _record(session_dir=str(session_dir), started_at=wall, ended_at=wall + 30,
                      final_fen=final.fen())
        fetchers = {"chess_com": lambda urls, site, account: {"123456": _PGN}}
        return session_dir, rec, fetchers

    def test_matches_record_to_log_block_and_fetches(self):
        with tempfile.TemporaryDirectory() as td:
            session_dir, rec, fetchers = self._make_session(Path(td))
            results = reconcile_session(
                session_dir, records=[rec], fetchers=fetchers, session_label="test")
        self.assertEqual(len(results), 1)
        r = results[0]
        self.assertEqual(r.game_number, 1)
        self.assertEqual(r.pgn_plies, 4)
        self.assertEqual(r.side, "white")
        self.assertEqual(r.status, "ok", r.findings)

    def test_record_without_log_block_is_no_log(self):
        with tempfile.TemporaryDirectory() as td:
            session_dir, rec, fetchers = self._make_session(Path(td))
            rec.started_at = rec.started_at + 100  # no block near this time
            results = reconcile_session(session_dir, records=[rec], fetchers=fetchers)
        self.assertEqual(results[0].status, "no_log")


class TestReconcileRecord(unittest.TestCase):

    def _session(self, tmp_path):
        session_dir = tmp_path / "sessions" / "2026-01-01_10-00-00"
        session_dir.mkdir(parents=True)
        wall = 1767250000.0
        start = datetime.fromtimestamp(wall).strftime("%Y-%m-%d %H:%M:%S")
        (session_dir / "session_info.txt").write_text(f"Session ID: x\nStarted: {start}\n")
        block = (
            "  GAME 1 STARTED\n"
            f"[ 1.1s] [INFO ] {{'fens': ['rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', "
            f"'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'], "
            f"'side': True, 'game_start_wall': {wall!r}, 'opp_rating': 1500, 'self_rating': 2500}}\n"
            "[ 2.0s] [INFO ] {'time_take': 0.2, 'move_made': 'e2e4', 'premove': None}\n"
            "  GAME 1 ENDED\n"
        )
        (session_dir / "engine.log").write_text(block)
        (session_dir / "client.log").write_text(block)
        final = chess.Board()
        final.push_uci("e2e4")
        rec = _record(session_dir="", started_at=wall, ended_at=wall + 30,
                      final_fen=final.fen())
        return session_dir, rec

    def test_find_session_and_reconcile_record(self):
        from common.game_reconcile import reconcile_record
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            session_dir, rec = self._session(logs_dir)
            # record without session_dir is located by wall-clock match
            self.assertEqual(
                find_session_for_record(rec, logs_dir=logs_dir), session_dir)
            result = reconcile_record(
                rec, logs_dir=logs_dir, account="Ours",
                get=lambda url: b'{"games":[{"url":"https://www.chess.com/game/live/123456",'
                                b'"pgn":"[Event \\"x\\"]\\n[Result \\"1-0\\"]\\n\\n1. e4 e5 2. Nf3 Nc6 1-0"}]}')
        self.assertEqual(result.game_number, 1)
        self.assertEqual(result.pgn_plies, 4)
        self.assertEqual(result.status, "ok", result.findings)

    def test_reconcile_records_reports_progress(self):
        from common.game_reconcile import reconcile_records
        with tempfile.TemporaryDirectory() as td:
            logs_dir = Path(td)
            _, rec = self._session(logs_dir)
            calls = []
            out = reconcile_records(
                [rec, rec], logs_dir=logs_dir,
                progress=lambda done, total, label: calls.append((done, total)),
                get=lambda url: b'{"games":[]}')
        self.assertEqual(len(out), 2)
        self.assertEqual(calls[0], (0, 2))
        self.assertEqual(calls[-1], (2, 2))
        self.assertEqual(len(calls), 5)

    def test_store_roundtrip(self):
        from common.game_reconcile import (
            load_reconcile_store,
            save_reconcile_store,
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "reconciliation.json"
            r = reconcile_game(_logged(["e2e4"]), _record(), _gt())
            save_reconcile_store([r], path=path)
            loaded = load_reconcile_store(path=path)
        self.assertIn(r.game_id, loaded)
        self.assertEqual(loaded[r.game_id].status, r.status)


class TestReconcileTab(unittest.TestCase):
    """Headless smoke test of the GUI tab (skipped without PySide6/offscreen)."""

    def test_tab_populates_with_results(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication
            from gui.reconcile_tab import ReconcileTab
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"PySide6 unavailable: {exc}")
        app = QApplication.instance() or QApplication([])
        tab = ReconcileTab(get_account=lambda: "")
        gt = _gt()
        good = reconcile_game(_logged(["e2e4", "g1f3"]), _record(), gt)
        tab._results = [good]
        tab._render()
        self.assertEqual(tab.table.rowCount(), 1)
        self.assertEqual(tab.lbl_kpi_total.text(), "1")
        self.assertEqual(tab.lbl_kpi_ok.text(), "1")
        # Selecting the row shows the per-game detail (clean game -> no findings at default filter).
        tab.table.selectRow(0)
        self.assertIn("No findings", tab.detail.toPlainText())
        tab.close()
        app.processEvents()


class TestHistoryTabReconcile(unittest.TestCase):
    """History tab: reconciliation columns and the per-game reconcile flow."""

    def test_columns_and_single_reconcile(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication
            import gui.history_tab as ht
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"PySide6 unavailable: {exc}")
        app = QApplication.instance() or QApplication([])

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            history_file = td / "history.jsonl"
            store = td / "reconciliation.json"
            rec = _record(url="https://www.chess.com/game/live/123456",
                          started_at=time.time() - 60, ended_at=time.time() - 30,
                          self_rating=2500, opp_rating=1500)
            import json as _json
            history_file.write_text(_json.dumps(rec.to_dict()) + "\n")

            calls = []
            orig = ht.reconcile_record
            def fake_reconcile_record(r, logs_dir=None, account=None, **kw):
                calls.append((r.game_id, account))
                return reconcile_game(_logged(["e2e4"]), _record(game_id=r.game_id, url=r.url), _gt())
            ht.reconcile_record = fake_reconcile_record
            opened = []
            try:
                tab = ht.HistoryTab(
                    get_extra_profile_dirs=lambda: [],
                    history_file=history_file,
                    get_account=lambda: "Ours",
                    open_reconcile_cb=lambda r: opened.append(r),
                    reconcile_store=store,
                )
                tab.show()
                app.processEvents()
                headers = [tab.table.horizontalHeaderItem(c).text() for c in range(tab.table.columnCount())]
                self.assertEqual(tab.table.columnCount(), 15)
                self.assertIn("Reconciled", headers)
                self.assertIn("Findings", headers)
                self.assertIn("Game Risk", headers)
                self.assertEqual(tab.table.item(0, 10).text(), "—")  # not reconciled yet
                tab.table.selectRow(0)
                tab._reconcile_selected()
                deadline = time.time() + 10
                while time.time() < deadline and tab._reconcile_worker.is_alive():
                    app.processEvents()
                    time.sleep(0.02)
                for _ in range(20):
                    app.processEvents()
                    time.sleep(0.01)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][1], "Ours")
                self.assertEqual(tab.table.item(0, 10).text(), "OK")
                self.assertEqual(len(opened), 1)
                self.assertTrue(store.is_file())
                self.assertGreaterEqual(tab.progress_bar.maximum(), 1)
                tab.close()
                app.processEvents()
            finally:
                ht.reconcile_record = orig


class TestSummary(unittest.TestCase):

    def test_counts_errors_and_warnings(self):
        gt = _gt()
        good = reconcile_game(_logged(["e2e4", "g1f3"]), _record(), gt)
        bad = reconcile_game(
            _logged(["e2e4", "d2d4"]),
            _record(final_fen=chess.Board().fen()), gt)
        s = session_summary([good, bad])
        self.assertEqual(s["total"], 2)
        self.assertEqual(s["ok"], 1)
        self.assertEqual(s["mismatch"], 1)
        self.assertGreaterEqual(s["errors"], 1)


if __name__ == "__main__":
    unittest.main()
