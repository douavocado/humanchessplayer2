"""Export real bot games recorded in ``logs/game_history.jsonl`` as PGN.

Lets the humanness diagnostic slice real bot play by local session, date
range, site (Lichess / Chess.com), or time control — instead of pulling an
entire account's history across mixed engine configs/commits.

For Lichess games, the exact recorded game IDs are batch-exported via
``POST /api/games/export/_ids`` (no username needed; the bot's username is
inferred from the fetched PGN headers + recorded ``side``).
For Chess.com games, the recorded game IDs and timestamp window are fetched
from the user's monthly archives (requires ``--chesscom-user``).
"""

from __future__ import annotations

import argparse
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import chess.pgn

from common.game_history import DEFAULT_HISTORY_FILE, GameRecord, load_game_history

from .fetch_chesscom import _extract_game_id as extract_chesscom_game_id
from .fetch_chesscom import fetch_chesscom_user_games
from .fetch_lichess import (
    extract_lichess_game_id,
    fetch_games_by_ids,
    parse_time_control,
)

_HISTORY_TC_RE = re.compile(r"^(\d+)\s*(?:s|\+(\d+))?$", re.IGNORECASE)


def parse_iso_timestamp(value: str) -> float:
    """Parse ``YYYY-MM-DD`` or ISO-8601 datetime string into a Unix timestamp."""
    s = (value or "").strip()
    if not s:
        raise ValueError("Empty timestamp string")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.timestamp()


def _session_id_from_dir(session_dir: str) -> str:
    if not session_dir:
        return ""
    return os.path.basename(os.path.normpath(session_dir))


def _history_tc_matches(record_tc: str, target_tc: tuple[int, int]) -> bool:
    """Match history TC strings like ``'60s'`` or ``'60+0'`` against ``(60, 0)``.

    If ``record_tc`` is empty/unparseable, return True so the PGN-level TC
    filter decides instead of dropping usable records prematurely.
    """
    s = (record_tc or "").strip()
    if not s:
        return True
    m = _HISTORY_TC_RE.match(s)
    if not m:
        return True
    base = int(m.group(1))
    inc = int(m.group(2)) if m.group(2) else 0
    return (base, inc) == target_tc


def filter_history_records(
    records: Sequence[GameRecord],
    *,
    sessions: Sequence[str] | None = None,
    last_sessions: int | None = None,
    since: float | None = None,
    until: float | None = None,
    site: str | None = None,
    time_control: str | None = None,
    commit: str | None = None,
    include_aborted: bool = False,
    min_bot_moves: int = 2,
) -> list[GameRecord]:
    """Filter ``GameRecord`` entries from ``game_history.jsonl``."""
    target_tc = parse_time_control(time_control) if time_control else None
    site_norm = site.strip().lower() if site and site.lower() != "all" else None
    commit_prefix = commit.strip().lower() if commit else None

    wanted_sessions: set[str] | None = None
    if sessions:
        wanted_sessions = {_session_id_from_dir(s) for s in sessions if s.strip()}

    if last_sessions is not None and last_sessions > 0:
        # Preserve chronological order of distinct non-empty session IDs.
        ordered_sessions: list[str] = []
        seen_s: set[str] = set()
        for r in records:
            sid = _session_id_from_dir(r.session_dir)
            if sid and sid not in seen_s:
                seen_s.add(sid)
                ordered_sessions.append(sid)
        recent = set(ordered_sessions[-last_sessions:])
        wanted_sessions = recent if wanted_sessions is None else (wanted_sessions | recent)

    out: list[GameRecord] = []
    for r in records:
        if not include_aborted and (r.result == "aborted" or r.bot_moves < min_bot_moves):
            continue
        if site_norm and (r.site or "").lower() != site_norm:
            continue
        if wanted_sessions is not None:
            sid = _session_id_from_dir(r.session_dir)
            if sid not in wanted_sessions:
                continue
        if since is not None and r.started_at < since:
            continue
        if until is not None and r.started_at > until:
            continue
        if target_tc is not None and not _history_tc_matches(r.time_control, target_tc):
            continue
        if commit_prefix and not (r.git_commit or "").lower().startswith(commit_prefix):
            continue
        out.append(r)
    return out


def infer_bot_players(pgn_path: str, records: Sequence[GameRecord]) -> list[str]:
    """Infer the bot's username(s) by matching fetched PGNs to recorded sides."""
    side_by_id: dict[str, str] = {}
    for r in records:
        if r.side not in ("white", "black") or not r.url:
            continue
        gid = extract_lichess_game_id(r.url) or extract_chesscom_game_id(r.url)
        if gid:
            side_by_id[gid] = r.side

    counts: Counter[str] = Counter()
    with open(pgn_path, "r", encoding="utf-8", errors="replace") as fh:
        while True:
            headers = chess.pgn.read_headers(fh)
            if headers is None:
                break
            gid = None
            for hdr in ("Link", "Site", "GameURL"):
                ref = headers.get(hdr, "")
                if ref:
                    gid = extract_lichess_game_id(ref) or extract_chesscom_game_id(ref)
                    if gid:
                        break
            if gid and gid in side_by_id:
                player = headers.get("White" if side_by_id[gid] == "white" else "Black")
                if player and player != "?":
                    counts[player] += 1

    # Return players sorted by frequency (most common first).
    return [name for name, _ in counts.most_common()]


@dataclass
class SessionExportResult:
    out_path: str
    matched_records: int
    exported_games: int
    lichess_games: int
    chesscom_games: int
    missing_url_records: int
    inferred_players: list[str]
    sessions: list[str]


def export_session_games(
    out_path: str,
    *,
    history_path: str | Path = DEFAULT_HISTORY_FILE,
    sessions: Sequence[str] | None = None,
    last_sessions: int | None = None,
    since: float | None = None,
    until: float | None = None,
    site: str | None = None,
    time_control: str | None = None,
    commit: str | None = None,
    chesscom_user: str | None = None,
    include_aborted: bool = False,
    on_log: Callable[[str], None] | None = None,
    _fetch_lichess_ids=None,
    _fetch_chesscom=None,
) -> SessionExportResult:
    """Export real bot games from ``game_history.jsonl`` into one PGN file."""
    def log(msg: str) -> None:
        if on_log:
            on_log(msg)

    all_records = load_game_history(Path(history_path))
    matched = filter_history_records(
        all_records,
        sessions=sessions,
        last_sessions=last_sessions,
        since=since,
        until=until,
        site=site,
        time_control=time_control,
        commit=commit,
        include_aborted=include_aborted,
    )

    lichess_ids: list[str] = []
    chesscom_ids: list[str] = []
    chesscom_times: list[float] = []
    missing_urls = 0
    matched_sessions: list[str] = []
    seen_sess: set[str] = set()

    for r in matched:
        sid = _session_id_from_dir(r.session_dir)
        if sid and sid not in seen_sess:
            seen_sess.add(sid)
            matched_sessions.append(sid)
        if not r.url:
            missing_urls += 1
            continue
        r_site = (r.site or "").lower()
        if r_site == "lichess":
            gid = extract_lichess_game_id(r.url)
            if gid:
                lichess_ids.append(gid)
            else:
                missing_urls += 1
        elif r_site in ("chess_com", "chess.com", "chesscom"):
            gid = extract_chesscom_game_id(r.url)
            if gid:
                chesscom_ids.append(gid)
                chesscom_times.append(r.started_at)
                chesscom_times.append(r.ended_at)
            else:
                missing_urls += 1

    log(f"Matched {len(matched)} history record(s) across "
        f"{len(matched_sessions)} session(s) "
        f"(Lichess IDs: {len(lichess_ids)}, Chess.com IDs: {len(chesscom_ids)}, "
        f"missing URL: {missing_urls}).")

    pgn_parts: list[str] = []
    lichess_written = 0
    chesscom_written = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        if lichess_ids:
            li_path = os.path.join(tmpdir, "lichess.pgn")
            fn_li = _fetch_lichess_ids or fetch_games_by_ids
            lichess_written = fn_li(
                lichess_ids, li_path, clocks=True,
                time_control=time_control, on_log=on_log,
            )
            if os.path.exists(li_path):
                with open(li_path, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read().strip()
                if text:
                    pgn_parts.append(text + "\n\n")

        if chesscom_ids:
            if not chesscom_user:
                log("WARNING: matched Chess.com game IDs in history, but "
                    "--chesscom-user was not provided; skipping Chess.com export.")
            else:
                cc_path = os.path.join(tmpdir, "chesscom.pgn")
                fn_cc = _fetch_chesscom or fetch_chesscom_user_games
                # Pad archive window by 1 day on each side for timezone safety.
                cc_since = min(chesscom_times) - 86400 if chesscom_times else None
                cc_until = max(chesscom_times) + 86400 if chesscom_times else None
                chesscom_written = fn_cc(
                    chesscom_user,
                    cc_path,
                    max_games=max(len(chesscom_ids), 1),
                    perf_type=None,
                    rated=False,
                    time_control=time_control,
                    since=cc_since,
                    until=cc_until,
                    game_ids=chesscom_ids,
                    on_log=on_log,
                )
                if os.path.exists(cc_path):
                    with open(cc_path, "r", encoding="utf-8", errors="replace") as fh:
                        text = fh.read().strip()
                    if text:
                        pgn_parts.append(text + "\n\n")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("".join(pgn_parts))

    inferred = infer_bot_players(out_path, matched)
    if chesscom_user and chesscom_written and chesscom_user.lower() not in {p.lower() for p in inferred}:
        inferred.append(chesscom_user)

    return SessionExportResult(
        out_path=out_path,
        matched_records=len(matched),
        exported_games=lichess_written + chesscom_written,
        lichess_games=lichess_written,
        chesscom_games=chesscom_written,
        missing_url_records=missing_urls,
        inferred_players=inferred,
        sessions=matched_sessions,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="cheat_detection.fetch_session",
        description="Export real bot games from logs/game_history.jsonl as PGN.",
    )
    p.add_argument("--out", required=True, help="output PGN path")
    p.add_argument("--history", default=str(DEFAULT_HISTORY_FILE),
                   help="path to game_history.jsonl")
    p.add_argument("--session", action="append",
                   help="session ID or directory (repeatable)")
    p.add_argument("--last-sessions", type=int,
                   help="include the N most recent sessions in game_history.jsonl")
    p.add_argument("--since", help="include games started at/after ISO date/time")
    p.add_argument("--until", help="include games started at/before ISO date/time")
    p.add_argument("--site", choices=["all", "lichess", "chess_com"], default="all")
    p.add_argument("--tc", help="exact time control to keep, e.g. 60+0")
    p.add_argument("--commit", help="filter games recorded on a git commit prefix")
    p.add_argument("--chesscom-user",
                   help="Chess.com username (required to fetch Chess.com session games)")
    p.add_argument("--include-aborted", action="store_true",
                   help="include aborted / <2-move games")
    args = p.parse_args(argv)

    res = export_session_games(
        args.out,
        history_path=args.history,
        sessions=args.session,
        last_sessions=args.last_sessions,
        since=parse_iso_timestamp(args.since) if args.since else None,
        until=parse_iso_timestamp(args.until) if args.until else None,
        site=args.site,
        time_control=args.tc,
        commit=args.commit,
        chesscom_user=args.chesscom_user,
        include_aborted=args.include_aborted,
        on_log=print,
    )
    print(f"Exported {res.exported_games} game(s) -> {res.out_path}")
    if res.inferred_players:
        print(f"Inferred bot player(s): {', '.join(res.inferred_players)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
