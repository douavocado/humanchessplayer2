"""Download a Chess.com user's games as PGN (with clocks) via the public API.

Uses Chess.com's Published-Data API (no auth token required):
  1. ``GET /pub/player/{username}/games/archives`` -> monthly archive URLs
  2. ``GET {archive_url}`` (newest-first) -> JSON containing each game's PGN

Chess.com PGNs include ``[%clk H:MM:SS.d]`` tags and ``[TimeControl "60"]``
(or ``"180+2"``), which ``cheat_detection.pgn_loader`` parses directly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from .fetch_lichess import parse_time_control

_ARCHIVES_API = "https://api.chess.com/pub/player/{user}/games/archives"
_ARCHIVE_YM_RE = re.compile(r"/(\d{4})/(\d{2})/?$")
_CHESSCOM_GAME_ID_RE = re.compile(
    r"chess\.com/game/(?:live/|daily/)?(\d+)", re.IGNORECASE
)
_USER_AGENT = "humanchessplayer2-cheat_detection/1.0 (contact: local-research)"


def _extract_game_id(url_or_id: str) -> str | None:
    s = (url_or_id or "").strip()
    if not s:
        return None
    if s.isdigit():
        return s
    m = _CHESSCOM_GAME_ID_RE.search(s)
    return m.group(1) if m else None


def _parse_chesscom_tc(tc_str: str) -> tuple[int, int] | None:
    """Parse Chess.com API ``time_control`` strings like ``'60'`` or ``'180+2'``.

    Returns ``None`` for daily controls like ``'1/259200'``.
    """
    s = (tc_str or "").strip()
    if not s or "/" in s:
        return None
    try:
        return parse_time_control(s)
    except ValueError:
        return None


def _archive_overlaps_window(
    archive_url: str,
    since: float | None,
    until: float | None,
) -> bool:
    """Return False if a monthly archive URL is strictly outside [since, until]."""
    if since is None and until is None:
        return True
    m = _ARCHIVE_YM_RE.search(archive_url)
    if not m:
        return True
    year, month = int(m.group(1)), int(m.group(2))
    start_dt = datetime(year, month, 1, tzinfo=UTC)
    if month == 12:
        end_dt = datetime(year + 1, 1, 1, tzinfo=UTC)
    else:
        end_dt = datetime(year, month + 1, 1, tzinfo=UTC)
    month_start = start_dt.timestamp()
    month_end = end_dt.timestamp()
    if since is not None and month_end <= since:
        return False
    return not (until is not None and month_start > until)


def _http_get_json(url: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, headers={
        "Accept": "application/json",
        "User-Agent": _USER_AGENT,
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def fetch_chesscom_user_games(
    username: str,
    out_path: str,
    max_games: int = 300,
    perf_type: str | None = "bullet",
    rated: bool = True,
    time_control: str | None = None,
    since: float | None = None,
    until: float | None = None,
    game_ids: Sequence[str] | None = None,
    on_log: Callable[[str], None] | None = None,
    _get_json: Callable[[str], dict] | None = None,
) -> int:
    """Download a Chess.com player's standard chess games as PGN.

    Iterates monthly archives newest-first and stops once ``max_games``
    qualifying games have been collected (or all requested ``game_ids`` are
    found). Returns the number of games written.
    """
    def log(msg: str) -> None:
        if on_log:
            on_log(msg)

    get_json = _get_json or _http_get_json
    target_tc = parse_time_control(time_control) if time_control else None
    wanted_ids: set[str] | None = None
    if game_ids is not None:
        wanted_ids = {
            gid for raw in game_ids if (gid := _extract_game_id(raw)) is not None
        }
        if not wanted_ids:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write("")
            return 0

    user_slug = urllib.parse.quote(username.strip().lower())
    archives_url = _ARCHIVES_API.format(user=user_slug)
    log(f"Fetching Chess.com archive index for '{username}'...")
    index_data = get_json(archives_url)
    archives: list[str] = list(index_data.get("archives") or [])
    archives.reverse()  # newest-first, matching Lichess order

    kept_pgns: list[str] = []
    seen_ids: set[str] = set()
    dropped = 0

    for arch_url in archives:
        if not _archive_overlaps_window(arch_url, since, until):
            continue
        if len(kept_pgns) >= max_games:
            break
        if wanted_ids is not None and seen_ids >= wanted_ids:
            break

        data = get_json(arch_url)
        games = list(data.get("games") or [])
        games.reverse()  # newest-first within the month

        for g in games:
            if len(kept_pgns) >= max_games:
                break
            if wanted_ids is not None and seen_ids >= wanted_ids:
                break

            gid = _extract_game_id(g.get("url", ""))
            if wanted_ids is not None:
                if gid is None or gid not in wanted_ids:
                    continue
                if gid in seen_ids:
                    continue

            if g.get("rules", "chess") != "chess":
                dropped += 1
                continue
            if wanted_ids is None:
                if rated and not g.get("rated", False):
                    dropped += 1
                    continue
                if perf_type and g.get("time_class") != perf_type:
                    dropped += 1
                    continue
            if target_tc is not None:
                gtc = _parse_chesscom_tc(str(g.get("time_control", "")))
                if gtc != target_tc:
                    dropped += 1
                    continue
            end_ts = g.get("end_time")
            if end_ts is not None:
                if since is not None and float(end_ts) < since:
                    dropped += 1
                    continue
                if until is not None and float(end_ts) > until:
                    dropped += 1
                    continue

            pgn = (g.get("pgn") or "").strip()
            if not pgn:
                dropped += 1
                continue

            kept_pgns.append(pgn + "\n\n")
            if gid is not None:
                seen_ids.add(gid)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("".join(kept_pgns))

    tc_note = f" at {time_control}" if time_control else ""
    log(f"Wrote {len(kept_pgns)} Chess.com games{tc_note} -> {out_path} "
        f"(skipped {dropped} non-matching)")
    if wanted_ids is not None:
        missing = len(wanted_ids - seen_ids)
        if missing:
            log(f"Note: {missing}/{len(wanted_ids)} requested Chess.com game "
                f"IDs were not found in '{username}' archives.")
    return len(kept_pgns)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="cheat_detection.fetch_chesscom",
        description="Download a Chess.com user's games as PGN (with clocks).",
    )
    p.add_argument("--user", required=True, help="Chess.com username")
    p.add_argument("--out", required=True, help="output PGN path")
    p.add_argument("--max-games", type=int, default=300)
    p.add_argument("--perf", default="bullet",
                   help="time class: bullet/blitz/rapid (empty for any)")
    p.add_argument("--tc", help="exact time control to keep, e.g. 60+0 or 180+2")
    p.add_argument("--include-unrated", action="store_true",
                   help="include unrated games")
    args = p.parse_args(argv)
    fetch_chesscom_user_games(
        args.user,
        args.out,
        max_games=args.max_games,
        perf_type=args.perf or None,
        rated=not args.include_unrated,
        time_control=args.tc,
        on_log=print,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
