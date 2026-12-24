"""Download a Lichess user's games as PGN (with clocks) via the public API.

This removes the manual ``curl`` step: point it at an account and it streams
that user's rated games for one time-control category into a PGN the analyzer
can consume directly. No auth token is required for public game export, though
one raises the rate limit if you set LICHESS_TOKEN.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from datetime import UTC, datetime
from typing import Callable, Optional, Sequence

_API = "https://lichess.org/api/games/user/{user}"
_EXPORT_IDS_API = "https://lichess.org/api/games/export/_ids"
_TC_HEADER_RE = re.compile(r'^\[TimeControl\s+"(\d+)(?:\+(\d+))?"\]', re.M)
_LICHESS_ID_RE = re.compile(
    r"(?:https?://lichess\.org/(?:game/)?)?([A-Za-z0-9]{8})(?:[A-Za-z0-9]{4})?(?:/(?:white|black))?(?:[?#].*)?$",
    re.IGNORECASE,
)


def parse_time_control(tc: str) -> tuple[int, int]:
    """'60+0' / '180+2' / '60' -> (base_seconds, increment). Raises ValueError."""
    m = re.fullmatch(r"(\d+)(?:\+(\d+))?", tc.strip())
    if not m:
        raise ValueError(f"Bad time control {tc!r}; expected e.g. '60+0' or '180+2'.")
    return int(m.group(1)), int(m.group(2) or 0)


def _filter_pgn_by_tc(pgn_text: str, tc: tuple[int, int]) -> tuple[str, int, int]:
    """Keep only games whose TimeControl header equals ``tc`` exactly.

    Returns (filtered_pgn, kept, dropped)."""
    blocks = re.split(r"(?m)^(?=\[Event )", pgn_text)
    kept: list[str] = []
    dropped = 0
    for block in blocks:
        if not block.strip():
            continue
        m = _TC_HEADER_RE.search(block)
        if m and (int(m.group(1)), int(m.group(2) or 0)) == tc:
            kept.append(block if block.endswith("\n\n") else block + "\n")
        else:
            dropped += 1
    return "".join(kept), len(kept), dropped


def _fmt_centis_clk(cs: int) -> str:
    """Format centiseconds as ``H:MM:SS.cc`` for PGN ``[%clk ...]`` comments."""
    total_s, rem = divmod(max(0, int(cs)), 100)
    mins, secs = divmod(total_s, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs}:{mins:02d}:{secs:02d}.{rem:02d}"


def ndjson_game_to_pgn(g: dict) -> str:
    """Convert one Lichess NDJSON game object into PGN with 0.01s ``[%clk]`` tags."""
    gid = str(g.get("id") or "")
    rated = bool(g.get("rated"))
    speed = str(g.get("speed") or g.get("perf") or "bullet")
    tour_id = g.get("tournament") or (
        g.get("arenaTour").get("id") if isinstance(g.get("arenaTour"), dict) else g.get("arenaTour")
    )
    is_arena = bool(tour_id) or str(g.get("source") or "").lower() == "arena"
    if is_arena:
        tour_url = f" https://lichess.org/tournament/{tour_id}" if isinstance(tour_id, str) and tour_id else ""
        event = f"{'Rated' if rated else 'Casual'} {speed} tournament{tour_url}"
    else:
        event = f"{'Rated' if rated else 'Casual'} {speed} game"

    players = g.get("players") or {}
    w_obj = players.get("white") or {}
    b_obj = players.get("black") or {}
    w_name = (w_obj.get("user") or {}).get("name") or "?"
    b_name = (b_obj.get("user") or {}).get("name") or "?"
    w_elo = w_obj.get("rating")
    b_elo = b_obj.get("rating")
    w_diff = w_obj.get("ratingDiff")
    b_diff = b_obj.get("ratingDiff")

    winner = g.get("winner")
    status = str(g.get("status") or "")
    if winner == "white":
        result = "1-0"
    elif winner == "black":
        result = "0-1"
    elif status in ("draw", "stalemate", "insufficientMaterialClaim"):
        result = "1/2-1/2"
    else:
        result = "*"

    created_ms = g.get("createdAt")
    if created_ms is not None:
        dt = datetime.fromtimestamp(float(created_ms) / 1000.0, tz=UTC)
        date_s = dt.strftime("%Y.%m.%d")
        time_s = dt.strftime("%H:%M:%S")
    else:
        date_s, time_s = "????.??.??", "00:00:00"

    clk_cfg = g.get("clock") or {}
    if "initial" in clk_cfg:
        tc_str = f"{int(clk_cfg['initial'])}+{int(clk_cfg.get('increment', 0))}"
    else:
        tc_str = "-"

    headers = [
        ("Event", event),
        ("Site", f"https://lichess.org/{gid}" if gid else "https://lichess.org"),
        ("Date", date_s),
        ("Round", "-"),
        ("White", w_name),
        ("Black", b_name),
        ("Result", result),
        ("GameId", gid),
        ("UTCDate", date_s),
        ("UTCTime", time_s),
    ]
    if w_elo is not None:
        headers.append(("WhiteElo", str(int(w_elo))))
    if b_elo is not None:
        headers.append(("BlackElo", str(int(b_elo))))
    if w_diff is not None:
        sign = "+" if int(w_diff) >= 0 else ""
        headers.append(("WhiteRatingDiff", f"{sign}{int(w_diff)}"))
    if b_diff is not None:
        sign = "+" if int(b_diff) >= 0 else ""
        headers.append(("BlackRatingDiff", f"{sign}{int(b_diff)}"))
    headers.append(("Variant", str(g.get("variant") or "Standard").capitalize()))
    headers.append(("TimeControl", tc_str))
    headers.append(("Termination", "Time forfeit" if status == "outoftime" else "Normal"))

    moves = (g.get("moves") or "").split()
    clocks = g.get("clocks") or []
    init_s = int(clk_cfg["initial"]) if "initial" in clk_cfg else None
    w_berserk = bool(w_obj.get("berserk")) or (
        is_arena and init_s is not None and init_s >= 20 and len(clocks) >= 1
        and clocks[0] is not None and float(clocks[0]) / 100.0 <= init_s * 0.5 + 0.5
    )
    b_berserk = bool(b_obj.get("berserk")) or (
        is_arena and init_s is not None and init_s >= 20 and len(clocks) >= 2
        and clocks[1] is not None and float(clocks[1]) / 100.0 <= init_s * 0.5 + 0.5
    )
    if w_berserk:
        headers.append(("WhiteBerserk", "true"))
    if b_berserk:
        headers.append(("BlackBerserk", "true"))

    hdr_block = "\n".join(f'[{k} "{v}"]' for k, v in headers)

    tokens: list[str] = []
    for i, san in enumerate(moves):
        move_no = i // 2 + 1
        if i % 2 == 0:
            tokens.append(f"{move_no}. {san}")
        else:
            tokens.append(f"{move_no}... {san}")
        if i < len(clocks) and clocks[i] is not None:
            tokens.append(f"{{ [%clk {_fmt_centis_clk(clocks[i])}] }}")
    tokens.append(result)
    return f"{hdr_block}\n\n{' '.join(tokens)}\n\n"


def ndjson_to_pgn(ndjson_text: str) -> str:
    """Convert a Lichess NDJSON stream (one JSON game per line) to PGN text."""
    out: list[str] = []
    for line in ndjson_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            g = json.loads(line)
        except ValueError:
            continue
        if isinstance(g, dict) and g.get("moves") and str(g.get("variant") or "standard").lower() == "standard":
            out.append(ndjson_game_to_pgn(g))
    return "".join(out)


def fetch_user_games(
    username: str,
    out_path: str,
    max_games: int = 300,
    perf_type: str = "bullet",
    rated: bool = True,
    clocks: bool = True,
    time_control: Optional[str] = None,
    since: Optional[float] = None,
    until: Optional[float] = None,
    on_log: Optional[Callable[[str], None]] = None,
    centiseconds: bool = False,
) -> int:
    """Stream a user's games to ``out_path`` as PGN. Returns games written.

    ``perf_type`` is a Lichess speed category (bullet/blitz/rapid/classical).
    ``time_control`` optionally narrows to one exact clock, e.g. "60+0" —
    the API can't filter that server-side, so up to ``max_games`` games of
    ``perf_type`` are downloaded and non-matching ones discarded locally
    (60+0 and 30+0 pacing differ ~2x, so mixing them muddies timing features).
    ``since`` / ``until`` are optional Unix timestamps in seconds.
    """
    def log(msg: str) -> None:
        if on_log:
            on_log(msg)

    tc = parse_time_control(time_control) if time_control else None

    params = [
        ("rated", "true" if rated else "false"),
        ("perfType", perf_type),
        ("clocks", "true" if clocks else "false"),
        ("evals", "false"),
        ("opening", "false"),
        ("max", str(max_games)),
    ]
    if since is not None:
        params.append(("since", str(int(since * 1000))))
    if until is not None:
        params.append(("until", str(int(until * 1000))))
    query = "&".join(f"{k}={v}" for k, v in params)
    url = f"{_API.format(user=username)}?{query}"

    accept = "application/x-ndjson" if centiseconds else "application/x-chess-pgn"
    req = urllib.request.Request(url, headers={
        "Accept": accept,
        "User-Agent": "humanchessplayer2-cheat_detection",
    })
    token = os.environ.get("LICHESS_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")

    log(f"Requesting up to {max_games} {perf_type} games for '{username}'...")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    if tc is None and not centiseconds:
        written = 0
        with urllib.request.urlopen(req, timeout=180) as resp, \
                open(out_path, "wb") as fh:
            for chunk in iter(lambda: resp.read(65536), b""):
                fh.write(chunk)
                written += chunk.count(b"[Event ")
        log(f"Wrote {written} games -> {out_path}")
        return written

    with urllib.request.urlopen(req, timeout=180) as resp:
        raw_text = resp.read().decode("utf-8", errors="replace")
    text = ndjson_to_pgn(raw_text) if centiseconds else raw_text
    if tc is None:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        written = text.count("[Event ")
        log(f"Wrote {written} games -> {out_path}")
        return written
    filtered, written, dropped = _filter_pgn_by_tc(text, tc)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(filtered)
    log(f"Wrote {written} games at {time_control} -> {out_path} "
        f"(dropped {dropped} other {perf_type} games)")
    if dropped and written < max_games:
        log(f"Note: only {written}/{max_games} matched {time_control}; "
            f"raise the fetch cap to download more candidates.")
    return written


def extract_lichess_game_id(url_or_id: str) -> Optional[str]:
    """Extract an 8-character Lichess game ID from a URL or raw ID."""
    s = (url_or_id or "").strip()
    if not s:
        return None
    m = _LICHESS_ID_RE.match(s)
    return m.group(1) if m else None


def fetch_games_by_ids(
    game_ids: Sequence[str],
    out_path: str,
    clocks: bool = True,
    time_control: Optional[str] = None,
    on_log: Optional[Callable[[str], None]] = None,
    _post_ids: Optional[Callable[[list[str]], str]] = None,
    centiseconds: bool = False,
) -> int:
    """Export specific Lichess games by ID (or URL) as PGN with clocks.

    Uses ``POST https://lichess.org/api/games/export/_ids`` in batches of up
    to 300 IDs (Lichess's API limit). Returns the number of games written.
    """
    def log(msg: str) -> None:
        if on_log:
            on_log(msg)

    tc = parse_time_control(time_control) if time_control else None

    clean_ids: list[str] = []
    seen: set[str] = set()
    for raw in game_ids:
        gid = extract_lichess_game_id(raw)
        if gid and gid not in seen:
            seen.add(gid)
            clean_ids.append(gid)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if not clean_ids:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("")
        log("No Lichess game IDs to export.")
        return 0

    def _default_post(batch: list[str]) -> str:
        params = [
            ("clocks", "true" if clocks else "false"),
            ("evals", "false"),
            ("opening", "false"),
        ]
        url = f"{_EXPORT_IDS_API}?{'&'.join(f'{k}={v}' for k, v in params)}"
        req = urllib.request.Request(
            url,
            data=",".join(batch).encode("utf-8"),
            headers={
                "Accept": "application/x-ndjson" if centiseconds else "application/x-chess-pgn",
                "Content-Type": "text/plain",
                "User-Agent": "humanchessplayer2-cheat_detection",
            },
            method="POST",
        )
        token = os.environ.get("LICHESS_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return ndjson_to_pgn(raw) if centiseconds else raw

    post_fn = _post_ids or _default_post
    log(f"Exporting {len(clean_ids)} Lichess games by ID...")

    chunks: list[str] = []
    batch_size = 300
    for i in range(0, len(clean_ids), batch_size):
        batch = clean_ids[i:i + batch_size]
        text = post_fn(batch)
        if text.strip():
            chunks.append(text if text.endswith("\n\n") else text.rstrip() + "\n\n")

    combined = "".join(chunks)
    if tc is not None:
        filtered, written, dropped = _filter_pgn_by_tc(combined, tc)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(filtered)
        log(f"Wrote {written} Lichess games at {time_control} -> {out_path} "
            f"(dropped {dropped} other time controls)")
        return written

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(combined)
    written = combined.count("[Event ")
    log(f"Wrote {written} Lichess games -> {out_path}")
    return written


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="cheat_detection.fetch_lichess",
        description="Download a Lichess user's games as PGN (with clocks).",
    )
    p.add_argument("--user", required=True, help="Lichess username")
    p.add_argument("--out", required=True, help="output PGN path")
    p.add_argument("--max-games", type=int, default=300)
    p.add_argument("--perf", default="bullet",
                   help="speed category: bullet/blitz/rapid/classical")
    p.add_argument("--tc", help="exact time control to keep, e.g. 60+0 "
                               "(filtered locally after download)")
    args = p.parse_args(argv)
    fetch_user_games(args.user, args.out, args.max_games, args.perf,
                     time_control=args.tc, on_log=print)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
