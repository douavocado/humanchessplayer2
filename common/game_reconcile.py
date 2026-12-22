"""Reconcile a logged session against the game site's ground-truth PGN.

Every session the bot plays is recorded in ``logs/sessions/<id>/`` as
``client.log`` and ``engine.log`` with ``GAME N STARTED/ENDED`` blocks, and
each finished game appends a line to ``logs/game_history.jsonl`` carrying the
game URL (Lichess or Chess.com). The site is the source of truth: what moves
were actually played, what the final position was, and how the game ended.

This module answers one question for every logged game: *does what the bot
thought happened match what actually happened?* It compares the engine's move
choices and the FENs it was handed against the site PGN and classifies each
discrepancy, which is how bugs that corrupt only the board state (a wrong
move, a swapped scan, a game stitched onto the wrong opponent, a board that
went stale after a move) are caught even when the bot still "plays a game".

The site fetch is a thin network call (chess.com monthly archive JSON, Lichess
export-by-id PGN); everything else is pure so it can be unit-tested from text.
``reconcile_session`` reconciles a whole session's history rows,
``reconcile_record`` a single history row, and ``reconcile_records`` a list
with a progress callback; results are cached in ``logs/reconciliation.json``
(``load_reconcile_store`` / ``save_reconcile_store``) for the History tab's
columns.

CLI: ``python -m common.game_reconcile [--session logs/latest] [--json out.json]``
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import chess
import chess.pgn

from common.game_history import DEFAULT_HISTORY_FILE, GameRecord, load_game_history

REPO_ROOT = Path(__file__).resolve().parent.parent

_GAME_START_RE = re.compile(r"^\s+GAME (\d+) STARTED")
_GAME_END_RE = re.compile(r"^\s+GAME (\d+) ENDED")
_GAME_INFO_RE = re.compile(r"Game information updated to: (\{.*\})")
_GAME_WALL_RE = re.compile(r"'game_start_wall': ([0-9.]+)")
_MOVE_MADE_UCI_RE = re.compile(r"'move_made': '([a-h][1-8][a-h][1-8])'")
_FEN_LIST_RE = re.compile(r"'fens': (\[[^\]]*\])")
_GAME_END_DETECTED_RE = re.compile(r"Game end detected via (.+?)\.")
_DETECTED_RATINGS_RE = re.compile(r"Detected ratings: Opponent: (\d+|None), Self: (\d+|None)")


# ---------------------------------------------------------------------------
# Session log parsing
# ---------------------------------------------------------------------------

@dataclass
class LoggedGame:
    """One ``GAME N`` block extracted from a session's client/engine logs."""

    number: int
    wall: Optional[float] = None
    side: Optional[str] = None
    opp_rating: Optional[int] = None
    self_rating: Optional[int] = None
    initial_time: Optional[int] = None
    engine_moves: List[str] = field(default_factory=list)
    engine_fens: List[str] = field(default_factory=list)
    client_moves: List[str] = field(default_factory=list)
    client_premoves: List[str] = field(default_factory=list)
    end_detected: str = ""


def _split_blocks(lines: Sequence[str]) -> Dict[int, List[str]]:
    """Split a log into ``{game_number: lines}`` using STARTED/ENDED markers."""
    starts = [i for i, text in enumerate(lines) if _GAME_START_RE.match(text)]
    ends = [i for i, text in enumerate(lines) if _GAME_END_RE.match(text)]
    blocks: Dict[int, List[str]] = {}
    for k, s in enumerate(starts):
        n = int(_GAME_START_RE.match(lines[s]).group(1))
        e = ends[k] if k < len(ends) else len(lines)
        blocks[n] = lines[s:e]
    return blocks


def _parse_clock_block(text: str) -> LoggedGame:
    """Parse one engine or client block into a partial LoggedGame."""
    game = LoggedGame(number=0)
    for line in text.splitlines():
        m = _GAME_INFO_RE.search(line)
        if m:
            try:
                info = json.loads(m.group(1))
            except Exception:
                info = {}
            if isinstance(info, dict):
                if game.side is None and info.get("playing_side") is not None:
                    game.side = "white" if info.get("playing_side") else "black"
                if game.opp_rating is None:
                    game.opp_rating = info.get("opp_rating")
                if game.self_rating is None:
                    game.self_rating = info.get("self_rating")
                if game.initial_time is None:
                    game.initial_time = info.get("self_initial_time")
                if game.wall is None:
                    game.wall = info.get("game_start_wall")
        m = _GAME_WALL_RE.search(line)
        if m and game.wall is None:
            game.wall = float(m.group(1))
        for uci in _MOVE_MADE_UCI_RE.findall(line):
            game.engine_moves.append(uci)
        m = _FEN_LIST_RE.search(line)
        if m:
            try:
                fens = json.loads(m.group(1))
            except Exception:
                fens = []
            if isinstance(fens, list) and fens:
                game.engine_fens.append(fens[-1])
        if "Dragging move " in line:
            mm = re.search(r"Dragging move ([a-h][1-8][a-h][1-8])", line)
            if mm:
                game.client_moves.append(mm.group(1))
        if "Made clicks for the premove " in line:
            mm = re.search(r"premove ([a-h][1-8][a-h][1-8])", line)
            if mm:
                game.client_premoves.append(mm.group(1))
        m = _GAME_END_DETECTED_RE.search(line)
        if m:
            game.end_detected = m.group(1)
        m = _DETECTED_RATINGS_RE.search(line)
        if m:
            if game.opp_rating is None and m.group(1) != "None":
                game.opp_rating = int(m.group(1))
            if game.self_rating is None and m.group(2) != "None":
                game.self_rating = int(m.group(2))
    return game


def load_session_games(session_dir: Path) -> Dict[int, LoggedGame]:
    """Return ``{game_number: LoggedGame}`` merged from client and engine logs."""
    session_dir = Path(session_dir)
    client_path = session_dir / "client.log"
    engine_path = session_dir / "engine.log"
    client_blocks = _split_blocks(client_path.read_text(errors="replace").splitlines()) if client_path.is_file() else {}
    engine_blocks = _split_blocks(engine_path.read_text(errors="replace").splitlines()) if engine_path.is_file() else {}
    all_n = sorted(set(client_blocks) | set(engine_blocks))
    out: Dict[int, LoggedGame] = {}
    for n in all_n:
        g = LoggedGame(number=n)
        if n in engine_blocks:
            eg = _parse_clock_block("\n".join(engine_blocks[n]))
            eg.number = n
            g = eg
        if n in client_blocks:
            cg = _parse_clock_block("\n".join(client_blocks[n]))
            # engine numbers are the ones we key on, but keep client-only
            # fields (drag moves, premoves, end detection) always.
            for attr in ("side", "opp_rating", "self_rating", "initial_time", "wall"):
                if getattr(g, attr) is None:
                    setattr(g, attr, getattr(cg, attr))
            g.client_moves = cg.client_moves
            g.client_premoves = cg.client_premoves
            g.end_detected = cg.end_detected or g.end_detected
        out[n] = g
    return out


# ---------------------------------------------------------------------------
# Ground truth PGN parsing
# ---------------------------------------------------------------------------

@dataclass
class GroundTruth:
    game_id: str
    site: str
    url: str
    moves: List[str] = field(default_factory=list)      # all uci moves, both sides
    final_fen: str = ""
    result: str = "unknown"                             # "1-0" | "0-1" | "1/2-1/2"
    termination: str = ""
    white: str = ""
    black: str = ""
    white_rating: Optional[int] = None
    black_rating: Optional[int] = None
    pgn: str = ""


def parse_pgn(pgn_text: str) -> Optional[GroundTruth]:
    """Parse a PGN block into a GroundTruth. Returns None if unparseable."""
    if not pgn_text or not pgn_text.strip():
        return None
    try:
        game = chess.pgn.read_game(io.StringIO(pgn_text))
    except Exception:
        return None
    if game is None:
        return None
    # A real site PGN always has a Result header; free text parses into an
    # empty game with headers {'*'} which we must not treat as ground truth.
    if "Result" not in game.headers and not list(game.mainline_moves()):
        return None
    board = game.board()
    moves: List[str] = []
    try:
        for mv in game.mainline_moves():
            moves.append(mv.uci())
            board.push(mv)
    except Exception:
        return None
    if not moves:
        return None
    h = game.headers
    return GroundTruth(
        game_id="",
        site="",
        url=h.get("Link", ""),
        moves=moves,
        final_fen=board.fen(),
        result=(h.get("Result", "unknown") or "unknown").strip(),
        termination=(h.get("Termination", "") or "").strip(),
        white=h.get("White", ""),
        black=h.get("Black", ""),
        white_rating=_int_or_none(h.get("WhiteElo")),
        black_rating=_int_or_none(h.get("BlackElo")),
        pgn=pgn_text,
    )


def _int_or_none(raw: Optional[str]) -> Optional[int]:
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


def _result_label(gt: GroundTruth, our_side: Optional[str]) -> str:
    """Map a PGN result to win/loss/draw from our side's perspective."""
    if gt.result == "1/2-1/2":
        return "draw"
    if gt.result == "1-0":
        return "win" if our_side == "white" else ("loss" if our_side == "black" else "unknown")
    if gt.result == "0-1":
        return "win" if our_side == "black" else ("loss" if our_side == "white" else "unknown")
    return "unknown"


# ---------------------------------------------------------------------------
# Site fetchers (thin, injectable for tests)
# ---------------------------------------------------------------------------

def _http_get(url: str, timeout: int = 60, headers: Optional[Dict[str, str]] = None) -> bytes:
    req = urllib.request.Request(url, headers={
        "User-Agent": "humanchessplayer2-reconciler/1.0",
        "Accept": "*/*",
        **(headers or {}),
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _chess_com_game_id(url: str) -> Optional[str]:
    m = re.search(r"chess\.com/game/(?:live/|daily/)?(\d+)", url or "")
    if m:
        return m.group(1)
    s = (url or "").strip()
    return s if s.isdigit() else None


def _lichess_game_id(url: str) -> Optional[str]:
    m = re.search(r"lichess\.org/(?:game/)?([A-Za-z0-9]{8})", url or "")
    if m:
        return m.group(1)
    s = (url or "").strip()
    return s if re.fullmatch(r"[A-Za-z0-9]{8}", s) else None


def fetch_chesscom_games(
    urls: Sequence[str],
    account: Optional[str] = None,
    get: Callable[[str], bytes] = _http_get,
    now: Optional[datetime] = None,
) -> Dict[str, str]:
    """Fetch PGNs for Chess.com game URLs from monthly archives.

    Returns ``{game_id: pgn}`` for the games found. The account (username) is
    needed only for the archive lookup; a caller that knows the user passes it
    (``HCP_ACCOUNT``). If the account is unknown, an empty dict is returned
    rather than guessing.
    """
    ids = [_chess_com_game_id(u) for u in urls]
    wanted = {i for i in ids if i}
    if not wanted or not account:
        return {}
    now = now or datetime.now(timezone.utc)
    months = {(int(u[-4:]), int(u[-7:-5])) for u in urls if re.search(r"/games/\d{4}/\d{2}$", u)}
    # The URL list carries no date; ask for the current and previous month.
    months = set()
    y, m = now.year, now.month
    for _ in range(3):
        months.add((y, m))
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    found: Dict[str, str] = {}
    for (yy, mm) in sorted(months):
        url = f"https://api.chess.com/pub/player/{urllib.parse.quote(account.strip().lower())}/games/{yy}/{mm:02d}"
        try:
            data = json.loads(get(url).decode("utf-8", errors="replace"))
        except Exception:
            continue
        for g in data.get("games") or []:
            gid = _chess_com_game_id(g.get("url", ""))
            if gid in wanted and gid not in found:
                pgn = (g.get("pgn") or "").strip()
                if pgn:
                    found[gid] = pgn
        if wanted <= set(found):
            break
    return found


def fetch_lichess_games(
    urls: Sequence[str],
    get: Callable[..., bytes] = _http_get,
    token: Optional[str] = None,
) -> Dict[str, str]:
    """Fetch PGNs for Lichess game URLs via the public export-by-ID endpoint."""
    ids = [i for i in (_lichess_game_id(u) for u in urls) if i]
    ids = list(dict.fromkeys(ids))
    if not ids:
        return {}
    out: Dict[str, str] = {}
    params = "clocks=true&evals=false&opening=false"
    token = token or __import__("os").environ.get("LICHESS_TOKEN")
    headers = {"Accept": "application/x-chess-pgn", "Content-Type": "text/plain"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def _post(batch: List[str]) -> bytes:
        req = urllib.request.Request(
            f"https://lichess.org/api/games/export/_ids?{params}",
            data=",".join(batch).encode("utf-8"),
            headers={"User-Agent": "humanchessplayer2-reconciler/1.0", **headers},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()

    for i in range(0, len(ids), 300):
        batch = ids[i:i + 300]
        try:
            text = (get(None, batch) if get is not _http_get else _post(batch)).decode("utf-8", errors="replace")
        except Exception:
            continue
        for block in re.split(r"(?m)^(?=\[Event )", text):
            if not block.strip():
                continue
            game_id = _block_game_id(block)
            if game_id:
                out[game_id] = block.rstrip() + "\n"
    return out


def _block_game_id(block: str) -> Optional[str]:
    """The 8-char Lichess game id of a PGN block (GameId header, or the
    Site URL which may be ``/game/<id>`` or ``/<id>``)."""
    m = re.search(r'\[GameId "([A-Za-z0-9]{8})"\]', block)
    if m:
        return m.group(1)
    m = re.search(r'\[Site "https://lichess\.org/(?:game/)?([A-Za-z0-9]{8})"\]', block)
    if m:
        return m.group(1)
    return None


def fetch_ground_truth(
    urls: Sequence[str],
    site: str,
    account: Optional[str] = None,
    get: Callable[[str], bytes] = _http_get,
    token: Optional[str] = None,
) -> Dict[str, str]:
    """Dispatch to the site-specific fetcher. Returns ``{game_id: pgn}``."""
    if site == "chess_com":
        return fetch_chesscom_games(urls, account=account, get=get)
    if site == "lichess":
        return fetch_lichess_games(urls, get=get, token=token)
    return {}


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------

@dataclass
class Finding:
    """One mismatch (or note) found while reconciling a game.

    Severity is ``error`` when the bot's log and the site disagree about what
    happened *on the board* (a wrong move, a non-game position, the wrong
    opponent/result), ``warning`` for a recording gap or an unverifiable
    claim (e.g. the local result was never filled in), and ``info`` for
    expected differences (book/premove moves that never called the engine,
    a final position one ply behind the game end).
    """
    code: str               # stable machine name, e.g. "engine_move_not_in_pgn"
    severity: str           # "error" | "warning" | "info"
    message: str
    ply: Optional[int] = None


@dataclass
class GameReconciliation:
    game_id: str
    session: str
    site: str
    url: str
    game_number: Optional[int]
    side: str
    status: str = "ok"      # "ok" | "mismatch" | "missing_ground_truth" | "no_log"
    findings: List[Finding] = field(default_factory=list)
    pgn_plies: Optional[int] = None
    engine_moves: int = 0
    ours_moves: int = 0
    ground_truth_result: str = ""
    logged_result: str = ""
    logged_final_fen: str = ""
    ground_truth_final_fen: str = ""
    termination: str = ""
    white: str = ""
    black: str = ""
    ground_truth_url: str = ""
    end_detected: str = ""

    @property
    def has_errors(self) -> bool:
        return any(f.severity == "error" for f in self.findings)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    def add(self, code: str, severity: str, message: str, ply: Optional[int] = None) -> None:
        self.findings.append(Finding(code=code, severity=severity, message=message, ply=ply))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["has_errors"] = self.has_errors
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "GameReconciliation":
        findings = [Finding(**f) for f in data.get("findings", [])]
        rec = cls(
            game_id=data.get("game_id", ""),
            session=data.get("session", ""),
            site=data.get("site", ""),
            url=data.get("url", ""),
            game_number=data.get("game_number"),
            side=data.get("side", "unknown"),
            status=data.get("status", "ok"),
            findings=findings,
            pgn_plies=data.get("pgn_plies"),
            engine_moves=data.get("engine_moves", 0),
            ours_moves=data.get("ours_moves", 0),
            ground_truth_result=data.get("ground_truth_result", ""),
            logged_result=data.get("logged_result", ""),
            logged_final_fen=data.get("logged_final_fen", ""),
            ground_truth_final_fen=data.get("ground_truth_final_fen", ""),
            termination=data.get("termination", ""),
            white=data.get("white", ""),
            black=data.get("black", ""),
            ground_truth_url=data.get("ground_truth_url", ""),
            end_detected=data.get("end_detected", ""),
        )
        return rec


def _check_engine_moves(rec: GameReconciliation, logged: LoggedGame, ours: Sequence[str]) -> None:
    """Compare the engine's chosen moves with our plies in the PGN.

    Distinguishes three cases:
      * clean prefix (every engine move matches in order) -> ok;
      * one extra trailing engine move after the PGN's last move was
        played -> ``move_after_game_end`` (the time-out race);
      * an engine move at index i with the PGN's next ply at i being a
        different, unplayed legal move, and the engine resynchronising on
        the following ply -> ``engine_move_substituted`` (the engine asked
        for one move and a different move was pushed to the site -- a
        board-click / premove misfire), still flagged as an error but
        named accurately;
      * anything else -> ``engine_move_not_in_pgn`` (the engine was
        reasoning from a position that never existed).
    """
    cursor, missing, matched = _align_moves(ours, logged.engine_moves)
    if not missing:
        return
    tail_unplayed = (
        len(missing) == 1
        and missing[0][0] == len(logged.engine_moves) - 1
        and cursor >= len(ours)
        and matched == len(logged.engine_moves) - 1
    )
    if tail_unplayed:
        rec.add("move_after_game_end", "info",
                f"The final engine move ({missing[0][1]}) was played after the game had already ended "
                f"(time-out race); every earlier engine move matches the PGN")
        return

    # Substitution: the engine chose moves in a different order from the
    # PGN. A board-click / premove misfire sends a *different* move to the
    # site while the engine's chosen move shows up as the next ply (e.g.
    # engine "exf3", site "Bxf3"*, then the next engine move is the one
    # that really was in the PGN). Detect the shape: engine[i] is the PGN's
    # ply one step later, and engine[i+1] is the PGN's ply at i, or engine
    # and PGN agree from i+2 onward once the swap is removed. We test the
    # simplest robust signature: dropping engine[i] makes the rest agree
    # with the PGN from i onward.
    engine_played = list(logged.engine_moves)
    for i in range(matched, len(engine_played)):
        trial = engine_played[:i] + engine_played[i + 1:]
        c2, m2, _ = _align_moves(ours, trial)
        if not m2:
            rec.add("engine_move_substituted", "error",
                    f"At move #{i + 1} the engine chose {engine_played[i]}, but that move is not in the PGN; "
                    f"the game continued without it (engine later resynchronised to the played line -- "
                    f"possible board-click/premove misfire)", i + 1)
            return
        # Break once dropping moves stops helping (avoid O(n^2) on a true desync).
        if i - matched >= 3:
            break

    for idx, uci in missing[:10]:
        rec.add("engine_move_not_in_pgn", "error",
                f"Engine move #{idx + 1} ({uci}) was not our move in the PGN at that point", idx + 1)
    if len(missing) > 10:
        rec.add("engine_move_not_in_pgn", "error",
                f"... and {len(missing) - 10} more engine moves absent from the PGN")


def _align_moves(ours: Sequence[str], engine_moves: Sequence[str]) -> Tuple[int, List[Tuple[int, str]], int]:
    """Align engine moves against our PGN moves in order.

    Returns ``(cursor, missing, matched)`` where ``cursor`` is how far
    through ``ours`` the alignment advanced, ``missing`` lists
    ``(engine_index, uci)`` for engine moves with no PGN match at/after the
    cursor, and ``matched`` counts engine moves that did match.
    """
    j = 0
    missing: List[Tuple[int, str]] = []
    matched = 0
    for idx, uci in enumerate(engine_moves):
        while j < len(ours) and ours[j] != uci:
            j += 1
        if j == len(ours):
            missing.append((idx, uci))
        else:
            matched += 1
            j += 1
    return j, missing, matched


def _board_positions(moves: Sequence[str], board: Optional[chess.Board] = None) -> Dict[str, int]:
    """Map every position's EPD to the first ply index at which it occurs."""
    b = board.copy() if board is not None else chess.Board()
    seen: Dict[str, int] = {}
    for ply, uci in enumerate(moves):
        try:
            b.push_uci(uci)
        except ValueError:
            break
        seen.setdefault(b.epd(), ply + 1)
    return seen


def reconcile_game(
    logged: Optional[LoggedGame],
    record: Optional[GameRecord],
    gt: Optional[GroundTruth],
    session_label: str = "",
) -> GameReconciliation:
    """Compare one logged game against its ground truth PGN.

    ``logged`` is the parsed log block (may be None when the game was logged
    in history but its session logs are gone); ``record`` is the history row;
    ``gt`` is the site PGN (None if it could not be fetched yet).
    """
    url = (record.url if record is not None else "") or ""
    site = (record.site if record is not None else "") or ""
    side = ""
    if record is not None and record.side in ("white", "black"):
        side = record.side
    elif logged is not None and logged.side:
        side = logged.side
    rec = GameReconciliation(
        game_id=(record.game_id if record is not None else ""),
        session=session_label,
        site=site,
        url=url,
        game_number=(logged.number if logged is not None else None),
        side=side,
        logged_result=(record.result if record is not None else ""),
        logged_final_fen=(record.final_fen if record is not None else ""),
        end_detected=(logged.end_detected if logged is not None else ""),
    )

    if logged is None:
        rec.add("no_log", "warning", "No GAME block for this record in the session logs")
        rec.status = "no_log"
        return rec
    if gt is None:
        rec.add("no_ground_truth", "warning", "Could not fetch the ground-truth PGN from the site")
        rec.status = "missing_ground_truth"
        return rec

    rec.pgn_plies = len(gt.moves)
    rec.ground_truth_final_fen = gt.final_fen
    rec.termination = gt.termination
    rec.white = gt.white
    rec.black = gt.black
    rec.ground_truth_url = gt.url

    # --- side agreement ---------------------------------------------------
    if side not in ("white", "black"):
        rec.add("side_unknown", "warning", "Side to move could not be determined from the record or log")
    elif logged is not None and logged.side and logged.side != side:
        rec.add("side_mismatch", "error",
                f"History says {side} but the engine log detected {logged.side}")

    # --- our moves vs the PGN --------------------------------------------
    if side in ("white", "black"):
        ours = gt.moves[0::2] if side == "white" else gt.moves[1::2]
    else:
        ours = []
    rec.ours_moves = len(ours)
    if logged is not None:
        rec.engine_moves = len(logged.engine_moves)
        if ours:
            _check_engine_moves(rec, logged, ours)

            # Our moves the engine never logged (book/premove/ponder fast paths
            # legitimately skip the engine, so this is informational only).
            played_and_engine = set(logged.engine_moves)
            skipped = [u for u in ours if u not in played_and_engine]
            if skipped:
                rec.add("engine_skipped_moves", "info",
                        f"{len(skipped)} of our {len(ours)} moves were played without an engine call "
                        f"(book/premove/ponder), e.g. {skipped[:5]}")

        # Engine FENs should all be positions that occurred in the game.
        if logged.engine_fens:
            pos = _board_positions(gt.moves)
            pos[chess.Board().epd()] = 0
            bad = []
            for idx, fen in enumerate(logged.engine_fens):
                try:
                    epd = chess.Board(fen).epd()
                except Exception:
                    bad.append((idx, fen))
                    continue
                if epd not in pos:
                    bad.append((idx, fen))
            if bad:
                for idx, fen in bad[:5]:
                    rec.add("engine_fen_not_in_pgn", "error",
                            f"Board fed to the engine was never a position in the game: {fen}", idx + 1)
                if len(bad) > 5:
                    rec.add("engine_fen_not_in_pgn", "error",
                            f"... and {len(bad) - 5} more non-game FENs")


    # --- final position ---------------------------------------------------
    if record is not None and record.final_fen:
        try:
            our_fen = chess.Board(record.final_fen)
            gt_board = chess.Board(gt.final_fen)
            same_placement = our_fen.board_fen() == gt_board.board_fen()
            if not same_placement:
                # Reconstruct every position reachable from the PGN, including
                # continuations past the game end (the bot can click a move
                # after the server has already flagged the game: the local
                # board then shows a legal move that the PGN never includes).
                lag_at: Optional[int] = None
                extra_ok = False
                try:
                    pb = chess.Board()
                    for i, u in enumerate(gt.moves):
                        pb.push_uci(u)
                        if pb.board_fen() == our_fen.board_fen():
                            lag_at = i + 1
                    # Continuations: any legal moves from the final position
                    # whose placement matches the logged final FEN.
                    for m1 in gt_board.legal_moves:
                        b1 = gt_board.copy()
                        b1.push(m1)
                        if b1.board_fen() == our_fen.board_fen():
                            extra_ok = True
                            break
                        for m2 in b1.legal_moves:
                            b2 = b1.copy()
                            b2.push(m2)
                            if b2.board_fen() == our_fen.board_fen():
                                extra_ok = True
                                break
                        if extra_ok:
                            break
                except Exception:
                    lag_at = None
                if lag_at is not None:
                    rec.add("final_fen_behind_game_end", "info",
                            f"Logged final position is {len(gt.moves) - lag_at} plies behind the PGN "
                            f"(game ended on a later move/premove)")
                elif extra_ok:
                    rec.add("final_fen_past_game_end", "info",
                            "Logged final position is a legal continuation past the PGN's last move "
                            "(a move was clicked after the game had already ended)")
                else:
                    rec.add("final_fen_mismatch", "error",
                            f"Logged final position differs from the PGN: logged {record.final_fen} vs PGN {gt.final_fen}")
        except Exception:
            rec.add("final_fen_unparseable", "warning", f"Could not parse final FEN: {record.final_fen}")

    # --- result agreement -------------------------------------------------
    gt_result = _result_label(gt, side)
    rec.ground_truth_result = gt_result
    if record is not None:
        logged_result = record.result
        if logged_result in ("win", "loss", "draw") and gt_result in ("win", "loss", "draw"):
            if logged_result != gt_result:
                rec.add("result_mismatch", "error",
                        f"Logged result {logged_result!r} but the site says {gt_result!r} ({gt.termination})")
        elif logged_result == "unknown" and gt_result != "unknown":
            # The local result detector failed to read one of the site's
            # end screens (e.g. chess.com's "Next Arena Game" post-game
            # panel carries no result text, so post_game_panel always lands
            # here). That is a recording gap, not a wrong move; report it as
            # a warning so it is visible but does not fail the game.
            rec.add("result_unknown", "warning",
                    f"Logged result is unknown; site says {gt_result} ({gt.termination})")
        elif logged_result == "unknown" and gt_result == "unknown":
            rec.add("result_unknown", "info", "Neither the log nor the PGN gives a usable result")

    # --- special case: bot resigned when the log says it did not ---------
    if record is not None and gt_result == "loss" and "resign" in gt.termination.lower():
        if not record.resigned_by_bot and record.end_method != "bot_resign":
            rec.add("unexplained_resignation", "error",
                    "Site says the game was lost by resignation, but the bot's log never recorded "
                    "deciding to resign (possible stray click on the resign button)")

    rec.status = "mismatch" if rec.has_errors else "ok"
    return rec


def reconcile_session(
    session_dir: Path,
    history_file: Path = DEFAULT_HISTORY_FILE,
    fetchers: Optional[Dict[str, Callable[[Sequence[str], str, Optional[str]], Dict[str, str]]]] = None,
    account: Optional[str] = None,
    session_label: Optional[str] = None,
    records: Optional[List[GameRecord]] = None,
) -> List[GameReconciliation]:
    """Reconcile every history record whose session_dir is ``session_dir``.

    Records are tied to their GAME block by wall-clock start (``GAME`` blocks
    carry ``game_start_wall``); replayed/injected records that have no block
    are reported as ``no_log`` rather than silently dropped.
    """
    session_dir = Path(session_dir)
    records = records if records is not None else load_game_history(history_file=history_file, enrich_urls=False)
    label = session_label or session_dir.name
    session_records = [
        r for r in records
        if (Path(r.session_dir).resolve() == session_dir.resolve() if r.session_dir else False)
    ]
    if not session_records:
        # Older records may lack session_dir: match by started_at lying inside
        # the session's log time window.
        info = session_dir / "session_info.txt"
        started = None
        if info.is_file():
            m = re.search(
                r"Started: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})",
                info.read_text(errors="replace"),
            )
            if m:
                started = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
        if started is not None:
            session_records = [r for r in records if r.started_at >= started - 5]

    # Include records that are listed in the session's game_history but lack
    # session_dir (injected/older rows) when they fall inside the log window.
    info = session_dir / "session_info.txt"
    log_start = None
    if info.is_file():
        m = re.search(
            r"Started: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})",
            info.read_text(errors="replace"),
        )
        if m:
            log_start = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
    if log_start is not None:
        known = {id(r) for r in session_records}
        for r in records:
            if id(r) in known:
                continue
            if r.session_dir and Path(r.session_dir).resolve() != session_dir.resolve():
                continue
            if r.started_at >= log_start - 5:
                session_records.append(r)

    logged = load_session_games(session_dir)

    urls_by_site: Dict[str, List[str]] = {}
    for r in session_records:
        if r.url:
            urls_by_site.setdefault(r.site or "lichess", []).append(r.url)

    ground_truth: Dict[str, str] = {}
    for site, urls in urls_by_site.items():
        if fetchers and site in fetchers:
            try:
                ground_truth.update(fetchers[site](urls, site, account) or {})
                continue
            except Exception:
                pass
        try:
            ground_truth.update(fetch_ground_truth(urls, site, account=account))
        except Exception:
            pass

    # Pair each record with its GAME block. The client log's blocks carry the
    # wall-clock start, so closest wall time is the reliable join (block
    # numbers can drift from history order when a setup is retried).
    recs: List[GameReconciliation] = []
    blocks = sorted(logged.values(), key=lambda g: (g.wall is None, g.wall or 0.0))
    used_blocks = set()

    def _pick_block(record: GameRecord) -> Optional[LoggedGame]:
        best, best_d = None, None
        for g in blocks:
            if id(g) in used_blocks or g.wall is None:
                continue
            d = abs(g.wall - record.started_at)
            if d <= 15.0 and (best_d is None or d < best_d):
                best, best_d = g, d
        if best is not None:
            used_blocks.add(id(best))
        return best

    for r in sorted(session_records, key=lambda x: x.started_at):
        gid = ""
        if r.url:
            if r.site == "chess_com":
                gid = _chess_com_game_id(r.url) or ""
            elif r.site == "lichess":
                gid = _lichess_game_id(r.url) or ""
        pgn = ground_truth.get(gid) if gid else None
        gt = parse_pgn(pgn) if pgn else None
        if gt is not None:
            gt.game_id = gid
            gt.site = r.site
        block = _pick_block(r)
        recs.append(reconcile_game(block, r, gt, session_label=label))
    return recs


def _session_start_unix(session_dir: Path) -> Optional[float]:
    """Read the session's ``Started:`` timestamp from its session_info.txt."""
    info = session_dir / "session_info.txt"
    if not info.is_file():
        return None
    m = re.search(
        r"Started: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})",
        info.read_text(errors="replace"),
    )
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        return None


def find_session_for_record(record: GameRecord, logs_dir: Optional[Path] = None) -> Optional[Path]:
    """The session directory whose GAME block corresponds to ``record``.

    Prefers the record's own ``session_dir``; records written before that
    field existed are matched by looking for a session whose start brackets
    the game's ``started_at`` and whose logs actually contain a GAME block
    within 15s of it.
    """
    logs_dir = Path(logs_dir) if logs_dir is not None else (REPO_ROOT / "logs")
    if record.session_dir:
        sd = Path(record.session_dir)
        if sd.is_dir():
            return sd
    sessions_dir = logs_dir / "sessions"
    if not sessions_dir.is_dir():
        return None
    candidates = sorted(sessions_dir.iterdir(), reverse=True)
    for sd in candidates:
        if not sd.is_dir():
            continue
        started = _session_start_unix(sd)
        if started is None:
            continue
        if started > record.started_at + 5:
            continue
        # A session can run for hours; check the GAME blocks themselves.
        logged = load_session_games(sd)
        for g in logged.values():
            if g.wall is not None and abs(g.wall - record.started_at) <= 15.0:
                return sd
    return None


def _match_block(logged: Dict[int, LoggedGame], record: GameRecord) -> Optional[LoggedGame]:
    best, best_d = None, None
    for g in logged.values():
        if g.wall is None:
            continue
        d = abs(g.wall - record.started_at)
        if d <= 15.0 and (best_d is None or d < best_d):
            best, best_d = g, d
    return best


def reconcile_record(
    record: GameRecord,
    logs_dir: Optional[Path] = None,
    account: Optional[str] = None,
    get: Callable[[str], bytes] = _http_get,
    token: Optional[str] = None,
) -> GameReconciliation:
    """Reconcile one history record against its site PGN.

    Uses the record's session for the GAME log block (falling back to a
    session whose block matches the game's wall-clock start) and fetches only
    that game's PGN.
    """
    logs_dir = Path(logs_dir) if logs_dir is not None else (REPO_ROOT / "logs")
    session_dir = find_session_for_record(record, logs_dir=logs_dir)
    block = None
    label = ""
    if session_dir is not None:
        label = session_dir.name
        block = _match_block(load_session_games(session_dir), record)
    gt = None
    if record.url:
        gid = (
            _chess_com_game_id(record.url) if record.site == "chess_com"
            else _lichess_game_id(record.url) if record.site == "lichess"
            else None
        ) or ""
        try:
            if record.site == "chess_com":
                pgns = fetch_chesscom_games([record.url], account=account, get=get)
            elif record.site == "lichess":
                pgns = fetch_lichess_games([record.url], get=get, token=token)
            else:
                pgns = {}
        except Exception:
            pgns = {}
        pgn = pgns.get(gid)
        if pgn:
            gt = parse_pgn(pgn)
            if gt is not None:
                gt.game_id = gid
                gt.site = record.site
    return reconcile_game(block, record, gt, session_label=label)


def reconcile_records(
    records: Sequence[GameRecord],
    progress: Optional[Callable[[int, int, str], None]] = None,
    logs_dir: Optional[Path] = None,
    account: Optional[str] = None,
    get: Callable[[str], bytes] = _http_get,
    token: Optional[str] = None,
) -> List[GameReconciliation]:
    """Reconcile a list of individual history records, reporting progress.

    ``progress(done, total, label)`` is called after each game (and once with
    done=0 before starting) so a UI can drive a progress bar.
    """
    out: List[GameReconciliation] = []
    total = len(records)
    if progress is not None:
        progress(0, total, "")
    for i, rec in enumerate(records):
        label = f"game {i + 1}/{total}"
        if progress is not None:
            progress(i, total, label)
        try:
            out.append(reconcile_record(rec, logs_dir=logs_dir, account=account, get=get, token=token))
        except Exception as exc:  # keep going; show as mismatch
            r = GameReconciliation(
                game_id=rec.game_id, session="", site=rec.site, url=rec.url,
                game_number=None, side=rec.side, status="mismatch",
            )
            r.add("reconcile_error", "error", f"Reconciliation crashed: {exc}")
            out.append(r)
        if progress is not None:
            progress(i + 1, total, label)
    return out


# ---------------------------------------------------------------------------
# Persistent store (shared by the History and Reconcile tabs)
# ---------------------------------------------------------------------------

DEFAULT_RECONCILE_STORE = REPO_ROOT / "logs" / "reconciliation.json"


def load_reconcile_store(path: Path = DEFAULT_RECONCILE_STORE) -> Dict[str, GameReconciliation]:
    """Load the per-game reconciliation cache (``{game_id: rec}``)."""
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        games = data.get("games", []) if isinstance(data, dict) else data
        return {
            d.get("game_id", ""): GameReconciliation.from_dict(d)
            for d in games if isinstance(d, dict) and d.get("game_id")
        }
    except Exception:
        return {}


def save_reconcile_store(
    results: Dict[str, GameReconciliation] | Sequence[GameReconciliation],
    path: Path = DEFAULT_RECONCILE_STORE,
) -> None:
    """Persist the per-game reconciliation cache (merged with what is on disk)."""
    path = Path(path)
    existing = load_reconcile_store(path)
    if isinstance(results, dict):
        existing.update(results)
    else:
        for r in results:
            if r.game_id:
                existing[r.game_id] = r
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "games": [r.to_dict() for r in existing.values()],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


#: Short display label per reconciliation status (shared by the GUI tabs).
STATUS_LABELS: Dict[str, str] = {
    "ok": "OK",
    "mismatch": "Mismatch",
    "missing_ground_truth": "No PGN",
    "no_log": "No log",
}
#: Hex colour per status (dark-theme accents used by both tabs).
STATUS_COLORS: Dict[str, str] = {
    "ok": "#4ade80",
    "mismatch": "#f87171",
    "missing_ground_truth": "#fbbf24",
    "no_log": "#fbbf24",
}


def status_label(status: str) -> str:
    return STATUS_LABELS.get(status, status.replace("_", " ").capitalize())


def findings_text(rec: GameReconciliation) -> str:
    """One-line summary of a record's error codes for compact table cells."""
    codes = [f.code for f in rec.findings if f.severity == "error"]
    if not codes:
        codes = [f.code for f in rec.findings if f.severity == "warning"]
    if not codes:
        return ""
    # Deduplicate while keeping order.
    seen: List[str] = []
    for c in codes:
        if c not in seen:
            seen.append(c)
    return ", ".join(seen[:2]) + ("…" if len(seen) > 2 else "")


def session_summary(results: Sequence[GameReconciliation]) -> Dict[str, int]:
    counts = {"total": len(results), "ok": 0, "mismatch": 0, "missing_ground_truth": 0, "no_log": 0,
              "errors": 0, "warnings": 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
        for f in r.findings:
            if f.severity == "error":
                counts["errors"] += 1
            elif f.severity == "warning":
                counts["warnings"] += 1
    return counts


def write_report(results: Sequence[GameReconciliation], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": session_summary(results),
        "games": [r.to_dict() for r in results],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_report(path: Path) -> List[GameReconciliation]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [GameReconciliation.from_dict(d) for d in data.get("games", [])]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m common.game_reconcile",
        description="Reconcile a logged session's games against the site PGNs.",
    )
    ap.add_argument("--session", default=str(REPO_ROOT / "logs" / "latest"),
                    help="session directory (default: logs/latest)")
    ap.add_argument("--history", default=str(DEFAULT_HISTORY_FILE))
    ap.add_argument("--account", default=None,
                    help="Chess.com username for the archive lookup; Lichess games "
                         "don't need it (default: $HCP_ACCOUNT)")
    ap.add_argument("--json", dest="json_out", default=None, help="write the full report JSON here")
    args = ap.parse_args(argv)

    session_dir = Path(args.session)
    account = args.account or __import__("os").environ.get("HCP_ACCOUNT")
    results = reconcile_session(session_dir, history_file=Path(args.history), account=account)
    summary = session_summary(results)
    for r in results:
        marker = {"ok": "OK", "mismatch": "FAIL", "missing_ground_truth": "MISS", "no_log": "NOLOG"}.get(r.status, r.status)
        print(f"[{marker:5}] GAME {r.game_number or '?'} {r.url or r.game_id} ({r.side}) "
              f"plies={r.pgn_plies} engine_moves={r.engine_moves} "
              f"result={r.logged_result or '?'}->{r.ground_truth_result or '?'}")
        for f in r.findings:
            print(f"        {f.severity.upper():7} {f.code}: {f.message}")
    print(f"\nSummary: {summary}")
    if args.json_out:
        write_report(results, Path(args.json_out))
        print(f"Report written to {args.json_out}")
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
