"""100% local game history recorder, rating-delta tracker, and Chrome URL matcher.

Zero network requests and zero browser automation:
- Game metadata is appended locally to ``logs/game_history.jsonl`` when each
  game finishes.
- Game URLs are matched read-only from Chrome's local SQLite ``History`` file
  (copied to a temp file so Chrome's lock is never contended).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import chess


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HISTORY_FILE = REPO_ROOT / "logs" / "game_history.jsonl"

# Chrome timestamps are microseconds since 1601-01-01 00:00:00 UTC.
_CHROME_EPOCH_OFFSET_SEC = 11644473600

# Sanity bound for inferred single-game rating deltas (guards against an
# occasional OCR misread corrupting the progression).
MAX_PLAUSIBLE_RATING_DELTA = 150

# Canonical game URL patterns.
_CHESS_COM_GAME_RE = re.compile(
    r"^https?://(?:www\.)?chess\.com/game/(?:live/|daily/)?(\d+)",
    re.IGNORECASE,
)
_LICHESS_GAME_RE = re.compile(
    r"^https?://lichess\.org/(?:game/)?([A-Za-z0-9]{8})(?:[A-Za-z0-9]{4})?(?:/(?:white|black))?(?:[?#].*)?$",
    re.IGNORECASE,
)
_LICHESS_NON_GAME_SLUGS = frozenset({
    "training",
    "analysis",
    "timeline",
    "streamer",
    "bookmark",
    "features",
    "accounts",
    "settings",
    "tourname",
    "practice",
    "broadcast",
    "study",
    "inbox",
    "login",
    "signup",
    "lobby",
    "games",
    "player",
    "swiss",
    "arena",
    "paste",
    "editor",
})


@dataclass
class GameRecord:
    game_id: str
    started_at: float
    ended_at: float
    site: str = "lichess"
    account: str = ""
    side: str = "unknown"  # "white" | "black" | "unknown"
    time_control: str = ""
    self_rating: Optional[int] = None
    opp_rating: Optional[int] = None
    rating_delta: Optional[int] = None
    result: str = "unknown"  # "win" | "loss" | "draw" | "aborted" | "unknown"
    result_source: str = "unknown"
    end_method: str = ""
    end_detail: str = ""
    bot_moves: int = 0
    caps_lock_used: bool = False
    resigned_by_bot: bool = False
    url: str = ""
    final_fen: str = ""
    session_dir: str = ""
    git_commit: str = ""
    git_dirty: bool = False
    base_initial_time: Optional[int] = None
    self_initial_time: Optional[int] = None
    opp_initial_time: Optional[int] = None
    increment_seconds: Optional[int] = None
    self_berserk: bool = False
    opp_berserk: bool = False
    arena: bool = False

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.ended_at - self.started_at)

    @property
    def started_dt(self) -> datetime:
        return datetime.fromtimestamp(self.started_at)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GameRecord":
        valid = cls.__dataclass_fields__
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


def canonicalize_game_url(url: str) -> Optional[Tuple[str, str]]:
    """Return ``(site, canonical_url)`` if *url* is a Lichess or Chess.com game URL."""
    if not url:
        return None
    u = url.strip()

    m_cc = _CHESS_COM_GAME_RE.match(u)
    if m_cc:
        game_num = m_cc.group(1)
        if "/game/live/" in u.lower():
            return ("chess_com", f"https://www.chess.com/game/live/{game_num}")
        return ("chess_com", f"https://www.chess.com/game/{game_num}")

    m_li = _LICHESS_GAME_RE.match(u)
    if m_li:
        slug = m_li.group(1)
        if slug.lower() in _LICHESS_NON_GAME_SLUGS:
            return None
        return ("lichess", f"https://lichess.org/{slug}")

    return None


def interpret_game_result(
    playing_side: Optional[Any],
    signal: Optional[Any] = None,
    final_fen: str = "",
    resigned_by_bot: bool = False,
) -> Tuple[str, str]:
    """Infer ``(result, source)`` from local game-end signals.

    Returns ``result`` in ``{"win", "loss", "draw", "aborted", "unknown"}``.
    """
    side_str = _normalize_side(playing_side)

    if resigned_by_bot:
        return ("loss", "bot_resign")

    # 1. Exact board outcome (checkmate / stalemate / insufficient material / 5-fold)
    if final_fen:
        try:
            outcome = chess.Board(final_fen).outcome()
            if outcome is not None:
                if outcome.winner is None:
                    return ("draw", "board_outcome")
                winner_str = "white" if outcome.winner == chess.WHITE else "black"
                if side_str in ("white", "black"):
                    return ("win" if winner_str == side_str else "loss", "board_outcome")
        except Exception:
            pass

    if signal is None:
        return ("unknown", "unknown")

    method = getattr(signal, "method", "") or ""
    raw_res = (getattr(signal, "result", None) or "").strip().lower()
    detail = getattr(signal, "detail", None) or {}
    msg = str(detail.get("message", "") or "").strip().lower()

    # 2. Direct result tokens (Lichess templates / Chess.com modal titles)
    if raw_res:
        if "abort" in raw_res:
            return ("aborted", method or "signal")
        if "draw" in raw_res or "stalemate" in raw_res:
            return ("draw", method or "signal")
        if raw_res in ("you_won", "win", "won"):
            return ("win", method or "signal")
        if raw_res in ("you_lost", "loss", "lost"):
            return ("loss", method or "signal")
        if "white" in raw_res and "win" in raw_res:
            if side_str == "white":
                return ("win", method or "signal")
            if side_str == "black":
                return ("loss", method or "signal")
        if "black" in raw_res and "win" in raw_res:
            if side_str == "black":
                return ("win", method or "signal")
            if side_str == "white":
                return ("loss", method or "signal")

    # 3. Notation panel message text (Lichess)
    if msg:
        if "abort" in msg:
            return ("aborted", "message")
        if "draw" in msg or "stalemate" in msg or "repetition" in msg:
            return ("draw", "message")
        if "white is victorious" in msg or "black resigned" in msg or "black time out" in msg:
            if side_str == "white":
                return ("win", "message")
            if side_str == "black":
                return ("loss", "message")
        if "black is victorious" in msg or "white resigned" in msg or "white time out" in msg:
            if side_str == "black":
                return ("win", "message")
            if side_str == "white":
                return ("loss", "message")

    return ("unknown", method or "unknown")


def _normalize_side(playing_side: Optional[Any]) -> str:
    if playing_side is True or playing_side == chess.WHITE:
        return "white"
    if playing_side is False or playing_side == chess.BLACK:
        return "black"
    s = str(playing_side or "").strip().lower()
    if s in ("w", "white", "true"):
        return "white"
    if s in ("b", "black", "false"):
        return "black"
    return "unknown"


def _chrome_time_to_unix(chrome_us: int) -> float:
    return (chrome_us / 1_000_000.0) - _CHROME_EPOCH_OFFSET_SEC


def default_chrome_history_paths(extra_profile_dirs: Iterable[str] = ()) -> List[Path]:
    """Return candidate local Chrome/Chromium SQLite History files."""
    candidates: List[Path] = []
    for raw in extra_profile_dirs:
        if raw and str(raw).strip():
            p = Path(str(raw).strip()).expanduser()
            candidates.append(p / "Default" / "History")
            candidates.append(p / "History")

    home = Path.home()
    candidates.extend([
        home / ".config" / "hcp-xephyr-chrome" / "Default" / "History",
        home / ".config" / "hcp-xephyr-chromium" / "Default" / "History",
        home / ".config" / "google-chrome" / "Default" / "History",
        home / ".config" / "chromium" / "Default" / "History",
    ])
    seen = set()
    existing: List[Path] = []
    for path in candidates:
        key = str(path)
        if key not in seen and path.is_file():
            seen.add(key)
            existing.append(path)
    return existing


def read_local_chrome_game_urls(
    history_paths: Optional[Iterable[Path]] = None,
    since_unix: Optional[float] = None,
) -> List[Tuple[float, str, str]]:
    """Read ``(unix_ts, site, canonical_url)`` visits from local Chrome History DBs.

    Copies each SQLite file to a temporary file before querying so Chrome's
    write lock is never contended.
    """
    paths = list(history_paths) if history_paths is not None else default_chrome_history_paths()
    visits: Dict[Tuple[str, str], float] = {}

    for hist_path in paths:
        if not hist_path.is_file():
            continue
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(prefix="hcp-hist-", suffix=".db", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            shutil.copy2(hist_path, tmp_path)
            con = sqlite3.connect(f"file:{tmp_path}?mode=ro", uri=True)
            try:
                cur = con.execute(
                    "SELECT url, last_visit_time FROM urls "
                    "WHERE url LIKE '%lichess.org/%' OR url LIKE '%chess.com/game/%' "
                    "ORDER BY last_visit_time DESC LIMIT 1000"
                )
                for raw_url, last_visit_us in cur.fetchall():
                    if not last_visit_us:
                        continue
                    ts = _chrome_time_to_unix(int(last_visit_us))
                    if since_unix is not None and ts < since_unix:
                        continue
                    parsed = canonicalize_game_url(raw_url)
                    if parsed is None:
                        continue
                    site, canonical = parsed
                    key = (site, canonical)
                    # Keep the earliest timestamp seen for this URL (so revisiting
                    # the game later to analyse it doesn't clobber the play time),
                    # plus the latest timestamp.
                    if key not in visits:
                        visits[key] = ts
                    else:
                        visits[key] = min(visits[key], ts)
            finally:
                con.close()
        except Exception:
            continue
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    result = [(ts, site, url) for (site, url), ts in visits.items()]
    result.sort(key=lambda item: item[0])
    return result


def match_url_for_game(
    record: GameRecord,
    chrome_visits: List[Tuple[float, str, str]],
    pad_before: float = 15.0,
    pad_after: float = 15.0,
    used_urls: Optional[set] = None,
) -> str:
    """Find the best-matching local Chrome game URL for *record* by site & timestamp."""
    if not chrome_visits:
        return ""
    # Lichess navigates to /game/<id> right at game start; Chess.com updates
    # the URL throughout the game (?move=N) until game end.
    if record.site == "lichess":
        lo = record.started_at - pad_before
        hi = min(record.ended_at, record.started_at + 30.0) + pad_after
    else:
        lo = record.started_at - pad_before
        hi = record.ended_at + pad_after

    best_url = ""
    best_dist = float("inf")
    for visit_ts, site, url in chrome_visits:
        if record.site and site != record.site:
            continue
        if used_urls is not None and url in used_urls:
            continue
        if lo <= visit_ts <= hi:
            dist = abs(visit_ts - record.started_at) if record.site == "lichess" else min(
                abs(visit_ts - record.ended_at), abs(visit_ts - record.started_at)
            )
            if dist < best_dist:
                best_dist = dist
                best_url = url
    return best_url


def append_game_record(
    record: GameRecord,
    history_file: Path = DEFAULT_HISTORY_FILE,
) -> None:
    """Append a single ``GameRecord`` as a JSON line."""
    history_file.parent.mkdir(parents=True, exist_ok=True)
    with history_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def load_game_history(
    history_file: Path = DEFAULT_HISTORY_FILE,
    enrich_urls: bool = True,
    extra_profile_dirs: Iterable[str] = (),
) -> List[GameRecord]:
    """Load all recorded games, infer rating deltas, and backfill local Chrome URLs."""
    if not history_file.is_file():
        return []

    records: List[GameRecord] = []
    for line in history_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(GameRecord.from_dict(json.loads(line)))
        except Exception:
            continue

    records.sort(key=lambda r: r.started_at)

    # Infer rating deltas (and backfill unknown win/loss) across consecutive games
    # of the same site + time control.
    infer_rating_deltas(records)

    # Backfill missing URLs from local Chrome History (read-only), 1-to-1 per URL.
    if enrich_urls and any(not r.url for r in records):
        earliest = min(r.started_at for r in records) - 60.0
        chrome_visits = read_local_chrome_game_urls(
            history_paths=default_chrome_history_paths(extra_profile_dirs),
            since_unix=earliest,
        )
        used_urls = {r.url for r in records if r.url}
        for rec in records:
            if not rec.url:
                matched = match_url_for_game(rec, chrome_visits, used_urls=used_urls)
                if matched:
                    rec.url = matched
                    used_urls.add(matched)

    return records


_TC_PLUS_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*\+\s*(\d+(?:\.\d+)?)\s*$")
_TC_SECS_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*s(?:ec(?:s|onds?)?)?\s*$", re.IGNORECASE)


def _parse_tc_initial_seconds(time_control: str) -> Optional[float]:
    """Return raw initial seconds from ``'180s'`` or ``'3+2'``, or None."""
    s = (time_control or "").strip()
    if not s:
        return None
    m_plus = _TC_PLUS_RE.match(s)
    if m_plus:
        return float(m_plus.group(1)) * 60.0
    m_sec = _TC_SECS_RE.match(s)
    if m_sec:
        return float(m_sec.group(1))
    return None


def classify_speed_category(time_control: str) -> str:
    """Classify a time control string into ``ultrabullet``, ``bullet``, ``blitz``, ``rapid``, ``classical``, or ``unknown``.

    Follows Lichess's standard estimated-duration thresholds
    (``initial_sec + 40 * increment_sec``):
    - ``< 30s`` -> ``ultrabullet``
    - ``30s .. < 180s`` -> ``bullet``
    - ``180s .. < 480s`` -> ``blitz``
    - ``480s .. < 1500s`` -> ``rapid``
    - ``>= 1500s`` -> ``classical``
    """
    s = (time_control or "").strip().lower()
    if not s:
        return "unknown"
    if "ultra" in s and "bullet" in s or "ultrabullet" in s:
        return "ultrabullet"
    for name in ("bullet", "blitz", "rapid", "classical"):
        if name in s:
            return name

    est: Optional[float] = None
    m_plus = _TC_PLUS_RE.match(s)
    if m_plus:
        est = float(m_plus.group(1)) * 60.0 + 40.0 * float(m_plus.group(2))
    else:
        m_sec = _TC_SECS_RE.match(s)
        if m_sec:
            est = float(m_sec.group(1))

    if est is None:
        return "unknown"
    if est < 30.0:
        return "ultrabullet"
    if est < 180.0:
        return "bullet"
    if est < 480.0:
        return "blitz"
    if est < 1500.0:
        return "rapid"
    return "classical"


def resolve_record_speeds(records: Iterable[GameRecord]) -> Dict[str, str]:
    """Map ``record.game_id -> speed_category`` with berserked-session normalization.

    Older records saved ``self_initial_time`` after berserking (e.g. ``'90s'``
    in a 3-minute ``'180s'`` Blitz arena). If a session contains games at
    ``2 * t`` (within 2s) in the same ``(site, account)``, treat the halved
    games as belonging to the un-berserked speed category.
    """
    rec_list = list(records)
    session_secs: Dict[Tuple[str, str, str], set] = {}
    for rec in rec_list:
        if rec.session_dir:
            sec = _parse_tc_initial_seconds(rec.time_control)
            if sec is not None:
                key = (rec.site, rec.account, rec.session_dir)
                session_secs.setdefault(key, set()).add(round(sec))

    out: Dict[str, str] = {}
    for rec in rec_list:
        speed = classify_speed_category(rec.time_control)
        if rec.session_dir:
            sec = _parse_tc_initial_seconds(rec.time_control)
            if sec is not None:
                siblings = session_secs.get((rec.site, rec.account, rec.session_dir), set())
                doubled = round(sec * 2.0)
                if any(abs(s - doubled) <= 2 for s in siblings):
                    speed = classify_speed_category(f"{int(doubled)}s")
        out[rec.game_id] = speed
    return out


def infer_rating_deltas(records: List[GameRecord]) -> None:
    """Fill ``rating_delta`` (and ``result`` when unknown) from immediately consecutive games
    within the same ``(site, account, speed_category)`` rating pool."""
    speeds = resolve_record_speeds(records)
    last_by_bucket: Dict[Tuple[str, str, str], GameRecord] = {}
    for rec in records:
        bucket = (rec.site, rec.account, speeds.get(rec.game_id, "unknown"))
        prev = last_by_bucket.get(bucket)
        if (
            prev is not None
            and prev.rating_delta is None
            and prev.self_rating is not None
            and rec.self_rating is not None
        ):
            delta = rec.self_rating - prev.self_rating
            if abs(delta) <= MAX_PLAUSIBLE_RATING_DELTA:
                prev.rating_delta = delta
                if prev.result == "unknown":
                    if delta > 0:
                        prev.result = "win"
                        prev.result_source = "rating_delta"
                    elif delta < 0:
                        prev.result = "loss"
                        prev.result_source = "rating_delta"
        # Always advance bucket pointer so an unrated gap doesn't attribute a
        # multi-game rating swing to a single earlier game.
        last_by_bucket[bucket] = rec


def record_completed_game(
    *,
    site: str,
    account: str = "",
    playing_side: Optional[Any],
    started_at: Optional[float],
    ended_at: Optional[float] = None,
    time_control: str = "",
    self_rating: Optional[int] = None,
    opp_rating: Optional[int] = None,
    signal: Optional[Any] = None,
    final_fen: str = "",
    bot_moves: int = 0,
    caps_lock_used: bool = False,
    resigned_by_bot: bool = False,
    session_dir: str = "",
    base_initial_time: Optional[float] = None,
    self_initial_time: Optional[float] = None,
    opp_initial_time: Optional[float] = None,
    increment_seconds: Optional[int] = None,
    self_berserk: bool = False,
    opp_berserk: bool = False,
    arena: bool = False,
    history_file: Path = DEFAULT_HISTORY_FILE,
    extra_profile_dirs: Iterable[str] = (),
) -> GameRecord:
    """Build, enrich with local Chrome URL if available, and persist a GameRecord."""
    now = ended_at if ended_at is not None else time.time()
    start_ts = started_at if started_at is not None else now
    result, result_source = interpret_game_result(
        playing_side=playing_side,
        signal=signal,
        final_fen=final_fen,
        resigned_by_bot=resigned_by_bot,
    )
    end_method = getattr(signal, "method", "") or ""
    end_detail = signal.describe() if signal is not None and hasattr(signal, "describe") else ""

    from common.version_info import get_bot_version_info

    ver = get_bot_version_info()
    rec = GameRecord(
        game_id=uuid.uuid4().hex[:12],
        started_at=float(start_ts),
        ended_at=float(now),
        site=site or "lichess",
        account=str(account or "").strip(),
        side=_normalize_side(playing_side),
        time_control=time_control,
        self_rating=int(self_rating) if self_rating is not None else None,
        opp_rating=int(opp_rating) if opp_rating is not None else None,
        result=result,
        result_source=result_source,
        end_method=end_method,
        end_detail=end_detail,
        bot_moves=int(bot_moves),
        caps_lock_used=bool(caps_lock_used),
        resigned_by_bot=bool(resigned_by_bot),
        final_fen=final_fen or "",
        session_dir=str(session_dir or ""),
        git_commit=str(ver.get("git_commit", "")),
        git_dirty=bool(ver.get("git_dirty", False)),
        base_initial_time=int(round(base_initial_time)) if base_initial_time is not None else None,
        self_initial_time=int(round(self_initial_time)) if self_initial_time is not None else None,
        opp_initial_time=int(round(opp_initial_time)) if opp_initial_time is not None else None,
        increment_seconds=int(increment_seconds) if increment_seconds is not None else None,
        self_berserk=bool(self_berserk),
        opp_berserk=bool(opp_berserk),
        arena=bool(arena),
    )

    try:
        visits = read_local_chrome_game_urls(
            history_paths=default_chrome_history_paths(extra_profile_dirs),
            since_unix=start_ts - 60.0,
        )
        rec.url = match_url_for_game(rec, visits)
    except Exception:
        pass

    append_game_record(rec, history_file=history_file)
    return rec
