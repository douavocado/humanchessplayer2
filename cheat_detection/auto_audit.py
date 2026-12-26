"""Automatic low-priority post-game human-likeness auditor & store.

Watches ``logs/game_history.jsonl`` on 1 low-priority background thread
(``os.nice(10)``, 1 Stockfish thread, 64 MB hash), fetches & caches each
finished game's ground-truth PGN with clocks, evaluates all current human-likeness features
against the multi-factor ``ContextBaselineIndex``, and persists results to
``logs/cheat_audit.json`` so both the Controller GUI (History tab) and
Cheat Detection GUI update automatically.

Can be toggled ON/OFF live from either GUI via shared settings in
``~/.config/humanchessplayer/auto_audit.json``.
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC
from pathlib import Path

import chess
import chess.pgn

from common.game_history import (
    DEFAULT_HISTORY_FILE,
    load_game_history,
    resolve_record_speeds,
)
from common.game_history import GameRecord as HistoryRecord
from common.game_reconcile import (
    _chess_com_game_id,
    _lichess_game_id,
    fetch_chesscom_games,
    fetch_lichess_games,
)

from .config import AnalysisConfig
from .context_index import (
    DEFAULT_INDEX_PATH,
    ContextBaselineIndex,
    ensure_tc_indexed,
    normalize_effective_tc,
)
from .danger_score import (
    DEFAULT_ROLLING_WINDOW,
    GameAuditResult,
    score_game_against_index,
)
from .engine_analysis import EngineAnalyzer
from .features import (
    MoveFeatures,
    aggregate_features,
    compute_timing_sufficient_stats,
    extract_move_features,
    get_policy_model,
)
from .fetch_lichess import ndjson_game_to_pgn
from .pgn_loader import GameRecord as PgnGameRecord
from .pgn_loader import parse_game

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIT_STORE = REPO_ROOT / "logs" / "cheat_audit.json"
DEFAULT_PGN_CACHE_DIR = REPO_ROOT / "logs" / "pgn_cache"
DEFAULT_SETTINGS_PATH = Path.home() / ".config" / "humanchessplayer" / "auto_audit.json"

_STORE_LOCK = threading.Lock()

# Chess.com's public monthly game archive lags a few minutes behind a finished
# game, so a no_pgn attempt made immediately after the game can miss it. Keep
# retrying a missing PGN with exponential backoff for up to a few hours instead
# of giving up after four quick attempts (which left the just-finished game
# permanently unaudited until a manual retry).
NO_PGN_RETRY_MAX_ATTEMPTS = 24
NO_PGN_RETRY_BASE_DELAY = 20.0
NO_PGN_RETRY_MAX_DELAY = 600.0
NO_PGN_RETRY_HORIZON_SECS = 3 * 3600.0


def no_pgn_retry_delay(attempt: int) -> float:
    """Seconds to wait after the *attempt*-th (1-based) no_pgn result."""
    return min(
        NO_PGN_RETRY_MAX_DELAY,
        NO_PGN_RETRY_BASE_DELAY * (2 ** max(0, int(attempt) - 1)),
    )


@dataclass
class AutoAuditSettings:
    enabled: bool = True
    rolling_window: int = DEFAULT_ROLLING_WINDOW
    dynamic_expand_tc: bool = True

    def save(self, path: Path = DEFAULT_SETTINGS_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path = DEFAULT_SETTINGS_PATH) -> AutoAuditSettings:
        path = Path(path)
        if not path.is_file():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return cls()
        return cls(
            enabled=bool(raw.get("enabled", True)),
            rolling_window=max(2, min(200, int(raw.get("rolling_window", DEFAULT_ROLLING_WINDOW)))),
            dynamic_expand_tc=bool(raw.get("dynamic_expand_tc", True)),
        )


def load_audit_store(path: Path = DEFAULT_AUDIT_STORE) -> dict[str, GameAuditResult]:
    path = Path(path)
    if not path.is_file():
        return {}
    with _STORE_LOCK:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}
    entries = raw.get("games") if isinstance(raw, dict) and "games" in raw else raw
    if not isinstance(entries, dict):
        return {}
    out: dict[str, GameAuditResult] = {}
    for gid, d in entries.items():
        if isinstance(d, dict):
            res = GameAuditResult.from_dict(d)
            if not res.game_id:
                res.game_id = gid
            out[gid] = res
    return out


def save_audit_results(
    results: Sequence[GameAuditResult],
    path: Path = DEFAULT_AUDIT_STORE,
) -> None:
    if not results:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _STORE_LOCK:
        existing: dict[str, dict] = {}
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                gmap = raw.get("games") if isinstance(raw, dict) and "games" in raw else raw
                if isinstance(gmap, dict):
                    existing = dict(gmap)
            except (OSError, ValueError, TypeError):
                existing = {}
        for r in results:
            if r.game_id:
                existing[r.game_id] = r.to_dict()
        payload = {"version": 1, "games": existing}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)


_SUBSEC_CLK_RE = re.compile(r"\[%clk\s+\d+:\d+:\d+\.\d+\]")


def pgn_has_subsec_clocks(pgn_text: str) -> bool:
    """Return True if *pgn_text* carries fractional-second ``[%clk ...]`` tags."""
    return bool(pgn_text and _SUBSEC_CLK_RE.search(pgn_text))


def _fetch_lichess_games_cs(
    urls: Sequence[str],
    token: str | None = None,
) -> dict[str, str]:
    """Fetch Lichess games as 0.01s centisecond PGNs via NDJSON export-by-ID.

    Falls back to standard 1-second ``fetch_lichess_games`` for any IDs not
    returned by the NDJSON endpoint.
    """
    ids = list(dict.fromkeys(i for i in (_lichess_game_id(u) for u in urls) if i))
    if not ids:
        return {}

    out: dict[str, str] = {}
    tok = token or os.environ.get("LICHESS_TOKEN")
    headers = {
        "Accept": "application/x-ndjson",
        "Content-Type": "text/plain",
        "User-Agent": "humanchessplayer2-auto-audit/1.0",
    }
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    url = "https://lichess.org/api/games/export/_ids?clocks=true&evals=false&opening=false"
    for i in range(0, len(ids), 300):
        batch = ids[i : i + 300]
        try:
            req = urllib.request.Request(
                url,
                data=",".join(batch).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError):
            raw = ""
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict) or not obj.get("moves"):
                continue
            gid = str(obj.get("id") or "")
            if gid:
                out[gid] = ndjson_game_to_pgn(obj).strip() + "\n"

    missing_urls = [u for u in urls if (gid := _lichess_game_id(u)) and gid not in out]
    if missing_urls:
        fallback = fetch_lichess_games(missing_urls, token=tok)
        out.update(fallback)
    return out


def _cached_pgn_path(game_id: str, cache_dir: Path = DEFAULT_PGN_CACHE_DIR) -> Path:
    return Path(cache_dir) / f"{game_id}.pgn"


def fetch_or_load_game_pgn(
    rec: HistoryRecord,
    *,
    account_hint: str = "",
    pgn_cache_dir: Path = DEFAULT_PGN_CACHE_DIR,
    upgrade_1s_cache: bool = True,
) -> str | None:
    """Load cached PGN for *rec* or fetch from Lichess (0.01s NDJSON) / Chess.com."""
    cpath = _cached_pgn_path(rec.game_id, pgn_cache_dir)
    cached_txt = ""
    if cpath.is_file():
        cached_txt = cpath.read_text(encoding="utf-8", errors="replace").strip()
        if cached_txt:
            needs_cs_upgrade = (
                upgrade_1s_cache
                and rec.site == "lichess"
                and bool(rec.url)
                and "[%clk " in cached_txt
                and not pgn_has_subsec_clocks(cached_txt)
            )
            if not needs_cs_upgrade:
                return cached_txt

    if not rec.url:
        return cached_txt or None

    pgn_text: str | None = None
    if rec.site == "lichess":
        lid = _lichess_game_id(rec.url)
        if lid:
            fetched = _fetch_lichess_games_cs([rec.url])
            pgn_text = fetched.get(lid)
    elif rec.site == "chess_com":
        cid = _chess_com_game_id(rec.url)
        acct = (rec.account or account_hint or os.environ.get("HCP_ACCOUNT", "")).strip()
        if cid and acct:
            from datetime import datetime

            ref_dt = datetime.fromtimestamp(rec.started_at, tz=UTC)
            fetched = fetch_chesscom_games([rec.url], account=acct, now=ref_dt)
            pgn_text = fetched.get(cid)

    if pgn_text and pgn_text.strip():
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(pgn_text.strip() + "\n", encoding="utf-8")
        return pgn_text
    return cached_txt or None


def prefetch_pgns_batch(
    records: Sequence[HistoryRecord],
    *,
    account_hint: str = "",
    pgn_cache_dir: Path = DEFAULT_PGN_CACHE_DIR,
    upgrade_1s_cache: bool = True,
) -> int:
    """Batch-export missing (or 1s-cached Lichess) PGNs in minimal HTTP calls."""
    Path(pgn_cache_dir).mkdir(parents=True, exist_ok=True)
    li_missing: list[HistoryRecord] = []
    cc_missing: list[HistoryRecord] = []
    for r in records:
        if not r.url:
            continue
        cpath = _cached_pgn_path(r.game_id, pgn_cache_dir)
        if cpath.is_file():
            if upgrade_1s_cache and r.site == "lichess":
                cached_txt = cpath.read_text(encoding="utf-8", errors="replace")
                if "[%clk " in cached_txt and not pgn_has_subsec_clocks(cached_txt):
                    li_missing.append(r)
            continue
        if r.site == "lichess":
            li_missing.append(r)
        elif r.site == "chess_com":
            cc_missing.append(r)

    saved = 0
    if li_missing:
        fetched = _fetch_lichess_games_cs([r.url for r in li_missing])
        for r in li_missing:
            lid = _lichess_game_id(r.url)
            if lid and lid in fetched:
                _cached_pgn_path(r.game_id, pgn_cache_dir).write_text(
                    fetched[lid].strip() + "\n", encoding="utf-8"
                )
                saved += 1

    if cc_missing:
        by_acct: dict[str, list[HistoryRecord]] = {}
        for r in cc_missing:
            acct = (r.account or account_hint or os.environ.get("HCP_ACCOUNT", "")).strip()
            if acct:
                by_acct.setdefault(acct, []).append(r)
        for acct, grp in by_acct.items():
            fetched = fetch_chesscom_games([r.url for r in grp], account=acct)
            for r in grp:
                cid = _chess_com_game_id(r.url)
                if cid and cid in fetched:
                    _cached_pgn_path(r.game_id, pgn_cache_dir).write_text(
                        fetched[cid].strip() + "\n", encoding="utf-8"
                    )
                    saved += 1
    return saved


def _resolve_mover_color(rec: HistoryRecord, parsed: PgnGameRecord, account_hint: str = "") -> bool | None:
    if rec.side == "white":
        return chess.WHITE
    if rec.side == "black":
        return chess.BLACK
    acct = (rec.account or account_hint or "").strip().lower()
    if acct:
        if parsed.white.lower() == acct:
            return chess.WHITE
        if parsed.black.lower() == acct:
            return chess.BLACK
    return None


def _extract_side_features(
    parsed: PgnGameRecord,
    color: bool,
    analyzer: EngineAnalyzer,
    base_cfg: AnalysisConfig,
    eff_init_secs: float,
    *,
    include_timing_stats: bool = False,
) -> tuple[int, dict[str, float | None]] | tuple[int, dict[str, float | None], dict[str, object]]:
    side_cfg = replace(base_cfg, initial_time=float(eff_init_secs))
    policy_model = get_policy_model()
    mfeats: list[MoveFeatures] = []
    last_halfmove_ply: int | None = None
    last_halfmove_to_sq: int | None = None
    last_own_ply: int | None = None
    last_own_to_sq: int | None = None

    for mv in parsed.moves:
        try:
            cur_to_sq: int | None = chess.Move.from_uci(mv.move_uci).to_square
        except ValueError:
            cur_to_sq = None

        if mv.mover != color or mv.kind == "human_seed":
            last_halfmove_ply = mv.ply
            last_halfmove_to_sq = cur_to_sq
            if mv.mover == color:
                last_own_ply = mv.ply
                last_own_to_sq = cur_to_sq
            continue

        prev_opp_sq = last_halfmove_to_sq if last_halfmove_ply == mv.ply - 1 else None
        prev_own_sq = last_own_to_sq if last_own_ply == mv.ply - 2 else None

        pe = analyzer.analyse(mv.fen_before)
        if pe.candidates:
            played_cp = analyzer.eval_after_move(mv.fen_before, mv.move_uci)
            mf = extract_move_features(
                mv,
                pe,
                played_cp,
                side_cfg,
                prev_opp_to_sq=prev_opp_sq,
                prev_own_to_sq=prev_own_sq,
                policy_model=policy_model,
            )
            if mf is not None:
                mfeats.append(mf)

        last_halfmove_ply = mv.ply
        last_halfmove_to_sq = cur_to_sq
        last_own_ply = mv.ply
        last_own_to_sq = cur_to_sq

    if not mfeats:
        return (0, {}, {}) if include_timing_stats else (0, {})
    feats = aggregate_features(mfeats, side_cfg)
    if include_timing_stats:
        return len(mfeats), feats, compute_timing_sufficient_stats(mfeats, side_cfg)
    return len(mfeats), feats


def audit_single_record(
    rec: HistoryRecord,
    *,
    analyzer: EngineAnalyzer,
    index: ContextBaselineIndex,
    cfg: AnalysisConfig,
    speed: str = "unknown",
    account_hint: str = "",
    pgn_cache_dir: Path = DEFAULT_PGN_CACHE_DIR,
    dynamic_expand_tc: bool = False,
    index_path: Path = DEFAULT_INDEX_PATH,
) -> tuple[GameAuditResult, ContextBaselineIndex]:
    """Audit one GameRecord and return ``(GameAuditResult, possibly_expanded_index)``."""
    now = time.time()
    if rec.caps_lock_used:
        return (
            GameAuditResult(
                game_id=rec.game_id,
                status="manual",
                note="Caps Lock manual intervention used",
                site=rec.site,
                account=rec.account,
                speed=speed,
                self_elo=rec.self_rating,
                opp_elo=rec.opp_rating,
                n_moves=rec.bot_moves,
                audited_at=now,
            ),
            index,
        )

    if rec.result == "aborted" or (0 < rec.bot_moves < 10):
        return (
            GameAuditResult(
                game_id=rec.game_id,
                status="short",
                note=f"Aborted or <10 bot moves ({rec.bot_moves})",
                site=rec.site,
                account=rec.account,
                speed=speed,
                self_elo=rec.self_rating,
                opp_elo=rec.opp_rating,
                n_moves=rec.bot_moves,
                audited_at=now,
            ),
            index,
        )

    pgn_text = fetch_or_load_game_pgn(rec, account_hint=account_hint, pgn_cache_dir=pgn_cache_dir)
    if not pgn_text:
        return (
            GameAuditResult(
                game_id=rec.game_id,
                status="no_pgn",
                note="No matched URL or site PGN unavailable",
                site=rec.site,
                account=rec.account,
                speed=speed,
                self_elo=rec.self_rating,
                opp_elo=rec.opp_rating,
                n_moves=rec.bot_moves,
                audited_at=now,
            ),
            index,
        )

    game_obj = chess.pgn.read_game(io.StringIO(pgn_text))
    parsed = parse_game(game_obj) if game_obj is not None else None
    if parsed is None:
        return (
            GameAuditResult(
                game_id=rec.game_id,
                status="error",
                note="Could not parse site PGN",
                site=rec.site,
                account=rec.account,
                speed=speed,
                audited_at=now,
            ),
            index,
        )

    color = _resolve_mover_color(rec, parsed, account_hint=account_hint)
    if color is None:
        return (
            GameAuditResult(
                game_id=rec.game_id,
                status="error",
                note="Could not determine bot side in PGN",
                site=rec.site,
                account=rec.account,
                speed=speed,
                audited_at=now,
            ),
            index,
        )

    # Prefer PGN's exact ratings & berserk clocks, falling back to local GameRecord fields.
    pgn_self_elo = parsed.white_elo if color == chess.WHITE else parsed.black_elo
    pgn_opp_elo = parsed.black_elo if color == chess.WHITE else parsed.white_elo
    self_elo = pgn_self_elo if pgn_self_elo is not None else rec.self_rating
    opp_elo = pgn_opp_elo if pgn_opp_elo is not None else rec.opp_rating

    eff_init = parsed.effective_initial_time(color)
    if eff_init is None and rec.self_initial_time is not None:
        eff_init = float(rec.self_initial_time)
    eff_inc = parsed.effective_increment(color)
    if eff_inc is None and rec.increment_seconds is not None:
        eff_inc = int(rec.increment_seconds)

    b_mode = parsed.berserk_mode(color)
    if b_mode == "equal_clock" and (rec.self_berserk or rec.opp_berserk):
        if rec.self_berserk and rec.opp_berserk:
            b_mode = "both_berserk"
        elif rec.self_berserk:
            b_mode = "self_berserk"
        else:
            b_mode = "opp_berserk"

    eff_tc = normalize_effective_tc(eff_init, eff_inc, rec.time_control or parsed.time_control)
    eff_secs = float(eff_init) if eff_init is not None else float(eff_tc.split("+", 1)[0])

    if dynamic_expand_tc and not index.has_tc(eff_tc, min_units=40):
        index = ensure_tc_indexed(index, eff_tc, cfg=cfg, index_path=index_path)

    n_moves, feats, timing_stats = _extract_side_features(
        parsed, color, analyzer, cfg, eff_secs, include_timing_stats=True
    )
    analyzer.flush()

    baseline_site = (
        "lichess_cs" if (rec.site == "lichess" and pgn_has_subsec_clocks(pgn_text)) else rec.site
    )
    res = score_game_against_index(
        index=index,
        game_id=rec.game_id,
        features=feats,
        n_moves=n_moves,
        effective_tc=eff_tc,
        berserk_mode=b_mode,
        self_elo=self_elo,
        opp_elo=opp_elo,
        site=rec.site,
        baseline_site=baseline_site,
        account=rec.account or (parsed.white if color == chess.WHITE else parsed.black),
        speed=speed,
        timing_stats=timing_stats,
        audited_at=now,
    )
    return res, index


def audit_records_batch(
    records: Sequence[HistoryRecord],
    *,
    index_path: Path = DEFAULT_INDEX_PATH,
    audit_store: Path = DEFAULT_AUDIT_STORE,
    pgn_cache_dir: Path = DEFAULT_PGN_CACHE_DIR,
    account_hint: str = "",
    threads: int = 1,
    dynamic_expand_tc: bool = True,
    force: bool = False,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> list[GameAuditResult]:
    """Audit a batch of HistoryRecords sequentially on low-overhead EngineAnalyzer."""
    existing = {} if force else load_audit_store(audit_store)
    todo = [
        r for r in records
        if r.game_id not in existing or existing[r.game_id].status == "no_pgn"
    ]
    if not todo:
        return []

    speeds = resolve_record_speeds(records)
    index = ContextBaselineIndex.load(index_path)
    if not index.cells:
        return []

    if on_progress is not None:
        on_progress(0, len(todo), f"Batch-fetching PGNs for {len(todo)} game(s)…")
    prefetch_pgns_batch(todo, account_hint=account_hint, pgn_cache_dir=pgn_cache_dir)

    cfg = AnalysisConfig(threads=max(1, int(threads)), hash_mb=64, workers=1)
    produced: list[GameAuditResult] = []
    with EngineAnalyzer(cfg) as analyzer:
        for i, rec in enumerate(todo):
            if on_progress is not None:
                on_progress(i, len(todo), f"Auditing {rec.url or rec.game_id} ({i + 1}/{len(todo)})")
            res, index = audit_single_record(
                rec,
                analyzer=analyzer,
                index=index,
                cfg=cfg,
                speed=speeds.get(rec.game_id, "unknown"),
                account_hint=account_hint,
                pgn_cache_dir=pgn_cache_dir,
                dynamic_expand_tc=dynamic_expand_tc,
                index_path=index_path,
            )
            produced.append(res)
            save_audit_results([res], audit_store)
        if on_progress is not None:
            on_progress(len(todo), len(todo), "Audit complete")
    return produced


class AutoAuditDaemon:
    """1-thread low-priority background post-game auditor watching game_history.jsonl."""

    def __init__(
        self,
        *,
        history_file: Path = DEFAULT_HISTORY_FILE,
        audit_store: Path = DEFAULT_AUDIT_STORE,
        index_path: Path = DEFAULT_INDEX_PATH,
        settings_path: Path = DEFAULT_SETTINGS_PATH,
        pgn_cache_dir: Path = DEFAULT_PGN_CACHE_DIR,
        get_extra_profile_dirs: Callable[[], Iterable[str]] | None = None,
        get_account: Callable[[], str] | None = None,
        on_result: Callable[[GameAuditResult], None] | None = None,
        poll_interval_sec: float = 4.5,
        post_game_grace_sec: float = 6.0,
    ) -> None:
        self.history_file = Path(history_file)
        self.audit_store = Path(audit_store)
        self.index_path = Path(index_path)
        self.settings_path = Path(settings_path)
        self.pgn_cache_dir = Path(pgn_cache_dir)
        self._get_extra_dirs = get_extra_profile_dirs or (lambda: ())
        self._get_account = get_account or (lambda: os.environ.get("HCP_ACCOUNT", "").strip())
        self._on_result = on_result
        self.poll_interval_sec = poll_interval_sec
        self.post_game_grace_sec = post_game_grace_sec

        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._busy = False
        self._status_text = "Idle"
        # game_id -> (attempts, next_retry_ts)
        self._no_pgn_retries: dict[str, tuple[int, float]] = {}

    @property
    def is_busy(self) -> bool:
        return self._busy

    @property
    def status_text(self) -> str:
        return self._status_text

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="hcp-auto-audit", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def wake(self) -> None:
        self._wake_evt.set()

    def _loop(self) -> None:
        # Lower OS scheduling priority of this thread/process if supported on Linux
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            # setpriority(PRIO_PROCESS=0, tid=0 -> current thread on Linux, prio=10)
            libc.setpriority(0, 0, 10)
        except (OSError, AttributeError):
            self._status_text = "Starting"

        index_mtime = -1.0
        index = ContextBaselineIndex()

        while not self._stop_evt.is_set():
            self._wake_evt.wait(timeout=self.poll_interval_sec)
            self._wake_evt.clear()
            if self._stop_evt.is_set():
                break

            settings = AutoAuditSettings.load(self.settings_path)
            if not settings.enabled:
                self._status_text = "Paused (Auto-Audit Off)"
                continue

            if not self.index_path.is_file() or not self.history_file.is_file():
                self._status_text = "Waiting for baseline index"
                continue

            try:
                cur_idx_mtime = self.index_path.stat().st_mtime
                if cur_idx_mtime != index_mtime or not index.cells:
                    index = ContextBaselineIndex.load(self.index_path)
                    index_mtime = cur_idx_mtime
            except (OSError, ValueError) as exc:
                self._status_text = f"Index read retry: {exc}"
                continue
            if not index.cells:
                continue

            try:
                records = load_game_history(
                    history_file=self.history_file,
                    enrich_urls=True,
                    extra_profile_dirs=list(self._get_extra_dirs()),
                )
            except (OSError, ValueError) as exc:
                self._status_text = f"History read retry: {exc}"
                continue
            if not records:
                self._status_text = "Watching (0 games)"
                continue

            audited = load_audit_store(self.audit_store)
            now = time.time()
            pending: list[HistoryRecord] = []
            # Prioritise newest finished games first so post-game feedback is immediate!
            for rec in reversed(records):
                if (now - rec.ended_at) < self.post_game_grace_sec:
                    continue
                prev = audited.get(rec.game_id)
                if prev is not None:
                    if prev.status != "no_pgn":
                        continue
                    attempts, next_ts = self._no_pgn_retries.get(rec.game_id, (0, 0.0))
                    if (
                        attempts >= NO_PGN_RETRY_MAX_ATTEMPTS
                        or now < next_ts
                        or (now - rec.ended_at) > NO_PGN_RETRY_HORIZON_SECS
                    ):
                        continue
                pending.append(rec)

            if not pending:
                self._status_text = f"Watching ({len(audited)}/{len(records)} audited)"
                continue

            # Cross-process non-blocking lock so if both Controller GUI and
            # Cheat Detection GUI are open simultaneously, only one Stockfish
            # audit pass runs at a time.
            lock_fh = self._try_acquire_lock()
            if lock_fh is None:
                self._status_text = "Synced (other GUI auditing)"
                continue

            # Process in small bursts (newest first), keeping Stockfish at 1 thread, 64 MB hash.
            speeds = resolve_record_speeds(records)
            acct = self._get_account()
            batch = pending[:8]
            prefetch_pgns_batch(batch, account_hint=acct, pgn_cache_dir=self.pgn_cache_dir)

            cfg = AnalysisConfig(threads=1, hash_mb=64, workers=1)
            self._busy = True
            try:
                with EngineAnalyzer(cfg) as analyzer:
                    for rec in batch:
                        if self._stop_evt.is_set() or not AutoAuditSettings.load(self.settings_path).enabled:
                            break
                        self._status_text = f"Auditing {rec.url or rec.game_id}…"
                        res, index = audit_single_record(
                            rec,
                            analyzer=analyzer,
                            index=index,
                            cfg=cfg,
                            speed=speeds.get(rec.game_id, "unknown"),
                            account_hint=acct,
                            pgn_cache_dir=self.pgn_cache_dir,
                            dynamic_expand_tc=settings.dynamic_expand_tc,
                            index_path=self.index_path,
                        )
                        if res.status == "no_pgn":
                            att, _ = self._no_pgn_retries.get(rec.game_id, (0, 0.0))
                            att += 1
                            self._no_pgn_retries[rec.game_id] = (
                                att,
                                time.time() + no_pgn_retry_delay(att),
                            )
                        save_audit_results([res], self.audit_store)
                        if self._on_result is not None:
                            try:
                                self._on_result(res)
                            except RuntimeError as cb_exc:
                                self._status_text = f"Callback error: {cb_exc}"
            except (OSError, ValueError, RuntimeError) as exc:
                self._status_text = f"Audit error: {exc}"
            finally:
                self._busy = False
                self._status_text = "Watching"
                self._release_lock(lock_fh)

    def _try_acquire_lock(self):
        lock_path = self.audit_store.parent / ".auto_audit.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = lock_path.open("a+", encoding="utf-8")
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            return fh
        except OSError:
            fh.close()
            return None
        return fh

    @staticmethod
    def _release_lock(fh) -> None:
        if fh is None:
            return
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except (ImportError, OSError):
            pass
        try:
            fh.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# CLI subcommand (cheat_detection.analyze auto-audit)
# ---------------------------------------------------------------------------

def add_auto_audit_args(parser) -> None:
    parser.add_argument(
        "--history",
        default=str(DEFAULT_HISTORY_FILE),
        help="path to game_history.jsonl",
    )
    parser.add_argument(
        "--store",
        default=str(DEFAULT_AUDIT_STORE),
        help="path to cheat_audit.json store",
    )
    parser.add_argument(
        "--index",
        default=str(DEFAULT_INDEX_PATH),
        help="path to context_index.json baseline grid",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=DEFAULT_ROLLING_WINDOW,
        help="rolling window size in games per pool (default 10)",
    )
    parser.add_argument(
        "--account",
        default="",
        help="Chess.com account hint when fetching Chess.com PGNs",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Stockfish threads (default 1 for low-priority background work)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-audit games already present in cheat_audit.json",
    )
    parser.add_argument(
        "--no-dynamic-tc",
        action="store_true",
        help="disable on-demand streaming expansion for unindexed time controls",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="stay running as a low-priority daemon watching game_history.jsonl",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="print current rolling danger summary without running Stockfish",
    )


def run_auto_audit_from_args(args) -> int:
    from .danger_score import compute_rolling_series, risk_tier

    hist_path = Path(args.history)
    store_path = Path(args.store)
    idx_path = Path(args.index)

    records = load_game_history(history_file=hist_path, enrich_urls=True)
    if args.watch:
        print(f"Watching {hist_path} (1 low-priority thread; Ctrl+C to stop)...", flush=True)
        daemon = AutoAuditDaemon(
            history_file=hist_path,
            audit_store=store_path,
            index_path=idx_path,
            get_account=lambda: args.account or os.environ.get("HCP_ACCOUNT", ""),
            on_result=lambda r: print(
                f"[audited] {r.game_id} ({r.site} {r.effective_tc} {r.berserk_mode}) "
                f"status={r.status} game_risk={r.game_risk}",
                flush=True,
            ),
        )
        daemon.start()
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            daemon.stop()
        return 0

    if not args.status:
        def _prog(done: int, total: int, label: str) -> None:
            print(f"  [{done}/{total}] {label}", flush=True)

        produced = audit_records_batch(
            records,
            index_path=idx_path,
            audit_store=store_path,
            account_hint=args.account,
            threads=args.threads,
            dynamic_expand_tc=not args.no_dynamic_tc,
            force=args.force,
            on_progress=_prog,
        )
        print(f"Audited {len(produced)} game(s).", flush=True)

    audits = load_audit_store(store_path)
    speeds = resolve_record_speeds(records)
    ordered = [
        (r.game_id, (r.site or "unknown", r.account or "", speeds.get(r.game_id, "unknown")))
        for r in records
    ]
    rolling = compute_rolling_series(ordered, audits, window=args.window)

    by_pool: dict[tuple[str, str, str], HistoryRecord] = {}
    for r in records:
        by_pool[(r.site or "unknown", r.account or "", speeds.get(r.game_id, "unknown"))] = r

    print(f"\nPool rolling danger summary (window={args.window}g, audited={len(audits)}/{len(records)}):")
    for (site, acct, spd), last_rec in sorted(by_pool.items()):
        snap = rolling.get(last_rec.game_id)
        if snap is None or snap.rolling_risk is None:
            print(f"  {site} ({acct or 'default'}) • {spd}: n/a")
            continue
        tells = ", ".join(f"{t.label} ({t.z:+.1f}σ)" for t in snap.top_tells[:3])
        print(
            f"  {site} ({acct or 'default'}) • {spd}: "
            f"{snap.rolling_risk:.1f}/100 ({risk_tier(snap.rolling_risk)}, n={snap.window_n}/{snap.window_target}) — {tells}"
        )
    return 0
