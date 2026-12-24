"""Load past games and reconstruct position/move sequences from local logs.

Reads 100% locally from ``logs/game_history.jsonl`` and
``logs/sessions/<session>/client.log`` + ``engine.log``.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import chess

from common.game_history import GameRecord, load_game_history
from common.game_reconcile import _match_block, _split_blocks, load_session_games
from models.history import move_dict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOGS_DIR = REPO_ROOT / "logs"

_FEN_LIST_RE = re.compile(r"'fens': (\[[^\]]*\])")
_MOVE_MADE_RE = re.compile(r"'move_made': '([a-h][1-8][a-h][1-8][qrbn]?)'")
_BOOK_FAST_RE = re.compile(r"Opening book fast path: playing ([a-h][1-8][a-h][1-8][qrbn]?) ")
_SIDE_BOOL_RE = re.compile(r"'side': (True|False)")


@dataclass
class LogGameSummary:
    """Metadata for a past game selectable in the Model Explorer."""

    source: str  # "history" | "session"
    session_dir: Path
    game_number: int | None = None
    started_at: float = 0.0
    site: str = ""
    side: str = "unknown"
    result: str = "unknown"
    time_control: str = ""
    bot_moves: int = 0
    self_rating: int | None = None
    opp_rating: int | None = None
    final_fen: str = ""
    game_id: str = ""

    @property
    def label(self) -> str:
        parts: list[str] = []
        if self.started_at > 0:
            parts.append(datetime.fromtimestamp(self.started_at).strftime("%Y-%m-%d %H:%M"))
        else:
            parts.append(self.session_dir.name)
        if self.game_number is not None:
            parts.append(f"G{self.game_number}")
        if self.site:
            parts.append(self.site)
        if self.side and self.side != "unknown":
            parts.append(self.side.capitalize())
        if self.result and self.result != "unknown":
            parts.append(self.result.capitalize())
        if self.time_control:
            parts.append(self.time_control)
        if self.bot_moves > 0:
            parts.append(f"{self.bot_moves}m")
        return " · ".join(parts)


@dataclass
class ReconstructedStep:
    """One position along a reconstructed logged game."""

    index: int
    fen: str
    move_san: str = ""
    move_uci: str = ""
    linked_from_prev: bool = False
    bot_move_uci: str = ""
    bot_move_san: str = ""


@dataclass
class ReconstructedGame:
    """A full sequence of positions reconstructed from a session's logs."""

    summary: LogGameSummary
    steps: list[ReconstructedStep] = field(default_factory=list)

    def history_chain_for_index(
        self, idx: int
    ) -> tuple[chess.Board, list[chess.Board], list[chess.Move], list[dict[str, Any]]]:
        """Build the contiguous legal history chain ending at ``steps[idx]``.

        Walks backward while consecutive steps are linked by a single legal
        move, so even if an earlier part of the log had a scan hiccup, the
        model receives the full clean contiguous history up to ``idx``.
        """
        if not self.steps:
            raise ValueError("Reconstructed game has no positions.")
        idx = max(0, min(idx, len(self.steps) - 1))

        # Find start of the contiguous segment containing idx
        seg_start = idx
        while seg_start > 0 and self.steps[seg_start].linked_from_prev:
            seg_start -= 1

        board = chess.Board(self.steps[seg_start].fen)
        h_boards: list[chess.Board] = []
        h_moves: list[chess.Move] = []
        h_dicts: list[dict[str, Any]] = []

        for step in self.steps[seg_start + 1 : idx + 1]:
            mv = chess.Move.from_uci(step.move_uci)
            if mv not in board.legal_moves:
                # Fallback if board clocks/castling drifted slightly
                board = chess.Board(step.fen)
                h_boards.clear()
                h_moves.clear()
                h_dicts.clear()
                continue
            h_boards.append(board.copy())
            h_moves.append(mv)
            h_dicts.append(move_dict(board, mv))
            board.push(mv)

        # Ensure final board matches the recorded FEN (preserving exact turn/clocks)
        target_board = chess.Board(self.steps[idx].fen)
        if board.board_fen() == target_board.board_fen() and board.turn == target_board.turn:
            final_board = board
        else:
            final_board = target_board

        return final_board, h_boards, h_moves, h_dicts

    def fens_sequence_for_index(self, idx: int, max_history: int = 8) -> list[str]:
        """Return contiguous FENs (oldest -> newest) ending at ``steps[idx]``."""
        if not self.steps:
            return []
        idx = max(0, min(idx, len(self.steps) - 1))
        seg_start = idx
        while (
            seg_start > 0
            and (idx - seg_start) < max_history
            and self.steps[seg_start].linked_from_prev
        ):
            seg_start -= 1
        return [s.fen for s in self.steps[seg_start : idx + 1]]


def discover_logged_sessions(logs_dir: Path | None = None) -> list[Path]:
    """Return session directories under ``logs/sessions/`` ordered newest first."""
    base = Path(logs_dir) if logs_dir is not None else DEFAULT_LOGS_DIR
    sessions_dir = base / "sessions"
    if not sessions_dir.is_dir():
        return []
    out: list[Path] = []
    for entry in sorted(sessions_dir.iterdir(), reverse=True):
        if entry.is_dir() and (
            (entry / "client.log").is_file() or (entry / "engine.log").is_file()
        ):
            out.append(entry)
    return out


def list_past_games(
    logs_dir: Path | None = None,
    session_dir: Path | None = None,
) -> list[LogGameSummary]:
    """List selectable past games from ``game_history.jsonl`` or a specific session.

    When ``session_dir`` is ``None``, returns all games from
    ``logs/game_history.jsonl`` (newest first) whose session log directory
    exists. When ``session_dir`` is given, lists every ``GAME N`` block in that
    session's logs, enriched with any matching ``GameRecord`` metadata.
    """
    base = Path(logs_dir) if logs_dir is not None else DEFAULT_LOGS_DIR
    history_file = base / "game_history.jsonl"
    records: list[GameRecord] = []
    if history_file.is_file():
        records = load_game_history(history_file=history_file, enrich_urls=False)

    if session_dir is not None:
        sd = Path(session_dir)
        logged = load_session_games(sd)
        # Match GameRecords belonging to this session
        sess_recs = [
            r for r in records if r.session_dir and Path(r.session_dir).name == sd.name
        ]
        rec_by_num: dict[int, GameRecord] = {}
        for r in sess_recs:
            matched = _match_block(logged, r)
            if matched is not None and matched.number not in rec_by_num:
                rec_by_num[matched.number] = r

        summaries: list[LogGameSummary] = []
        for num in sorted(logged.keys(), reverse=True):
            lg = logged[num]
            rec = rec_by_num.get(num)
            if rec is not None:
                summaries.append(
                    LogGameSummary(
                        source="session",
                        session_dir=sd,
                        game_number=num,
                        started_at=rec.started_at,
                        site=rec.site,
                        side=rec.side,
                        result=rec.result,
                        time_control=rec.time_control,
                        bot_moves=rec.bot_moves or len(lg.engine_moves),
                        self_rating=rec.self_rating,
                        opp_rating=rec.opp_rating,
                        final_fen=rec.final_fen,
                        game_id=rec.game_id,
                    )
                )
            else:
                summaries.append(
                    LogGameSummary(
                        source="session",
                        session_dir=sd,
                        game_number=num,
                        started_at=lg.wall or 0.0,
                        side=lg.side or "unknown",
                        bot_moves=len(lg.engine_moves) or len(lg.client_moves),
                        self_rating=lg.self_rating,
                        opp_rating=lg.opp_rating,
                    )
                )
        return summaries

    # All history mode: newest first
    summaries = []
    for rec in reversed(records):
        sd = Path(rec.session_dir) if rec.session_dir else None
        if sd is None or not sd.is_dir():
            # Try matching by folder name under logs_dir/sessions
            if rec.session_dir:
                alt = base / "sessions" / Path(rec.session_dir).name
                sd = alt if alt.is_dir() else None
        if sd is None or not sd.is_dir():
            continue
        if not ((sd / "client.log").is_file() or (sd / "engine.log").is_file()):
            continue
        summaries.append(
            LogGameSummary(
                source="history",
                session_dir=sd,
                game_number=None,
                started_at=rec.started_at,
                site=rec.site,
                side=rec.side,
                result=rec.result,
                time_control=rec.time_control,
                bot_moves=rec.bot_moves,
                self_rating=rec.self_rating,
                opp_rating=rec.opp_rating,
                final_fen=rec.final_fen,
                game_id=rec.game_id,
            )
        )
    return summaries


def stitch_fen_windows(windows: list[list[str]]) -> list[str]:
    """Stitch overlapping sliding FEN windows into one chronological sequence."""
    chain: list[str] = []
    bfens: list[str] = []

    for window in windows:
        cleaned = [f.strip() for f in window if isinstance(f, str) and f.strip()]
        if not cleaned:
            continue
        w_bfens = [f.split()[0] for f in cleaned]
        if not chain:
            chain.extend(cleaned)
            bfens.extend(w_bfens)
            continue

        # Find the longest overlap where suffix of accumulated bfens matches prefix of w_bfens
        max_ov = min(len(bfens), len(w_bfens))
        ov = 0
        for k in range(max_ov, 0, -1):
            if bfens[-k:] == w_bfens[:k]:
                ov = k
                break
        if ov > 0:
            chain.extend(cleaned[ov:])
            bfens.extend(w_bfens[ov:])
        elif w_bfens[-1] in bfens[-8:]:
            # Already covered by the tail of the chain
            continue
        else:
            chain.extend(cleaned)
            bfens.extend(w_bfens)

    return chain


def _extract_fen_windows(lines: list[str]) -> list[list[str]]:
    windows: list[list[str]] = []
    for line in lines:
        m = _FEN_LIST_RE.search(line)
        if not m:
            continue
        try:
            parsed = ast.literal_eval(m.group(1))
        except Exception:
            continue
        if isinstance(parsed, list) and parsed:
            windows.append([str(x) for x in parsed])
    return windows


def _extract_engine_moves_by_board_fen(lines: list[str]) -> dict[str, str]:
    """Map ``(board_fen, turn)`` key to the UCI move the engine chose there."""
    last_fen_key: str | None = None
    out: dict[str, str] = {}
    for line in lines:
        m_fen = _FEN_LIST_RE.search(line)
        if m_fen:
            try:
                parsed = ast.literal_eval(m_fen.group(1))
            except Exception:
                parsed = None
            if isinstance(parsed, list) and parsed:
                parts = str(parsed[-1]).split()
                if len(parts) >= 2:
                    last_fen_key = f"{parts[0]} {parts[1]}"
        m_mv = _MOVE_MADE_RE.search(line) or _BOOK_FAST_RE.search(line)
        if m_mv and last_fen_key is not None:
            out[last_fen_key] = m_mv.group(1)
            last_fen_key = None
    return out


def _infer_bot_turn(summary: LogGameSummary, c_lines: list[str], e_lines: list[str]) -> bool | None:
    if summary.side == "white":
        return chess.WHITE
    if summary.side == "black":
        return chess.BLACK
    for lines in (e_lines, c_lines):
        for line in lines:
            m = _SIDE_BOOL_RE.search(line)
            if m:
                return chess.WHITE if m.group(1) == "True" else chess.BLACK
    return None


def _resolve_game_number(summary: LogGameSummary) -> int | None:
    if summary.game_number is not None:
        return summary.game_number

    logged = load_session_games(summary.session_dir)
    if not logged:
        return None

    # 1. Match by wall-clock timestamp
    if summary.started_at > 0:
        dummy_rec = GameRecord(
            game_id=summary.game_id,
            started_at=summary.started_at,
            ended_at=summary.started_at,
        )
        matched = _match_block(logged, dummy_rec)
        if matched is not None:
            return matched.number

    # 2. Fallback: match by final_fen board placement in client/engine logs
    if summary.final_fen:
        target_bfen = summary.final_fen.split()[0]
        for log_name in ("client.log", "engine.log"):
            p = summary.session_dir / log_name
            if not p.is_file():
                continue
            blocks = _split_blocks(p.read_text(errors="replace").splitlines())
            for num, lines in blocks.items():
                if any(target_bfen in line for line in lines):
                    return num

    return None


def _find_linking_move(prev_board: chess.Board, next_board: chess.Board) -> chess.Move | None:
    target_bfen = next_board.board_fen()
    for mv in prev_board.legal_moves:
        b2 = prev_board.copy()
        b2.push(mv)
        if b2.board_fen() == target_bfen:
            return mv
    return None


def load_logged_game(summary: LogGameSummary) -> ReconstructedGame:
    """Reconstruct the full position & move sequence for a logged game."""
    game_num = _resolve_game_number(summary)
    if game_num is None:
        raise ValueError(
            f"Could not locate GAME block in {summary.session_dir.name} for {summary.label}"
        )

    client_path = summary.session_dir / "client.log"
    engine_path = summary.session_dir / "engine.log"

    client_blocks = (
        _split_blocks(client_path.read_text(errors="replace").splitlines())
        if client_path.is_file()
        else {}
    )
    engine_blocks = (
        _split_blocks(engine_path.read_text(errors="replace").splitlines())
        if engine_path.is_file()
        else {}
    )

    c_lines = client_blocks.get(game_num, [])
    e_lines = engine_blocks.get(game_num, [])

    # Prefer client.log windows (captures every ply including opponent moves & premoves),
    # falling back to engine.log windows if client.log has none.
    windows = _extract_fen_windows(c_lines) if c_lines else []
    if not windows and e_lines:
        windows = _extract_fen_windows(e_lines)

    stitched = stitch_fen_windows(windows)
    if not stitched and summary.final_fen:
        stitched = [summary.final_fen]
    if not stitched:
        raise ValueError(
            f"No board positions found in logs for Game {game_num} ({summary.session_dir.name})"
        )

    # Extract bot moves chosen by engine/client (keyed by "board_fen turn")
    bot_moves_map = _extract_engine_moves_by_board_fen(c_lines)
    bot_moves_map.update(_extract_engine_moves_by_board_fen(e_lines))
    bot_turn = _infer_bot_turn(summary, c_lines, e_lines)

    steps: list[ReconstructedStep] = []
    prev_board: chess.Board | None = None
    for idx, fen in enumerate(stitched):
        try:
            board = chess.Board(fen)
        except ValueError:
            continue

        move_san = ""
        move_uci = ""
        linked = False
        if prev_board is not None:
            mv = _find_linking_move(prev_board, board)
            if mv is not None:
                move_san = prev_board.san(mv)
                move_uci = mv.uci()
                linked = True

        parts = board.fen().split()
        key = f"{parts[0]} {parts[1]}" if len(parts) >= 2 else ""
        bot_uci = bot_moves_map.get(key, "")
        bot_san = ""
        if bot_uci:
            try:
                bmv = chess.Move.from_uci(bot_uci)
                if bmv in board.legal_moves:
                    bot_san = board.san(bmv)
            except ValueError:
                bot_uci = ""

        steps.append(
            ReconstructedStep(
                index=len(steps),
                fen=board.fen(),
                move_san=move_san,
                move_uci=move_uci,
                linked_from_prev=linked,
                bot_move_uci=bot_uci,
                bot_move_san=bot_san,
            )
        )
        prev_board = board

    # Fill bot_move on every bot-to-move position whose next ply is linked
    # (covers opening-book fast-path moves, ponder hits, and premoves that
    # bypass a full engine turn).
    if bot_turn is not None:
        for i in range(len(steps) - 1):
            if steps[i].bot_move_san:
                continue
            nxt = steps[i + 1]
            if not nxt.linked_from_prev or not nxt.move_san:
                continue
            try:
                if chess.Board(steps[i].fen).turn == bot_turn:
                    steps[i].bot_move_uci = nxt.move_uci
                    steps[i].bot_move_san = nxt.move_san
            except ValueError:
                continue

    resolved_summary = LogGameSummary(
        source=summary.source,
        session_dir=summary.session_dir,
        game_number=game_num,
        started_at=summary.started_at,
        site=summary.site,
        side=summary.side,
        result=summary.result,
        time_control=summary.time_control,
        bot_moves=summary.bot_moves,
        self_rating=summary.self_rating,
        opp_rating=summary.opp_rating,
        final_fen=summary.final_fen,
        game_id=summary.game_id,
    )
    return ReconstructedGame(summary=resolved_summary, steps=steps)
