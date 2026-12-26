"""Clock-state conditions shared by live play, simulation and analysis.

Behavioural levers key off the situation on the board -- especially the current
clocks -- rather than the nominal time control.  A 60+0 game that has reached a
5s-vs-5s scramble late in the game is treated differently from a 15+0 game that
starts with 15s for ~37 moves left: the low-time threshold scales with the
expected number of moves left in the game (estimated from current move number
and the fitted expected game length for the starting clock).
"""
from __future__ import annotations

from typing import Any

from common.constants import (
    TIME_SCRAMBLE_EXPECTED_MOVES_BASE,
    TIME_SCRAMBLE_EXPECTED_MOVES_CAP_SECONDS,
    TIME_SCRAMBLE_EXPECTED_MOVES_SLOPE,
    TIME_SCRAMBLE_MAX_BOTH_CLOCKS_SECONDS,
    TIME_SCRAMBLE_MIN_THRESHOLD_SECONDS,
)


def is_ultrabullet_time_control(engine_or_info: Any) -> bool:
    """True for Lichess UltraBullet-class controls
    (estimated duration = initial + 40*increment < 30s).

    Uses the starting clock (``base_initial_time`` before any berserk halving)
    rather than the current clock, so this is a time-control property and not a
    scramble-condition check.  Increment is optional and defaults to 0 when
    the caller's info dict does not carry it.
    """
    info = (
        engine_or_info
        if isinstance(engine_or_info, dict)
        else (getattr(engine_or_info, "input_info", None) or {})
    )
    initial = info.get("base_initial_time") or info.get("self_initial_time")
    try:
        initial_f = float(initial)
    except (TypeError, ValueError):
        return False
    if initial_f <= 0:
        return False
    try:
        increment_f = float(info.get("increment_seconds") or 0.0)
    except (TypeError, ValueError):
        increment_f = 0.0
    return initial_f + 40.0 * increment_f < 30.0


def _last_clock(info: dict[str, Any], key: str) -> float | None:
    clocks = info.get(key) or []
    if not clocks:
        return None
    try:
        return float(clocks[-1])
    except (TypeError, ValueError):
        return None


def own_opp_clocks(engine_or_info: Any) -> tuple[float | None, float | None]:
    """Return ``(own_clock, opp_clock)`` from an Engine or info dictionary."""
    if isinstance(engine_or_info, dict):
        info = engine_or_info
    else:
        info = getattr(engine_or_info, "input_info", None) or {}
    return _last_clock(info, "self_clock_times"), _last_clock(info, "opp_clock_times")


def _current_ply(engine_or_info: Any, info: dict[str, Any]) -> int:
    """Current ply estimate, preferring the input FEN history when present."""
    fens = info.get("fens") or []
    if fens:
        try:
            parts = str(fens[-1]).split()
            if len(parts) >= 6 and parts[5].lstrip("-").isdigit():
                fullmove = max(1, int(parts[5]))
                side = parts[1] if len(parts) > 1 else "w"
                return max(0, (fullmove - 1) * 2 + (0 if side == "w" else 1))
        except (TypeError, ValueError, IndexError):
            pass
    board = getattr(engine_or_info, "current_board", None)
    if board is not None:
        try:
            return max(0, int(board.ply()))
        except Exception:
            pass
    return 0


def expected_total_fullmoves(initial_time: float | None) -> float:
    """Fitted expected game length (fullmoves/side) for a starting clock."""
    init = 15.0 if initial_time is None else float(initial_time)
    init = min(max(init, 15.0), TIME_SCRAMBLE_EXPECTED_MOVES_CAP_SECONDS)
    return TIME_SCRAMBLE_EXPECTED_MOVES_BASE + TIME_SCRAMBLE_EXPECTED_MOVES_SLOPE * (init - 15.0)


def expected_moves_left(engine_or_info: Any) -> float:
    """Expected fullmoves remaining, from current ply and starting clock."""
    info = (
        engine_or_info
        if isinstance(engine_or_info, dict)
        else (getattr(engine_or_info, "input_info", None) or {})
    )
    init = info.get("base_initial_time") or info.get("self_initial_time") or 60.0
    try:
        total = expected_total_fullmoves(float(init))
    except (TypeError, ValueError):
        total = expected_total_fullmoves(60.0)
    ply = _current_ply(engine_or_info, info)
    fullmove_now = 1.0 + ply / 2.0
    return max(1.0, total - fullmove_now + 1.0)


def time_scramble_threshold_seconds(engine_or_info: Any) -> float:
    """Dynamic low-clock threshold for the both-sides time-scramble condition.

    Anchored to ``TIME_SCRAMBLE_MAX_BOTH_CLOCKS_SECONDS`` at move 1 for a 15+0
    game and decays linearly with the expected number of moves left; clamped to
    a small floor so flag-race scrambles still count as scrambles.
    """
    info = (
        engine_or_info
        if isinstance(engine_or_info, dict)
        else (getattr(engine_or_info, "input_info", None) or {})
    )
    init = info.get("base_initial_time") or info.get("self_initial_time") or 60.0
    try:
        init_f = float(init)
    except (TypeError, ValueError):
        init_f = 60.0
    total = expected_total_fullmoves(init_f)
    ply = _current_ply(engine_or_info, info)
    moves_left = max(1.0, total - ply / 2.0)
    anchor_left = max(1.0, total)
    thresh = TIME_SCRAMBLE_MAX_BOTH_CLOCKS_SECONDS * (moves_left / anchor_left)
    return max(TIME_SCRAMBLE_MIN_THRESHOLD_SECONDS, min(TIME_SCRAMBLE_MAX_BOTH_CLOCKS_SECONDS, thresh))


def is_time_scramble_frenzy(
    engine_or_info: Any,
    *,
    max_clock: float | None = None,
) -> bool:
    """True when *both* players are in a low-clock scramble.

    Uses current clocks and the move-scaled threshold; missing clock data is
    treated as "not in scramble" so unit tests / offline snapshots without
    clocks stay on the normal branch.
    """
    own, opp = own_opp_clocks(engine_or_info)
    if own is None or opp is None:
        return False
    threshold = time_scramble_threshold_seconds(engine_or_info)
    if max_clock is not None:
        threshold = min(threshold, float(max_clock))
    return own <= threshold and opp <= threshold


def scramble_urgency(
    engine_or_info: Any,
    *,
    max_clock: float = 12.0,
    floor_clock: float = 1.0,
) -> float:
    """0..1 urgency for low-time tactical heuristics.

    Gates on *opponent* low clock (the target of a practical gamble) inside the
    move-scaled both-sides scramble window.  Returns 0 outside the window and a
    ramp from ~0.35 at the threshold to 1.0 at ``floor_clock``.
    """
    own, opp = own_opp_clocks(engine_or_info)
    if own is None or opp is None:
        return 0.0
    if not is_time_scramble_frenzy(engine_or_info, max_clock=max_clock):
        return 0.0
    limit = min(float(max_clock), time_scramble_threshold_seconds(engine_or_info))
    if opp > limit:
        return 0.0
    span = max(limit - float(floor_clock), 1e-6)
    urgency = min(1.0, max(0.0, (limit - opp) / span))
    return 0.35 + 0.65 * urgency
