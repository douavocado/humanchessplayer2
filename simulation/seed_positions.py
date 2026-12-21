"""Sample real human game prefixes for semi-off-policy branch rollouts.

Instead of always starting simulated games from move 1 (which can drift into a
bot-vs-bot self-play echo chamber), ``sample_human_prefixes`` extracts real
human opening/middlegame prefixes (move list + exact remaining clocks) from a
corpus PGN. ``GameRunner.play_game(..., prefix=...)`` then continues closed-loop
play from that exact position and clock state.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import chess

from cheat_detection.pgn_loader import check_time_control, iter_games


@dataclass
class GamePrefix:
    """Real human moves and clocks from move 1 up to ``branch_ply``."""

    moves_uci: list[str]
    clocks_after: list[float]
    branch_ply: int
    source_white: str = "?"
    source_black: str = "?"
    source_white_elo: int | None = None
    source_black_elo: int | None = None


def sample_human_prefixes(
    pgn_path: str,
    count: int,
    *,
    rating_band: tuple[int, int] | None = (2500, 2800),
    initial_time: float = 60.0,
    strict_tc: bool = True,
    branch_ply_range: tuple[int, int] = (16, 36),
    min_remaining_plies: int = 6,
    min_clock_secs: float = 12.0,
    seed: int = 0,
) -> list[GamePrefix]:
    """Stream ``pgn_path`` and collect up to ``count`` valid human prefixes.

    A game qualifies if:
    - Its time control matches ``initial_time`` (when ``strict_tc``).
    - At least one player (or both, if both Elos present) lies in ``rating_band``
      (when ``rating_band`` is set).
    - It has enough plies and valid ``clock_after`` tags up to the chosen
      ``branch_ply``, with both sides still above ``min_clock_secs``.
    """
    rng = random.Random(seed)
    lo_ply, hi_ply = branch_ply_range
    if lo_ply < 2 or hi_ply < lo_ply:
        raise ValueError(
            f"Invalid branch_ply_range={branch_ply_range!r}; expected 2 <= min <= max."
        )

    prefixes: list[GamePrefix] = []
    for game in iter_games(pgn_path):
        if len(prefixes) >= count:
            break
        if not check_time_control(game, initial_time, strict=strict_tc):
            continue
        if rating_band is not None:
            r_lo, r_hi = rating_band
            w_ok = game.white_elo is not None and r_lo <= game.white_elo <= r_hi
            b_ok = game.black_elo is not None and r_lo <= game.black_elo <= r_hi
            if not (w_ok and b_ok):
                continue

        max_valid = len(game.moves) - min_remaining_plies
        if max_valid < lo_ply:
            continue
        target_ply = rng.randint(lo_ply, min(hi_ply, max_valid))

        # Verify legality and clock presence across the prefix.
        board = chess.Board()
        moves_uci: list[str] = []
        clocks_after: list[float] = []
        last_clock = {chess.WHITE: float(initial_time), chess.BLACK: float(initial_time)}
        ok = True
        for rec in game.moves[:target_ply]:
            mv = chess.Move.from_uci(rec.move_uci)
            if mv not in board.legal_moves or rec.clock_after is None:
                ok = False
                break
            board.push(mv)
            moves_uci.append(rec.move_uci)
            clocks_after.append(float(rec.clock_after))
            last_clock[rec.mover] = float(rec.clock_after)

        if not ok or board.is_game_over(claim_draw=True):
            continue
        if (
            last_clock[chess.WHITE] < min_clock_secs
            or last_clock[chess.BLACK] < min_clock_secs
        ):
            continue

        prefixes.append(
            GamePrefix(
                moves_uci=moves_uci,
                clocks_after=clocks_after,
                branch_ply=target_ply,
                source_white=game.white,
                source_black=game.black,
                source_white_elo=game.white_elo,
                source_black_elo=game.black_elo,
            )
        )

    return prefixes
