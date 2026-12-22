"""Glue: PGN -> engine analysis -> per-move features -> per-unit vectors.

A "unit" is one player's moves within one game. Both the human baseline and
the bot report are built from units, so they are compared on equal footing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Iterator, Optional

from .config import AnalysisConfig
from .engine_analysis import EngineAnalyzer
from .features import MoveFeatures, aggregate_features, extract_move_features
from .pgn_loader import GameRecord, check_time_control, iter_games


@dataclass
class Unit:
    player: str
    elo: Optional[int]
    n_moves: int
    features: dict[str, Optional[float]]
    opp_elo: Optional[int] = None
    effective_initial_time: Optional[float] = None
    effective_increment: Optional[int] = None
    berserk_mode: str = "equal_clock"


def _sides_of_interest(
    game: GameRecord,
    player_filter: Optional[set[str]],
    rating_band: Optional[tuple[int, int]],
    opponent_band: Optional[tuple[int, int]] = None,
    diff_range: Optional[tuple[Optional[int], Optional[int]]] = None,
) -> list[tuple[bool, str, Optional[int]]]:
    """Which (color, name, elo) sides in this game we should profile.

    All filters are mover-centric: ``rating_band`` bounds the unit's own Elo,
    ``opponent_band`` the other player's, and ``diff_range`` bounds
    (mover Elo - opponent Elo), either end open via None — e.g. (None, -200)
    keeps only players outrated by at least 200.
    """
    import chess
    out = []
    for color, name, elo, opp_elo in (
        (chess.WHITE, game.white, game.white_elo, game.black_elo),
        (chess.BLACK, game.black, game.black_elo, game.white_elo),
    ):
        if player_filter is not None and name.lower() not in player_filter:
            continue
        if rating_band is not None:
            if elo is None or not (rating_band[0] <= elo <= rating_band[1]):
                continue
        if opponent_band is not None:
            if opp_elo is None or not (opponent_band[0] <= opp_elo <= opponent_band[1]):
                continue
        if diff_range is not None:
            if elo is None or opp_elo is None:
                continue
            diff = elo - opp_elo
            lo, hi = diff_range
            if (lo is not None and diff < lo) or (hi is not None and diff > hi):
                continue
        out.append((color, name, elo))
    return out


def units_for_game(
    game: GameRecord,
    analyzer: EngineAnalyzer,
    cfg: AnalysisConfig,
    player_filter: Optional[set[str]] = None,
    rating_band: Optional[tuple[int, int]] = None,
    min_moves: int = 10,
    opponent_band: Optional[tuple[int, int]] = None,
    diff_range: Optional[tuple[Optional[int], Optional[int]]] = None,
) -> list[Unit]:
    """Analyse one game and build the qualifying Units from it."""
    import chess

    units: list[Unit] = []
    for color, name, elo in _sides_of_interest(
        game, player_filter, rating_band, opponent_band, diff_range
    ):
        opp_elo = game.black_elo if color == chess.WHITE else game.white_elo
        eff_init = game.effective_initial_time(color)
        eff_inc = game.effective_increment(color)
        b_mode = game.berserk_mode(color)
        side_cfg = (
            replace(cfg, initial_time=float(eff_init))
            if (eff_init is not None and game.did_berserk(color) and abs(float(eff_init) - float(cfg.initial_time)) > 1e-3)
            else cfg
        )
        mfeats: list[MoveFeatures] = []
        last_halfmove_ply: int | None = None
        last_halfmove_to_sq: int | None = None
        last_own_ply: int | None = None
        last_own_to_sq: int | None = None

        for rec in game.moves:
            try:
                cur_to_sq: int | None = chess.Move.from_uci(rec.move_uci).to_square
            except ValueError:
                cur_to_sq = None

            if rec.mover != color or rec.kind == "human_seed":
                last_halfmove_ply = rec.ply
                last_halfmove_to_sq = cur_to_sq
                if rec.mover == color:
                    last_own_ply = rec.ply
                    last_own_to_sq = cur_to_sq
                continue

            prev_opp_sq = (
                last_halfmove_to_sq if last_halfmove_ply == rec.ply - 1 else None
            )
            prev_own_sq = (
                last_own_to_sq if last_own_ply == rec.ply - 2 else None
            )

            pe = analyzer.analyse(rec.fen_before)
            if pe.candidates:
                played_cp = analyzer.eval_after_move(rec.fen_before, rec.move_uci)
                mf = extract_move_features(
                    rec,
                    pe,
                    played_cp,
                    side_cfg,
                    prev_opp_to_sq=prev_opp_sq,
                    prev_own_to_sq=prev_own_sq,
                )
                if mf is not None:
                    mfeats.append(mf)

            last_halfmove_ply = rec.ply
            last_halfmove_to_sq = cur_to_sq
            last_own_ply = rec.ply
            last_own_to_sq = cur_to_sq

        if len(mfeats) < min_moves:
            continue
        units.append(Unit(
            player=name,
            elo=elo,
            n_moves=len(mfeats),
            features=aggregate_features(mfeats, side_cfg),
            opp_elo=opp_elo,
            effective_initial_time=eff_init,
            effective_increment=eff_inc,
            berserk_mode=b_mode,
        ))
    return units


def iter_units(
    pgn_path: str,
    analyzer: EngineAnalyzer,
    cfg: AnalysisConfig,
    player_filter: Optional[set[str]] = None,
    rating_band: Optional[tuple[int, int]] = None,
    max_games: Optional[int] = None,
    min_moves: int = 10,
    on_progress: Optional[Callable[[int], None]] = None,
    opponent_band: Optional[tuple[int, int]] = None,
    diff_range: Optional[tuple[Optional[int], Optional[int]]] = None,
) -> Iterator[Unit]:
    """Yield a Unit for each qualifying (player, game).

    ``on_progress(games_done)`` is called after each game (and the cache is
    flushed then, for crash-resumability). Pass None to stay silent.
    """
    for gi, game in enumerate(iter_games(pgn_path, max_games=max_games)):
        if not check_time_control(game, cfg.initial_time,
                                  strict=getattr(cfg, "strict_tc", True)):
            continue
        yield from units_for_game(
            game, analyzer, cfg, player_filter, rating_band, min_moves,
            opponent_band, diff_range,
        )
        if on_progress is not None:
            analyzer.flush()
            on_progress(gi + 1)
