"""Flag-insurance / opponent-piece liquidation in winning time scrambles.

When our clock is low and decently behind the opponent's, we are decisively
ahead on the board (without an immediate M1/M2), and the opponent only has a
handful of pieces/pawns left, human bullet players switch from routine
conversion to eliminating the opponent's remaining mating material -- even
via unfavourable material trades -- so running out of time guarantees at
least a draw (bare enemy king on both Lichess and chess.com).

Shared by both move-selection paths:
  - engine_components/stockfish_move_logic.py (get_stockfish_move, appeal units)
  - engine.py (get_human_move, centipawn units)
"""
import chess
import chess.engine

from common.board_information import PIECE_VALS
from common.constants import (
    LIQUIDATE_MAX_OWN_TIME,
    LIQUIDATE_AHEAD_TIME_RATIO,
    LIQUIDATE_MIN_BEST_EVAL,
    LIQUIDATE_MIN_MATERIAL_LEAD,
    LIQUIDATE_MATE_BYPASS_MOVES,
    LIQUIDATE_MAX_OPP_PIECES,
    LIQUIDATE_HUNT_MAX_OPP_PIECES,
    LIQUIDATE_LAST_PIECE_FLOOR_LO,
    LIQUIDATE_LAST_PIECE_FLOOR_HI,
    LIQUIDATE_MULTI_PIECE_FLOOR_LO,
    LIQUIDATE_MULTI_PIECE_FLOOR_HI,
    LIQUIDATE_PROBE_DEPTH,
    LIQUIDATE_PROBE_TIME,
    LIQUIDATE_LAST_PIECE_APPEAL,
    LIQUIDATE_CAPTURE_APPEAL,
    LIQUIDATE_HUNT_ATTACK_APPEAL,
    LIQUIDATE_HUNT_APPROACH_APPEAL,
    LIQUIDATE_LAST_PIECE_CP,
    LIQUIDATE_CAPTURE_CP,
    LIQUIDATE_HUNT_ATTACK_CP,
    LIQUIDATE_HUNT_APPROACH_CP,
)
from common.utils import cap_winning_mate_score, extend_mate_score


def opp_non_king_count(board: chess.Board, side: bool) -> int:
    """Count opponent non-king pieces and pawns (mating material under FIDE/Lichess)."""
    opp_mask = board.occupied_co[not side] & ~board.kings
    return chess.popcount(opp_mask)


def material_lead(board: chess.Board, side: bool) -> float:
    """Return our non-king material advantage over the opponent in pawn units."""
    ours = 0.0
    theirs = 0.0
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        val = PIECE_VALS[pt]
        ours += val * len(board.pieces(pt, side))
        theirs += val * len(board.pieces(pt, not side))
    return ours - theirs


def liquidation_urgency(own_time: float, opp_time: float) -> float:
    """Return flag-insurance urgency in [0.0, 1.0].

    Active whenever our clock is in a scramble (<= LIQUIDATE_MAX_OWN_TIME)
    unless we are majorly up on time (own_time > LIQUIDATE_AHEAD_TIME_RATIO *
    max(opp_time, 1.0)). Scales smoothly in [0.20, 1.0] as own_time drops and
    as our clock ratio relative to the opponent worsens.
    """
    if own_time > LIQUIDATE_MAX_OWN_TIME:
        return 0.0
    eff_opp = max(float(opp_time), 1.0)
    ratio = own_time / eff_opp
    if ratio > LIQUIDATE_AHEAD_TIME_RATIO:
        return 0.0

    time_span = max(LIQUIDATE_MAX_OWN_TIME - 2.0, 1.0)
    time_factor = min(1.0, max(0.0, (LIQUIDATE_MAX_OWN_TIME - own_time) / time_span))

    ratio_span = max(LIQUIDATE_AHEAD_TIME_RATIO - 0.20, 0.1)
    rel_factor = min(1.0, max(0.0, (LIQUIDATE_AHEAD_TIME_RATIO - ratio) / ratio_span))

    urgency = 0.20 + 0.80 * (0.65 * time_factor + 0.35 * rel_factor)
    return float(min(1.0, max(0.20, urgency)))


def is_liquidation_active(board: chess.Board, own_time: float, opp_time: float,
                          best_eval: float, mate_in: int | None = None) -> float:
    """Return urgency (> 0) iff flag-insurance liquidation should apply here."""
    urgency = liquidation_urgency(own_time, opp_time)
    if urgency <= 0.0:
        return 0.0
    if best_eval < LIQUIDATE_MIN_BEST_EVAL:
        return 0.0
    if material_lead(board, board.turn) < LIQUIDATE_MIN_MATERIAL_LEAD:
        return 0.0
    if mate_in is not None and 0 < mate_in <= LIQUIDATE_MATE_BYPASS_MOVES:
        return 0.0
    opp_count = opp_non_king_count(board, board.turn)
    if opp_count < 1 or opp_count > LIQUIDATE_MAX_OPP_PIECES:
        return 0.0
    return urgency


def liquidation_eval_floors(urgency: float) -> tuple[float, float]:
    """Return (last_piece_min_eval, multi_piece_min_eval) in centipawns.

    Both floors tighten/loosen smoothly with urgency (clock pressure vs
    opponent):
    - Clearing the opponent's final piece/pawn (leaving a bare king) ramps from
      +250cp at mild urgency down to 0cp at extreme urgency (guaranteed draw).
    - Chipping away while opponent still has mating material ramps from +400cp
      down to +250cp so we always preserve a decisive winning lead.
    """
    u = min(1.0, max(0.0, urgency))
    last_floor = LIQUIDATE_LAST_PIECE_FLOOR_LO + (1.0 - u) * (
        LIQUIDATE_LAST_PIECE_FLOOR_HI - LIQUIDATE_LAST_PIECE_FLOOR_LO
    )
    multi_floor = LIQUIDATE_MULTI_PIECE_FLOOR_LO + (1.0 - u) * (
        LIQUIDATE_MULTI_PIECE_FLOOR_HI - LIQUIDATE_MULTI_PIECE_FLOOR_LO
    )
    return float(last_floor), float(multi_floor)


def probe_missing_captures(engine, board: chess.Board, existing_moves,
                           cap_winning_mate: bool = False) -> dict[str, float]:
    """Evaluate legal captures absent from the candidate pool in one fast call.

    NN top-k filtering and multipv sampling often omit intentional material
    sacrifices (e.g. Rxb7 to wipe the opponent's last pawn). Probing the
    missing legal captures at shallow depth (~5-15ms for <=4 enemy pieces)
    brings them into contention with real tactical safety evals.
    """
    sf = getattr(engine, "stockfish_engine", None)
    if sf is None:
        return {}
    missing = [
        m for m in board.legal_moves
        if board.is_capture(m) and m.uci() not in existing_moves
    ]
    if not missing:
        return {}
    try:
        res = sf.analyse(
            board,
            chess.engine.Limit(depth=LIQUIDATE_PROBE_DEPTH, time=LIQUIDATE_PROBE_TIME),
            multipv=len(missing),
            root_moves=missing,
        )
    except Exception:
        return {}

    entries = res if isinstance(res, list) else [res]
    probed = {}
    for entry in entries:
        pv = entry.get("pv")
        if not pv:
            continue
        uci = pv[0].uci()
        pov_score = entry["score"].pov(board.turn)
        raw = pov_score.score(mate_score=2500)
        if raw is None:
            continue
        score = cap_winning_mate_score(pov_score) if cap_winning_mate else extend_mate_score(raw)
        probed[uci] = score
    return probed


def score_liquidation_moves(board: chess.Board, move_evals: dict[str, float],
                            urgency: float, mode: str = "appeal") -> dict[str, float]:
    """Compute per-move flag-insurance bonuses for candidate moves.

    Args:
        board: Current position (board.turn is our side).
        move_evals: Mapping of move_uci -> post-move eval in centipawns (our POV).
        urgency: Value in (0, 1] from is_liquidation_active().
        mode: "appeal" for get_stockfish_move, "cp" for get_human_move.

    Returns:
        Dict of move_uci -> non-negative bonus (only entries with bonus > 0).
    """
    if urgency <= 0.0 or not move_evals:
        return {}

    if mode == "cp":
        last_bonus_base = LIQUIDATE_LAST_PIECE_CP
        cap_bonus_base = LIQUIDATE_CAPTURE_CP
        hunt_attack_base = LIQUIDATE_HUNT_ATTACK_CP
        hunt_approach_base = LIQUIDATE_HUNT_APPROACH_CP
    else:
        last_bonus_base = LIQUIDATE_LAST_PIECE_APPEAL
        cap_bonus_base = LIQUIDATE_CAPTURE_APPEAL
        hunt_attack_base = LIQUIDATE_HUNT_ATTACK_APPEAL
        hunt_approach_base = LIQUIDATE_HUNT_APPROACH_APPEAL

    side = board.turn
    opp = not side
    opp_non_king_mask = board.occupied_co[opp] & ~board.kings
    opp_count = chess.popcount(opp_non_king_mask)
    if opp_count < 1 or opp_count > LIQUIDATE_MAX_OPP_PIECES:
        return {}

    last_floor, multi_floor = liquidation_eval_floors(urgency)
    opp_squares = list(chess.scan_forward(opp_non_king_mask))
    bonuses: dict[str, float] = {}

    for uci, move_eval in move_evals.items():
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            continue
        if not board.is_legal(move):
            continue

        after = board.copy(stack=False)
        after.push(move)

        if board.is_capture(move):
            opp_after = opp_non_king_count(after, side)
            if opp_after == 0:
                if move_eval < last_floor:
                    continue
                if after.is_stalemate():
                    # Avoid throwing away a win to immediate stalemate unless
                    # the clock is desperate, and even then rank it strictly
                    # below any non-stalemate bare-king capture.
                    if urgency < 0.85:
                        continue
                    bonuses[uci] = 0.5 * last_bonus_base * urgency
                else:
                    bonuses[uci] = last_bonus_base * urgency
            else:
                if move_eval < multi_floor or after.is_stalemate():
                    continue
                piece_scale = 2.0 / (opp_after + 1)
                bonuses[uci] = cap_bonus_base * urgency * piece_scale
        elif opp_count <= LIQUIDATE_HUNT_MAX_OPP_PIECES:
            # Non-capture hunting tiebreaker: steer pieces toward attacking
            # (or approaching) the opponent's last remaining pieces/pawns
            # without sacrificing our decisive lead.
            if move_eval < multi_floor or after.is_stalemate():
                continue
            piece_scale = 2.0 / (opp_count + 1)
            attacks_before = int(board.attacks(move.from_square)) & opp_non_king_mask
            attacks_after = int(after.attacks(move.to_square)) & opp_non_king_mask
            if attacks_after & ~attacks_before:
                bonuses[uci] = hunt_attack_base * urgency * piece_scale
            else:
                dist_before = min(chess.square_distance(move.from_square, sq) for sq in opp_squares)
                dist_after = min(chess.square_distance(move.to_square, sq) for sq in opp_squares)
                if dist_after < dist_before:
                    bonuses[uci] = hunt_approach_base * urgency * piece_scale

    return bonuses
