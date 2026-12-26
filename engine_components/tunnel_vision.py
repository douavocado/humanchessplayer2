"""UltraBullet time-pressure tunnel vision (directional focus).

Humans in extreme time pressure stop scanning the whole board every move and
fixate on one local objective for a few moves: hunting/attacking a vulnerable
piece, poking the king with checks, leaving a bait, or repeatedly pushing the
same piece.  This module keeps a small per-game focus on the Engine and turns
it into:

* extra root candidates so the objective move is actually considered, and
* centipawn adjustments so objective moves dominate similarly-evaluated
  alternatives without overriding a genuinely large tactical gap.

Active under extreme time pressure (own clock below
``SCRAMBLE_MOUSE_MAX_TIME``, or a both-sides time scramble) -- that covers
UltraBullet from move 1 and late scrambles in slower controls alike; relaxed
play keeps the normal search untouched.
"""
from __future__ import annotations

import chess
import numpy as np

from common.board_information import (
    PIECE_VALS,
    calculate_threatened_levels,
    euclidean_square_distance,
    practical_bait_move_info,
    resolve_own_last_move,
)
from common.clock_conditions import is_time_scramble_frenzy, own_opp_clocks
from common.constants import (
    SCRAMBLE_MOUSE_MAX_TIME,
    SCRAMBLE_TUNNEL_APPROACH_CP,
    SCRAMBLE_TUNNEL_BAIT_CP,
    SCRAMBLE_TUNNEL_CAPTURE_CP,
    SCRAMBLE_TUNNEL_CHECK_CP,
    SCRAMBLE_TUNNEL_LOSING_EVAL,
    SCRAMBLE_TUNNEL_LOSING_MULT,
    SCRAMBLE_TUNNEL_MATE_CP,
    SCRAMBLE_TUNNEL_MAX_DURATION_PLIES,
    SCRAMBLE_TUNNEL_MAX_EXTRA_ROOT_MOVES,
    SCRAMBLE_TUNNEL_MIN_DURATION_PLIES,
    SCRAMBLE_TUNNEL_OFF_FOCUS_CP,
    SCRAMBLE_TUNNEL_PAWN_PUSH_CP,
    SCRAMBLE_TUNNEL_SAME_PIECE_CP,
    SCRAMBLE_TUNNEL_TARGET_ATTACK_CP,
    SCRAMBLE_TUNNEL_TARGET_CAPTURE_CP,
    SCRAMBLE_TUNNEL_THREAT_CAP_CP,
    SCRAMBLE_TUNNEL_THREAT_PER_POINT_CP,
)

_TARGET_ORDER = (
    (chess.QUEEN, PIECE_VALS[chess.QUEEN]),
    (chess.ROOK, PIECE_VALS[chess.ROOK]),
    (chess.BISHOP, PIECE_VALS[chess.BISHOP]),
    (chess.KNIGHT, PIECE_VALS[chess.KNIGHT]),
    (chess.PAWN, PIECE_VALS[chess.PAWN]),
)


def is_active(engine) -> bool:
    if engine is None:
        return False
    own, _opp = own_opp_clocks(engine)
    if own is not None and own < SCRAMBLE_MOUSE_MAX_TIME:
        return True
    return is_time_scramble_frenzy(engine)


def _top_moves(board, move_probs, limit=16, min_prob=0.004):
    if not move_probs:
        return []
    items = sorted(move_probs.items(), key=lambda kv: kv[1], reverse=True)
    out = []
    legal = set(board.legal_moves)
    for u, p in items[:limit]:
        if float(p) < min_prob:
            break
        try:
            mv = chess.Move.from_uci(u)
        except ValueError:
            continue
        if mv in legal:
            out.append((u, p, mv))
    return out


def _nearest_enemy_piece(board, from_sq, own_color):
    opp = not own_color
    best = None
    best_key = -1e9
    for pt, val in _TARGET_ORDER:
        for sq in board.pieces(pt, opp):
            dist = euclidean_square_distance(from_sq, sq)
            key = val * 2.0 - dist
            if key > best_key:
                best_key = key
                best = sq
    if best is None:
        best = board.king(opp)
    return best


def _find_hunt_target(board, top, own, cursor_sq):
    """Pick an opponent piece to tunnel on: first one already en prise,
    else one newly attacked by a plausible top move."""
    opp = not own
    best = None
    best_score = -1e9
    for pt, val in _TARGET_ORDER:
        for sq in board.pieces(pt, opp):
            lvl = float(calculate_threatened_levels(sq, board))
            if lvl <= 0.5:
                continue
            score = lvl * 2.0 + val
            if cursor_sq is not None:
                score -= 0.25 * euclidean_square_distance(cursor_sq, sq)
            if score > best_score:
                best_score = score
                best = (sq, None)

    if best is not None:
        target_sq = best[0]
        piece_sq = None
        for _u, _p, mv in top:
            if mv.to_square == target_sq:
                piece_sq = mv.from_square
                break
        if piece_sq is None:
            attackers = board.attackers(own, target_sq)
            if attackers:
                if cursor_sq is not None:
                    piece_sq = min(
                        attackers,
                        key=lambda a: euclidean_square_distance(cursor_sq, a),
                    )
                else:
                    piece_sq = next(iter(attackers))
        if piece_sq is not None:
            return target_sq, piece_sq

    # No piece currently en prise: find a piece one of our plausible moves
    # would newly attack.
    best = None
    best_score = -1e9
    for _u, p, mv in top[:12]:
        after = board.copy(stack=False)
        try:
            after.push(mv)
        except Exception:
            continue
        for pt, val in _TARGET_ORDER:
            for sq in after.pieces(pt, opp):
                if not after.is_attacked_by(own, sq):
                    continue
                after_att = after.attackers(own, sq)
                before_att = board.attackers(own, sq)
                newly = (
                    not before_att
                    or bool(after_att & ~before_att)
                    or mv.to_square in after_att
                )
                if not newly:
                    continue
                undefended = not after.attackers(opp, sq)
                score = (
                    val * (1.5 if undefended else 1.0)
                    - 0.2 * euclidean_square_distance(mv.to_square, sq)
                    + 0.5 * float(p)
                )
                if score > best_score:
                    best_score = score
                    best = (sq, mv.from_square)
    if best is not None:
        return best
    return None


def _choose_focus(board, move_probs, input_info):
    own = board.turn
    opp = not own
    top = _top_moves(board, move_probs)
    if not top:
        return None
    cursor = resolve_own_last_move(board, input_info)
    cursor_sq = (
        cursor.to_square
        if cursor is not None and board.color_at(cursor.to_square) == own
        else None
    )

    hunt = _find_hunt_target(board, top, own, cursor_sq)

    bait_mv = None
    for _u, p, mv in top[:12]:
        if float(p) < 0.01:
            continue
        is_bait, _info = practical_bait_move_info(board, mv)
        if is_bait:
            bait_mv = mv
            break

    king_sq = board.king(opp)
    check_mv = None
    for _u, _p, mv in top:
        after = board.copy(stack=False)
        try:
            after.push(mv)
        except Exception:
            continue
        if after.is_check() or after.is_checkmate():
            check_mv = mv
            break

    piece_sq = None
    if cursor_sq is not None:
        piece_sq = cursor_sq
    elif top:
        piece_sq = top[0][2].from_square
    piece_target = (
        _nearest_enemy_piece(board, piece_sq, own) if piece_sq is not None else None
    )

    options = []
    if hunt is not None:
        target_sq, hunt_piece = hunt
        options.append(("hunt", 0.50, target_sq, hunt_piece))
    if bait_mv is not None:
        options.append(("bait", 0.20, None, bait_mv.from_square))
    if check_mv is not None and king_sq is not None:
        options.append(("king", 0.30, king_sq, check_mv.from_square))
    if piece_sq is not None:
        options.append(("piece", 0.25, piece_target, piece_sq))
    if not options:
        return None

    total = sum(o[1] for o in options)
    r = float(np.random.random()) * total
    chosen = options[-1]
    acc = 0.0
    for opt in options:
        acc += opt[1]
        if r <= acc:
            chosen = opt
            break
    kind, _w, target_sq, focus_piece = chosen
    ttl = int(np.random.randint(
        SCRAMBLE_TUNNEL_MIN_DURATION_PLIES,
        SCRAMBLE_TUNNEL_MAX_DURATION_PLIES + 1,
    ))
    return {
        "kind": kind,
        "piece_sq": focus_piece,
        "target_sq": target_sq,
        "created_ply": board.ply(),
        "expires_ply": board.ply() + ttl,
    }


def _follow_and_validate(board, focus, input_info):
    if not focus:
        return None
    ply = board.ply()
    if ply < int(focus.get("created_ply", 0)):
        return None
    if ply >= int(focus.get("expires_ply", -1)):
        return None
    own = board.turn
    piece_sq = focus.get("piece_sq")
    if piece_sq is not None:
        piece = board.piece_at(piece_sq)
        if piece is not None and piece.color == own:
            pass
        else:
            last = resolve_own_last_move(board, input_info)
            if last is not None and last.from_square == piece_sq:
                moved = board.piece_at(last.to_square)
                if moved is not None and moved.color == own:
                    focus = dict(focus, piece_sq=last.to_square)
                else:
                    return None
            else:
                return None
    target_sq = focus.get("target_sq")
    if target_sq is not None:
        target = board.piece_at(target_sq)
        if target is None or target.color == own:
            return None
    if focus.get("piece_sq") is None and focus.get("target_sq") is None:
        return None
    return focus


def prepare_focus(engine, board, move_probs):
    """Return this move's tunnel focus, creating/replacing it when expired.

    Stores it on ``engine.tunnel_focus`` so the next move can continue the
    same local objective.  Inactive (and clears state) outside time pressure.
    """
    if not is_active(engine):
        if engine is not None:
            engine.tunnel_focus = None
        return None
    focus = _follow_and_validate(
        board, getattr(engine, "tunnel_focus", None), engine.input_info
    )
    if focus is None:
        focus = _choose_focus(board, move_probs, engine.input_info)
        if focus is not None and not focus.get("_logged", False):
            psq = focus.get("piece_sq")
            tsq = focus.get("target_sq")
            engine.log += "[tunnel] new focus {} piece={} target={} expires_ply={}\n".format(
                focus["kind"],
                chess.square_name(psq) if psq is not None else "-",
                chess.square_name(tsq) if tsq is not None else "-",
                focus["expires_ply"],
            )
    engine.tunnel_focus = focus
    return focus


def _new_threat_value(board, after, move, own, opp):
    best = 0.0
    for pt, val in _TARGET_ORDER:
        for sq in after.pieces(pt, opp):
            if not after.is_attacked_by(own, sq):
                continue
            after_att = after.attackers(own, sq)
            before_att = board.attackers(own, sq)
            newly = (
                not before_att
                or bool(after_att & ~before_att)
                or move.to_square in after_att
            )
            if not newly:
                continue
            weight = val * (1.0 if not after.attackers(opp, sq) else 0.5)
            if weight > best:
                best = weight
    return best


def _score_move(board, move, focus):
    """Return ``(bonus_cp, related_to_focus)`` for one candidate move."""
    own = board.turn
    opp = not own
    kind = focus.get("kind")
    piece_sq = focus.get("piece_sq")
    target_sq = focus.get("target_sq")
    target_piece = board.piece_at(target_sq) if target_sq is not None else None

    after = board.copy(stack=False)
    try:
        after.push(move)
    except Exception:
        return 0.0, False

    bonus = 0.0
    related = False
    is_check = after.is_check()
    is_mate = after.is_checkmate()
    is_capture = board.is_capture(move)

    if is_check:
        bonus += SCRAMBLE_TUNNEL_CHECK_CP * (1.4 if kind == "king" else 0.8)
        related = True
    if is_mate:
        bonus += SCRAMBLE_TUNNEL_MATE_CP
        related = True

    if is_capture:
        if (
            kind == "hunt"
            and target_sq is not None
            and move.to_square == target_sq
        ):
            bonus += SCRAMBLE_TUNNEL_TARGET_CAPTURE_CP
        else:
            cap_pt = board.piece_type_at(move.to_square)
            cap_val = PIECE_VALS.get(
                cap_pt, 1 if board.is_en_passant(move) else 0
            )
            bonus += SCRAMBLE_TUNNEL_CAPTURE_CP * min(
                max(cap_val, 1) / 3.0, 1.5
            )
        related = True

    if target_piece is not None and target_piece.color == opp:
        captures_target = is_capture and move.to_square == target_sq
        if not captures_target and after.piece_at(target_sq) is not None:
            after_att = after.attackers(own, target_sq)
            before_att = board.attackers(own, target_sq)
            moved_attacks = move.to_square in after_att
            new_attacker = bool(after_att & ~before_att)
            if moved_attacks or new_attacker:
                mult = 1.2 if kind in ("hunt", "king") else 0.8
                bonus += SCRAMBLE_TUNNEL_TARGET_ATTACK_CP * mult
                related = True

    if kind == "king" and target_sq is not None:
        if (
            euclidean_square_distance(move.to_square, target_sq)
            < euclidean_square_distance(move.from_square, target_sq) - 0.1
        ):
            bonus += SCRAMBLE_TUNNEL_APPROACH_CP * 0.5
            related = True

    if piece_sq is not None and move.from_square == piece_sq:
        related = True
        bonus += SCRAMBLE_TUNNEL_SAME_PIECE_CP
        if target_sq is not None and (
            euclidean_square_distance(move.to_square, target_sq)
            < euclidean_square_distance(move.from_square, target_sq) - 0.1
        ):
            bonus += SCRAMBLE_TUNNEL_APPROACH_CP
        if board.piece_type_at(move.from_square) == chess.PAWN:
            bonus += SCRAMBLE_TUNNEL_PAWN_PUSH_CP

    if kind == "bait":
        is_bait, _info = practical_bait_move_info(board, move)
        if is_bait:
            bonus += SCRAMBLE_TUNNEL_BAIT_CP
            related = True

    threat_val = _new_threat_value(board, after, move, own, opp)
    if threat_val > 0.0:
        bonus += min(
            SCRAMBLE_TUNNEL_THREAT_CAP_CP,
            threat_val * SCRAMBLE_TUNNEL_THREAT_PER_POINT_CP,
        )
        related = True

    if not related:
        bonus -= SCRAMBLE_TUNNEL_OFF_FOCUS_CP
    return bonus, related


def augment_root_moves(board, focus, move_probs, root_moves, max_extra=None):
    """Ensure plausible moves serving the active focus enter the root shortlist."""
    if focus is None:
        return root_moves
    if max_extra is None:
        max_extra = SCRAMBLE_TUNNEL_MAX_EXTRA_ROOT_MOVES
    if max_extra <= 0:
        return root_moves
    top = _top_moves(board, move_probs, limit=30, min_prob=0.002)
    out = list(root_moves)
    extra = []
    for u, _p, mv in top:
        if u in out:
            continue
        bonus, related = _score_move(board, mv, focus)
        if related and bonus > 0.0:
            extra.append((bonus, u))
    extra.sort(key=lambda x: x[0], reverse=True)
    for _bonus, u in extra[:max_extra]:
        if u not in out:
            out.append(u)
    return out


def adjustments(engine, board, move_evals, focus=None):
    """Per-candidate tunnel-vision centipawn adjustments."""
    if not is_active(engine):
        return {}
    if focus is None:
        focus = getattr(engine, "tunnel_focus", None)
    focus = _follow_and_validate(board, focus, engine.input_info)
    if focus is None:
        return {}
    valid_vals = [
        v[0] for v in move_evals.values() if v and v[0] is not None
    ]
    best_eval = max(valid_vals) if valid_vals else None
    mult = 1.0
    if best_eval is not None and best_eval < SCRAMBLE_TUNNEL_LOSING_EVAL:
        mult = SCRAMBLE_TUNNEL_LOSING_MULT
    out = {}
    for move_uci in move_evals:
        try:
            move = chess.Move.from_uci(move_uci)
        except ValueError:
            continue
        if move not in board.legal_moves:
            continue
        bonus, _related = _score_move(board, move, focus)
        if bonus != 0.0:
            out[move_uci] = bonus * mult
    if out and getattr(engine, "log", None) is not None:
        psq = focus.get("piece_sq")
        tsq = focus.get("target_sq")
        engine.log += "[tunnel] focus={} piece={} target={} adjustments={}\n".format(
            focus.get("kind"),
            chess.square_name(psq) if psq is not None else "-",
            chess.square_name(tsq) if tsq is not None else "-",
            {m: round(v, 1) for m, v in out.items()},
        )
    return out
