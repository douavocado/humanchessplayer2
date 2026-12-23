#!/usr/bin/env python3
"""M2 history representation: the last k moves as encoding planes.

Each record in the data JSONL carries `hist`: a list of the last k moves
before the current position, oldest first, as dicts

    {"from": sq, "to": sq, "piece": pt, "captured": pt_or_none,
     "ep": bool, "promo": pt_or_none}

(sq = python-chess square in the position's own orientation, pt = 1..6
PAWN..KING). `captured` is the captured piece type (PAWN for an en passant
capture; None for a quiet move). `promo` is the promotion piece type or None.

History planes (in canonical orientation, side to move always white), for
each move oldest -> newest (up to `k` moves; missing moves are all zero):
  per move (5 planes):
    1. from-square one-hot
    2. to-square one-hot
    3. moving piece type / 6 (scalar plane)
    4. captured piece type / 6 (0 for quiet)
    5. ep / promo encoded as scalar: ep flag + promo type/6? keep it simple:
       is_ep flag (1.0 for an en passant capture)
  plus 1 plane: repetition count of the current position among the history
  boards (0..k / k), if the caller supplies past FENs via `hist_fens`.

So with k=4: 4*5 + 1 = 21 extra planes.

History planes are appended after the 34 base planes, so the plane list is
fixed: base 0..33, then history for the move at index 0 (oldest) ... k-1
(newest), then the repetition plane.
"""
import numpy as np

HISTORY_LEN = 4
PLANES_PER_MOVE = 5
NUM_HISTORY_PLANES = HISTORY_LEN * PLANES_PER_MOVE + 1


def history_planes_count(k):
    return k * PLANES_PER_MOVE + 1


def _canon_sq(sq, mirror):
    if sq is None:
        return None
    if mirror:
        from chess import square_mirror
        return square_mirror(sq)
    return sq


def history_planes(hist, current_turn, mirror, k=HISTORY_LEN, rep_count=0):
    """Build the [NUM_HISTORY_PLANES, 8, 8] float32 history planes.

    hist: list of move dicts oldest -> newest (may be shorter than k).
    mirror: True if the current board is mirrored (black to move), so every
    square in the history has to be mirrored into the canonical orientation.
    rep_count: number of times the current position occurred earlier.
    """
    planes = np.zeros((k, PLANES_PER_MOVE, 8, 8), dtype=np.float32)
    # pad to k, oldest at index 0
    if len(hist) > k:
        hist = hist[-k:]
    offset = k - len(hist)
    for i, mv in enumerate(hist):
        idx = offset + i
        frm = _canon_sq(mv["from"], mirror)
        to = _canon_sq(mv["to"], mirror)
        for sq, pi in ((frm, 0), (to, 1)):
            if sq is not None:
                rank, file = sq // 8, sq % 8
                planes[idx, pi, 7 - rank, file] = 1.0
        planes[idx, 2, :, :] = (mv.get("piece") or 0) / 6.0
        planes[idx, 3, :, :] = (mv.get("captured") or 0) / 6.0
        planes[idx, 4, :, :] = 1.0 if mv.get("ep") else 0.0
    out = planes.reshape(k * PLANES_PER_MOVE, 8, 8)
    rep = np.full((1, 8, 8), min(rep_count, k) / k, dtype=np.float32)
    return np.concatenate([out, rep], axis=0)


def previous_boards(board, hist, k=2):
    """Reconstruct the boards before the last k moves, oldest first.

    Uses `hist` (move dicts from the data record, oldest -> newest, each
    {from, to, piece, captured, ep, promo}) and undoes the moves from the
    current board. Only piece placement is reliable (turn/clocks are set,
    castling/ep state of the undone position is approximate); callers only
    use the piece bitboards. Returns a list of length <= k, oldest first.
    """
    import chess
    b = board.copy()
    out = []
    for mv in reversed(hist[-k:]):
        mover = not b.turn  # the side that made this move
        frm, to = mv["from"], mv["to"]
        piece_type = mv["piece"]
        b2 = b.copy()
        b2.remove_piece_at(to)
        if mv.get("promo"):
            b2.set_piece_at(frm, chess.Piece(chess.PAWN, mover))
        else:
            b2.set_piece_at(frm, chess.Piece(piece_type, mover))
        if mv.get("captured"):
            captured = mv["captured"]
            if mv.get("ep"):
                dr = 1 if mover == chess.WHITE else -1
                cap_sq = chess.square(chess.square_file(to),
                                      chess.square_rank(to) - dr)
                b2.set_piece_at(cap_sq, chess.Piece(chess.PAWN, not mover))
            else:
                b2.set_piece_at(to, chess.Piece(captured, not mover))
        if piece_type == chess.KING and abs(chess.square_file(frm) -
                                            chess.square_file(to)) == 2:
            rank = chess.square_rank(frm)
            if chess.square_file(to) > chess.square_file(frm):
                rook_from, rook_to = chess.square(7, rank), chess.square(5, rank)
            else:
                rook_from, rook_to = chess.square(0, rank), chess.square(3, rank)
            b2.remove_piece_at(rook_to)
            b2.set_piece_at(rook_from, chess.Piece(chess.ROOK, mover))
        b2.turn = mover
        out.append(b2)
        b = b2
    return list(reversed(out))


def prev_board_planes(board, hist, k=2):
    """[12 * k, 8, 8] float32 piece planes of the previous k boards.

    Same canonical orientation as board_planes: side to move is white (mirror
    everything when the current board has black to move). 12 planes per
    previous board: white P N B R Q K, black P N B R Q K, oldest board first.
    Missing history (fewer than k moves known) is zero-padded on the oldest
    side so the output always has the fixed 12 * k planes the model expects
    (training used the same zeros for the first plies of a game).
    """
    import chess
    boards = previous_boards(board, hist or [], k)
    mirror = board.turn != chess.WHITE
    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK,
                   chess.QUEEN, chess.KING]
    out = [np.zeros((12, 8, 8), dtype=np.float32)
           for _ in range(max(0, k - len(boards)))]
    for pb in boards:
        b = pb.mirror() if mirror else pb
        planes = []
        for colour in (chess.WHITE, chess.BLACK):
            for pt in piece_types:
                p = np.zeros((8, 8), dtype=np.float32)
                for sq in chess.SquareSet(b.pieces_mask(pt, colour)):
                    p[7 - chess.square_rank(sq), chess.square_file(sq)] = 1.0
                planes.append(p)
        out.append(np.stack(planes, axis=0))
    return np.concatenate(out, axis=0) if out else np.zeros((0, 8, 8), dtype=np.float32)


def move_dict(board, move):
    """Compact description of `move` played on `board` for the `hist` field."""
    is_ep = board.is_en_passant(move)
    if is_ep:
        captured = 1  # PAWN
    else:
        p = board.piece_at(move.to_square)
        captured = p.piece_type if p is not None else None
    piece = board.piece_type_at(move.from_square)
    return {
        "from": move.from_square,
        "to": move.to_square,
        "piece": piece,
        "captured": captured,
        "ep": bool(is_ep),
        "promo": move.promotion,
    }


HISTORY_PLANE_NAMES = []
for _i in range(HISTORY_LEN):
    HISTORY_PLANE_NAMES += [
        "hist%d_from" % _i, "hist%d_to" % _i, "hist%d_piece" % _i,
        "hist%d_captured" % _i, "hist%d_ep" % _i]
HISTORY_PLANE_NAMES.append("repetition")
assert len(HISTORY_PLANE_NAMES) == NUM_HISTORY_PLANES
