#!/usr/bin/env python3
"""Encoding v2: bitboard-derived 8x8 planes + per-legal-move features.

One owning module with a fixed, documented channel list, computed in O(board)
from python-chess bitboards (no recursive per-square exchange functions).

Canonical orientation: the side to move is always white (mirror the board when
black is to move), the same convention the production MoveScorer uses.

Board planes [C, 8, 8] float32, row 0 = rank 8 (so white's home rank is at the
bottom of the image, matching the production encoding's SQUARES_180 order):
  0-11  piece planes: white P N B R Q K, black P N B R Q K
  12    side to move (1.0 if black; the canonical board is always white so 0)
  13-16 castling rights: white kingside/queenside, black kingside/queenside
  17    en passant valid flag
  18    en passant square file / 7 (0 when none)
  19    en passant square rank / 7 (0 when none)
  20    halfmove clock / 100 (clamped)
  21    repetition placeholder (needs history; M2)
  22-23 attacked-by map, white then black (squares attacked by that side)
  24-25 defended map, white then black (own occupied squares defended)
  26-27 pinned map, white then black (own pieces absolutely pinned)
  28-29 passed pawns, white then black
  30-31 king zones, white then black (3x3 around the king)
  32-33 in check, white then black

Per-move features [n_legal, MOVE_FEATURE_DIM] float32:
  0-63   from square one-hot
  64-127 to square one-hot
  128-133 piece type one-hot (P N B R Q K)
  134-139 captured piece type one-hot (P N B R Q K; zero if none)
  140     promotion flag (one-hot collapsed: promotion type in board plane? see below)
  141-145 promotion type one-hot (P N B R Q)
  146     is_capture
  147     is_en_passant
  148     is_castling
  149     gives_check
  150     gives_mate
  151     is_recapture_of_last_move (capture onto the square of the last move)
  152     is_takeback (alias of 151, kept explicit for a future "last move
            captured" gate; equals 151 when the last move was a capture)
  153     is_quiet
  154     moves_piece_attacked (from-square was attacked by the opponent)
  155     lands_on_attacked_square (to-square attacked by the opponent after the move)
"""
import chess
import numpy as np

PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN,
               chess.KING]

PLANE_NAMES = (
    ["white_pawn", "white_knight", "white_bishop", "white_rook", "white_queen",
     "white_king", "black_pawn", "black_knight", "black_bishop", "black_rook",
     "black_queen", "black_king", "side_to_move",
     "castling_wk", "castling_wq", "castling_bk", "castling_bq",
     "ep_valid", "ep_file", "ep_rank", "halfmove_clock", "repetition",
     "attacked_white", "attacked_black", "defended_white", "defended_black",
     "pinned_white", "pinned_black", "passed_white", "passed_black",
     "king_zone_white", "king_zone_black", "in_check_white", "in_check_black"]
)
NUM_PLANES = len(PLANE_NAMES)

MOVE_FEATURE_DIM = 156
FEAT_FROM = 0
FEAT_TO = 64
FEAT_PIECE = 128
FEAT_CAPTURED = 134
FEAT_PROMO_FLAG = 140
FEAT_PROMO_TYPE = 141  # + (promotion_type - KNIGHT) -> 141..144
FEAT_QUIET = 145
FEAT_CAPTURE = 146
FEAT_EP = 147
FEAT_CASTLE = 148
FEAT_CHECK = 149
FEAT_MATE = 150
FEAT_RECAPTURE = 151
FEAT_TAKEBACK = 152
FEAT_MOVES_ATTACKED = 153
FEAT_LANDS_ATTACKED = 154
FEAT_HANGING_CAPTURE = 155  # capture of a piece the opponent currently attacks


def _orient(board):
    """Canonical board: white to move."""
    return board if board.turn == chess.WHITE else board.mirror()


def _mirror_move(m):
    return chess.Move(chess.square_mirror(m.from_square),
                      chess.square_mirror(m.to_square),
                      promotion=m.promotion)


def to_canonical_move(board, move):
    return move if board.turn == chess.WHITE else _mirror_move(move)


def _is_passed(board, square, colour):
    f = chess.square_file(square)
    r = chess.square_rank(square)
    enemy_pawns = board.pieces(chess.PAWN, not colour)
    files = [f - 1, f, f + 1]
    for ef in files:
        if not (0 <= ef <= 7):
            continue
        ranks = range(r + 1, 8) if colour == chess.WHITE else range(0, r)
        for er in ranks:
            if chess.square(ef, er) in enemy_pawns:
                return False
    return True


def board_planes(board):
    """Canonical [NUM_PLANES, 8, 8] float32 planes for `board`."""
    b = _orient(board)
    planes = []

    def sqmask(bb):
        p = np.zeros((8, 8), dtype=np.float32)
        for sq in chess.SquareSet(bb):
            p[7 - chess.square_rank(sq), chess.square_file(sq)] = 1.0
        return p

    def full(v):
        return np.full((8, 8), float(v), dtype=np.float32)

    for colour in (chess.WHITE, chess.BLACK):
        for pt in PIECE_TYPES:
            planes.append(sqmask(b.pieces_mask(pt, colour)))
    planes.append(full(0.0))  # side_to_move: canonical board is white
    planes.append(full(b.has_kingside_castling_rights(chess.WHITE)))
    planes.append(full(b.has_queenside_castling_rights(chess.WHITE)))
    planes.append(full(b.has_kingside_castling_rights(chess.BLACK)))
    planes.append(full(b.has_queenside_castling_rights(chess.BLACK)))
    ep = b.ep_square
    planes.append(full(1.0 if ep is not None else 0.0))
    planes.append(full(chess.square_file(ep) / 7.0 if ep is not None else 0.0))
    planes.append(full(chess.square_rank(ep) / 7.0 if ep is not None else 0.0))
    planes.append(full(min(b.halfmove_clock, 100) / 100.0))
    planes.append(np.zeros((8, 8), dtype=np.float32))  # repetition placeholder

    # attacked maps: squares attacked by each colour
    for colour in (chess.WHITE, chess.BLACK):
        att = np.zeros((8, 8), dtype=np.float32)
        for sq in chess.SQUARES:
            if b.is_attacked_by(colour, sq):
                att[7 - chess.square_rank(sq), chess.square_file(sq)] = 1.0
        planes.append(att)
    # defended maps: own occupied squares defended by own colour
    for colour in (chess.WHITE, chess.BLACK):
        dfn = np.zeros((8, 8), dtype=np.float32)
        for sq in chess.SQUARES:
            p = b.piece_at(sq)
            if p is not None and p.color == colour and b.is_attacked_by(colour, sq):
                dfn[7 - chess.square_rank(sq), chess.square_file(sq)] = 1.0
        planes.append(dfn)
    # pinned maps
    for colour in (chess.WHITE, chess.BLACK):
        pin = np.zeros((8, 8), dtype=np.float32)
        for sq in chess.SQUARES:
            p = b.piece_at(sq)
            if p is not None and p.color == colour and b.is_pinned(colour, sq):
                pin[7 - chess.square_rank(sq), chess.square_file(sq)] = 1.0
        planes.append(pin)
    # passed pawns
    for colour in (chess.WHITE, chess.BLACK):
        pp = np.zeros((8, 8), dtype=np.float32)
        for sq in b.pieces(chess.PAWN, colour):
            if _is_passed(b, sq, colour):
                pp[7 - chess.square_rank(sq), chess.square_file(sq)] = 1.0
        planes.append(pp)
    # king zones
    for colour in (chess.WHITE, chess.BLACK):
        kz = np.zeros((8, 8), dtype=np.float32)
        ksq = b.king(colour)
        if ksq is not None:
            kf, kr = chess.square_file(ksq), chess.square_rank(ksq)
            for f in range(max(0, kf - 1), min(7, kf + 1) + 1):
                for r in range(max(0, kr - 1), min(7, kr + 1) + 1):
                    kz[7 - r, f] = 1.0
        planes.append(kz)
    # in check
    for colour in (chess.WHITE, chess.BLACK):
        ksq = b.king(colour)
        chk = b.is_attacked_by(not colour, ksq) if ksq is not None else False
        planes.append(full(1.0 if chk else 0.0))
    assert len(planes) == NUM_PLANES
    return np.stack(planes, axis=0)


def move_features(board, moves, last_move=None):
    """Features for `moves` (list of chess.Move in board orientation).

    Returns (features [n, MOVE_FEATURE_DIM] float32, canonical_moves list).
    """
    b = _orient(board)
    cmoves = [to_canonical_move(board, m) for m in moves]
    last_cm = to_canonical_move(board, last_move) if last_move is not None else None
    last_was_capture = False
    if last_cm is not None:
        # whether opponent's last move was a capture: in canonical board the
        # opponent moved into the current position, so check the previous
        # board is not available here; rely on caller passing last_move and
        # approximate with "the to-square now holds our/enemy piece"? We use
        # the explicit flag the caller can pass via last_move_capture below.
        pass
    return _build_features(b, cmoves, last_cm, last_move_capture)


def _build_features(b, cmoves, last_cm, last_move_capture):
    rows = np.zeros((len(cmoves), MOVE_FEATURE_DIM), dtype=np.float32)
    for i, cm in enumerate(cmoves):
        row = rows[i]
        row[FEAT_FROM + cm.from_square] = 1.0
        row[FEAT_TO + cm.to_square] = 1.0
        pt = b.piece_type_at(cm.from_square)
        if pt:
            row[FEAT_PIECE + pt - 1] = 1.0
        is_cap = b.is_capture(cm)
        is_ep = b.is_en_passant(cm)
        cap_pt = None
        if is_ep:
            cap_pt = chess.PAWN
        elif is_cap:
            cap_pt = b.piece_type_at(cm.to_square)
        if cap_pt:
            row[FEAT_CAPTURED + cap_pt - 1] = 1.0
        if cm.promotion:
            row[FEAT_PROMO_FLAG] = 1.0
            row[FEAT_PROMO_TYPE + cm.promotion - chess.KNIGHT] = 1.0
        b2 = b.copy()
        b2.push(cm)
        row[FEAT_QUIET] = 0.0 if is_cap else 1.0
        row[FEAT_CAPTURE] = 1.0 if is_cap else 0.0
        row[FEAT_EP] = 1.0 if is_ep else 0.0
        row[FEAT_CASTLE] = 1.0 if b.is_castling(cm) else 0.0
        row[FEAT_CHECK] = 1.0 if b2.is_check() else 0.0
        row[FEAT_MATE] = 1.0 if b2.is_checkmate() else 0.0
        if last_cm is not None and is_cap and cm.to_square == last_cm.to_square:
            row[FEAT_RECAPTURE] = 1.0
            if last_move_capture:
                row[FEAT_TAKEBACK] = 1.0
        row[FEAT_MOVES_ATTACKED] = 1.0 if b.is_attacked_by(chess.BLACK, cm.from_square) else 0.0
        row[FEAT_LANDS_ATTACKED] = 1.0 if b2.is_attacked_by(chess.BLACK, cm.to_square) else 0.0
        if cap_pt and b.is_attacked_by(chess.WHITE, cm.to_square):
            row[FEAT_HANGING_CAPTURE] = 1.0
    return rows, cmoves


def plane_count(use_history=False, hist_len=None, prev_board_count=0):
    """Number of planes board_planes/encode_position return."""
    n = NUM_PLANES
    if use_history:
        from history import HISTORY_LEN, history_planes_count
        k = HISTORY_LEN if hist_len is None else hist_len
        n += history_planes_count(k)
    n += 12 * prev_board_count
    return n


def encode_position(board, last_move=None, last_move_capture=False,
                    hist=None, rep_count=0, hist_len=None,
                    prev_board_count=0, history_planes_on=True):
    """Convenience: planes, move features, canonical moves, legal moves.

    If `hist` is not None (a list of move dicts, see history.py) and
    history_planes_on, the M2 history planes are appended after the base 34
    planes. `hist_len` sets the lookback k (default history.HISTORY_LEN = 4).
    `prev_board_count` > 0 appends 12 piece planes per previous board
    (reconstructed from `hist`, oldest first) after the history planes.
    """
    legal = list(board.legal_moves)
    planes = board_planes(board)
    if hist is not None and history_planes_on:
        from history import HISTORY_LEN, history_planes
        k = HISTORY_LEN if hist_len is None else hist_len
        mirror = board.turn != chess.WHITE
        hp = history_planes(hist, board.turn, mirror, k=k, rep_count=rep_count)
        planes = np.concatenate([planes, hp], axis=0)
    if prev_board_count > 0:
        from history import prev_board_planes
        pbp = prev_board_planes(board, hist or [], k=prev_board_count)
        planes = np.concatenate([planes, pbp], axis=0)
    cmoves = [to_canonical_move(board, m) for m in legal]
    last_cm = to_canonical_move(board, last_move) if last_move is not None else None
    b = _orient(board)
    feats, cmoves = _build_features(b, cmoves, last_cm, last_move_capture)
    return planes, feats, cmoves, legal
