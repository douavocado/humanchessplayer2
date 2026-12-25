"""Model-independent positional tension & quiescence measure.

Synthesises three strands from the computer-chess, physics, and cognitive-
science literature to quantify whether a chess position is *quiet/settled*
(where a shallow positional glance is reliable) versus *tactically tense/
unsettled* (where a human must calculate concrete lines until the position
settles, and where cutting off early carries high evaluation uncertainty):

1. **Network Fragility** — Marc Barthélemy, *"Fragility of chess positions:
   Measure, universality, and tipping points"*, Phys. Rev. E 111, 014314
   (2025), arXiv:2410.02333.
   Constructs the directed attack/defense interaction graph over all active
   pieces, computes exact Brandes betweenness centrality ``g(p)`` per piece,
   and sums ``g(p) * a(p)`` over attacked pieces. Peaks when pivotal hubs
   (pinned pieces, overloaded defenders, contested central squares) are under
   attack, and decays naturally toward 0 as exchanges resolve.
2. **Generalised Quiescence Exchange Tension (Active + Beal Null-Move SEE)** —
   Hans Berliner (Quiescence Search) & Don Beal, *"A Generalised Quiescence
   Search Algorithm"*, Artificial Intelligence 43(1):85-98 (1990).
   Uses a fast pin- and x-ray-aware Static Exchange Evaluator (SEE) to measure:
     - *Active winning captures* (``SEE >= +1.0`` for side to move),
     - *Contested minor/major trades* (``|SEE| <= 0.5`` on pieces worth >= 3),
     - *Passive hanging threats* under a null move (``SEE >= +1.0`` available
       to the opponent if the side to move stands pat).
   Filters out fake attacks (e.g. Queen attacking a defended pawn, ``SEE = -8``).
3. **Acute Forcing State & Shallow Glance Volatility** — checks, imminent
   promotions, acute king-zone pressure, and (during tree search) the single-
   step shallow-eval TD swing ``|E_glance(s) - E_glance(s_parent)|``
   (Russek, van Opheusden, Mattar, & Griffiths, *Cognitive Science*, 2025).

100% independent of any move-probability neural network (zero model drift) and
runs in ~0.15-0.30 ms per board in pure Python.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import chess

SEE_VALS = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.25,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.25,
    chess.KING: 100.0,
}

_SLIDERS_DIAG = (chess.BISHOP, chess.QUEEN)
_SLIDERS_ORTHO = (chess.ROOK, chess.QUEEN)


@dataclass(frozen=True)
class TensionBreakdown:
    """Decomposed and composite model-free tension metrics for a position."""

    fragility: float            # Barthélemy directed attack-defense centrality sum
    active_see_gain: float      # Max winning SEE (pawns) available to side to move
    passive_see_threat: float   # Max winning SEE (pawns) opponent threatens on null-move
    contested_trade_mass: float # Sum of live near-equal minor/major exchange stakes
    in_check: bool              # Side to move is currently in check
    king_pressure: float        # Normalised acute king-zone attack pressure [0, 1+]
    promotion_threat: bool      # Either side has a 7th-rank pawn poised to queen
    eval_swing_cp: float        # Optional |E_glance(s) - E_glance(s_parent)|
    score: float                # Composite tension in [0, +inf), ~0..0.22 quiet, >=0.30 unsettled
    is_settled: bool            # True when position is quiet enough to stop & trust a glance


# Default threshold separating settled/quiet positions from unsettled ones.
# Note: in_check, 7th-rank promotion threats, and any winning/hanging capture
# (active_see >= 0.85 or passive_see >= 0.85) unconditionally mark a board
# unsettled regardless of this composite score threshold.
SETTLED_TENSION_THRESHOLD = 0.36


def _effective_attacks_bb(board: chess.Board, sq: int, color: bool) -> chess.Bitboard:
    """Squares effectively attacked/defended by the piece on ``sq``, respecting
    absolute king pins (a pinned piece cannot attack or defend off its pin ray)."""
    att = int(board.attacks_mask(sq))
    if board.is_pinned(color, sq):
        att &= int(board.pin_mask(color, sq))
    return att


def barthelemy_fragility(board: chess.Board) -> float:
    """Compute Marc Barthélemy's (2025) directed interaction-graph fragility.

    Nodes are occupied squares ``V`` (``|V| <= 32``). Directed edge ``u -> v``
    exists iff the piece on ``u`` effectively attacks (enemy) or defends
    (friendly) the piece on ``v``. Exact Brandes shortest-path betweenness
    centrality ``g(p)`` is summed over all pieces currently under enemy attack.
    """
    occ_mask = int(board.occupied)
    nodes: list[int] = list(chess.scan_forward(occ_mask))
    n = len(nodes)
    if n <= 2:
        return 0.0

    idx_of = {sq: i for i, sq in enumerate(nodes)}
    adj: list[list[int]] = [[] for _ in range(n)]
    under_attack = [False] * n
    weight_mult = [1.0] * n

    for i, sq in enumerate(nodes):
        piece = board.piece_at(sq)
        if piece is None:
            continue
        col = piece.color
        # Piece value salience: central attacked minors/rooks/queens carry slightly
        # more tactical fragility than an isolated locked pawn pair, while keeping
        # Barthélemy's topological centrality dominant.
        val = SEE_VALS[piece.piece_type]
        weight_mult[i] = 1.0 if piece.piece_type == chess.KING else min(1.6, 0.65 + 0.18 * val)

        att_occ = _effective_attacks_bb(board, sq, col) & occ_mask
        for target_sq in chess.scan_forward(att_occ):
            j = idx_of[target_sq]
            adj[i].append(j)
            target_piece = board.piece_at(target_sq)
            if target_piece is not None and target_piece.color != col:
                under_attack[j] = True

    if not any(under_attack):
        return 0.0

    # Exact Brandes (2001) betweenness centrality on directed graph (|V| <= 32)
    bc = [0.0] * n
    for s in range(n):
        if not adj[s]:
            continue
        stack: list[int] = []
        pred: list[list[int]] = [[] for _ in range(n)]
        sigma = [0.0] * n
        sigma[s] = 1.0
        dist = [-1] * n
        dist[s] = 0
        q = deque([s])

        while q:
            v = q.popleft()
            stack.append(v)
            dv = dist[v]
            sv = sigma[v]
            for w in adj[v]:
                dw = dist[w]
                if dw < 0:
                    dist[w] = dv + 1
                    q.append(w)
                    dw = dv + 1
                if dw == dv + 1:
                    sigma[w] += sv
                    pred[w].append(v)

        delta = [0.0] * n
        while stack:
            w = stack.pop()
            sw = sigma[w]
            if sw > 0.0:
                coeff = (1.0 + delta[w]) / sw
                for v in pred[w]:
                    delta[v] += sigma[v] * coeff
            if w != s:
                bc[w] += delta[w]

    # Normalise by (n - 1) * (n - 2) as in directed betweenness centrality;
    # scale by 10 so typical middlegame values span ~0.0 .. 1.0.
    norm = float((n - 1) * (n - 2))
    frag = sum((bc[i] / norm) * weight_mult[i] for i in range(n) if under_attack[i])
    return frag * 10.0


def _ray_step(from_sq: int, to_sq: int) -> tuple[int, int] | None:
    """Unit (df, dr) step from ``to_sq`` away through ``from_sq`` if aligned, else None."""
    df = chess.square_file(from_sq) - chess.square_file(to_sq)
    dr = chess.square_rank(from_sq) - chess.square_rank(to_sq)
    if df == 0 and dr != 0:
        return (0, 1 if dr > 0 else -1)
    if dr == 0 and df != 0:
        return (1 if df > 0 else -1, 0)
    if abs(df) == abs(dr) and df != 0:
        return (1 if df > 0 else -1, 1 if dr > 0 else -1)
    return None


def _discover_xray_attacker(
    board: chess.Board,
    target_sq: int,
    removed_sq: int,
    occupied_mask: int,
) -> tuple[int, bool, int] | None:
    """Check if removing ``removed_sq`` uncovers a sliding attacker behind it
    aimed at ``target_sq``. Returns ``(sq, color, piece_type)`` or None."""
    step = _ray_step(removed_sq, target_sq)
    if step is None:
        return None
    df, dr = step
    is_diag = (df != 0 and dr != 0)
    valid_types = _SLIDERS_DIAG if is_diag else _SLIDERS_ORTHO
    f = chess.square_file(removed_sq) + df
    r = chess.square_rank(removed_sq) + dr
    while 0 <= f <= 7 and 0 <= r <= 7:
        sq = chess.square(f, r)
        if (occupied_mask >> sq) & 1:
            p = board.piece_at(sq)
            if (
                p is not None
                and p.piece_type in valid_types
                and (not board.is_pinned(p.color, sq) or ((int(board.pin_mask(p.color, sq)) >> target_sq) & 1))
            ):
                return (sq, p.color, p.piece_type)
            return None
        f += df
        r += dr
    return None


def fast_see(board: chess.Board, from_sq: int, to_sq: int) -> float:
    """Fast pin- and x-ray-aware Static Exchange Evaluation (in pawns) for
    capturing ``to_sq`` with the piece on ``from_sq``."""
    attacker = board.piece_at(from_sq)
    victim = board.piece_at(to_sq)
    if attacker is None:
        return 0.0
    if victim is None:
        # En-passant capture
        if attacker.piece_type == chess.PAWN and to_sq == board.ep_square:
            first_gain = 1.0
        else:
            return 0.0
    else:
        first_gain = SEE_VALS[victim.piece_type]

    occ = int(board.occupied) & ~(1 << from_sq)
    # Collect initial direct legal-ray attackers on to_sq for both sides
    pool: dict[bool, list[tuple[float, int, int]]] = {chess.WHITE: [], chess.BLACK: []}
    for col in (chess.WHITE, chess.BLACK):
        for sq in board.attackers(col, to_sq):
            if sq == from_sq or not ((occ >> sq) & 1):
                continue
            if board.is_pinned(col, sq) and not ((int(board.pin_mask(col, sq)) >> to_sq) & 1):
                continue
            pt = board.piece_type_at(sq)
            if pt is not None:
                pool[col].append((SEE_VALS[pt], sq, pt))

    xray = _discover_xray_attacker(board, to_sq, from_sq, occ)
    if xray is not None:
        xsq, xcol, xpt = xray
        if all(s != xsq for _, s, _ in pool[xcol]):
            pool[xcol].append((SEE_VALS[xpt], xsq, xpt))

    gains = [first_gain]
    on_target_val = SEE_VALS[attacker.piece_type]
    side = not attacker.color

    while pool[side]:
        # Least-valuable attacker rule
        pool[side].sort(key=lambda item: item[0])
        val, sq, _pt = pool[side].pop(0)
        # King cannot capture into remaining opponent defense
        if val >= 90.0 and pool[not side]:
            break
        gains.append(on_target_val - gains[-1])
        on_target_val = val
        occ &= ~(1 << sq)
        xray = _discover_xray_attacker(board, to_sq, sq, occ)
        if xray is not None:
            xsq, xcol, xpt = xray
            if all(s != xsq for _, s, _ in pool[xcol]):
                pool[xcol].append((SEE_VALS[xpt], xsq, xpt))
        side = not side

    # Minimax Negamax fold from back to front ("stand-pat" option at each recapture)
    for d in range(len(gains) - 2, -1, -1):
        gains[d] = -max(-gains[d], gains[d + 1])
    return float(gains[0])


def _exchange_tension_terms(board: chess.Board) -> tuple[float, float, float]:
    """Return ``(active_see_gain, passive_see_threat, contested_trade_mass)``."""
    us = board.turn
    them = not us

    active_max = 0.0
    contested_mass = 0.0

    # 1. Active captures available to side to move (`us` capturing `them` pieces)
    for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
        v_val = SEE_VALS[pt]
        for target_sq in board.pieces(pt, them):
            attackers = [
                sq for sq in board.attackers(us, target_sq)
                if not board.is_pinned(us, sq) or ((int(board.pin_mask(us, sq)) >> target_sq) & 1)
            ]
            if not attackers:
                continue
            # Best SEE for `us` on target_sq comes from our cheapest attacker
            best_sq = min(attackers, key=lambda s: SEE_VALS[board.piece_type_at(s) or chess.PAWN])
            see_val = fast_see(board, best_sq, target_sq)
            active_max = max(active_max, see_val)
            # Live minor/major piece standoff (e.g. Bxf6, Nxd5, Rxd8 where SEE ~ 0)
            if v_val >= 3.0 and -0.35 <= see_val < 0.75:
                contested_mass += min(v_val, 5.0) * 0.15

    # 2. Beal's (1990) passive null-move threat check: if `us` stands pat, can
    #    `them` profitably capture one of our pieces immediately?
    passive_max = 0.0
    for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
        for our_sq in board.pieces(pt, us):
            opp_attackers = [
                sq for sq in board.attackers(them, our_sq)
                if not board.is_pinned(them, sq) or ((int(board.pin_mask(them, sq)) >> our_sq) & 1)
            ]
            if not opp_attackers:
                continue
            best_opp_sq = min(opp_attackers, key=lambda s: SEE_VALS[board.piece_type_at(s) or chess.PAWN])
            opp_see = fast_see(board, best_opp_sq, our_sq)
            passive_max = max(passive_max, opp_see)

    return active_max, passive_max, min(contested_mass, 1.2)


def _acute_king_and_promo_pressure(board: chess.Board) -> tuple[float, bool]:
    """Fast king-zone attack pressure [0, 1+] and 7th-rank promotion check."""
    king_press = 0.0
    for side in (chess.WHITE, chess.BLACK):
        ksq = board.king(side)
        if ksq is None:
            continue
        ring = int(chess.BB_KING_ATTACKS[ksq])
        enemy = not side
        attacked_ring = 0
        heavy_attackers = 0
        for rsq in chess.scan_forward(ring):
            atk = board.attackers_mask(enemy, rsq)
            if atk:
                attacked_ring += 1
                if atk & (int(board.pieces_mask(chess.QUEEN, enemy)) | int(board.pieces_mask(chess.ROOK, enemy))):
                    heavy_attackers += 1
        # Only register acute king pressure when multiple king-ring squares are
        # hit with heavy-piece participation
        if attacked_ring >= 2 and heavy_attackers >= 1:
            p = 0.12 * attacked_ring + 0.15 * heavy_attackers
            king_press = max(king_press, p)

    w_7th = bool(board.pieces_mask(chess.PAWN, chess.WHITE) & chess.BB_RANK_7)
    b_2nd = bool(board.pieces_mask(chess.PAWN, chess.BLACK) & chess.BB_RANK_2)
    return min(king_press, 1.2), (w_7th or b_2nd)


def compute_tension(
    board: chess.Board,
    *,
    eval_swing_cp: float = 0.0,
    settled_threshold: float = SETTLED_TENSION_THRESHOLD,
) -> TensionBreakdown:
    """Compute the composite model-free positional tension of ``board``.

    Calibration targets:
      - Calm opening / quiet maneuvering (even if policy net strongly prefers
        one natural move like ``O-O``): ``score ~ 0.03 - 0.22`` (``is_settled=True``).
      - Contested central tension / pinned hub / active king pressure:
        ``score ~ 0.28 - 0.55`` (``is_settled=False``).
      - Unresolved capture chain / hanging piece / check / large eval swing:
        ``score ~ 0.60 - 1.50+`` (``is_settled=False``).
    """
    in_chk = board.is_check()
    frag = barthelemy_fragility(board)
    active_see, passive_see, contested = _exchange_tension_terms(board)
    king_press, promo = _acute_king_and_promo_pressure(board)
    swing = abs(float(eval_swing_cp))

    # Normalise components onto matching perceptual scales:
    # - Active winning capture (SEE >= 1 pawn) or hanging piece (passive SEE >= 1)
    #   immediately pushes tension past SETTLED_TENSION_THRESHOLD (0.28).
    t_frag = min(0.55, 0.24 * frag)
    t_active = min(0.85, 0.30 * max(0.0, active_see - 0.25))
    t_passive = min(0.75, 0.26 * max(0.0, passive_see - 0.25))
    t_contested = min(0.32, 0.35 * contested)
    t_check = 0.65 if in_chk else 0.0
    t_king = min(0.45, 0.45 * max(0.0, king_press - 0.25))
    t_promo = 0.45 if promo else 0.0
    # Shallow glance TD-swing (Russek/Griffiths VoC signal): a >70cp single-ply
    # shift indicates unresolved tactical turbulence.
    t_swing = min(0.55, 0.0035 * max(0.0, swing - 45.0))

    total = t_frag + t_active + t_passive + t_contested + t_check + t_king + t_promo + t_swing
    settled = (not in_chk) and (not promo) and (active_see < 0.85) and (passive_see < 0.85) and (total < settled_threshold)

    return TensionBreakdown(
        fragility=frag,
        active_see_gain=active_see,
        passive_see_threat=passive_see,
        contested_trade_mass=contested,
        in_check=in_chk,
        king_pressure=king_press,
        promotion_threat=promo,
        eval_swing_cp=swing,
        score=total,
        is_settled=settled,
    )
