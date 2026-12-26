"""Prototype human move-selection & tree-traversal strategies (Option A & Option B).

Selectable via ``Engine(..., human_search_mode=...)`` or the
``HCP_HUMAN_SEARCH_MODE`` environment variable:

- ``"legacy"``:
    The existing pipeline in ``engine.py:get_human_move`` + ``ponderer.py``
    (untouched when selected).
- ``"recalibrated"`` (Option A — Targeted Pipeline Recalibration):
    Keeps the root Stockfish + ``re_evaluate`` framework, but recalibrates
    every stage for strong low-latency policy nets (e.g.
    ``policy_tr_mixed_pin_e8.pt``):
      1. TC-normalised think-time breadth tiers and reduced king-danger /
         endgame breadth floors so ``playing_level`` (1..4) genuinely controls
         candidate width.
      2. Stochastic nucleus (``top-p``) root candidate sampling without
         replacement to smooth the integer ``k=1/2/3`` cliff and collapse width
         when one obvious human move dominates.
      3. Progressive width funneling down the ``re_evaluate`` tree (narrower
         opponent reply shortlists by ply + minimum human-probability floor)
         *without* clamping upward optimism against full-width root Stockfish,
         so missed low-prior opponent tactical replies produce real human
         blunders.
      4. Ungated human log-probability prior across all eval regimes + TC-
         normalised Gaussian noise + policy-filtered fast pondering.
- ``"myopic_tree"`` (Option B — Bounded-Horizon Human Funnel Tree):
    Replaces the 14-ply Stockfish leaf oracle with an explicit human cognitive
    calculation model:
      1. System-1 candidate proposal from ``P_human`` (entropy-aware width +
         weighted nucleus sampling; fast instinct snap when one move strongly
         dominates on a short think).
      2. System-2 node-budgeted minimax over a human-plausible funnel tree
         (1..3 plies depending on TC-normalised think time and ``playing_level``,
         branching only on moves above a depth-dependent human-prior threshold).
      3. Myopic TT-clean ``Limit(depth=1)`` Stockfish leaf evaluation (using the
         separate ``stockfish_scorer.engine`` instance with ``Clear Hash`` per
         turn and ``root_moves`` restricted to human-plausible leaf replies).
         Resolves immediate 1-ply captures/quiescence so pieces aren't hung
         en-pris randomly, while having *zero* superhuman multi-move tactical
         horizon beyond the human tree's visited nodes.
      4. Boltzmann softmax selection over ``V_tree(m) + beta * log P_human(m)``:
         reproduces ``P_human`` in flat/quiet positions, vetoes spotted 1-ply
         hangs, and falls for seductive human traps whose refutation lies
         beyond the myopic tree's depth or funnel width.
"""
from __future__ import annotations

import math
import time

import chess
import chess.engine
import numpy as np

from common.board_information import (
    PIECE_VALS,
    assess_move_contingency,
    calculate_threatened_levels,
    designated_lead_passer,
    king_danger,
    phase_of_game,
    practical_bait_move_info,
    resolve_own_last_move,
)
from common.constants import (
    CAPTURE_BONUS,
    DEPTH_PENALTY,
    LIQUIDATE_HUMAN_EVAL_CAP,
    SCRAMBLE_MOUSE_MAX_TIME,
    SCRAMBLE_OWN_PLAN_CONTINGENT_PRIOR_FACTOR,
    SCRAMBLE_OWN_PLAN_CONTINGENT_UTILITY_PENALTY_CP,
    TIME_SCRAMBLE_BAIT_BONUS_CP,
    TIME_SCRAMBLE_BAIT_MAX_CANDIDATES,
    TIME_SCRAMBLE_BAIT_MAX_CP_LOSS,
    TIME_SCRAMBLE_BAIT_MAX_OPP_CLOCK,
    WIN_PLAN_MIN_EVAL,
    WIN_SCRAMBLE_MAX_TIME,
    ZERO_DEPTH_PENALTY,
)
from common.search_constants import (
    EFF_MOB_FORCED_CUTOFF,
    EFF_MOB_TACTICAL_CUTOFF,
    KING_DANGER_THRESHOLD,
    MODERATE_SHARPNESS_HI,
    MODERATE_SHARPNESS_LO,
    MOOD_BREADTH_DELTAS,
)
from common.tension import TensionBreakdown, compute_tension
from common.clock_conditions import is_time_scramble_frenzy, scramble_urgency
from common.utils import cap_winning_mate_score, extend_mate_score
from engine_components import human_move_logic, liquidation, opening_book, tunnel_vision

# ---------------------------------------------------------------------------
# Shared helpers: TC-normalised time, entropy, nucleus sampling, pricing
# ---------------------------------------------------------------------------

def tc_normalised_target_time(engine, target_time: float) -> float:
    """Map ``target_time`` onto a 60+0-equivalent seconds scale.

    At 180+0 think times are ~2.6-3x longer than at 60+0; dividing by a
    sublinear clock factor prevents longer time controls from automatically
    inflating root breadth, tree node budgets, and crushing eval noise to zero.
    """
    init_t = engine.input_info.get("base_initial_time") or engine.input_info.get("self_initial_time") or 60.0
    init_t = max(float(init_t), 15.0)
    scale = max(0.75, (init_t / 60.0) ** 0.80)
    return max(0.10, float(target_time) / scale)


def policy_entropy(move_probs: dict[str, float]) -> float:
    """Shannon entropy H(p) in nats of a normalised move distribution."""
    if not move_probs:
        return 0.0
    ps = np.array(list(move_probs.values()), dtype=float)
    s = ps.sum()
    if s <= 0:
        return 0.0
    ps = ps / s
    return float(-np.sum(ps * np.log(np.clip(ps, 1e-12, 1.0))))


def sample_human_root_candidates(
    move_probs: dict[str, float],
    k_target: int,
    *,
    min_prob: float = 0.015,
    dominant_prob: float = 0.84,
    nucleus_p: float = 0.88,
    power: float = 1.15,
    min_candidates: int = 1,
) -> list[str]:
    """Stochastically shortlist up to ``k_target`` root candidates from ``P_human``.

    - Collapses to 1 move most of the time when the top human move has
      overwhelming probability (``p_1 >= dominant_prob``).
    - Builds a plausible pool (moves with ``p >= min_prob``, always keeping at
      least ``min(2, len(move_probs))`` when ``k_target >= 2``).
    - Draws without replacement weighted by ``p ** power``, and stops adding
      low-probability tail candidates once the selected moves already cover
      ``nucleus_p`` of the total human probability mass (respecting
      ``min_candidates``).
    """
    if not move_probs:
        return []
    items = sorted(move_probs.items(), key=lambda kv: kv[1], reverse=True)
    if len(items) == 1 or k_target <= 1:
        if len(items) == 1:
            return [items[0][0]]
        # Even at k_target == 1, sample proportional to p**power among plausible
        # moves so k=1 reflects human move distribution rather than rigid top-1.
        pool = [kv for kv in items if kv[1] >= max(min_prob, items[0][1] * 0.15)] or items[:1]
        ucis = [u for u, _ in pool]
        w = np.array([p ** power for _, p in pool], dtype=float)
        w /= w.sum()
        return [str(np.random.choice(ucis, p=w))]

    # Dominant instinct move: humans rarely invent 3 alternatives to an 88% recapture/developing move
    if items[0][1] >= dominant_prob and np.random.random() < 0.70:
        return [items[0][0]]

    pool = [kv for kv in items if kv[1] >= min_prob]
    min_pool = min(len(items), max(2, min_candidates))
    if len(pool) < min_pool:
        pool = items[:min_pool]

    k_draw = min(k_target, len(pool))
    ucis = [u for u, _ in pool]
    probs = np.array([p for _, p in pool], dtype=float)
    weights = probs ** power
    w_sum = weights.sum()
    if w_sum <= 0:
        return ucis[:k_draw]
    weights /= w_sum

    drawn_idx = list(np.random.choice(len(ucis), size=k_draw, replace=False, p=weights))
    # Order selected candidates by descending human probability (natural calculation order)
    drawn_idx.sort(key=lambda idx: probs[idx], reverse=True)

    # Nucleus trim: once the top selected candidates cover >= nucleus_p of the
    # full distribution, drop tiny tail fillers (unless below min_candidates).
    selected: list[str] = []
    cum_p = 0.0
    eff_min = min(k_draw, max(1, min_candidates))
    for idx in drawn_idx:
        selected.append(ucis[idx])
        cum_p += float(move_probs[ucis[idx]])
        if len(selected) >= eff_min and cum_p >= nucleus_p:
            break
    return selected


def _root_mate_map(engine, side: bool) -> dict[str, int]:
    """Extract {move_uci: mate_in} for winning forced mates from root stockfish_analysis."""
    out: dict[str, int] = {}
    for entry in (getattr(engine, "stockfish_analysis", None) or []):
        pv = entry.get("pv")
        if not pv:
            continue
        m_in = entry["score"].pov(side).mate()
        if m_in is not None and m_in > 0:
            out[pv[0].uci()] = m_in
    return out


def _shallow_candidate_eval(engine, board: chess.Board, move_uci: str, depth: int = 8) -> float | None:
    """One quick Stockfish read for an augmented (e.g. bait) candidate that
    usually sits outside the root multipv-5 scan."""
    try:
        mv = chess.Move.from_uci(move_uci)
        if mv not in board.legal_moves:
            return None
        after = board.copy(stack=False)
        after.push(mv)
    except Exception:
        return None
    outcome = after.outcome()
    if outcome is not None:
        if outcome.winner is None:
            return 0.0
        return float(extend_mate_score(2500)) if outcome.winner == engine.input_info["side"] else -2500.0
    try:
        info = engine.stockfish_engine.analyse(
            after, chess.engine.Limit(depth=depth, time=0.02)
        )
    except Exception:
        return None
    if isinstance(info, list):
        info = info[0] if info else None
    if not isinstance(info, dict) or info.get("score") is None:
        return None
    return float(cap_winning_mate_score(info["score"].pov(engine.input_info["side"])))


def _scan_bait_candidates(
    engine,
    board: chess.Board,
    move_probs: dict[str, float],
    *,
    max_scan: int = 18,
) -> list[str]:
    """Find low-time practical-trap candidates among the policy's top moves."""
    if not move_probs:
        return []
    urgency = scramble_urgency(
        engine, max_clock=TIME_SCRAMBLE_BAIT_MAX_OPP_CLOCK
    )
    if urgency <= 0.0:
        return []
    out: list[str] = []
    scanned = 0
    legal = board.legal_moves
    for u, p in move_probs.items():
        if float(p) < 0.004:
            break
        if scanned >= max_scan:
            break
        scanned += 1
        try:
            mv = chess.Move.from_uci(u)
        except ValueError:
            continue
        if mv not in legal:
            continue
        is_bait, _info = practical_bait_move_info(board, mv)
        if is_bait:
            out.append(u)
            if len(out) >= TIME_SCRAMBLE_BAIT_MAX_CANDIDATES:
                break
    return out


def _augment_scramble_root_moves(
    engine,
    board: chess.Board,
    root_moves: list[str],
    move_probs: dict[str, float],
    own_clock: float,
    *,
    bait_candidates: list[str] | None = None,
) -> list[str]:
    """Deterministically ensure critical low-time human instincts aren't missed
    when `k_root` narrows to 1..2 under `<15s` time pressure (zero RNG calls):
      1) Short winning forced mates (M1..M6) or queen promotions spotted in root scan,
      2) Plausible continuation with the exact piece currently under the mouse cursor,
      3) Pushing the designated lead passed pawn when decisively winning.
    """
    if own_clock >= SCRAMBLE_MOUSE_MAX_TIME or not move_probs:
        return root_moves

    out = list(root_moves)
    own_last_move = resolve_own_last_move(board, engine.input_info)
    cursor_sq = own_last_move.to_square if own_last_move is not None else None

    analysis = getattr(engine, "stockfish_analysis", None) or []
    top_sf_eval = 0
    if analysis:
        top_sf_eval = analysis[0]["score"].pov(board.turn).score(mate_score=2500)

    # 1. Short forced mates (M1..M6) or winning queen promotions.
    for entry in analysis:
        pv = entry.get("pv")
        if not pv:
            continue
        mv = pv[0]
        u = mv.uci()
        if u in out:
            continue
        pov = entry["score"].pov(board.turn)
        m_in = pov.mate()
        p = float(move_probs.get(u, 0.0))
        if m_in is not None and 0 < m_in <= 6 and (m_in <= 2 or p >= 0.008):
            out.append(u)
            break
        if mv.promotion == chess.QUEEN and pov.score(mate_score=2500) >= WIN_PLAN_MIN_EVAL and p >= 0.01:
            out.append(u)
            break

    # 2. Best plausible non-undo continuation with the piece under the cursor.
    if cursor_sq is not None:
        for u, p in move_probs.items():
            if p < 0.025:
                break
            if u in out:
                continue
            mv = chess.Move.from_uci(u)
            if mv.from_square == cursor_sq and (
                mv.to_square != own_last_move.from_square or board.is_capture(mv)
            ):
                out.append(u)
                break

    # 3. Lead passed-pawn push or clean piece-simplification trade when winning.
    if top_sf_eval >= WIN_PLAN_MIN_EVAL:
        lead_sq = designated_lead_passer(board, board.turn, cursor_sq=cursor_sq)
        if lead_sq is not None:
            for u, p in move_probs.items():
                if p < 0.015:
                    break
                if u in out:
                    continue
                mv = chess.Move.from_uci(u)
                if mv.from_square == lead_sq:
                    out.append(u)
                    break

    # 4. Low-clock practical bait/gamble: quiet move that leaves the moved
    # piece en prise while creating a counter-threat. Kept as a tuned, bounded
    # lever (never a blanket rule) and only injected in a both-sides scramble.
    if bait_candidates is None:
        bait_candidates = _scan_bait_candidates(engine, board, move_probs)
    for u in bait_candidates:
        if u not in out:
            out.append(u)

    return out


def _apply_downstream_pricing_and_bonuses(
    engine,
    board: chess.Board,
    game_phase: str,
    move_evals: dict[str, list],
    raw_move_probs: dict[str, float],
    *,
    prior_weight: float,
    prior_min_log_ratio: float = -3.5,
) -> tuple[dict[str, list], float, dict[str, float], dict[str, float], dict[str, float]]:
    """Shared repetition pricing, flag-insurance liquidation, endgame/scramble
    conversion progress + mouse-streak bonuses, and ALL-POSITION human log-prior."""
    move_evals = human_move_logic.equalize_decided_endgame_evals(
        board, move_evals, game_phase,
    )
    priced = human_move_logic.price_repetitions(engine, board, move_evals)

    has_self_clock = bool(engine.input_info.get("self_clock_times"))
    own_time = max(engine.input_info["self_clock_times"][-1], 1) if has_self_clock else 30.0
    opp_time = max(engine.input_info["opp_clock_times"][-1], 1) if engine.input_info.get("opp_clock_times") else 30.0
    top_pov = engine.stockfish_analysis[0]["score"].pov(board.turn) if engine.stockfish_analysis else None
    top_mate_in = top_pov.mate() if top_pov is not None else None
    top_sf_raw = top_pov.score(mate_score=2500) if top_pov is not None else 0
    valid_vals = [v[0] for v in priced.values() if v[0] is not None]
    best_cand_eval = max(valid_vals) if valid_vals else 0

    liq_urgency = liquidation.is_liquidation_active(
        board, own_time, opp_time, max(best_cand_eval, top_sf_raw),
        mate_in=top_mate_in,
    )
    liq_bonuses: dict[str, float] = {}
    if liq_urgency > 0.0:
        probed_captures = liquidation.probe_missing_captures(
            engine, board, priced, cap_winning_mate=True
        )
        if probed_captures:
            for uci, score in probed_captures.items():
                priced[uci] = [score, 1]
        raw_evals = {k: v[0] for k, v in priced.items() if v[0] is not None}
        liq_bonuses = liquidation.score_liquidation_moves(
            board, raw_evals, liq_urgency, mode="cp"
        )

    mate_map = _root_mate_map(engine, board.turn) if own_time <= WIN_SCRAMBLE_MAX_TIME else None
    progress_adjustments = human_move_logic.human_endgame_progress_adjustments(
        board,
        priced,
        game_phase,
        liq_urgency=liq_urgency,
        own_time=own_time if has_self_clock else None,
        input_info=engine.input_info,
        root_mate_map=mate_map,
    )
    mouse_adjustments = human_move_logic.human_scramble_mouse_adjustments(
        board,
        priced,
        own_time if has_self_clock else None,
        engine.input_info,
        progress_active=bool(progress_adjustments),
    )
    if mouse_adjustments:
        progress_adjustments = dict(progress_adjustments)
        for u, delta in mouse_adjustments.items():
            progress_adjustments[u] = progress_adjustments.get(u, 0.0) + delta

    tunnel_adjustments = tunnel_vision.adjustments(engine, board, priced)
    if tunnel_adjustments:
        progress_adjustments = dict(progress_adjustments)
        for u, delta in tunnel_adjustments.items():
            progress_adjustments[u] = progress_adjustments.get(u, 0.0) + delta

    # All-position human prior (min_eval=-100000 ungates it across all evals!)
    prior_adjustments = human_move_logic.compute_human_prior_adjustments(
        priced,
        raw_move_probs,
        liq_urgency=liq_urgency,
        min_eval=-100000.0,
        weight=prior_weight,
        min_log_ratio=prior_min_log_ratio,
    )
    return priced, liq_urgency, liq_bonuses, progress_adjustments, prior_adjustments


# ===========================================================================
# OPTION A: "recalibrated" — Targeted Pipeline Recalibration
# ===========================================================================

RECALIBRATED_PRIOR_WEIGHT = 24.0
RECALIBRATED_OPP_MIN_PROB = 0.06


def decide_breadth_recalibrated(engine, total_time: float | None = None) -> int:
    """Recalibrated candidate breadth for strong transformer policy nets.

    - Normalises thinking-time tiers by time control so 3+0 blitz doesn't
      automatically add +2/+3 root moves on routine thinks.
    - Cuts legacy safety-net floors (king danger +10 -> +2, endgame 7..8 -> 3..4)
      so ``playing_level`` (1..4) actually narrows the candidate window.
    """
    eff_t = tc_normalised_target_time(engine, total_time) if total_time is not None else 0.5
    base_no = int(engine.playing_level)
    if eff_t > 2.2:
        base_no += 2
    elif eff_t > 1.1:
        base_no += 1

    floor = 1
    game_phase = phase_of_game(engine.current_board)
    king_dang = king_danger(engine.current_board, engine.input_info["side"], game_phase)
    eff_mob = engine.lucas_analytics["eff_mob"]

    if eff_mob < EFF_MOB_TACTICAL_CUTOFF:
        if king_dang > KING_DANGER_THRESHOLD:
            no_moves = base_no + 2
        elif eff_mob > EFF_MOB_FORCED_CUTOFF and game_phase == "midgame":
            no_moves = max(base_no - 1, 1)
        elif game_phase == "endgame":
            no_moves = max(3, base_no + 1)
        else:
            no_moves = max(base_no - 1, 1)
    else:
        if game_phase == "endgame" and king_dang < KING_DANGER_THRESHOLD:
            no_moves = max(3, base_no + 1)
        elif king_dang > KING_DANGER_THRESHOLD:
            no_moves = base_no + 2
        else:
            floor = 1 if engine.playing_level <= 1 else 2
            no_moves = max(base_no - 1, floor)

    sharpness = engine.sharpness
    if (sharpness is not None
            and MODERATE_SHARPNESS_LO <= sharpness < MODERATE_SHARPNESS_HI
            and engine.playing_level >= 3):
        no_moves += min(1, engine.moderate_sharpness_breadth_bonus)

    if game_phase == "opening":
        no_moves += engine.opening_breadth_strength_bonus
    elif game_phase == "midgame":
        no_moves += engine.midgame_breadth_strength_bonus

    no_moves = max(no_moves + MOOD_BREADTH_DELTAS.get(engine.mood, 0), floor)
    engine.log += f"[recalibrated] Decided root breadth: {no_moves} (eff_t={eff_t:.2f}s)\n"
    return no_moves


def _funnel_reeval_step(
    engine,
    board: chess.Board,
    move_uci: str,
    ply_width: int,
    depth_left: int,
    prev_board: chess.Board | None,
    fens_chain: list | None,
    use_ponder: bool = False,
) -> tuple[float, int]:
    """Funnelled recursive human-reply lookahead for Option A.

    At each ply, narrows the reply shortlist by depth AND filters out low-prior
    replies (``p < RECALIBRATED_OPP_MIN_PROB``, always keeping top-1), so
    unexpected (<6%) tactical refutations are missed as humans miss them.
    """
    dummy_board = board.copy()
    dummy_board.push(chess.Move.from_uci(move_uci))

    outcome = dummy_board.outcome()
    if outcome is not None:
        if outcome.winner is None:
            return 0.0, 1
        if outcome.winner == engine.input_info["side"]:
            return float(extend_mate_score(2500)), 1
        return -2500.0, 1

    prev_prev = prev_board.copy() if prev_board is not None else None
    dummy_chain = (list(fens_chain) + [dummy_board.fen()]) if fens_chain else None
    reply_probs = engine.get_human_move_probs(
        dummy_board,
        prev_board=board.copy(),
        prev_prev_board=prev_prev,
        log=False,
        fens_chain=dummy_chain,
    )
    if not reply_probs:
        root_moves = list(dummy_board.legal_moves)
    else:
        items = list(reply_probs.items())
        filtered = [u for u, p in items[:ply_width] if p >= RECALIBRATED_OPP_MIN_PROB]
        if not filtered:
            filtered = [items[0][0]]
        root_moves = [chess.Move.from_uci(u) for u in filtered]

    sf_eng = engine.ponder_stockfish_engine if use_ponder else engine.stockfish_engine
    an = sf_eng.analyse(dummy_board, chess.engine.Limit(time=0.015), root_moves=root_moves)
    move_offset = 1 if dummy_board.turn != engine.input_info["side"] else 0
    if "pv" in an:
        reply_uci = an["pv"][0].uci()
        eval_ = float(cap_winning_mate_score(
            an["score"].pov(engine.input_info["side"]),
            move_offset=move_offset,
        ))
    else:
        reply_uci = root_moves[0].uci()
        eval_ = 0.0

    if depth_left <= 1 or reply_uci is None:
        return eval_, 1

    next_width = max(1, ply_width - 1)
    child_eval, child_d = _funnel_reeval_step(
        engine,
        dummy_board,
        reply_uci,
        next_width,
        depth_left - 1,
        prev_board=board.copy(),
        fens_chain=dummy_chain,
        use_ponder=use_ponder,
    )
    return child_eval, 1 + child_d


def get_human_move_recalibrated(engine, target_time: float = 0.5) -> str:
    """Option A move selection: stochastic nucleus shortlist + funnelled
    re-evaluation (no root-SF optimism clamp) + all-position human log-prior."""
    board = engine.current_board
    game_phase = phase_of_game(board)
    engine.log += f"[recalibrated] Game phase: {game_phase}\n"

    if game_phase == "opening":
        played_move_obj = opening_book.consult_book(engine, board)
        if played_move_obj is not None:
            engine.log += f"[recalibrated] Opening book move: {board.san(played_move_obj)}\n"
            return played_move_obj.uci()

    altered_move_dic, un_altered_move_dic = engine.get_human_move_dists(board)
    if not altered_move_dic:
        return engine.get_stockfish_move(log=False)

    fens_chain = engine.current_fen_chain()
    last_moves_for_contingency = list(engine.input_info.get("last_moves") or [])
    in_scramble = is_time_scramble_frenzy(engine)
    bait_urgency = scramble_urgency(engine, max_clock=TIME_SCRAMBLE_BAIT_MAX_OPP_CLOCK) if in_scramble else 0.0
    bait_candidates = _scan_bait_candidates(engine, board, altered_move_dic) if bait_urgency > 0.0 else []
    bait_set = set(bait_candidates)
    if in_scramble:
        biased: dict[str, float] = {}
        floor_moves = 0
        for u, p in altered_move_dic.items():
            if u not in bait_set and _move_requires_reaction_floor(board, u, fens_chain, last_moves_for_contingency):
                p *= SCRAMBLE_OWN_PLAN_CONTINGENT_PRIOR_FACTOR
                floor_moves += 1
            biased[u] = p
        total_p = sum(v for v in biased.values() if v > 0.0)
        if total_p > 0.0 and floor_moves:
            altered_move_dic = dict(sorted(((u, v / total_p) for u, v in biased.items() if v > 0.0), key=lambda kv: kv[1], reverse=True))
            engine.log += f"[recalibrated] time-scramble own-plan bias downweighted {floor_moves}/{len(biased)} contingent candidates\n"
    engine.last_move_probs = altered_move_dic
    tunnel_focus = tunnel_vision.prepare_focus(engine, board, altered_move_dic)

    no_root_moves = decide_breadth_recalibrated(engine, target_time)
    min_cands = 1 if (no_root_moves <= 1 or engine.playing_level <= 1) else 2
    root_moves = sample_human_root_candidates(
        altered_move_dic,
        no_root_moves,
        min_prob=0.015,
        dominant_prob=0.85,
        nucleus_p=0.86,
        power=1.15,
        min_candidates=min_cands,
    )
    own_clock_recal = max(engine.input_info["self_clock_times"][-1], 1) if engine.input_info.get("self_clock_times") else 30.0
    root_moves = _augment_scramble_root_moves(
        engine, board, root_moves, altered_move_dic, own_clock_recal,
        bait_candidates=bait_candidates if bait_candidates else None,
    )
    root_moves = tunnel_vision.augment_root_moves(
        board, tunnel_focus, altered_move_dic, root_moves
    )
    engine.log += f"[recalibrated] Nucleus root moves: {[board.san(chess.Move.from_uci(x)) for x in root_moves]}\n"

    assert engine.stockfish_analysis is not None
    human_move_evals: dict[str, float] = {}
    for ao in engine.stockfish_analysis:
        u = ao["pv"][0].uci()
        if u in root_moves:
            human_move_evals[u] = float(cap_winning_mate_score(ao["score"].pov(engine.input_info["side"])))
    # A bait candidate is usually outside the multipv-5 root scan; evaluate it
    # explicitly (one shallow read) so it can compete in the utility stage.
    for u in bait_candidates:
        if u in root_moves and u not in human_move_evals:
            ev = _shallow_candidate_eval(engine, board, u)
            if ev is not None:
                human_move_evals[u] = ev
    if not human_move_evals:
        return root_moves[0]

    # Node-budgeted funnel re-evaluation (TC-invariant node budget!)
    eff_t = tc_normalised_target_time(engine, target_time)
    node_budget = max(1, int(eff_t / 0.14))
    n_cands = len(root_moves)
    max_depth = min(3, 1 + max(0, int(engine.playing_level) - 1))
    depth = max(1, min(max_depth, node_budget // max(n_cands, 1)))
    opp_start_width = max(1, min(int(engine.playing_level) - 1, 2))

    prev_board = chess.Board(engine.input_info["fens"][-2]) if len(engine.input_info["fens"]) >= 2 else None
    fens_chain = engine.current_fen_chain()

    new_human_move_evals: dict[str, list] = {k: [v, 0] for k, v in human_move_evals.items()}
    t0 = time.time()
    # Spend budget in human-plausibility order; deliberately NO cap_re_evaluation_optimism!
    nodes_used = 0
    for u in root_moves:
        if u not in human_move_evals:
            continue
        if nodes_used >= node_budget and nodes_used > 0:
            break
        if (time.time() - t0) > max(0.08, target_time * 0.92):
            break
        ev, dc = _funnel_reeval_step(
            engine,
            board,
            u,
            opp_start_width,
            depth,
            prev_board=prev_board,
            fens_chain=fens_chain,
            use_ponder=False,
        )
        new_human_move_evals[u] = [ev, dc]
        nodes_used += dc

    (new_human_move_evals,
     liq_urgency,
     liq_bonuses,
     progress_adjustments,
     prior_adjustments) = _apply_downstream_pricing_and_bonuses(
        engine,
        board,
        game_phase,
        new_human_move_evals,
        un_altered_move_dic,
        prior_weight=RECALIBRATED_PRIOR_WEIGHT,
    )

    noise_dic = {"opening": 0.9, "midgame": 1.25, "endgame": 0.45}
    noise_phase = noise_dic[game_phase]
    best_eval_for_bait = max(
        (float(v[0]) for v in new_human_move_evals.values() if v[0] is not None),
        default=0.0,
    )
    eval_only_dic: dict[str, float] = {}
    for move_uci, (eval_, dc) in new_human_move_evals.items():
        base_noise_sd = 40.0 * (np.tanh(eval_ / (max(engine.playing_level, 1) * 50.0))) ** 2 + 24.0
        # TC-normalised eff_t prevents 3+0 blitz from dividing noise_sd by 3x
        noise_sd = engine.eval_noise_scale * 4.0 * base_noise_sd / (max(eff_t, 0.30) * (dc + 3.0))
        noise = np.random.randn() * noise_sd * noise_phase - DEPTH_PENALTY * (2 - dc)
        if dc == 0:
            noise -= ZERO_DEPTH_PENALTY

        move_obj = chess.Move.from_uci(move_uci)
        if board.is_capture(move_obj):
            capture_bonus = CAPTURE_BONUS * int(calculate_threatened_levels(move_obj.to_square, board.copy()))
        else:
            capture_bonus = 0.0

        if liq_urgency > 0.0 and eval_ > LIQUIDATE_HUMAN_EVAL_CAP:
            effective_eval = LIQUIDATE_HUMAN_EVAL_CAP + 0.1 * (eval_ - LIQUIDATE_HUMAN_EVAL_CAP)
        else:
            effective_eval = eval_

        own_plan_bonus = 0.0
        bait_bonus = 0.0
        is_bait = bool(bait_urgency > 0.0 and move_uci in bait_set)
        if is_bait:
            bait_loss = best_eval_for_bait - float(eval_)
            if 0.0 < bait_loss <= TIME_SCRAMBLE_BAIT_MAX_CP_LOSS:
                bait_bonus = TIME_SCRAMBLE_BAIT_BONUS_CP * bait_urgency
                engine.log += (
                    f"[recalibrated] time-scramble bait bonus {bait_bonus:.0f}cp "
                    f"(loss {bait_loss:.0f}cp, urgency {bait_urgency:.2f}) for "
                    f"{board.san(chess.Move.from_uci(move_uci))}\n"
                )
        if (not is_bait) and in_scramble and _move_requires_reaction_floor(board, move_uci, fens_chain, last_moves_for_contingency):
            own_plan_bonus = -SCRAMBLE_OWN_PLAN_CONTINGENT_UTILITY_PENALTY_CP
        eval_only_dic[move_uci] = (
            effective_eval
            + noise
            + capture_bonus
            + liq_bonuses.get(move_uci, 0.0)
            + progress_adjustments.get(move_uci, 0.0)
            + prior_adjustments.get(move_uci, 0.0)
            + own_plan_bonus
            + bait_bonus
        )

    top_move = max(eval_only_dic.keys(), key=lambda x: eval_only_dic[x])
    engine.log += f"[recalibrated] Chosen move: {board.san(chess.Move.from_uci(top_move))}\n"
    return top_move


# ===========================================================================
# OPTION B: "myopic_tree" — Tension-Guided Human Quiescence + Glance Eval
# ===========================================================================

MYOPIC_PRIOR_BETA_CP = 26.0
MYOPIC_LEAF_MIN_PROB = 0.07


def _clean_shallow_sf(engine):
    """Return a Stockfish instance isolated from ``calculate_analytics``'s
    depth-10 transposition table.

    ``engine.stockfish_scorer.engine`` is already spawned in ``Engine.__init__``
    and sits idle whenever a policy-net probability model is active. Using it
    (with ``Clear Hash`` once per move) guarantees ``Limit(depth=1)`` never
    reads cached depth-10 tactical refutations from the root analytics scan.
    """
    scorer = getattr(engine, "stockfish_scorer", None)
    sf = getattr(scorer, "engine", None)
    if sf is not None:
        return sf
    return engine.ponder_stockfish_engine


def _clear_sf_hash(sf) -> None:
    try:
        sf.configure({"Clear Hash": None})
    except chess.engine.EngineError:
        return


def _human_reply_subset(
    move_probs: dict[str, float],
    max_width: int,
    min_prob: float,
) -> list[str]:
    """Select up to ``max_width`` human-plausible replies above ``min_prob``
    (always keeping the single most natural human reply)."""
    if not move_probs:
        return []
    items = list(move_probs.items())
    out = [u for u, p in items[:max(1, max_width)] if p >= min_prob]
    if not out:
        out = [items[0][0]]
    return out


def _myopic_leaf_eval(
    engine,
    sf,
    board: chess.Board,
    own_side: bool,
    prev_board: chess.Board | None,
    fens_chain: list | None,
    leaf_width: int,
    leaf_min_prob: float = MYOPIC_LEAF_MIN_PROB,
    glance_depth: int = 1,
) -> float:
    """Human positional/capture "glance" evaluation at ``board``.

    Uses TT-clean ``Limit(depth=glance_depth)`` (1 on fast bullet glances, 2 on
    unhurried settled glances) restricted to the side-to-move's top
    ``leaf_width`` human-plausible replies (~0.5ms):
      - On a *settled/quiet* board, matches deep Stockfish's positional reading
        closely without deep tree calculation.
      - On an *unsettled* board where calculation ran out of budget, sees
        immediate 1-ply human recaptures while remaining blind to multi-move
        quiet forks, pins, or sub-threshold (<7%) computer shots beyond the leaf.
    """
    outcome = board.outcome()
    if outcome is not None:
        if outcome.winner is None:
            return 0.0
        return float(extend_mate_score(2500)) if outcome.winner == own_side else -2500.0

    prev_prev = prev_board.copy() if prev_board is not None else None
    probs = engine.get_human_move_probs(
        board,
        prev_board=prev_board,
        prev_prev_board=prev_prev,
        log=False,
        fens_chain=fens_chain,
    )
    reply_ucis = _human_reply_subset(probs, max_width=leaf_width, min_prob=leaf_min_prob)
    root_moves = [chess.Move.from_uci(u) for u in reply_ucis] if reply_ucis else list(board.legal_moves)

    an = sf.analyse(board, chess.engine.Limit(depth=max(1, glance_depth)), root_moves=root_moves)
    move_offset = 1 if board.turn != own_side else 0
    if "score" in an:
        return float(cap_winning_mate_score(an["score"].pov(own_side), move_offset=move_offset))
    return 0.0


def _leaf_glance_noise_sd(
    engine,
    tension: TensionBreakdown,
    game_phase: str,
    real_think_secs: float = 0.5,
    root_entropy: float = 1.1,
) -> float:
    """Perceptual uncertainty (cp std dev) of a human glance at a leaf node.

    - Settled/quiet leaf (``tension.is_settled == True``): low noise (~4-15 cp),
      damped on obvious low-entropy decisions (played quickly and cleanly) and
      higher on genuinely ambiguous multi-plan positions (where humans hesitate
      longer and still commit positional inaccuracies).
    - Unresolved/tense leaf (calculation stopped mid-complication while
      ``tension.score`` is still high): noise scales directly with residual
      model-free board tension (~35-95 cp), producing human misjudgements
      specifically in chaotic/unresolved positions and never random piece-drops
      in calm ones.
    """
    lvl = max(1, int(engine.playing_level))
    noise_scale = max(0.25, float(engine.eval_noise_scale) / 0.75)
    phase_mult = {"opening": 0.85, "midgame": 1.10, "endgame": 0.55}[game_phase]
    ambig_mult = 0.50 + 0.50 * min(1.30, max(0.0, root_entropy) / 1.25)
    gentle_time_damp = 1.0 / (max(1.0, min(2.6, real_think_secs / 0.70)) ** 0.40)

    sigma_quiet = (5.5 + 10.5 / lvl) * noise_scale * phase_mult * ambig_mult * gentle_time_damp
    if tension.is_settled:
        return float(sigma_quiet * (1.0 + 0.45 * tension.score))

    calm_time_damp = 1.0 / math.sqrt(max(0.75, min(2.5, real_think_secs / 0.55)))
    sigma_sharp = (26.0 + 45.0 / lvl) * noise_scale * phase_mult * math.sqrt(calm_time_damp)
    return float(sigma_quiet + sigma_sharp * min(1.45, tension.score))


def _expand_human_quiescence(
    engine,
    sf,
    board: chess.Board,
    own_side: bool,
    parent_glance: float,
    node_tension: TensionBreakdown,
    budget_box: list[int],
    ply_depth: int,
    max_plies: int,
    branch_width: int,
    min_branch_prob: float,
    leaf_width: int,
    game_phase: str,
    prev_board: chess.Board | None,
    fens_chain: list | None,
    real_think_secs: float = 0.5,
    root_entropy: float = 1.1,
    settled_glance_d: int = 1,
    force_blunder_check: bool = False,
) -> tuple[float, int, float]:
    """Selective human-quiescence tree expansion (ZERO Stockfish branch-picking).

    - Stops immediately when ``node_tension.is_settled`` is True (unless
      ``force_blunder_check`` asks for 1 proactive opponent-reply probe on an
      unhurried >=1s think), OR when the cognitive node budget ``budget_box[0]``
      / ``max_plies`` runs out.
    - When unsettled and budget remains, expands ONLY the policy net's salient
      human replies (``p >= min_branch_prob``, up to ``branch_width``) without
      asking Stockfish which reply to follow.
    - Returns ``(perceived_cp, plies_searched, leaf_residual_tension)``.
    """
    outcome = board.outcome()
    if outcome is not None:
        if outcome.winner is None:
            return 0.0, ply_depth, 0.0
        val = float(extend_mate_score(2500)) if outcome.winner == own_side else -2500.0
        return val, ply_depth, 0.0

    # Stopping rule: position has settled to a quiet state, or out of budget/horizon
    if (node_tension.is_settled and not force_blunder_check) or budget_box[0] <= 0 or ply_depth >= max_plies:
        sd = _leaf_glance_noise_sd(
            engine, node_tension, game_phase,
            real_think_secs=real_think_secs, root_entropy=root_entropy,
        )
        perceived = parent_glance + float(np.random.randn()) * sd
        return perceived, ply_depth, node_tension.score

    prev_prev = prev_board.copy() if prev_board is not None else None
    probs = engine.get_human_move_probs(
        board,
        prev_board=prev_board,
        prev_prev_board=prev_prev,
        log=False,
        fens_chain=fens_chain,
    )
    probe_width = min(2, branch_width) if (node_tension.is_settled and force_blunder_check) else branch_width
    replies = _human_reply_subset(probs, max_width=probe_width, min_prob=min_branch_prob)
    if not replies:
        sd = _leaf_glance_noise_sd(
            engine, node_tension, game_phase,
            real_think_secs=real_think_secs, root_entropy=root_entropy,
        )
        return parent_glance + float(np.random.randn()) * sd, ply_depth, node_tension.score

    is_own_turn = (board.turn == own_side)
    best_val = -1e9 if is_own_turn else 1e9
    best_res_tension = node_tension.score
    max_d = ply_depth
    next_width = max(1, branch_width - 1)
    next_min_prob = min(0.24, min_branch_prob * 1.30)

    expanded_any = False
    for u in replies:
        if budget_box[0] <= 0 and expanded_any:
            break
        budget_box[0] -= 1
        expanded_any = True

        child = board.copy()
        child.push(chess.Move.from_uci(u))
        child_chain = (list(fens_chain) + [child.fen()]) if fens_chain else None
        child_t_raw = compute_tension(child)
        g_depth = settled_glance_d if child_t_raw.is_settled else 1
        child_glance = _myopic_leaf_eval(
            engine,
            sf,
            child,
            own_side,
            prev_board=board.copy(),
            fens_chain=child_chain,
            leaf_width=max(1, leaf_width - 1),
            glance_depth=g_depth,
        )
        child_tension = compute_tension(
            child,
            eval_swing_cp=abs(child_glance - parent_glance),
        )
        v, d, res_t = _expand_human_quiescence(
            engine,
            sf,
            child,
            own_side,
            parent_glance=child_glance,
            node_tension=child_tension,
            budget_box=budget_box,
            ply_depth=ply_depth + 1,
            max_plies=max_plies,
            branch_width=next_width,
            min_branch_prob=next_min_prob,
            leaf_width=max(1, leaf_width - 1),
            game_phase=game_phase,
            prev_board=board.copy(),
            fens_chain=child_chain,
            real_think_secs=real_think_secs,
            root_entropy=root_entropy,
            settled_glance_d=settled_glance_d,
            force_blunder_check=False,
        )
        max_d = max(max_d, d)
        if is_own_turn:
            if v > best_val:
                best_val = v
                best_res_tension = res_t
        else:
            if v < best_val:
                best_val = v
                best_res_tension = res_t

    return float(best_val), max_d, best_res_tension


def decide_breadth_myopic(engine, total_time: float | None = None) -> int:
    """Model-free tension- and pace-aware root candidate cap for Option B."""
    real_t = float(total_time) if total_time is not None else 0.5
    eff_t = tc_normalised_target_time(engine, real_t)
    lvl = max(1, int(engine.playing_level))
    root_t = compute_tension(engine.current_board)

    k = lvl
    # Tense/unsettled boards warrant checking an extra candidate when think time permits
    if not root_t.is_settled and (eff_t >= 0.75 or real_t >= 1.4) and lvl >= 2:
        k += 1
    if eff_t > 1.75 or (real_t >= 1.8 and lvl >= 2):
        k += 1
    elif eff_t < 0.32 and real_t < 0.55:
        k -= 1

    if engine.mood in ("cocky", "hurry", "tilted"):
        k -= 1
    elif engine.mood == "cautious":
        k += 1

    floor = 1 if (lvl <= 1 or (eff_t < 0.28 and real_t < 0.50)) else 2
    cap = lvl + 2
    return max(floor, min(cap, k))


def _myopic_quiescence_budget(engine, real_target_time: float) -> tuple[int, int, int, float, int]:
    """Return ``(extra_node_budget, max_plies, branch_width, min_branch_prob, leaf_width)``
    from ``playing_level``, clock, mood, and real wall-clock ``real_target_time``.

    Cognitive calculation capacity scales with real seconds of human thought
    (so 1.8s in 3+0 blitz genuinely calculates deeper and blunder-checks more
    thoroughly than 0.5s in 1+0 bullet, matching the real human accuracy jump
    from 1+0 to 3+0 without reaching superhuman 14-ply Stockfish accuracy).
    """
    lvl = max(1, int(engine.playing_level))
    own_time = max(engine.input_info["self_clock_times"][-1], 1) if engine.input_info.get("self_clock_times") else 30.0
    t_sec = max(0.10, float(real_target_time))

    if own_time < 8.0 or t_sec < 0.34:
        extra_nodes = max(0, lvl - 2)
        max_plies = 2
    else:
        extra_nodes = max(1, round((0.8 + 1.5 * lvl) * min(3.2, 0.45 + 0.90 * t_sec)))
        max_plies = min(5, 1 + lvl + (1 if t_sec > 1.15 else 0))

    if engine.mood in ("tilted", "hurry"):
        extra_nodes = max(0, extra_nodes // 2)
        max_plies = max(1, max_plies - 1)

    branch_w = max(1, min(lvl, 2 if lvl <= 2 else 3))
    min_prob = max(0.07, 0.17 - 0.03 * lvl)
    leaf_w = max(1, min(lvl + (1 if t_sec >= 1.10 and lvl >= 2 else 0), 4))
    return extra_nodes, max_plies, branch_w, min_prob, leaf_w


def _move_requires_reaction_floor(
    board: chess.Board,
    move_uci: str,
    fens_chain: list[str],
    last_moves: list[str],
) -> bool:
    """Cheap static contingency check for candidate filtering."""
    if len(fens_chain) < 2:
        return False
    try:
        prev_board = chess.Board(fens_chain[-2])
        prev_prev_board = chess.Board(fens_chain[-3]) if len(fens_chain) >= 3 else None
        res = assess_move_contingency(
            board,
            move_uci,
            prev_board=prev_board,
            prev_prev_board=prev_prev_board,
            last_moves=list(last_moves),
        )
        return bool(res.requires_reaction_floor)
    except Exception:
        return False


def get_human_move_myopic(engine, target_time: float = 0.5) -> str:
    """Option B move selection:
      1. System-1 nucleus proposal from ``P_human``
      2. 1-ply TT-clean ``depth=1`` glance + model-free ``compute_tension`` check
      3. Selective human-quiescence expansion ONLY on unsettled branches until
         settled or node budget exhausted (residual leaf tension drives glance noise)
      4. Prior-weighted utility selection (no high-temp random throws in calm positions)."""
    board = engine.current_board
    game_phase = phase_of_game(board)
    engine.log += f"[myopic_tree] Game phase: {game_phase}\n"

    if game_phase == "opening":
        played_move_obj = opening_book.consult_book(engine, board)
        if played_move_obj is not None:
            engine.log += f"[myopic_tree] Opening book move: {board.san(played_move_obj)}\n"
            return played_move_obj.uci()

    altered_move_dic, un_altered_move_dic = engine.get_human_move_dists(board)
    if not altered_move_dic:
        return engine.get_stockfish_move(log=False)

    eff_t = tc_normalised_target_time(engine, target_time)
    real_t = max(0.10, float(target_time))
    init_t = float(engine.input_info.get("base_initial_time") or engine.input_info.get("self_initial_time") or 60.0)
    fens_chain = engine.current_fen_chain()
    last_moves_for_contingency = list(engine.input_info.get("last_moves") or [])
    in_scramble = is_time_scramble_frenzy(engine)
    if in_scramble:
        # Ultrabullet humans often ignore the opponent's last move and play
        # their own pre-planned move; downweight candidates that require the
        # contingent reaction floor when a pre-legal own-plan move exists.
        biased: dict[str, float] = {}
        floor_moves = 0
        for u, p in altered_move_dic.items():
            if _move_requires_reaction_floor(
                board, u, fens_chain, last_moves_for_contingency
            ):
                p *= SCRAMBLE_OWN_PLAN_CONTINGENT_PRIOR_FACTOR
                floor_moves += 1
            biased[u] = p
        total_p = sum(v for v in biased.values() if v > 0.0)
        if total_p > 0.0 and floor_moves:
            altered_move_dic = dict(
                sorted(
                    ((u, v / total_p) for u, v in biased.items() if v > 0.0),
                    key=lambda kv: kv[1],
                    reverse=True,
                )
            )
            engine.log += (
                f"[myopic_tree] time-scramble own-plan bias downweighted "
                f"{floor_moves}/{len(biased)} contingent candidates\n"
            )
    engine.last_move_probs = altered_move_dic
    tunnel_focus = tunnel_vision.prepare_focus(engine, board, altered_move_dic)
    root_ent = policy_entropy(altered_move_dic)
    k_root = decide_breadth_myopic(engine, target_time)
    min_cands = 1 if (k_root <= 1 or engine.playing_level <= 1) else 2
    is_unhurried_tc = (init_t >= 120.0 or real_t >= 1.0)
    root_moves = sample_human_root_candidates(
        altered_move_dic,
        k_root,
        min_prob=0.018 if is_unhurried_tc else 0.020,
        dominant_prob=0.87 if is_unhurried_tc else 0.84,
        nucleus_p=0.92 if is_unhurried_tc else 0.88,
        power=1.12,
        min_candidates=min_cands,
    )

    sf = _clean_shallow_sf(engine)
    _clear_sf_hash(sf)

    extra_nodes, max_plies, branch_w, min_prob, leaf_w = _myopic_quiescence_budget(engine, real_t)
    own_side = engine.input_info["side"]
    prev_root = chess.Board(fens_chain[-2]) if len(fens_chain) >= 2 else None
    own_clock = max(engine.input_info["self_clock_times"][-1], 1) if engine.input_info.get("self_clock_times") else 30.0
    root_moves = _augment_scramble_root_moves(engine, board, root_moves, altered_move_dic, own_clock)
    root_moves = tunnel_vision.augment_root_moves(
        board, tunnel_focus, altered_move_dic, root_moves
    )
    settled_glance_d = 2 if (int(engine.playing_level) >= 2 and own_clock >= 10.0 and (init_t >= 120.0 or real_t >= 0.80)) else 1

    # Baseline glance of current root position to measure 1-step TD eval swings
    root_glance = _myopic_leaf_eval(
        engine, sf, board, own_side, prev_board=prev_root, fens_chain=fens_chain, leaf_width=leaf_w
    )
    root_tension = compute_tension(board)

    # First pass: 1-ply glance + model-free tension check on every root candidate
    first_pass: list[tuple[str, chess.Board, list | None, float, TensionBreakdown]] = []
    for u in root_moves:
        child = board.copy()
        child.push(chess.Move.from_uci(u))
        child_chain = (list(fens_chain) + [child.fen()]) if fens_chain else None
        t_geom = compute_tension(child)
        g1 = _myopic_leaf_eval(
            engine, sf, child, own_side, prev_board=board.copy(), fens_chain=child_chain,
            leaf_width=leaf_w, glance_depth=(settled_glance_d if t_geom.is_settled else 1),
        )
        t1 = compute_tension(child, eval_swing_cp=abs(g1 - root_glance))
        first_pass.append((u, child, child_chain, g1, t1))

    # Spend the cognitive node budget in order of candidate urgency:
    # unsettled high-tension + high-human-prior moves get expanded first;
    # on >=1.0s unhurried thinks with spare budget, leading settled candidates
    # also get a 1-ply opponent threat/blunder-check probe (catching 2-square
    # pseudo-sacrifices like 4.Bc4?! Nxe4! 5.Nxe4 d5! when thinking deeply).
    order = sorted(
        range(len(first_pass)),
        key=lambda i: (
            0 if first_pass[i][4].is_settled else 1,
            first_pass[i][4].score + 0.35 * float(altered_move_dic.get(first_pass[i][0], 0.0)),
        ),
        reverse=True,
    )

    budget_box = [extra_nodes]
    allow_settled_blunder_check = (real_t >= 1.0 and int(engine.playing_level) >= 2)
    tree_evals: dict[str, list] = {}
    leaf_tensions: dict[str, float] = {}
    for rank_i, idx in enumerate(order):
        u, child, child_chain, g1, t1 = first_pass[idx]
        do_blunder_probe = (
            allow_settled_blunder_check
            and t1.is_settled
            and budget_box[0] >= 2
            and rank_i < 2
        )
        val, dc, res_t = _expand_human_quiescence(
            engine,
            sf,
            child,
            own_side,
            parent_glance=g1,
            node_tension=t1,
            budget_box=budget_box,
            ply_depth=1,
            max_plies=max_plies,
            branch_width=branch_w,
            min_branch_prob=min_prob,
            leaf_width=leaf_w,
            game_phase=game_phase,
            prev_board=board.copy(),
            fens_chain=child_chain,
            real_think_secs=real_t,
            root_entropy=root_ent,
            settled_glance_d=settled_glance_d,
            force_blunder_check=do_blunder_probe,
        )
        tree_evals[u] = [val, dc]
        leaf_tensions[u] = res_t

    summary = {
        board.san(chess.Move.from_uci(k)): (round(v[0], 1), f"d={v[1]}", f"resT={leaf_tensions[k]:.2f}")
        for k, v in tree_evals.items()
    }
    engine.log += (
        f"[myopic_tree] rootT={root_tension.score:.2f} (settled={root_tension.is_settled}), "
        f"budget={extra_nodes - budget_box[0]}/{extra_nodes} extra nodes: {summary}\n"
    )

    lvl = max(1, int(engine.playing_level))
    prior_beta = MYOPIC_PRIOR_BETA_CP * (1.15 if eff_t < 0.48 else 1.0) * (1.12 if lvl <= 2 else 1.0)

    (priced_evals,
     liq_urgency,
     liq_bonuses,
     progress_adjustments,
     prior_adjustments) = _apply_downstream_pricing_and_bonuses(
        engine,
        board,
        game_phase,
        tree_evals,
        un_altered_move_dic,
        prior_weight=prior_beta,
        prior_min_log_ratio=-3.5,
    )

    utilities: dict[str, float] = {}
    for u, (eval_, _dc) in priced_evals.items():
        if liq_urgency > 0.0 and eval_ > LIQUIDATE_HUMAN_EVAL_CAP:
            effective_eval = LIQUIDATE_HUMAN_EVAL_CAP + 0.1 * (eval_ - LIQUIDATE_HUMAN_EVAL_CAP)
        else:
            effective_eval = eval_

        move_obj = chess.Move.from_uci(u)
        if board.is_capture(move_obj):
            cbon = 0.5 * CAPTURE_BONUS * int(calculate_threatened_levels(move_obj.to_square, board.copy()))
        else:
            cbon = 0.0

        own_plan_bonus = 0.0
        if in_scramble and _move_requires_reaction_floor(
            board, u, fens_chain, last_moves_for_contingency
        ):
            own_plan_bonus = -SCRAMBLE_OWN_PLAN_CONTINGENT_UTILITY_PENALTY_CP
        utilities[u] = (
            effective_eval
            + cbon
            + liq_bonuses.get(u, 0.0)
            + progress_adjustments.get(u, 0.0)
            + prior_adjustments.get(u, 0.0)
            + own_plan_bonus
        )

    chosen = max(utilities.keys(), key=lambda u: utilities[u])
    util_san = {board.san(chess.Move.from_uci(k)): round(v, 1) for k, v in utilities.items()}
    engine.log += f"[myopic_tree] Utilities: {util_san} -> chosen {board.san(chess.Move.from_uci(chosen))}\n"
    return chosen


# ===========================================================================
# Human-filtered Pondering for Option A & Option B
# ===========================================================================

def human_fast_ponder(
    engine,
    board: chess.Board,
    max_opp_replies: int,
    fens_chain: list | None = None,
    myopic: bool = False,
) -> dict[str, str] | None:
    """Fast policy-filtered pondering (replaces raw ``stockfish_ponder`` so
    cached instant replies stay human-filtered rather than pure SF depth-8 PVs)."""
    if board.outcome() is not None or max_opp_replies <= 0:
        return None

    opp_probs = engine.get_human_move_probs(board, log=False, fens_chain=fens_chain)
    if not opp_probs:
        return None
    opp_moves = list(opp_probs.keys())[:max_opp_replies]

    own_side = engine.input_info["side"]
    lvl = max(1, int(engine.playing_level))
    init_t = float(engine.input_info.get("base_initial_time") or engine.input_info.get("self_initial_time") or 60.0)
    ponder_glance_d = 2 if (init_t >= 120.0 and lvl >= 2) else 1
    sf = _clean_shallow_sf(engine) if myopic else engine.ponder_stockfish_engine
    if myopic:
        _clear_sf_hash(sf)

    return_dic: dict[str, str] = {}
    for opp_uci in opp_moves:
        after_opp = board.copy()
        after_opp.push(chess.Move.from_uci(opp_uci))
        if after_opp.outcome() is not None:
            continue
        child_chain = (list(fens_chain) + [after_opp.fen()]) if fens_chain else None
        our_probs = engine.get_human_move_probs(
            after_opp, prev_board=board, log=False, fens_chain=child_chain
        )
        if not our_probs:
            continue
        if myopic:
            t_opp = compute_tension(after_opp)
            top_our_p = next(iter(our_probs.values()), 0.0)
            # Do not pre-can an instant ponder reply into an unresolved tactical
            # board unless our reply is an obvious automatic recapture/response.
            if not t_opp.is_settled and top_our_p < 0.72:
                continue
        k_resp = max(1, min(lvl, 2 if myopic else 3))
        cands = sample_human_root_candidates(
            our_probs,
            k_resp,
            min_prob=0.025,
            dominant_prob=0.84,
            nucleus_p=0.88,
            min_candidates=1 if lvl <= 1 else min(2, len(our_probs)),
        )
        if len(cands) == 1:
            return_dic[after_opp.board_fen()] = cands[0]
            continue

        if myopic:
            best_u, best_score = cands[0], -1e9
            p_max = max(float(our_probs.get(c, 1e-6)) for c in cands)
            g_phase = phase_of_game(after_opp)
            ent_opp = policy_entropy(our_probs)
            base_g = _myopic_leaf_eval(
                engine, sf, after_opp, own_side, prev_board=board,
                fens_chain=child_chain, leaf_width=max(1, min(lvl, 2)),
                glance_depth=ponder_glance_d,
            )
            for c in cands:
                b2 = after_opp.copy()
                b2.push(chess.Move.from_uci(c))
                c2_chain = (list(child_chain) + [b2.fen()]) if child_chain else None
                t2_geom = compute_tension(b2)
                val = _myopic_leaf_eval(
                    engine, sf, b2, own_side, prev_board=after_opp,
                    fens_chain=c2_chain, leaf_width=max(1, min(lvl, 2)),
                    glance_depth=(ponder_glance_d if t2_geom.is_settled else 1),
                )
                t2 = compute_tension(b2, eval_swing_cp=abs(val - base_g))
                sd = 0.45 * _leaf_glance_noise_sd(engine, t2, g_phase, root_entropy=ent_opp)
                prior_adj = MYOPIC_PRIOR_BETA_CP * max(math.log(max(float(our_probs.get(c, 1e-6)), 1e-6) / p_max), -3.5)
                sc = val + prior_adj + float(np.random.randn()) * sd
                if sc > best_score:
                    best_score = sc
                    best_u = c
            return_dic[after_opp.board_fen()] = best_u
        else:
            rm = [chess.Move.from_uci(c) for c in cands]
            an = sf.analyse(after_opp, chess.engine.Limit(depth=6, time=0.015), multipv=len(rm), root_moves=rm)
            if isinstance(an, dict):
                an = [an]
            p_max = max(float(our_probs.get(c, 1e-6)) for c in cands)
            best_u, best_score = cands[0], -1e9
            for entry in an:
                if "pv" not in entry:
                    continue
                u = entry["pv"][0].uci()
                ev = float(cap_winning_mate_score(entry["score"].pov(own_side)))
                prior_adj = RECALIBRATED_PRIOR_WEIGHT * max(math.log(max(float(our_probs.get(u, 1e-6)), 1e-6) / p_max), -3.5)
                sc = ev + prior_adj + np.random.randn() * 22.0
                if sc > best_score:
                    best_score = sc
                    best_u = u
            return_dic[after_opp.board_fen()] = best_u

    return return_dic or None
