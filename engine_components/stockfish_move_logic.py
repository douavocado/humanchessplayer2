"""Fast, filter-free move selection extracted verbatim from engine.Engine.

get_stockfish_move is the "no human filters" path: strictly grades
Stockfish's candidate moves by eval and hand-distance, with no NN move-prob
step. Used when there isn't time to run the full human-filtered pipeline
(deep scrambles) -- includes the flag-race autopilot (eval cap + blind-move
chance keyed off the per-game game_scramble_skill draw) that reproduces
the human catastrophe tail of missed/thrown mates under a flagging clock.

Fourth slice of the engine.py strangler-fig extraction (see
testing/engine_parity/ for the regression harness). Verbatim move
(self -> engine), no interface redesign.
"""
import random

import numpy as np

import chess

from common.utils import extend_mate_score
from engine_components import human_move_logic
from engine_components.liquidation import (
    is_liquidation_active,
    probe_missing_captures,
    score_liquidation_moves,
)
from common.board_information import (
    focused_win_conversion_score,
    mouse_streak_score,
    move_progress_score,
    resolve_own_last_move,
    seen_position_keys,
)
from common.constants import (
    FLAG_RACE_TIME, FLAG_RACE_EVAL_CAP,
    FLAG_RACE_CAP_MIN, FLAG_RACE_CAP_MAX, FLAG_RACE_BLIND_P_MAX,
    PROGRESS_MIN_EVAL, PROGRESS_EVAL_TOLERANCE,
    SCRAMBLE_MOUSE_MAX_TIME, WIN_PLAN_MIN_EVAL, WIN_SCRAMBLE_MAX_TIME,
)


def _priority_scramble_entries(board: chess.Board, analysis: list, cursor_sq: int | None) -> list:
    """Entries that must never be dropped by the 60% candidate subsample:
    top engine move, forced mates, promotions, piece captures, and cursor-piece moves."""
    if not analysis:
        return []
    must_keep = []
    seen_ids = set()
    for idx, entry in enumerate(analysis):
        pv = entry.get("pv")
        if not pv:
            continue
        mv = pv[0]
        pov = entry["score"].pov(board.turn)
        mate_in = pov.mate()
        keep = (
            idx == 0
            or (mate_in is not None and mate_in > 0)
            or mv.promotion is not None
            or (cursor_sq is not None and mv.from_square == cursor_sq)
            or (board.is_capture(mv) and board.piece_type_at(mv.to_square) in (
                chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN
            ))
        )
        if keep and id(entry) not in seen_ids:
            must_keep.append(entry)
            seen_ids.add(id(entry))
    return must_keep


def get_stockfish_move(engine, board=None, analysis=None, last_move_uci=None, log=True):
    """ Uses board information to get a move strictly from stockfish with no human
        filters. Very fast, and only called for in necessary situations (when in
        super low time)

        Returns a move_uci string of move made
    """
    # If no kwargs given, then assume we are using the current position
    if board is None:
        board = engine.current_board.copy()

    if analysis is None :
        analysis = engine.stockfish_analysis

    own_last_move_obj = resolve_own_last_move(board, engine.input_info, last_move_uci=last_move_uci)
    cursor_sq = own_last_move_obj.to_square if own_last_move_obj is not None else None
    own_time = max(engine.input_info["self_clock_times"][-1],1)
    opp_time = max(engine.input_info["opp_clock_times"][-1],1)

    # take a random sample from the moves given by our stockfish analysis object.
    # Under time pressure always retain top moves, mates, promotions, captures,
    # and moves of the piece under the cursor; outside the scramble band keep
    # the original unbiased subsample.
    total_moves = len(analysis)
    sample_n = max(int(total_moves*0.6),1)
    if log:
        engine.log += "Choosing to sample {} moves from analysis object. \n".format(sample_n)
    sampled_moves = random.sample(analysis, sample_n)
    if own_time < SCRAMBLE_MOUSE_MAX_TIME:
        sampled_ids = {id(e) for e in sampled_moves}
        for prio_entry in _priority_scramble_entries(board, analysis, cursor_sq):
            if id(prio_entry) not in sampled_ids:
                sampled_moves.append(prio_entry)
                sampled_ids.add(id(prio_entry))

    move_eval_dic = {}
    mate_in_dic = {}
    for entry in sampled_moves:
        uci = entry["pv"][0].uci()
        pov = entry["score"].pov(board.turn)
        move_eval_dic[uci] = extend_mate_score(pov.score(mate_score=2500))
        m_in = pov.mate()
        if m_in is not None and m_in > 0:
            mate_in_dic[uci] = m_in

    # move_progress_score below already penalises A-B-A shuffles, but only as
    # far back as the 7-ply move stack and only as an appeal penalty. Price an
    # actual threefold as the draw it is, using the whole-game history.
    move_eval_dic = {k: v[0] for k, v in human_move_logic.price_repetitions(
        engine, board, {k: [v, 0] for k, v in move_eval_dic.items()}, log=log).items()}
    top_engine_move = max(move_eval_dic.keys(), key= lambda x: move_eval_dic[x])

    # Check flag-insurance / opponent-piece liquidation before the mate/endgame
    # early-returns: when we are low and decently behind on clock, decisively
    # ahead (without an immediate M1/M2), and the opponent still has 1..4
    # non-king pieces/pawns, prefer stripping their mating material first; once
    # they are down to a bare king, liq_urgency drops to 0 and normal closing
    # logic resumes.
    top_pov = analysis[0]["score"].pov(board.turn) if analysis else None
    top_mate_in = top_pov.mate() if top_pov is not None else None
    top_analysis_eval = (
        extend_mate_score(top_pov.score(mate_score=2500))
        if top_pov is not None else max(move_eval_dic.values())
    )
    gate_eval = max(max(move_eval_dic.values()), top_analysis_eval)
    liq_urgency = is_liquidation_active(board, own_time, opp_time, gate_eval, mate_in=top_mate_in)

    best_mate_move = min(mate_in_dic.keys(), key=lambda u: mate_in_dic[u]) if mate_in_dic else None
    best_mate_dist = mate_in_dic[best_mate_move] if best_mate_move is not None else None

    if (
        liq_urgency == 0.0
        and best_mate_dist is not None
        and best_mate_dist <= 15
        and own_time <= WIN_SCRAMBLE_MAX_TIME
    ):
        # Close spotted short mates reliably regardless of whether opp_time > own_time:
        # M1/M2 are immediate tactical finishes; M3..M15 fire frequently while
        # still leaving the downstream conversion/mate bonus to rank them cleanly.
        close_prob = 0.88 if best_mate_dist <= 2 else (0.55 if best_mate_dist <= 5 else 0.40)
        if np.random.random() < close_prob:
            if log:
                engine.log += "Spotted mate in {} ({}s left). Playing {} to close the game. \n".format(
                    best_mate_dist, own_time, best_mate_move)
            return best_mate_move
        else:
            if log:
                engine.log += "Spotted mate in {}, continuing to fast appeal scoring. \n".format(best_mate_dist)
    elif liq_urgency == 0.0:
        no_pieces = len(chess.SquareSet(board.occupied))
        if no_pieces < 10 and engine.mood == "hurry": # less than 10 pieces including kings
            # with some probability play best move
            if np.random.random() < 0.15:
                if log:
                    engine.log += "Less than 10 pieces on the board, playing top engine move to close the game. \n"
                return top_engine_move
            else:
                if log:
                    engine.log += "Less than 10 pieces on the board, but by chance not playing top engine move. \n"
    if log:
        engine.log += "Sampled the following moves and their corresponding evals: {} \n".format(move_eval_dic)

    if liq_urgency > 0.0:
        probed_captures = probe_missing_captures(engine, board, move_eval_dic, cap_winning_mate=False)
        if probed_captures:
            move_eval_dic.update(probed_captures)
            if log:
                engine.log += "Flag-insurance (urgency {:.2f}): probed missing captures {}. \n".format(
                    liq_urgency, probed_captures)

    move_distance_dic = {}
    streak_bonus_dic = {}
    scramble_undo_dic = {}
    for move_uci in move_eval_dic.keys():
        move_obj = chess.Move.from_uci(move_uci)
        dist_cost, streak_bon, undo_pen = mouse_streak_score(
            board, move_obj, own_last_move_obj, own_time
        )
        move_distance_dic[move_uci] = dist_cost
        streak_bonus_dic[move_uci] = streak_bon
        scramble_undo_dic[move_uci] = undo_pen

    if log:
        engine.log += "Evaluated mouse distance costs: {} \n".format(
            {k: round(v, 2) for k, v in move_distance_dic.items()})

    # Conversion progress + focused winning plan.
    progress_scores = {}
    focused_win_scores = {}
    best_raw_eval = max(move_eval_dic.values())
    seen_keys = seen_position_keys(board)
    if best_raw_eval >= PROGRESS_MIN_EVAL:
        progress_scores = {
            move_uci: move_progress_score(board, chess.Move.from_uci(move_uci),
                                          seen_keys=seen_keys, own_last_move=own_last_move_obj)
            for move_uci in move_eval_dic.keys()
        }
    if best_raw_eval >= WIN_PLAN_MIN_EVAL and liq_urgency == 0.0:
        focused_win_scores = {
            move_uci: focused_win_conversion_score(
                board,
                chess.Move.from_uci(move_uci),
                own_time=own_time,
                best_eval=best_raw_eval,
                mate_in=mate_in_dic.get(move_uci),
                cursor_sq=cursor_sq,
            )
            for move_uci in move_eval_dic.keys()
        }

    is_blind_move = False
    if own_time < FLAG_RACE_TIME:
        skill = engine.game_scramble_skill
        if skill is None:
            eval_cap = FLAG_RACE_EVAL_CAP
            blind_p = 0.0
        else:
            eval_cap = FLAG_RACE_CAP_MIN + skill * (FLAG_RACE_CAP_MAX - FLAG_RACE_CAP_MIN)
            blind_p = FLAG_RACE_BLIND_P_MAX * (1 - skill) ** 2
        if np.random.random() < blind_p:
            is_blind_move = True
            appeal_eval_dic = {m: 0 for m in move_eval_dic}
            if log:
                engine.log += "Scramble blind move (skill {:.2f}, p {:.3f}): dropping evals, picking on hand distance and noise alone. \n".format(skill, blind_p)
        else:
            appeal_eval_dic = {m: min(v, eval_cap) for m, v in move_eval_dic.items()}
            if log:
                engine.log += "Scramble eval cap for this game: {:.0f} (skill {}). \n".format(
                    eval_cap, "unsampled" if skill is None else "{:.2f}".format(skill))
    else:
        appeal_eval_dic = move_eval_dic

    best_appeal_eval = max(appeal_eval_dic.values())
    move_progress_dic = {move_uci: 0.0 for move_uci in move_eval_dic.keys()}
    if progress_scores or focused_win_scores:
        for move_uci in move_eval_dic.keys():
            bonus, penalty = progress_scores.get(move_uci, (0.0, 0.0))
            f_bonus, f_penalty = focused_win_scores.get(move_uci, (0.0, 0.0))
            tot_bonus = bonus + f_bonus
            tot_penalty = penalty + f_penalty
            if appeal_eval_dic[move_uci] < best_appeal_eval - PROGRESS_EVAL_TOLERANCE:
                tot_bonus = 0.0
            move_progress_dic[move_uci] = tot_bonus - tot_penalty
        if log:
            engine.log += "Winning position, scoring conversion progress per move: {} \n".format(
                {m: round(v, 2) for m, v in move_progress_dic.items() if v != 0.0})

    # Apply same-piece streak bonus (only when move stays within tolerance of
    # best perceived eval) and immediate-undo penalty (only when progress_scores
    # hasn't already penalised the undo).
    has_non_undo_peer = any(
        scramble_undo_dic[m] == 0.0 and appeal_eval_dic[m] >= best_appeal_eval - PROGRESS_EVAL_TOLERANCE
        for m in move_eval_dic
    )
    mouse_streak_net = {}
    for move_uci in move_eval_dic.keys():
        s_bon = streak_bonus_dic[move_uci]
        if appeal_eval_dic[move_uci] < best_appeal_eval - PROGRESS_EVAL_TOLERANCE:
            s_bon = 0.0
        u_pen = 0.0
        if not progress_scores and has_non_undo_peer:
            u_pen = scramble_undo_dic[move_uci]
        mouse_streak_net[move_uci] = s_bon - u_pen

    liq_bonuses = {}
    if liq_urgency > 0.0 and not is_blind_move:
        liq_bonuses = score_liquidation_moves(board, move_eval_dic, liq_urgency, mode="appeal")
        if liq_bonuses and log:
            engine.log += "Flag-insurance liquidation bonuses (urgency {:.2f}): {} \n".format(
                liq_urgency, {m: round(v, 2) for m, v in liq_bonuses.items()})

    move_appealing_dic = {
        move_uci: (
            10
            + appeal_eval_dic[move_uci] * (own_time + 5) / 2000
            - move_distance_dic[move_uci]
            + mouse_streak_net[move_uci]
            + move_progress_dic[move_uci]
            + liq_bonuses.get(move_uci, 0.0)
        )
        for move_uci in move_eval_dic.keys()
    }
    if log:
        engine.log += "Combining both the dictionary preferences, we have their move preferences: {} \n".format(move_appealing_dic)
    # Add noise to introduce randomness. The lower our time, the more the noise
    noise_level = (15 - own_time) / 15
    move_appealing_dic = {move_uci: move_appealing_dic[move_uci] + noise_level*np.random.randn() for move_uci in move_appealing_dic.keys()}
    if log:
        engine.log += "Appealingness after adding noise: {} \n".format(move_appealing_dic)

    move_chosen = max(move_appealing_dic.keys(), key=lambda x: move_appealing_dic[x])
    if log:
        engine.log += "Chosen stockfish move under time pressure: {} \n".format(move_chosen)
    return move_chosen
