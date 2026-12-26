"""Premove search, extracted verbatim from engine.Engine.

get_premove finds a move to queue while it isn't our turn: takeback
premoves first (best-takeback check), then an opponent-best-reply
simulation (opening book if in book, else a stockfish-move search on the
resulting position), filtered for human plausibility (not moving into an
en-pris square) and vetted with check_safe_premove before being allowed to
fire -- unconditionally in the opening, probabilistically everywhere else
(scramble and ordinary midgame/endgame alike), each gated on its own
per-game/per-instance probability.

Eighth slice of the engine.py strangler-fig extraction (see
testing/engine_parity/ for the regression harness). Originally the ordinary
(non-opening, non-scramble) branch had no check_safe_premove call at all --
a mistake-impact analysis of adjudicated game losses
(cheat_detection/runs/adjudication/) found the bot's instant worst mistakes
were ~4x over-represented as premoves relative to their overall move share
(61% vs 14%) and concentrated in the middlegame, i.e. exactly this
unvetted branch.

That finding was first patched as an unconditional vet (2026-07-26), then
turned into a tunable dial (engine.midgame_premove_veto_p, default
MIDGAME_PREMOVE_VETO_P = 1.0): the interesting result wasn't "add this one
check", it was discovering that how much a fast-fire path second-guesses
itself is itself a strength/human-likeness lever, the same way breadth and
eval noise are -- separate from raw search quality (which is not the
bottleneck; even a shallow-depth Stockfish is far past human bullet
strength) and worth sweeping the same way, not hardcoding to whatever value
happened to test well first. The scramble branch's existing
engine.scramble_veto_p (gated on this game's scramble_skill, not a flat
constant -- a panicky game must still occasionally queue an unsafe premove,
see its own comment below) was the precedent this generalises.
"""
import time

import chess
import chess.engine
import numpy as np

from common.board_information import (
    PIECE_VALS,
    calculate_threatened_levels,
    check_best_takeback_exists,
    designated_lead_passer,
    phase_of_game,
)
from common.constants import (
    FLAG_RACE_TIME,
    FOLLOW_ON_PREMOVE_MAX_BUDGET,
    FOLLOW_ON_PREMOVE_MIN_CLOCK,
    MAX_CONSECUTIVE_PREMOVES,
    ULTRABULLET_OWN_PLAN_PREMOVE_PROB,
    ULTRABULLET_PREMOVE_PROPENSITY_FLOOR,
    ULTRABULLET_PREMOVE_SAFE_TOLERANCE,
    SCRAMBLE_MOUSE_MAX_TIME,
    SCRAMBLE_PREMOVE_PROPENSITY_FLOOR,
    SCRAMBLE_PREMOVE_SAFE_TOL_BASE,
    SCRAMBLE_PREMOVE_SAFE_TOL_MAX,
    TAKEBACK_PREMOVE_MIN_SEARCH_PROB,
    SCRAMBLE_FULL_PREMOVE_PROB,
    SCRAMBLE_MAX_CONSECUTIVE_PREMOVES,
    SCRAMBLE_PREMOVE_SAFE_TOLERANCE,
    WIN_SCRAMBLE_MAX_TIME,
)
from common.search_constants import PREMOVE_SCAN_MULTIPV
from common.clock_conditions import is_time_scramble_frenzy, is_ultrabullet_time_control
from common.utils import check_safe_premove, scraped_fen_sanity_issues
from engine_components import opening_book, state


# Maximum material deficit (victim - attacker) for an opponent capture to be
# considered plausible enough to premove a recapture against. 0.6 allows equal
# trades including Bishop-takes-Knight (3 - 3.5 = -0.5) while rejecting absurd
# blunder captures like Queen/Rook/Knight taking a defended pawn or cheaper piece.
TAKEBACK_MAX_OPP_MATERIAL_LOSS = 0.6


def _takeback_capture_candidates(board, side):
    """Plausible opponent captures that leave us a legal recapture on the target square.

    Filters out absurd blunder captures where the opponent captures a strictly
    cheaper defended piece (``to_value - from_value <= -0.6``), such as Qxg3 or
    Qxc3 taking a defended pawn/bishop. Remaining captures with a legal
    recapture are sorted so the captures most attractive to the opponent are
    checked first.
    """
    out: list[tuple[float, float, chess.Move]] = []
    for move_obj in board.legal_moves:
        if not board.is_capture(move_obj):
            continue
        target = move_obj.to_square
        victim = board.piece_type_at(target)
        if victim is None:
            # En-passant target is empty on the board; is_takeback() also
            # ignores it, so it cannot produce a takeback premove.
            continue
        attacker = board.piece_type_at(move_obj.from_square)
        from_value = PIECE_VALS.get(attacker, 0)
        to_value = PIECE_VALS.get(victim, 0)
        if to_value - from_value <= -TAKEBACK_MAX_OPP_MATERIAL_LOSS:
            continue
        probe = board.copy()
        probe.push(move_obj)
        if not any(m.to_square == target for m in probe.legal_moves):
            continue
        out.append((to_value - from_value, to_value, move_obj))
    out.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in out]


def _ep_vacates_square(board, target, premove_move):
    """Return True if an opponent en-passant capture vacates ``target`` and leaves ``premove_move`` legal."""
    if not board.has_legal_en_passant():
        return False
    for move_obj in board.legal_moves:
        if not board.is_en_passant(move_obj):
            continue
        captured_sq = chess.square(
            chess.square_file(move_obj.to_square),
            chess.square_rank(move_obj.from_square),
        )
        if captured_sq != target:
            continue
        probe = board.copy()
        probe.push(move_obj)
        if premove_move in probe.legal_moves:
            return True
    return False


def _deadline_expired(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _analysis_limit(deadline: float | None, time_cap: float = 0.02) -> chess.engine.Limit | None:
    """Return a Stockfish limit respecting an optional wall-clock deadline.
    Returns None when the deadline has already expired."""
    time_limit = time_cap
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return None
        time_limit = min(time_cap, max(0.001, remaining))
    return chess.engine.Limit(depth=8, time=time_limit)


def _find_takeback_premove(engine, board, side, deadline: float | None = None):
    """Find a safe, plausible takeback premove on ``board``.

    Candidates are grouped by target square so that if the opponent has
    multiple plausible captures onto the same square (e.g. ``bxc3`` and
    ``Qxc3``), we never queue a recapture that only works against a less
    attractive capture and blunders against the more attractive one.
    """
    candidates = _takeback_capture_candidates(board, side)
    by_target: dict[int, list[chess.Move]] = {}
    target_order: list[int] = []
    for move_obj in candidates:
        sq = move_obj.to_square
        if sq not in by_target:
            by_target[sq] = []
            target_order.append(sq)
        by_target[sq].append(move_obj)

    for target in target_order:
        if _deadline_expired(deadline):
            return None
        caps = by_target[target]
        primary_cap = caps[0]
        exists, takeback_move_uci = check_best_takeback_exists(
            board.copy(), primary_cap.uci(), engine=engine.stockfish_engine
        )
        if not exists or takeback_move_uci is None:
            # If the most attractive capture on this square does not warrant
            # an immediate recapture, do not fall through to a less attractive
            # capture on the same square (the premove would still fire if the
            # opponent played primary_cap).
            continue

        premove_move = chess.Move.from_uci(takeback_move_uci)
        if _ep_vacates_square(board, target, premove_move):
            continue

        safe_for_all = True
        for other_cap in caps[1:]:
            if _deadline_expired(deadline):
                return None
            probe = board.copy()
            probe.push(other_cap)
            if premove_move not in probe.legal_moves:
                continue
            other_exists, other_uci = check_best_takeback_exists(
                board.copy(), other_cap.uci(), engine=engine.stockfish_engine
            )
            if not other_exists or other_uci != takeback_move_uci:
                safe_for_all = False
                break

        if safe_for_all:
            return takeback_move_uci
    return None


def _our_last_move_uci_on_opp_turn(engine, board: chess.Board, side: bool) -> str | None:
    """Return our own most recent move UCI when `board.turn != side`."""
    if board.move_stack:
        return board.move_stack[-1].uci()
    input_info = getattr(engine, "input_info", None) or {}
    last_moves = input_info.get("last_moves") or []
    if last_moves:
        try:
            cand = chess.Move.from_uci(last_moves[-1])
            if board.color_at(cand.to_square) == side:
                return last_moves[-1]
        except ValueError:
            pass
    return None


def _scramble_premove_safe_tolerance(engine) -> float:
    """Safety-vet tolerance: 0.6 normally, ramping up to 2.5 as our clock drops
    from FLAG_RACE_TIME to 1s so a flag race doesn't veto every premove.
    UltraBullet starts at 15s, so it uses the loose end-of-scramble margin
    from move 1 instead of waiting for the 10s ramp."""
    if is_ultrabullet_time_control(engine):
        return max(SCRAMBLE_PREMOVE_SAFE_TOL_BASE, ULTRABULLET_PREMOVE_SAFE_TOLERANCE)
    input_info = getattr(engine, "input_info", None) or {}
    clocks = input_info.get("self_clock_times") or []
    if not clocks:
        return SCRAMBLE_PREMOVE_SAFE_TOL_BASE
    own_time = float(clocks[-1])
    if own_time >= FLAG_RACE_TIME:
        return SCRAMBLE_PREMOVE_SAFE_TOL_BASE
    urgency = min(1.0, max(0.0, (FLAG_RACE_TIME - own_time) / max(FLAG_RACE_TIME - 1.0, 1.0)))
    # Cubic ramp: keeps the normal margin through the first half of the
    # scramble (a 5s premove still may not hang a pawn) and loosens sharply
    # in the last couple of seconds.
    urgency = urgency ** 3
    return SCRAMBLE_PREMOVE_SAFE_TOL_BASE + urgency * (
        SCRAMBLE_PREMOVE_SAFE_TOL_MAX - SCRAMBLE_PREMOVE_SAFE_TOL_BASE
    )


def effective_premove_sf(engine) -> float:
    """Per-game premove propensity multiplier including Elo confidence scaling
    and the scramble-channel floor (< FLAG_RACE_TIME)."""
    premove_sf = engine.game_premove_sf if engine.game_premove_sf is not None else 1.0
    input_info = getattr(engine, "input_info", None) or {}
    opp_rating = input_info.get("opp_rating")
    self_rating = input_info.get("self_rating")
    if opp_rating is not None and self_rating is not None and self_rating > 0:
        rating_ratio = (self_rating - opp_rating) / self_rating
        premove_sf *= 1 + np.tanh(2 * rating_ratio)
    clocks = input_info.get("self_clock_times") or []
    if clocks and float(clocks[-1]) < FLAG_RACE_TIME:
        premove_sf = max(premove_sf, SCRAMBLE_PREMOVE_PROPENSITY_FLOOR)
    return float(premove_sf)


def get_own_plan_premove(engine, board, side, deadline: float | None = None):
    """Choose a non-capture own-plan premove for `side` while it is the
    opponent's turn (low-clock scramble style: queue a move that stays legal
    across most opponent replies instead of predicting one exact reply).

    Skips when the opponent is in check (their reply is forced-ish and the
    normal reactive premove path is more appropriate). Candidates are our
    legal non-capture moves on a null-move copy of the board, ranked by a
    shallow Stockfish look and vetted with check_safe_premove.
    """
    if board.outcome() is not None or board.turn == side:
        return None
    if board.is_check():
        return None
    if _deadline_expired(deadline):
        return None
    probe = board.copy(stack=False)
    probe.turn = side
    try:
        if not probe.is_valid() or probe.is_check():
            return None
    except Exception:
        return None
    cands = []
    for mv in probe.legal_moves:
        if probe.is_capture(mv):
            continue
        if mv.promotion not in (None, chess.QUEEN):
            continue
        cands.append(mv)
    if not cands:
        return None
    # Prefer non-king own-plan moves; king moves are more often invalidated by
    # an unexpected check/capture.
    non_king = [mv for mv in cands if probe.piece_type_at(mv.from_square) != chess.KING]
    if non_king:
        cands = non_king
    # Prefer moves that stay legal across most opponent replies: an own-plan
    # premove is only useful if it actually fires when the opponent plays
    # something else. Compute a cheap survival ratio against every legal
    # opponent move and keep the most robust candidates.
    opp_moves = list(board.legal_moves)
    if opp_moves:
        def _survives(mv):
            ok = 0
            for om in opp_moves:
                probe_b = board.copy(stack=False)
                probe_b.push(om)
                if mv in probe_b.legal_moves:
                    ok += 1
            return ok / len(opp_moves)
        scored = sorted(((cands_i, _survives(cands_i)) for cands_i in cands), key=lambda x: x[1], reverse=True)
        robust = [mv for mv, r in scored if r >= 0.45]
        cands = (robust or [mv for mv, _ in scored])[:24]
    else:
        cands = cands[:24]
    limit = _analysis_limit(deadline, time_cap=0.012)
    if limit is None:
        return None
    try:
        lines = engine.stockfish_engine.analyse(
            probe,
            chess.engine.Limit(depth=6, time=max(0.001, float(limit.time or 0.012))),
            multipv=min(12, len(cands)),
            root_moves=cands,
        )
    except Exception:
        lines = []
    if isinstance(lines, dict):
        lines = [lines]
    safe_tolerance = _scramble_premove_safe_tolerance(engine)
    if is_time_scramble_frenzy(engine):
        safe_tolerance = max(safe_tolerance, SCRAMBLE_PREMOVE_SAFE_TOLERANCE)
    ordered: list[chess.Move] = []
    seen_u: set[str] = set()
    for line in lines or []:
        pv = line.get("pv") if isinstance(line, dict) else None
        if not pv:
            continue
        u = pv[0].uci()
        if u not in seen_u:
            seen_u.add(u); ordered.append(pv[0])
    for mv in cands:
        if mv.uci() not in seen_u:
            seen_u.add(mv.uci()); ordered.append(mv)
    for pm in ordered:
        uci = pm.uci()
        if board.color_at(pm.to_square) == side:
            continue
        try:
            if not check_safe_premove(board, uci, max_extra_threat=safe_tolerance):
                continue
        except Exception:
            continue
        engine.log += "Own-plan premove selected: {}. \n".format(uci)
        return uci
    return None


def get_premove(engine, board, side, takeback_only=False, deadline: float | None = None):
    """ Given a position which is not our turn, using only computer evaluations return
        a premove which we may make. The nature of this function is so that it
        may be called to spot immediate takebacks, and also be used in last second
        time scramble situations. Side is the side which we are on.

        If takeback_only is True, then we only return a premove if we found a
        takeback premove, otherwise we return None.

        `deadline` is an optional time.monotonic() cutoff used by the follow-on
        premove path so the search cannot block the scan loop on a low clock.

        Returns a move_uci string.
    """
    # First check that the position given is indeed not our turn
    assert board.turn != side
    if _deadline_expired(deadline):
        return None

    # Next check for takeback premoves
    # We define takebacks here to be moves that the opposition can make that
    # capture material, and it is in our best interest to capture back.
    premove_uci = _find_takeback_premove(engine, board, side, deadline=deadline)
    if premove_uci is not None:
        engine.log += "Detected and returning takeback premove: {}. \n".format(premove_uci)
        return premove_uci

    if takeback_only == True: # if we are only looking for takeback premoves
        return None

    safe_tolerance = _scramble_premove_safe_tolerance(engine)

    # If no takebacks, then use computer moves to determine best premove to make.
    # We pretend opponent makes top engine move, and we respond using get_stockfish_move
    # perform analysis on current position
    first_limit = _analysis_limit(deadline)
    if first_limit is None:
        return None
    analysis = engine.stockfish_engine.analyse(board, limit=first_limit)
    if "pv" not in analysis or not analysis["pv"]:
        return None
    opp_best_move_obj = analysis["pv"][0]
    dummy_board = board.copy()
    dummy_board.push(opp_best_move_obj)
    our_last_move_uci = _our_last_move_uci_on_opp_turn(engine, board, side)
    candidate_premove = None
    # if we are in the opening, then check whether we could respond with opening database move
    game_phase = phase_of_game(dummy_board)
    if game_phase == "opening":
        played_move_obj = opening_book.consult_book(engine, dummy_board)
        if played_move_obj is not None:
            engine.log += "Chosen premove from opening book: {} \n".format(dummy_board.san(played_move_obj))
            # we need to check whether this is a safe premove or not
            if check_safe_premove(board, played_move_obj.uci(), max_extra_threat=safe_tolerance) == True:
                engine.log += "Double checked that premove is safe. \n"
                candidate_premove = played_move_obj.uci()
            else:
                engine.log += "Opening book premove is not a safe premove. Resorting to stockfish premove. \n"

        else:
            engine.log += "Even though opening phase, did not find matching position in opening database. Resorting to stockfish premove. \n"
    if candidate_premove is None: # didn't find opening book premove
        second_limit = _analysis_limit(deadline)
        if second_limit is None:
            return None
        next_analysis = engine.stockfish_engine.analyse(dummy_board, limit=second_limit, multipv=PREMOVE_SCAN_MULTIPV)
        if isinstance(next_analysis, dict):
            next_analysis = [next_analysis]
        # now use get_stockfish move on this position
        # Of course, we can only get a stockfish move if the game is not over
        if dummy_board.outcome() is None:
            if _deadline_expired(deadline):
                return None
            candidate_premove = engine.get_stockfish_move(
                board=dummy_board,
                analysis=next_analysis,
                last_move_uci=our_last_move_uci,
                log=False,
            )
            engine.log += "Detected premove from stockfish evals: {} \n".format(candidate_premove)
        else:
            # game is over
            engine.log += "Cannot get premove for position {} as it is game over. \n".format(dummy_board.fen())
            return None

    if candidate_premove is None:
        return None
    move_obj = chess.Move.from_uci(candidate_premove)
    # Online chess UIs auto-queen drag/click premoves (verified on both sites);
    # filter out underpromotions since the click layer never opens a chooser.
    if move_obj.promotion not in (None, chess.QUEEN):
        engine.log += "Filtering out underpromotion premove {}. \n".format(candidate_premove)
        return None

    # All safe takeback premoves were already checked at the top of get_premove.
    # If candidate_premove lands on a square currently occupied by our own piece,
    # it is an unapproved recapture that _find_takeback_premove rejected.
    if board.color_at(move_obj.to_square) == side:
        engine.log += "Filtering out unapproved recapture premove {}. \n".format(candidate_premove)
        return None

    # Check destination SEE safety on dummy_board (after opponent's predicted move)
    cap_on_dummy = dummy_board.piece_type_at(move_obj.to_square)
    cap_val_dummy = PIECE_VALS.get(cap_on_dummy, 1 if dummy_board.is_en_passant(move_obj) else 0)
    after_dummy = dummy_board.copy(stack=False)
    after_dummy.push(move_obj)
    en_pris = (calculate_threatened_levels(move_obj.to_square, after_dummy) - cap_val_dummy > safe_tolerance)

    # Also check static SEE on the current board (when we haven't just given check
    # and the move is pseudo-legal on a flipped-turn board without capturing a king).
    if not en_pris and not board.is_check() and board.piece_type_at(move_obj.to_square) != chess.KING:
        dummy_board_2 = board.copy(stack=False)
        dummy_board_2.turn = side
        if move_obj in dummy_board_2.legal_moves:
            piece_at_2 = dummy_board_2.piece_type_at(move_obj.to_square)
            piece_val_2 = PIECE_VALS.get(piece_at_2, 0)
            dummy_board_2.push(move_obj)
            if calculate_threatened_levels(move_obj.to_square, dummy_board_2) - piece_val_2 > safe_tolerance:
                en_pris = True

    if en_pris:
        engine.log += "Premove {} moves to an enpris square, filtering the premove out. \n".format(dummy_board.san(move_obj))
        premove_uci = None
    else:
        # if we are in the opening, then check the premove is safe
        if game_phase == "opening":
            if check_safe_premove(board, candidate_premove, max_extra_threat=safe_tolerance) == True:
                premove_uci = candidate_premove
            else:
                engine.log += "Discovered game phase is opening, and premove {} is not considered a safe premove. Filtering out. \n".format(candidate_premove)
                premove_uci = None
        elif engine._own_time_or_none() is not None and engine._own_time_or_none() < FLAG_RACE_TIME:
            # In a flag race a queued premove fires on the server
            # unconditionally, so unsafe ones are a main source of instant
            # blunders (measured: bot emt-0 TP blunder rate 0.136 vs human
            # 0.072 -- humans' scramble premoves are instinct-safe takebacks
            # and king steps). Vet like the opening branch, but gated on this
            # game's scramble skill: unconditional vetting collapsed the
            # catastrophe tail (endgame ACPL std ratio fell to 0.37x) -- a
            # panicky game must still queue the occasional howler. Takeback
            # premoves returned earlier are deliberately exempt.
            # The threat-tolerance loosens dynamically as our clock drops
            # (safe_tolerance): a tactical scramble was vetoing nearly every
            # candidate at the normal 0.6 margin.
            # If this game's scramble veto roll fails, accept the candidate
            # directly (do NOT fall through to the ordinary midgame veto,
            # which would run the strict 0.6 check regardless).
            if np.random.random() < engine.scramble_veto_p:
                if check_safe_premove(board, candidate_premove, max_extra_threat=safe_tolerance) == True:
                    premove_uci = candidate_premove
                else:
                    engine.log += "Scramble premove {} is not a safe premove, filtering out. \n".format(candidate_premove)
                    premove_uci = None
            else:
                engine.log += "Scramble veto roll skipped for premove {}; accepting without strict vet. \n".format(candidate_premove)
                premove_uci = candidate_premove
        elif np.random.random() < engine.midgame_premove_veto_p:
            # Ordinary (non-opening, non-scramble) premove. Tunable strength
            # lever, not a hardcoded check -- see module docstring.
            if check_safe_premove(board, candidate_premove, max_extra_threat=safe_tolerance) == True:
                premove_uci = candidate_premove
            else:
                engine.log += "Premove {} is not a safe premove, filtering out. \n".format(candidate_premove)
                premove_uci = None
        else:
            premove_uci = candidate_premove
    return premove_uci


def _sync_follow_on_info(engine, info_dic: dict | None) -> None:
    """Lightweight sync of `engine.input_info` during opponent's turn after a
    premove fires, without calling `calculate_analytics()` (which asserts
    `board.turn == side` and runs a depth-12 sharpness scan)."""
    if not info_dic:
        return
    for key in ("fens", "last_moves", "self_clock_times", "opp_clock_times", "position_counts"):
        if key in info_dic and info_dic[key] is not None:
            val = info_dic[key]
            engine.input_info[key] = list(val) if isinstance(val, list) else dict(val) if isinstance(val, dict) else val
    fens_now = list(info_dic.get("fens") or [])
    fh = info_dic.get("fens_history")
    if fh and fens_now and fh[-1] == fens_now[-1]:
        chain = list(fh)
    elif fens_now:
        chain = state._splice_fen_window(getattr(engine, "_fen_history", []) or [], fens_now)
    else:
        chain = None
    if chain is not None:
        engine._fen_history = chain[-state.FEN_HISTORY_CAP:]


def get_follow_on_premove(
    engine,
    board: chess.Board,
    info_dic: dict | None = None,
    consecutive_count: int = 1,
    time_budget: float | None = None,
) -> str | None:
    """Compute a follow-on premove while it is the opponent's turn immediately
    after our previous premove fired.

    The search is time-boxed by `time_budget` (default derived from our clock,
    capped by FOLLOW_ON_PREMOVE_MAX_BUDGET) because it runs synchronously
    inside await_move's scan loop. Below FOLLOW_ON_PREMOVE_MIN_CLOCK the
    search is skipped so a follow-on premove can never outlast our flag.

    Strictly safety-vetted so consecutive premoves chain cleanly in:
      1) Plausible recapture chains (takebacks),
      2) Bullet opening-book sequences,
      3) Time-scramble / winning-conversion chains (marching a passed pawn to
         promotion, stepping the king forward in endgames, or low-clock scrambles).
    """
    _sync_follow_on_info(engine, info_dic)
    side = engine.input_info.get("side")
    if side is None or board.turn == side or board.outcome() is not None:
        return None
    max_consec = (
        SCRAMBLE_MAX_CONSECUTIVE_PREMOVES
        if is_time_scramble_frenzy(engine)
        else MAX_CONSECUTIVE_PREMOVES
    )
    if consecutive_count > max_consec:
        engine.log += f"Reached max consecutive premoves ({max_consec}); pausing chain. \n"
        return None
    if scraped_fen_sanity_issues(board, turn_reliable=True):
        return None

    self_clocks = engine.input_info.get("self_clock_times") or []
    raw_own_time = float(self_clocks[-1]) if self_clocks else 30.0
    if raw_own_time < FOLLOW_ON_PREMOVE_MIN_CLOCK:
        engine.log += (
            f"Follow-on premove skipped: own clock {raw_own_time:.2f}s below "
            f"{FOLLOW_ON_PREMOVE_MIN_CLOCK:.2f}s threshold. \n"
        )
        return None
    own_time = max(raw_own_time, 1.0)
    if time_budget is None:
        time_budget = min(
            FOLLOW_ON_PREMOVE_MAX_BUDGET,
            max(0.015, 0.15 * max(raw_own_time, 0.1)),
        )
    deadline = time.monotonic() + max(0.0, float(time_budget))

    premove_sf = effective_premove_sf(engine)

    # 1. Always check safe plausible takeback chains first (fast & high value).
    if np.random.random() < max(min(premove_sf, 0.98), TAKEBACK_PREMOVE_MIN_SEARCH_PROB):
        tb_pm = _find_takeback_premove(engine, board, side, deadline=deadline)
        if tb_pm is not None:
            engine.log += f"Follow-on takeback premove (#{consecutive_count}): {tb_pm}. \n"
            return tb_pm

    self_initial_time = float(engine.input_info.get("self_initial_time") or 60.0)
    game_phase = phase_of_game(board)

    safe_tolerance = _scramble_premove_safe_tolerance(engine)

    # Scramble and fast games share the own-plan follow-on channel: keep
    # chaining robust non-capture premoves across opponent replies, unless a
    # clear passed-pawn promotion ladder should take priority (handled below).
    in_scramble = is_time_scramble_frenzy(engine)
    ultrabullet_channel = is_ultrabullet_time_control(engine)
    lead_passer_early = designated_lead_passer(board, side, cursor_sq=None)
    if in_scramble:
        own_plan_prob = min(
            SCRAMBLE_FULL_PREMOVE_PROB
            * max(premove_sf, SCRAMBLE_PREMOVE_PROPENSITY_FLOOR),
            0.95,
        )
    elif ultrabullet_channel:
        own_plan_prob = min(
            ULTRABULLET_OWN_PLAN_PREMOVE_PROB
            * max(premove_sf, ULTRABULLET_PREMOVE_PROPENSITY_FLOOR),
            0.95,
        )
    else:
        own_plan_prob = 0.0
    if (
        (in_scramble or ultrabullet_channel)
        and lead_passer_early is None
        and not _deadline_expired(deadline)
        and consecutive_count <= max_consec
        and np.random.random() < own_plan_prob
    ):
        own_pm = get_own_plan_premove(engine, board, side, deadline=deadline)
        if own_pm is not None and check_safe_premove(
            board, own_pm, max_extra_threat=safe_tolerance
        ):
            engine.log += f"Follow-on own-plan premove (#{consecutive_count}): {own_pm}. \n"
            return own_pm

    # 2. Bullet opening-book premove chain.
    if (
        not _deadline_expired(deadline)
        and self_initial_time <= 60.0
        and game_phase == "opening"
        and consecutive_count <= 3
    ):
        if np.random.random() < min(0.45 * premove_sf, 0.92):
            book_pm = opening_book.book_premove(engine, board)
            if book_pm is not None and check_safe_premove(
                board, book_pm[0], max_extra_threat=safe_tolerance
            ):
                engine.log += f"Follow-on opening book premove (#{consecutive_count}): {book_pm[0]}. \n"
                return book_pm[0]

    # 3. Time-scramble & winning-conversion premove chain (passed-pawn promotion
    #    ladders, endgame king marches, flag-race scrambles).
    in_scramble_window = (
        own_time < SCRAMBLE_MOUSE_MAX_TIME
        or (engine.mood == "hurry" and own_time < WIN_SCRAMBLE_MAX_TIME)
    )
    if not in_scramble_window:
        return None
    if _deadline_expired(deadline):
        engine.log += "Follow-on premove search budget exhausted before scramble search. \n"
        return None

    our_last_uci = _our_last_move_uci_on_opp_turn(engine, board, side)
    cursor_sq = None
    if our_last_uci:
        try:
            cursor_sq = chess.Move.from_uci(our_last_uci).to_square
        except ValueError:
            cursor_sq = None
    lead_passer = designated_lead_passer(board, side, cursor_sq=cursor_sq)

    base_prob = (0.35 * self_initial_time) / (own_time + 0.35 * self_initial_time)
    if lead_passer is not None and own_time <= SCRAMBLE_MOUSE_MAX_TIME:
        # Marching a passed pawn under low time is the signature human
        # consecutive-premove scenario: keep chain probability high.
        chain_prob = max(base_prob, 0.80) * (0.94 ** max(0, consecutive_count - 1))
    elif game_phase == "endgame" and own_time <= 12.0:
        chain_prob = max(base_prob, 0.68) * (0.92 ** max(0, consecutive_count - 1))
    else:
        chain_prob = base_prob * (0.86 ** max(0, consecutive_count - 1))

    if np.random.random() >= min(chain_prob * premove_sf, 0.96):
        return None
    if _deadline_expired(deadline):
        return None

    cand_pm = get_premove(engine, board, side, takeback_only=False, deadline=deadline)
    if cand_pm is None:
        return None

    # Every non-takeback follow-on premove is vetted with check_safe_premove
    # (tolerance loosens with our clock, same as the first premove search).
    if not check_safe_premove(board, cand_pm, max_extra_threat=safe_tolerance):
        engine.log += f"Follow-on premove {cand_pm} rejected by check_safe_premove. \n"
        return None

    return cand_pm
