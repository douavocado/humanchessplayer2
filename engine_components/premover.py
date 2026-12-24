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
import chess
import chess.engine
import numpy as np

from common.board_information import (
    PIECE_VALS,
    calculate_threatened_levels,
    check_best_takeback_exists,
    phase_of_game,
)
from common.constants import FLAG_RACE_TIME
from common.search_constants import PREMOVE_SCAN_MULTIPV
from common.utils import check_safe_premove
from engine_components import opening_book


def _takeback_capture_candidates(board, side):
    """Opponent captures that leave us a legal recapture on the capture square.

    Widened from the old ``victim_value - attacker_value > -0.6`` filter,
    which skipped any opponent capture where the moving piece was worth more
    than the captured piece (Nxe4 or Rxa2 for a defended pawn, etc). Any
    capture with a legal recapture is a candidate; sorted so the captures
    most attractive to the opponent are checked first. A capture with no
    legal recapture is skipped before spending a Stockfish probe.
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
        probe = board.copy()
        probe.push(move_obj)
        if not any(m.to_square == target for m in probe.legal_moves):
            continue
        attacker = board.piece_type_at(move_obj.from_square)
        from_value = PIECE_VALS.get(attacker, 0)
        to_value = PIECE_VALS.get(victim, 0)
        out.append((to_value - from_value, to_value, move_obj))
    out.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in out]


def get_premove(engine, board, side, takeback_only=False):
    """ Given a position which is not our turn, using only computer evaluations return
        a premove which we may make. The nature of this function is so that it
        may be called to spot immediate takebacks, and also be used in last second
        time scramble situations. Side is the side which we are on.

        If takeback_only is True, then we only return a premove if we found a
        takeback premove, otherwise we return None.

        Returns a move_uci string.
    """
    # First check that the position given is indeed not our turn
    assert board.turn != side

    # Next check for takeback premoves
    # We define takebacks here to be moves that the opposition can make that
    # capture material, and it is in our best interest to capture back.
    for move_obj in _takeback_capture_candidates(board, side):
        exists, takeback_move_uci = check_best_takeback_exists(
            board.copy(), move_obj.uci(), engine=engine.stockfish_engine)
        if exists == True:
            # then we have a best takeback
            premove_uci = takeback_move_uci
            engine.log += "Detected and returning takeback premove: {}. \n".format(premove_uci)
            return premove_uci

    if takeback_only == True: # if we are only looking for takeback premoves
        return None

    # If no takebacks, then use computer moves to determine best premove to make.
    # We pretend opponent makes top engine move, and we respond using get_stockfish_move
    # perform analysis on current position
    analysis = engine.stockfish_engine.analyse(board, limit=chess.engine.Limit(depth=8, time=0.02))
    opp_best_move_obj = analysis["pv"][0]
    dummy_board = board.copy()
    dummy_board.push(opp_best_move_obj)
    candidate_premove = None
    # if we are in the opening, then check whether we could respond with opening database move
    game_phase = phase_of_game(dummy_board)
    if game_phase == "opening":
        played_move_obj = opening_book.consult_book(engine, dummy_board)
        if played_move_obj is not None:
            engine.log += "Chosen premove from opening book: {} \n".format(dummy_board.san(played_move_obj))
            # we need to check whether this is a safe premove or not
            if check_safe_premove(board, played_move_obj.uci()) == True:
                engine.log += "Double checked that premove is safe. \n"
                candidate_premove = played_move_obj.uci()
            else:
                engine.log += "Opening book premove is not a safe premove. Resorting to stockfish premove. \n"

        else:
            engine.log += "Even though opening phase, did not find matching position in opening database. Resorting to stockfish premove. \n"
    if candidate_premove is None: # didn't find opening book premove
        next_analysis = engine.stockfish_engine.analyse(dummy_board, limit=chess.engine.Limit(depth=8, time=0.02), multipv=PREMOVE_SCAN_MULTIPV)
        if isinstance(next_analysis, dict):
            next_analysis = [next_analysis]
        # now use get_stockfish move on this position
        # Of course, we can only get a stockfish move if the game is not over
        if dummy_board.outcome() is None:
            candidate_premove = engine.get_stockfish_move(board=dummy_board, analysis=next_analysis, last_move_uci=opp_best_move_obj.uci(), log=False)
            engine.log += "Detected premove from stockfish evals: {} \n".format(candidate_premove)
        else:
            # game is over
            engine.log += "Cannot get premove for position {} as it is game over. \n".format(dummy_board.fen())
            return None

    # Now that we have found our premove, we have to do some extra checks to make sure it is a human
    # premove. for example, a human wouldn't premove a piece into a square which would be enpris
    dummy_board_2 = board.copy()
    dummy_board_2.turn = side # pretend it is our turn in this situation
    move_obj = chess.Move.from_uci(candidate_premove)
    piece_at = dummy_board_2.piece_type_at(move_obj.to_square)
    colour_at = dummy_board_2.color_at(move_obj.to_square)
    if colour_at == side: # if we are just premoving a takeback
        return candidate_premove
    elif piece_at is None:
        piece_val_at = 0
    else:
        piece_val_at = PIECE_VALS[piece_at]
    dummy_board_2.push(move_obj)
    if calculate_threatened_levels(move_obj.to_square, dummy_board_2) - piece_val_at > 0.6:
        # premove moves to be enpris
        engine.log += "Premove {} moves to an enpris square, filtering the premove out. \n".format(dummy_board.san(move_obj))
        premove_uci = None
    else:
        # if we are in the opening, then check the premove is safe
        if game_phase == "opening":
            if check_safe_premove(board, candidate_premove) == True:
                premove_uci = candidate_premove
            else:
                engine.log += "Discovered game phase is opening, and premove {} is not considered a safe premove. Filtering out. \n".format(candidate_premove)
                premove_uci = None
        elif engine._own_time_or_none() is not None and engine._own_time_or_none() < FLAG_RACE_TIME \
                and np.random.random() < engine.scramble_veto_p:
            # In a flag race a queued premove fires on the server
            # unconditionally, so unsafe ones are a main source of
            # instant blunders (measured: bot emt-0 TP blunder rate
            # 0.136 vs human 0.072 -- humans' scramble premoves are
            # instinct-safe takebacks and king steps). Vet like the
            # opening branch, but gated on this game's scramble skill:
            # unconditional vetting collapsed the catastrophe tail
            # (endgame ACPL std ratio fell to 0.37x) -- a panicky game
            # must still queue the occasional howler. Takeback premoves
            # returned earlier are deliberately exempt.
            if check_safe_premove(board, candidate_premove) == True:
                premove_uci = candidate_premove
            else:
                engine.log += "Scramble premove {} is not a safe premove, filtering out. \n".format(candidate_premove)
                premove_uci = None
        elif np.random.random() < engine.midgame_premove_veto_p:
            # Ordinary (non-opening, non-scramble) premove. Tunable strength
            # lever, not a hardcoded check -- see module docstring.
            if check_safe_premove(board, candidate_premove) == True:
                premove_uci = candidate_premove
            else:
                engine.log += "Premove {} is not a safe premove, filtering out. \n".format(candidate_premove)
                premove_uci = None
        else:
            premove_uci = candidate_premove
    return premove_uci
