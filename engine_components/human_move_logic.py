"""Human move-probability pipeline, extracted verbatim from engine.Engine.

The probability model itself (position -> {uci: probability}) lives behind
the portable interface in engine_components/prob_models.py. The functions
here are the engine-facing glue:

  - adjust_human_prob: the legacy probability tempering (time pressure /
    few pieces / large winning eval). Still exposed for callers that pass a
    raw distribution explicitly; the legacy model applies the same arithmetic
    internally (prob_models.apply_adjust).
  - get_human_probabilities: raw distribution from the engine's probability
    model (`engine.prob_model.predict(ctx)`), plus the legacy adjust when
    the model asks for it (`apply_adjust`).
  - alter_move_prob_nn: the LIVE alteration step -- AlterMoveProbNN over the
    raw distribution. With the legacy model this is the model's own
    post_process stage (`model.predict_moves` runs raw -> adjust -> alter);
    with a direct policy net there is nothing to alter and the distribution
    is returned unchanged.
  - alter_move_probabilties: the DORMANT hand-crafted heuristic reference
    implementation, kept in sync by hand (see commit 00d8cd0) and not on
    the live call path. Do not swap which one get_human_move calls.

The model is chosen once, in Engine.__init__, via `prob_model` /
common.constants.PROB_MODEL (see engine_components/prob_models.py).
"""
import time

import numpy as np

import chess

from common.board_information import (
    phase_of_game, phase_weights, PIECE_VALS, is_capturing_move, is_capturable,
    is_attacked_by_pinned, is_check_move, is_takeback, is_newly_attacked, get_threatened_board,
    is_offer_exchange, king_danger, is_open_file, calculate_threatened_levels,
    is_weird_move, is_under_mate_threat,
    opponent_can_promote, stops_opponent_promotion,
    opponent_advanced_passed_pawn_path_squares,
    opponent_fork_threat, defends_against_fork,
    move_progress_score, seen_position_keys,
    euclidean_square_distance, resolve_own_last_move,
    focused_win_conversion_score,
)
from common.utils import flip_uci, patch_fens, extend_mate_score
from common.search_constants import REEVAL_OPTIMISM_CAP_CP
from engine_components import prob_models
from common.constants import (
    WEIRD_MOVE_SD_DIC, LOWER_THRESH_SF,
    PROTECT_KING_SF, CAPTURE_EN_PRIS_SF, BREAK_PIN_SF, CAPTURE_SF,
    CAPTURE_SF_KING_DANGER, CAPTURABLE_SF, CHECK_SF_DIC, TAKEBACK_SF,
    NEW_THREATENED_SF_DIC, EXCHANGE_SF_DIC, EXCHANGE_K_DANGER_SF_DIC,
    PROMOTION_STOP_SF, ADVANCED_PASSED_PAWN_DEFENCE_SF, FORK_DEFENCE_SF,
    PASSED_PAWN_END_SF, SOLO_FACTOR_SF, THREATENED_LVL_DIFF_SF,
    REPETITION_DRAW_EVAL, REPETITION_TWOFOLD_PENALTY, REPETITION_WINNING_EVAL,
    REPETITION_CLOCK_PINNED_OWN_TIME, REPETITION_CLOCK_PINNED_AHEAD_RATIO,
    REPETITION_CLOCK_PINNED_PENALTY,
    REPETITION_FLAG_OPP_TIME, REPETITION_FLAG_AHEAD_RATIO,
    HUMAN_PROGRESS_MIN_EVAL, HUMAN_PROGRESS_SCALE_CP, PROGRESS_EVAL_TOLERANCE,
    HUMAN_PRIOR_MIN_EVAL, HUMAN_PRIOR_WEIGHT, HUMAN_PRIOR_MIN_LOG_RATIO,
    SCRAMBLE_MOUSE_MAX_TIME, SAME_PIECE_STREAK_CP, MOUSE_DIST_CP_PER_SQ,
    MOUSE_DIST_FLOOR_FACTOR, MOUSE_DIST_URGENCY_RAMP,
    MOUSE_TO_DIST_MOVE_MULTIPLIER,
    SCRAMBLE_UNDO_CP_PENALTY, WIN_SCRAMBLE_MAX_TIME, WIN_PLAN_MIN_EVAL,
    WIN_CONVERSION_CP_SCALE,
    DECIDED_ENDGAME_MIN_EVAL, DECIDED_ENDGAME_STILL_WINNING_EVAL,
    DECIDED_ENDGAME_MAX_NON_KING_PIECES, WINNING_MATE_CAP,
)


def adjust_human_prob(engine, move_dic, board=None):
    """ Given move_dic from human probabilities, we normalise the probabilities
        i.e. make them less extreme depending on how low on time we are as well
        as how far in the game we are (remaining pieces) as well as how far we
        are winning by (helps with closing out games).

        Returns normalised move_dic
    """
    if board is None:
        board = chess.Board(engine.input_info["fens"][-1])
    power_factor = 1
    # first make sure all probabilities are in the range (0, 1)
    eps = 10**(-10)
    return_move_dic = {k: np.clip(v, eps,1-eps) for k, v in move_dic.items()}

    if engine.mood == "hurry":
        # the less time we have, the more we normalise
        own_time = max(engine.input_info["self_clock_times"][-1], 1)
        initial_time = engine.input_info["self_initial_time"]
        power_factor *= np.sqrt(initial_time/own_time)

    pieces_left = len(list(chess.SquareSet(board.occupied)))
    if pieces_left <= 18:
        power_factor *= (19-pieces_left)/5

    eval_ = extend_mate_score(engine.stockfish_analysis[0]["score"].pov(engine.input_info["side"]).score(mate_score=2500))
    # although not quite correct, we shall use to ease computation
    if eval_ > 500: # massively winning
        power_factor *= (eval_ - 100)/400

    return_move_dic = {k: v**(1/power_factor) for k, v in return_move_dic.items()}
    # normalise to add to 1
    total = sum(return_move_dic.values()) + eps
    return_move_dic = {k: v/total for k, v in return_move_dic.items()}

    return return_move_dic


def _scorer_move_dic(scorer, board):
    """ Raw NN move distribution from a single MoveScorer, keyed by uci in
        `board`'s own orientation and normalised to sum to 1.
    """
    return prob_models.LegacyProbModel._scorer_move_dic(scorer, board)


def _same_position(fen_a, fen_b):
    """True when two FENs describe the same placement and side to move
    (move numbers, clocks and castling field are ignored)."""
    try:
        a = chess.Board(fen_a)
        b = chess.Board(fen_b)
    except ValueError:
        return False
    return a.board_fen() == b.board_fen() and a.turn == b.turn


def current_fen_chain(engine, board=None):
    """The longest FEN chain known for the engine's current position.

    `state.update_info` remembers the longest legally-linked chain seen this
    game in `engine._fen_history` (surviving a client-side history wipe);
    the client's window `input_info["fens"]` is the fallback. Returned only
    when it ends at `board` (default: engine.current_board); otherwise the
    plain window is returned as-is so look-ahead callers can extend it.
    """
    input_info = getattr(engine, "input_info", None) or {}
    fens = list(input_info.get("fens") or [])
    remembered = list(getattr(engine, "_fen_history", None) or [])
    if not board:
        board = getattr(engine, "current_board", None)
    if (len(remembered) > len(fens) and fens and board is not None
            and _same_position(remembered[-1], board.fen())):
        return remembered
    return fens


def _context_for(engine, board, game_phase=None, prev_board=None,
                 prev_prev_board=None, log=None, history=None,
                 mate_threat=None, fens_chain=None):
    """Build the MoveContext the prob models consume from engine state.

    `fens_chain` is an explicit FEN chain (oldest -> newest) ending at
    `board` for a look-ahead node in the re-evaluation / ponder tree. It
    replaces the engine's current-position window for deriving prev boards
    and move history, so search nodes see the same history the root does
    (the traversal appends each pushed board to the root chain). When None
    the engine's window (or `_fen_history`, see current_fen_chain) is used.
    """
    input_info = getattr(engine, "input_info", None) or {}
    if fens_chain:
        fens = list(fens_chain)
    else:
        fens = current_fen_chain(engine, board=board)
    # Only borrow prev boards from the engine's FEN history when the board
    # asked about IS the engine's current position; a look-ahead board
    # (pondering a reply) gets its prev boards from its caller.
    at_current = bool(fens) and fens[-1] == board.fen()
    if at_current:
        if prev_board is None and len(fens) >= 2:
            prev_board = chess.Board(fens[-2])
        if prev_prev_board is None and len(fens) >= 3:
            prev_prev_board = chess.Board(fens[-3])
    elif prev_board is None and len(fens) >= 2:
        # Caller passed no prev boards for a board that is not the engine's
        # current position (legacy call sites like debugging scripts and
        # tests). Keep the old behaviour: prev boards are the last FENs.
        prev_board = chess.Board(fens[-2])
        if prev_prev_board is None and len(fens) >= 3:
            prev_prev_board = chess.Board(fens[-3])
    elif prev_board is not None and fens and prev_board.fen() == fens[-1]:
        # Look-ahead one ply past the engine's current position: the board
        # before prev_board is the engine's previous FEN. (The caller may
        # pass prev_prev_board explicitly to override this.)
        if prev_prev_board is None and len(fens) >= 2:
            prev_prev_board = chess.Board(fens[-2])
    if game_phase is None:
        game_phase = phase_of_game(board)
    stockfish_eval_cp = None
    analysis = getattr(engine, "stockfish_analysis", None)
    if analysis and input_info.get("side") is not None:
        try:
            side = board.turn if board.turn is not None else input_info["side"]
            stockfish_eval_cp = extend_mate_score(
                analysis[0]["score"].pov(side).score(mate_score=2500))
        except Exception:
            stockfish_eval_cp = None
    hist = history
    if hist is None and at_current and len(fens) >= 2:
        hist = prob_models.position_history_from_fens(board, fens) or None
    hist_fens = list(fens)
    if hist is None and prev_board is not None:
        # Look-ahead board (or a direct caller): the engine's FEN window
        # describes the current position, not this one. Extend it with the
        # FEN of the look-ahead board itself when prev_board is the engine's
        # current position (or reconstruct from prev boards otherwise).
        if fens_chain and fens:
            # explicit chain for this exact node: walk it back from `board`
            hist_fens = fens
        elif fens and prev_board.fen() == fens[-1]:
            hist_fens = fens + [board.fen()]
        else:
            hist_fens = []
        if len(hist_fens) >= 2:
            hist = prob_models.position_history_from_fens(board, hist_fens) or None
        if hist is None:
            hist = prob_models.history_from_prev_boards(
                board, prev_board, prev_prev_board) or None
    return prob_models.MoveContext(
        board=board,
        prev_board=prev_board,
        prev_prev_board=prev_prev_board,
        game_phase=game_phase,
        hist=hist,
        side=input_info.get("side", board.turn),
        mood=getattr(engine, "mood", "confident"),
        self_clock_times=input_info.get("self_clock_times"),
        opp_clock_times=input_info.get("opp_clock_times"),
        self_initial_time=input_info.get("self_initial_time"),
        opp_initial_time=input_info.get("opp_initial_time"),
        pieces_left=len(list(chess.SquareSet(board.occupied))),
        stockfish_eval_cp=stockfish_eval_cp,
        mate_threat=mate_threat,
        log=log,
    )


def get_human_probabilities(engine, board, game_phase, log=True,
                            prev_board=None, prev_prev_board=None):
    """ Raw human move distribution from the engine's probability model:
        uci -> probability, before the legacy alteration step (and with the
        legacy adjust applied when the model asks for it).

        For the legacy model this is the old phase-blend + adjust output; for
        a direct policy net it is the network's distribution untouched.
    """
    ctx = _context_for(engine, board, game_phase=game_phase,
                       prev_board=prev_board, prev_prev_board=prev_prev_board,
                       log=engine.log if log else None)
    return engine.prob_model.prior_distribution(ctx)


def alter_move_prob_nn(engine, move_dic, board, prev_board=None,
                       prev_prev_board=None, log=True):
    """ Alter a raw distribution (moves stick out more, e.g. hanging pieces
        more likely to be moved). With the legacy model this is the
        AlterMoveProbNN stage; with a direct policy net the distribution is
        already the policy output and is returned unchanged.
    """
    model = engine.prob_model
    ctx = _context_for(engine, board, prev_board=prev_board,
                       prev_prev_board=prev_prev_board,
                       log=engine.log if log else None)
    return model.post_process(ctx, move_dic)


def alter_move_probabilties(engine, move_dic, board, prev_board=None, prev_prev_board=None, log=True):
    """ Given a move dictionary with move uci as key and value as their unaltered
        probabilities, we alter the probabilties to make moves stick out more
        (for example hanging pieces more likely to be moved etc).

        Returns an altered move_dic.
    """
    start = time.time()
    game_phase = phase_of_game(board) # useful for function
    self_king_danger_lvl = king_danger(board, board.turn, game_phase)
    opp_king_danger_lvl = king_danger(board, not board.turn, game_phase)

    # Moves which protect/block/any way that make our pieces less en pris are appealing
    # Factor is given by factor = np.exp(-lvl_diff/10)
    # Moves which make opponent pieces more en pris (attacks/threatens) are appealing
    # Factor is given by factor = np.exp(lvl_diff/10)

    # Punish weird moves
    weird_move_sd_dic = WEIRD_MOVE_SD_DIC

    lower_threshold_prob = LOWER_THRESH_SF/len(move_dic)

    # If king danger high, then moves that defend our king are more attractive
    protect_king_sf = PROTECT_KING_SF
    # Capturing enpris pieces are more appealing, the more the piece is enpris the more appealing
    capture_en_pris_sf = CAPTURE_EN_PRIS_SF
    # Squares that pinned pieces attack that break the pin are more desirable
    break_pin_sf = BREAK_PIN_SF
    # Captures are just generally more appealing. The bigger the capture the more appealing
    # if opponent king is in danger, boost even more
    if opp_king_danger_lvl > 500:
        capture_sf = CAPTURE_SF_KING_DANGER
    else:
        capture_sf = CAPTURE_SF
    # Capturable pieces are more appealling to move
    capturable_sf = CAPTURABLE_SF

    # Checks are more appealing (particularly under time pressure)
    check_sf_dic = CHECK_SF_DIC

    # Takebacks are more appealing
    takeback_sf = TAKEBACK_SF
    # Newly threatened en-pris pieces are more appealling to move
    new_threatened_sf_dic = NEW_THREATENED_SF_DIC

    # Offering exchanges/exchanging when material up appealing
    exchange_sf_dic = EXCHANGE_SF_DIC
    # Offering exchanges/exchanging when king danger is high appealing
    exchange_k_danger_sf_dic = EXCHANGE_K_DANGER_SF_DIC
    # Pushing passed pawns in endgame more appealing
    passed_pawn_end_sf = PASSED_PAWN_END_SF

    # Repeat moves are undesirable
    repeat_sf_dic = {"confident": 0.5,
                    "cocky": 0.5,
                    "cautious": 0.5,
                    "tilted": 0.5,
                    "hurry": 0.5,
                    "flagging": 0.5}


###############################################################################


    # Moves which protect/block/any way that make our pieces less en pris are appealing
    # Likewise moves that make our pieces more en pris are less appealing
    # Moves which make opponent pieces more en pris (attacks/threatens) are appealing
    strenghening_moves = []
    weakening_moves = []
    weird_moves = []
    # For time computation sake, we ignore the threatened levels of pawns
    curr_threatened_board = get_threatened_board(board, colour=board.turn, piece_types=[1,2,3,4,5])
    self_curr_threatened_levels = sum(curr_threatened_board)

    # if out of the our threatened pieces there was only one thing that was threatened, then
    # exaggerate the levels.
    if sum(np.array(curr_threatened_board) > 0.5) == 1:
        solo_factor = SOLO_FACTOR_SF
    else:
        solo_factor = 1

    opp_curr_threatened_levels = sum(get_threatened_board(board, colour=(not board.turn), piece_types=[1,2,3,4,5]))
    for move_uci in move_dic.keys():
        move_obj = chess.Move.from_uci(move_uci)
        dummy_board = board.copy()
        dummy_board.push(move_obj)
        new_threatened_board = get_threatened_board(dummy_board, colour=board.turn, piece_types=[1,2,3,4,5])
        self_new_threatened_levels = sum(new_threatened_board)
        # if new move makes our piece en_pris, then we calculate enemy threatened levels
        # as if there was no such piece. This prevents scenarios where we attack
        # opposition pieces of higher value at the cost of sacrificing our original
        # attacking piece.
        # if our move was a capture, we must take that into account that we gained some material
        piece_type = board.piece_type_at(move_obj.to_square)
        if piece_type is not None:
            to_value = PIECE_VALS[piece_type]
        else:
            to_value = 0

        if new_threatened_board[move_obj.to_square] - to_value  > 0.6:
            dummy_board.remove_piece_at(move_obj.to_square)


        opp_new_threatened_levels = sum(get_threatened_board(dummy_board, colour=(not board.turn), piece_types=[1,2,3,4,5]))
        self_lvl_diff = self_new_threatened_levels - self_curr_threatened_levels

        opp_lvl_diff = opp_new_threatened_levels - opp_curr_threatened_levels

        # psychologically, protecting pieces is more favorable than attacking pieces
        # therefore we weight being in a safer position more heavily than being in a
        # more pressuring situation
        # however this happens only if our move is not a capture.


        lvl_diff = opp_lvl_diff - self_lvl_diff*1.25*solo_factor

        if piece_type is not None: # if we captured something
            lvl_diff += to_value
        factor = np.exp(lvl_diff*THREATENED_LVL_DIFF_SF/2)

        # Some moves of the strengthening moves are weird and unlikely due to the
        # fault of the nn. We want these moves to be visible, so we set a threshold
        # for which if these moves have lower prob, we raise them to so that the factor
        # changes are significant.
        if lvl_diff > 0.9:
            move_dic[move_uci] = max(move_dic[move_uci], lower_threshold_prob)
        move_dic[move_uci] *= factor
        if lvl_diff > 0.9:
            strenghening_moves.append(board.san(chess.Move.from_uci(move_uci)))
        elif lvl_diff < -0.9:
            weakening_moves.append(board.san(chess.Move.from_uci(move_uci)))
        else:
            # if move doesn't seem to do anything that threatens or protects pieces, then we check
            # whether it is a "weird" move
            if is_weird_move(board, game_phase, move_uci, self_king_danger_lvl):
                # then incur penalty
                move_dic[move_uci] *= weird_move_sd_dic[game_phase]
                weird_moves.append(board.san(chess.Move.from_uci(move_uci)))
    if log:
        engine.log += "Found moves that are weakening and make our pieces more enpris/opp pieces less enpris: {} \n".format(weakening_moves)
        engine.log += "Found moves that protect our pieces more or apply more pressure to opponent: {} \n".format(strenghening_moves)
        engine.log += "Found weird moves: {} \n".format(weird_moves)
        engine.log = f"Time taken for threat analysis: {time.time() - start} seconds \n"


    # Squares that pinned pieces attack that break the pin are more desirable to move to
    adv_pinned_moves = []
    for move_uci in move_dic.keys():
        to_square = chess.Move.from_uci(move_uci).to_square
        no_pinned_atks = is_attacked_by_pinned(board, to_square, not board.turn)
        if no_pinned_atks > 0:
            # it is a capturing move
            if move_dic[move_uci] < lower_threshold_prob:
                move_dic[move_uci] = lower_threshold_prob
            move_dic[move_uci] *= (break_pin_sf**no_pinned_atks)
            adv_pinned_moves.append(board.san(chess.Move.from_uci(move_uci)))
    if log:
        engine.log += "Found moves that take advantage of pinned pieces: {} \n".format(adv_pinned_moves)

    # If king danger high, then moves that defend our king are more attractive
    before_king_danger = king_danger(board, board.turn, game_phase)
    # if king is not in danger, pass
    if before_king_danger < 250:
        if log:
            engine.log += "King danger {} not high to consider protecting king moves. Skipping... \n".format(before_king_danger)
    else:
        protect_king_moves = []
        for move_uci in move_dic.keys():
            dummy_board= board.copy()
            dummy_board.push_uci(move_uci)
            new_king_danger = king_danger(dummy_board, board.turn, game_phase)
            if new_king_danger <= 0:
                # found move
                if move_dic[move_uci] < lower_threshold_prob:
                    move_dic[move_uci] = lower_threshold_prob
                move_dic[move_uci] *= protect_king_sf*(before_king_danger/50)**(1/4)
                protect_king_moves.append(board.san(chess.Move.from_uci(move_uci)))
            elif before_king_danger/new_king_danger > 1.5:
                # found move
                if move_dic[move_uci] < lower_threshold_prob:
                    move_dic[move_uci] = lower_threshold_prob
                denom = max(new_king_danger, 50)
                move_dic[move_uci] *= protect_king_sf*(before_king_danger/denom)**(1/4)
                protect_king_moves.append(board.san(chess.Move.from_uci(move_uci)))
        if log:
            engine.log += "Found moves that protect our vulnerable king: {} \n".format(protect_king_moves)
    # Capturing moves are more appealing
    capturing_moves = []
    for move_uci in move_dic.keys():
        if is_capturing_move(board, move_uci):
            # it is a capturing move
            piece_value = PIECE_VALS[board.piece_type_at(chess.Move.from_uci(move_uci).to_square)]
            move_dic[move_uci] *= capture_sf * (piece_value**0.25)
            capturing_moves.append(board.san(chess.Move.from_uci(move_uci)))
    if log:
        engine.log += "Found capturing moves from position: {} \n".format(capturing_moves)

    # Capturing enpris pieces are more appealing
    capturing_enpris_moves = []
    for move_uci in move_dic.keys():
        if is_capturing_move(board, move_uci):
            # it is a capturing move
            move_obj = chess.Move.from_uci(move_uci)
            threatened_lvls = calculate_threatened_levels(move_obj.to_square, board)
            # not only is the captured piece enpris, but we are capturing it with the correct piece
            piece_type = board.piece_type_at(move_obj.to_square)
            to_value = PIECE_VALS[piece_type]
            dummy_board = board.copy()
            dummy_board.push(move_obj)
            if threatened_lvls > 0.6 and calculate_threatened_levels(move_obj.to_square, dummy_board) - to_value < 0:  # captured piece is enpris
                move_dic[move_uci] *= capture_en_pris_sf * (threatened_lvls**0.25)
                capturing_enpris_moves.append(board.san(move_obj))
    if log:
        engine.log += "Found capturing enpris moves from position: {} \n".format(capturing_enpris_moves)

    # Capturable pieces are more appealling to move
    capturable_moves = []
    for move_uci in move_dic.keys():
        from_square = chess.Move.from_uci(move_uci).from_square
        if is_capturable(board, from_square):
            # it is a capturing move
            move_dic[move_uci] *= capturable_sf
            capturable_moves.append(board.san(chess.Move.from_uci(move_uci)))
    if log:
        engine.log += "Found moves that move capturable pieces: {} \n".format(capturable_moves)

    # Checks are more appealing (particularly under time pressure)
    checking_moves = []
    for move_uci in move_dic.keys():
        if is_check_move(board, move_uci):
            # depending what mood we are, checks are more attractive
            move_dic[move_uci] *= check_sf_dic[engine.mood]
            checking_moves.append(board.san(chess.Move.from_uci(move_uci)))
    if log:
        engine.log += "Found checking moves: {} \n".format(checking_moves)

    # Takebacks are more appealing
    # We may only calculate this criterion if we have information of previous move
    if prev_board is not None:
        takeback_moves = []
        res = patch_fens(prev_board.fen(), board.fen(), depth_lim=1)
        if res is not None:
            last_move_uci = res[0][0]
            for move_uci in move_dic.keys():
                if is_takeback(prev_board, last_move_uci, move_uci):
                    move_dic[move_uci] *= takeback_sf
                    takeback_moves.append(board.san(chess.Move.from_uci(move_uci)))
        if log:
            engine.log += "Found takeback moves: {} \n".format(takeback_moves)

    # calc threatened of prev board and board of from square
    # Newly threatened en-pris pieces are more appealling to move
    # We may only calculate this criterion if we have information of previous positions
    if prev_board is not None:
        new_threatened_moves = []
        # first get all the squares our own pieces and work out whether they are
        # newly threatened or not
        from_squares = [sq for piece_type in range(1,6) for sq in board.pieces(piece_type, board.turn) ]
        from_sq_dic = {from_sq : is_newly_attacked(prev_board, board, from_sq) for from_sq in from_squares}
        newly_attacked_squares = [sq for sq in from_sq_dic if from_sq_dic[sq] > 0.6]
        for move_uci in move_dic.keys():
            dummy_board = board.copy()
            dummy_board.push_uci(move_uci)
            for square in newly_attacked_squares:
                threatened_levels = calculate_threatened_levels(square, dummy_board)
                difference_in_threatened = from_sq_dic[square] - threatened_levels
                if difference_in_threatened > 0.6:
                    # depending what mood we are, we may be more sensitive to new attacks
                    # also depends on the value of what is newly being attacked
                    move_dic[move_uci] *= new_threatened_sf_dic[engine.mood] * (1 + difference_in_threatened)**0.2
                    new_threatened_moves.append(board.san(chess.Move.from_uci(move_uci)))
                    break
        if log:
            engine.log += "Found moves that respond to newly threatened pieces: {} \n".format(new_threatened_moves)

    # An opponent pawn one step from promotion is the loudest threat on
    # the board -- humans drop everything for it, but the NN under-ranks
    # quiet stopping moves (king walks especially) and the weird-move
    # penalty above then buries them, which once cost a won game (g3
    # played while d2 queened; Ke2 never reached the root set). Boost
    # moves after which no promotion survives: pawn captured, promotion
    # square blocked, or the promoted piece is immediately winnable.
    if opponent_can_promote(board):
        promotion_stopping_moves = []
        for move_uci in move_dic.keys():
            if stops_opponent_promotion(board, move_uci):
                move_dic[move_uci] = max(move_dic[move_uci], lower_threshold_prob)
                move_dic[move_uci] *= PROMOTION_STOP_SF
                promotion_stopping_moves.append(board.san(chess.Move.from_uci(move_uci)))
        if log:
            engine.log += "Found moves that stop the opponent promoting: {} \n".format(promotion_stopping_moves)

    # An opponent passed pawn that has already reached the 6th rank (3rd for
    # a black pawn) is a serious threat two pushes out, well before the
    # opponent_can_promote check above ever fires (that only triggers one
    # push away). Reward moves that land on a square still ahead of it on
    # its file (a physical blockade) or that newly attack such a square
    # (cover the queening lane without occupying it).
    passed_pawn_path_squares = opponent_advanced_passed_pawn_path_squares(board)
    if passed_pawn_path_squares:
        passed_pawn_defence_moves = []
        for move_uci in move_dic.keys():
            move_obj = chess.Move.from_uci(move_uci)
            dummy_board = board.copy()
            dummy_board.push(move_obj)
            to_square = move_obj.to_square
            blockades = to_square in passed_pawn_path_squares
            covers = bool(dummy_board.attacks(to_square) & passed_pawn_path_squares)
            if blockades or covers:
                move_dic[move_uci] = max(move_dic[move_uci], lower_threshold_prob)
                move_dic[move_uci] *= ADVANCED_PASSED_PAWN_DEFENCE_SF
                passed_pawn_defence_moves.append(board.san(move_obj))
        if log:
            engine.log += "Found moves that blockade or cover an advanced opponent passed pawn's path: {} \n".format(passed_pawn_defence_moves)

    # A fork the opponent can play next move is invisible to every heuristic
    # above: nothing is en pris yet, so the threat-response and en-pris
    # blocks see a quiet position. Reward the two defences a human actually
    # spots over the board -- move the forked piece, or cover the square the
    # fork lands on. Gated on there being a fork at all, which is rare, so
    # the scan costs nothing in the common case.
    fork_threat = opponent_fork_threat(board)
    if fork_threat is not None:
        fork_defence_moves = []
        for move_uci in move_dic.keys():
            # Every defence gets the boost, including ones already above the
            # interesting-move threshold: skipping those made it impossible to
            # promote a genuine defence past a higher-ranked non-defence. See
            # the matching block in models/alter_move_prob_nn.py.
            if defends_against_fork(board, move_uci, fork_threat):
                move_dic[move_uci] = max(move_dic[move_uci], lower_threshold_prob)
                move_dic[move_uci] *= FORK_DEFENCE_SF
                fork_defence_moves.append(board.san(chess.Move.from_uci(move_uci)))
        if log:
            engine.log += "Opponent threatens a fork on {} worth {}; moves defending it: {} \n".format(
                chess.square_name(fork_threat["square"]), fork_threat["value"], fork_defence_moves)

    # Offering exchanges/exchanging when material up appealing
    # likewise offering exchanges when material down unappealing
    # calculates threatened levels of every move after its moved at to_square when material imbalance
    good_exchanges = []
    bad_exchanges = []
    # first sum the material on our side compared with opponent side
    mat_dic = {1:1, 2:3.1, 3:3.5, 4:5.5, 5:9.9, 6:3}
    own_mat = sum([len(board.pieces(x, board.turn))*mat_dic[x] for x in range(1,6)])
    opp_mat = sum([len(board.pieces(x, not board.turn))*mat_dic[x] for x in range(1,6)])
    if own_mat - opp_mat > 2.9: # if we are more than a knight up, encourage trades
        for move_uci in move_dic.keys():
            if is_offer_exchange(board, move_uci) == True:
                move_dic[move_uci] *= exchange_sf_dic[engine.mood]
                good_exchanges.append(board.san(chess.Move.from_uci(move_uci)))
    elif opp_mat - own_mat > 2.9: # if we are more than a knight down, discourage trades
        for move_uci in move_dic.keys():
            if is_offer_exchange(board, move_uci) == True:
                move_dic[move_uci] /= exchange_sf_dic[engine.mood]
                bad_exchanges.append(board.san(chess.Move.from_uci(move_uci)))
    if log:
        engine.log += "Found moves that encourage exchanges as we are material up: {} \n".format(good_exchanges)
        engine.log += "Found moves that trade when we are material down: {} \n".format(bad_exchanges)

    # Offering exchanges/exchanging when king danger is high appealing
    # However if opponent is in even more danger, than we pieces on board
    # calculates threatened levels of every move after its moved at to_square when king danger imbalance
    good_king_exchanges = []
    bad_king_exchanges = []


    if abs(opp_king_danger_lvl - self_king_danger_lvl) < 400:
        # indifferent, keep pieces on
        pass
    elif opp_king_danger_lvl - self_king_danger_lvl >= 400 and opp_king_danger_lvl > 500:
        # opponent is in much higher danger level than we are
        # discourage trades
        for move_uci in move_dic.keys():
            if is_offer_exchange(board, move_uci) == True:
                move_dic[move_uci] /= exchange_k_danger_sf_dic[engine.mood]
                bad_king_exchanges.append(board.san(chess.Move.from_uci(move_uci)))
    elif self_king_danger_lvl - opp_king_danger_lvl >= 400 and self_king_danger_lvl > 500:
        # we are in much more king danger than opponent
        # encourage trades
        for move_uci in move_dic.keys():
            if is_offer_exchange(board, move_uci) == True:
                move_dic[move_uci] *= exchange_k_danger_sf_dic[engine.mood]
                good_king_exchanges.append(board.san(chess.Move.from_uci(move_uci)))
    if log:
        engine.log += "Found moves that encourage exchanges when our king is in danger: {} \n".format(good_king_exchanges)
        engine.log += "Found moves that trade when enemy king is in danger: {} \n".format(bad_king_exchanges)

    # Pushing passed pawns in endgame more appealing
    if game_phase == "endgame":
        passed_pawn_moves = []
        for move_uci in move_dic.keys():
            move_obj = chess.Move.from_uci(move_uci)
            move_piece_type = board.piece_type_at(move_obj.from_square)
            if move_piece_type == chess.PAWN:
                passed_result = is_open_file(board, chess.square_file(move_obj.from_square))
                if board.turn == chess.WHITE and passed_result == -2:
                    move_dic[move_uci] *= passed_pawn_end_sf
                    passed_pawn_moves.append(board.san(move_obj))
                elif board.turn == chess.BLACK and passed_result == 2:
                    move_dic[move_uci] *= passed_pawn_end_sf
                    passed_pawn_moves.append(board.san(move_obj))
        if log:
            engine.log += "Found moves that push passed pawns in the endgame: {} \n".format(passed_pawn_moves)

    # Repeat moves are undesirable
    # These moves are defined to be moves which repeatedly move a piece, and goto a square
    # which we could have gone to with the piece last move (including moving piece back and forth)
    if prev_board is not None and prev_prev_board is not None:
        repeat_moves = []
        res = patch_fens(prev_prev_board.fen(), prev_board.fen(), depth_lim=1)
        if res is not None:
            last_own_move_uci = res[0][0]
            last_own_move_obj = chess.Move.from_uci(last_own_move_uci)
            previous_reach = set([move.to_square for move in prev_prev_board.legal_moves if move.from_square == last_own_move_obj.from_square] + [last_own_move_obj.from_square])
            for move_uci in move_dic.keys():
                move_obj = chess.Move.from_uci(move_uci)
                if move_obj.from_square == last_own_move_obj.to_square: # if we are moving the same piece as before
                    to_square = move_obj.to_square
                    if to_square in previous_reach: # then we have found repeating move
                        move_dic[move_uci] *= repeat_sf_dic[engine.mood]
                        repeat_moves.append(board.san(move_obj))

        if log:
            engine.log += "Found moves that are repetitive, and waste time: {} \n".format(repeat_moves)

    # Normalising and sorting finalising probabilities
    total = sum(move_dic.values()) + 10**(-10)
    move_dic = {k : move_dic[k]/total for k in sorted(move_dic.keys(), reverse=True, key=lambda x: move_dic[x])}

    end = time.time()
    if log:
        # make the move_dic and prob look nicely formatted in the log
        log_move_dic = {board.san(chess.Move.from_uci(k)) : round(v, 5) for k,v in move_dic.items()}
        engine.log += "Move_dic after alteration: {} \n".format(log_move_dic)
        engine.log += "Move_dic alterations performed in {} seconds. \n".format(end-start)
    return move_dic


def cap_re_evaluation_optimism(re_evaluations_dic, full_evals,
                               max_optimism=REEVAL_OPTIMISM_CAP_CP):
    """ Stop narrowed human-filtered re-evaluation over-promising.

    `re_evaluate` searches only the opponent's human top-k replies (deliberate
    human foresight). When a tactic falls outside that shortlist, the narrowed
    search scores our candidate too highly. It then replaced the candidate's
    full-width Stockfish eval in `new_human_move_evals`, so a blunder looked
    better than it really was.

    Allow re-evaluation to cloud a move's score upward by at most
    `max_optimism` centipawns over its full-width eval. Downward clouds are
    untouched (missing a resource is the realistic error), and candidates
    without a full-width eval are untouched.

    Returns (priced_dic, capped) where capped maps move_uci ->
    (full_eval, original_reeval_eval, depth_considered) for logging.
    """
    capped = {}
    priced = {}
    for move_uci, value in re_evaluations_dic.items():
        eval_, depth_considered = value
        full_eval = full_evals.get(move_uci)
        if (eval_ is not None and full_eval is not None
                and eval_ > full_eval + max_optimism):
            capped[move_uci] = (full_eval, eval_, depth_considered)
            priced[move_uci] = [full_eval + max_optimism, depth_considered]
        else:
            priced[move_uci] = value
    return priced, capped


def equalize_decided_endgame_evals(board, move_evals, game_phase):
    """Collapse the eval gaps among clearly winning moves in a simple endgame.

    Only applies when the position is an endgame with at most
    DECIDED_ENDGAME_MAX_NON_KING_PIECES non-king pieces and the best candidate
    reaches DECIDED_ENDGAME_MIN_EVAL. Every candidate at or above
    DECIDED_ENDGAME_STILL_WINNING_EVAL is raised to the best candidate's eval,
    leaving the existing human prior, conversion-progress and safety terms to
    pick among moves that all win. Candidates below that floor keep their
    lower eval, so a move that drops the win still cannot win the tie-break.
    Compressed forced-mate scores (>= WINNING_MATE_CAP) are left untouched so
    M3+ ordering survives. Returns move_evals unchanged when the regime does
    not apply.
    """
    if game_phase != "endgame" or not move_evals:
        return move_evals
    non_king_pieces = chess.popcount(int(board.occupied) & ~int(board.kings))
    if non_king_pieces > DECIDED_ENDGAME_MAX_NON_KING_PIECES:
        return move_evals
    numeric = [v[0] for v in move_evals.values() if v[0] is not None]
    if not numeric:
        return move_evals
    best = max(numeric)
    if best < DECIDED_ENDGAME_MIN_EVAL or best >= WINNING_MATE_CAP:
        return move_evals

    floor = DECIDED_ENDGAME_STILL_WINNING_EVAL
    equalized = {}
    changed = False
    for move_uci, value in move_evals.items():
        eval_, depth_considered = value
        if eval_ is not None and floor <= eval_ < best:
            equalized[move_uci] = [best, depth_considered]
            changed = True
        else:
            equalized[move_uci] = value
    return equalized if changed else move_evals


def price_repetitions(engine, board, move_evals, log=True):
    """ Re-prices candidate moves that repeat a position earlier in the game.

        The engine's own board carries only the last few plies (the client
        caps its fen window), and Stockfish is handed that same short stack,
        so neither can see a threefold coming: a knight or queen shuffle
        spans a dozen plies. Left unpriced, a repetition looks like any other
        quiet move and gets picked on a few centipawns of eval noise -- which
        is how a won game was drawn by repetition on 2026-09-05 while five
        pawns up with 43 seconds on the clock.

        Two adjustments, both driven by the whole-game position_counts the
        client supplies:

        - A move whose resulting position has already occurred twice puts it
          on the board for the third time, so its true value is a draw. We
          say so: the eval becomes 0. This is deliberately signed rather than
          a penalty -- when we are losing, a repetition is worth more than
          the alternatives and should now be *preferred*.
        - A winning move that leaves the opponent an immediate legal reply
          reaching a position already seen twice also concedes a draw (the
          opponent will take it). Check that one ply ahead: on 2026-12-20 a
          +14 winning endgame was drawn because ...Kd6 itself only repeated a
          position once (so it merely took the twofold penalty) but White's
          reply Rf6+ was the third occurrence of another position.
        - A move that merely repeats a position once is the setup rather than
          the draw itself, so it takes a modest penalty, and only while we
          are winning enough that giving up REPETITION_TWOFOLD_PENALTY still
          leaves us better. That is what breaks the near-tie which starts a
          shuffle in the first place.
        - While pinned on the clock (own <= REPETITION_CLOCK_PINNED_OWN_TIME
          and the opponent at least REPETITION_CLOCK_PINNED_AHEAD_RATIO times
          our clock), a draw loop is a loss rather than salvation: allowing
          an immediate opponent threefold takes REPETITION_CLOCK_PINNED_PENALTY
          even from a losing eval (it used to be kept untouched below 0), and
          a first repeat takes it when the eval sits in the near-equal band
          (-REPETITION_CLOCK_PINNED_PENALTY..REPETITION_CLOCK_PINNED_PENALTY),
          so a -60cp position is no longer happy to shuffle. A clearly lost
          position still keeps its repeat (a draw is worth taking there).
        - The mirror case: the *opponent* is low on time (opp <=
          REPETITION_FLAG_OPP_TIME) and we hold more time than they do
          (>= REPETITION_FLAG_AHEAD_RATIO times, a small 1.1x edge). We can
          flag them,
          so a threefold is not a draw to accept but the half point we are
          trying not to give away. A move completing a threefold, a move
          letting the opponent reply into one, and a first repeat each take
          REPETITION_CLOCK_PINNED_PENALTY, again except from a clearly lost
          eval (2026-12-22 Game 6: 44s vs 21s, Qf5+/Qe6 loop drawn).

        Returns a new {move_uci: [eval, depth_considered]} dict; the input is
        left untouched. A caller with no position_counts (the simulator, the
        parity harness) gets it back unchanged, so this cannot perturb any
        pre-existing behaviour.
    """
    counts = engine.input_info.get("position_counts")
    if not counts:
        return move_evals

    own_time = _last_clock(engine.input_info.get("self_clock_times"))
    opp_time = _last_clock(engine.input_info.get("opp_clock_times"))
    # We are the one about to flag: a draw loop is a loss, not salvation.
    clock_pinned = (
        own_time is not None and opp_time is not None
        and own_time <= REPETITION_CLOCK_PINNED_OWN_TIME
        and opp_time >= own_time * REPETITION_CLOCK_PINNED_AHEAD_RATIO
    )
    # The opponent is the one about to flag. Repeating is not how you win that
    # race: a threefold draw hands them the half point, so any repeat is
    # priced as a loss unless the board is already clearly lost (a losing
    # player still takes a draw where they can get one).
    flagging = (
        own_time is not None and opp_time is not None
        and opp_time <= REPETITION_FLAG_OPP_TIME
        and own_time >= opp_time * REPETITION_FLAG_AHEAD_RATIO
    )

    def _opponent_has_threefold_reply(after: chess.Board) -> bool:
        if after.is_game_over():
            return False
        for reply in after.legal_moves:
            reply_board = after.copy(stack=False)
            reply_board.push(reply)
            if counts.get(reply_board.epd(), 0) >= 2:
                return True
        return False

    priced = {}
    drawn, allowed_draw, discouraged, clock_discouraged = [], [], [], []
    for move_uci, value in move_evals.items():
        eval_, depth_considered = value
        if eval_ is None:
            priced[move_uci] = value
            continue
        dummy_board = board.copy(stack=False)
        try:
            dummy_board.push_uci(move_uci)
        except (ValueError, AssertionError):
            priced[move_uci] = value
            continue
        seen = counts.get(dummy_board.epd(), 0)
        if seen >= 2:
            if flagging and eval_ > -REPETITION_CLOCK_PINNED_PENALTY:
                # Flagging the opponent: this move is the third occurrence of
                # a position. Under normal eval a draw is worth 0, but here
                # the draw is the one thing the opponent can still get, so
                # price it as a loss instead of taking it. Only when the
                # position is not already clearly lost (a losing player keeps
                # the draw).
                priced[move_uci] = [eval_ - REPETITION_CLOCK_PINNED_PENALTY,
                                    depth_considered]
                clock_discouraged.append(board.san(chess.Move.from_uci(move_uci)))
            else:
                priced[move_uci] = [REPETITION_DRAW_EVAL, depth_considered]
                drawn.append(board.san(chess.Move.from_uci(move_uci)))
        elif _opponent_has_threefold_reply(dummy_board) and (
                eval_ > REPETITION_DRAW_EVAL or clock_pinned or flagging):
            if eval_ > REPETITION_DRAW_EVAL:
                # Opponent can claim a draw on their next move; from a winning
                # position that is worth exactly a draw, not our eval.
                priced[move_uci] = [REPETITION_DRAW_EVAL, depth_considered]
                allowed_draw.append(board.san(chess.Move.from_uci(move_uci)))
            else:
                # Pinned on the clock (or flagging the opponent) and not
                # winning: handing the opponent a draw gives away the flag
                # race, so price it as a loss.
                priced[move_uci] = [eval_ - REPETITION_CLOCK_PINNED_PENALTY,
                                    depth_considered]
                clock_discouraged.append(board.san(chess.Move.from_uci(move_uci)))
        elif seen == 1 and eval_ > REPETITION_WINNING_EVAL + REPETITION_TWOFOLD_PENALTY:
            priced[move_uci] = [eval_ - REPETITION_TWOFOLD_PENALTY, depth_considered]
            discouraged.append(board.san(chess.Move.from_uci(move_uci)))
        elif (seen == 1 and clock_pinned
              and abs(eval_) <= REPETITION_CLOCK_PINNED_PENALTY):
            priced[move_uci] = [eval_ - REPETITION_CLOCK_PINNED_PENALTY,
                                depth_considered]
            clock_discouraged.append(board.san(chess.Move.from_uci(move_uci)))
        elif (seen == 1 and flagging
              and eval_ > -REPETITION_CLOCK_PINNED_PENALTY):
            # Flagging the opponent: a first repeat is the setup for the
            # threefold that would hand them the draw. Discourage it too, but
            # only when we are not clearly lost (a losing player keeps the
            # draw).
            priced[move_uci] = [eval_ - REPETITION_CLOCK_PINNED_PENALTY,
                                depth_considered]
            clock_discouraged.append(board.san(chess.Move.from_uci(move_uci)))
        else:
            priced[move_uci] = value

    if log and (drawn or allowed_draw or discouraged or clock_discouraged):
        engine.log += "Repetition pricing: {} would be a threefold (priced as a draw), {} allow an immediate opponent threefold (priced as a draw), {} repeat a position once (penalised {}cp), {} clock-pinned/flagging repeats (penalised {}cp). \n".format(
            drawn or "none", allowed_draw or "none", discouraged or "none",
            REPETITION_TWOFOLD_PENALTY, clock_discouraged or "none",
            REPETITION_CLOCK_PINNED_PENALTY)
    return priced


def _last_clock(times):
    """ Latest clock reading, or None when the caller supplied no clocks
        (the parity snapshot, older replays). """
    if not times:
        return None
    return max(times[-1], 0.0)


def human_endgame_progress_adjustments(
    board: chess.Board,
    move_evals: dict,
    game_phase: str,
    liq_urgency: float = 0.0,
    min_eval: float = HUMAN_PROGRESS_MIN_EVAL,
    tolerance: float = PROGRESS_EVAL_TOLERANCE,
    scale_cp: float = HUMAN_PROGRESS_SCALE_CP,
    own_time: float = None,
    input_info: dict = None,
    root_mate_map: dict = None,
) -> dict:
    """Compute centipawn conversion-progress adjustments for human-filtered
    winning endgames and low-time winning scrambles.

    - Default (`own_time=None` or `own_time > WIN_SCRAMBLE_MAX_TIME`):
      only active when `game_phase == "endgame"`, `liq_urgency == 0.0`, and
      `best_eval >= min_eval`.
    - Low-time scramble (`own_time <= WIN_SCRAMBLE_MAX_TIME`):
      active in any game phase when `liq_urgency == 0.0` and
      `best_eval >= WIN_PLAN_MIN_EVAL` (or `game_phase == "endgame"` and
      `best_eval >= min_eval`), layering `focused_win_conversion_score` so the
      bot commits to one clear winning route (single lead passer, piece
      simplification trades, forced-mate closing, bare-king box).

    Returns {move_uci: delta_cp} for moves with a non-zero adjustment.
    """
    low_time_win_mode = (own_time is not None and own_time <= WIN_SCRAMBLE_MAX_TIME)
    if (game_phase != "endgame" and not low_time_win_mode) or liq_urgency > 0.0 or not move_evals:
        return {}
    valid_evals = {k: v[0] for k, v in move_evals.items() if v[0] is not None}
    if not valid_evals:
        return {}
    best_eval = max(valid_evals.values())
    required_eval = min_eval if game_phase == "endgame" else max(min_eval, WIN_PLAN_MIN_EVAL)
    if best_eval < required_eval:
        return {}

    own_last_move = resolve_own_last_move(board, input_info)
    cursor_sq = own_last_move.to_square if own_last_move is not None else None
    seen_keys = seen_position_keys(board)
    adjustments = {}
    for move_uci, eval_ in valid_evals.items():
        try:
            move_obj = chess.Move.from_uci(move_uci)
        except ValueError:
            continue
        cp_delta = 0.0
        if game_phase == "endgame":
            bonus, penalty = move_progress_score(
                board, move_obj, seen_keys=seen_keys, own_last_move=own_last_move
            )
            net = -penalty
            if eval_ >= best_eval - tolerance:
                net += bonus
            cp_delta += net * scale_cp
        if low_time_win_mode and best_eval >= WIN_PLAN_MIN_EVAL:
            f_bonus, f_penalty = focused_win_conversion_score(
                board,
                move_obj,
                own_time=own_time,
                best_eval=best_eval,
                mate_in=(root_mate_map or {}).get(move_uci),
                cursor_sq=cursor_sq,
            )
            f_net = -f_penalty
            if eval_ >= best_eval - tolerance:
                f_net += f_bonus
            cp_delta += f_net * WIN_CONVERSION_CP_SCALE
        if cp_delta != 0.0:
            adjustments[move_uci] = cp_delta
    return adjustments


def human_scramble_mouse_adjustments(
    board: chess.Board,
    move_evals: dict,
    own_time: float,
    input_info: dict = None,
    *,
    tolerance: float = PROGRESS_EVAL_TOLERANCE,
    progress_active: bool = False,
) -> dict:
    """Centipawn cursor-proximity cost and consecutive same-piece streak bonus
    for human-filtered move selection under time pressure (`own_time < 15s`).

    Inactive when `own_time >= SCRAMBLE_MOUSE_MAX_TIME` or when `own_last_move`
    is unknown (e.g. opening move 1 or isolated single-FEN tests).
    """
    if own_time is None or own_time >= SCRAMBLE_MOUSE_MAX_TIME or not move_evals:
        return {}
    own_last_move = resolve_own_last_move(board, input_info)
    if own_last_move is None:
        return {}
    valid_evals = {k: v[0] for k, v in move_evals.items() if v[0] is not None}
    if not valid_evals:
        return {}

    best_eval = max(valid_evals.values())
    eff_t = max(1.0, float(own_time))
    urgency = min(1.0, max(0.0, (SCRAMBLE_MOUSE_MAX_TIME - eff_t) / max(SCRAMBLE_MOUSE_MAX_TIME - 1.0, 1.0)))
    cursor_sq = own_last_move.to_square

    has_non_undo_peer = any(
        not (
            chess.Move.from_uci(m).from_square == cursor_sq
            and chess.Move.from_uci(m).to_square == own_last_move.from_square
            and not board.is_capture(chess.Move.from_uci(m))
        )
        and ev >= best_eval - tolerance
        for m, ev in valid_evals.items()
    )

    adjustments = {}
    for move_uci, eval_ in valid_evals.items():
        try:
            move_obj = chess.Move.from_uci(move_uci)
        except ValueError:
            continue
        from_dist = euclidean_square_distance(cursor_sq, move_obj.from_square)
        move_span = euclidean_square_distance(move_obj.from_square, move_obj.to_square)
        dist_factor = MOUSE_DIST_FLOOR_FACTOR + MOUSE_DIST_URGENCY_RAMP * urgency
        delta_cp = -MOUSE_DIST_CP_PER_SQ * dist_factor * (
            from_dist + MOUSE_TO_DIST_MOVE_MULTIPLIER * move_span
        )

        if move_obj.from_square == cursor_sq:
            is_non_cap_undo = (
                move_obj.to_square == own_last_move.from_square
                and not board.is_capture(move_obj)
            )
            if is_non_cap_undo:
                if not progress_active and has_non_undo_peer:
                    delta_cp -= SCRAMBLE_UNDO_CP_PENALTY * (0.50 + 0.50 * urgency)
            elif eval_ >= best_eval - tolerance:
                after = board.copy(stack=False)
                after.push(move_obj)
                cap_pt = board.piece_type_at(move_obj.to_square)
                cap_val = PIECE_VALS.get(cap_pt, 1 if board.is_en_passant(move_obj) else 0)
                if calculate_threatened_levels(move_obj.to_square, after) - cap_val <= 0.6:
                    delta_cp += SAME_PIECE_STREAK_CP * (0.40 + 0.60 * urgency)

        if delta_cp != 0.0:
            adjustments[move_uci] = delta_cp
    return adjustments


def compute_human_prior_adjustments(
    move_evals: dict,
    raw_move_probs: dict,
    liq_urgency: float = 0.0,
    min_eval: float = HUMAN_PRIOR_MIN_EVAL,
    weight: float = HUMAN_PRIOR_WEIGHT,
    min_log_ratio: float = HUMAN_PRIOR_MIN_LOG_RATIO,
) -> dict:
    """Soft log-probability human prior gated to decided winning positions.

    Only active when ``best_eval >= min_eval`` and flag-insurance liquidation
    is inactive (``liq_urgency == 0.0``). Returns ``{move_uci: delta_cp}``
    (<= 0.0) penalising low-probability shortlist moves relative to the
    highest-probability shortlisted move in ``raw_move_probs`` (the unaltered
    NN human distribution).
    """
    if weight <= 0.0 or liq_urgency > 0.0 or not move_evals or not raw_move_probs:
        return {}
    valid_evals = [v[0] for v in move_evals.values() if v[0] is not None]
    if not valid_evals or max(valid_evals) < min_eval:
        return {}
    p_max = max((float(raw_move_probs.get(m, 0.0)) for m in move_evals), default=0.0)
    if p_max <= 0.0:
        return {}
    adjustments = {}
    for m in move_evals:
        p = max(float(raw_move_probs.get(m, 0.0)), 1e-6)
        log_ratio = max(float(np.log(p / p_max)), float(min_log_ratio))
        if log_ratio != 0.0:
            adjustments[m] = weight * log_ratio
    return adjustments
