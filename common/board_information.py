# -*- coding: utf-8 -*-
"""
Created on Sat Sep  2 19:10:11 2023

@author: xusem
"""
import chess
import chess.engine
from dataclasses import dataclass
import numpy as np
import math
import sys
import os
from typing import Optional

from common.constants import (
    PATH_TO_STOCKFISH, FORK_MIN_GAIN, PHASE_BRIDGE_WIDTH,
    PROGRESS_REPEAT_PENALTY, PROGRESS_UNDO_PENALTY, PROGRESS_CAPTURE_BONUS,
    PROGRESS_PAWN_PUSH_BONUS, PROGRESS_PASSED_PAWN_BONUS, PROGRESS_PROMOTION_BONUS,
    PROGRESS_PAWN_ADVANCE_COEFF, TAKEBACK_PREMOVE_MIN_CP,
    SCRAMBLE_MOUSE_MAX_TIME, MOUSE_FROM_DIST_BASE_WEIGHT,
    MOUSE_FROM_DIST_URGENCY_BOOST, MOUSE_TO_DIST_WEIGHT,
    SAME_PIECE_STREAK_APPEAL, SCRAMBLE_UNDO_APPEAL_PENALTY,
    WIN_SCRAMBLE_MAX_TIME, WIN_PLAN_MIN_EVAL,
    LEAD_PASSER_PUSH_APPEAL, LEAD_PASSER_RANK_APPEAL,
    LEAD_PASSER_CLEAR_PATH_APPEAL, SECONDARY_PASSER_SUPPRESS_APPEAL,
    AIMLESS_PAWN_PUSH_PENALTY_APPEAL, WIN_SIMPLIFY_TRADE_APPEAL,
    ENDGAME_SAFE_KING_MARCH_APPEAL, BARE_KING_BOX_APPEAL,
)

PIECE_VALS = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3.5, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 1000}

# value of each piece, used in engine.check_obvious for takebacks
points_dic = {chess.PAWN: 2,
              chess.KNIGHT: 20,
              chess.BISHOP: 20.5,
              chess.ROOK: 35.5,
              chess.QUEEN: 55,
              chess.KING: 0}
# danger value of each piece to the king
danger_dic = {chess.PAWN: 15,
              chess.KNIGHT: 10,
              chess.BISHOP: 10.5,
              chess.ROOK: 35.5,
              chess.QUEEN: 55,
              chess.KING: 0}
# protective value of each piece to the king
prot_dic = {chess.PAWN: 40,
              chess.KNIGHT: 20,
              chess.BISHOP: 20.5,
              chess.ROOK: 25.5,
              chess.QUEEN: 55,
              chess.KING: 0}
# a different value dictionary for checking en_pris
p_dic = {chess.PAWN: 1,
              chess.KNIGHT: 3,
              chess.BISHOP: 3,
              chess.ROOK: 5,
              chess.QUEEN: 9,
              chess.KING: 100}


def get_attackers_en_pris(board):
    ''' given a board, get the attackers (of current turn colour) that are attacking
        and en pris target such that the exchange is favourable. Return dictionary
        of squares and their attractiveness to move. '''
    opp_colour = not board.turn
    opp_threatened_board = get_threatened_board(board, opp_colour)
    opp_threatened_squares = [i for i in range(64) if opp_threatened_board[i] > 0]
    en_pris_attackers = {}
    for opp_sq in opp_threatened_squares:
        candidates = board.attackers(board.turn, opp_sq)
       
        for candidate in candidates:
            move = chess.Move(candidate,opp_sq)
            dummy_board = board.copy()
            dummy_board.push(move)
            if calculate_threatened_levels(opp_sq, dummy_board) - PIECE_VALS[board.piece_type_at(opp_sq)] <= 0:
                if candidate in en_pris_attackers:
                    en_pris_attackers[candidate] += opp_threatened_board[opp_sq]
                else:
                    en_pris_attackers[candidate] = opp_threatened_board[opp_sq]
    return en_pris_attackers

def get_threatened_board(board, colour=chess.WHITE, piece_types=[1,2,3,4,5,6]):
    ''' Given a position and a colour, create a board identifying how threatened
        each piece of that colour is. '''
    threatened_board = [0]*64
    for piece_type in piece_types:
        squares = board.pieces(piece_type,colour)
        for square in squares:
            levels = calculate_threatened_levels(square, board)
            threatened_board[square] = levels
    
    return threatened_board

def _threatened_recurse(square, board, vals, base_colour):
    opp_colour = not base_colour
    if len(vals) %2 == 1:
        # then we are looking for not base_colour attackers
        attackers = list(board.attackers(opp_colour, square))
        attackers = [a for a in attackers if chess.Move(a, square) in board.legal_moves]
        val_multiplier = 1
    else:
        # then we are looking for base_colour attackers
        attackers = list(board.attackers(base_colour, square))
        attackers = [a for a in attackers if chess.Move(a, square) in board.legal_moves]
        val_multiplier = -1
    if len(attackers) == 0:
        return vals
    else:
        least_val_attacker_sq = min(attackers, key= lambda x: PIECE_VALS[board.piece_type_at(x)])
        new_vals = vals + [vals[-1] + val_multiplier*PIECE_VALS[board.piece_type_at(square)]]

        new_board = board.copy()
        move = chess.Move(least_val_attacker_sq, square)
        # make sure that we arrange its the proper turn
        new_board.turn = new_board.piece_at(least_val_attacker_sq).color
        if move in new_board.legal_moves:
            new_board.push(move)
        else:
            return new_vals + [new_vals[-1] - val_multiplier*1000]
        return _threatened_recurse(square, new_board, new_vals, base_colour)
        
def _exchange_recurse(vals, start_index, current_score, depth):
    if len(vals) == 0:
        return current_score
    if start_index == 0: # then trying to maximise
        stopping_i = vals[start_index::2].index(max(vals[start_index::2]))*2
        if vals[stopping_i] <= current_score and depth != 1:
            # no longer in the interest of the even indices to stop earlier
            return current_score
        elif vals[stopping_i] <= current_score and depth == 1:
            # first iteration slightly different, we need to do an odd index check too
            return _exchange_recurse(vals[:vals.index(current_score)], not start_index, current_score, depth=depth+1)
    elif start_index == 1:
        if len(vals) == 1:
            # only possibility is vals = [0]
            return max(0, current_score)
        stopping_i = 1 + 2*vals[start_index::2].index(min(vals[start_index::2]))
        if vals[stopping_i] >= current_score:
            # no longer in the interest of the even indices to stop earlier
            return current_score
    new_current_score = vals[stopping_i]
    return _exchange_recurse(vals[:stopping_i], not start_index, new_current_score, depth=depth+1)

def _find_exchange_value(vals):
    ''' Given a set of exchanges, find the optimum value with both sides playing perfect '''
    # start with even indicies which we are trying to maximise
    # it actually doesn't matter whether we start with even or odd
    start_index=0
    score = vals[-1]
    score = _exchange_recurse(vals, start_index, score, depth=1)
    return score

def calculate_threatened_levels(square, board):
    if board.piece_at(square) is None:
        return 0
    dummy_board = board.copy()
    dummy_board.turn = not board.color_at(square)
    vals = [0]
    vals = _threatened_recurse(square, dummy_board, vals, board.piece_at(square).color)
    return _find_exchange_value(vals)

def get_potential_threatened(board, sq):
    ''' Given a board and a square (which is occupied), return a dictionary of
        the legal move to squares and the corresponding en pris values, taking
        into account of captures. Note that higher values are more attractive. '''
    # sanity check assertions
    assert board.piece_at(sq) is not None
    assert board.piece_at(sq).color == board.turn
    # now find all legal moves from that square
    relevant_moves = [move for move in board.legal_moves if move.from_square == sq]
    
    return_dic = {}
    for move in relevant_moves:
        if board.piece_at(move.to_square) is not None: # then the move captures something
            handicap = -1*PIECE_VALS[board.piece_type_at(move.to_square)]
        else:
            handicap = 0
        dummy_board = board.copy()
        dummy_board.push(move)
        return_dic[move.to_square] = (calculate_threatened_levels(move.to_square, dummy_board) + handicap)*-1
    
    return return_dic

def get_new_threatened(board, sq):
    ''' Given a board and a square (which is occupied), return a dictionary of
        the legal move to squares and the corresponding values which indicate if
        the new move created a new threat to the opposition (made opposition piece
        en pris). We take into account of captures (piece that disappear). Higher
        values are more attractive moves. '''
    # sanity check assertions
    assert board.piece_at(sq) is not None
    assert board.piece_at(sq).color == board.turn
    # first find oppositions threatened levels
    prev_threatened_board = np.array(get_threatened_board(board,colour=not board.turn))
    
    # now find all legal moves from that square
    relevant_moves = [move for move in board.legal_moves if move.from_square == sq]
    
    return_dic = {}
    for move in relevant_moves:
        if board.piece_at(move.to_square) is not None: # then the move captures something
            handicap = PIECE_VALS[board.piece_type_at(move.to_square)]
        else:
            handicap = 0
        
        dummy_board = board.copy()
        dummy_board.push(move)
        
        # now calculated new threatened board of opposition
        new_threatened_board = np.array(get_threatened_board(dummy_board,colour=dummy_board.turn))
        difference = np.sum(new_threatened_board - prev_threatened_board) + handicap
        
        return_dic[move.to_square] = difference
        # note difference can be negative if the move removes an attacker
    return return_dic

def get_new_hanging(board, sq):
    ''' Given a board and a square (which is occupied), return a dictionary of
        the legal move to squares and the corresponding values which indicate if
        the new move created a new hanging piece in own position. We do NOT take into 
        account of captures (piece that disappear). Note higher values mean
        bad thing (penalty). '''
    # sanity check assertions
    assert board.piece_at(sq) is not None
    assert board.piece_at(sq).color == board.turn
    # first find oppositions threatened levels
    prev_threatened_board = np.array(get_threatened_board(board,colour=board.turn))
    # note we want to ignore the entries where the move moved from/to
    # as we strictly only want to detect other squares left hanging
    prev_threatened_board[sq] = 0
    # now find all legal moves from that square
    relevant_moves = [move for move in board.legal_moves if move.from_square == sq]
    
    return_dic = {}
    for move in relevant_moves:        
        dummy_board = board.copy()
        dummy_board.push(move)
        
        # now calculated new threatened board of opposition
        new_threatened_board = np.array(get_threatened_board(dummy_board,colour=board.turn))
        # note we want to ignore the entries where the move moved from/to
        # as we strictly only want to detect other squares left hanging
        new_threatened_board[sq] = new_threatened_board[move.to_square] = 0
         
        difference = np.sum(new_threatened_board - prev_threatened_board)
        
        return_dic[move.to_square] = difference
        # note difference can be negative if the move removes an attacker
    return return_dic


def is_open_file(board, file):
    ''' Given a position, returns either +2: file is semi open for white, -2:
        file is semi open for black, 0: file is closed or True: file is fully open. '''
    
    bb_dic = {0:chess.BB_FILE_A,
              1:chess.BB_FILE_B,
              2:chess.BB_FILE_C,
              3:chess.BB_FILE_D,
              4:chess.BB_FILE_E,
              5:chess.BB_FILE_F,
              6:chess.BB_FILE_G,
              7:chess.BB_FILE_H}
    
    white_pawn_true = False
    black_pawn_true = False
    
    for square in chess.SquareSet(bb_dic[file]):
        if board.piece_type_at(square) == chess.PAWN:
            if board.color_at(square) == chess.WHITE:
                white_pawn_true = True
            elif board.color_at(square) == chess.BLACK:
                black_pawn_true = True
    
    if white_pawn_true:
        if black_pawn_true:
            return 0
        else:
            return -2
    else:
        if black_pawn_true:
            return 2
        else:
            return True

def is_locked_file(board, file):
    ''' Given a position, check if a given file is pawn locked. '''
    bb_dic = {0:chess.BB_FILE_A,
              1:chess.BB_FILE_B,
              2:chess.BB_FILE_C,
              3:chess.BB_FILE_D,
              4:chess.BB_FILE_E,
              5:chess.BB_FILE_F,
              6:chess.BB_FILE_G,
              7:chess.BB_FILE_H}
    dummy_board = board.copy()
    dummy_board.turn = chess.WHITE
    legal_moves_from_sq_white = [move.from_square for move in dummy_board.legal_moves]
    dummy_board.turn = chess.BLACK
    legal_moves_from_sq_black = [move.from_square for move in dummy_board.legal_moves]
    
    pawn_true = False
    white_pawn_true = False
    black_pawn_true = False
    for square in chess.SquareSet(bb_dic[file]):
        if board.piece_type_at(square) == chess.PAWN:
            pawn_true = True
            if board.color_at(square) == chess.WHITE:
                if square in legal_moves_from_sq_white:
                    white_pawn_true = True
            elif board.color_at(square) == chess.BLACK:
                if square in legal_moves_from_sq_black:
                    black_pawn_true = True
    
    if white_pawn_true == False and black_pawn_true == False and pawn_true == True:
        return True
    else:
        return False

def king_danger(board, side, phase):
    ''' Returns a score for the king danger for a side. '''
    king_danger = 0
    
    king_sq = list(board.pieces(chess.KING, side))[0]
    area_range_file_from = max(0, chess.square_file(king_sq)-2)
    area_range_file_to = min(7, chess.square_file(king_sq)+2)
    area_range_rank_from = max(0, chess.square_rank(king_sq)-3)
    area_range_rank_to = min(7, chess.square_rank(king_sq)+3)
    
    for file_i in range(area_range_file_from, area_range_file_to+1):
        for rank_i in range(area_range_rank_from, area_range_rank_to+1):
            square = chess.square(file_i, rank_i)
            squares_from_k = chess.square_distance(square, king_sq)
            for attacker_sq in board.attackers(not side, square):
                king_danger += (4 - squares_from_k)*danger_dic[board.piece_type_at(attacker_sq)]
            
            for defender_sq in board.attackers(side, square):
                king_danger -= (4 - squares_from_k)/1.5*prot_dic[board.piece_type_at(defender_sq)]
    
    # deal with open files in opening and midgame
    if phase != 'endgame':
        for file_i in range(max(0, chess.square_file(king_sq)-1), min(7, chess.square_file(king_sq)+1) + 1):
            open_ = is_open_file(board, file_i)
            if open_ == True:
                king_danger += 500
            elif side == chess.WHITE and open_ == +2:
                king_danger += 400
            elif side == chess.BLACK and open_ == -2:
                king_danger += 400
    
    # does the opposition have her queen?
    king_danger += len(board.pieces(chess.QUEEN, not side))*300
    
    return king_danger

def is_weird_move(board, phase, move_uci, king_dang):
    ''' Given a chess.Move object, and the phase of the game, return whether
        a move looks 'weird' or computer like. Mainly concerns rook and queen moves. '''
    move = chess.Move.from_uci(move_uci)
    # if the move is a rook move on the base rank, punish rook moves which
    # 'squash' each other
    
    square_from = move.from_square
    square_to = move.to_square
    side = board.color_at(square_from)
    if side is None:
        # not a valid move
        raise Exception('Not a valid move from square when calculating weirdness.')
    if board.piece_type_at(square_from) == chess.ROOK:
        if chess.square_rank(square_from) == 0 and side == chess.WHITE:
            if square_to == chess.E1 and square_from != chess.F1 and board.piece_type_at(chess.F1) == chess.ROOK and board.color_at(chess.F1) == side:
                return True
            elif square_to == chess.B1 and square_from != chess.A1 and board.piece_type_at(chess.A1) == chess.ROOK and board.color_at(chess.A1) == side:
                return True
        elif chess.square_rank(square_from) == 7 and side == chess.BLACK:
            if square_to == chess.E8 and square_from != chess.F8 and board.piece_type_at(chess.F8) == chess.ROOK and board.color_at(chess.F8) == side:
                return True
            elif square_to == chess.B8 and square_from != chess.A8 and board.piece_type_at(chess.A8) == chess.ROOK and board.color_at(chess.A8) == side:
                return True
        
        # if the move is a rook move to the 2nd or third rank and it's not the obvious move
        open_ = is_open_file(board, chess.square_file(square_to))
        if chess.square_rank(square_to) in [1,2] and side == chess.WHITE and phase != 'endgame' and open_ != True:
            return True
        elif chess.square_rank(square_to) in [5,6] and side == chess.BLACK and phase != 'endgame' and open_ != True:
            return True
        
        # if the move is a rook move to a completely closed file
        if is_locked_file(board, chess.square_file(square_to)) == True:
            return True
        
    # if the move is a gueen move onto the back rank in the opening or midgame
    elif board.piece_type_at(square_from) == chess.QUEEN and phase != 'endgame':
        if chess.square_rank(square_to) == 0 and side == chess.WHITE:
            return True
        elif chess.square_rank(square_to) == 7 and side == chess.BLACK:
            return True
    
    # if the move is a king move to a random square when king safety is good
    elif board.piece_type_at(square_from) == chess.KING and king_dang < 400:
        return True
    
    return False

def is_quiet_move(board, move):
    ''' Given a chess.Move object, check if is a quiet move or not i.e. a human
        would play quickly without thinking. '''
    # check the move does not capture anything
    if board.color_at(move.to_square) == (not board.turn):
        return False
    # check it does not attack anything
    prev_fen = board.fen()
    dummy_board = board.copy()
    dummy_board.push(move)
    fen = dummy_board.fen()
    if new_attacked(prev_fen, fen, (not board.turn))[0]:
        return False
    
    # next check that the move itself does not place of it's own pieces in en pris
    if new_attacked(prev_fen, fen, board.turn)[0]:
        return False
    
    return True

def is_capturing_move(board:chess.Board, move_uci:str):
    """ Given a move, determine whether the move captures a piece or not, regardless
        of whether it's favourable to do so.
        
        Returns bool
    """
    move = chess.Move.from_uci(move_uci)
    turn = board.color_at(move.from_square)
    if turn is None:
        raise Exception("There is not such move {} possibly made from board".format(move.uci()))
    
    if board.color_at(move.to_square) == (not turn):
        return True
    else:
        return False

def is_capturable(board:chess.Board, square:chess.Square):
    """ Returns whether a piece at a square is capturable or not. """
    piece_color = board.color_at(square)
    if piece_color is None:
        raise Exception("There is no piece on square {} on the board".format(square))
    return len(board.attackers(not piece_color, square)) > 0

def is_pinned_to_enpris(board:chess.Board, square:chess.Square):
    """ Checks whether a piece is pinned. To decide whether a piece is pinned
        or not, check whether removing it leaves a new piece en_pris if we remove it
        
        Returns a float, square. The float indicates the pinned value (the threatened levels of the pin)
        0 is equivalent to no pin. The square is the location of the square that the piece is pinned
        to, if any (None if no pin).
    """
    side = board.color_at(square)
    if side is None:
        return 0, None
    # In order for a square to be pinned, it must first be attacked by the pinning piece.
    # Furthermore the pinning piece must also attack the piece that our square 
    # is potentially pinned to.
    
    # First identify the pinning piece(s)
    # Only bishop, rook and queen can pin pieces
    attacker_sqs = board.attackers(not side, square)
    attacker_sqs = [sq for sq in attacker_sqs if board.piece_type_at(sq) in [chess.BISHOP, chess.QUEEN, chess.ROOK]]
    dummy_board = board.copy()
    # remove piece at square in dummy_board
    dummy_board.remove_piece_at(square)
    
    pinned_to_squares = []
    for atk_sq in attacker_sqs:
        before_attacks = board.attacks(atk_sq)
        after_attacks = dummy_board.attacks(atk_sq)
        difference_set = after_attacks - before_attacks # difference in attacking squares
        revealed_piece_sq = [sq for sq in difference_set if board.color_at(sq) == side]
        # maximum only one such piece
        if len(revealed_piece_sq) > 0:
            pinned_to_squares.append(revealed_piece_sq[0])
    
    # Now that we have identified the pinned-to pieces, only thing left is to see
    # whether they are en_pris or not
    if len(pinned_to_squares) == 0:
        return 0, None
    else:
        pinned_value = 0
        pinned_sq = None
        for sq in pinned_to_squares:
            _, threatened_levels = is_en_pris(dummy_board, sq)
            if threatened_levels > pinned_value:
                pinned_value = threatened_levels
                pinned_sq = sq
        return pinned_value, pinned_sq

def is_attacked_by_pinned(board:chess.Board, square: chess.Square, side: bool):
    """ Returns whether a square is attacked by a pinned piece from side. 
        
        Returns the number of pinned pieces that attack that square (int)
    """
    pinned_attackers = 0
    attacker_squares = board.attackers(side, square)
    for attack_sq in attacker_squares:
        # check if the attack_sq is pinned piece
        pinned_val, pinned_to_sq = is_pinned_to_enpris(board, attack_sq)
        if pinned_val > 0:
            # further check if we make the move, is the pinned to square still en pris?
            # this eliminates cases where say a pinned bishop may retreat to protect
            # an unprotected piece, making the piece no longer hanging
            dummy_board = board.copy()
            dummy_board.set_piece_at(square, chess.Piece(board.piece_type_at(attack_sq),side))
            dummy_board.remove_piece_at(attack_sq) 
            en_pris, _ = is_en_pris(dummy_board, pinned_to_sq)
            if en_pris == True:
                #print("Found pinned attacker at {}".format(chess.square_name(attack_sq)))
                pinned_attackers += 1
    return pinned_attackers

def is_takeback(prev_board: chess.Board, prev_move_uci: str, move_uci: str):
    """ Given a move and the previously played move, return True if move_uci is
        a takeback. Otherwise return False.
    """
    # check if opponent actually captured our piece in the previous board
    prev_move_obj = chess.Move.from_uci(prev_move_uci)
    move_obj = chess.Move.from_uci(move_uci)
    
    if prev_board.piece_at(prev_move_obj.to_square) is not None:
        return move_obj.to_square == prev_move_obj.to_square
    else:
        return False

def is_check_move(board:chess.Board, move_uci:str):
    """ Returns whether a move gives a check or not.
    
        Returns bool.
    """
    move_obj = chess.Move.from_uci(move_uci)
    side = board.color_at(move_obj.from_square)
    if side is None:
        raise Exception("Move {} is not a legal move in board {}. Cannot check for checks".format(move_uci, board.fen()))
    
    dummy_board = board.copy()
    dummy_board.turn = side
    if move_obj not in dummy_board.legal_moves:
        raise Exception("Move {} is not a legal move in board {}. Cannot check for checks".format(move_uci, board.fen()))
    else:
        dummy_board.push(move_obj)
        return dummy_board.is_check()

def is_newly_attacked(prev_board:chess.Board, curr_board:chess.Board, square: chess.Square):
    """ Given a previous board and current board, determine whether the piece at our current
        square has become more en_pris than before.
        
        Returns a float measuring how much more en_pris the piece has become
        (difference in threatened levels)
    """
    if prev_board.piece_at(square) is None or curr_board.piece_at(square) is None:
        raise Exception("Cannot calculated whether piece is newly attacked at square {} if it not present in both prev board and curr board.".format(chess.square_name(square)))
    before_levels = calculate_threatened_levels(square, prev_board)
    current_levels = calculate_threatened_levels(square, curr_board)
    return max(current_levels - before_levels, 0)
    
def is_offer_exchange(board:chess.Board, move_uci: str):
    """ Given a board and move_uci, return True if the move is offering an even
        exchange (knight/bishop exchanges count). Else return False
    """
    dummy_board = board.copy()
    move_obj = chess.Move.from_uci(move_uci)
    self_worth = PIECE_VALS[dummy_board.piece_type_at(move_obj.from_square)]
    to_square = move_obj.to_square
    dummy_board.push(move_obj)
    # first check newly moved piece is not en_pris
    if calculate_threatened_levels(to_square, dummy_board) < 0.6:
        # next check that the newly moved piece has attackers of the same piece value
        # where knight and bishop count the same
        attackers = dummy_board.attackers(dummy_board.turn, to_square)
        attacker_vals = [PIECE_VALS[dummy_board.piece_type_at(sq)] for sq in attackers]
        if len(attacker_vals) == 0: # no attackers anyway
            return False
        lowest = min(attacker_vals)
        if self_worth - lowest >  -0.1: # offering a knight for a bishop to take is not really an exchange
            return True
        else:
            return False
    else:
        return False

def check_best_takeback_exists(prev_board:chess.Board, last_move_uci:str, engine: chess.engine.SimpleEngine = None):
    """ Given a board and the last move played, check whether the current turn side
        has a takeback, and whether the takeback is (significantly) the best move. 
        
        Returns bool and the takeback move uci string. If the takeback move is not best
        then returns False, None
    """
    board = prev_board.copy()
    board.push_uci(last_move_uci)

    if board.outcome() is None:
        if engine is None:
            stockfish = chess.engine.SimpleEngine.popen_uci(PATH_TO_STOCKFISH)
            stockfish_analysis = stockfish.analyse(board, limit=chess.engine.Limit(time=0.01), multipv=2)
            stockfish.close()
        else:
            stockfish_analysis = engine.analyse(board, limit=chess.engine.Limit(time=0.01), multipv=2)
        
        if isinstance(stockfish_analysis, dict):
            stockfish_analysis = [stockfish_analysis]
            cp_diff = 2500
        elif len(stockfish_analysis) == 1:
            cp_diff = 2500
        else:
            cp_diff = stockfish_analysis[0]["score"].pov(board.turn).score(mate_score=2500) - stockfish_analysis[1]["score"].pov(board.turn).score(mate_score=2500)
        best_move_uci = stockfish_analysis[0]["pv"][0].uci()
        
        if is_takeback(prev_board, last_move_uci, best_move_uci):
            if cp_diff >= TAKEBACK_PREMOVE_MIN_CP:
                return True, best_move_uci
            else:
                return False, None  # takeback is best, but not by enough margin
    return False, None

def new_attacked(prev_fen, fen, color):
    ''' Determines whether with the last move the opposition has introduced a new threat, i.e.
        placed our piece in en pris when it wasn't previously. '''
    before_board = chess.Board(prev_fen)
    before_map = {}
    for sq in before_board.piece_map():
        if before_board.color_at(sq) == color:
            before_map[sq] = is_en_pris(before_board, sq)[0]
    
    new_threatened = {}
    after_board = chess.Board(fen)
    for sq in after_board.piece_map():
        if after_board.color_at(sq) == color:
            new_state = is_en_pris(after_board, sq)[0]
            try:
                if new_state == True and before_map[sq] == False:
                    new_threatened[p_dic[after_board.piece_type_at(sq)]] = sq
            except KeyError:
                # the previously en pris piece has moved away
                continue
    if len(new_threatened) > 0:
        # return the square with the highest piece threatened
        return True, new_threatened[sorted(new_threatened)[-1]]
    else:
        return False, None

def get_lucas_analytics(board, analysis=None):
    ''' Given a chess position, give the following stats about the position:
        Complexity: how complex the position is. from 0 to 100
        Win probability (of turn's side). from 0 to 100
        Efficient mobility: how easy it is to play without making mistakes. from 0 to 50
        Narrowness: how open the position is. from 0 to 50
        Piece activity (of turn's side). from 0 to 25'''
    
    mat_dic = {1:1, 2:3.1, 3:3.5, 4:5.5, 5:9.9, 6:3}
    #calculate constants
    xpie = len(board.piece_map()) # number of pieces alive on the board
    xpiec = sum([len(board.pieces(x, board.turn)) for x in range(1,7)]) # number of pieces alive of board turn colour
    xmov = board.legal_moves.count() # number of legal moves for turn player
    xpow = sum([len(board.pieces(x, board.turn))*mat_dic[x] for x in range(1,7)]) # sum of material on turn side
    xmat = xpow + sum([len(board.pieces(x, not board.turn))*mat_dic[x] for x in range(1,7)]) # sum of all material on board
    
    if analysis is None:
        stockfish = chess.engine.SimpleEngine.popen_uci(PATH_TO_STOCKFISH)
        analysis = stockfish.analyse(board, chess.engine.Limit(time=0.02), multipv=18)
        stockfish.close()
    
    evals = [entry['score'].pov(board.turn).score(mate_score=2500) for entry in analysis]
    xeval = max(evals) # evaluation of position (in centipawns)
    xgmo = len([x for x in evals if x + 100 >= xeval]) # number of good moves in position
    
    # complexity
    xcompl = xgmo * xmov * xpie * xmat / (400 * xpow)
    # win prob
    xmlr = (math.tanh(xeval/(2*xmat)) + 1) * 50
    # efficient mobility
    xemo = 100*(xgmo - 1)/xmov
    # narrowness
    xnar = 10 * (xpie**2) * xmat / (4 * (xgmo**0.5)* (xmov**0.5)* xpiec * xpow)
    # piece activity
    xact = 40 * (xgmo**0.5)* (xmov**0.5) * xpow / (xpie * xmat)
    
    
    #clipping
    xcompl = min(xcompl, 100)
    xemo = min(xemo, 50)
    xnar = min(xnar, 50)
    xact = min(xact, 25)
    return xcompl, xmlr, xemo, xnar, xact

def is_en_pris(board, square):
    ''' Takes in a chess.Board() instance and works out whether the attacked 
        piece is en pris. Also gives a score on how much the piece is en pris by,
        namely a higher score means a greater material loss/gain. 
        
        Returns bool, threatened levels
    '''
    threatened_levels = calculate_threatened_levels(square, board)
    if threatened_levels > 0:
        return True, threatened_levels
    else:
        return False, 0

def phase_of_game(board):
    ''' Takes in a chess.Board() instance and returns opening, midgame, endgame
        depending on what phase of the game the board position is. '''
    # count minor and major pieces on the board
    min_maj_pieces = 0
    for square in chess.SQUARES:
        if board.piece_type_at(square) is not None: # square is occupied
            if board.piece_type_at(square) != chess.PAWN and board.piece_type_at(square) != chess.KING:
                min_maj_pieces += 1
    if min_maj_pieces < 6:
        return 'endgame'
    elif min_maj_pieces < 11:
        return 'midgame'
    else:
        # see if back rank is sparse
        white_br = 0
        black_br = 0
        for square in chess.SquareSet(chess.BB_RANK_1):
            if board.color_at(square) == chess.WHITE:
                white_br += 1
        if white_br < 5:
            return 'midgame'
        
        for square in chess.SquareSet(chess.BB_RANK_8):
            if board.color_at(square) == chess.BLACK:
                black_br += 1
        if black_br < 5:
            return 'midgame'
        
        # otherwise, it is the opening
        return 'opening'

def min_maj_pieces(board):
    ''' Number of minor and major pieces on the board (everything that is not
        a pawn or a king). This is the statistic phase_of_game() cuts on, and
        the one phase_weights() ramps over. '''
    count = 0
    for square in chess.SQUARES:
        piece_type = board.piece_type_at(square)
        if piece_type is not None and piece_type != chess.PAWN and piece_type != chess.KING:
            count += 1
    return count


# Midgame/endgame cutoff used by phase_of_game(): min_maj_pieces < 6 is an
# endgame. The bridge ramp below is centred on the boundary itself, i.e. the
# midpoint between the last endgame count (5) and the first midgame one (6).
MID_END_CUTOFF = 6
_MID_END_BOUNDARY = MID_END_CUTOFF - 0.5


def phase_weights(board, bridge_width=None, hard_phase=None):
    ''' Soft phase membership, for MOVE-SCORER SELECTION ONLY.

        Returns a dict of {phase: weight} summing to 1, listing only phases
        with a non-zero weight. At bridge_width 0 this is one-hot and always
        agrees with phase_of_game(), so the caller falls back to the single
        scorer it uses today; above 0 the midgame/endgame boundary ramps into
        a mixture of the two models either side of it.

        hard_phase lets a caller that has already computed phase_of_game(board)
        pass it in, so the width-0 case is structurally the caller's own label
        rather than a recomputation that has to be argued equal to it.

        Only the midgame/endgame boundary is bridged. The opening/midgame one
        carries an extra back-rank predicate that a piece count cannot
        express, so it stays hard.

        NOT a replacement for phase_of_game(). That stays the hard label for
        pacing envelopes, mood, search breadth, the alteration net's own phase
        feature and training-data labelling -- see PHASE_BRIDGE_WIDTH in
        common/constants.py.
    '''
    if bridge_width is None:
        bridge_width = PHASE_BRIDGE_WIDTH
    if hard_phase is None:
        hard_phase = phase_of_game(board)

    if bridge_width <= 0 or hard_phase == "opening":
        return {hard_phase: 1.0}

    # Ramp only around the midgame/endgame boundary. An opening-side position
    # that phase_of_game() called "midgame" via the back-rank rule still has a
    # large piece count, so it lands at w_end == 0 and stays pure anyway.
    w_end = 0.5 + (_MID_END_BOUNDARY - min_maj_pieces(board)) / bridge_width
    w_end = float(min(max(w_end, 0.0), 1.0))

    if w_end >= 1.0:
        return {"endgame": 1.0}
    if w_end <= 0.0:
        return {"midgame": 1.0}
    return {"endgame": w_end, "midgame": 1.0 - w_end}


def is_under_mate_threat(board: chess.Board, side: bool, engine: chess.engine.SimpleEngine = None):
    ''' Given a board and a side, return True if the side is under mate threat, if the opposition had the turn. If the current board is not opposition turn, make it the opposition turn. '''
    # create stockfish instance
    if engine is None:
        engine = chess.engine.SimpleEngine.popen_uci(PATH_TO_STOCKFISH)
    
    dummy_board = board.copy()
    # We want to check if the opponent can force mate against 'side'
    # So we set the turn to the opponent (not side)
    dummy_board.turn = not side
    # create new board instance with switched turn (manually correcting side is not good enough)
    dummy_board = chess.Board(dummy_board.fen())
    # before passing the board to stockfish, first check if the dummy board is a legal position
    if board.is_check():
        return True
    # use engine to check if the side can be forced into checkmate
    if engine is None:
        stockfish = chess.engine.SimpleEngine.popen_uci(PATH_TO_STOCKFISH)
        # Analyze from the perspective of the side whose turn it is in dummy_board (not side)
        analysis = stockfish.analyse(dummy_board, chess.engine.Limit(time=0.01, depth=8), multipv=1)
        stockfish.close()
    else:
        analysis = engine.analyse(dummy_board, chess.engine.Limit(time=0.01, depth=8), multipv=1)
    
    if isinstance(analysis, dict):
        analysis = [analysis]
    if len(analysis) == 0:
        return False
    
    # We need to get the score from the perspective of the player whose turn it is
    # in the dummy board, which is the opponent of 'side'
    mate_score = analysis[0]['score'].pov(dummy_board.turn).mate()
    if mate_score is not None and mate_score > 0:
        # If opponent has a positive mate score, then 'side' is under mate threat
        return True
    else:
        return False
   

if __name__ == '__main__':    
    b = chess.Board('rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 1 2')
    # a = get_threatened_board(b, chess.WHITE)
    #print(is_attacked_by_pinned(b, chess.E7, chess.BLACK))
    print(is_under_mate_threat(b, chess.BLACK))



def opponent_can_promote(board: chess.Board):
    """ True if the side NOT to move has a pawn promotion available right
        now (i.e. were it their turn) -- the trigger for the
        promotion-stopping boost in the move-probability alteration. """
    null_board = board.copy()
    null_board.turn = not board.turn
    return any(mv.promotion is not None for mv in null_board.legal_moves)


def stops_opponent_promotion(board: chess.Board, move_uci: str):
    """ True if after our move_uci no opponent promotion survives: the pawn
        is captured, the promotion square is blocked, or every promoted
        piece is immediately winnable (threatened beyond its defence).
        Callers should gate on opponent_can_promote(board) first. """
    dummy_board = board.copy()
    dummy_board.push_uci(move_uci)
    for mv in dummy_board.legal_moves:
        if mv.promotion is None:
            continue
        after = dummy_board.copy()
        after.push(mv)
        if calculate_threatened_levels(mv.to_square, after) <= 0.6:
            # a promoted piece survives on this square
            return False
    return True


def is_passed_pawn(board: chess.Board, square: chess.Square) -> bool:
    """ True if the pawn on `square` is passed: no enemy pawn on its own
        file or an adjacent file sits level with or ahead of it (i.e. none
        can ever block or capture it as it advances). """
    piece = board.piece_at(square)
    if piece is None or piece.piece_type != chess.PAWN:
        return False
    color = piece.color
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    for f in (file - 1, file, file + 1):
        if f < 0 or f > 7:
            continue
        for r in range(8):
            if color == chess.WHITE:
                if r <= rank:
                    continue
            else:
                if r >= rank:
                    continue
            sq = chess.square(f, r)
            other = board.piece_at(sq)
            if other is not None and other.piece_type == chess.PAWN and other.color != color:
                return False
    return True


def opponent_advanced_passed_pawn_path_squares(board: chess.Board) -> set:
    """ Union of promotion-path squares (own file, from the pawn's next
        square up to and including the promotion square) for every passed
        pawn belonging to the side NOT to move that has reached at least
        the 6th rank (3rd rank for a black pawn) -- i.e. an advanced passer,
        not merely a passed one. A blockade/coverage target set for
        alter_move_prob_nn's advanced-passed-pawn boost: a monster passer
        two pushes from queening is a serious threat well before
        opponent_can_promote/stops_opponent_promotion above ever fire (those
        only trigger one push away). Empty set if the opponent has no such
        pawn. """
    opp_color = not board.turn
    path_squares = set()
    for pawn_square in board.pieces(chess.PAWN, opp_color):
        rank = chess.square_rank(pawn_square)
        if opp_color == chess.WHITE:
            if rank < 5:  # not yet reached the 6th rank
                continue
        else:
            if rank > 2:  # not yet reached the 3rd rank
                continue
        if not is_passed_pawn(board, pawn_square):
            continue
        file = chess.square_file(pawn_square)
        if opp_color == chess.WHITE:
            path_squares.update(chess.square(file, r) for r in range(rank + 1, 8))
        else:
            path_squares.update(chess.square(file, r) for r in range(rank - 1, -1, -1))
    return path_squares


def seen_position_keys(board: chess.Board) -> set:
    """ EPD keys of every position that has already occurred on `board`'s
        move stack (the current position included).

        Used by move_progress_score to spot a move that walks back into a
        position we have already been in. The stack is only as deep as the
        history the client hands the engine (8 fens, so ~7 plies), which
        catches the A-B-A shuffle that dominates aimless scramble play but
        not longer cycles -- which is about as far back as a human notices
        under a flag race anyway. """
    keys = {board.epd()}
    walker = board.copy()
    while walker.move_stack:
        walker.pop()
        keys.add(walker.epd())
    return keys


def move_progress_score(board: chess.Board, move: chess.Move, seen_keys: set = frozenset(),
                        own_last_move: chess.Move = None):
    """ How much progress `move` makes towards actually converting a won
        position. Returns (bonus, penalty), both non-negative: bonus for
        moves that advance the plan, penalty for moves that shuffle.

        They are returned separately because the caller applies them
        differently -- the penalty is unconditional (repeating is aimless
        whatever the move is worth) while the bonus is only offered to moves
        that still look best, so that "push the pawn" can't outrank a drop
        the player can actually see. Caller also decides whether we are
        winning enough for any of this to apply -- see PROGRESS_MIN_EVAL and
        the comment block beside it in common/constants.py for why this
        exists at all.

        Deliberately shallow: no search, only things a human sees at a
        glance under a flag race -- am I repeating, am I undoing my own last
        move, am I taking something, am I pushing a pawn.

        A king-march term ("step towards your passer's queening square, the
        enemy pawn you need to win, or the bare enemy king") was measured
        here and rejected: over 75 endgame scrambles it added 0.008 to the
        progress rate and turned 28 thrown won games into 33, because in
        exactly the positions where it was the only term that could fire --
        no pawns to push, nothing to take -- the flag-race eval cap flattens
        every candidate, so nothing was left to stop the king walking off
        while the rook dropped. Reinstating it needs the piece it abandons
        to be accounted for, not just the square it walks to. """
    penalty = 0.0
    score = 0.0
    after = board.copy(stack=False)
    after.push(move)

    # Shuffling penalties.
    if own_last_move is not None:
        if move.from_square == own_last_move.to_square and move.to_square == own_last_move.from_square:
            penalty += PROGRESS_UNDO_PENALTY
    if seen_keys and after.epd() in seen_keys:
        penalty += PROGRESS_REPEAT_PENALTY

    # Progress bonuses. A pawn capture earns both -- it is doubly progress.
    if board.is_capture(move):
        captured = board.piece_type_at(move.to_square)
        captured_value = PIECE_VALS[captured] if captured is not None else 1  # None: en passant
        score += PROGRESS_CAPTURE_BONUS * min(captured_value, 5) / 5

    side = board.turn
    piece_type = board.piece_type_at(move.from_square)
    if piece_type == chess.PAWN:
        score += PROGRESS_PAWN_PUSH_BONUS
        if move.promotion is not None:
            score += PROGRESS_PROMOTION_BONUS
        elif is_passed_pawn(board, move.from_square):
            score += PROGRESS_PASSED_PAWN_BONUS
        landing_rank = chess.square_rank(move.to_square)
        if side == chess.BLACK:
            landing_rank = 7 - landing_rank
        score += PROGRESS_PAWN_ADVANCE_COEFF * max(landing_rank - 3, 0)

    # A plan a human would abandon on sight isn't progress: pushing a pawn
    # that just hangs, or walking the king off while a piece drops, is how
    # following the plan turns into losing the game rather than winning it.
    # Only paid for when a bonus is actually on the table, which keeps the
    # exchange evaluations off the majority of candidates.
    if score > 0 and _hangs_material(after, side):
        score = 0.0

    return score, penalty


def _hangs_material(board: chess.Board, side: bool) -> bool:
    """ True if any of `side`'s non-king pieces would be lost in an exchange
        on the square it stands on. Cheap glance, not a search: the same
        exchange evaluation the takeback and premove checks use. """
    for piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        for square in board.pieces(piece_type, side):
            if calculate_threatened_levels(square, board) > 0:
                return True
    return False


def euclidean_square_distance(sq_a: int, sq_b: int) -> float:
    """2D Euclidean board distance (in square widths) matching screen mouse travel."""
    df = chess.square_file(sq_a) - chess.square_file(sq_b)
    dr = chess.square_rank(sq_a) - chess.square_rank(sq_b)
    return math.hypot(df, dr)


def resolve_own_last_move(board: chess.Board, input_info: dict = None,
                          last_move_uci: str = None) -> chess.Move:
    """Recover our own previous move (where our mouse cursor currently rests)
    when `board.turn` is our side.

    Guards against callers that accidentally passed the opponent's last move
    as `last_move_uci`: on `board` (our turn), `board.move_stack[-1]` is the
    opponent's reply and `board.move_stack[-2]` is our own last move.
    """
    if last_move_uci:
        try:
            cand = chess.Move.from_uci(last_move_uci)
            if len(board.move_stack) >= 2 and cand == board.move_stack[-1] and cand != board.move_stack[-2]:
                return board.move_stack[-2]
            return cand
        except ValueError:
            pass
    if len(board.move_stack) >= 2:
        return board.move_stack[-2]
    if input_info:
        last_moves = input_info.get("last_moves") or []
        if len(last_moves) >= 2:
            try:
                return chess.Move.from_uci(last_moves[-2])
            except ValueError:
                return None
    return None


def _side_non_king_material(board: chess.Board, side: bool) -> tuple[float, float, int]:
    """Return (total_non_king_mat, piece_only_mat, non_king_count) for `side`."""
    total = 0.0
    piece_only = 0.0
    count = 0
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        n = len(board.pieces(pt, side))
        if n:
            val = PIECE_VALS[pt] * n
            total += val
            if pt != chess.PAWN:
                piece_only += val
            count += n
    return total, piece_only, count


def _passer_path_squares(sq: int, side: bool) -> list[int]:
    """Squares strictly ahead of pawn `sq` along its file up to promotion."""
    f = chess.square_file(sq)
    r = chess.square_rank(sq)
    if side == chess.WHITE:
        return [chess.square(f, rr) for rr in range(r + 1, 8)]
    return [chess.square(f, rr) for rr in range(r - 1, -1, -1)]


def designated_lead_passer(board: chess.Board, side: bool = None,
                           cursor_sq: int = None) -> int:
    """Choose ONE primary passed pawn for `side` to commit to under low time.

    Prioritises advancement rank, clear promotion path (fewer blockers ahead,
    outside enemy king's square), and mouse-cursor proximity so consecutive
    pushes stay locked onto the same passed pawn instead of alternating flanks.
    Returns square index or None if `side` has no passed pawn.
    """
    if side is None:
        side = board.turn
    opp_king = board.king(not side)
    best_sq = None
    best_key = -1e9
    for sq in board.pieces(chess.PAWN, side):
        if not is_passed_pawn(board, sq):
            continue
        adv_rank = chess.square_rank(sq) if side == chess.WHITE else (7 - chess.square_rank(sq))
        path = _passer_path_squares(sq, side)
        blockers = sum(1 for psq in path if board.piece_at(psq) is not None)
        promo_sq = path[-1] if path else sq
        steps_to_queen = max(1, 7 - adv_rank)
        unstoppable = (
            blockers == 0
            and opp_king is not None
            and chess.square_distance(opp_king, promo_sq) > steps_to_queen + (0 if board.turn == side else 1)
        )
        score = adv_rank * 10.0 - blockers * 2.5 + (2.0 if unstoppable else 0.0)
        if cursor_sq is not None:
            score -= 0.40 * euclidean_square_distance(cursor_sq, sq)
        if score > best_key:
            best_key = score
            best_sq = sq
    return best_sq


def mouse_streak_score(board: chess.Board, move: chess.Move,
                       own_last_move: chess.Move, own_time: float) -> tuple[float, float, float]:
    """Mouse-travel cost and consecutive same-piece streak incentive in appeal units.

    Returns `(dist_cost, streak_bonus, undo_penalty)` (all >= 0.0):
    - `dist_cost`: 2D Euclidean cursor->piece + piece->target cost, ramping up
      steeply as `own_time` drops toward 1s.
    - `streak_bonus`: positive appeal bonus when continuing to move the exact
      piece currently under the cursor (`move.from_square == own_last_move.to_square`)
      to a safe non-undo square.
    - `undo_penalty`: penalty for non-capturing immediate 2-square A-B-A oscillation.
    """
    move_span = euclidean_square_distance(move.from_square, move.to_square)
    if own_last_move is None:
        return MOUSE_TO_DIST_WEIGHT * move_span, 0.0, 0.0

    eff_t = max(1.0, float(own_time))
    urgency = min(1.0, max(0.0, (SCRAMBLE_MOUSE_MAX_TIME - eff_t) / max(SCRAMBLE_MOUSE_MAX_TIME - 1.0, 1.0)))
    cursor_sq = own_last_move.to_square
    from_dist = euclidean_square_distance(cursor_sq, move.from_square)
    from_weight = MOUSE_FROM_DIST_BASE_WEIGHT + MOUSE_FROM_DIST_URGENCY_BOOST * urgency
    dist_cost = from_weight * from_dist + MOUSE_TO_DIST_WEIGHT * move_span

    streak_bonus = 0.0
    undo_penalty = 0.0
    if move.from_square == cursor_sq:
        is_non_capture_undo = (
            move.to_square == own_last_move.from_square
            and not board.is_capture(move)
        )
        if is_non_capture_undo:
            undo_penalty = SCRAMBLE_UNDO_APPEAL_PENALTY * (0.60 + 0.40 * urgency)
        elif eff_t <= SCRAMBLE_MOUSE_MAX_TIME:
            after = board.copy(stack=False)
            after.push(move)
            moved_val = PIECE_VALS.get(board.piece_type_at(move.from_square), 1)
            cap_pt = board.piece_type_at(move.to_square)
            cap_val = PIECE_VALS.get(cap_pt, 1 if board.is_en_passant(move) else 0)
            # Only reward continuing a same-piece streak onto squares that do
            # not hang the moved piece for a net loss.
            if calculate_threatened_levels(move.to_square, after) - cap_val <= 0.6 and moved_val > 0:
                streak_bonus = SAME_PIECE_STREAK_APPEAL * (0.45 + 0.55 * urgency)

    return dist_cost, streak_bonus, undo_penalty


def practical_bait_move_info(board: chess.Board, move: chess.Move) -> tuple[bool, dict]:
    """Detect a low-time practical "bait"/gamble move.

    The pattern: a quiet non-capture move that leaves the moved piece
    capturable for a net material gain (``moved_threat > 0``) while creating a
    new immediate threat against an opponent piece (``created_opp_hang > 0``).
    If the opponent's hurried reply misses the refutation, the moved piece can
    take the newly-hanging material next turn.  The objective eval cost is
    bounded by the caller; this helper only checks the board pattern.
    """
    try:
        if board.is_capture(move) or board.gives_check(move):
            return False, {}
    except Exception:
        return False, {}
    after = board.copy(stack=False)
    try:
        after.push(move)
    except Exception:
        return False, {}
    if after.piece_at(move.to_square) is None:
        return False, {}
    moved_threat = calculate_threatened_levels(move.to_square, after)
    if not moved_threat or moved_threat <= 0:
        return False, {}
    opp_color = not board.turn
    before_threat = sum(get_threatened_board(board, opp_color))
    after_threat = sum(get_threatened_board(after, opp_color))
    created = float(after_threat) - float(before_threat)
    if created <= 0.0:
        return False, {}
    return True, {"moved_threat": float(moved_threat), "created_opp_hang": created}


def focused_win_conversion_score(
    board: chess.Board,
    move: chess.Move,
    *,
    own_time: float,
    best_eval: float,
    mate_in: int = None,
    cursor_sq: int = None,
) -> tuple[float, float]:
    """Focused low-time winning conversion plan in appeal units `(bonus, penalty)`.

    Addresses time-scramble aimlessness when decisively ahead:
    1) Never stalemate / throw into insufficient material; close forced mates.
    2) Simplify by trading/capturing opponent non-pawn pieces when up >= 3 pts
       (even when opponent still has >4 pieces or less time, where sacrificial
       flag-insurance liquidation is inactive).
    3) Commit to ONE `designated_lead_passer` (pushing/promoting it or clearing
       its promotion path) while suppressing random unpassed flank pawn pushes.
    4) Safely march the king or tighten the mating box against a bare enemy king
       (strictly guarded by `not _hangs_material`).
    """
    if own_time is None or own_time > WIN_SCRAMBLE_MAX_TIME or best_eval < WIN_PLAN_MIN_EVAL:
        return 0.0, 0.0

    side = board.turn
    after = board.copy(stack=False)
    after.push(move)

    if after.is_checkmate():
        return 10.0, 0.0
    if after.is_stalemate() or after.is_insufficient_material():
        return 0.0, 8.0

    bonus = 0.0
    penalty = 0.0

    # 1. Forced mate closing progression (M1 > M2 > ... > non-mate).
    if mate_in is not None and 0 < mate_in <= 12:
        bonus += max(1.8, 7.2 - 0.45 * mate_in)

    our_mat, our_piece_mat, _ = _side_non_king_material(board, side)
    opp_mat, opp_piece_mat, opp_non_king_count = _side_non_king_material(board, not side)
    mat_lead = our_mat - opp_mat

    piece_type = board.piece_type_at(move.from_square)
    lead_passer = designated_lead_passer(board, side, cursor_sq=cursor_sq)

    # Check whether the designated lead passer currently has a safe legal push.
    lead_passer_pushable = False
    lead_path = set()
    if lead_passer is not None:
        lead_path = set(_passer_path_squares(lead_passer, side))
        for lm in board.legal_moves:
            if lm.from_square == lead_passer:
                b_lp = board.copy(stack=False)
                b_lp.push(lm)
                if calculate_threatened_levels(lm.to_square, b_lp) <= 0:
                    lead_passer_pushable = True
                    break

    # 2. Piece-elimination / clean simplification trades when up >= 3 points.
    if mat_lead >= 3.0 and board.is_capture(move):
        captured_pt = board.piece_type_at(move.to_square)
        if captured_pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            cap_val = PIECE_VALS[captured_pt]
            att_val = PIECE_VALS.get(piece_type, 1)
            # Reward free piece captures AND equal/favourable piece swaps (QxQ, RxR, BxN).
            if att_val <= cap_val or calculate_threatened_levels(move.to_square, after) <= 0:
                bonus += WIN_SIMPLIFY_TRADE_APPEAL * (0.50 + 0.50 * min(cap_val, 9.0) / 9.0)

    # 3. Single lead-passer commitment & suppression of random flank pawn pushes.
    if piece_type == chess.PAWN:
        if move.promotion == chess.QUEEN:
            if calculate_threatened_levels(move.to_square, after) <= 0:
                bonus += LEAD_PASSER_PUSH_APPEAL + 3.0
        elif lead_passer is not None and move.from_square == lead_passer:
            if calculate_threatened_levels(move.to_square, after) <= 0:
                landing_rank = chess.square_rank(move.to_square)
                if side == chess.BLACK:
                    landing_rank = 7 - landing_rank
                bonus += LEAD_PASSER_PUSH_APPEAL + LEAD_PASSER_RANK_APPEAL * max(0, landing_rank - 3)
        elif not board.is_capture(move) and move.promotion is None:
            if lead_passer is not None:
                if is_passed_pawn(board, move.from_square):
                    if lead_passer_pushable:
                        penalty += SECONDARY_PASSER_SUPPRESS_APPEAL
                else:
                    penalty += AIMLESS_PAWN_PUSH_PENALTY_APPEAL
            elif mat_lead >= 5.0 and our_piece_mat >= 5.0 and not is_passed_pawn(board, move.from_square):
                # Already up a full Rook/Queen with no passer needed: don't waste
                # precious scramble seconds pushing random unpassed pawns.
                penalty += AIMLESS_PAWN_PUSH_PENALTY_APPEAL
    elif lead_passer is not None and lead_path:
        # Non-pawn move that clears our own blocker off the lead passer's path
        # or captures an enemy blocker standing in front of the lead passer.
        vacates_path = (move.from_square in lead_path and move.to_square not in lead_path)
        clears_enemy_blocker = (board.is_capture(move) and move.to_square in lead_path)
        if (vacates_path or clears_enemy_blocker) and not _hangs_material(after, side):
            bonus += LEAD_PASSER_CLEAR_PATH_APPEAL

    # 4. Bare-king mating box & safe endgame king march.
    has_heavy = bool(board.pieces(chess.QUEEN, side) or board.pieces(chess.ROOK, side))
    opp_king = board.king(not side)
    if opp_non_king_count == 0 and has_heavy and opp_king is not None:
        if not _hangs_material(after, side):
            opp_replies = after.legal_moves.count()
            if opp_replies > 0:
                bonus += BARE_KING_BOX_APPEAL * max(0.0, 6.0 - opp_replies) / 5.0
            if piece_type == chess.KING and chess.square_distance(move.from_square, opp_king) > 2:
                if euclidean_square_distance(move.to_square, opp_king) < euclidean_square_distance(move.from_square, opp_king) - 0.1:
                    bonus += 0.8
    elif (
        piece_type == chess.KING
        and not board.pieces(chess.QUEEN, not side)
        and phase_of_game(board) == "endgame"
        and mat_lead >= 2.0
        and not _hangs_material(after, side)
    ):
        target_sq = None
        if lead_passer is not None:
            lp_path = _passer_path_squares(lead_passer, side)
            target_sq = lp_path[0] if lp_path else lead_passer
        elif board.pieces(chess.PAWN, not side):
            target_sq = min(
                board.pieces(chess.PAWN, not side),
                key=lambda psq: euclidean_square_distance(move.from_square, psq),
            )
        elif opp_king is not None and chess.square_distance(move.from_square, opp_king) > 2:
            target_sq = opp_king
        if target_sq is not None:
            if euclidean_square_distance(move.to_square, target_sq) < euclidean_square_distance(move.from_square, target_sq) - 0.1:
                bonus += ENDGAME_SAFE_KING_MARCH_APPEAL

    # Safety glance: never award a positive plan bonus to a move that leaves our
    # material hanging en pris (unless it was an intentional equal piece trade
    # already vetted above where another piece didn't become newly hung).
    if bonus > 0.0 and mate_in is None and _hangs_material(after, side):
        # Allow equal/winning piece trades where only the trading square itself
        # has a pending recapture of no greater value.
        if not (
            board.is_capture(move)
            and PIECE_VALS.get(piece_type, 1) <= PIECE_VALS.get(board.piece_type_at(move.to_square), 0)
        ):
            bonus = 0.0

    return bonus, penalty


def evaluate_fork(board: chess.Board, move: chess.Move, min_gain: float = FORK_MIN_GAIN):
    """ Material `move` wins by forking, plus the geometry behind it.

        Returns (value, fork_square, target_squares). value is 0.0 (and the
        rest None/()) when `move` is not a real fork. board.turn must be the
        side making the move. Piece-agnostic -- knight, queen, pawn and
        bishop forks all qualify -- but deliberately blind to discovered
        double attacks, where the second attacker is not the piece that
        moved.

        Ordered cheapest-test-first: the two-target popcount rejects the vast
        majority of moves on bitboards alone, before any exchange evaluation
        runs.
    """
    board.push(move)
    try:
        them = board.turn                      # the side being forked
        to_sq = move.to_square
        attacked = int(board.attacks(to_sq)) & board.occupied_co[them]
        if chess.popcount(attacked) < 2:
            return 0.0, None, ()

        # The forking piece has to survive where it lands, or there is no
        # fork -- and in the check case this is also what stops us counting
        # forks the opponent answers simply by capturing the checker.
        # Two separate tests are needed because calculate_threatened_levels
        # returns 0 both for "not attacked at all" and for "captured in an
        # even trade":
        #   (1) it isn't outright winnable on that square, and
        if calculate_threatened_levels(to_sq, board) > 0:
            return 0.0, None, ()
        #   (2) no defender worth no more than it can take it. An even trade
        #       is not a fork either -- they just swap the forker off and the
        #       double attack evaporates.
        forker_val = PIECE_VALS[board.piece_type_at(to_sq)]
        for attacker_sq in board.attackers(them, to_sq):
            if PIECE_VALS[board.piece_type_at(attacker_sq)] <= forker_val and \
                    chess.Move(attacker_sq, to_sq) in board.legal_moves:
                return 0.0, None, ()

        check = board.is_check()
        gains, targets = [], []
        for sq in chess.scan_forward(attacked):
            if board.piece_type_at(sq) == chess.KING:
                targets.append(sq)
                continue
            gain = calculate_threatened_levels(sq, board)
            if gain > 0:
                gains.append(gain)
                targets.append(sq)
        if not gains:
            return 0.0, None, ()
        gains.sort(reverse=True)
        if check:
            # they must answer the check, so they get no free tempo with
            # which to save the other target
            net = gains[0]
        else:
            if len(gains) < 2:
                return 0.0, None, ()
            # they rescue the most valuable one; we collect the next
            net = gains[1]
        if net < min_gain:
            return 0.0, None, ()
        return net, to_sq, tuple(targets)
    finally:
        board.pop()


def is_move_fork(board: chess.Board, move: chess.Move, min_gain: float = FORK_MIN_GAIN) -> bool:
    """ True if `move` forks: see evaluate_fork for the full definition. """
    return evaluate_fork(board, move, min_gain)[0] > 0


def opponent_fork_threat(board: chess.Board, min_gain: float = FORK_MIN_GAIN):
    """ The best fork available to the side NOT to move, as if it were their
        turn -- the gate for the fork-defence boost in the move-probability
        alteration, mirroring opponent_can_promote's role for
        stops_opponent_promotion.

        Returns None when they have no fork worth min_gain, otherwise a dict
        of the geometry defends_against_fork needs.
    """
    null_board = board.copy()
    null_board.turn = not board.turn
    null_board.clear_stack()
    best = None
    for mv in null_board.legal_moves:
        value, fork_sq, targets = evaluate_fork(null_board, mv, min_gain)
        if best is None or value > best["value"]:
            if value > 0:
                best = {"value": value,
                        "move": mv,
                        "square": fork_sq,
                        "targets": targets,
                        "forker_value": PIECE_VALS[null_board.piece_type_at(mv.from_square)]}
    return best


def defends_against_fork(board: chess.Board, move_uci: str, threat: dict,
                         min_gain: float = FORK_MIN_GAIN) -> bool:
    """ True if our move_uci answers `threat` (from opponent_fork_threat) the
        way a human spots it over the board: get the forked piece out of the
        double attack, or cover the square the fork lands on.

        Two stages. First a *shape* gate -- is this even one of the two
        defences being modelled? Deliberately narrow: blocking the forker's
        route, capturing the forker, defending the second target and
        counter-threats all genuinely stop forks and are all missed here, so
        the bot stays capable of walking into a fork it could have parried by
        a less obvious route, which is what a human does.

        Then the verdict, which is one question and not three: after our
        move, is the opponent's fork still a fork? That is exactly what
        evaluate_fork answers, so ask it rather than re-deriving the geometry
        with a separate set of tests. The hand-rolled tests this replaced got
        two whole classes of defence wrong:

        - A king could never *cover* the fork square, because the test was
          `PIECE_VALS[defender] <= forker_value` and PIECE_VALS[KING] is
          1000. That comparison is a proxy for "the exchange on the fork
          square is not losing for us", which is the one case a king always
          wins: evaluate_fork has already established the forker lands
          undefended, so a king covering it simply takes it.
        - The escape test counted how many of our pieces the forker still
          attacked afterwards and called it a fork if two remained. That is
          blind to whether the fork still *works*: it ignores that the check
          is gone once the king steps aside (which is what denied us the
          tempo to save the second target in the first place), and it counts
          incidental pieces that happen to sit in the forker's radius. Both
          misfire together whenever a king is forked alongside two other
          pieces -- e.g. r1bk3r/ppp2p2/5npb/2n1N3/2P1P3/2N5/PP3PP1/R3KB1R b,
          where Nxf7+ forks Kd8, Rh8 and Bh6, and neither Ke7 nor Ke8 was
          recognised as a defence even though both leave the knight hanging
          to the king.

        Callers should gate on opponent_fork_threat(board) first.
    """
    fork_sq = threat["square"]
    move = chess.Move.from_uci(move_uci)

    after = board.copy()
    after.push(move)

    # Shape gate. "Cover it" means a defender of the fork square that was not
    # there before -- a pre-existing one cannot be the point of this move, and
    # by evaluate_fork's own survival test could not have been taking the
    # forker profitably anyway.
    stands_on_it = move.to_square == fork_sq
    covers_it = bool(chess.SquareSet(after.attackers(board.turn, fork_sq)) -
                     chess.SquareSet(board.attackers(board.turn, fork_sq)))
    moves_a_target = move.from_square in threat["targets"]
    if not (stands_on_it or covers_it or moves_a_target):
        return False

    fork_move = threat["move"]
    if fork_move not in after.legal_moves:
        # We took the forker, blocked its route, or pinned it out of the move.
        return True

    return evaluate_fork(after, fork_move, min_gain)[0] <= 0


# ===========================================================================
# Contingent Reaction-Floor Classifiers (pure python-chess + static SEE)
# ===========================================================================

@dataclass(frozen=True)
class ReactionAssessment:
    """Classification of whether our move was contingent on the opponent's last
    move and whether that opponent move was predictable enough to pre-cock."""
    is_contingent: bool
    newly_legal: bool
    opp_predictable: bool
    reason: str

    @property
    def requires_reaction_floor(self) -> bool:
        return self.is_contingent and not self.opp_predictable


def _infer_single_ply_move(
    prev_board: chess.Board,
    curr_board: chess.Board,
    move_hint_uci: Optional[str] = None,
) -> Optional[chess.Move]:
    """Return the legal move on ``prev_board`` that leads to ``curr_board``'s
    piece placement, or ``None`` if the boards are not 1 ply apart."""
    if prev_board.turn == curr_board.turn:
        return None
    target_placement = curr_board.board_fen()
    if move_hint_uci:
        try:
            hinted = chess.Move.from_uci(move_hint_uci)
            if hinted in prev_board.legal_moves:
                probe = prev_board.copy()
                probe.push(hinted)
                if probe.board_fen() == target_placement:
                    return hinted
        except ValueError:
            pass
    for cand in prev_board.legal_moves:
        probe = prev_board.copy()
        probe.push(cand)
        if probe.board_fen() == target_placement:
            return cand
    return None


def _unconditional_board(prev_board: chess.Board, our_side: bool) -> chess.Board:
    """Copy of ``prev_board`` (before opponent's move) with turn flipped to us
    and en-passant cleared so we can test whether our move already existed."""
    uncond = prev_board.copy()
    uncond.turn = our_side
    uncond.ep_square = None
    return uncond


def was_move_pre_legal_before_opp(
    prev_board: Optional[chess.Board],
    curr_board: chess.Board,
    move_or_uci,
    opp_move_uci: Optional[str] = None,
) -> bool:
    """True if ``move_or_uci`` could already have been played as the same legal
    non-check-evasion action before the opponent's last move landed.

    Used to prevent `<10s` blind stale-ponder fires from playing moves that only
    just became legal (or turned into captures on a newly occupied square)
    because of an unexpected opponent move.
    """
    if prev_board is None or prev_board.turn == curr_board.turn:
        return False
    if curr_board.is_check():
        return False
    move_obj = (
        move_or_uci
        if isinstance(move_or_uci, chess.Move)
        else chess.Move.from_uci(move_or_uci)
    )
    if move_obj not in curr_board.legal_moves:
        return False
    opp_move = _infer_single_ply_move(prev_board, curr_board, opp_move_uci)
    if opp_move is None:
        return False
    if move_obj.to_square == opp_move.to_square:
        return False
    uncond = _unconditional_board(prev_board, curr_board.turn)
    if uncond.piece_type_at(move_obj.to_square) == chess.KING:
        return False
    return move_obj in uncond.legal_moves


def _move_net_see_loss(board: chess.Board, move_obj: chess.Move) -> float:
    """Static exchange loss on ``move_obj.to_square`` immediately after pushing
    ``move_obj`` onto ``board`` (positive means ``move_obj`` hangs material)."""
    victim = board.piece_type_at(move_obj.to_square)
    if victim is not None:
        gain = float(PIECE_VALS.get(victim, 0))
    elif board.is_en_passant(move_obj):
        gain = 1.0
    else:
        gain = 0.0
    after = board.copy()
    after.push(move_obj)
    return float(calculate_threatened_levels(move_obj.to_square, after)) - gain


def is_opponent_move_predictable(
    prev_board: chess.Board,
    curr_board: chess.Board,
    move_obj: chess.Move,
    opp_move: chess.Move,
    our_prev_move: Optional[chess.Move] = None,
    prev_prev_board: Optional[chess.Board] = None,
    is_primary_ponder: bool = False,
) -> tuple[bool, str]:
    """Return ``(True, reason)`` when ``opp_move`` was predictable enough that a
    strong human could realistically have ``move_obj`` pre-cocked:

      1. Forced / near-forced legal move count (`<= 2` legal moves on `prev_board`).
      2. Forced check evasion (`prev_board.is_check()` with `<= 2` non-hanging
         legal evasions, and `opp_move` is one of them).
      3. Obvious opponent recapture: our previous move captured on square `X`,
         and `opp_move` is the unique non-losing recapture on `X` (or one of the
         sensible recaptures on `X` when our reply immediately recaptures on `X`).
      4. Primary (#1) pre-pondered branch for either a check evasion or an
         anticipated capture-recapture trade on the same square.
    """
    legal_opp_moves = list(prev_board.legal_moves)
    if len(legal_opp_moves) <= 2:
        return True, "predictable:forced_legal_count"

    if prev_board.is_check():
        if is_primary_ponder:
            return True, "predictable:primary_ponder_check_evasion"
        if len(legal_opp_moves) <= 8:
            sensible_evasions = [
                ev for ev in legal_opp_moves if _move_net_see_loss(prev_board, ev) <= 0.6
            ]
            if len(sensible_evasions) <= 2 and (
                not sensible_evasions or opp_move in sensible_evasions
            ):
                return True, "predictable:forced_check_evasion"

    if prev_board.is_capture(opp_move):
        target_sq = opp_move.to_square
        victim_type = prev_board.piece_type_at(target_sq)
        attacker_type = prev_board.piece_type_at(opp_move.from_square)
        if victim_type is not None and attacker_type is not None:
            victim_val = float(PIECE_VALS.get(victim_type, 0))
            attacker_val = float(PIECE_VALS.get(attacker_type, 0))
            opp_capture_sound = (
                (victim_val - attacker_val) >= -0.6
                and _move_net_see_loss(prev_board, opp_move) <= 0.6
            )
            if opp_capture_sound:
                # Primary (#1) anticipated trade where our prepared reply
                # recaptures on that exact contested square.
                if is_primary_ponder and move_obj.to_square == target_sq:
                    return True, "predictable:primary_ponder_recapture"

                # Obvious takeback after *our* capture on target_sq on the prior ply.
                our_captured_here = False
                if our_prev_move is not None and our_prev_move.to_square == target_sq:
                    if prev_prev_board is not None and prev_prev_board.turn == curr_board.turn:
                        our_captured_here = prev_prev_board.is_capture(our_prev_move)
                    else:
                        our_captured_here = True

                if our_captured_here:
                    sensible_recaptures = []
                    for cand in legal_opp_moves:
                        if cand.to_square != target_sq or not prev_board.is_capture(cand):
                            continue
                        c_att = prev_board.piece_type_at(cand.from_square)
                        c_att_val = float(PIECE_VALS.get(c_att, 0)) if c_att is not None else 0.0
                        if (victim_val - c_att_val) >= -0.6 and _move_net_see_loss(prev_board, cand) <= 0.6:
                            sensible_recaptures.append(cand)
                    if len(sensible_recaptures) == 1 and opp_move == sensible_recaptures[0]:
                        return True, "predictable:obvious_recapture"
                    if len(sensible_recaptures) >= 2 and move_obj.to_square == target_sq:
                        return True, "predictable:obvious_recapture_chain"

    return False, ""


def assess_move_contingency(
    curr_board: chess.Board,
    move_uci: str,
    prev_board: Optional[chess.Board] = None,
    prev_prev_board: Optional[chess.Board] = None,
    last_moves: Optional[list[str]] = None,
    is_primary_ponder: bool = False,
) -> ReactionAssessment:
    """Classify whether ``move_uci`` on ``curr_board`` depends on the opponent's
    last move and whether that opponent move was super predictable.

    Pure ``python-chess`` + static SEE (<0.5ms, zero Stockfish/RNG calls).
    """
    if prev_board is None or prev_board.turn == curr_board.turn:
        return ReactionAssessment(False, False, False, "no_prev_board")

    try:
        move_obj = chess.Move.from_uci(move_uci)
    except ValueError:
        return ReactionAssessment(False, False, False, "invalid_move")
    if move_obj not in curr_board.legal_moves:
        return ReactionAssessment(False, False, False, "illegal_move")

    opp_hint = last_moves[-1] if last_moves else None
    opp_move = _infer_single_ply_move(prev_board, curr_board, opp_hint)
    if opp_move is None:
        return ReactionAssessment(False, False, False, "unlinked_prev_board")

    our_prev_move: Optional[chess.Move] = None
    our_hint = last_moves[-2] if (last_moves and len(last_moves) >= 2) else None
    if prev_prev_board is not None and prev_prev_board.turn == curr_board.turn:
        our_prev_move = _infer_single_ply_move(prev_prev_board, prev_board, our_hint)
    elif our_hint:
        try:
            our_prev_move = chess.Move.from_uci(our_hint)
        except ValueError:
            our_prev_move = None

    our_side = curr_board.turn
    opp_side = not our_side
    uncond = _unconditional_board(prev_board, our_side)

    is_contingent = False
    newly_legal = False
    cont_reason = "non_contingent"

    # 1. Newly legal / check evasion / capture of the piece that just moved.
    if curr_board.is_check():
        is_contingent = True
        newly_legal = True
        cont_reason = "contingent:in_check"
    elif move_obj.to_square == opp_move.to_square:
        is_contingent = True
        newly_legal = True
        cont_reason = "contingent:captures_arrived_piece"
    elif (
        uncond.piece_type_at(move_obj.to_square) == chess.KING
        or move_obj not in uncond.legal_moves
    ):
        is_contingent = True
        newly_legal = True
        cont_reason = "contingent:newly_legal"
    else:
        # 2. Move was already legal before opp_move: check if opp_move made an
        # otherwise-blundering destination newly safe / profitable.
        loss_now = _move_net_see_loss(curr_board, move_obj)
        loss_before = _move_net_see_loss(uncond, move_obj)
        if loss_before > 0.9 and loss_now <= 0.6 and (loss_before - max(loss_now, 0.0)) > 0.6:
            is_contingent = True
            newly_legal = False
            cont_reason = "contingent:newly_safe_target"
        elif loss_now <= 0.6:
            # 3. Reactive rescue / defence of one of our pieces (minor or higher)
            # that opp_move newly put en pris.
            curr_after = curr_board.copy()
            curr_after.push(move_obj)
            prev_was_check = prev_board.is_check()
            for sq in chess.SquareSet(curr_board.occupied_co[our_side]):
                pt = curr_board.piece_type_at(sq)
                if pt is None or pt in (chess.PAWN, chess.KING):
                    continue
                if float(PIECE_VALS.get(pt, 0)) < 3.0:
                    continue
                if not curr_board.is_attacked_by(opp_side, sq):
                    continue
                if prev_was_check:
                    # Avoid intermediate-check artifacts where opp couldn't
                    # capture sq on prev_board solely because opp was in check.
                    new_attackers = bool(
                        chess.SquareSet(curr_board.attackers(opp_side, sq))
                        - chess.SquareSet(prev_board.attackers(opp_side, sq))
                    )
                    captured_defender = (
                        prev_board.is_capture(opp_move)
                        and sq in prev_board.attacks(opp_move.to_square)
                    )
                    if not (
                        sq in curr_board.attacks(opp_move.to_square)
                        or new_attackers
                        or captured_defender
                    ):
                        continue
                threat_now = float(calculate_threatened_levels(sq, curr_board))
                if threat_now < 1.5:
                    continue
                threat_before = (
                    0.0 if prev_was_check else float(calculate_threatened_levels(sq, prev_board))
                )
                if threat_now - threat_before <= 0.9:
                    continue

                if sq == move_obj.from_square:
                    is_contingent = True
                    newly_legal = False
                    cont_reason = "contingent:reactive_escape"
                    break

                # Non-moving piece at `sq`: verify `move_obj` geometrically
                # interacts with the attack/defence of `sq` (so an unrelated
                # counter-check elsewhere doesn't look like a defence of `sq`).
                took_attacker = move_obj.to_square in curr_board.attackers(opp_side, sq)
                blocked_ray = len(curr_after.attackers(opp_side, sq)) < len(
                    curr_board.attackers(opp_side, sq)
                )
                added_defender = bool(
                    chess.SquareSet(curr_after.attackers(our_side, sq))
                    - chess.SquareSet(curr_board.attackers(our_side, sq))
                )
                if took_attacker or blocked_ray or added_defender:
                    probe_after = curr_after.copy()
                    # Test SEE on `sq` directly (calculate_threatened_levels
                    # sets turn = opp_side, unaffected unless our move left our
                    # own king illegal, which legal move_obj cannot).
                    if float(calculate_threatened_levels(sq, probe_after)) <= 0.6:
                        is_contingent = True
                        newly_legal = False
                        cont_reason = "contingent:reactive_defense"
                        break

    if not is_contingent:
        return ReactionAssessment(False, False, False, "non_contingent")

    predictable, pred_reason = is_opponent_move_predictable(
        prev_board,
        curr_board,
        move_obj,
        opp_move,
        our_prev_move=our_prev_move,
        prev_prev_board=prev_prev_board,
        is_primary_ponder=is_primary_ponder,
    )
    if predictable:
        return ReactionAssessment(True, newly_legal, True, pred_reason)

    return ReactionAssessment(True, newly_legal, False, cont_reason)
