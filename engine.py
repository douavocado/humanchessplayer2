# -*- coding: utf-8 -*-
"""
Created on Tue Sep 10 11:29:08 2024

@author: xusem
"""
import datetime
import os
import time
from typing import Any, Optional
import numpy as np
import random
import torch

import chess
import chess.engine
import chess.polyglot

from models.models import StockFishSelector

from common.constants import (PATH_TO_STOCKFISH,
                              QUICKNESS, DIFFICULTY,
                              HUMAN_EVAL_NOISE_SCALE,
                              PATH_TO_PONDER_STOCKFISH,
                              DEPTH_PENALTY, ZERO_DEPTH_PENALTY, CAPTURE_BONUS,
                              PROB_MODEL,
                              OPENING_REPERTOIRE_PATH,
                              AMBIGUITY_FORCED_SNAP_DELTA, AMBIGUITY_MESSY_SNAP_DELTA,
                              OPENING_BOOK_FAST_PATH, GAME_PONDER_WIDTH_BASE,
                              LIQUIDATE_HUMAN_EVAL_CAP,
                              TAKEBACK_PREMOVE_MIN_SEARCH_PROB,
                              FLAG_RACE_TIME,
                              SCRAMBLE_PREMOVE_PROPENSITY_FLOOR,
                              SCRAMBLE_FULL_PREMOVE_PROB,
                              SCRAMBLE_HUMAN_SEARCH_MODE,
                              ULTRABULLET_OWN_PLAN_PREMOVE_PROB,
                              ULTRABULLET_PREMOVE_PROPENSITY_FLOOR,
                              )

from common.board_information import (
    phase_of_game, calculate_threatened_levels,
    )
from common.clock_conditions import is_time_scramble_frenzy, is_ultrabullet_time_control
from common.search_constants import (
    MAX_CALC_DEPTH_COEFF, PONDER_TIME_PER_POSITION, MODERATE_SHARPNESS_BREADTH_BONUS,
    STOCKFISH_THREADS, STOCKFISH_HASH_MB, MIDGAME_PREMOVE_VETO_P,
    OPENING_BREADTH_STRENGTH_BONUS, MIDGAME_BREADTH_STRENGTH_BONUS,
    REEVAL_ORDER, REEVAL_ORDERS,
    HUMAN_SEARCH_MODE, HUMAN_SEARCH_MODES,
    FAST_PONDER_TIME_ALLOWED, FAST_PONDER_WIDTH_OFFSET,
    FAST_PONDER_MAX_WIDTH, FAST_PONDER_MIN_CLOCK,
)
from common.utils import cap_winning_mate_score
from common import strength_profiles
from common.logging import get_logger, LogLevel, LegacyLoggerAdapter
from engine_components import simple_decisions, state, mood_manager, stockfish_move_logic, human_move_logic, decision_logic, game_character, premover, ponderer, opening_book, liquidation, prob_models, human_search

# TODO: Intelligent premoves

class Engine:
    """ Class for engine instance.
    
        The Engine is responsible for the following things ONLY
        receiving board information -> outputting move and premoves
        
        All other history related data to do with past moves etc are not handled
        in the Engine instance. They are handled in the client wrapper
    """
    def __init__(self, playing_level:int = DIFFICULTY, log_file: Optional[str] = None, opening_book_path:str = "assets/data/Opening_books/bullet.bin", repertoire_book_path:str = OPENING_REPERTOIRE_PATH, quickness: Optional[float] = None, eval_noise_scale: Optional[float] = None, moderate_sharpness_breadth_bonus: Optional[int] = None, midgame_premove_veto_p: Optional[float] = None, opening_breadth_strength_bonus: Optional[int] = None, midgame_breadth_strength_bonus: Optional[int] = None, ambiguity_forced_snap_delta: Optional[float] = None, ambiguity_messy_snap_delta: Optional[float] = None, opening_book_fast_path: Optional[bool] = None, ponder_time_per_position: Optional[float] = None, game_ponder_width_base: Optional[float] = None, target_rating: Optional[int] = None, reeval_order: Optional[str] = None, prob_model=None, human_search_mode: Optional[str] = None):
        # Target-rating dial (common/strength_profiles.py): resolves a
        # requested playing strength to the knobs whose rating mapping has
        # actually been fitted. Precedence is
        #     explicit knob argument > target_rating > module constant
        # -- explicit arguments must keep winning or every existing sweep
        # breaks. None (the default) resolves nothing, so the engine is
        # bit-identical to before and the parity harness stays green.
        self.target_rating = target_rating
        _dial = strength_profiles.resolve(target_rating) if target_rating is not None else {}
        self.effective_rating = _dial.get("effective_rating")
        # Per-instance move-time pacing; None keeps the global QUICKNESS, so
        # live behaviour is unchanged. The simulator sets it to give the two
        # bots of a self-play pair different pacing.
        if quickness is not None:
            self.quickness = quickness
        elif "quickness" in _dial:
            self.quickness = _dial["quickness"]
        else:
            self.quickness = QUICKNESS
        # Per-instance eval-noise scale (see the noise formula in
        # get_human_move / ponderer.py); None keeps the global
        # HUMAN_EVAL_NOISE_SCALE. Overridable per instance so the strength
        # calibration work (breadth vs. noise, independent of playing_level)
        # can vary it per simulated bot.
        self.eval_noise_scale = HUMAN_EVAL_NOISE_SCALE if eval_noise_scale is None else eval_noise_scale
        # Opening-book fast path (see OPENING_BOOK_FAST_PATH): when armed,
        # update_info consults the book before running the analytics scans and
        # make_move returns that move straight away. Ships off -- this one
        # changes behaviour rather than being inert at its default.
        self.opening_book_fast_path = (
            OPENING_BOOK_FAST_PATH if opening_book_fast_path is None
            else opening_book_fast_path)
        # Set by update_info when the fast path arms; consumed and cleared by
        # make_move. None means "take the normal path this move".
        self.book_fast_move: Optional[str] = None
        # Per-instance ponder budget knobs; None keeps the globals. Lowering
        # the per-position cost is the structural lever on ponder-hit rate
        # (see search_constants.py) and the width base caps how many opponent
        # replies a game prepares -- both swept for the instant-move channel.
        self.ponder_time_per_position = (
            PONDER_TIME_PER_POSITION if ponder_time_per_position is None
            else ponder_time_per_position)
        self.game_ponder_width_base = (
            GAME_PONDER_WIDTH_BASE if game_ponder_width_base is None
            else game_ponder_width_base)
        # Ordering of the re-evaluation draw in get_human_move; see
        # REEVAL_ORDER. "random" is the shipped behaviour.
        self.reeval_order = REEVAL_ORDER if reeval_order is None else reeval_order
        if self.reeval_order not in REEVAL_ORDERS:
            raise ValueError(
                "reeval_order must be one of {}, got {!r}".format(
                    REEVAL_ORDERS, self.reeval_order))
        _hsm = human_search_mode if human_search_mode is not None else (
            os.environ.get("HCP_HUMAN_SEARCH_MODE") or HUMAN_SEARCH_MODE
        )
        if _hsm not in HUMAN_SEARCH_MODES:
            raise ValueError(
                "human_search_mode must be one of {}, got {!r}".format(
                    HUMAN_SEARCH_MODES, _hsm))
        self.human_search_mode = _hsm
        # Per-instance breadth bonus for the moderate-sharpness band (see
        # decide_breadth / search_constants.py); None keeps the global
        # MODERATE_SHARPNESS_BREADTH_BONUS. Overridable so an Elo-delta
        # experiment can A/B the fix (0 = pre-fix behaviour) against the
        # shipped default on an otherwise identical bot.
        self.moderate_sharpness_breadth_bonus = (
            MODERATE_SHARPNESS_BREADTH_BONUS if moderate_sharpness_breadth_bonus is None
            else moderate_sharpness_breadth_bonus)
        # Per-instance probability of vetting an ordinary premove with
        # check_safe_premove (see premover.py / MIDGAME_PREMOVE_VETO_P);
        # None keeps the global default. A strength/human-likeness lever to
        # sweep, not a fixed correctness knob -- see search_constants.py.
        self.midgame_premove_veto_p = (
            MIDGAME_PREMOVE_VETO_P if midgame_premove_veto_p is None
            else midgame_premove_veto_p)
        # Per-instance breadth strength dials for the opening/midgame phases
        # only (see decide_breadth / search_constants.py 2d); None keeps the
        # respective global default (0 = no behavioural change). Endgame has
        # no equivalent override -- the human elo-progression data showed no
        # rating-driven improvement there, so it's deliberately not a lever.
        self.opening_breadth_strength_bonus = (
            OPENING_BREADTH_STRENGTH_BONUS if opening_breadth_strength_bonus is None
            else opening_breadth_strength_bonus)
        self.midgame_breadth_strength_bonus = (
            MIDGAME_BREADTH_STRENGTH_BONUS if midgame_breadth_strength_bonus is None
            else midgame_breadth_strength_bonus)
        # Per-instance ambiguity split on the intuition snap gate (see
        # decision_logic.get_time_taken); None keeps the respective global
        # default, both 0.0 = no behavioural change. Overridable so the sweep
        # that picks their values can A/B them on an otherwise identical bot.
        self.ambiguity_forced_snap_delta = (
            AMBIGUITY_FORCED_SNAP_DELTA if ambiguity_forced_snap_delta is None
            else ambiguity_forced_snap_delta)
        self.ambiguity_messy_snap_delta = (
            AMBIGUITY_MESSY_SNAP_DELTA if ambiguity_messy_snap_delta is None
            else ambiguity_messy_snap_delta)
        # Values are populated by update_info; typed loosely (Any) since
        # they're heterogeneous (bool, list, int, float) and set as a batch
        # via dict.update() rather than individual attribute assignment.
        self.input_info: dict[str, Any] = {
            "side": None,
            "fens": None,
            "self_clock_times" : None,
            "opp_clock_times": None,
            "self_initial_time": None,
            "opp_initial_time": None,
            # Pre-berserk starting clock / real time control. Optional:
            # callers that don't send it (simulator, parity harness) fall
            # back to self_initial_time.
            "base_initial_time": None,
            "opp_rating": None,
            "self_rating": None,
            "last_moves": None,
            # How many times each position of the current game has already
            # occurred, keyed by EPD (see clients/mp_original.py:position_counts).
            # Optional: absent for callers that do not track it (the
            # simulator, the parity harness), in which case repetition
            # pricing simply does not engage.
            "position_counts": None,
                           }
        self.current_board = chess.Board()
        
        # Logging - uses unified logging system via legacy adapter
        self.log = LegacyLoggerAdapter(channel="engine")
        
        
        self.stockfish_scorer = StockFishSelector(PATH_TO_STOCKFISH)
        self.stockfish_engine = chess.engine.SimpleEngine.popen_uci(PATH_TO_STOCKFISH)
        self.ponder_stockfish_engine = chess.engine.SimpleEngine.popen_uci(PATH_TO_PONDER_STOCKFISH)
        # setting up the move-probability model (single portable interface;
        # see engine_components/prob_models.py). `prob_model` selects the
        # implementation: None -> common.constants.PROB_MODEL (legacy
        # baseline by default), a checkpoint name/path ending in .pt -> the
        # direct policy net, or a ProbModel instance.
        if prob_model is None:
            prob_model = os.environ.get("HCP_PROB_MODEL") or PROB_MODEL
        _prob_spec = prob_model
        self.prob_model = prob_models.build_prob_model(
            _prob_spec, stockfish_engine=self.stockfish_engine)
        if hasattr(self.prob_model, "set_stockfish_engine"):
            self.prob_model.set_stockfish_engine(self.stockfish_engine)
        if getattr(self, "log", None) is not None:
            self.log += "Move-probability model: {} \n".format(
                self.prob_model.describe())
        # Every call against these two is wall-clock capped (not depth-capped)
        # to keep move latency low; that cap is unchanged. Threads/Hash above
        # UCI defaults just let more search happen inside the same wall time
        # -- free strength, zero effect on latency or modelled behaviour.
        stockfish_config = {"Threads": STOCKFISH_THREADS, "Hash": STOCKFISH_HASH_MB}
        self.stockfish_engine.configure(stockfish_config)
        self.ponder_stockfish_engine.configure(stockfish_config)
        self.stockfish_analysis: Optional[list] = None
        self._stockfish_path = PATH_TO_STOCKFISH  # Store for potential engine restart


        # Getting opening books: repertoire_book (small, hand-curated,
        # consulted first) and opening_book (broad fallback) -- see
        # engine_components/opening_book.py.
        self.opening_book = chess.polyglot.open_reader(opening_book_path)
        self.repertoire_book = chess.polyglot.open_reader(repertoire_book_path)
        
        # lucas statistics for the current position
        self.lucas_analytics: dict[str, Any] = {
            "complexity": None,
            "win_prob": None,
            "eff_mob": None,
            "narrowness": None,
            "activity": None,
            }
        # Position "sharpness": win-probability spread across the top candidate
        # moves (see _compute_sharpness). Drives the "complicated position"
        # time-scaling in _get_time_taken. 0.25 is the neutral / critical point.
        self.sharpness: Optional[float] = None
        # The sharpness scan itself ({move_uci: win_chance} from the deep
        # narrow scan), kept for _chosen_move_wc_loss. None if the scan failed.
        self.sharpness_scan: Optional[dict] = None
        # How many of those candidates are near-equally good (1 = one right
        # answer, >= 2 = several tries). Read off the same scan, so it costs
        # nothing extra; splits the intuition snap gate. None if unavailable.
        self.ambiguity: Optional[int] = None
        # Human move-probability distribution computed during get_human_move()
        # (single distribution for policy_m2_mixed.pt; final altered map for
        # legacy), reused for forward-causal complexity timing at zero extra
        # inference cost. Reset at the start of every make_move().
        self.last_move_probs: Optional[dict] = None
        # Per-game character (see _sample_game_character): one draw per game
        # each, resampled at every game boundary, None until the first
        # update_info. game_premove_sf scales every premove-search
        # probability in make_move; game_snap_gate the sharp-position
        # intuition gate; the ponder draws shape pondering.
        self.game_premove_sf: Optional[float] = None
        self.game_snap_gate: Optional[float] = None
        self.game_ponder_snap_sf: Optional[float] = None
        self.game_scramble_skill: Optional[float] = None
        self.game_scramble_fire_sf: Optional[float] = None
        self.game_ponder_width: Optional[int] = None
        # UltraBullet tunnel-vision focus (see engine_components/tunnel_vision.py)
        self.tunnel_focus: Optional[dict] = None
        self._last_seen_ply: Optional[int] = None
        # Last FEN window seen this game (longest legally-linked chain we
        # have been given), used to keep move history / previous boards for
        # the policy-net models across a client-side history wipe. Reset on
        # a new game (ply going backwards), like _last_seen_ply.
        self._fen_history: list = []
        # A bool to track whether we have updated analytics following updating info
        self.analytics_updated = False

        self.playing_level = playing_level
        self.mood = "confident"
        self.just_blundered: Optional[bool] = None
        
    def _write_log(self):
        """ Writes buffered log messages to the log file. """
        self.log.write()
    
    def _decide_resign(self):
        """ The decision making function which decides whether to resign.

            Returns bool
        """
        return simple_decisions.decide_resign(self)

    def _decide_human_filters(self):
        """ Decide if given the position we want to use human filters or not. When
            using human filters we would need to use more processing time, which
            may not be suitable when we have low time. If possible however, we always
            want to use human filters.

            Returns True/False
        """
        return simple_decisions.decide_human_filters(self)
    
    def get_stockfish_move(self, board:Optional[chess.Board] = None, analysis=None, last_move_uci:Optional[str] = None, log:bool = True, ):
        """ Uses board information to get a move strictly from stockfish with no human
            filters. Very fast, and only called for in necessary situations (when in
            super low time)

            Returns a move_uci string of move made
        """
        return stockfish_move_logic.get_stockfish_move(self, board=board, analysis=analysis, last_move_uci=last_move_uci, log=log)

    def adjust_human_prob(self, move_dic, board : Optional[chess.Board] = None):
        """ Given move_dic from human probabilities, we normalise the probabilities
            i.e. make them less extreme depending on how low on time we are as well
            as how far in the game we are (remaining pieces) as well as how far we
            are winning by (helps with closing out games).

            Returns normalised move_dic
        """
        return human_move_logic.adjust_human_prob(self, move_dic, board=board)

    def get_human_probabilities(self, board : chess.Board, game_phase: str, log:bool = True,
                                prev_board:Optional[chess.Board] = None, prev_prev_board:Optional[chess.Board] = None):
        """ Raw move distribution from the installed probability model: uci ->
            probability, before the alteration step (with the legacy adjust
            applied if the model asks for it). For the legacy model this is
            the old phase-blend + adjust output, bit-for-bit.
        """
        return human_move_logic.get_human_probabilities(self, board, game_phase, log=log,
                                                        prev_board=prev_board, prev_prev_board=prev_prev_board)

    def _alter_move_prob_nn(self, move_dic : dict, board:chess.Board, prev_board:Optional[chess.Board] = None, prev_prev_board:Optional[chess.Board] = None, log:bool = True):
        """ Given a move dictionary with move uci as key and value as their unaltered
            probabilities, we alter the probabilties to make moves stick out more
            (for example hanging pieces more likely to be moved etc).

            Returns an altered move_dic.
        """
        return human_move_logic.alter_move_prob_nn(self, move_dic, board, prev_board=prev_board, prev_prev_board=prev_prev_board, log=log)

    def current_fen_chain(self) -> list:
        """Longest known FEN chain (oldest -> newest) ending at the engine's
        current position: the per-game memory when it extends the client
        window (see human_move_logic.current_fen_chain)."""
        return human_move_logic.current_fen_chain(self)

    def get_human_move_probs(self, board: Optional[chess.Board] = None,
                             prev_board: Optional[chess.Board] = None,
                             prev_prev_board: Optional[chess.Board] = None,
                             log: bool = True,
                             fens_chain: Optional[list] = None):
        """ The full human move-probability distribution for `board` (default:
        self.current_board), from the engine's probability model: uci ->
        probability, normalised, sorted descending.

        This is the portable entry point: it works the same whichever
        model is installed (`self.prob_model`). For the engine's current
        position the previous boards and move history come from the
        engine's FEN history; a look-ahead position (e.g. pondering a reply)
        is passed explicitly via prev_board/prev_prev_board and, when the
        re-evaluation / ponder traversal has one, via `fens_chain` (a FEN
        chain oldest -> newest ending at `board`), so the node sees the same
        multi-move history the root does.
        """
        if board is None:
            board = self.current_board
        ctx = human_move_logic._context_for(
            self, board, prev_board=prev_board, prev_prev_board=prev_prev_board,
            log=self.log if log else None, fens_chain=fens_chain)
        return self.prob_model.predict_moves(ctx)

    def get_human_move_dists(self, board: Optional[chess.Board] = None,
                             prev_board: Optional[chess.Board] = None,
                             prev_prev_board: Optional[chess.Board] = None,
                             log: bool = True,
                             fens_chain: Optional[list] = None):
        """ (final, prior) human-move distributions for `board` in one model
        pass. `final` is what the engine selects candidates from; `prior` is
        the model's prior_distribution (the human-prior tie-breaker's input;
        for a policy net the same distribution as `final`)."""
        if board is None:
            board = self.current_board
        ctx = human_move_logic._context_for(
            self, board, prev_board=prev_board, prev_prev_board=prev_prev_board,
            log=self.log if log else None, fens_chain=fens_chain)
        return self.prob_model.distributions(ctx)

    def set_prob_model(self, spec):
        """Swap the move-probability model at runtime (live-parameter update
        from the Control Centre GUI). `spec` is anything `build_prob_model`
        accepts: "legacy", a checkpoint filename, or a ProbModel instance.

        Returns the new model's describe() string. The previous model is
        closed. Takes effect on the next `get_human_move_probs` call; a
        move already being computed completes with the old model."""
        old = getattr(self, "prob_model", None)
        new_model = prob_models.build_prob_model(
            spec, stockfish_engine=getattr(self, "stockfish_engine", None))
        if hasattr(new_model, "set_stockfish_engine"):
            new_model.set_stockfish_engine(getattr(self, "stockfish_engine", None))
        self.prob_model = new_model
        if old is not None and old is not new_model:
            try:
                old.close()
            except Exception:
                pass
        if getattr(self, "log", None) is not None:
            self.log += "Switched move-probability model: {} \n".format(
                self.prob_model.describe())
        return self.prob_model.describe()

    def _alter_move_probabilties(self, move_dic : dict, board:chess.Board, prev_board:Optional[chess.Board] = None, prev_prev_board:Optional[chess.Board] = None, log:bool = True):
        """ Given a move dictionary with move uci as key and value as their unaltered
            probabilities, we alter the probabilties to make moves stick out more
            (for example hanging pieces more likely to be moved etc).

            Returns an altered move_dic.
        """
        return human_move_logic.alter_move_probabilties(self, move_dic, board, prev_board=prev_board, prev_prev_board=prev_prev_board, log=log)

    def set_human_search_mode(self, mode: str) -> str:
        """Swap the human move-selection / tree-traversal mode at runtime."""
        if mode not in HUMAN_SEARCH_MODES:
            raise ValueError(
                "human_search_mode must be one of {}, got {!r}".format(
                    HUMAN_SEARCH_MODES, mode))
        self.human_search_mode = mode
        if getattr(self, "log", None) is not None:
            self.log += f"Switched human search mode: {self.human_search_mode}\n"
        return self.human_search_mode

    def _effective_human_search_mode(self) -> str:
        """Search mode for the current clock. Ultrabullet routes the expensive
        myopic tree to the lighter recalibrated policy-net path; 60+0 keeps
        whatever mode was configured."""
        mode = self.human_search_mode
        if mode == "myopic_tree" and is_time_scramble_frenzy(self):
            return SCRAMBLE_HUMAN_SEARCH_MODE
        return mode

    def _decide_breadth(self, total_time=None):
        """ Given our current board information and amount of time, decide how many of our human moves
            to consider and pass onto the engine.

            Returns integer
        """
        mode = self._effective_human_search_mode()
        if mode == "recalibrated":
            return human_search.decide_breadth_recalibrated(self, total_time=total_time)
        if mode == "myopic_tree":
            return human_search.decide_breadth_myopic(self, total_time=total_time)
        return decision_logic.decide_breadth(self, total_time=total_time)

    def get_human_move(self, target_time:float = 0.5):
        """ Uses board information to get move based on human filters from machine
            learning model, and probabilities outputted by the model. Performs evaluations
            on self.current_board
            
            Return move_uci of move made
        """
        mode = self._effective_human_search_mode()
        if mode == "recalibrated":
            return human_search.get_human_move_recalibrated(self, target_time=target_time)
        if mode == "myopic_tree":
            return human_search.get_human_move_myopic(self, target_time=target_time)
        start = time.time()
        
        game_phase = phase_of_game(self.current_board)
        self.log += "Evaluated current game phase: {} \n".format(game_phase)
        
        # If the game phase is in the opening, we check to see if we can use our opening
        # book to return a move
        if game_phase == "opening":
            self.log += "Detected game phase is opening, consulting opening books for matching positions. \n"
            played_move_obj = opening_book.consult_book(self, self.current_board)
            if played_move_obj is not None:
                self.log += "Chosen move from opening book: {} \n".format(self.current_board.san(played_move_obj))
                return played_move_obj.uci()
            else:
                self.log += "Did not find matching position in opening database. Resorting to human move. \n"
        
        # Now get the human move distribution from the engine's probability
        # model in one pass: `altered_move_dic` is the final distribution
        # (legacy: blend + adjust + AlterMoveProbNN; policy net: its own);
        # `un_altered_move_dic` is the model's prior_distribution for the
        # winning-position human-prior tie-breaker (legacy: the old
        # get_human_probabilities output, pre-alteration; policy net: the
        # same single distribution).
        altered_move_dic, un_altered_move_dic = self.get_human_move_dists(
            self.current_board)
        self.last_move_probs = altered_move_dic

        # In the rare case where we have not manage to find any human moves, we
        # substitute a computer made one
        if len(altered_move_dic) == 0 or (len(list(self.current_board.legal_moves)) - len(altered_move_dic) > 2 and len(altered_move_dic) <= 3) :
            self.log += "We have found too little human prob moves, defaulting to computer made move. \n"
            top_move = self.get_stockfish_move(log=False)
            self.log += "Decided output move from computer backup is: {} \n".format(self.current_board.san(chess.Move.from_uci(top_move)))
            return top_move

        # Previous board handed to the re-evaluation/ponder search (the
        # position before the current one, as the old explicit block built).
        if len(self.input_info["fens"]) >= 2:
            prev_board = chess.Board(self.input_info["fens"][-2])
        else:
            prev_board = None

        # Now decide how many of these top moves we shall consider for calculation
        no_root_moves = self._decide_breadth(target_time)
        self.log += "Decided search breath for current position: {}. \n".format(no_root_moves)
        # We now piece together the top moves from human search and our stockfish_analysis
        human_move_ucis = list(altered_move_dic.keys())
        root_moves = human_move_ucis[:no_root_moves]
        self.log += "Decided root human moves are: {} \n".format([self.current_board.san(chess.Move.from_uci(x)) for x in root_moves])
        
        # Now cross reference with already computed analysis object to find evaluations
        # Eval scores are from the perspective of the board turn, so from ourselves
        human_move_evals = {}
        assert self.stockfish_analysis is not None  # populated by calculate_analytics, called before get_human_move
        for analysis_object in self.stockfish_analysis:
            move_uci = analysis_object['pv'][0].uci()
            if move_uci in root_moves:
                eval_ = cap_winning_mate_score(analysis_object['score'].pov(self.input_info["side"]))

                human_move_evals[move_uci] = eval_
        
        san_human_move_evals = {self.current_board.san(chess.Move.from_uci(k)): v for k, v in human_move_evals.items()}
        self.log += "Computed human move evals: {} \n".format(san_human_move_evals)
        
        end = time.time()
        human_calc_time = end-start
        BUFFER = 0.06 # the minimum extra time of human_calc time to deal with instances where we got a surprising quick time
        self.log += "Human probabilities including alterations evaluated in {} seconds. \n". format(human_calc_time)
        # Now simply selecting the best of these human evals is natural, however
        # a better way would be to cloud the judgement of the evaluations
        # by computing the again in a human manner. This takes time (roughly 0.12 secs
        # per move) so we can't do this for every move. The number of moves we perform
        # this re-evaluation will depend on our target time, the time we set at
        # the beginning of the move to try and make our move by.
        # if target time is too much, then shorten it
        if target_time > no_root_moves * 6 * max(human_calc_time, BUFFER):
            target_time = no_root_moves * 6 * max(human_calc_time, BUFFER)
            self.log += "Shortening human target time to {} \n".format(target_time)
            
        re_evaluations = int(max(target_time//max(human_calc_time +0.02, BUFFER) - 1, 0))
        self.log += "Plan to re-evaluate {} of the top human variations to cloud judgement. \n".format(re_evaluations)
        top_human_moves = sorted(human_move_evals.keys(), reverse=True, key= lambda x: human_move_evals[x])
        
        # If the number of re-evaluations far exceeds the numbre of top moves, we may keep 
        # re-evaluating each seed move with greater depth    
        # however there is a max depth, as probability of silly moves increases with depth
        max_depth = 1 + int(MAX_CALC_DEPTH_COEFF * no_root_moves ** 0.5) # this is the maximum depth we will consider for re-evaluation, as for too deep re-evaluation we increase the chance of silly moves.
        depth = min((re_evaluations // no_root_moves) + 1, max_depth)
        
        reval_start = time.time()
        # Which candidates get the deeper look when there isn't time for all
        # of them (see REEVAL_ORDER). Missing out means depth_considered 0 and
        # a ~60cp penalty, which in a quiet position dwarfs the real eval
        # spread -- so this choice is effectively a disqualification draw.
        # The list order matters as much as its membership: the budget is
        # spent front to back and whatever it does not reach is disqualified.
        # ponderer.reeval_sequence preserves this ordering (and re-draws it
        # only under "random"), so the sort below is what actually decides.
        _k = min(re_evaluations, len(top_human_moves))
        if self.reeval_order == "eval":
            re_evaluate_moves = top_human_moves[:_k]
        elif self.reeval_order == "human":
            _by_human = [m for m in root_moves if m in human_move_evals]
            _by_human += [m for m in top_human_moves if m not in _by_human]
            re_evaluate_moves = _by_human[:_k]
        else:
            re_evaluate_moves = random.sample(top_human_moves, _k)
        san_re_evaluate_moves = [self.current_board.san(chess.Move.from_uci(x)) for x in re_evaluate_moves]
        time_allowed = target_time - (reval_start - start)
        # Search order, not just the shortlist -- except under "random",
        # which re-draws it inside re_evaluate; there the executed order is
        # the key order of the results line below.
        self.log += "Re-evaluating moves: {} ({} order) with depth {} with time allowed {} \n".format(san_re_evaluate_moves, self.reeval_order, depth, time_allowed)
        # Targeted console output
        print(f"[ENGINE] Re-evaluating moves: {san_re_evaluate_moves} with depth {depth}")
        re_evaluations_dic = self._re_evaluate(self.current_board, re_evaluate_moves, no_root_moves, depth=depth, prev_board=prev_board, limit=[depth*no_root_moves, time_allowed], fens_chain=self.current_fen_chain())
        san_re_evaluations_dic = {self.current_board.san(chess.Move.from_uci(k)):v for k,v in re_evaluations_dic.items()}
        self.log += "Re-evaluated evals with depth considered statistics are: {} \n".format(san_re_evaluations_dic)
        # some evals in re_evaluations_dic may be None if we didn't have time to consider them. Filter these out
        re_evaluations_dic = {k:v for k,v in re_evaluations_dic.items() if v[0] is not None}

        # Human-filtered re-evaluation only searches the opponent's top-k
        # human replies; when a tactic falls outside that shortlist its score
        # can be far too optimistic. Do not let it improve on the candidate's
        # full-width Stockfish eval by more than the cap (see
        # REEVAL_OPTIMISM_CAP_CP). Downward clouding and the human shortlist
        # itself are untouched.
        re_evaluations_dic, capped_re_evaluations = human_move_logic.cap_re_evaluation_optimism(
            re_evaluations_dic, human_move_evals)
        if capped_re_evaluations:
            self.log += "Capped re-evaluation optimism (human reply shortlist missed a tactic): {} \n".format(
                {self.current_board.san(chess.Move.from_uci(k)): (full, original, depth)
                 for k, (full, original, depth) in capped_re_evaluations.items()})

        new_human_move_evals = {k: [v,0] for k,v in human_move_evals.items()} # includes depth considered statistics
        new_human_move_evals.update(re_evaluations_dic)
        reval_end = time.time()
        self.log += "Re-evaluations performed in {} seconds. \n".format(reval_end - reval_start)
        
        san_human_move_evals = {self.current_board.san(chess.Move.from_uci(k)): v for k, v in new_human_move_evals.items()}
        self.log += "Updated human move evaluations are: {} \n".format(san_human_move_evals)

        # Price repetitions before the noise goes on, so a threefold cannot be
        # noised back into contention. No-op unless the caller supplied
        # position_counts.
        new_human_move_evals = human_move_logic.price_repetitions(self, self.current_board, new_human_move_evals)

        # Flag-insurance / opponent-piece liquidation: when we are low and
        # decently behind on clock, decisively ahead on the board (without
        # immediate M1/M2), and the opponent only has a few pieces/pawns left,
        # probe missing legal captures (so NN top-k doesn't miss intentional
        # material sacs) and reward stripping opponent mating material.
        own_time = max(self.input_info["self_clock_times"][-1], 1)
        opp_time = max(self.input_info["opp_clock_times"][-1], 1)
        top_pov = self.stockfish_analysis[0]["score"].pov(self.current_board.turn) if self.stockfish_analysis else None
        top_mate_in = top_pov.mate() if top_pov is not None else None
        top_sf_raw = top_pov.score(mate_score=2500) if top_pov is not None else 0
        best_cand_eval = max(v[0] for v in new_human_move_evals.values())
        liq_urgency = liquidation.is_liquidation_active(
            self.current_board, own_time, opp_time, max(best_cand_eval, top_sf_raw),
            mate_in=top_mate_in,
        )
        liq_bonuses = {}
        if liq_urgency > 0.0:
            probed_captures = liquidation.probe_missing_captures(
                self, self.current_board, new_human_move_evals, cap_winning_mate=True
            )
            if probed_captures:
                for uci, score in probed_captures.items():
                    new_human_move_evals[uci] = [score, 1]
                self.log += "Flag-insurance (urgency {:.2f}): probed missing captures {}. \n".format(
                    liq_urgency, probed_captures)
            raw_evals = {k: v[0] for k, v in new_human_move_evals.items()}
            liq_bonuses = liquidation.score_liquidation_moves(
                self.current_board, raw_evals, liq_urgency, mode="cp"
            )
            if liq_bonuses:
                self.log += "Flag-insurance liquidation bonuses (urgency {:.2f}): {} \n".format(
                    liq_urgency, {m: round(v, 1) for m, v in liq_bonuses.items()})

        # Endgame / low-time scramble conversion progress + mouse-streak tie-breaker:
        root_mates = {
            e["pv"][0].uci(): e["score"].pov(self.current_board.turn).mate()
            for e in (self.stockfish_analysis or [])
            if e.get("pv") and (e["score"].pov(self.current_board.turn).mate() or 0) > 0
        }
        progress_adjustments = human_move_logic.human_endgame_progress_adjustments(
            self.current_board,
            new_human_move_evals,
            game_phase,
            liq_urgency=liq_urgency,
            own_time=own_time,
            input_info=self.input_info,
            root_mate_map=root_mates,
        )
        mouse_adjustments = human_move_logic.human_scramble_mouse_adjustments(
            self.current_board,
            new_human_move_evals,
            own_time,
            self.input_info,
            progress_active=bool(progress_adjustments),
        )
        if mouse_adjustments:
            progress_adjustments = dict(progress_adjustments)
            for m_uci, delta in mouse_adjustments.items():
                progress_adjustments[m_uci] = progress_adjustments.get(m_uci, 0.0) + delta
        if progress_adjustments:
            self.log += "Endgame/scramble conversion & mouse adjustments (cp): {} \n".format(
                {self.current_board.san(chess.Move.from_uci(m)): round(v, 1)
                 for m, v in progress_adjustments.items()})

        # Soft log-probability human prior gated to decided winning positions
        # (best_eval >= HUMAN_PRIOR_MIN_EVAL), so flat winning ties favour
        # natural human moves without altering normal middlegames.
        prior_adjustments = human_move_logic.compute_human_prior_adjustments(
            new_human_move_evals, un_altered_move_dic, liq_urgency=liq_urgency
        )
        if prior_adjustments:
            self.log += "Human-prior adjustments (cp): {} \n".format(
                {self.current_board.san(chess.Move.from_uci(m)): round(v, 1)
                 for m, v in prior_adjustments.items()})

        # To further randomise and avoid repetitional play, we cloud the evaluations further by some Gaussian noise
        # To incentivise re-evaluated moves (so that spending longer on moves actually means better judgement)
        # we have larger noise levels for non re-evaluated moves. The greater the depth 
        # we re-evaluated the moves the lesser the noise
        # Also the more we considered a move, the more bias we have towards it
        # furthermore if we only used computer evaluation (i.e. depth = 0), then we have extra
        # negative penalty
        # We add extra parameter to control for the noise level at different stages of the game
        noise_dic = {"opening": 0.8,
                     "midgame": 1.2,
                     "endgame": 0.3,}
        
        
        # Furthermore, humans won't delay capturing pieces if they're free and enpris. So like
        # we gave capturing moves higher spotting chance, we shall also encourage capturing moves here too
        eval_only_dic = {}
        noise_phase = noise_dic[game_phase]
        for move_uci in new_human_move_evals.keys():
            eval_, depth_considered = new_human_move_evals[move_uci]
            base_noise_sd = 40*(np.tanh(eval_/(self.playing_level*50)))**2 + 20
            noise_sd = self.eval_noise_scale*4*base_noise_sd/(target_time*(depth_considered+4))
            
            noise = np.random.randn()*noise_sd*noise_phase - DEPTH_PENALTY*(2- depth_considered)
            if depth_considered == 0:
                noise -= ZERO_DEPTH_PENALTY       
            
            # encourage capture moves, depending on how enpris the piece is
            move_obj = chess.Move.from_uci(move_uci)
            if self.current_board.is_capture(move_obj):
                capture_bonus = CAPTURE_BONUS* int(calculate_threatened_levels(move_obj.to_square, self.current_board.copy()))
            else:
                capture_bonus = 0

            # While liquidation is active, gently compress overkill eval above
            # LIQUIDATE_HUMAN_EVAL_CAP so a +1300 quiet move doesn't drown out
            # a +500 bare-king rook sacrifice, while still preferring cleaner
            # captures over costlier sacs.
            if liq_urgency > 0.0 and eval_ > LIQUIDATE_HUMAN_EVAL_CAP:
                effective_eval = LIQUIDATE_HUMAN_EVAL_CAP + 0.1 * (eval_ - LIQUIDATE_HUMAN_EVAL_CAP)
            else:
                effective_eval = eval_

            eval_only_dic[move_uci] = (
                effective_eval + noise + capture_bonus
                + liq_bonuses.get(move_uci, 0.0)
                + progress_adjustments.get(move_uci, 0.0)
                + prior_adjustments.get(move_uci, 0.0)
            )
        
        san_human_move_evals = {self.current_board.san(chess.Move.from_uci(k)): v for k, v in eval_only_dic.items()}
        self.log += "Updated human move evaluations after noise and capture bonuses are: {} \n".format(san_human_move_evals)
        #self._write_log()
        top_move = max(eval_only_dic.keys(), key= lambda x: eval_only_dic[x])
        self.log += "Decided output move from human move function: {} \n".format(self.current_board.san(chess.Move.from_uci(top_move)))
        return top_move
    
    def _ponder_moves(self, board:chess.Board, move_ucis: list, search_width:int, prev_board: Optional[chess.Board] = None, log:bool = True, use_ponder:bool=False, fens_chain: Optional[list] = None):
        """ We ponder on the given board position, and consider the moves given by the list
            of move_ucis. We again use human probabilities to narrow our search width.

            Returns a dictionary with:
                key: the move uci from move_ucis
                value: [move uci of response, eval of response]
            eval of response is given from the perspective of ourselves.
        """
        return ponderer.ponder_moves(self, board, move_ucis, search_width, prev_board=prev_board, log=log, use_ponder=use_ponder, fens_chain=fens_chain)

    def _recursive_ponder(self, board: chess.Board, move_uci : str, no_root_moves, depth: int, prev_board: Optional[chess.Board] = None, limit = None, use_ponder:bool= False, fens_chain: Optional[list] = None):
        """ Recursive function for getting evaluations during pondering.

            Returns [move_uci eval, depth_considered]
            If limit is None, then depth_considered is None. If there are time limit
            constraints, then depth_considered is the depth that move_uci has been considered.
        """
        return ponderer.recursive_ponder(self, board, move_uci, no_root_moves, depth, prev_board=prev_board, limit=limit, use_ponder=use_ponder, fens_chain=fens_chain)

    def _re_evaluate(self, board:chess.Board, re_evaluate_moves: list, no_root_moves: int, depth:int = 0, prev_board:Optional[chess.Board] = None, limit=None, use_ponder:bool=False, fens_chain: Optional[list] = None):
        """ Given a list of move_ucis, apply them to the current board and re_evaluate
            them using top human_moves only. This gives a non_accurate evaluation
            and simulates human foresight not being exhaustive.

            `fens_chain` (optional) is the FEN chain oldest -> newest ending at
            `board`; it is threaded through the re-evaluation tree so each
            look-ahead node sees the root's move history / previous boards.

            Returns a dictionary with key move_uci and value the evaluation (from our pov)
        """
        return ponderer.re_evaluate(self, board, re_evaluate_moves, no_root_moves, depth=depth, prev_board=prev_board, limit=limit, use_ponder=use_ponder, fens_chain=fens_chain)

    def _sample_game_character(self):
        """ Draws this game's character multipliers -- game-to-game variation
            that per-move noise cannot produce:

            - game_premove_sf: applied to the premove-search probabilities in
              make_move, so one game premoves eagerly and another rarely.
            - game_snap_gate: the intuition-gate probability in
              _get_time_taken, so one game snaps most sharp positions on gut
              feel and another stops to think on most of them.
            - game_ponder_snap_sf: applied (with the global pace scale) to
              the ponder-response wait only, so one game bangs out recognised
              replies and another double-checks them -- the second channel of
              the instant-move rate's game-to-game spread.
            - game_scramble_skill: this game's flag-race composure, setting
              the scramble eval cap and blind-move probability in
              get_stockfish_move; one game scrambles cleanly, another throws
              a won ending.
        """
        return game_character.sample_game_character(self)

    @property
    def scramble_veto_p(self):
        """ Probability the scramble safety vetos apply this game (see
            SCRAMBLE_VETO_P_* in constants); 1.0 before the first draw.
            Clients read this so live and sim can't drift. """
        return game_character.scramble_veto_p(self)

    @property
    def ponder_pace_sf(self):
        """ Combined scale for the ponder-response wait (global pace scale x
            per-game ponder-snap), 1.0 before the first per-game draw. Clients
            and the simulator both read this so the coupling can't drift. """
        return game_character.ponder_pace_sf(self)

    def new_game(self):
        """ Signals a game boundary: resamples per-game character (premove
            propensity, snap gate, ponder draws). update_info detects boundaries
            itself (ply going backwards), so calling this is optional -- it only
            makes the boundary exact for games that start deeper into the book
            than the last one ended.
        """
        return state.new_game(self)

    def update_info(self, info_dic : dict, auto_update_analytics:bool = True):
        """ The engine is fed the following thins in the info_dic, which a dictionary
            of board information:
                - side: either chess.WHITE or chess.BLACK - indicates what side we are
                - fens: List of fens ordered with most recent fen last. Engine makes
                        use of at most 5 previous fens.
                - self_clock_times and opp_clock_times: List of past clock times
                        with most recent last. From this we can also work out last move times.
                - self_initial_time and opp_initial_time: Starting clock times for self and opp
                - last_moves: A list of moves made with most recent last. These moves are in uci
                        string format.

            This function should be called the first thing before making any calculations.
        """
        return state.update_info(self, info_dic, auto_update_analytics)

    def calculate_analytics(self):
        """ Before any move making or human analysis is performed, statistics must be computed for
            the infomation dict self.input_info. This function must be called after every
            update_info, or everytime the info dic is updated.

            Returns None
        """
        return state.calculate_analytics(self)

    def _compute_sharpness(self):
        """ Measures how "sharp" (critical) the current position is, using the
            same definition as the cheat_detection human-likeness analyser:
            the spread in win-probability across the engine's top candidate
            moves. A position where the best move is winning and the next-best
            is losing is sharp (a lot is at stake); one where every candidate
            keeps roughly the same win-probability is not.

            Distinct from the Lucas analytics (which measure *structural*
            complexity -- number of good moves, mobility, activity): this keys
            off eval-stakes instead. Computed from a narrow, slightly deeper
            scan (multipv 5, depth 12) than the Lucas scan.

            Returns sharpness : float in [0, 1]. Falls back to 0.25 (the neutral
            / "critical" threshold) if the position can't be scanned, so a
            failed scan leaves the move-time pacing unchanged.
        """
        return state.compute_sharpness(self)

    def check_obvious_move(self):
        """ Given input information, check whether there is an obvious move in the
            position that we may play immediately.

            Returns [obvious_move: uci_str, obvious_move_found : bool]
            In the case that no obvious is found, obvious_move is None"""
        return simple_decisions.check_obvious_move(self)
    
    def _set_target_time(self, total_time):
        """ Given we are using human approaches to decide the move, we set and initial
            target time which we try to compute our human move. This is supposedly a
            reflection of how hurredly the player is before they've even thought
            about any moves. total_time is the time limit we cannot exceed.

            Returns target time, a non-negative float.
        """
        return decision_logic.set_target_time(self, total_time)

    def _get_time_taken(self, obvious:bool=False, human_filters:bool=True):
        """ Calculates the amount of time in total we should spend on a move.
            obvious is whether we made a quick obvious move.
            human_filters is whether we used human filters

            Returns time_taken : float
        """
        return decision_logic.get_time_taken(self, obvious=obvious, human_filters=human_filters)

    def _chosen_move_wc_loss(self, move_uci):
        """ Win-probability given up by the chosen move vs the engine's best.

            Prefers the deep narrow sharpness scan (multipv 5, no time cap):
            if the chosen move is one of its lines the loss is read directly;
            if it fell outside the top 5, the scan's spread is a lower bound
            on the loss (the move is worse than every scanned line). The
            full-width analysis is only a fallback estimate -- it is capped
            at 20ms, so its per-move evals are very noisy. Returns None if
            nothing can be read.
        """
        return decision_logic.chosen_move_wc_loss(self, move_uci)

    def _adjust_time_for_move_loss(self, move_uci, time_take):
        """ The hesitation before the mistake -- and its mirror, the decisive
            snap. Humans think longer in positions where they end up erring
            (difficulty consumes clock AND induces the error), giving a
            positive per-game correlation between move time and move loss.
            The engine's errors come from the human-probability sampling,
            independent of the decided think time, so the link is restored
            here: when the chosen move gives up real win probability, the
            already-decided think time is (sometimes) stretched; when it is
            clean, it is (sometimes) trimmed -- humans bang out moves they
            are sure of. The trim keeps the mean move time level despite the
            stretches. Not every mistake hesitates: snap blunders exist.

            Returns the adjusted time_take.
        """
        return decision_logic.adjust_time_for_move_loss(self, move_uci, time_take)

    def _set_mood(self):
        """ Given input information, we determine our mood which influences the rest of our
            calculations. The calculation of these moods should ideally not depend on engine
            analytics such as lucas analytics and should rely on more human heuristics
            (Material up/down, time situation etc). Moods can be the following, and roughly
            correspond to the following behaviours:

            Confident - Default mood. Plays move at normal speeds relative to the game phase
            Cocky - Plays moves faster and considers less moves in general in a situation.
                    Usually occurs when player is winning heavily in material and not under big threats.
            Cautious - Plays moves slower and considers more moves and ponders more.
                    Usually occurs in complex even positions.
            Tilted - Plays moves either really fast or takes one big think and considers less
                    moves. Happens when we have recently blundered some material,
                    or are losing so badly and close to resigning.
            Hurry - Plays moves faster, consider less moves and does more pondering
                    Occurs when we are in time trouble.
            Flagging - Plays moves faster, considers less sometimes or is cautious.
                    Occurs when we have a lot more time than opponent and they are in time
                    trouble.
        """
        return mood_manager.set_mood(self)


    def get_premove(self, board:chess.Board, side:bool, takeback_only:bool=False):
        """ Given a position which is not our turn, using only computer evaluations return
            a premove which we may make. The nature of this function is so that it
            may be called to spot immediate takebacks, and also be used in last second
            time scramble situations. Side is the side which we are on.

            If takeback_only is True, then we only return a premove if we found a
            takeback premove, otherwise we return None.

            Returns a move_uci string.
        """
        return premover.get_premove(self, board, side, takeback_only=takeback_only)

    def get_own_plan_premove(self, board: chess.Board, side: bool,
                             deadline: Optional[float] = None) -> Optional[str]:
        """Own-plan (non-capture) premove for both-sides low-clock scrambles."""
        return premover.get_own_plan_premove(self, board, side, deadline=deadline)

    def get_follow_on_premove(self, board: chess.Board, info_dic: Optional[dict] = None,
                              consecutive_count: int = 1,
                              time_budget: Optional[float] = None) -> Optional[str]:
        """Compute a follow-on premove while it is the opponent's turn after our
        previous premove fired (fast, time-boxed path with no full analytics
        recalculation)."""
        return premover.get_follow_on_premove(
            self, board, info_dic=info_dic, consecutive_count=consecutive_count,
            time_budget=time_budget,
        )

    def _own_time_or_none(self):
        """ Our latest clock reading, or None before the first update. """
        return ponderer.own_time_or_none(self)

    def stockfish_ponder(self, board:chess.Board, time_allowed : float, ponder_width:int, use_ponder:bool = False, root_moves:Optional[list]= None):
        """ Given a board position that is not our side turn, we ponder moves using
            stockfish and return a dictionary with has key board_fen and value uci.
            This method is much faster than self.ponder()

        """
        return ponderer.stockfish_ponder(self, board, time_allowed, ponder_width, use_ponder=use_ponder, root_moves=root_moves)

    def ponder(self, board: chess.Board, time_allowed : float, search_width : int, time_per_position : float = 0.1, prev_board:Optional[chess.Board] = None, ponder_width: Optional[int] = None, use_ponder:bool=False, fens_chain: Optional[list] = None):
        """ Given a board position that is not our (side) turn, we ponder possible moves
            and return a dictionary which has key board_fen (so position only), and value uci in response.
            Time allowed represents how much we may ponder. Time per position is roughly
            the amount of time to form probabilies and alter them.

            Returns a dictionary with key board_fen and value move_uci response
        """
        return ponderer.ponder(self, board, time_allowed, search_width, time_per_position=time_per_position, prev_board=prev_board, ponder_width=ponder_width, use_ponder=use_ponder, fens_chain=fens_chain)

    def _check_opp_blunder(self):
        """ Check from last couple of positions whether opponent has made a blunder on the
            last move, and did so by hanging a valuable piece.

            Returns None. We only update the self.opp_just_blundered variable
        """
        return mood_manager.check_opp_blunder(self)
    
    def make_move(self, log:bool=True, seed:Optional[int]=None):
        """ This is the main function for prompting a move output from the engine. 

            Returns a dictionary with the following outputs:
                - move_made: uci string of move made
                - time_take: time taken to execute the move, excludes the time in processing the move
                - premove: (Optional) A premove to make immediately after
                - ponder_dic: (Optional) A dictionary of responses representing pre-thought out lines 
                        that we can respond quickly by without needing to consult the engine again.
                        This entry tends to get returned when we have had long think time for
                        our move.
        """
        # First establish the a random seed for random, numpy and torch for reproducibility and write it to the log
        if seed is None:
            random_seed = np.random.randint(0, 1000000)
        else:
            random_seed = seed
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        self.log += "Random seed for numpy and torch set to {} \n".format(random_seed)
        if log == True:
            self._write_log()
        
        move_start = time.time()
        self.last_move_probs = None
        return_dic: dict[str, Any] = {}
        self.log += "Make move function called. \n"

        # Opening-book fast path (armed in update_info, which skipped the
        # analytics scans for this move). Return the memorised move straight
        # away, priced like an obvious move -- that branch of _get_time_taken
        # reads no analytics, which is exactly why it is safe here.
        #
        # Everything below is deliberately skipped: check_obvious_move (a real
        # blunder takes the game out of book -- 0 of 822 measured book hits had
        # a hanging queen or rook), the opponent-blunder check, and the
        # premove/ponder preparation. The last of those is a real cost and the
        # sweep measures it.
        if self.book_fast_move is not None:
            return_dic["move_made"] = self.book_fast_move
            return_dic["time_take"] = self._get_time_taken(obvious=True, human_filters=False)
            return_dic["book_fast"] = True
            # Refill the premove channel on the way out. Without this the fast
            # path starves the very queue it competes with -- it returns before
            # the normal premove/ponder preparation, and a smoke test measured
            # premove volume falling 14.0% -> 5.8% once it was enabled.
            after_board = self.current_board.copy()
            after_board.push(chess.Move.from_uci(self.book_fast_move))
            side = self.input_info["side"]
            premove = None
            own_plan_channel = (
                is_time_scramble_frenzy(self)
                or is_ultrabullet_time_control(self)
            )
            if own_plan_channel:
                # Prefer the robust own-plan reply over a book premove that
                # only fires if the opponent plays the predicted book move;
                # fall back to the book/reactive search when own-plan has no
                # safe candidate.
                premove = self.get_own_plan_premove(after_board, side)
                if premove is not None:
                    self.log += "Opening book fast path queuing own-plan premove {}. \n".format(
                        premove)
            if premove is None:
                book_pm = opening_book.book_premove(self, after_board)
                if book_pm is not None:
                    premove = book_pm[0]
                    self.log += "Opening book fast path queuing book premove {} (expecting {}). \n".format(
                        book_pm[0], book_pm[1])
                elif own_plan_channel:
                    premove = self.get_premove(after_board, side)
            return_dic["premove"] = premove
            return_dic["ponder_dic"] = None
            self.book_fast_move = None
            self.log += "Opening book fast path: playing {} in {} seconds without analysis. \n".format(
                return_dic["move_made"], return_dic["time_take"])
            if log == True:
                self._write_log()
            return return_dic


        # If analytics for the position hasn't been called, issue warning.
        if self.analytics_updated == False:
            self.log += "WARNING: calculating move with outdated analytics. Please run .calculate_analytics() function to update for the new information dict. \n"
        
        # We should check for obvious moves that don't require much thought
        obvious_move_start = time.time()
        obvious_move, obvious_move_found = self.check_obvious_move()
        obvious_move_end= time.time()
        self.log += "Obvious move check performed in {} seconds. \n".format(obvious_move_end-obvious_move_start)

        # Check whether the opponent's last move hung material -- this has
        # to run before _get_time_taken (below), which is what actually
        # reacts to it by doubling the think time ("act startled"). It used
        # to run at the very end of make_move, by which point this move's
        # time was already decided, so it could only ever affect the
        # *next* move's pacing instead of this one.
        opp_blunder_check_start = time.time()
        self.log += "Checking for opponent blunders. \n"
        self._check_opp_blunder()
        opp_blunder_check_end = time.time()
        self.log += "Opponent blunder check took {} seconds. \n".format(opp_blunder_check_end - opp_blunder_check_start)
        if log == True:
            self._write_log()
        if obvious_move_found == True:
            assert obvious_move is not None  # obvious_move_found guarantees a real move uci
            return_dic["move_made"] = obvious_move
            use_human_filters = False
            # Decide how much time we are going to spend (including thinking time)
            return_dic["time_take"] = self._get_time_taken(obvious=obvious_move_found, human_filters=use_human_filters)
        else:
            # Now need to decide base on information whether we are using strictly engine move
            # Or using human filters
            time_taken_start = time.time()
            self.log += "Deciding whether to use human filters. \n"
            use_human_filters = self._decide_human_filters()
            # Decide how much time we are going to spend (including thinking time)
            return_dic["time_take"] = self._get_time_taken(obvious=obvious_move_found, human_filters=use_human_filters)
            time_taken_end = time.time()
            self.log += "Get time taken function took {} seconds to evaluate. \n".format(time_taken_end - time_taken_start)
            if use_human_filters == True:
                human_start = time.time()
                self.log += "Using human filters. \n"
                # first let us decide how much time we shall try spend on the move
                # key word "try"
                total_time = return_dic["time_take"] # can't be more than decided max time
                target_time = self._set_target_time(total_time)
                return_dic["move_made"] = self.get_human_move(target_time=target_time)
                human_end = time.time()
                self.log += "Human move gotten in {} seconds. \n".format(human_end-human_start)
            else:
                self.log += "Not using human filters. \n"
                stockfish_start = time.time()
                return_dic["move_made"] = self.get_stockfish_move()
                stockfish_end = time.time()
                self.log += "Stockfish move gotten in {} seconds. \n".format(stockfish_end-stockfish_start)
            # Now that the move is known, restore the human link between
            # think time and move quality (hesitation before the mistake).
            return_dic["time_take"] = self._adjust_time_for_move_loss(
                return_dic["move_made"], return_dic["time_take"])

        if log == True:
            self._write_log()

        # If we are in a hurry, and our time is absolutely low then we also return 
        # a premove for the next move.
        # If we are not in a hurry, look for takeback premoves
        # Sometimes if the time control is bullet, and we are in the opening, we
        # may also premove with some probability
        own_time = max(self.input_info["self_clock_times"][-1],1)
        after_board = self.current_board.copy()
        after_board.push_uci(return_dic["move_made"])
        if after_board.outcome() is None:
            self_initial_time = self.input_info["self_initial_time"]
            premove_start = time.time()
            # Probability of searching for a *full* premove (anticipating the
            # opponent's reply), by situation; anything else falls back to the
            # takeback-only search. Both are scaled by this game's premove
            # propensity (see _sample_game_character): an eager game premoves
            # more of everything, a reluctant game sometimes doesn't even
            # queue the obvious takeback.
            # Per-game premove propensity with Elo confidence scaling and the
            # scramble-channel floor (< FLAG_RACE_TIME); see premover.py. The
            # style draw still varies ordinary play, but a reluctant game must
            # not starve the scramble/flag-race channel.
            premove_sf = premover.effective_premove_sf(self)
            premove_chosen = False
            in_scramble = is_time_scramble_frenzy(self)
            use_own_plan_channel = (
                in_scramble or is_ultrabullet_time_control(self)
            )
            if use_own_plan_channel:
                # Both-clocks-low scramble and ordinary fast-game play share
                # the own-plan-first channel: it queues a quiet move that stays
                # legal across most opponent replies, so the premove queue is
                # refilled after every move instead of going dark after the
                # opening until the scramble.
                if in_scramble:
                    pm_prob = min(
                        SCRAMBLE_FULL_PREMOVE_PROB
                        * max(premove_sf, SCRAMBLE_PREMOVE_PROPENSITY_FLOOR),
                        0.98,
                    )
                else:
                    pm_prob = min(
                        ULTRABULLET_OWN_PLAN_PREMOVE_PROB
                        * max(premove_sf, ULTRABULLET_PREMOVE_PROPENSITY_FLOOR),
                        0.98,
                    )
                own_plan_pm = None
                if np.random.random() < pm_prob:
                    own_plan_pm = self.get_own_plan_premove(
                        after_board, self.input_info["side"]
                    )
                if own_plan_pm is not None:
                    return_dic["premove"] = own_plan_pm
                    premove_chosen = True
                elif np.random.random() < pm_prob:
                    # Fallback to the reactive search if no own-plan premove
                    # is safe/robust on this position.
                    return_dic["premove"] = self.get_premove(
                        after_board, self.input_info["side"]
                    )
                    premove_chosen = True
                elif np.random.random() < max(premove_sf, TAKEBACK_PREMOVE_MIN_SEARCH_PROB):
                    return_dic["premove"] = self.get_premove(
                        after_board, self.input_info["side"], takeback_only=True
                    )
                    premove_chosen = True
            else:
                # Non-UltraBullet controls keep the original opening/hurry
                # premove gates; only UltraBullet extends the scramble-style
                # channel through the whole game.
                if self.mood == "hurry" and own_time < 20:
                    full_premove_prob = 0.3*self_initial_time/(own_time + 0.3*self_initial_time)
                elif self_initial_time <= 60 and phase_of_game(self.current_board) == "opening":
                    full_premove_prob = 0.55
                else:
                    full_premove_prob = 0.0
                if np.random.random() < min(full_premove_prob * premove_sf, 0.98):
                    return_dic["premove"] = self.get_premove(after_board, self.input_info["side"])
                    premove_chosen = True
                elif np.random.random() < max(premove_sf, TAKEBACK_PREMOVE_MIN_SEARCH_PROB):
                    # look for takeback premoves only; cheap and safe enough to
                    # keep a probability floor even in reluctant-premove games
                    return_dic["premove"] = self.get_premove(
                        after_board, self.input_info["side"], takeback_only=True
                    )
                    premove_chosen = True
            if not premove_chosen:
                return_dic["premove"] = None
                self.log += "Skipped premove search this move (premove propensity {:.2f}, takeback floor {:.2f}). \n".format(
                    premove_sf, TAKEBACK_PREMOVE_MIN_SEARCH_PROB)
            premove_end = time.time()
            self.log += "Premove search took {} seconds. \n".format(premove_end-premove_start)
        else:
            return_dic["premove"] = None
        
        self.log += "Gotten premove: {} \n".format(return_dic["premove"])
        if log == True:
            self._write_log()
        
        move_end = time.time()
        if log == True:
            self._write_log()
        # If we have extra time than that of alloted then we may do some pondering for the position after our move
        time_spent = move_end - move_start
        
        time_per_position = self.ponder_time_per_position # nominal cost per ponder position (see search_constants); per-instance for the ponder-width sweep
        time_left = return_dic["time_take"] - time_spent
        search_width = self._decide_breadth(time_left) # this is slightly incorrect, but close enough
        if time_left > time_per_position*search_width * 1.15:
            self.log += "Have enough time to ponder for he next position. Time taken so far: {} \n".format(time_spent)
            ponder_start = time.time()
            if self._effective_human_search_mode() == "myopic_tree":
                max_p = self.game_ponder_width if self.game_ponder_width is not None else (3 if (self.input_info.get("self_initial_time") or 60) <= 180 else 4)
                if max_p <= 0:
                    ponder_dic = None
                else:
                    vars_allowed = max(1, int((time_left / 1.15) / max(time_per_position, 1e-3)))
                    p_width = 1
                    for i in range(max_p):
                        cand_w = max_p - i
                        if round(vars_allowed / max(cand_w * max(search_width, 1), 1)) >= 2:
                            p_width = cand_w
                            break
                    ponder_dic = human_search.human_fast_ponder(
                        self, after_board, max_opp_replies=min(p_width, 4),
                        fens_chain=self.current_fen_chain() + [after_board.fen()],
                        myopic=True,
                    )
            else:
                ponder_dic = self.ponder(after_board, time_left/1.15, search_width, time_per_position=time_per_position, prev_board=self.current_board.copy(), fens_chain=self.current_fen_chain() + [after_board.fen()])
            ponder_end = time.time()
            self.log += "Took {} seconds for pondering. \n".format(ponder_end - ponder_start)
        elif own_time > FAST_PONDER_MIN_CLOCK and (self.game_ponder_width or 0) > FAST_PONDER_WIDTH_OFFSET:
            fast_width = min((self.game_ponder_width or 0) - FAST_PONDER_WIDTH_OFFSET,
                             FAST_PONDER_MAX_WIDTH)
            ponder_start = time.time()
            if self._effective_human_search_mode() in ("recalibrated", "myopic_tree"):
                ponder_dic = human_search.human_fast_ponder(
                    self, after_board, max_opp_replies=fast_width,
                    fens_chain=self.current_fen_chain() + [after_board.fen()],
                    myopic=(self._effective_human_search_mode() == "myopic_tree"),
                )
            else:
                ponder_dic = self.stockfish_ponder(after_board, FAST_PONDER_TIME_ALLOWED,
                                                   fast_width, use_ponder=True)
            ponder_end = time.time()
            self.log += "Quick-pondered (width {}) in {:.3f}s after brisk move. \n".format(
                fast_width, ponder_end - ponder_start)
        else:
            self.log += "Do not have enough time to ponder for he next position. Time taken so far: {} \n".format(time_spent)
            ponder_dic = None

        # If ponder dic is not None, for every position in ponder dic, also see if there is a premove we can make
        if ponder_dic is not None:
            return_ponder_dic = {}
            for _idx, (board_fen, response_move_uci) in enumerate(ponder_dic.items()):
                is_primary = (_idx == 0)
                b = chess.Board()
                b.set_board_fen(board_fen)
                b.turn = self.input_info["side"]
                # push response move uci to the board, but first check if it is legal
                if chess.Move.from_uci(response_move_uci) in b.legal_moves:
                    b.push_uci(response_move_uci)
                    # get premove for the board -- gated by this game's premove
                    # propensity with the same takeback-search floor as the
                    # direct premove searches above
                    ponder_premove_sf = self.game_premove_sf if self.game_premove_sf is not None else 1.0
                    if own_time < FLAG_RACE_TIME:
                        ponder_premove_sf = max(ponder_premove_sf, SCRAMBLE_PREMOVE_PROPENSITY_FLOOR)
                    if np.random.random() < max(ponder_premove_sf, TAKEBACK_PREMOVE_MIN_SEARCH_PROB):
                        premove = self.get_premove(b, self.input_info["side"], takeback_only=True)
                    else:
                        premove = None
                    if premove is not None:
                        return_ponder_dic[board_fen] = {"move":response_move_uci, "premove":premove, "primary": is_primary}
                    else:
                        return_ponder_dic[board_fen] = {"move":response_move_uci, "premove":None, "primary": is_primary}
                else:
                    # no premove for this position
                    return_ponder_dic[board_fen] = {"move":response_move_uci, "premove":None, "primary": is_primary}                
        else:
            return_ponder_dic = None

        return_dic["ponder_dic"] = return_ponder_dic
        
        if log == True:
            self._write_log()
        self.log += "Returning return dic with all of our engine's calculations: \n"
        self.log += "{} \n".format(return_dic)
        # Targeted console output
        print(f"[ENGINE] Final output: {return_dic}")
        
        # log our calculating information for this move
        if log == True:
            self._write_log()
        
        return return_dic

    def close_engines(self):
        """Close all Stockfish engine instances (idempotent)."""
        for eng in (
            getattr(self, "stockfish_engine", None),
            getattr(self, "ponder_stockfish_engine", None),
            getattr(getattr(self, "stockfish_scorer", None), "engine", None),
        ):
            if eng is None:
                continue
            try:
                eng.quit()
            except Exception:
                pass
        prob_model = getattr(self, "prob_model", None)
        if prob_model is not None:
            try:
                prob_model.close()
            except Exception:
                pass

if __name__ == "__main__":
    engine = Engine(playing_level=3)    
    # b = chess.Board("3r2k1/3r1p1p/PQ2p1p1/8/5q2/2P2N2/1P3PP1/R3K2R w KQ - 1 24")
    input_dic ={'fens': ['r2qk2r/pp3ppp/2p1pn2/4n3/1bPP4/P1N5/1P2QPPP/R1B2RK1 b kq - 1 12', 'r2qk2r/pp3ppp/2p1pn2/4n3/2PP4/P1b5/1P2QPPP/R1B2RK1 w kq - 0 13', 'r2qk2r/pp3ppp/2p1pn2/4P3/2P5/P1b5/1P2QPPP/R1B2RK1 b kq - 0 13', 'r2qk2r/pp3ppp/2p1pn2/4b3/2P5/P7/1P2QPPP/R1B2RK1 w kq - 0 14', 'r2qk2r/pp3ppp/2p1pn2/4Q3/2P5/P7/1P3PPP/R1B2RK1 b kq - 0 14', 'r2q1rk1/pp3ppp/2p1pn2/4Q3/2P5/P7/1P3PPP/R1B2RK1 w - - 1 15', 'r2q1rk1/pp3ppp/2p1pn2/4Q1B1/2P5/P7/1P3PPP/R4RK1 b - - 2 15', 'rq3rk1/pp3ppp/2p1pn2/4Q1B1/2P5/P7/1P3PPP/R4RK1 w - - 3 16'], 'self_clock_times': [55, 55, 54, 53, 50, 49, 41, 40], 'opp_clock_times': [57, 57, 56, 55, 54, 51, 50, 48], 'last_moves': ['b4c3', 'd4e5', 'c3e5', 'e2e5', 'e8g8', 'c1g5', 'd8b8'], 'side': True, 'self_initial_time': 60, 'opp_initial_time': 60, 'opp_rating': 2543, 'self_rating': 2560}
    start = time.time()
    engine.update_info(input_dic)
    # Set random seeds for reproducibility
    random_seed = 743825
    print(engine.make_move(log=False, seed=random_seed))
    end = time.time()
    
    print("Engine log contents:")
    print(engine.log)
    print("finished in {} seconds".format(end-start))
    
    # Clean up the engine processes
    print("Closing engine instances")
    engine.stockfish_scorer.engine.quit()
    engine.ponder_stockfish_engine.quit()
    engine.stockfish_engine.quit()
