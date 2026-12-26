"""Search-breadth and move-time pacing, extracted verbatim from engine.Engine.

decide_breadth picks how many root moves to consider; set_target_time and
get_time_taken decide how long to spend on the move (the sharpness-driven
"complicated position" envelope, the intuition gate, per-game pace/mood
scaling, and reflective/rating-based pacing); chosen_move_wc_loss and
adjust_time_for_move_loss are the hesitation-before-the-mistake /
decisive-snap pass applied after the move is chosen. move_time_budget and
move_time_cap sit under all of it: whatever the multipliers ask for, one move
may not spend more than a few times its even share of the remaining clock.

Sixth slice of the engine.py strangler-fig extraction (see
testing/engine_parity/ for the regression harness) -- the single biggest
behavioural gap in the old abandoned tree, which had none of the
sharpness/intuition-gate/per-game-character pacing added since. Verbatim
move (self -> engine), no interface redesign.
"""
import math

import chess
import numpy as np

from common.board_information import phase_of_game, king_danger, min_maj_pieces
from common.tc_profiles import apply_envelope, resolve_tc
from common.search_constants import (
    BREADTH_TIME_BONUS_TIERS, EFF_MOB_TACTICAL_CUTOFF, EFF_MOB_FORCED_CUTOFF,
    KING_DANGER_THRESHOLD, KING_DANGER_BREADTH_BONUS, TACTICAL_MIDGAME_BREADTH_DELTA,
    ENDGAME_LOW_MOB_BREADTH_FLOOR, ENDGAME_LOW_MOB_BREADTH_BONUS,
    ENDGAME_BREADTH_FLOOR, ENDGAME_BREADTH_BONUS, STANDARD_BREADTH_DELTA,
    STANDARD_BREADTH_FLOOR, MOOD_BREADTH_DELTAS, MODERATE_SHARPNESS_LO,
    MODERATE_SHARPNESS_HI,
)
from common.constants import (
    PACE_SCALE,
    MISTAKE_HESITATION_WC_LOSS, MISTAKE_HESITATION_PROB,
    MISTAKE_HESITATION_RANGE, MISTAKE_HESITATION_MIN_TIME,
    MISTAKE_SNAP_WC_LOSS, MISTAKE_SNAP_PROB, MISTAKE_SNAP_RANGE,
    COMPLEXITY_ENTROPY_CENTER, COMPLEXITY_ENTROPY_SLOPE,
    COMPLEXITY_ENTROPY_BOUNDS,
    INSTINCT_OVERRIDE_CENTER, INSTINCT_OVERRIDE_SLOPE,
    INSTINCT_OVERRIDE_BOUNDS,
    PACING_INERTIA_STRENGTH, PACING_INERTIA_BOUNDS, PACING_INERTIA_MIN_TIME,
    OPENING_PACE_MIDGAME_FRACTION, OPENING_PACE_RAMP_START_PLY,
    OPENING_PACE_RAMP_END_PLY,
    SHORT_TC_PACE_MAX_SECONDS, SHORT_TC_BASE_TIME_SCALE,
    SHORT_TC_OPENING_MAX_PLY, SHORT_TC_OPENING_BASE_TIME_SCALE,
    OPP_BLUNDER_STARTLE_MULTIPLIER, OPP_BLUNDER_STARTLE_MULTIPLIER_LOW_TIME,
    OPP_BLUNDER_STARTLE_LOW_TIME_THRESHOLD,
    CLOCK_BUDGET_TOTAL_MOVES, CLOCK_BUDGET_MIN_MOVES_LEFT,
    CLOCK_BUDGET_MAX_MULTIPLE, CLOCK_BUDGET_REFERENCE_TIME,
    CLOCK_BUDGET_SHORT_TC_EXPONENT,
)


def decide_breadth(engine, total_time=None):
    """ Given our current board information and amount of time, decide how many of our human moves
        to consider and pass onto the engine.

        Returns integer
    """
    base_no = engine.playing_level
    if total_time is not None:
        for time_threshold, bonus in BREADTH_TIME_BONUS_TIERS:
            if total_time > time_threshold:
                base_no += bonus
                break

    # Floor applied at the very end, after the sharpness/phase/mood
    # adjustments below. Defaults to 1 (tactical/forced branches are allowed
    # to narrow all the way down -- tunnel vision on a near-forced move is
    # realistic, and a careless mood stacking on top of that is too). Only
    # the "plenty of good moves" branch raises it: a flat, non-critical
    # position is exactly the case where a human still glances at a second
    # candidate, and that shouldn't be undoable by mood alone -- a `cocky`
    # read (which can fire on a big time cushion alone, independent of
    # whether the position is actually good) was observed collapsing this
    # branch's floor-2 back down to a single, uncompared root move.
    floor = 1

    game_phase = phase_of_game(engine.current_board)
    king_dang = king_danger(engine.current_board, engine.input_info["side"], game_phase)
    eff_mob = engine.lucas_analytics["eff_mob"]
    if eff_mob < EFF_MOB_TACTICAL_CUTOFF:
        # Either the best move is obvious (e.g. a takeback, mate in one) or
        # there is a tactic involved. Decrease search width to mimic human
        # behaviour in tactics under pressure
        if king_dang > KING_DANGER_THRESHOLD:
            # king is in danger, need to pay attention
            no_moves = base_no + KING_DANGER_BREADTH_BONUS
        elif eff_mob > EFF_MOB_FORCED_CUTOFF and game_phase == "midgame":
            no_moves = max(base_no + TACTICAL_MIDGAME_BREADTH_DELTA, 1)
        elif game_phase == "endgame":
            no_moves = max(ENDGAME_LOW_MOB_BREADTH_FLOOR, base_no + ENDGAME_LOW_MOB_BREADTH_BONUS)
        else:
            no_moves = max(base_no, 1)
    else:
        # There are plenty of good moves, search wide so close the game out effectively
        if game_phase == 'endgame' and king_dang < KING_DANGER_THRESHOLD:
            no_moves = max(ENDGAME_BREADTH_FLOOR, base_no + ENDGAME_BREADTH_BONUS)
        elif king_dang > KING_DANGER_THRESHOLD:
            # king is in danger, need to pay attention
            no_moves = base_no + KING_DANGER_BREADTH_BONUS
        else:
            # not in the endgame, lots of good moves
            no_moves = max(base_no + STANDARD_BREADTH_DELTA, STANDARD_BREADTH_FLOOR)
            floor = STANDARD_BREADTH_FLOOR

    # Real eval-stakes but no single forced answer: neither the quiet-position
    # time cut nor the sharp-position king-danger/tactical/intuition-gate
    # treatment reaches this band, and it's the band the bucketed
    # human-likeness diagnostic showed diverging most from human play (see
    # search_constants.py). Bonus applied flat on top of whichever
    # eff_mob/king-danger branch fired above.
    sharpness = engine.sharpness
    if sharpness is not None and MODERATE_SHARPNESS_LO <= sharpness < MODERATE_SHARPNESS_HI:
        no_moves += engine.moderate_sharpness_breadth_bonus
        engine.log += "Moderate sharpness ({:.3f}): breadth bonus +{} \n".format(
            sharpness, engine.moderate_sharpness_breadth_bonus)

    # Per-phase strength dial (see OPENING_BREADTH_STRENGTH_BONUS /
    # MIDGAME_BREADTH_STRENGTH_BONUS in search_constants.py): widening
    # breadth is close to a monotonic strength increase since it's the NN
    # ranking, not engine search, that gates which moves ever get a real
    # eval -- scoped to opening/midgame only per the human elo-progression
    # data (endgame shows no rating-driven improvement, so it's left alone).
    if game_phase == "opening":
        no_moves += engine.opening_breadth_strength_bonus
        if engine.opening_breadth_strength_bonus:
            engine.log += "Opening phase: breadth strength bonus +{} \n".format(
                engine.opening_breadth_strength_bonus)
    elif game_phase == "midgame":
        no_moves += engine.midgame_breadth_strength_bonus
        if engine.midgame_breadth_strength_bonus:
            engine.log += "Midgame phase: breadth strength bonus +{} \n".format(
                engine.midgame_breadth_strength_bonus)

    # Now for mood dependent logic
    no_moves = max(no_moves + MOOD_BREADTH_DELTAS.get(engine.mood, 0), floor)

    engine.log += "Calculated number of root moves in current position: {} \n".format(no_moves)
    return no_moves


def move_time_budget(engine):
    """ The even share of our remaining clock for a single move, in seconds.

        The game is assumed to last CLOCK_BUDGET_TOTAL_MOVES full moves, with
        never fewer than CLOCK_BUDGET_MIN_MOVES_LEFT still to play, so the
        budget keeps shrinking as the clock drains but cannot collapse to
        nothing in a long game.

        Returns a positive float.
    """
    own_time = max(engine.input_info["self_clock_times"][-1], 1)
    moves_played = engine.current_board.fullmove_number
    moves_left = max(CLOCK_BUDGET_MIN_MOVES_LEFT,
                     CLOCK_BUDGET_TOTAL_MOVES - moves_played)
    return own_time / moves_left


def move_time_budget_multiple(engine):
    """ How many times its even share of the remaining clock one move may
        spend.

        Equals CLOCK_BUDGET_MAX_MULTIPLE (4.0) at >= CLOCK_BUDGET_REFERENCE_TIME
        (180s, where it was fitted), and scales up sublinearly at shorter
        clocks (~10.2x at 60+0) so 1+0 bullet keeps its human 8-14s single-move
        deep-think tail instead of shearing off at ~5s.

        Uses the pre-berserk base clock when known: a berserked 3+0 has a 90s
        effective clock, but it is still a 180s control and must keep the 4x
        cap rather than being treated like a short bullet control (which gave
        a 6.87x cap and let single moves eat 12-14s of a 90s clock).
    """
    base_time = engine.input_info.get("base_initial_time")
    if not base_time:
        base_time = engine.input_info["self_initial_time"]
    initial_time = max(float(base_time), 1.0)
    scale = max(1.0, (CLOCK_BUDGET_REFERENCE_TIME / initial_time) ** CLOCK_BUDGET_SHORT_TC_EXPONENT)
    return CLOCK_BUDGET_MAX_MULTIPLE * scale


def move_time_cap(engine):
    """ The most time a single move may take, in seconds.

        Two ceilings, whichever is tighter. The absolute one (never spend
        more than 70% of what is on the clock) is the original clamp; on its
        own it is far too loose at anything longer than bullet, since with a
        full 3+0 clock it permits a 127-second move and so never binds until
        the game is already lost on time. The second is the per-move budget,
        overspendable by move_time_budget_multiple: a long think stays a long
        think, but one move cannot eat a whole phase of the game.

        Every path that decides a think time goes through here, including the
        hesitation stretch applied after the move is chosen.
    """
    own_time = max(engine.input_info["self_clock_times"][-1], 1)
    absolute = own_time * 0.7 + 1
    return min(absolute, move_time_budget(engine) * move_time_budget_multiple(engine))


def set_target_time(engine, total_time):
    """ Given we are using human approaches to decide the move, we set and initial
        target time which we try to compute our human move. This is supposedly a
        reflection of how hurredly the player is before they've even thought
        about any moves. total_time is the time limit we cannot exceed.

        Returns target time, a non-negative float.
    """
    # self_initial_time = engine.input_info["self_initial_time"]
    # own_time = max(engine.input_info["self_clock_times"][-1],1)

    # base_time = max(0.6*QUICKNESS*self_initial_time**1.1/(100 + self_initial_time**0.7), 0.1)

    # # if we are in hurry mode (i.e. we are in low time), then we adjust our base
    # # time accordingly
    # mood_sf_dic = {"confident": 1,
    #                 "cocky": 0.6,
    #                 "cautious": 1.6,
    #                 "tilted": 0.4,
    #                 "hurry": (own_time/self_initial_time)**0.7,
    #                 "flagging": 0.8}

    # # we need to leverage information from lucas analytics
    # activity = engine.lucas_analytics["activity"]
    # activity_sf = ((activity+12)/25)**0.4

    # target_time = base_time * activity_sf * mood_sf_dic[engine.mood]
    # while target_time > total_time*0.9: # cannot exceed total time
    #     target_time /= 1.2

    # # likewise if the human consider time is too low
    # while target_time < total_time*0.5:
    #     target_time *= 1.2

    # Base entirely on max achievable time for greatest human calculation depth
    if total_time <= 1:
        # then we would never have enough time to ponder anyway, so human evaluation takes up majority.
        target_time = total_time*0.8
    elif total_time <= 2.5:
        # grey area where we have a bit of time but not too much time to ponder.
        ratio = 0.6*(total_time-1) + 0.8*(2-total_time)
        target_time = ratio*total_time
    else:
        # maximum amount of human time capped, use rest for ponder
        target_time = total_time*0.6

    engine.log += "Decided target time for human evaluation to be: {} \n".format(target_time)
    return max(target_time,0.1)


def _opening_midgame_ramp_weight(board: chess.Board) -> float:
    """Smooth [0, 1] opening->midgame pacing weight combining ply and board development."""
    ply = board.ply()
    mm = min_maj_pieces(board)
    if ply >= OPENING_PACE_RAMP_END_PLY or mm < 10:
        return 1.0
    span = max(OPENING_PACE_RAMP_END_PLY - OPENING_PACE_RAMP_START_PLY, 1)
    w_ply = min(1.0, max(0.0, (ply - OPENING_PACE_RAMP_START_PLY) / span))
    white_br = sum(1 for sq in chess.SquareSet(chess.BB_RANK_1) if board.color_at(sq) == chess.WHITE)
    black_br = sum(1 for sq in chess.SquareSet(chess.BB_RANK_8) if board.color_at(sq) == chess.BLACK)
    dev_score = (8 - white_br) + (8 - black_br) + 2 * max(0, 14 - mm)
    w_board = min(1.0, max(0.0, (dev_score - 2.0) / 8.0))
    return min(1.0, max(0.0, 0.65 * w_ply + 0.35 * w_board))


def get_time_taken(engine, obvious=False, human_filters=True):
    """ Calculates the amount of time in total we should spend on a move.
        obvious is whether we made a quick obvious move.
        human_filters is whether we used human filters

        Returns time_taken : float
    """
    engine.log += "Deciding time taken to make the move from receiving input. \n"
    self_initial_time = engine.input_info["self_initial_time"]
    base_time = max(engine.quickness*self_initial_time**1.1/(100 + self_initial_time**0.7),0.1)
    if self_initial_time <= SHORT_TC_PACE_MAX_SECONDS:
        base_time *= SHORT_TC_BASE_TIME_SCALE
        engine.log += "Short-TC base pace scale x{:.2f} -> {} \n".format(
            SHORT_TC_BASE_TIME_SCALE, base_time)
    engine.log += "Initial base time without calculations: {} \n".format(base_time)
    # we move faster depending on whether we are proportionally behind on time
    # or move slower if we are ahead
    own_time = max(engine.input_info["self_clock_times"][-1],1)
    opp_time = max(engine.input_info["opp_clock_times"][-1],1)
    base_time *= (own_time/opp_time)**(10/self_initial_time)
    engine.log += "Base time after relative time vs opponent: {} \n".format(base_time)

    obvious_sf = 0.2
    # default value for time_taken
    time_taken = 1.0
    if obvious == True:
        # if we have made obvious move, we don't need to take much time
        time_taken = base_time * obvious_sf * (1 + np.random.uniform(-0.5, 0.5))
        time_taken *= PACE_SCALE
        if getattr(engine, "opponent_just_blundered", False) is True:
            startle_mult = (
                OPP_BLUNDER_STARTLE_MULTIPLIER_LOW_TIME
                if own_time < OPP_BLUNDER_STARTLE_LOW_TIME_THRESHOLD
                else OPP_BLUNDER_STARTLE_MULTIPLIER
            )
            time_taken *= startle_mult
            engine.log += "Obvious move after opponent blunder: applying startle multiplier x{}. \n".format(
                startle_mult
            )
        engine.log += "We have made obvious mode, so move quickly in {} seconds. \n".format(time_taken)
        return time_taken
    elif human_filters == True:
        # we have used human probabilities calculation.
        # our main analysis is for this case
        game_phase = phase_of_game(engine.current_board)
        # Phase envelopes live in common/tc_profiles.py, keyed by initial
        # clock: the 60+0 shape is wrong at longer controls because the
        # opening form compresses toward a constant while the midgame scales.
        # An unfitted control resolves to LEGACY, i.e. exactly this file's
        # previous arithmetic.
        _tc = resolve_tc(self_initial_time)
        if game_phase == "endgame" or _tc.fitted_at is not None:
            base_time = apply_envelope(_tc, base_time, game_phase, self_initial_time)
            engine.log += "Phase envelope: {} profile ({}) \n".format(
                game_phase, _tc.label)
        else:
            mid_base = apply_envelope(_tc, base_time, "midgame", self_initial_time)
            w_mid = _opening_midgame_ramp_weight(engine.current_board)
            open_base = mid_base * OPENING_PACE_MIDGAME_FRACTION
            base_time = open_base + w_mid * (mid_base - open_base)
            engine.log += "Phase envelope: {} smooth ramp w_mid={:.2f} ({}) \n".format(
                game_phase, w_mid, _tc.label)

        engine.log += "Base time after game phase analysis: {} \n".format(base_time)

        # Short controls: keep the opening snappy even when quickness is set
        # for a human-paced middlegame. Only applies through the early
        # development plies, so non-opening moves keep the slow quickness.
        if (self_initial_time <= SHORT_TC_PACE_MAX_SECONDS
                and engine.current_board.ply() <= SHORT_TC_OPENING_MAX_PLY):
            base_time *= SHORT_TC_OPENING_BASE_TIME_SCALE
            engine.log += (
                "Short-TC opening pace scale x{:.2f} -> {} \n"
            ).format(SHORT_TC_OPENING_BASE_TIME_SCALE, base_time)

        # The sharper (more critical) the position, the more we think.
        # "Complicated position" is defined by eval-stakes -- the spread in
        # win-probability across the plausible moves (engine.sharpness) --
        # rather than the structural Lucas activity/eff_mob it used to key
        # off. The scaling envelope is unchanged: sharpness is mapped onto
        # the same ((x+12)/25)**0.4 curve, with the "critical position"
        # threshold (0.25) sitting at the neutral point (multiplier 1.0),
        # so the range of delay outputs is the same -- only the trigger
        # changed.
        sharpness = engine.sharpness if engine.sharpness is not None else 0.25

        # Intuition gate: a human does NOT deep-think every critical
        # position -- often they trust intuition and snap the move out,
        # especially to avoid burning the clock. So in a sharp position we
        # only apply the slow-down some of the time; the rest of the time we
        # skip the boost and play quickly. The gating probability is a
        # per-game draw (see _sample_game_character, mean 0.65): a
        # trust-the-gut game snaps most sharp positions, a grinding game
        # genuinely thinks on most of them (which the mood branch then
        # thins further). Prevents the bot from reliably over-thinking
        # sharp positions and falling behind on time.
        snap_gate = engine.game_snap_gate if engine.game_snap_gate is not None else 0.65
        # Sharp positions are not all alike. A position with ONE right answer
        # is something a strong player *recognises* and bangs out; one with
        # several near-equal tries is where they actually stop to choose. That
        # split widens with strength (instant rate in sharp-forced positions
        # +13.2pp from 2100-2299 to 2800+, vs +6.1pp in quiet), so the gate is
        # offset by ambiguity rather than keying on sharpness alone. Offsets
        # are additive on the per-game draw so this game's trust-the-gut vs
        # grinding character still shows through.
        ambiguity = engine.ambiguity
        if ambiguity == 1:
            snap_gate = min(1.0, snap_gate + engine.ambiguity_forced_snap_delta)
        elif ambiguity is not None and ambiguity >= 2:
            snap_gate = max(0.0, snap_gate - engine.ambiguity_messy_snap_delta)
        snap_in_sharp = (sharpness >= 0.25) and (np.random.random() < snap_gate)
        if snap_in_sharp:
            base_time *= 0.5
            engine.log += "Sharp position (sharpness={:.3f}, ambiguity={}) but snapping on intuition (gate {:.2f}); base_time *= 0.5 -> {} \n".format(
                sharpness, ambiguity, snap_gate, base_time)
            print(f"[ENGINE] Sharp position (sharpness={sharpness:.3f}, ambiguity={ambiguity}): snapping on intuition (no long think).")
        else:
            # The sharper (more critical) the position, the more we think.
            # "Complicated position" is defined by eval-stakes -- the spread
            # in win-probability across the plausible moves (engine.sharpness)
            # -- rather than the structural Lucas activity/eff_mob it used to
            # key off. The scaling envelope is unchanged: sharpness is mapped
            # onto the same ((x+12)/25)**0.4 curve, with the "critical
            # position" threshold (0.25) sitting at the neutral point
            # (multiplier 1.0), so the range of delay outputs is the same --
            # only the trigger changed.
            sharp_scaled = min(sharpness * 52, 25)
            sharpness_sf = ((sharp_scaled + 12) / 25) ** 0.4
            base_time *= sharpness_sf

            engine.log += "Base time after sharpness analysis (sharpness={:.3f}, multiplier={:.3f}): {} \n".format(
                sharpness, sharpness_sf, base_time)

            # When the plausible moves all keep roughly the same
            # win-probability (a flat, non-critical position), little is at
            # stake, so we think less -- the sharpness analogue of the old
            # "many good moves" cut.
            if sharpness < 0.10:
                base_time *= 0.7
                engine.log += "Base time after low-sharpness (flat position) analysis: {} \n".format(base_time)

        # If opponent has just blundered, then act startled. Still fires
        # under time pressure -- being startled doesn't switch off just
        # because the clock is low -- but the reaction is muted rather than
        # skipped outright (unlike MISTAKE_HESITATION/SNAP below).
        if engine.opponent_just_blundered == True:
            if own_time < OPP_BLUNDER_STARTLE_LOW_TIME_THRESHOLD:
                startle_multiplier = OPP_BLUNDER_STARTLE_MULTIPLIER_LOW_TIME
                engine.log += "Opponent has just blundered, but our clock is low ({:.1f}s left) -- acting only a little startled (x{}). \n".format(
                    own_time, startle_multiplier)
            else:
                startle_multiplier = OPP_BLUNDER_STARTLE_MULTIPLIER
                engine.log += "Opponent has just blundered, acting startled with longer think time (x{}). \n".format(startle_multiplier)
            base_time *= startle_multiplier

        # based on the time control, we have a higher end multiplier
        high_range_multiplier = self_initial_time**0.35/(60**0.35)

        # Now sort according to moods
        if engine.mood == "confident":
            # low variation, solid move times.
            if np.random.random() < 0.5: # then we have a quick low variation move
                time_taken = base_time * (0.6 + np.random.uniform(-0.3, 0.3))
            elif np.random.random() < 0.85: # medium low variation move
                time_taken = base_time * (1.0 + np.random.uniform(-0.3, 0.3))
            else:
                # slightly longer think, larger variation
                time_taken = base_time * (3.2 + np.random.uniform(-0.7, 1.0)) * high_range_multiplier
        elif engine.mood == "cocky":
            # medium variation, quick move times
            if np.random.random() < 0.9: # then we have a quick low variation move
                time_taken = base_time * (0.5 + np.random.uniform(-0.2, 0.7))
            else:
                # slightly longer think
                time_taken = base_time * (3.1 + np.random.uniform(-0.8, 0.8)) * high_range_multiplier
        elif engine.mood == "cautious":
            # medium variation, slow moves
            if np.random.random() < 0.6: # then we have a quick low variation move
                time_taken = base_time * (1.4 + np.random.uniform(-0.3, 0.3))
            elif np.random.random() < 0.7: # medium low variation move
                time_taken = base_time * (2.1 + np.random.uniform(-0.4, 0.4))
            else:
                # slightly longer think, large variation
                time_taken = base_time * (4.9 + np.random.uniform(-0.9, 0.5)) * high_range_multiplier
        elif engine.mood == "tilted":
            # if we have just made the blunder, pause for long time to reflect on it
            # otherwise low variation, quick move times
            if engine.just_blundered == True:
                time_taken = base_time * (3.2 + np.random.uniform(-1.5, 1.5)) * high_range_multiplier
            else:
                time_taken = base_time * (0.4 + np.random.uniform(-0.2, 0.2))
        elif engine.mood == "hurry":
            # medium variation, quick move times
            if np.random.random() < 0.6:
                time_taken = base_time * (0.3 + np.random.uniform(-0.2, 0.3))
            elif np.random.random() < 0.8:
                time_taken = base_time * (0.9 + np.random.uniform(-0.3, 0.3))
            else:
                # slightly longer think
                time_taken = base_time * (2.0 + np.random.uniform(-0.4, 0.6))

            # if we are in hurry mode (i.e. we are in low time), then our time taken
            # depends on how much time we have left
            time_taken *= (3*own_time/self_initial_time)**0.9
        elif engine.mood == "flagging":
            # large variation, quick move times
            if np.random.random() < 0.6:
                time_taken = base_time * (0.5 + np.random.uniform(-0.3, 0.6))
            elif np.random.random() < 0.8:
                time_taken = base_time * (1.3 + np.random.uniform(-0.5, 0.8))
            else:
                # slightly longer think
                time_taken = base_time * (3.6 + np.random.uniform(-0.8, 1.0)) * high_range_multiplier

        engine.log += "Decided time taken after mood analysis: {} \n".format(time_taken)
    elif own_time < 10:
        # Fast scramble / non-human-filter autopilot path (own_time < 10s):
        # scale steeply down with remaining clock so low-time scramble moves
        # clamp to the 0.1s floor instead of falling back to the 1.0s default.
        scramble_scale = min(1.0, (3 * own_time / max(self_initial_time, 1)) ** 0.9)
        time_taken = base_time * (0.20 + np.random.uniform(-0.10, 0.15)) * scramble_scale
        if getattr(engine, "opponent_just_blundered", False) is True:
            time_taken *= OPP_BLUNDER_STARTLE_MULTIPLIER_LOW_TIME
            engine.log += (
                "Opponent has just blundered in scramble fast-path ({:.1f}s left) -- "
                "acting startled (x{}). \n"
            ).format(own_time, OPP_BLUNDER_STARTLE_MULTIPLIER_LOW_TIME)
        engine.log += "Scramble fast-path time taken (no human filters): {} \n".format(time_taken)
    else:
        time_taken = 1.0
        engine.log += "Non-human-filter move above scramble clock; using default 1.0s. \n"

    # Global think-time pace scale (the old per-game pace draw was removed;
    # this preserves its mean calibration without between-game variance).
    # Applied after the phase/mood envelopes -- the opening's **0.2 compression
    # would crush it upstream -- and before the reflective-pacing blend.
    time_taken *= PACE_SCALE
    engine.log += "Time taken after global pace scale ({:.3f}): {} \n".format(PACE_SCALE, time_taken)

    # Bounded turn-to-turn pacing inertia: real humans think in streaks
    # (fast flow streaks after 0s moves, multi-move calculation clusters after
    # deep thinks). Skipped in <10s scramble or when startled by a blunder.
    if own_time >= PACING_INERTIA_MIN_TIME and not engine.opponent_just_blundered:
        prev_emt = _previous_move_secs(engine)
        if prev_emt is not None:
            ref_emt = max(base_time * PACE_SCALE, 0.35)
            ratio = max(prev_emt, 0.15) / ref_emt
            lo, hi = PACING_INERTIA_BOUNDS
            inertia_mult = max(lo, min(hi, math.exp(PACING_INERTIA_STRENGTH * math.log(ratio))))
            time_taken *= inertia_mult
            engine.log += (
                "Time taken after pacing inertia (prev={:.2f}s, ref={:.2f}s, x{:.2f}): {} \n"
            ).format(prev_emt, ref_emt, inertia_mult, time_taken)

    # we also use reflective moving, which is to play faster when opponent has been playing
    # fast over the last few moves (as we feel the pressure to keep up with the pace)
    # we do not move slower if opponents has beserked, because our mood function should take care of that
    if engine.opponent_just_blundered:
        # The startle pause is a reaction to the blunder itself and takes
        # precedence over matching the opponent's tempo. Letting the blend
        # run here crushed a startle in the 2026-12-21 game (2.09s -> 0.44s)
        # because the opponent's integer-second clock had not ticked between
        # scanned moves, reading as a zero-second tempo.
        engine.log += "Opponent has just blundered; skipping reflective pace blend. \n"
    elif len(engine.input_info["opp_clock_times"]) >= 4:
        target_ratio = min(engine.input_info["self_clock_times"][-1] / (engine.input_info["opp_clock_times"][-1] + 1e-6), 1)
        recent_time = (engine.input_info["opp_clock_times"][-4] - engine.input_info["opp_clock_times"][-1])/3 # opponents average move time in last 3 moves
        non_recent_time = (engine.input_info["opp_clock_times"][0] - engine.input_info["opp_clock_times"][-1])/(len(engine.input_info["opp_clock_times"])-1)
        target_time_spent = 0.2*non_recent_time + 0.8*recent_time
        # normalise for what the opponent total time is (in the case where our starting time was different)
        # eg beserks
        berserk_ratio = max(engine.input_info["opp_initial_time"] / (engine.input_info["self_initial_time"] + 1e-6),1)
        target_time_spent /= berserk_ratio

        target_time_spent *= target_ratio

        # sometimes we don't use this
        if np.random.random() < 0.3:
            blended = 0.8*target_time_spent + time_taken * 0.2
            # Blending towards the opponent's tempo may always speed us up,
            # but may only slow us down while we are still inside the
            # per-move budget. Matching a slow opponent move for move is how
            # their long think becomes our time trouble, and on the worst
            # move of the 2026-08-23 3+0 session this was the second-largest
            # multiplier in the chain (18.9s -> 24.9s on a flat position).
            if blended <= time_taken or time_taken < move_time_budget(engine):
                time_taken = blended
    engine.log += "Decided time taken after opponent speed consideration: {} \n".format(time_taken)

    # we also change the time taken based on the opponent's rating.
    # generally we play faster against weaker opponents, and slower against stronger opponents
    opp_rating = engine.input_info["opp_rating"]
    self_rating = engine.input_info["self_rating"]
    if opp_rating is not None and self_rating is not None:
        rating_ratio = (self_rating - opp_rating)/self_rating
        rating_factor = 1 - 0.75*np.tanh(2*rating_ratio)
        time_taken *= rating_factor
        engine.log += "Decided time taken after opponent relative rating consideration: {} \n".format(time_taken)
    else:
        engine.log += "No rating information available. Not considering rating factor. \n"

    # make sure we are not taking time that we do not have, and that this one
    # move does not swallow the clock the rest of the game needs
    cap = move_time_cap(engine)
    if time_taken > cap:
        time_taken = cap
        engine.log += "Move time exceeds its share of the clock ({:.2f}s budget x{:.2f}). Reducing time taken to {} \n".format(
            move_time_budget(engine), move_time_budget_multiple(engine), time_taken)
    time_taken = max(time_taken, 0.1)
    engine.log += "Decided time taken for move: {} \n".format(time_taken)
    # Targeted console output
    print(f"[ENGINE] Decided time taken for move: {time_taken:.3f}s")
    return time_taken


def chosen_move_wc_loss(engine, move_uci):
    """ Win-probability given up by the chosen move vs the engine's best.

        Prefers the deep narrow sharpness scan (multipv 5, no time cap):
        if the chosen move is one of its lines the loss is read directly;
        if it fell outside the top 5, the scan's spread is a lower bound
        on the loss (the move is worse than every scanned line). The
        full-width analysis is only a fallback estimate -- it is capped
        at 20ms, so its per-move evals are very noisy. Returns None if
        nothing can be read.
    """
    scan = engine.sharpness_scan
    shallow = None
    if engine.stockfish_analysis:
        side = engine.input_info["side"]
        best_wc, move_wc = None, None
        for entry in engine.stockfish_analysis:
            cp = entry["score"].pov(side).score(mate_score=10000)
            wc = 1.0 / (1.0 + np.exp(-0.00368208 * cp))
            if best_wc is None or wc > best_wc:
                best_wc = wc
            if entry["pv"][0].uci() == move_uci:
                move_wc = wc
        if best_wc is not None and move_wc is not None:
            shallow = best_wc - move_wc
    if scan:
        scan_best = max(scan.values())
        if move_uci in scan:
            return scan_best - scan[move_uci]
        # Chosen move is outside the scan's top lines: at least as bad as
        # the worst scanned line. Floor the shallow estimate with that.
        lower_bound = scan_best - min(scan.values())
        if shallow is None:
            return lower_bound
        return max(shallow, lower_bound)
    return shallow


def _previous_move_secs(engine):
    """Previous turn's elapsed time in seconds, or None on move 1.

    Prefers explicit ``input_info['prev_move_secs']`` (exact sub-second
    duration recorded by the client / simulator, immune to increments and
    1-second clock quantisation); falls back to the consecutive clock delta
    in ``self_clock_times``.
    """
    info = getattr(engine, "input_info", None) or {}
    explicit = info.get("prev_move_secs")
    if explicit is not None:
        try:
            val = float(explicit)
            if val >= 0.0:
                return val
        except (TypeError, ValueError):
            pass
    clocks = info.get("self_clock_times") or []
    if len(clocks) >= 2:
        delta = float(clocks[-2]) - float(clocks[-1])
        if delta >= 0.0:
            return delta
    return None


def adjust_time_for_move_loss(engine, move_uci, time_take):
    """ Forward-causal cognitive complexity adjustment applied once the
        move distribution and chosen move are known.

        Humans spend longer in uncertain / high-entropy positions (many
        competing plausible moves) and when overriding their first intuitive
        move -- regardless of whether the chosen move turns out clean or a
        mistake. Scaling think time by pre-choice policy entropy H(p) and
        instinct override log(p_max / p_chosen) reproduces the human
        time-error correlation naturally without outcome-peeking or blitzing
        great moves in complex positions.

        Returns the adjusted time_take.
    """
    own_time = max(engine.input_info["self_clock_times"][-1], 1)
    if own_time < MISTAKE_HESITATION_MIN_TIME:
        # scramble errors are fast and must stay fast
        return time_take
    if engine.opponent_just_blundered:
        # Startle reaction takes precedence over complexity/snap adjustment.
        return time_take

    probs = getattr(engine, "last_move_probs", None)
    if probs:
        total = sum(v for v in probs.values() if v and v > 0.0)
        if total > 0.0:
            norm_probs = [v / total for v in probs.values() if v and v > 0.0]
            entropy = -sum(p * math.log(max(p, 1e-12)) for p in norm_probs)
            p_max = max(norm_probs)
            p_chosen = (probs.get(move_uci, 0.0) or 0.0) / total
            override_s = (
                math.log(max(p_max, 1e-6) / max(p_chosen, 1e-3))
                if p_chosen > 0.0 else 2.0
            )
            e_lo, e_hi = COMPLEXITY_ENTROPY_BOUNDS
            ent_mult = max(
                e_lo,
                min(e_hi, math.exp(COMPLEXITY_ENTROPY_SLOPE * (entropy - COMPLEXITY_ENTROPY_CENTER))),
            )
            o_lo, o_hi = INSTINCT_OVERRIDE_BOUNDS
            ovr_mult = max(
                o_lo,
                min(o_hi, math.exp(INSTINCT_OVERRIDE_SLOPE * (override_s - INSTINCT_OVERRIDE_CENTER))),
            )
            mult = ent_mult * ovr_mult
            new_time = max(0.1, min(time_take * mult, move_time_cap(engine)))
            engine.log += (
                "Cognitive complexity timing (H={:.2f} -> x{:.2f}, override={:.2f} -> x{:.2f}): "
                "{:.2f}s -> {:.2f}s. \n"
            ).format(entropy, ent_mult, override_s, ovr_mult, time_take, new_time)
            return new_time

    # Optional legacy fallback (off by default when MISTAKE_HESITATION_PROB=0 & MISTAKE_SNAP_PROB=0)
    if MISTAKE_HESITATION_PROB <= 0.0 and MISTAKE_SNAP_PROB <= 0.0:
        return time_take
    try:
        wc_loss = engine._chosen_move_wc_loss(move_uci)
    except Exception as e:
        engine.log += "WARNING: could not compute chosen-move loss ({}); skipping hesitation. \n".format(e)
        return time_take
    if wc_loss is None:
        return time_take
    if wc_loss >= MISTAKE_HESITATION_WC_LOSS and np.random.random() < MISTAKE_HESITATION_PROB:
        stretch = np.random.uniform(*MISTAKE_HESITATION_RANGE)
        new_time = min(time_take * stretch, move_time_cap(engine))
        engine.log += "Chosen move loses {:.3f} win prob; hesitating before the mistake (x{:.2f}: {:.2f}s -> {:.2f}s). \n".format(
            wc_loss, stretch, time_take, new_time)
        return new_time
    if wc_loss <= MISTAKE_SNAP_WC_LOSS and np.random.random() < MISTAKE_SNAP_PROB:
        trim = np.random.uniform(*MISTAKE_SNAP_RANGE)
        new_time = time_take * trim
        engine.log += "Chosen move is clean (loss {:.3f}); playing it decisively (x{:.2f}: {:.2f}s -> {:.2f}s). \n".format(
            wc_loss, trim, time_take, new_time)
        return new_time
    return time_take
