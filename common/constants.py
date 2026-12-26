# -*- coding: utf-8 -*-
"""
Created on Tue Sep 10 13:33:26 2024

@author: xusem
"""
import math

from common.platform_compat import engine_path

# Resolved per-platform out of Engines/ -- ELF `-ubuntu` builds on Linux,
# `.exe` on Windows. See common/platform_compat.py:engine_path for the
# candidate names each platform looks for.
PATH_TO_STOCKFISH = engine_path("stockfish17")
PATH_TO_PONDER_STOCKFISH = engine_path("stockfish16")

# Small, hand-curated polyglot book of one account's real recurring opening
# habits (see assets/data/Opening_books/build_repertoire.py), consulted
# before the broad OPENING_BOOK_PATH -- see engine_components/opening_book.py.
OPENING_REPERTOIRE_PATH = "assets/data/Opening_books/repertoire.bin"

MOVE_FROM_WEIGHTS_OP_PTH = 'models/model_weights/piece_selector_opening_weights.pth'
MOVE_FROM_WEIGHTS_MID_PTH = 'models/model_weights/piece_selector_midgame_weights.pth'
MOVE_FROM_WEIGHTS_END_PTH = 'models/model_weights/piece_selector_endgame_weights.pth'
MOVE_FROM_WEIGHTS_TACTICS_PTH = 'models/model_weights/piece_selector_defensive_tactics_weights.pth'
MOVE_TO_WEIGHTS_MID_PTH = 'models/model_weights/piece_to_midgame_weights.pth'
MOVE_TO_WEIGHTS_END_PTH = 'models/model_weights/piece_to_endgame_weights.pth'
MOVE_TO_WEIGHTS_OP_PTH = 'models/model_weights/piece_to_opening_weights.pth'
MOVE_TO_WEIGHTS_TACTICS_PTH = 'models/model_weights/piece_to_defensive_tactics_weights.pth'
ALTER_MOVE_PROB_WEIGHTS_PTH = 'models/model_weights/alter_move_prob_nn_best.pth'

# --- Human move-probability model selection (engine_components/prob_models.py)
# WHICH model turns a position into {uci: probability}. One switch for the
# whole pipeline:
#   "legacy"                   -> the original four MoveScorers + phase blend
#                                 + adjust_human_prob + AlterMoveProbNN (the
#                                 shipped baseline; bit-for-bit unchanged)
#   "policy_tr_mixed_pin_e8.pt" -> default: Chessformer-style square-token
#                                 transformer + GAB body, MLP head, 59 planes
#                                 (34 board + 4 pin-aware planes + 4-move
#                                 history) and 164 pin-aware move features,
#                                 8 epochs on the bullet+blitz mixed cache
#                                 (best general held-out model in the
#                                 research workspace; pin-aware encoding v3).
#   "policy_m2_mixed.pt" etc.  -> a direct policy net checkpoint under
#                                 models/model_weights/ (encoding v2, one
#                                 forward pass, no alteration step). Any
#                                 checkpoint trained in the research
#                                 workspace works: copy it into
#                                 models/model_weights/ and name it here.
# The HCP_PROB_MODEL environment variable overrides this without an edit.
PROB_MODEL = "policy_tr_mixed_pin_e8.pt"

# --- Non-arena rematch management -----------------------------------------
# After a casual (non-arena) game ends, attempt to offer/accept a rematch with
# this probability. The pause before clicking the rematch control and the wait
# for an opponent response/new game are both sampled uniformly from these
# ranges; if no new game appears, the caller falls back to normal matchmaking.
# Overridable per run with --rematch-probability (and by the Controller GUI).
REMATCH_PROBABILITY = 0.5
REMATCH_PRE_DELAY_RANGE = (0.5, 2.0)
REMATCH_RESPONSE_WAIT_RANGE = (4.0, 7.0)

# Alter move probability model constants
WEIRD_MOVE_SD_DIC = {"opening" : 0.01,
                     "midgame" : 0.01,
                     "endgame" : 0.01,
                     }
LOWER_THRESH_SF = math.exp(-1.0406)
PROTECT_KING_SF = 0.7614
CAPTURE_EN_PRIS_SF = 0.7933
BREAK_PIN_SF = 1.2306
CAPTURE_SF = 1.1687
CAPTURE_SF_KING_DANGER = 1.1475
CAPTURABLE_SF = 0.8171
CHECK_SF_DIC = {"confident": 1.2022,
                "cocky": 1.4,
                "cautious": 1.1,
                "tilted": 1.6,
                "hurry": 1.9,
                "flagging": 1.6}
TAKEBACK_SF = 2.6469
# Minimum Stockfish top-vs-second cp margin to accept a takeback premove
# (lowered from >30cp so obvious recaptures aren't rejected on narrow margins).
# Opponent capture plausibility (no absurd blunder captures) and multi-capture
# safety on the same square are enforced in premover._takeback_capture_candidates
# and premover._find_takeback_premove.
TAKEBACK_PREMOVE_MIN_CP = 0.0
# A reluctant game (low game_premove_sf) was skipping the takeback-only
# search on most moves, so obvious recaptures never got queued. Give the
# cheap takeback search its own probability floor while leaving full premove
# propensity on the per-game draw.
TAKEBACK_PREMOVE_MIN_SEARCH_PROB = 0.5
# Boost for moves that deal with an opponent pawn ONE STEP from promoting
# (block/capture/cover the promotion square so a promoted piece cannot
# survive). A human sees a pawn on the 2nd rank like a gun on the table,
# but the NN under-ranks quiet king moves toward it and the weird-move
# penalty then crushes them -- a live game (2026-07-14) lost a won
# endgame because Ke2 (the only non-losing move, stopping d1=Q) never
# made the 8-move root set and g3 was played instead. Applied with the
# visibility floor, like takebacks/strengthening moves.
PROMOTION_STOP_SF = 3.5
# Boost for moves that blockade or newly attack a square on the promotion
# path of an opponent passed pawn that has already reached the 6th rank (3rd
# for a black pawn) -- a serious long-range threat well before it's one push
# from queening (PROMOTION_STOP_SF above only fires that late). A live game
# (2026-08-02) played Rxb2 -- grabbing a free pawn -- against a monster a6
# passer while Ra8 (blockading a8) and Nb6 (covering a8) sat at NN policy
# ranks #18 and #4 and never got root-evaluated at all. Smaller than
# PROMOTION_STOP_SF: the pawn still needs two pushes, not one, so it's a
# real concern rather than the loudest thing on the board.
ADVANCED_PASSED_PAWN_DEFENCE_SF = 2.2

# Least material a double attack must win before board_information counts it
# as a fork at all. Below roughly an exchange it isn't the kind of threat a
# human reorganises their move around, and counting it would fire the boost
# below on near-every position.
FORK_MIN_GAIN = 1.5

# Boost for moves that answer an opponent fork threat by moving the forked
# piece out of the double attack or covering the square the fork lands on
# (common.board_information.defends_against_fork). Applied to every defence,
# including ones the net already ranks highly: an earlier version skipped
# those, which made it impossible to promote a genuine defence past a
# higher-ranked non-defence -- see the block in
# models/alter_move_prob_nn.py. Diagnosed from a live game (2026-08-02) that
# met Nb5 with Nc6 and lost the exchange to Nc7+, while Na6 -- covering c7 --
# sat at NN policy rank #10 on 0.35%. At this value that position plays Na6
# in 9 of 10 seeds (mean eval -277 -> -104); 3.5 measured identically, so
# this is the low end of the plateau rather than the edge of an effect.
#
# Human-likeness caveat: forks are exactly what human players miss, so this
# is a strength-increasing knob. What keeps the bot fallible is the narrow
# defence definition (blocking the forker's route, defending the second
# target and counter-threats are all missed by design), not this constant.
# Not calibrated against cheat_detection yet.
FORK_DEFENCE_SF = 2.5
NEW_THREATENED_SF_DIC = {"confident":1.6287,
                        "cocky": 1.3,
                        "cautious": 1.8,
                        "tilted": 1.1,
                        "hurry": 1.3,
                        "flagging": 1.5}
EXCHANGE_SF_DIC = {"confident": 1.4049,
                        "cocky": 1.1,
                        "cautious": 1.2,
                        "tilted": 1.0,
                        "hurry": 1.7,
                        "flagging": 0.8}
EXCHANGE_K_DANGER_SF_DIC = {"confident": 1.1235,
                        "cocky": 0.9,
                        "cautious": 1.3,
                        "tilted": 1.0,
                        "hurry": 1.1,
                        "flagging": 1.0}
PASSED_PAWN_END_SF = 3.3780
SOLO_FACTOR_SF = 1.3324
THREATENED_LVL_DIFF_SF = 0.4485

# Noise penalties
DEPTH_PENALTY = 15
ZERO_DEPTH_PENALTY = 30
CAPTURE_BONUS = 10
# Soft log-probability human prior gated to already-decided winning positions
# (best candidate eval >= HUMAN_PRIOR_MIN_EVAL). Breaks flat +500..+750 ties
# toward natural human moves (e.g. Bxd8/Kxg2/Qe7+) instead of 1-3% sidelines
# (Bh4/h6/Kg1), while leaving equal/tactical/losing positions 100% untouched.
HUMAN_PRIOR_MIN_EVAL = 450
HUMAN_PRIOR_WEIGHT = 15.0
HUMAN_PRIOR_MIN_LOG_RATIO = -3.5


QUICKNESS = 2.5 # adjust depending on computer fastness. The bigger the number the slower the moves made
# Global think-time pace scale. This was the mean of the per-game
# game_pace_sf draw (GAME_PACE_MEAN = 0.74) from the 2500-2800 calibration:
# that population averages 1.16s/move; after restoring the 60+0 long-think
# tail (CLOCK_BUDGET_SHORT_TC_EXPONENT) 0.83 ran at 1.256s (+0.92 player_z),
# and 0.74 re-centred movetime_mean onto ~1.16s. The per-game draw was removed
# 2026-12-25: its lower clip (0.5) halved every think time in ~18% of games
# and flatlined long_think_rate (e.g. 180+0 0.021-0.037 vs expected ~0.139).
# Keeping the old mean as a constant preserves average movetime calibration
# without any between-game pace variance.
PACE_SCALE = 0.74
# Time-scramble pacing / own-plan behaviour, keyed on the *current* clocks
# rather than the starting time control (common/clock_conditions.py).
# In a 15+0 game both clocks are <=15s from the first move; in a 60+0 game the
# same branches only engage once both players actually reach the scramble.
TIME_SCRAMBLE_MAX_BOTH_CLOCKS_SECONDS = 15.0
# Low-time thresholds scale with expected moves remaining in the game: a 15+0
# game starts with its whole ~37-move game left and 15s on both clocks is a
# real scramble, whereas a 60+0 game reaching the same clocks has usually
# played most of its moves. Expected total fullmoves are fitted lightly to
# the human baseline (37 at 15+0, ~39 at 60+0, ~42 at 180+0).
TIME_SCRAMBLE_EXPECTED_MOVES_BASE = 37.0
TIME_SCRAMBLE_EXPECTED_MOVES_SLOPE = 0.03
TIME_SCRAMBLE_EXPECTED_MOVES_CAP_SECONDS = 240.0
TIME_SCRAMBLE_MIN_THRESHOLD_SECONDS = 2.0
# The base_time formula is fitted at 60+0 and scales with the *starting* clock;
# very short starting controls need a separate pace calibration (60+0/180+0
# already have their own low-clock paths via the relative-clock factor).
SHORT_TC_PACE_MAX_SECONDS = 20.0
SHORT_TC_BASE_TIME_SCALE = 0.65
# UltraBullet only: extend the scramble's own-plan -> reactive premove
# channel across the whole game (opening included), since 15s controls are
# premove-driven from move 1. Slower controls keep the old opening/hurry gates.
ULTRABULLET_OWN_PLAN_PREMOVE_PROB = 0.95
ULTRABULLET_PREMOVE_PROPENSITY_FLOOR = 1.0
# UltraBullet starts at 15s, so the FLAG_RACE_TIME (10s) safety ramp would
# keep the opening and most of the middlegame on the strict 0.6 margin. Use
# the loose end-of-scramble margin from move 1 so safe premoving is gated
# much more permissively in UltraBullet.
ULTRABULLET_PREMOVE_SAFE_TOLERANCE = 2.5
# Humans in a low-clock scramble often play their own pre-planned moves instead
# of reacting to the opponent (and premove heavily); steering candidates away
# from moves that require the contingent reaction floor both matches that style
# and lets more moves bypass the floor.
SCRAMBLE_OWN_PLAN_CONTINGENT_PRIOR_FACTOR = 0.55
SCRAMBLE_OWN_PLAN_CONTINGENT_UTILITY_PENALTY_CP = 45.0
SCRAMBLE_FULL_PREMOVE_PROB = 0.95
SCRAMBLE_PREMOVE_SAFE_TOLERANCE = 0.7
SCRAMBLE_MAX_CONSECUTIVE_PREMOVES = 30
SCRAMBLE_HUMAN_SEARCH_MODE = "recalibrated"
# Practical "bait" moves in a both-sides low-clock scramble: leave the moved
# piece en prise while creating an immediate counter-threat, hoping the
# opponent's hurried/premoved reply misses it.  Only a lever, never a blanket
# rule; the opponent-clock gate and objective-cost cap keep it bounded.
TIME_SCRAMBLE_BAIT_MAX_OPP_CLOCK = 15.0
TIME_SCRAMBLE_BAIT_MAX_CP_LOSS = 300.0
TIME_SCRAMBLE_BAIT_BONUS_CP = 140.0
TIME_SCRAMBLE_BAIT_MAX_CANDIDATES = 1
# Per-game premove appetite: one multiplier per game scaling every
# premove-search probability in make_move (full and takeback-only alike).
# Some games the bot premoves everything, some games barely at all --
# humans' premove usage swings similarly with mood/opponent. 0 disables.
# Premoves are the main source of 0-second moves (a decided think time can't
# beat the engine-compute floor), so this distribution's mean and spread set
# the instant-move rate and its game-to-game variance. Because the sf
# multiplies *probabilities*, the top of the draw saturates (a 3.0x game
# can't premove more than "always") -- the realized game-to-game spread
# comes mostly from the low side, hence the near-zero bottom clip (a game
# that barely premoves at all). Widened from (0.55, (0.3, 2.4)): the bot's
# per-game instant-move-rate std was 0.69x the human baseline's and, unlike
# most variance features, that one is also under-dispersed relative to
# innocent *single accounts* (see cheat_detection single-account
# calibration, 2026-07-12).
GAME_PREMOVE_SIGMA = 0.8
GAME_PREMOVE_CLIP = (0.1, 3.0)
# Mean bias on the premove draw. The lognormal is mean-preserving in the
# *multiplier*, but premove probabilities saturate at the top while the low
# tail genuinely removes premoves, so a mean-1.0 draw *lowers* the realised
# instant-move rate (measured -1.7pp when the spread was widened). This
# bias restores the mean without narrowing the spread. (Tried 1.40 for the
# 2500-2800 band's higher instant rate: it re-broke the TP blunder rate the
# v5 vetos had fixed -- the extra propensity lands in the hurry-mood <20s
# premove channel, which fires blind. Lift instants via ponder coverage /
# snap mean instead; those act above 10s.)
GAME_PREMOVE_MEAN = 1.25
# Per-game scale on the ponder-response wait only (move_timing.
# ponder_response_wait): ponder hits are ~30% of moves and sit at the
# 1-second instant-move boundary, so this widens the instant-move rate's
# game-to-game spread through the second fast-path channel. 0 disables.
GAME_PONDER_SNAP_SIGMA = 1.0
GAME_PONDER_SNAP_CLIP = (0.05, 3.2)
# Per-game scale on the <10s stale-ponder fire probability (the
# "(30-t)/50" scramble branch in both clients), driven by the same
# snappiness latent as the premove/ponder draws: humans differ hugely in
# scramble style (some fire everything, some think even at 5s -- corpus
# per-game scramble instant-rate std 0.195 vs the bot's 0.127 before
# this). exp(sigma*z), deliberately not mean-normalised: its mean ~1.13
# also lifts the scramble instant rate toward the human 0.51.
SCRAMBLE_FIRE_SF_SIGMA = 0.5
SCRAMBLE_FIRE_SF_CLIP = (0.5, 1.8)
# Mean bias < 1 (faster average ponder response): the instant-move cutoff
# is a threshold (1s integer clock), so a symmetric multiplier on the wait
# lowers P(instant) net -- bias the wait down to compensate, same reasoning
# as GAME_PREMOVE_MEAN above. (0.85 -> 0.75: the >=10s instant rate still
# sat 4.6pp under the human 0.285 after v3; 0.75 -> 0.65 for the 2500-2800
# band, whose instant rate is higher again -- 0.335 vs the bot's 0.279.)
#
# The premove and ponder-snap draws share ONE latent normal per game with
# opposite signs (a snappy game premoves more AND answers recognised
# replies faster). Independent draws half-cancel in the realised per-game
# instant rate; measured spread stayed at ~0.72x the human baseline's
# until the two channels were coupled. Marginals keep the sigmas/means
# above; only the correlation changes.
GAME_PONDER_SNAP_MEAN = 0.55
# (Tried 0.65 plus a per-game ponder-width cap draw for the 2500-2800
# band's higher instant rate: neither moved the realised instant rate --
# in bullet the ponder width is bound by the time budget in Engine.ponder,
# not the cap, and the lower snap mean only compressed instant_in_sharp
# variance. Quality scramble instants (the exact-hit fast path in the
# clients) are the working lever instead.)
# Global scale on the human-move eval noise sd (engine.py, both the
# get_stockfish_move and ponder noise sites). < 1 aligns the bot's
# non-error moves better with the engine's top choices without widening
# search breadth (no compute cost, unlike a DIFFICULTY bump). Added when
# the 2500-2800 comparison put every top-N match rate at z -0.4..-0.5
# while the error/blunder means were already on target. (0.85 measurably
# moved t1..t3 by +0.05-0.13 z with error means unchanged; 0.75 is the
# second dose -- the cluster still sat at z -0.33..-0.46.)
HUMAN_EVAL_NOISE_SCALE = 0.75
# Per-game ponder *coverage* cap (Engine.ponder max_ponder_no when no
# explicit width is passed), drawn per game off the snappiness latent:
# round(clip(BASE + SPREAD*z_snap + PRIVATE*eps, *CLIP)). A dead lever at
# the old 0.1s/position ponder cost (budget pinned realised width at ~1);
# at PONDER_TIME_PER_POSITION 0.05-0.06 the cap binds again, so a
# per-game draw modulates realised coverage -- the between-game
# ponder-hit-rate spread behind instant_move_rate variance, the one flag
# that persists at innocent-account sample size (57%). The LOW end does
# the work: a "narrow reader" game at width 1-2 gets structurally fewer
# hits; the wide end saturates against the time budget.
# Width 0 = a game that never pre-thinks (tilted/tired): the saturating
# multiplier channels can't make a strong LOW tail in per-game instant
# rate, but a ~5% no-ponder game fraction can -- that low tail is what
# the one remaining persistent variance flag (instant_move_rate) needs.
# BASE up 2.8 -> 3.0 compensates the mean for the width-0 games.
GAME_PONDER_WIDTH_BASE = 2.0
# Opening-book fast path: consult the book BEFORE calculate_analytics rather
# than after, so a memorised move stops paying for a full-width multipv scan
# plus an uncapped depth-12 sharpness scan.
#
# This is the only lever that can raise the instant-move rate in the opening.
# The per-move compute floor (screen detection + engine + mouse) means the
# engine's requested opening think time is ALREADY below it, so no pacing knob
# moves the instant rate -- Phase A varied eval_noise_scale 0.55-0.95 and
# quickness 2.0-3.0 and held instant rate within 0.0087 (per-arm se 0.0045).
# Only paths that bypass engine compute produce sub-1s moves.
#
# Ships OFF: unlike the other tuning levers here it changes behaviour by
# construction rather than being a no-op at its default, so the engine parity
# harness only stays green while this is False. Taking the fast path also
# skips check_obvious_move, which is acceptable because a real blunder takes
# the game OUT of book -- measured over 1,176 opening positions, 69.9% were
# book hits and 0 of those 822 hits had a hanging queen or rook.
OPENING_BOOK_FAST_PATH = False
GAME_PONDER_WIDTH_SPREAD = 2.2
GAME_PONDER_WIDTH_PRIVATE = 0.4
GAME_PONDER_WIDTH_CLIP = (0, 6)
# Per-game intuition gate: the probability of snapping (not deep-thinking) a
# sharp position, drawn uniformly from this range at each game boundary
# (mean 0.75). Trust-the-gut games snap ~95% of critical moves; grinding
# games stop and think on a good share of them. Widens the game-to-game
# spread of the long-think tail (move-time std). Raised from (0.45, 0.85):
# the bot's time-vs-sharpness correlation overshot the human baseline
# (~0.07 vs ~0.02) -- humans barely slow down for sharp positions in bullet.
GAME_SNAP_GATE_RANGE = (0.55, 0.95)
# Ambiguity split on that gate: sharp positions are not all alike. Humans snap
# a position with ONE right answer far more readily than one with several
# near-equal tries, and the gap widens with strength -- instant rate in
# sharp-forced positions climbs +13.2pp from 2100-2299 to 2800+ (vs +6.1pp in
# quiet), until at the top band sharp-forced is the *fastest* bucket (.464)
# while at the bottom it is indistinguishable from quiet. The bot shows the
# mirror symptom: corr_time_sharpness +0.056 vs a human +0.037, i.e. it slows
# down where strong humans speed up. These are additive offsets on the
# per-game draw above, so the trust-the-gut-vs-grinding character survives the
# split rather than being flattened by it.
#
# Tuned 2026-12-21 via 60-unit off-policy replay + 50-game full 60+0 sim:
# +0.20 raises the sharp-forced snap probability, cutting corr_time_sharpness
# and t1_rate_forced while dropping full-sim player-outliers 3 -> 1 and
# persistent-bf 7 -> 3 (mean|player_z| 1.212 -> 1.097).
AMBIGUITY_FORCED_SNAP_DELTA = 0.20   # ambiguity == 1: raise the snap probability
AMBIGUITY_MESSY_SNAP_DELTA = 0.0    # ambiguity >= 2: lower it
# "Hesitation before the mistake" (engine.py:_adjust_time_for_move_loss):
# humans think longer in positions where they end up erring, giving a
# positive per-game correlation between move time and move loss (~ +0.10 in
# the 2300-2600 corpus) that the engine otherwise lacks -- its errors come
# from the human-probability sampling, independent of the decided think time.
# When the chosen move gives up at least WC_LOSS win probability, the think
# time is stretched by a Uniform(*RANGE) factor with probability PROB (the
# rest stay fast: snap blunders exist). Skipped when own clock < MIN_TIME --
# scramble errors are fast and must stay fast. The mirror side: when the
# chosen move is clean (loss <= SNAP_WC_LOSS), the think time is trimmed by
# Uniform(*SNAP_RANGE) with probability SNAP_PROB -- humans bang out moves
# they are sure of. The trim keeps the mean move time level despite the
# stretches and adds correlation from the fast side.
MISTAKE_HESITATION_WC_LOSS = 0.05
# Post-hoc wc_loss peeking disabled by default in favour of forward-causal
# cognitive complexity timing (policy entropy + instinct override below), so
# the bot thinks longer in genuinely complex positions even when it finds a
# clean move instead of blitzing great moves and artificially pausing on calm
# blunders. Constants kept defined for backwards compatibility.
MISTAKE_HESITATION_PROB = 0.0
MISTAKE_HESITATION_RANGE = (1.4, 2.6)
MISTAKE_HESITATION_MIN_TIME = 10
MISTAKE_SNAP_WC_LOSS = 0.02
MISTAKE_SNAP_PROB = 0.0
MISTAKE_SNAP_RANGE = (0.65, 0.9)
# Forward-causal cognitive complexity timing (decision_logic.adjust_time_for_move_loss):
# Scales think time from pre-choice human policy entropy H(p) and instinct
# override log(p_max / p_chosen) with zero Stockfish wc_loss peeking.
# Calibrated on 4,178 real human moves with policy_m2_mixed.pt (median H=1.85,
# r(H, rel_emt) = +0.276 vs r(sharpness, rel_emt) = -0.010).
COMPLEXITY_ENTROPY_CENTER = 1.85
COMPLEXITY_ENTROPY_SLOPE = 0.42
COMPLEXITY_ENTROPY_BOUNDS = (0.55, 1.65)
INSTINCT_OVERRIDE_CENTER = 0.55
INSTINCT_OVERRIDE_SLOPE = 0.14
INSTINCT_OVERRIDE_BOUNDS = (0.85, 1.40)
# Turn-to-turn pacing inertia (decision_logic.get_time_taken):
# Bounded carryover from the previous move's elapsed time so fast moves can
# chain (0s -> 0s flow streaks) and deep thinks can cluster across a tactical
# sequence (restoring positive emt_lag1_autocorr).
# 0.45 overshot: the coefficient maps ~1:1 into autocorrelation, pushing 60+0
# games to ~0.4 vs the human baseline ~0.08 (2026-12-25 audit). 0.12 still
# left live Lichess 60+0 games averaging ~0.19-0.25 (2026-12-25/26), though
# most of that came from ponder-chain streaks (see MAX_PONDER_HIT_CHAIN in
# common/move_timing.py); 0.05 keeps only a slight streak.
PACING_INERTIA_STRENGTH = 0.05
PACING_INERTIA_BOUNDS = (0.55, 1.45)
PACING_INERTIA_MIN_TIME = 10
# Smooth opening-to-middlegame pacing ramp (decision_logic.get_time_taken):
# replaces the binary 4.7x-14.8x step cliff when phase_of_game() flips from
# "opening" to "midgame" around ply 15-17. Early opening base time starts at
# OPENING_PACE_MIDGAME_FRACTION * midgame_base (~0.59s at 60+0, ~2.0s at 180+0,
# holding opening/midgame pace ratio invariant across time controls) and ramps
# smoothly to 1.0 * midgame_base by OPENING_PACE_RAMP_END_PLY.
OPENING_PACE_MIDGAME_FRACTION = 0.22
OPENING_PACE_RAMP_START_PLY = 4
OPENING_PACE_RAMP_END_PLY = 26
# Opponent-blunder "act startled" reaction (mood_manager.check_opp_blunder,
# decision_logic.py's opponent_just_blundered doubling of base_time). The
# absolute eval swing is only a cheap pre-filter to skip the enpris scan on
# quiet moves -- it is deliberately loose (a fixed cp threshold saturates in
# already-winning positions, where hanging a whole rook barely moves the
# score) and the real gate is EN_PRIS_MIN_VALUE: is any opponent piece,
# either just moved or merely left behind, worth at least this many pawns
# to win back in an exchange (calculate_threatened_levels).
OPP_BLUNDER_EVAL_SWING_MIN = 50
OPP_BLUNDER_EN_PRIS_MIN_VALUE = 3
# The startle reaction itself (decision_logic.py's base_time *= multiplier)
# still fires under time pressure -- a human doesn't stop being surprised
# just because their clock is low -- but the reaction is muted rather than
# skipped outright the way MISTAKE_HESITATION/SNAP are: below
# OPP_BLUNDER_STARTLE_LOW_TIME_THRESHOLD seconds of own clock, the added
# think time is roughly halved (multiplier 2.0 -> 1.5).
OPP_BLUNDER_STARTLE_MULTIPLIER = 2.0
OPP_BLUNDER_STARTLE_MULTIPLIER_LOW_TIME = 1.5
OPP_BLUNDER_STARTLE_LOW_TIME_THRESHOLD = 10
# Per-move clock budget (decision_logic.move_time_budget / move_time_cap).
# The only ceiling on think time used to be `own_time*0.7 + 1`, which with a
# full 3+0 clock permits a 127-second move: every multiplier downstream of the
# phase envelope (the mood long-think tail, reflective pacing, the rating
# factor) could compound unchecked and the clamp never bound until the clock
# was nearly gone. The budget is instead the even share of the remaining clock
# over the moves we still expect to play, and one move may overspend it by
# BUDGET_MAX_MULTIPLE. A long think is still a long think; it just cannot eat
# a whole phase of the game. TOTAL_MOVES is the assumed game length in full
# moves (the 180+0 self-play arm averaged 98.6 plies), and MIN_MOVES_LEFT
# keeps the budget from collapsing once a game runs past it. The same budget
# gates the reflective-pacing blend: matching a slow opponent's tempo is a
# luxury only affordable while we are inside it.
#
# MAX_MULTIPLE is set so the cap touches the extreme tail only. Replayed over
# every decided time in logs/sessions (909 moves at 60+0, 868 at 180+0), 4.0
# leaves p95 move time unmoved at both controls (3.1s -> 2.9s and 8.9s ->
# 8.9s) and costs 6% / 4% of mean emt, while the single worst move falls from
# 38.8s to 19.3s and the worst game gives back 55s of clock over 18 moves.
CLOCK_BUDGET_TOTAL_MOVES = 50
CLOCK_BUDGET_MIN_MOVES_LEFT = 15
CLOCK_BUDGET_MAX_MULTIPLE = 4.0
# CLOCK_BUDGET_MAX_MULTIPLE = 4.0 was fitted at 180+0 (~15-19s cap on a healthy
# 3+0 clock). Human single-move deep thinks scale sublinearly with the initial
# clock: 2500-2800 1+0 games have p90/p95/p99 max single-move thinks of
# 9s/11s/21s (~8-12x the 60+0 per-move share), so applying the flat 4x multiple
# at 60+0 sheared every game off at 5-6s and collapsed movetime_std /
# movetime_cv game-to-game spread from 0.79x / 0.70x to 0.33x / 0.38x human.
# Below REFERENCE_TIME the multiple scales as (REFERENCE_TIME / T)**EXPONENT
# (~10.2x -> ~12-15s cap at 60+0), leaving >=180s controls untouched at 4.0x.
CLOCK_BUDGET_REFERENCE_TIME = 180.0
CLOCK_BUDGET_SHORT_TC_EXPONENT = 0.78
# Flag-race autopilot (engine.py:get_stockfish_move): in a deep scramble a
# human does not distinguish "+mate" from "+800" -- both read as "winning" --
# and plays on instinct: shuffling, missing mates, occasionally stalemating
# or throwing the win outright. Without this the bot's endgame ACPL tail is
# unhumanly thin (humans: ~20% of games contain a 300+ acpl endgame, tail to
# 9000+ from thrown mates; the bot's safe fast paths produce almost none).
# Below FLAG_RACE_TIME seconds, evals are capped in the move-appeal
# formula, so among winning moves the choice is driven by mouse distance
# and noise, exactly like a human flag race.
#
# The cap is per-game, not constant: a flat cap made the bot blunder too
# often but too gently and too evenly across games (TP blunder rate mean
# 0.134 vs human 0.082, over-dispersed 1.24x, while the TP/endgame ACPL
# tails stayed thin -- humans blunder *less often but occasionally
# catastrophically*, and unevenly game to game). Each game draws
# game_scramble_skill u ~ Uniform(0,1) (engine.py:_sample_game_character):
#   eval cap        = CAP_MIN + u * (CAP_MAX - CAP_MIN)   (mean ~700)
#   blind-move prob = BLIND_P_MAX * (1-u)^2 per scramble decision
# A "blind move" drops the eval term entirely for that decision -- pure
# hand-distance + noise -- which is what hangs a mate or throws a won
# ending and creates the human 3000+ ACPL catastrophe tail that capped
# evals structurally cannot. The (1-u)^2 shaping concentrates disasters in
# a minority of games. Costs real win rate in flag races - that's the
# point. FLAG_RACE_EVAL_CAP is the fallback before the first per-game draw.
FLAG_RACE_TIME = 10
FLAG_RACE_EVAL_CAP = 450
# CAP_MIN raised from 300 after v1 validation: a floor below the old flat
# 450 made low-skill games sloppier than before *on top of* their blind
# moves, raising the TP blunder-rate mean and over-dispersion instead of
# lowering them. With a higher floor the frequent-medium-error channel
# shrinks and the blind moves alone carry the catastrophe tail.
FLAG_RACE_CAP_MIN = 550
FLAG_RACE_CAP_MAX = 1100
FLAG_RACE_BLIND_P_MAX = 0.10
# How strongly the scramble safety vetos (scramble_fire_veto in the
# clients, check_safe_premove in get_premove's flag-race branch) apply:
# p = BASE + RANGE * game_scramble_skill. Tuning history: absolute vetos
# (p=1) cut TP blunders to 0.112 but collapsed the ACPL body/tail
# (endgame std ratio 0.37x); a full 0..1 skill gate restored the tail but
# re-opened the hang-fire channel (TP blunder mean 0.136, dispersion
# 1.41x). Mostly-on with mild skill leak is the calibrated middle.
SCRAMBLE_VETO_P_BASE = 0.75
SCRAMBLE_VETO_P_RANGE = 0.25
# Conversion progress in the scramble move-appeal formula
# (stockfish_move_logic.get_stockfish_move, via
# board_information.move_progress_score). In a decided position the eval
# term of that formula carries almost no information: every candidate is
# "winning", so the spread across all legal moves collapses (measured on a
# rook-up 7-piece ending: 0.31 appeal points uncapped, exactly 0.00 once
# the flag-race cap bites, and a deeper scan doesn't help -- even depth 16
# spreads those moves by under 100cp because no single move converts).
# Hand distance spreads ~3.0 over the same moves, so the ranking became
# "shortest mouse travel", and since re-moving the piece you just moved
# costs zero linkage distance, the cheapest legal option is to put it
# straight back -- a shuffle attractor. Real humans scrambling in a won
# ending are fast and error-prone but *directional*: they push the passer,
# eat the pawn. These terms restore that direction without touching the
# flag-race catastrophe tail (they apply on blind moves too -- a human
# following a memorised plan without checking it is safe is exactly how a
# won ending gets thrown).
#
# MEASURED_PLACEHOLDER
#
# Only applied when clearly winning (the best candidate is at least
# PROGRESS_MIN_EVAL): repeating and shuffling are legitimate human play
# when holding a worse position or angling for a draw.
PROGRESS_MIN_EVAL = 150
# How far below the best *perceived* eval (i.e. after the flag-race cap, or
# nothing at all on a blind move) a move may sit and still be offered the
# plan bonus. Keeps the plan a tie-breaker among moves that all read as
# winning rather than something that overrules a visible drop.
PROGRESS_EVAL_TOLERANCE = 100
# Sized against that ~3.0 hand-distance spread: penalties have to be able
# to outweigh it outright, bonuses only have to break ties among moves of
# similar travel cost.
PROGRESS_REPEAT_PENALTY = 4.0
PROGRESS_UNDO_PENALTY = 2.5
# Captures scale with what is taken (pawn 0.4, knight 1.2, rook 2.0).
PROGRESS_CAPTURE_BONUS = 2.0
PROGRESS_PAWN_PUSH_BONUS = 1.5
PROGRESS_PASSED_PAWN_BONUS = 1.5
PROGRESS_PROMOTION_BONUS = 5.0
# Per rank beyond the 4th that the pushed pawn ends on.
PROGRESS_PAWN_ADVANCE_COEFF = 0.4
# No king-march term: measured and rejected, see move_progress_score's
# docstring in common/board_information.py.
#
# Conversion progress in human-filtered winning endgames
# (engine.py:get_human_move). Mirrors the gated tie-breaker above, scaled to
# centipawns: only active in the endgame when clearly winning
# (>= HUMAN_PROGRESS_MIN_EVAL) and liquidation is not active. Shuffle/undo
# penalties apply unconditionally; plan bonuses (pawn push, passed pawn,
# promotion, capture) are gated to candidates within PROGRESS_EVAL_TOLERANCE
# of the best candidate eval so they break ties among winning moves without
# overriding a real tactical drop.
HUMAN_PROGRESS_MIN_EVAL = 300
HUMAN_PROGRESS_SCALE_CP = 15.0
# --- Decided simple endgames (engine_components/human_move_logic.py) ---
# Once an endgame is materially simple (few non-king pieces left) and the best
# candidate is already clearly winning, centipawn gaps between winning moves
# are not a meaningful preference. Worse, in the myopic tree a quiet king plan
# can get only a shallow glance while a forcing liquidation is expanded deep,
# so raw evals can choose a needless bishop/pawn sacrifice over keeping the
# protected simple setup. Equalise candidates that are still clearly winning
# to the best eval so the existing human prior / conversion-progress terms
# choose among them; moves below the floor keep their lower eval, so a move
# that actually drops the win still cannot win the tie-break.
DECIDED_ENDGAME_MIN_EVAL = 500
DECIDED_ENDGAME_STILL_WINNING_EVAL = 400
DECIDED_ENDGAME_MAX_NON_KING_PIECES = 6
# --- Repetition pricing (engine_components/human_move_logic.py:price_repetitions)
# A candidate that would put a position on the board for the third time is
# worth exactly a draw, whatever the material says, so it is priced at 0
# rather than penalised. Signed on purpose: when we are losing, a repetition
# should become the *attractive* option.
REPETITION_DRAW_EVAL = 0
# A move that merely repeats a position once is the setup, not the draw. It
# takes this penalty, but only while we are winning by more than
# REPETITION_WINNING_EVAL + this (so giving it up still leaves us better).
# Sized to break the near-tie that starts a shuffle -- the 2026-09-05 draw
# began with Nb5 beating Nc4 by 3cp -- without overriding a genuinely large
# eval gap.
REPETITION_TWOFOLD_PENALTY = 100
# Below this eval we are not winning enough to be spending anything to avoid
# a repetition, and may well want one.
REPETITION_WINNING_EVAL = 150
# Clock-aware repetition avoidance (2026-12-22 arena draw, move 47): we were
# worse on the board (-60cp) with 2.1s left against the opponent's 16.9s and
# kept the Kf7/Ke7 loop going because neither the threefold nor the twofold
# rule fires below REPETITION_WINNING_EVAL. When we are short of time and the
# opponent is not, a draw loop is a loss, not salvation: a candidate that
# allows an immediate opponent threefold takes this penalty instead of being
# priced at 0, and a first repeat (seen == 1) takes it too when the position
# is otherwise near-equal (not a last-resort draw).
# Active when own clock <= REPETITION_CLOCK_PINNED_OWN_TIME and opponent has
# at least REPETITION_CLOCK_PINNED_AHEAD_RATIO times our clock.
REPETITION_CLOCK_PINNED_OWN_TIME = 10.0
REPETITION_CLOCK_PINNED_AHEAD_RATIO = 2.0
REPETITION_CLOCK_PINNED_PENALTY = 200
# The mirror case: the *opponent* is low on time (<= REPETITION_FLAG_OPP_TIME)
# and we have more time than they do (at least REPETITION_FLAG_AHEAD_RATIO
# times their clock). A draw loop hands them the draw they cannot otherwise
# get; winning on time is the whole point of that clock lead. 2026-12-22
# Game 6: we had 44s vs 21s, played Qf5+/Qe6 three times and drew a dead-equal
# endgame. Same penalty as clock-pinned, and it also switches a threefold
# candidate from "priced as a draw" to a loss. The ratio is only a small edge
# (1.1, not 2x): once the opponent is the one running out of time, any lead is
# enough to prefer playing on over repeating.
REPETITION_FLAG_OPP_TIME = 30.0
REPETITION_FLAG_AHEAD_RATIO = 1.1

# --- Flag-insurance / opponent-piece liquidation (engine_components/liquidation.py)
# In a time scramble where we are decisively ahead in both eval and material
# and the opponent only has a handful of pieces/pawns left, real bullet players
# switch from routine conversion to stripping the opponent's remaining mating
# material (even via unfavourable material trades that preserve our big lead,
# or trading down to a bare enemy king at critical clocks) so running out of
# time guarantees at least a draw. Only skipped on clock if we are majorly up
# on time (more than LIQUIDATE_AHEAD_TIME_RATIO times the opponent's clock).
LIQUIDATE_MAX_OWN_TIME = 12.0
LIQUIDATE_AHEAD_TIME_RATIO = 2.0
LIQUIDATE_MIN_BEST_EVAL = 400
LIQUIDATE_MIN_MATERIAL_LEAD = 3.0
# Do not override immediate forced M1 / M2.
LIQUIDATE_MATE_BYPASS_MOVES = 2
LIQUIDATE_MAX_OPP_PIECES = 4
LIQUIDATE_HUNT_MAX_OPP_PIECES = 3
# Post-move eval floors as a function of urgency in [0.25, 1.0]:
# - Clearing the opponent's very last piece/pawn (bare king -> guaranteed draw
#   on both Lichess and chess.com): ramps from +250cp at mild urgency down to
#   0cp at extreme urgency (critical clock vs large opponent clock).
# - Chipping away when opponent still has pieces left: strictly preserves a
#   decisive lead, ramping from +400cp down to +250cp.
LIQUIDATE_LAST_PIECE_FLOOR_LO = 0
LIQUIDATE_LAST_PIECE_FLOOR_HI = 250
LIQUIDATE_MULTI_PIECE_FLOOR_LO = 250
LIQUIDATE_MULTI_PIECE_FLOOR_HI = 400
# Shallow Stockfish probe for legal captures missed by NN top-k / multipv sample.
LIQUIDATE_PROBE_DEPTH = 6
LIQUIDATE_PROBE_TIME = 0.015
# Appeal-point bonuses in stockfish_move_logic.get_stockfish_move.
# Sized against the ~2-3pt hand-distance spread, ~2pt sac eval drop, and the
# max-of-20 Gaussian noise (~1.6pt at 3s) so a last-piece capture reliably
# wins the scramble while still remaining probabilistic.
LIQUIDATE_LAST_PIECE_APPEAL = 8.0
LIQUIDATE_CAPTURE_APPEAL = 5.0
LIQUIDATE_HUNT_ATTACK_APPEAL = 2.0
LIQUIDATE_HUNT_APPROACH_APPEAL = 0.40
# Centipawn bonuses in engine.get_human_move (where winning non-mate evals are
# capped at LIQUIDATE_HUMAN_EVAL_CAP while liquidation is active so a +1300
# quiet move doesn't drown out a +500 bare-king rook sacrifice).
LIQUIDATE_HUMAN_EVAL_CAP = 700
LIQUIDATE_LAST_PIECE_CP = 650
LIQUIDATE_CAPTURE_CP = 350
LIQUIDATE_HUNT_ATTACK_CP = 90
LIQUIDATE_HUNT_APPROACH_CP = 35

# --- Scramble mouse-proximity & consecutive same-piece streak emphasis ---
# Active under SCRAMBLE_MOUSE_MAX_TIME seconds when our previous move is known.
# Humans under time pressure keep the cursor near the piece they just moved and
# string together multi-move streaks with that exact piece (avoiding cross-board
# mouse travel), while resisting aimless 2-square A-B-A non-capture yo-yoing.
SCRAMBLE_MOUSE_MAX_TIME = 15.0
MOUSE_FROM_DIST_BASE_WEIGHT = 1.15
MOUSE_FROM_DIST_URGENCY_BOOST = 0.85
MOUSE_TO_DIST_WEIGHT = 0.35
SAME_PIECE_STREAK_APPEAL = 2.6
SCRAMBLE_UNDO_APPEAL_PENALTY = 2.5
SAME_PIECE_STREAK_CP = 65.0
# Human-path cursor-distance pricing (human_scramble_mouse_adjustments).
# Pushed up from 22cp/sq with a 0.30 * (0.35 + 0.65*urgency) profile: in
# UltraBullet the early-game clock is still ~10-14s so the urgency factor sat
# near its floor and distant-piece moves cost only ~10cp/sq, not enough to
# create the flick-to-one-piece rhythm of real 15s play. The floor/ramp and
# span multiplier now make from-distance ~2x and move-to ~3x stronger.
MOUSE_DIST_CP_PER_SQ = 44.0
MOUSE_DIST_FLOOR_FACTOR = 0.45
MOUSE_DIST_URGENCY_RAMP = 0.55
MOUSE_TO_DIST_MOVE_MULTIPLIER = 0.45
SCRAMBLE_UNDO_CP_PENALTY = 55.0

# --- Time-pressure tunnel vision / directional focus ---
# Extreme time pressure narrows attention onto a local objective for a few
# moves (hunt a loose piece, check/mate the king, set a bait, or keep pushing
# the same piece) instead of re-scanning the whole board every move. Gated by
# the clock state (own clock < SCRAMBLE_MOUSE_MAX_TIME, or both-sides time
# scramble), so it applies from move 1 of UltraBullet and in late scrambles
# of slower controls alike. Focus is chosen in
# engine_components/tunnel_vision.py and lasts 2-4 of our moves, with a bonus
# large enough to beat small eval/prior gaps but not a real tactical drop.
SCRAMBLE_TUNNEL_MIN_DURATION_PLIES = 4
SCRAMBLE_TUNNEL_MAX_DURATION_PLIES = 8
SCRAMBLE_TUNNEL_MAX_EXTRA_ROOT_MOVES = 3
SCRAMBLE_TUNNEL_CHECK_CP = 70.0
SCRAMBLE_TUNNEL_MATE_CP = 100.0
SCRAMBLE_TUNNEL_TARGET_CAPTURE_CP = 120.0
SCRAMBLE_TUNNEL_TARGET_ATTACK_CP = 95.0
SCRAMBLE_TUNNEL_CAPTURE_CP = 30.0
SCRAMBLE_TUNNEL_SAME_PIECE_CP = 55.0
SCRAMBLE_TUNNEL_APPROACH_CP = 30.0
SCRAMBLE_TUNNEL_PAWN_PUSH_CP = 20.0
SCRAMBLE_TUNNEL_BAIT_CP = 95.0
SCRAMBLE_TUNNEL_THREAT_PER_POINT_CP = 6.0
SCRAMBLE_TUNNEL_THREAT_CAP_CP = 40.0
SCRAMBLE_TUNNEL_OFF_FOCUS_CP = 50.0
SCRAMBLE_TUNNEL_LOSING_EVAL = -150.0
SCRAMBLE_TUNNEL_LOSING_MULT = 0.75

# --- Focused winning conversion in time scrambles (common/board_information.py) ---
# When low on time (<= WIN_SCRAMBLE_MAX_TIME) and decisively winning
# (>= WIN_PLAN_MIN_EVAL), commit to one clear route to win rather than pushing
# random flank pawns: close forced mates, simplify/trade off opponent non-pawn
# pieces, push/promote a single designated lead passed pawn (and clear its path),
# or march the king / tighten the mating box against a bare enemy king.
WIN_SCRAMBLE_MAX_TIME = 20.0
WIN_PLAN_MIN_EVAL = 350
LEAD_PASSER_PUSH_APPEAL = 3.2
LEAD_PASSER_RANK_APPEAL = 0.75
LEAD_PASSER_CLEAR_PATH_APPEAL = 2.4
SECONDARY_PASSER_SUPPRESS_APPEAL = 1.2
AIMLESS_PAWN_PUSH_PENALTY_APPEAL = 2.2
WIN_SIMPLIFY_TRADE_APPEAL = 3.4
ENDGAME_SAFE_KING_MARCH_APPEAL = 1.4
BARE_KING_BOX_APPEAL = 2.2
WIN_CONVERSION_CP_SCALE = 28.0
MAX_CONSECUTIVE_PREMOVES = 6
# Follow-on premove search runs synchronously in await_move while it is the
# opponent's turn. Time-box it so it cannot outlast the opponent's move or our
# own remaining clock; below the minimum clock skip the full search.
FOLLOW_ON_PREMOVE_MAX_BUDGET = 0.08
FOLLOW_ON_PREMOVE_MIN_CLOCK = 0.5
# Safety-vet tolerance for premoves in a flag race: at FLAG_RACE_TIME the
# normal 0.6 material-threat margin applies; as the clock drops toward 1s the
# allowed extra threatened material ramps up to this cap so we still queue
# premoves in tactical scrambles instead of vetoing nearly every candidate.
SCRAMBLE_PREMOVE_SAFE_TOL_BASE = 0.6
SCRAMBLE_PREMOVE_SAFE_TOL_MAX = 2.5
# Floor on the effective premove propensity once our clock is in the flag-race
# window (< FLAG_RACE_TIME). The per-game premove draw still gives ordinary
# play its human-like style variance, but a reluctant-premove game must not
# starve the scramble channel and fail to premove when the flag matters.
SCRAMBLE_PREMOVE_PROPENSITY_FLOOR = 1.0

DIFFICULTY = 3 # engine difficulty
MOUSE_QUICKNESS = 4 # number between 0 and 10. Bigger the number the slower we are with mouse movements
RESOLUTION_SCALE = 2.0  # Set to 2.0 for 4K, 1.0 for 1080p - adjusts mouse curve point density

# BENCHMARKS
"""
DIFFICULTY   |   QUICKNESS   |    ELO
    3        |     2.2      |  ~2500


"""


# ---------------------------------------------------------------------------
# Phase-model bridging (see common/board_information.py:phase_weights)
# ---------------------------------------------------------------------------
# phase_of_game() labels a position opening/midgame/endgame on a hard cutoff
# in min/major piece count, and human_move_logic picks a single MoveScorer
# from that label. The scorers were *trained* on data labelled by the same
# cutoff (scripts/data_generation/*_data_creator.py), so neither has ever
# seen a position from the other side of it, and a position sitting one
# piece off the boundary is scored by a model at the edge of its training
# distribution.
#
# This width turns that hard pick into a mixture over the two adjacent phase
# models, ramped on the same piece count the label uses. It is a width in
# pieces: 0.0 reproduces the hard cutoff exactly (single scorer, verbatim
# old code path), and larger values widen the band either side of the
# midgame/endgame boundary towards a 50/50 ensemble.
#
# Ships at 0.0 -- INERT. Measured over 8400 held-out 2300+ bullet positions
# (top-1 agreement with the human's actual move, McNemar exact on the paired
# discordants, vs the hard cutoff):
#
#            pooled            min/maj == 6 (the boundary band)
#   W=4.0    +0.40pp p=0.023   +1.58pp p=0.040
#   W=8.0    +0.64pp p=0.005   +1.75pp p=0.044
#   flat 0.5 +0.43pp p=0.21    +1.92pp p=0.038
#
# A flat 50/50 wins the boundary band but is NOT pooled-significant, because
# it damages the piece-dense bands (-1.1pp at min/maj 12) where the endgame
# model has nothing useful to say. So the ramp, not a flat blend. Note the
# per-band p-values are uncorrected and do not survive a Bonferroni over the
# eight bands tested; the pooled W=8 result does survive one over the arms.
#
# Choosing between the two ramps is a coverage question, not just a p-value:
#   W=4.0 only ever blends min/maj 4-7, every one of which was measured.
#   W=8.0 has the better pooled number but also reaches min/maj 2, 3 and 9,
#         which the 8400-position run did NOT cover (it sampled 4-8 and
#         10-12). At W=8 a two-piece endgame gets 6.25% of the midgame model.
# W=4.0 is therefore the safer first step; W=8.0 needs those three bands
# measured before it is the defensible choice.
#
# ⚠ Turning this on is a strength change as much as a realism one -- the
# effect is the same order as the entire documented effect of
# MIDGAME_BREADTH_STRENGTH_BONUS / REEVAL_ORDER (~+0.02 each on top-1 match).
# Wire it through common/strength_profiles.py as an owning knob before
# shipping it non-zero, rather than raising the constant here.
#
# ⚠ testing/engine_parity/ cannot gate this. Every one of its scenarios sits
# at min/maj <= 2 or >= 8, i.e. outside the ramp at any width, so the harness
# passes unchanged whatever this is set to. Add a scenario inside the band
# before trusting a green run on it (same trap as the REEVAL_ORDER default
# flip).
# Winning-mate compression for human-filtered move selection (>=10s path;
# common/utils.py:cap_winning_mate_score). extend_mate_score maps M4 to +3596cp,
# making it impossible for human eval noise to choose a practical +700cp win
# (e.g. grabbing a hanging queen/rook) over a quiet M4 mating net. Humans in
# 2500-2800 bullet spot M1/M2 reliably but miss M3+ while still winning at
# ~7x the bot's rate (median played alternative +682cp), driving a large slice
# of the ACPL gap at near-zero win-chance loss. Keeping M1/M2 fully extended
# while compressing M3+ into the ~650..770cp winning band preserves M3>M4>...
# ordering and keeps M3+ >500cp above equal moves (never throws to equal).
WINNING_MATE_MIN_MOVES = 3
WINNING_MATE_CAP = 650
WINNING_MATE_STEP = 10
# Non-mate centipawn scores above WINNING_CP_SOFT_START are compressed
# asymptotically into [WINNING_CP_SOFT_START, WINNING_MATE_CAP - 1] inside
# cap_winning_mate_score. Keeps cp <= 600 untouched while guaranteeing that:
#  1) M3..M15 (650..770) is NEVER outranked by a non-mating +900..+1400cp
#     endgame shuffle (fixes the mate-cap inversion where promotions/mates
#     lost to passive moves once re_evaluate discovered a forced mate), and
#  2) huge non-mate pawn-endgame scores (e.g. +5500cp) never leak into
#     extend_mate_score and explode to 300k+.
WINNING_CP_SOFT_START = 600
WINNING_CP_SOFT_HALF = 400

# Activated at 4.0: blends only min/maj 4-7, every band of which was measured
# in the 8400-position held-out sweep (+0.40pp pooled p=0.023, +1.58pp at the
# 6-piece boundary p=0.040).
PHASE_BRIDGE_WIDTH = 4.0
