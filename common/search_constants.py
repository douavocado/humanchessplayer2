"""Tuning constants for search breadth and candidate-move scan widths.

This module centralises the magic numbers that decide *how many moves the
bot considers* at each stage of move selection. Previously these were
hardcoded inline in `engine.py`, `engine_components/decision_logic.py`,
`engine_components/analyzer.py` and `engine_components/premover.py`.

The overall pipeline, and where each group of constants applies:

1. The neural network produces a probability-ranked list of "human" moves.
2. `_decide_breadth` (engine.py) / `decide_breadth` (decision_logic.py)
   decides how many of those top moves become Stockfish root moves.
   That decision starts from `DIFFICULTY` (see common/constants.py) and is
   adjusted by thinking time, position character and mood — the
   BREADTH_* / MOOD_* / KING_DANGER_* / EFF_MOB_* constants below.
3. Independent of the human-move filter, several raw Stockfish multipv
   scans use fixed widths — the *_SCAN_* constants below.
4. Re-evaluation and pondering deepen a subset of lines; their maximum
   depth grows with the square root of the search breadth — the
   MAX_CALC_DEPTH_* constants below.

Note: raising breadth/widths makes the bot stronger but less human-like
(and slower); the values here were chosen to mimic how a human's candidate
set widens or narrows with the position.
"""

# ---------------------------------------------------------------------------
# 1. Search breadth: thinking-time bonus
# ---------------------------------------------------------------------------
# When the bot has decided to spend longer on a move, it also considers more
# candidate moves (humans surveying more options during a long think).
# Tiers are (minimum target thinking time in seconds, extra root moves) and
# MUST be ordered by descending time: the first tier whose threshold the
# target time exceeds is applied, and only that one.
#
# Example with the default tiers: a 3s think gets +2 root moves; a 6s think
# gets +3; anything at or under 1.5s gets no bonus.
BREADTH_TIME_BONUS_TIERS = (
    (5.0, 3),
    (2.5, 2),
    (1.5, 1),
)

# ---------------------------------------------------------------------------
# 2. Search breadth: position-character adjustments
# ---------------------------------------------------------------------------
# These act on top of the base breadth (DIFFICULTY + time bonus). The logic
# branches on Lucas "effective mobility" (roughly: how many reasonable moves
# the position offers), king danger, and game phase.

# Lucas eff_mob below this means the position is cramped/forced — either the
# best move is obvious (recapture, mate-in-one) or a tactic is in progress.
EFF_MOB_TACTICAL_CUTOFF = 15

# Within the low-mobility branch, eff_mob must still exceed this for the
# position to count as a "tactical midgame" (very low mobility instead falls
# through to the default branch — the move is likely forced anyway).
EFF_MOB_FORCED_CUTOFF = 5

# king_danger() score above which the king is considered under real attack.
KING_DANGER_THRESHOLD = 500

# Extra root moves considered when the king is in danger — defensive
# resources must not be missed, whatever the phase or mobility.
KING_DANGER_BREADTH_BONUS = 10

# Breadth delta in a tactical midgame (low mobility, king safe): humans
# tunnel-vision on the tactic, so the search *narrows*.
TACTICAL_MIDGAME_BREADTH_DELTA = -1

# Endgames require precision, so breadth is forced up to a floor of
# max(<floor>, base + <bonus>). The low-mobility endgame branch uses a
# slightly higher floor / lower bonus than the open ("conversion") one.
ENDGAME_LOW_MOB_BREADTH_FLOOR = 8
ENDGAME_LOW_MOB_BREADTH_BONUS = 4
ENDGAME_BREADTH_FLOOR = 7
ENDGAME_BREADTH_BONUS = 5

# Breadth delta for a normal opening/midgame position with plenty of good
# moves: slightly narrower than base, since any sensible move is fine.
STANDARD_BREADTH_DELTA = -1

# Floor for the same "plenty of good moves" branch. At DIFFICULTY=3 this
# branch (base_no + STANDARD_BREADTH_DELTA) already lands at 2, but a lower
# DIFFICULTY or a future negative per-phase/strength adjustment could push it
# to 1 -- collapsing root_moves to a single NN candidate with nothing to
# compare it against before it's played. Unlike the tactical/forced branches
# above (which floor at 1 deliberately -- tunnel vision on a near-forced
# move is realistic), a quiet/flat position with "plenty of good moves" is
# exactly the case where a human would glance at a second candidate, so this
# branch keeps a wider floor.
STANDARD_BREADTH_FLOOR = 2

# ---------------------------------------------------------------------------
# 3. Search breadth: mood adjustments
# ---------------------------------------------------------------------------
# Applied last (see engine_components/mood_manager.py for how moods arise).
# Missing moods (e.g. "confident") get no adjustment. Breadth is always
# floored at 1 after this step.
MOOD_BREADTH_DELTAS = {
    "cocky": -1,    # feeling superior -> less careful
    "hurry": -1,    # low on clock -> snap decisions
    "cautious": +1, # worried -> double-checks more candidates
    "tilted": -2,   # frustrated -> plays impulsively
}

# ---------------------------------------------------------------------------
# 2b. Search breadth: eval-stakes (sharpness) adjustment
# ---------------------------------------------------------------------------
# Breadth above reacts only to structural move-count (eff_mob) and king
# danger -- not eval-stakes. get_time_taken's "complicated position" trigger
# migrated to sharpness (win-probability spread across top candidates) a
# while back, but breadth never did: a real-stakes-but-no-single-forced-move
# position (moderate sharpness) gets no compensating widening the way quiet
# (<0.10, time cut) or sharp (>=0.25, king-danger bonus / tactical narrowing
# / intuition gate) positions do. The bucketed human-likeness diagnostic
# (cheat_detection/runs/difficulty4/buckets_*.md) showed this exact band is
# where the bot's blunder rate diverges most from human play, and diverges
# *further* -- not less -- at higher DIFFICULTY, i.e. widening breadth
# globally doesn't reach this band because decide_breadth isn't keying off
# the signal that identifies it. Thresholds match the diagnostic's bucket
# edges (and get_time_taken's sharpness thresholds) so "moderate" means the
# same thing everywhere. Applied as a flat bonus on top of whichever
# eff_mob/king-danger branch fired, mirroring how MOOD_BREADTH_DELTAS is
# layered on afterward.
#
# Magnitude calibration (cheat_detection/runs/moderate_breadth_fix/, 300-game
# D3 self-play, 2026-07-26): a +3 bonus over-corrected. It closed the gap
# against the 2800+ baseline (moderate-bucket blunder-rate z: +0.23 -> -0.08,
# win-chance-loss z: +0.28 -> -0.12 -- every |z| shrank) but overshot the
# bot's own native comparison population, 2500-2800 (blunder-rate z: +0.04
# -> -0.22, win-chance-loss z: +0.03 -> -0.29 -- that baseline was already
# near-perfectly calibrated pre-fix, so +3 pushed it past zero into a worse
# overshoot). Interpolating the two data points (bonus=0, bonus=3) against
# the 2500-2800 population's blunder rate puts the zero-crossing near +1;
# not re-verified by simulation at this exact value -- if retuning further,
# check the 2500-2800 bucket first since that is the population the sim
# bot's own rating (2450) actually sits in.
MODERATE_SHARPNESS_LO = 0.10
MODERATE_SHARPNESS_HI = 0.25
MODERATE_SHARPNESS_BREADTH_BONUS = 1

# ---------------------------------------------------------------------------
# 2c. Premove safety-vet probability (engine_components/premover.py)
# ---------------------------------------------------------------------------
# How often an ordinary (non-opening, non-scramble) premove gets a
# check_safe_premove second-guess before being allowed to fire, vs. trusted
# outright. Not a correctness bug fix so much as a discovered strength/
# human-likeness lever: raw search quality isn't the bottleneck (even a
# shallow Stockfish is far past human bullet strength) -- the bottleneck is
# how much a *fast, pre-committed* decision second-guesses itself, which is
# tunable the same way breadth and eval noise are. Validated once at the
# extreme (1.0 vs the old always-trust-it 0.0, cheat_detection/runs/
# adjudication/, 300-game D3 self-play under the default early-stopped
# simulation, 2026-07-26): premove's share of the instant-fire worst
# mistakes in adjudicated losses fell 61% -> 35%. Intermediate values are
# untested -- this constant exists to be swept, not treated as settled.
# Mirrors SCRAMBLE_VETO_P_* (common/constants.py) in spirit but is a flat
# probability rather than gated on a per-game skill draw, since (unlike the
# scramble branch, which must preserve an occasional human-catastrophe
# throw) there's no clock-pressure justification for ever skipping the
# check outside a flag race.
MIDGAME_PREMOVE_VETO_P = 1.0

# ---------------------------------------------------------------------------
# 2d. Per-phase breadth strength bonus (opening / midgame only)
# ---------------------------------------------------------------------------
# root_moves in get_human_move (engine.py) is human_move_ucis[:no_root_moves]
# -- the NN's top-N human-plausible ranking, truncated to the breadth decided
# here, BEFORE any of those candidates get a real Stockfish eval attached.
# The NN ranking, not engine search, is what actually bottlenecks strength:
# the eval every candidate in root_moves gets is already a genuine Stockfish
# score (from the pre-computed multipv analysis), so a move the NN ranks
# outside the window is never seen by the engine at all, however good it is.
# Widening breadth is therefore close to monotonically strengthening (more
# of the legal move list gets a real engine eval and a chance to win the
# final argmax) -- there is no meaningful "evaluation budget" tradeoff to
# widening it, unlike MODERATE_SHARPNESS_BREADTH_BONUS above, which reacts to
# eval-stakes rather than acting as a blanket strength dial. The cost is the
# obvious one: wider breadth also makes the bot look more like an engine and
# less like a human (fewer, more consistent mistakes) -- see the module
# docstring. That's why this isn't a single global knob: cheat_detection's
# elo_progression report (cheat_detection/runs/elo_progression/report.md,
# 8000-game human corpus, 2100-2900 pooled by rating band) found the human
# blunder-rate improvement with rating is concentrated almost entirely in
# game phase, not position character (sharpness/eff_mob buckets improve
# roughly proportionally, ~30-40% relative, at every rating band) -- opening
# blunder rate falls 56% relative from 2100-2299 to 2800+, middlegame 34%,
# endgame does not improve at all (+6.5%, noisy/non-monotonic). So the
# strength dial should widen breadth in the opening and (less so) the
# midgame, and explicitly NOT touch the endgame -- widening endgame breadth
# uniformly would make the bot's endgame play *more* consistent than real
# humans at any rating actually are, re-creating the same too-consistent
# failure mode DIFFICULTY raises across the board. Applied as a flat bonus
# on top of whichever eff_mob/king-danger/moderate-sharpness branch fired,
# same layering as MOOD_BREADTH_DELTAS. Both default to 0 (no behavioural
# change) -- these are unswept dials, not a calibrated fix; see
# engine.py/BotSpec for the per-instance overrides used to sweep them.
OPENING_BREADTH_STRENGTH_BONUS = 0
MIDGAME_BREADTH_STRENGTH_BONUS = 0

# ---------------------------------------------------------------------------
# 4. Fixed Stockfish scan widths (independent of the human-move filter)
# ---------------------------------------------------------------------------

# The initial per-move analysis (engine_components/analyzer.py) evaluates
# every legal move as its own multipv line so any move the human model
# suggests has an engine eval to cross-reference; capped for performance in
# absurdly wide positions.
INITIAL_SCAN_MULTIPV_CAP = 50

# The sharpness scan (engine.py:_compute_sharpness) measures the
# win-probability spread across the top candidates to drive move-time
# pacing. Width and depth MUST match the cheat_detection/ analyser's
# sharpness definition, or the bot's pacing and the offline human-likeness
# diagnostic will disagree about which positions are "critical".
SHARPNESS_SCAN_MULTIPV = 5
SHARPNESS_SCAN_DEPTH = 12
# Low-clock scrambles need only a coarse stake/ambiguity read; depth 8 is
# enough and keeps the analytics scan under the engine-path budget.
SHARPNESS_SCAN_DEPTH_TIME_SCRAMBLE = 8

# Ambiguity is read off the *same* sharpness scan: how many candidates sit
# within this win-probability window of the best one. 1 means the position
# has a single right answer (a shot to recognise), >= 2 means several
# near-equal tries. The intuition snap gate splits on it -- humans snap
# recognisable positions far more often as they get stronger, while slowing
# down relatively on messy ones (docs/position-conditioned-human-likeness.md).
# Like the width/depth above this MUST match the analyser
# (cheat_detection/config.py:ambiguity_wc_window, same 0.05, also an
# inclusive `<=`), or the gate is tuned against a quantity we never measure.
AMBIGUITY_WC_WINDOW = 0.05

# Width of the quick scan of the position *after* the opponent's predicted
# reply, used to pick a premove / anticipated response (engine.py premove
# logic and engine_components/premover.py).
PREMOVE_SCAN_MULTIPV = 10

# ---------------------------------------------------------------------------
# 5. Re-evaluation / ponder depth scaling
# ---------------------------------------------------------------------------
# When re-evaluating top human lines (engine.py:get_human_move) or pondering
# (engine.py:ponder), lines may be followed several plies deep. Maximum depth
# scales as int(COEFF * sqrt(search_width)): wider searches earn deeper
# follow-up, but depth is capped because the human-probability model degrades
# with depth — too-deep recursion increases the chance of silly moves.
MAX_CALC_DEPTH_COEFF = 2.5

# ---------------------------------------------------------------------------
# 6. Ponder budget
# ---------------------------------------------------------------------------
# Nominal cost per pondered position (engine.py:make_move -> ponder). The
# leftover think budget divided by this sets variations_allowed, which in
# turn sets how many opponent replies the ponder covers (the depth>=2 rule
# in Engine.ponder). At 0.1 a typical bullet move's leftover budget only
# ever covered ONE reply -- the realised ponder width was budget-bound, not
# cap-bound (raising max_ponder_no measurably did nothing, ralph iter1/2).
# Lowering the per-position cost is the structural lever on the ponder-hit
# rate, the dominant instant-move channel: 2500-2800 humans fire 60% of
# sub-10s moves instantly off preparation. Cost: shallower per-position
# evals for the pondered replies.
PONDER_TIME_PER_POSITION = 0.05

# Lightweight fallback ponder when a brisk move leaves too little spare think
# budget (time_take - time_spent) for the full human-filtered Engine.ponder
# pass (engine.py:make_move). Without this, fast-paced / snappy games shrink
# time_take below time_spent and starve their own ponder_dic (measured
# Corr(engine_instants, ponder_hit_instants) = -0.34), capping the top tail of
# per-game instant_move_rate at ~0.40 vs human p95 0.52. Gated on
# game_ponder_width > OFFSET so unfocused games (width <= 2) still skip
# pondering on quick moves while alert games (width 3..5) pre-compute 1..3
# obvious replies on the dedicated ponder Stockfish instance in 30ms.
FAST_PONDER_TIME_ALLOWED = 0.03
FAST_PONDER_WIDTH_OFFSET = 1
FAST_PONDER_MAX_WIDTH = 4
FAST_PONDER_MIN_CLOCK = 10.0

# ---------------------------------------------------------------------------
# 7. Opening book candidate width (engine_components/opening_book.py)
# ---------------------------------------------------------------------------
# How many polyglot entries at a matched position are eligible for
# weighted_choice; entries beyond this are excluded outright (not just
# down-weighted). The repertoire book is small and deliberately narrow by
# construction (rarely more than 2-3 real branches at any position), so its
# cap is tighter than the broad fallback book's.
OPENING_REPERTOIRE_TOP_N = 3
# Tightened from 5 -> 2 (2026-12): measured over 1,709 bullet.bin positions in
# val150, TOP_N=5 gave expected t1=0.317 / t2=0.519 vs 2500-2800 human opening
# t1=0.359 / t2=0.567; TOP_N=2 lifts bullet.bin to t1=0.348 / t2=0.575 while
# keeping two main lines per position and leaving repertoire.bin untouched.
OPENING_BOOK_TOP_N = 2

# ---------------------------------------------------------------------------
# 8. Stockfish engine config (Threads / Hash)
# ---------------------------------------------------------------------------
# Every Stockfish call in the pipeline is wall-clock capped (most at 20ms;
# see engine_components/state.py, ponderer.py, premover.py) rather than
# depth-capped -- deliberately, to keep the bot's own move latency low. That
# cap is left alone here. What's untouched until now is *how much search*
# happens inside it: engine.stockfish_engine / ponder_stockfish_engine were
# never configured past UCI defaults (Threads=1, Hash=16MB). Raising these
# doesn't add any latency -- the wall-clock cap is unchanged -- it just lets
# more of the search actually happen within it (Stockfish's lazy-SMP scales
# effective node count with threads for the same wall time). Free strength
# with zero human-likeness footprint: it doesn't touch any modeled-behaviour
# constant, so it can't make the bot look less human, only make its
# within-budget evals less noisy.
# Kept modest: a live session runs one Engine instance (2 Stockfish
# processes configured this way), but simulation runs several worker
# processes each with two Engine instances -- Threads=2 there means real
# thread contention across workers, which would blunt (not reverse) the
# benefit rather than help further, so this isn't scaled up aggressively.
STOCKFISH_THREADS = 2
STOCKFISH_HASH_MB = 128


# ---------------------------------------------------------------------------
# 7b. Endgame quick-scan depth -- MEASURED AND REJECTED (2026-08-05)
# ---------------------------------------------------------------------------
# Don't re-add this: giving low-piece positions a deeper quick scan
# (depth 14 / 120ms instead of depth 10 under a 20ms cap, once total
# material drops to ~12 pieces) is *more accurate and plays worse*. Isolated
# as its own arm over 75 endgame scrambles it nearly doubled thrown won
# games (18 -> 33) while moving no human-likeness metric at all: repeat rate
# 0.035 -> 0.032, undo rate 0.109 -> 0.099.
#
# The reason is the flag-race autopilot downstream (FLAG_RACE_* in
# common/constants.py). Under 10s the bot is deliberately not allowed to
# tell "winning by a lot" from "forced mate" -- both are capped to the same
# perceived value, which is what produces the human catastrophe tail. A
# deeper scan finds mate for most candidates in a won ending, and
# extend_mate_score then amplifies mate distance by 100cp per move, so the
# whole candidate set saturates that cap and goes flat -- destroying the
# genuine centipawn spread the shallow scan happened to preserve. The
# accuracy is thrown away by the blindfold and takes real information with
# it. Any future attempt needs the cap logic reworked in the same change.
#
# (Aimless shuffling in a decided ending is a separate problem that depth
# never addressed anyway -- a rook-up position spreads under 100cp across
# every legal move even at depth 16. That is what the PROGRESS_* terms in
# common/constants.py are for.)


# ---------------------------------------------------------------------------
# 8. Re-evaluation ordering (Engine.get_human_move)
# ---------------------------------------------------------------------------
# Which root moves get the deeper second look, when there is not time for all
# of them. Moves that miss out are left at depth_considered 0 and take a ~60cp
# penalty (DEPTH_PENALTY x2 + ZERO_DEPTH_PENALTY), which in a quiet position
# is far larger than the real eval spread between candidates -- so missing out
# is effectively disqualification.
#
# Measured on 115 real positions: the engine picks 8.46 root moves in quiet
# positions but re-evaluates only 6.18, so ~2.3 candidates per position are
# knocked out, and the lottery is active in 63.2% of quiet positions (vs 30%
# of sharp ones, where the wider time budget covers everything).
#
#   "random" -- uniform random.sample, the shipped behaviour. Blind to both
#               move quality and human plausibility, so it disqualifies the
#               engine's best move about a quarter of the time it is present.
#   "human"  -- the most human-plausible candidates first (NN order). What a
#               human actually does: you calculate your most natural moves,
#               not a random subset.
#   "eval"   -- the highest-eval candidates first. Upper bound on the t1 gain,
#               but it also makes the bot *choose better*, which is the wrong
#               direction: the bot is already superhuman on error avoidance
#               (see the strength-dial spec's structural obstruction).
#
# Ships "human". Measured over four 150-game complete self-play arms:
#
#   ordering   t1        blunder
#   random     0.3338    0.0418
#   human      0.3496 / 0.3442 (two seeds)
#   eval       0.3552
#
# t1 rises ~+0.013 under "human", replicated across two seeds that agree to
# 0.8 se, lifting the bot from below the human band floor (0.3466) to roughly
# at it. "eval" gains slightly more (+0.021) but by making the bot play
# *better*, which is the wrong direction -- it is already superhuman at error
# avoidance.
#
# The blunder-rate column is deliberately NOT quoted as evidence. Two
# identical-config "human" arms came out 0.0483 and 0.0396 -- a gap wider than
# either is from the baseline. The binomial standard error (0.0017/arm)
# understates the real between-seed spread (~0.0062) by about 3.6x, so no
# blunder-rate comparison at 150 games means anything; settling that feature
# needs ~600 games/arm. This is the same trap CLAUDE.md warns about for the
# ACPL family.
#
# The independent argument, which does not depend on any metric: uniformly
# random sampling of which candidates to calculate was never a defensible
# model of human thought. A player calculates the moves that look plausible.
#
# ⚠️ The t1 figures above are STALE for "human" and "eval", and understate
# them. They were measured while ponderer.re_evaluate opened with an
# unconditional random.shuffle, so the ordering computed here survived only
# as far as the shortlist: which candidates were searched *first*, and hence
# which ones the budget failed to reach, stayed a uniform draw. Fixed
# 2026-08-22 (ponderer.reeval_sequence), after a live game where Nxa1 won
# the position's human prior at p=0.888, was shortlisted first, shuffled
# last, was never reached, and lost the comparison on the depth-0 penalty.
# Re-run the four arms before quoting an effect size for this knob. Note the
# direction of the correction is toward the bot playing better, which is the
# axis "eval" was rejected on, so it wants measuring rather than assuming.
REEVAL_ORDER = "human"
REEVAL_ORDERS = ("random", "human", "eval")

# Human move-selection / tree-traversal strategy (engine_components/human_search.py):
#   "myopic_tree"  -- tension-guided human quiescence (common/tension.py) with
#                     TT-clean shallow Stockfish leaf glance + residual-tension
#                     glance noise + all-position human log-prior (default)
#   "recalibrated" -- TC-normalised breadth with reduced floors, stochastic
#                     nucleus root sampling, funnelled opponent reply widths
#                     without full-width optimism clamping, and human log-prior
#   "legacy"       -- original hard top-k slice + 20ms leaf Stockfish re_evaluate
#                     + optimism cap + argmax over Gaussian cp noise
HUMAN_SEARCH_MODE = "myopic_tree"
HUMAN_SEARCH_MODES = ("legacy", "recalibrated", "myopic_tree")

# Maximum centipawns that human-filtered re-evaluation may add on top of a
# candidate's already-computed full-width Stockfish eval. Re-evaluation
# narrows the opponent's replies to the human top-k, which is deliberate
# human foresight, but a tactical reply outside that shortlist made the
# narrowed search *over-optimistic* -- and because its result then replaced
# the full eval, a blunder could look better than it really was. On
# 2026-12-20, 30...Qd6 had a full-width eval of -410, but the top-3 NN
# replies excluded the pin Qd2 (ranked 10th at 2.6%), so re-evaluation
# returned 0 and the bot played it; ...Bxc4 followed and Qxd6 lost the
# queen. Capping optimism preserves the human shortlist and still lets the
# deeper human-filtered line cloud a move's score, it just cannot turn a
# clearly bad full-width eval into a good-looking one.
REEVAL_OPTIMISM_CAP_CP = 200

# Minimum number of our own candidate moves the ponder shortlists for a
# position it is preparing a reply to (ponderer.ponder). The shortlist is
# `[:search_width]` off the altered NN ranking and is then handed to
# re_evaluate, so at search_width 1 the engine never gets a choice: the single
# shortlisted move is the argmax by construction, Stockfish is asked "which of
# these one moves is best", and the NN's top pick is cached and played
# instantly on the opponent's next move -- skipping check_obvious_move and any
# re-evaluation, because a cached reply is played the moment the position is
# recognised.
#
# Two logged losses came through that path. 2026-08-24, after Nxe4+ dxe4:
# Rd2+ was cached (NN p=0.977) and played in one second, vacating the c-file
# and turning +380 into -432; Rxc8 won a rook outright. 2026-08-25, after
# dxc6+ bxc6: Bxc6+ was cached and played, +569 -> +233, a bishop for a pawn.
# In the second case the raw net had it right (Bd3 0.2276 ahead of Bxc6+
# 0.1505) and the alteration's capture (x1.173) and check (x1.231) multipliers
# flipped the order -- so the shortlist was wrong even though the policy was
# not, which is exactly the case a second opinion is for. Replaying that
# position with the ponder's own 20ms budget, root_moves ['Bxc6+'] returns
# Bxc6+ at +227 and ['Bxc6+', 'Bd3'] returns Bd3 at +615.
#
# Costs no wall clock: the ponder's per-position budget is a fixed
# chess.engine.Limit, so a second candidate splits the same time rather than
# adding to it.
#
# ⚠️ Scoped to the ponder's shortlist of OUR moves only. It deliberately does
# NOT touch ponder_moves' `[:search_width]` slice, which narrows the
# OPPONENT's replies when scoring one of our candidates -- that narrowing is
# load-bearing ("simulates human foresight not being exhaustive", see
# re_evaluate) and is shared with the live move path, so widening it is a
# separate decision with its own strength implications. Nor does it floor
# decide_breadth, which is the calibrated strength knob.
PONDER_MIN_ROOT_MOVES = 2
