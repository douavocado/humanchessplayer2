"""Timing formulas shared by the live client and the offline simulator.

Every duration in a live game that is *decided* (rather than measured) lives
here, so `clients/mp_original.py` and `simulation/` sample identical
distributions. If you tune how long a gesture or wait takes, change it here
and both stay in sync — the simulator's realism depends on it.

All functions take an optional ``rng`` (a ``random.Random``) so the simulator
can seed its draws; the live client omits it and uses the module-level RNG.
"""

from __future__ import annotations

import math
import random as _random
from typing import Optional

# The amount of time we take per move minus the engine calc time, covering
# other aspects (time scrape, position updates, moving pieces etc.). The
# client sleeps up to (time_take - MOVE_DELAY) before executing the move.
#
# Empirically measured from 2,619 recent live moves' [PERF] records:
# main drag/click gesture to move registration mean 0.195s, median 0.194s
# (p25 0.179s, p75 0.209s, p90 0.226s); premove gesture mean 0.193s / median
# 0.191s. The previous 0.25s was an unmeasured placeholder ~55ms too high.
MOVE_DELAY = 0.195
# Time to allow a move to snap onto the board before taking a screenshot.
DRAG_MOVE_DELAY = 0.07
CLICK_MOVE_DELAY = 0.03

# What fraction of a normal move's engine compute an opening-book fast-path
# move costs (see OPENING_BOOK_FAST_PATH). The fast path skips
# calculate_analytics -- the full-width multipv scan plus the uncapped
# depth-12 sharpness scan -- and returns before the premove/ponder
# preparation, so it does strictly less work than any other branch.
#
# Measured headless on a dev box: a book move's make_move costs 0.082s once
# analytics has run, and calculate_analytics itself costs 0.110s, so the fast
# path keeps 0.082 of 0.192s. The RATIO is what transfers between machines,
# not either absolute -- the simulator's compute_time distributions are
# calibrated on the machine that actually runs the client (screen detection
# and mouse automation included) and must not be replaced with dev-box
# timings.
BOOK_FAST_PATH_COMPUTE_FRACTION = 0.43

# Chance a gesture is deliberately fumbled to look human.
MOUSE_SLIP_PROB = 0.03

# _verify_move_registered: poll interval and give-up timeout.
VERIFY_POLL_INTERVAL = 0.04
VERIFY_TIMEOUT = 0.5
# Low-clock failures need fast retries: on a 15s clock the normal 0.5s wait
# plus a 0.1s retry pause burns most of the attempt budget per miss.  In a low
# clock accept a shorter verification window and allow more attempts before
# handing control back to the scan/engine loop.
VERIFY_TIMEOUT_LOW_TIME = 0.15
VERIFY_LOW_TIME_THRESHOLD = 20.0
VERIFY_RETRY_DELAY = 0.1
VERIFY_RETRY_DELAY_LOW_TIME = 0.02
MOVE_RETRY_ATTEMPTS = 2
MOVE_RETRY_ATTEMPTS_LOW_TIME = 4


def move_verify_timeout(own_time: float) -> float:
    """How long to wait for a clicked move to appear before retrying."""
    if float(own_time or 0.0) <= VERIFY_LOW_TIME_THRESHOLD:
        return VERIFY_TIMEOUT_LOW_TIME
    return VERIFY_TIMEOUT


def move_retry_delay(own_time: float) -> float:
    """Pause between failed click attempts (near-zero under time pressure)."""
    if float(own_time or 0.0) <= VERIFY_LOW_TIME_THRESHOLD:
        return VERIFY_RETRY_DELAY_LOW_TIME
    return VERIFY_RETRY_DELAY


def move_retry_attempts(own_time: float) -> int:
    """Attempts per move before returning to the scan/engine loop."""
    if float(own_time or 0.0) <= VERIFY_LOW_TIME_THRESHOLD:
        return MOVE_RETRY_ATTEMPTS_LOW_TIME
    return MOVE_RETRY_ATTEMPTS


def _rng(rng: Optional[_random.Random]) -> _random.Random:
    return rng if rng is not None else _random


def movement_duration(distance: float, mouse_quickness: float,
                      resolution_scale: float,
                      rng: Optional[_random.Random] = None) -> float:
    """Duration for one mouse-movement leg, scaled by distance (Fitts-like)
    and MOUSE_QUICKNESS.

    Shared by drags and click-moves so both gestures move the cursor at the
    same apparent speed. Clamped to [0.04, 0.12] seconds.
    """
    r = _rng(rng)
    jitter = 0.8 + 0.4 * r.random()
    base = 0.023 + mouse_quickness / 3000.0 * jitter * math.sqrt(
        max(float(distance), 0.0) / resolution_scale)
    return min(max(base, 0.04), 0.12)


def drag_settle_sleep(rng: Optional[_random.Random] = None) -> float:
    """Pause between reaching the from-square and picking up the piece."""
    return 0.015 + 0.015 * _rng(rng).random()


def click_settle_sleep(rng: Optional[_random.Random] = None) -> float:
    """Pause after the first click so Lichess registers piece selection."""
    return 0.025 + 0.025 * _rng(rng).random()


def drag_probability(own_time: float) -> float:
    """Chance the move is a drag rather than two clicks; clicking is faster
    so it dominates under time pressure."""
    if own_time < 20:
        return own_time / 25
    return 0.8


# Maximum consecutive quick-pondered ponder_hit chains before returning to the
# full engine path. 0 disables opponent-turn chaining entirely: after a fast
# ponder hit the bot no longer immediately pre-ponders another reply, so two
# fast hits can't lock into a fast->fast streak. With chaining enabled the
# Lichess 60+0 audit cell's emt_lag1_autocorr averaged ~0.20-0.25 vs the ~0.08
# human baseline and saturated the top-tell list (2026-12-26 audit; seeded
# simulation with chaining removed drops it to ~0.07 while movetime mean/CV
# move toward the human baseline).
MAX_PONDER_HIT_CHAIN = 0


def deep_think_threshold(initial_time: float) -> float:
    """TC-scaled threshold (seconds) above which a previous move counts as a
    deep think for turn-to-turn ponder pacing continuity (~1.6s at 60+0,
    ~2.0s at 90+0, ~2.8s at 180+0)."""
    return max(1.4, 2.0 * (max(float(initial_time), 10.0) / 90.0) ** 0.5)


def should_skip_ponder_after_deep_think(
    prev_move_secs: Optional[float],
    initial_time: float,
    rng: Optional[_random.Random] = None,
) -> bool:
    """Probabilistically skip the instant PONDER_DIC fast path right after a
    deep think so a long calculation does not mechanically snap into a 0s
    ponder hit (and starve PONDER_DIC on the following move).

    Returns False on normal/fast previous moves so quick streaks stay fast.
    """
    if prev_move_secs is None:
        return False
    thresh = deep_think_threshold(initial_time)
    if prev_move_secs < thresh:
        return False
    excess = min(1.0, (prev_move_secs - thresh) / (1.5 * thresh))
    skip_prob = 0.65 + 0.25 * excess
    return _rng(rng).random() < skip_prob


def ponder_response_wait(initial_time: float, quickness: float,
                         rng: Optional[_random.Random] = None,
                         pace_sf: float = 1.0,
                         prev_move_secs: Optional[float] = None) -> float:
    """Wait before playing a pre-pondered (PONDER_DIC) response — the human
    'recognise the expected reply' pause, scaled by time control.

    ``pace_sf`` is the engine's combined scale for this wait
    (Engine.ponder_pace_sf = PACE_SCALE x game_ponder_snap_sf): ponder
    hits are ~30% of all moves and sit right at the 1-second "instant move"
    boundary, so coupling this wait to the game's character is what gives
    the instant-move rate its game-to-game spread (a fast game recognises
    expected replies near-instantly, a grinding game double-checks them).
    The wide jitter serves the same feature within a game.

    When ``prev_move_secs`` is provided, a ponder hit right after a deep
    think pauses longer to verify the line (breaking the mechanical 3s -> 0s
    sawtooth), while a ponder hit after a fast move stays crisp.
    """
    base_time = 0.27 * quickness * initial_time ** 1.1 / (100 + initial_time ** 0.7)
    wait = base_time * pace_sf * (0.45 + 0.9 * _rng(rng).random())
    if prev_move_secs is not None:
        thresh = deep_think_threshold(initial_time)
        if prev_move_secs >= thresh:
            excess = min(1.5, (prev_move_secs / thresh) - 0.5)
            wait = wait * (1.0 + 0.65 * excess) + 0.35 * excess
        elif prev_move_secs < 0.7:
            wait *= 0.80
    return wait


def scramble_response_wait(rng: Optional[_random.Random] = None) -> float:
    """Wait before firing a pondered move in a <10s time scramble."""
    return 0.1 * (0.8 + 0.4 * _rng(rng).random())


def resign_pause(rng: Optional[_random.Random] = None) -> float:
    """Human hesitation between deciding to resign and clicking resign."""
    return 2 + 3 * _rng(rng).random()


# ---------------------------------------------------------------------------
# Contingent Reaction Floor (anti-superhuman reaction gate)
# ---------------------------------------------------------------------------
# Total wall-clock response time (turn detected -> move registered) floor for
# moves that are *contingent* on an *unpredictable* opponent move.
#
# Scaled smoothly by min(own_time, initial_time) via a saturating Hill curve:
#   - ~0.40s physiological median in deep scrambles (<10s left, any TC)
#   - ~0.50s median at 1+0 full clock (60s)
#   - ~0.89s median at 3+0 full clock (180s)
#   - ~1.29s median at 5+0 full clock (300s)
#   - ~2.00s median at 10+0 full clock (600s; drops smoothly to ~0.41s when
#     a 10+0 game burns down to 10s remaining)
CONTINGENT_FLOOR_PHYSIOLOGICAL_MIN = 0.40
CONTINGENT_FLOOR_HARD_MIN = 0.36
CONTINGENT_FLOOR_600S_ANCHOR = 2.00
CONTINGENT_FLOOR_HALF_SAT = 455.0
CONTINGENT_FLOOR_EXPONENT = 1.60
CONTINGENT_FLOOR_JITTER_SD = 0.14
CONTINGENT_FLOOR_JITTER_BOUNDS = (0.82, 1.38)

# In <10s time scrambles, allow a small (~4%) "lucky pre-committed guess"
# bypass ONLY when the move was already legal before the opponent moved (never
# on newly-legal moves / check evasions / captures on newly occupied squares,
# and never when scooping up an opponent blunder).
CONTINGENT_SCRAMBLE_BYPASS_TIME = 10.0
CONTINGENT_SCRAMBLE_BYPASS_PROB = 0.04


def expected_gesture_secs(own_time: float) -> float:
    """Expected wall-clock duration of the upcoming mouse gesture up to move
    registration (mouseUp for drag, second click for click-move)."""
    return 0.13 + 0.04 * drag_probability(max(float(own_time), 0.0))


def contingent_reaction_floor_median(own_time: float, initial_time: float) -> float:
    """Deterministic median total-response-time floor (seconds) as a smooth
    sublinear function of remaining and initial clock time."""
    init_cap = max(float(initial_time or 60.0), 1.0)
    t_eff = max(0.0, min(float(own_time), init_cap))
    p = CONTINGENT_FLOOR_EXPONENT
    k_p = CONTINGENT_FLOOR_HALF_SAT ** p
    ref_p = 600.0 ** p
    amp = (
        (CONTINGENT_FLOOR_600S_ANCHOR - CONTINGENT_FLOOR_PHYSIOLOGICAL_MIN)
        * (k_p + ref_p)
        / ref_p
    )
    t_p = t_eff ** p
    return CONTINGENT_FLOOR_PHYSIOLOGICAL_MIN + amp * t_p / (k_p + t_p)


def sample_contingent_reaction_floor(
    own_time: float,
    initial_time: float,
    *,
    newly_legal: bool = True,
    opp_blundered: bool = False,
    rng: Optional[_random.Random] = None,
) -> Optional[float]:
    """Sample a jittered total-response-time floor (seconds), or ``None`` on
    the rare `<10s` pre-legal lucky-guess bypass."""
    r = _rng(rng)
    if (
        float(own_time) < CONTINGENT_SCRAMBLE_BYPASS_TIME
        and not newly_legal
        and not opp_blundered
        and r.random() < CONTINGENT_SCRAMBLE_BYPASS_PROB
    ):
        return None

    median = contingent_reaction_floor_median(own_time, initial_time)
    lo, hi = CONTINGENT_FLOOR_JITTER_BOUNDS
    jitter = min(hi, max(lo, math.exp(r.gauss(0.0, CONTINGENT_FLOOR_JITTER_SD))))
    return max(CONTINGENT_FLOOR_HARD_MIN, median * jitter)


def contingent_reaction_floor_for_move(
    curr_board,
    move_uci: str,
    own_time: float,
    initial_time: float,
    *,
    prev_board=None,
    prev_prev_board=None,
    last_moves: Optional[list[str]] = None,
    is_primary_ponder: bool = False,
    opp_blundered: bool = False,
    rng: Optional[_random.Random] = None,
):
    """Evaluate contingency + predictability for ``move_uci`` and sample a
    reaction floor only when required (zero RNG draws otherwise).

    Returns ``(floor_secs_or_None, ReactionAssessment)``.
    """
    from common.board_information import assess_move_contingency

    assessment = assess_move_contingency(
        curr_board,
        move_uci,
        prev_board=prev_board,
        prev_prev_board=prev_prev_board,
        last_moves=last_moves,
        is_primary_ponder=is_primary_ponder,
    )
    if not assessment.requires_reaction_floor:
        return None, assessment

    floor_secs = sample_contingent_reaction_floor(
        own_time,
        initial_time,
        newly_legal=assessment.newly_legal,
        opp_blundered=opp_blundered,
        rng=rng,
    )
    return floor_secs, assessment
