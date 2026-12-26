#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  4 15:43:23 2024

@author: james
"""

import os
import pyautogui
import random
import chess
import ctypes
import time
import datetime
import cv2
import numpy as np

from common.custom_cursor import CustomCursor
from common.platform_compat import active_window_title, is_capslock_on, play_sound
from common.game_history import record_completed_game

from engine import Engine
from common.constants import (
    QUICKNESS,
    MOUSE_QUICKNESS,
    DIFFICULTY,
    RESOLUTION_SCALE,
    REMATCH_PROBABILITY,
    REMATCH_PRE_DELAY_RANGE,
    REMATCH_RESPONSE_WAIT_RANGE,
)
from common.search_constants import (
    FAST_PONDER_MAX_WIDTH,
    FAST_PONDER_MIN_CLOCK,
    FAST_PONDER_TIME_ALLOWED,
    FAST_PONDER_WIDTH_OFFSET,
)
from common.move_timing import (MOVE_DELAY, DRAG_MOVE_DELAY, CLICK_MOVE_DELAY,
                                movement_duration, drag_settle_sleep,
                                click_settle_sleep, drag_probability,
                                MAX_PONDER_HIT_CHAIN,
                                contingent_reaction_floor_for_move,
                                expected_gesture_secs,
                                ponder_response_wait, scramble_response_wait,
                                should_skip_ponder_after_deep_think,
                                resign_pause,
                                VERIFY_POLL_INTERVAL, VERIFY_TIMEOUT,
                                move_verify_timeout, move_retry_delay,
                                move_retry_attempts)
from common.board_information import was_move_pre_legal_before_opp
from common.utils import patch_fens, check_safe_premove, scramble_fire_veto, scraped_fen_sanity_issues, InvalidPositionError, premove_render_placement, highlights_contradict_move, reconcile_position_history
from common.logging import get_logger, LogLevel, LegacyLoggerAdapter

from chessimage.image_scrape_utils import (SCREEN_CAPTURE, START_X, START_Y, STEP, capture_board, capture_top_clock, premove_is_pending,
                                           capture_bottom_clock, capture_all_regions, get_fen_from_image, check_fen_last_move_bottom,
                                           read_clock, find_initial_side, detect_last_move_from_img, check_turn_from_last_moved,
                                           capture_rating_agreed)

# Site behaviour (game lifecycle) is chosen by the active calibration
# profile's "site" field, so which site we are playing on is separate from
# which screen the coordinates were measured on. See docs/site-abstraction.md.
from sites import (
    SiteActions,
    get_site_for_config,
    site_from_window_title,
    site_url_for,
)

SITE = get_site_for_config()


def _reread_clock_alternate_states(capture_fn):
    """
    Retry a clock at the site's non-primary clock positions.

    Lichess parks the clock in a different place before the first move, so a
    clock that is unreadable at the play position may still be readable
    there. A site whose clock never moves declares only one state, and this
    becomes a no-op rather than two wasted screen captures of the same box.
    """
    for state in SITE.live_clock_states[1:]:
        res = read_clock(capture_fn(state=state))
        if res is not None:
            return res
    return None


def _site_actions():
    """
    Hand the site the client capabilities it needs to drive the UI.

    The caps-lock guard and the decision to act at all stay with the caller;
    this only carries humanised clicking, waiting and log appending across to
    whichever site is active.
    """
    def _log(message):
        global LOG
        LOG += message

    def _scroll(clicks, x, y):
        pyautogui.moveTo(int(x), int(y), duration=0.05)
        pyautogui.scroll(int(clicks))

    return SiteActions(
        click=click_mouse,
        sleep=time.sleep,
        log=_log,
        navigate_url=navigate_browser_url,
        scroll=_scroll,
    )

# Button detection and the calibrated resign position are now consulted by
# the active site (sites/), which also owns the fallbacks for when either is
# unavailable - so the client no longer imports them just to hold an
# availability flag.

# import threading
# from multiprocessing import Process, Manager

# pyautogui sleeps PAUSE after every mouseDown/mouseUp/click - at the default
# 0.1s that adds ~0.2s of dead time per move on top of the actual gestures
pyautogui.PAUSE = 0.02


def save_debug_screenshot(prefix: str, board_img=None, clock_imgs=None, extra_info=None):
    """
    Save comprehensive debug screenshots when errors occur.
    
    Uses the unified logging system's error directory when available,
    falls back to Error_files/ for backwards compatibility.
    
    Args:
        prefix: Error type prefix (e.g. "linking_move_error", "turn_detection_error")
        board_img: The board image if available
        clock_imgs: Dict with 'top' and 'bottom' clock images if available
        extra_info: Dict with additional info to save (fens, positions, etc.)
    
    Returns:
        List of saved filenames for logging
    """
    logger = get_logger()
    saved_files = []
    
    # Use new logging system if available, otherwise fallback to legacy
    if logger is not None:
        # Save using unified logging system
        try:
            full_screen = SCREEN_CAPTURE.capture()
            if full_screen is not None:
                path = logger.save_error_image(f"{prefix}_fullscreen", full_screen[:,:,:3])
                if path:
                    saved_files.append(str(path))
        except Exception:
            pass
        
        if board_img is not None:
            path = logger.save_error_image(f"{prefix}_board", board_img.astype(np.uint8))
            if path:
                saved_files.append(str(path))
        
        if clock_imgs is not None:
            if 'top' in clock_imgs and clock_imgs['top'] is not None:
                path = logger.save_error_image(f"{prefix}_top_clock", clock_imgs['top'])
                if path:
                    saved_files.append(str(path))
            if 'bottom' in clock_imgs and clock_imgs['bottom'] is not None:
                path = logger.save_error_image(f"{prefix}_bottom_clock", clock_imgs['bottom'])
                if path:
                    saved_files.append(str(path))
        
        if extra_info is not None:
            path = logger.save_error_context(prefix, extra_info)
            saved_files.append(str(path))
    else:
        # Fallback to legacy Error_files directory
        timestamp = str(datetime.datetime.now()).replace(" ", "_").replace(":", "-")
        base_name = f"{prefix}_{timestamp}"
        
        os.makedirs("Error_files", exist_ok=True)
        
        try:
            full_screen = SCREEN_CAPTURE.capture()
            if full_screen is not None:
                full_path = os.path.join("Error_files", f"{base_name}_fullscreen.png")
                cv2.imwrite(full_path, full_screen[:,:,:3])
                saved_files.append(full_path)
        except Exception:
            pass
        
        if board_img is not None:
            board_path = os.path.join("Error_files", f"{base_name}_board.png")
            cv2.imwrite(board_path, board_img.astype(np.uint8))
            saved_files.append(board_path)
        
        if clock_imgs is not None:
            if 'top' in clock_imgs and clock_imgs['top'] is not None:
                top_path = os.path.join("Error_files", f"{base_name}_top_clock.png")
                cv2.imwrite(top_path, clock_imgs['top'])
                saved_files.append(top_path)
            if 'bottom' in clock_imgs and clock_imgs['bottom'] is not None:
                bot_path = os.path.join("Error_files", f"{base_name}_bottom_clock.png")
                cv2.imwrite(bot_path, clock_imgs['bottom'])
                saved_files.append(bot_path)
        
        if extra_info is not None:
            info_path = os.path.join("Error_files", f"{base_name}_info.txt")
            with open(info_path, 'w') as f:
                for key, value in extra_info.items():
                    f.write(f"{key}: {value}\n")
            saved_files.append(info_path)
    
    return saved_files


# global variables
FEN_NO_CAP = 8 # the max number of successive fens e store from the most recent position
SCRAPE_EVERY = 0.5 # the time gap between scraping
# Rating OCR is optional (a missing rating just skips the rating pacing
# factor); making the first move is not. A missing/shifted row used to let
# capture_rating_agreed + rule-berserk retries spend 30s+ in setup, and a
# Lichess 3+0 noStart game is abandoned after ~20s (2026-12-20 Game 9:
# "Black didn't move", 0 moves, then the arena had dropped us).
GAME_START_RATING_BUDGET = 2.5
RULE_BERSERK_RATING_RETRY_BUDGET = 0.5
# MOVE_DELAY / DRAG_MOVE_DELAY / CLICK_MOVE_DELAY now live in
# common/move_timing.py, shared with the offline simulator.

CURSOR = CustomCursor() # mouse control object which simulates human-like movement with mouse

# Logging - uses unified logging system via legacy adapter for backwards compatibility
# The actual log file is managed by SessionLogger (initialised in main.py)
LOG = LegacyLoggerAdapter(channel="client")
     
ENGINE = Engine(playing_level=DIFFICULTY)

# TODO: incorporate settings for increment games and beserk games
GAME_INFO = {"playing_side": None,
                  "self_initial_time": None,
                  "opp_initial_time": None,
                  # The time control's starting clock, before any berserk
                  # halving. self_initial_time is the effective pacing clock;
                  # this stays the real control (e.g. 180s for a berserked
                  # 3+0) so short-TC pacing allowances don't misread a
                  # berserk-halved clock as a shorter time control.
                  "base_initial_time": None,
                  "opp_rating": None,
                  "self_rating": None,
                  # Wall-clock time the game was set up, used to sanity-check
                  # clock readings against how long the game has actually been
                  # running (see _detect_berserk).
                  "game_start_wall": None,
                  "caps_lock_used": False,
                  "bot_moves": 0,
                  "resigned_by_bot": False} # these statistics don't change within a game

LAST_GAME_END_SIGNAL = None
LAST_KNOWN_SELF_RATING = None

CASTLING_RIGHTS_FEN = "KQkq"

DYNAMIC_INFO = {"fens":[],
                     "self_clock_times":[],
                     "opp_clock_times":[],
                     "last_moves": []}


PONDER_DIC = {}
LAST_MOVE_SECS = None
PONDER_CHAIN_LEN = 0
TURN_DETECTED_AT = None

# Uncapped mirror of the position history for the current game, as EPD strings
# (placement + turn + castling + legal-ep, i.e. exactly what FIDE repetition
# compares). DYNAMIC_INFO["fens"] is capped at FEN_NO_CAP, which is far too
# short to see a threefold coming: a knight/queen shuffle spans 12+ plies.
POSITION_HISTORY = []

HOVER_SQUARE = None

# Performance tracking
SCAN_TIMES = []  # Track recent scan times for performance monitoring
SCAN_LOG_INTERVAL = 10  # Log performance summary every N scans

# Move timing tracking - for measuring realised move time vs executed move time
MOVE_TIMING = {
    "move_decision_time": None,      # When we decided to make the move
    "move_execution_end_time": None, # When mouse execution finished
    "clock_before_move": None,       # Our clock time before the move
    "move_uci": None,                # The move we made
    "mouse_time_ms": None,           # Time spent on mouse movement
    "waiting_for_clock": False       # Whether we're waiting to detect clock change
}

# Guard against acting twice off stale vision. Set when a move's clicks are
# successfully executed, cleared whenever a scan is adopted into
# DYNAMIC_INFO (even one showing an unchanged board - that is positive
# evidence the move never registered, so a retry is then correct). While
# set, check_our_turn() may not trigger another move: every duplicate
# move/premove observed in the wild came from acting on a fen frozen by
# discarded mid-animation scans.
AWAITING_FRESH_SCAN = False

# Board placement the site is expected to be *drawing* while our queued
# premove sits unconfirmed on it, or None. Sites show a premove immediately,
# with the piece already on its destination, before the opponent has moved -
# so the drawn board is frequently one that never existed and could not
# exist (premove Bxe5 expecting a recapture, opponent plays elsewhere, and
# our bishop is drawn standing on our own knight). Such a frame links to
# nothing, and adopting it wipes the fen history and hands the engine a
# position that is not on the server, which is how a live game came to try
# an illegal move. Recorded when the premove is clicked and cleared as soon
# as any scan links, since by then the premove has either played or been
# cancelled.
PREMOVE_RENDER_PLACEMENT = None

# Whether we have already noted the current premove-drawing episode, so the
# log records it once rather than on every scan of a board that is not
# changing.
PREMOVE_FRAME_LOGGED = False

# Active queued premove state for consecutive (follow-on) premoves:
# - QUEUED_PREMOVE_UCI: UCI of our currently queued premove awaiting opponent move.
# - QUEUED_PREMOVE_BASE_BOARD_FEN: board placement (opponent to move) on which
#   the premove was queued, so await_move can tell "still waiting on opponent"
#   apart from "opponent moved and our premove fired".
# - CONSECUTIVE_PREMOVE_COUNT: number of consecutive premoves that have fired
#   in the current chain (reset whenever we play a normal turn).
# - LAST_FOLLOWON_PREMOVE_EPD: prevents querying/casting a follow-on premove
#   more than once for the same opponent-to-move position.
QUEUED_PREMOVE_UCI = None
QUEUED_PREMOVE_BASE_BOARD_FEN = None
CONSECUTIVE_PREMOVE_COUNT = 0
LAST_FOLLOWON_PREMOVE_EPD = None

# A board crop whose bright-pixel share is below this is not a chessboard at
# all - the browser is on a blank/loading page or another page/tab entirely.
# Real chess.com/Lichess boards read 0.40-0.51 bright (half the squares are
# light); a dark page reads 0.0. While the frame is not a board the scan loop
# must not act on the stale position (nor save debug screenshots every scan),
# so it skips the scan, backs off, and resumes as soon as the board is back.
BOARD_BLANK_BRIGHT_FRACTION = 0.10
BLANK_BOARD_BACKOFF = 0.25
# Whether the last captured board frame was blank (not a chessboard). Set by
# update_dynamic_info_from_fullimage; while set, await_move keeps waiting
# instead of offering the stale position to the engine.
BOARD_NOT_VISIBLE = False

# Below this much time on our own clock, use a tighter confirmation delay
# for unlinkable / highlight-contradicting scans rather than skipping
# confirmation outright. Skipping confirmation under 15s adopted single-frame
# chess.com piece-slide animations (off-centre rook -> bishop, mid-slide rook
# over an intermediate square, rook straddling two squares -> empty board),
# costing 2.4-3.2s per rejected illegal move and triggering fake
# INSUFFICIENT_MATERIAL game ends. Normal linked moves never call confirmation.
RESYNC_CONFIRM_MIN_TIME = 15
RESYNC_CONFIRM_DELAY = 0.15
RESYNC_CONFIRM_LOW_TIME_DELAY = 0.08

# --- berserk auto-detect ---------------------------------------------------
# Berserk halves a player's clock at the start of an arena game, and the only
# evidence the client ever gets is the clock reading itself. A single clock
# misread looks exactly the same, so the halving needs corroboration rather
# than one sub-threshold reading.
#
# The trigger is proportional (initial/2), so the window a misread has to
# land in grows with the clock: at 1+0 a misread must reach 30s, but at 3+0
# it only has to reach 90s, which a "3:00" scanned as "1:00" clears easily.
# That is exactly what happened in logs/sessions/2026-08-16_19-51-54, where
# one bad frame on move 1 of a 3+0 game permanently halved self_initial_time
# and mis-paced every remaining move of two games out of three.
#
# Number of consecutive readings of the same clock that must all sit at or
# below half the initial time. A genuine berserk holds from the first move
# onward, so it still registers within the move-5 window; a transient misread
# does not survive the next scan. "At or below" matters: Lichess shows the
# berserked clock as exactly initial/2 at the start (and rounding can keep it
# there for a scan), so a strict `<` missed games whose first readings were
# 3+0's "1:30" (=90s) rather than 89s.
BERSERK_CONFIRM_SCANS = 2
# A berserked clock starts at initial/2 and burns real time from there, so it
# can never sit further below initial/2 than the game has actually been
# running. The slack absorbs server-side lag, our own scan latency and the
# clock's second-level rounding.
BERSERK_WALL_SLACK = 10.0
# Berserk only exists inside the move-5 window (inclusive, since the second
# confirmation reading can arrive right as the game rolls over to fullmove 5);
# past that a low clock is just a low clock.
BERSERK_MAX_FULLMOVE = 5




def _movement_duration(distance):
    """One mouse-leg duration — formula shared with the simulator via
    common/move_timing.py."""
    return movement_duration(distance, MOUSE_QUICKNESS, RESOLUTION_SCALE)


def drag_mouse(from_x, from_y, to_x, to_y, tolerance=0):
    """ Make human drag and drop move with human mouse speed and randomness in mind.
        Uses optimised Bezier curves that are faster at higher resolutions.
        
        Returns True if move was made successfully, else if mouse slip was made return False.
    """
    global LOG
    
    # 1 in 100 moves, we simulate a potential mouse slip
    successful = True
    if np.random.random() < 0.03:
        # Mouse slip mode: allow larger offset but still keep within safe zone
        slip_tolerance = tolerance * 1.5
        offset_x = np.clip(np.random.randn()*slip_tolerance, - STEP/3, STEP/3)
        offset_y = np.clip(np.random.randn()*slip_tolerance, - STEP/3, STEP/3)
        if np.abs(offset_x) > STEP/3.5 or np.abs(offset_y) > STEP/3.5:
            successful = False
    else:
        # Normal mode: keep clicks well within centre of square
        # Use tighter clip to ensure we stay in safe zone (~30% of square from centre)
        offset_x = np.clip(np.random.randn()*tolerance, - STEP/4, STEP/4)
        offset_y = np.clip(np.random.randn()*tolerance, - STEP/4, STEP/4)
    
    # From position: small random offset to appear human
    new_from_x = from_x + tolerance * 0.5 * (np.random.random() - 0.5)
    new_from_y = from_y + tolerance * 0.5 * (np.random.random() - 0.5)
    new_to_x = to_x + offset_x
    new_to_y = to_y + offset_y
    
    current_x, current_y = pyautogui.position()
    from_distance = np.sqrt((new_from_x - current_x)**2 + (new_from_y - current_y)**2)
    to_distance = np.sqrt((new_from_x - new_to_x)**2 + (new_from_y - new_to_y)**2)
    
    duration_from = _movement_duration(from_distance)
    duration_to = _movement_duration(to_distance)
    
    drag_start = time.time()
    
    # Use quick_move_to for faster human-like curves
    CURSOR.quick_move_to([new_from_x, new_from_y], duration=duration_from, resolution_scale=RESOLUTION_SCALE)
    
    # Tiny pause to ensure cursor has settled before picking up piece
    time.sleep(drag_settle_sleep())
    
    pyautogui.mouseDown()
    CURSOR.quick_move_to([new_to_x, new_to_y], duration=duration_to, resolution_scale=RESOLUTION_SCALE)
    pyautogui.mouseUp()
    
    actual_duration = (time.time() - drag_start) * 1000
    
    planned_ms = (duration_from + duration_to) * 1000
    LOG += f"[PERF] Drag: planned={planned_ms:.0f}ms, actual={actual_duration:.0f}ms, dist={from_distance:.0f}+{to_distance:.0f}px\n"

    return successful

def click_to_from_mouse(from_x, from_y, to_x, to_y, tolerance=0):
    """ Exactly the same as drag mouse, but sometimes we mix it up by clicking two squares
        rather than click and drag for variation. Uses optimised human-like Bezier curves.
        
        Returns True if move was made successfully, else False if mouse slip was made.    
    """
    global LOG
    
    # 1 in 100 moves, we simulate a potential mouse slip
    successful = True
    if np.random.random() < 0.03:
        # Mouse slip mode: allow larger offset but still keep within safe zone
        slip_tolerance = tolerance * 1.5
        offset_x = np.clip(np.random.randn()*slip_tolerance, - STEP/3, STEP/3)
        offset_y = np.clip(np.random.randn()*slip_tolerance, - STEP/3, STEP/3)
        if np.abs(offset_x) > STEP/3.5 or np.abs(offset_y) > STEP/3.5:
            successful = False
    else:
        # Normal mode: keep clicks well within centre of square
        # Use tighter clip to ensure we stay in safe zone (~25% of square from centre)
        offset_x = np.clip(np.random.randn()*tolerance, - STEP/4, STEP/4)
        offset_y = np.clip(np.random.randn()*tolerance, - STEP/4, STEP/4)
    
    # From position: small random offset to appear human
    new_from_x = from_x + tolerance * 0.5 * (np.random.random() - 0.5)
    new_from_y = from_y + tolerance * 0.5 * (np.random.random() - 0.5)
    new_to_x = to_x + offset_x
    new_to_y = to_y + offset_y
    
    current_x, current_y = pyautogui.position()
    from_distance = np.sqrt((new_from_x - current_x)**2 + (new_from_y - current_y)**2)
    to_distance = np.sqrt((new_from_x - new_to_x)**2 + (new_from_y - new_to_y)**2)
    
    duration_from = _movement_duration(from_distance)
    duration_to = _movement_duration(to_distance)
    
    click_start = time.time()
    
    # Use quick_move_to for faster human-like curves
    CURSOR.quick_move_to([new_from_x, new_from_y], duration=duration_from, resolution_scale=RESOLUTION_SCALE)
    pyautogui.click(button="left")
    
    # Small delay after first click to let Lichess register piece selection
    time.sleep(click_settle_sleep())
    
    CURSOR.quick_move_to([new_to_x, new_to_y], duration=duration_to, resolution_scale=RESOLUTION_SCALE)
    pyautogui.click(button="left")
    
    actual_duration = (time.time() - click_start) * 1000
    
    planned_ms = (duration_from + duration_to) * 1000
    LOG += f"[PERF] Click: planned={planned_ms:.0f}ms, actual={actual_duration:.0f}ms, dist={from_distance:.0f}+{to_distance:.0f}px\n"
    
    return successful

def click_mouse(x, y, tolerance=0, clicks=1, duration=0.5):
    new_x = x + tolerance * (np.random.random() - 0.5)
    new_y = y + tolerance * (np.random.random() - 0.5)
    
    CURSOR.move_to([new_x, new_y], duration=duration, steady=True)
    if clicks > 0:
        pyautogui.click(button="left", clicks=clicks)


def navigate_browser_url(url, address_bar_pos=(520, 56)):
    """Focus the browser address bar with a humanised click, type `url`, and press Enter."""
    ax, ay = address_bar_pos
    click_mouse(ax, ay, tolerance=16, clicks=1, duration=np.random.uniform(0.25, 0.5))
    time.sleep(0.15)
    pyautogui.hotkey("ctrl", "l")
    time.sleep(0.15)
    pyautogui.write(str(url), interval=float(np.random.uniform(0.018, 0.035)))
    time.sleep(0.12)
    pyautogui.press("enter")


def ensure_browser_on_site(timeout=15.0):
    """Make the browser display the site bound to the active calibration profile.

    The profile's ``calibration_info.site`` already selects the behaviour layer
    (``SITE``); this makes the visible page follow the same attribute. If the
    active window title shows the other site -- or cannot be identified at all
    -- the profile's home URL is typed into the address bar and Enter pressed,
    then the title is polled until the expected site is visible.

    Returns True when the browser is on the expected site, else False.
    """
    global LOG
    desired = getattr(SITE, "name", None) or "lichess"
    url = site_url_for(desired)
    title = active_window_title()
    current = site_from_window_title(title)
    if current == desired:
        LOG += "Browser already on site {} ({}). \n".format(desired, title or "unknown title")
        write_log()
        return True
    if is_capslock_on():
        LOG += "Tried to switch browser to {} but failed as caps lock is on. \n".format(desired)
        write_log()
        return False
    LOG += "Browser is on {} (title={!r}); navigating to {} for profile site {}. \n".format(
        current or "unknown site", title, url, desired)
    write_log()
    navigate_browser_url(url)
    deadline = time.time() + float(timeout)
    while time.time() < deadline:
        time.sleep(0.5)
        title = active_window_title()
        if site_from_window_title(title) == desired:
            LOG += "Browser switched to site {} ({}). \n".format(desired, title)
            write_log()
            return True
    LOG += "WARNING: Browser did not show site {} within {}s after navigating to {} (title={!r}). \n".format(
        desired, timeout, url, title)
    write_log()
    return False


def scrape_move_change(side):
    im = SCREEN_CAPTURE.capture((int(START_X),int(START_Y), int(8*STEP), int(8*STEP)))
    return get_move_change(im[:,:,:3], bottom=side)

def get_move_change(image, bottom='w'):
    """ If there has been a move change detected (indicated by colours) on the screenshot,
        then returns the two squares in a list of two. Otherwise, returns None. """
    board_width, board_height = image.shape[:2]
    tile_width = board_width/8
    tile_height = board_height/8
    epsilon = 5
    if bottom == 'w':
        row_dic = {0:'8',1:'7',2:'6',3:'5',4:'4',5:'3',6:'2',7:'1'}
        column_dic = {0:'a',1:'b',2:'c',3:'d',4:'e',5:'f',6:'g',7:'h'}
    else:
        row_dic = {0:'1',1:'2',2:'3',3:'4',4:'5',5:'6',6:'7',7:'8'}
        column_dic = {0:'h',1:'g',2:'f',3:'e',4:'d',5:'c',6:'b',7:'a'}
    
    detected = []
    colours = set()
    for i in range(64):
        column_i = i%8
        row_i = i // 8
        pixel_x = int(tile_width*column_i + epsilon)
        pixel_y = int(tile_height*row_i + epsilon)
        rgb = image[pixel_y, pixel_x, :]
        colours.add(tuple(rgb))
        if (rgb == [143,155,59]).all() or (rgb == [205, 211, 145]).all() or (rgb == [95, 92, 60]).all():
            detected.append(column_dic[column_i]+row_dic[row_i])
            
    if len(detected) == 0:
        return None
    elif len(detected) != 2:
        #print("Unexpectedly found {} detected change squares: {}".format(len(detected), detected))
        # this tends to happen alot when premoving
        return None
    else:
        return [detected[0]+detected[1], detected[1] + detected[0]]

def new_game_found(expected_time=None):
    """ Uses screenshot to detect whether we have started new game.

    Args:
        expected_time: Optional expected initial time in seconds to validate against.

    Returns None if not, else returns our starting initial time in seconds.
    """
    return SITE.detect_new_game(expected_time=expected_time)

def await_new_game(timeout=180, expected_time=None, stop_check=None, stop_check_interval=5.0):
    global LOG
    time_start = time.time()
    last_stop_check = time_start
    while time.time() - time_start < timeout:
        res = new_game_found(expected_time=expected_time)
        if res is not None:
            sound_file = "assets/audio/new_game_found.mp3"
            play_sound(sound_file)
            return res
        if stop_check is not None:
            now = time.time()
            if now - last_stop_check >= stop_check_interval:
                last_stop_check = now
                try:
                    if stop_check():
                        return None
                except Exception:
                    pass

    if stop_check is not None:
        try:
            if stop_check():
                return None
        except Exception:
            pass

    if hasattr(SITE, "is_search_in_progress") and SITE.is_search_in_progress():
        LOG += (
            f"Matchmaking search still active on screen after {timeout}s "
            f"(expected_time={expected_time}). \n"
        )
        write_log()
        return None

    debug_files = save_debug_screenshot(
        "new_game_timeout",
        extra_info={'timeout': timeout, 'expected_time': expected_time})
    LOG += "ERROR: No new game found within {}s (expected_time={}). Debug files: {}. \n".format(
        timeout, expected_time, debug_files)
    write_log()

    sound_file = "assets/audio/alert.mp3"
    play_sound(sound_file)
    return None

def set_game(starting_time):
    ''' Once client has found game, sets up game parameters. '''
    global HOVER_SQUARE, GAME_INFO, LAST_KNOWN_SELF_RATING, LOG, CASTLING_RIGHTS_FEN, DYNAMIC_INFO, PONDER_DIC, LAST_MOVE_SECS, PONDER_CHAIN_LEN, TURN_DETECTED_AT, AWAITING_FRESH_SCAN, PREMOVE_RENDER_PLACEMENT, LAST_GAME_END_SIGNAL, BOARD_NOT_VISIBLE, QUEUED_PREMOVE_UCI, QUEUED_PREMOVE_BASE_BOARD_FEN, CONSECUTIVE_PREMOVE_COUNT, LAST_FOLLOWON_PREMOVE_EPD
    # POSITION_HISTORY is mutated in place (cleared, not rebound), so no global needed for it

    # resetting hover square
    HOVER_SQUARE = None
    TURN_DETECTED_AT = None
    AWAITING_FRESH_SCAN = False
    BOARD_NOT_VISIBLE = False
    PREMOVE_RENDER_PLACEMENT = None
    QUEUED_PREMOVE_UCI = None
    QUEUED_PREMOVE_BASE_BOARD_FEN = None
    CONSECUTIVE_PREMOVE_COUNT = 0
    LAST_FOLLOWON_PREMOVE_EPD = None
    LAST_GAME_END_SIGNAL = None
    GAME_INFO["caps_lock_used"] = False
    GAME_INFO["bot_moves"] = 0
    GAME_INFO["resigned_by_bot"] = False
    # getting game information, including the side the player is playing and the initial time
    board_img = capture_board()

    # Ratings are read once here and cached for the whole game, so a single
    # misread frame biases every move time until the game ends (2026-08-23:
    # "(1803)" read as "(1203)" and the game was paced against a rating gap
    # that did not exist). capture_rating_agreed re-reads until the frames
    # agree, and returns None rather than a value it cannot corroborate.
    opp_rating = capture_rating_agreed(
        side="opp", deadline=time.monotonic() + GAME_START_RATING_BUDGET)
    own_rating = capture_rating_agreed(
        side="own", deadline=time.monotonic() + GAME_START_RATING_BUDGET)
    GAME_INFO["opp_rating"] = opp_rating
    GAME_INFO["self_rating"] = own_rating
    if own_rating is not None:
        LAST_KNOWN_SELF_RATING = own_rating
    LOG += "Detected ratings: Opponent: {}, Self: {} \n".format(opp_rating, own_rating)
    
    GAME_INFO["self_initial_time"] = starting_time
    GAME_INFO["opp_initial_time"] = starting_time
    GAME_INFO["base_initial_time"] = starting_time
    GAME_INFO["game_start_wall"] = time.time()

    # find out our side
    # The board can still be rendering right after the game is found, so
    # retry for a few seconds before giving up
    side = find_initial_side()
    side_detect_deadline = time.time() + 3.0
    while side is None and time.time() < side_detect_deadline:
        time.sleep(0.25)
        side = find_initial_side()
    if side is None:
        debug_files = save_debug_screenshot(
            "side_detection_failure", board_img=board_img,
            extra_info={'starting_time': starting_time})
        LOG += "ERROR: Could not detect playing side after retries. Board might be obscured or setup failed. Aborting game setup. Debug files: {}. \n".format(debug_files)
        write_log()
        return False

    # Re-capture the board: the first capture may predate the board render
    # (and as black the opponent may already have moved)
    board_img = capture_board()

    GAME_INFO["playing_side"] = side
    if GAME_INFO["playing_side"] == chess.WHITE:
        bottom = "w"
    else:
        bottom = "b"
    
    if bottom == "w":
        # assume it is our turn
        turn = chess.WHITE
    else:
        # check if move has been played
        move_res = detect_last_move_from_img(board_img)
        if len(move_res) == 0:
            turn = chess.WHITE
        else:
            turn = chess.BLACK

    starting_fen = get_fen_from_image(board_img, bottom=bottom, turn=turn)    
    
    # check turn is in fact our turn
    if check_fen_last_move_bottom(starting_fen, board_img, bottom) == False:
        LOG += "ERROR: Checking bottom unsuccessful, error. Trying again by switching the turn of starting fen. \n"
        dummy_board = chess.Board(starting_fen)
        dummy_board.turn = chess.BLACK
        new_fen = dummy_board.fen()
        if check_fen_last_move_bottom(new_fen, board_img, bottom) == True:
            LOG += "Corrected by switching turn. \n"
            starting_fen = new_fen
        else:
            debug_files = save_debug_screenshot(
                "setup_bottom_check_error", board_img=board_img,
                extra_info={'starting_fen': starting_fen, 'bottom': bottom})
            LOG += "ERROR: Not corrected. Continuingly anyway. Debug files: {}. \n".format(debug_files)
        
    else:
        LOG += "Checking bottom successfully matched. \n"
    
    # setting up castling rights
    CASTLING_RIGHTS_FEN = "KQkq"
    dummy_board = chess.Board(starting_fen)
    dummy_board.set_castling_fen(CASTLING_RIGHTS_FEN)
    starting_fen = dummy_board.fen()
    
    
    # Now update the dynamic_information
    if bottom == "w":
        DYNAMIC_INFO["fens"] = [starting_fen]
    elif chess.Board(starting_fen).board_fen() == chess.STARTING_BOARD_FEN:
        DYNAMIC_INFO["fens"] = [starting_fen]
    else:
        DYNAMIC_INFO["fens"] = [chess.STARTING_FEN, starting_fen]
    DYNAMIC_INFO["self_clock_times"]= [starting_time]
    DYNAMIC_INFO["opp_clock_times"] = [starting_time]
    
    # If we are black, then we can check the move made
    if bottom == "b":
        res = patch_fens(chess.STARTING_FEN, starting_fen, depth_lim=1)
        if res is not None:                
            DYNAMIC_INFO["last_moves"]= res[0]
        else:
            LOG += "ERROR: Couldn't find linking move between first fen and starting board fen {}. \n".format(starting_fen)
            DYNAMIC_INFO["last_moves"] = []
    else:
        DYNAMIC_INFO["last_moves"] = []
    
    LOG += "Finished setting up game. \n"
    LOG += "Game information updated to: {} \n".format(GAME_INFO)
    # reset ponder positions
    PONDER_DIC = {}
    LAST_MOVE_SECS = None
    PONDER_CHAIN_LEN = 0
    # reset the full-game position history (repetition awareness)
    POSITION_HISTORY.clear()
    DYNAMIC_INFO.pop("fens_history", None)
    _sync_position_history()
    return True

def write_log():
    """ Writes buffered log messages to the log file. """
    global LOG
    LOG.write()

def update_castling_rights(new_moves: list):
    """ Given moves or new moves found, update global castling rights. """
    global LOG, CASTLING_RIGHTS_FEN, DYNAMIC_INFO
    if not DYNAMIC_INFO.get("fens"):
        return
        
    latest_board = chess.Board(DYNAMIC_INFO["fens"][-1])
    new_rights = latest_board.castling_xfen()
    if not new_rights:
        new_rights = "-"
        
    if new_rights != CASTLING_RIGHTS_FEN:
        LOG += "Updating castling rights from {} to {}. \n".format(CASTLING_RIGHTS_FEN, new_rights)
        CASTLING_RIGHTS_FEN = new_rights
                    

def _repetition_key(board: chess.Board) -> str:
    """ The identity FIDE repetition compares: placement, side to move,
        castling rights and a *legally available* en-passant square. Move
        number and halfmove clock are deliberately excluded, which is exactly
        what Board.epd() gives us. """
    return board.epd()


def link_fen_chain(fens: list) -> list:
    """ A maximal legally-linked chain through `fens` (oldest -> newest).

        A history wipe (an unlinkable scan, see update_dynamic_info_from_
        fullimage) resets DYNAMIC_INFO["fens"] to one position, but the
        pre-wipe window is still the best evidence of the game's trajectory.
        The engine's M2 policy-net models consume move history and previous
        boards reconstructed from the fen chain, so losing it costs the
        model real context (measured: ~half the probability mass moves when
        a 4-move history is replaced by zeros).

        Walk the window forward: a step that links legally continues the
        chain; a step that does not (a misread square, a missed move) ends
        the old chain and starts a new one at that fen. Both ends are legal
        positions, so the truncated chain is still a valid chain to
        reconstruct from -- possibly only one step long, which is the old
        wipe behaviour.
    """
    if not fens:
        return []
    chain = [fens[0]]
    for nxt in fens[1:]:
        b0 = chess.Board(chain[-1])
        b1 = chess.Board(nxt)
        if b0.board_fen() == b1.board_fen() and b0.turn == b1.turn:
            continue
        res = patch_fens(chain[-1], nxt)
        if res is None:
            # The scraper always claims white to move; a scraped fen whose
            # turn is off by one still links legally with the other side to
            # move. Keep the scraped fen as the chain end (it is what the
            # engine's fens window holds) and use the linked fens before it.
            b1.turn = not b1.turn
            probe = patch_fens(chain[-1], b1.fen())
            if probe is not None:
                chain.extend(probe[1][1:])
                chain[-1] = nxt
                continue
        if res is None:
            chain = [nxt]
        else:
            chain.extend(res[1][1:])
    return chain


def _record_fen_history_for_wipe(pre_wipe_fens, new_fen):
    """ Remember the window a wipe is about to discard (including the new
        fen it was replaced by) so the engine keeps its history.

        The engine input_dic carries this as "fens_history", separate from
        "fens": the linking logic must keep seeing the wiped window (a stale
        pre-wipe tail picked up again by patch_fens could breed phantom
        links), but history reconstruction needs the longer chain
        `link_fen_chain` yields. If an earlier wipe already left a chain,
        extend that instead of the short fresh window.
    """
    base = DYNAMIC_INFO.get("fens_history") or []
    if base and pre_wipe_fens and base[-1] == pre_wipe_fens[-1]:
        base = list(base) + list(pre_wipe_fens)[1:]
    elif not base:
        base = list(pre_wipe_fens)
    DYNAMIC_INFO["fens_history"] = link_fen_chain(base + [new_fen])


def _sync_position_history():
    """ Reconciles POSITION_HISTORY (uncapped, whole game) against the rolling
        DYNAMIC_INFO["fens"] window.

        This absorbs the window rather than appending at every mutation site
        on purpose. The scan path appends a fen and then rolls it back several
        different ways (unconfirmed premove drawing, highlight disagreement,
        unlinkable frame) inside the same call, so only a window that has
        already settled is safe to record. Calling this from the move loop
        sees exactly that, and never the transient frames.

        The window is a suffix of the true history, so we find the longest
        overlap between the tail of what we have recorded and the head of the
        window, and splice. A history wipe (unlinkable scan) yields no overlap
        and simply appends the new position: we lose the plies in between,
        which under-counts repetitions. That is the safe direction to fail --
        the worst case is the old behaviour, never a wrongly vetoed move.
    """
    window = [_repetition_key(chess.Board(f)) for f in DYNAMIC_INFO.get("fens", [])]
    reconcile_position_history(POSITION_HISTORY, window)


def position_counts() -> dict:
    """ How many times each position of this game has already occurred, keyed
        by _repetition_key. Handed to the engine so move selection can price a
        repetition as the draw it actually is (see engine_components/
        human_move_logic.py). A plain str -> int dict, so it survives the
        engine boundary and reads cleanly in the logs. """
    counts = {}
    for key in POSITION_HISTORY:
        counts[key] = counts.get(key, 0) + 1
    return counts


def current_position_seen_before() -> bool:
    """ True when the position we are about to move in has already occurred
        earlier this game. Used to hold back the ponder fast path, which is
        keyed on placement alone and would otherwise replay the identical
        cached reply every time round a loop. """
    if not DYNAMIC_INFO.get("fens"):
        return False
    key = _repetition_key(chess.Board(DYNAMIC_INFO["fens"][-1]))
    # The current position is itself the last entry in POSITION_HISTORY.
    return POSITION_HISTORY.count(key) > 1


def update_dynamic_info_from_screenshot(move_obj: chess.Move):
    """ The second way we can update the dynamic information, from screenshots
        and change detection. 
    """
    global DYNAMIC_INFO, LOG, GAME_INFO, AWAITING_FRESH_SCAN, BOARD_NOT_VISIBLE, TURN_DETECTED_AT
    # update fen list
    last_board = chess.Board(DYNAMIC_INFO["fens"][-1])
    last_board.push(move_obj)
    DYNAMIC_INFO["fens"].append(last_board.fen())
    DYNAMIC_INFO["fens"] = DYNAMIC_INFO["fens"][-FEN_NO_CAP:]
    
    # No need to update castling rights because this would do it automatically
    
    # Update last moves
    DYNAMIC_INFO["last_moves"].append(move_obj.uci())
    DYNAMIC_INFO["last_moves"] = DYNAMIC_INFO["last_moves"][-(FEN_NO_CAP-1):]
    
    # Update clock times
    # only update the clock times of the side that just moved
    if last_board.turn == GAME_INFO["playing_side"]:
        # then opponent has just moved
        top_clock_img = capture_top_clock(state="play")
        opp_clock_time = read_clock(top_clock_img)
        if opp_clock_time is None:
            # try the starting position
            opp_clock_time = _reread_clock_alternate_states(capture_top_clock)
            if opp_clock_time is None:
                debug_files = save_debug_screenshot(
                    "opp_clock_move_change_error", clock_imgs={'top': top_clock_img})
                LOG += "ERROR: Could not find the opponent clock time from move change update. Debug files: {}. \n".format(debug_files)
            else:
                DYNAMIC_INFO["opp_clock_times"].append(opp_clock_time)
                DYNAMIC_INFO["opp_clock_times"] = DYNAMIC_INFO["opp_clock_times"][-FEN_NO_CAP:]
        else:
            DYNAMIC_INFO["opp_clock_times"].append(opp_clock_time)
            DYNAMIC_INFO["opp_clock_times"] = DYNAMIC_INFO["opp_clock_times"][-FEN_NO_CAP:]
    else:
        # Then we have just moved
        bot_clock_img = capture_bottom_clock(state="play")
        self_clock_time = read_clock(bot_clock_img)
        if self_clock_time is None:
            # try the starting position
            self_clock_time = _reread_clock_alternate_states(capture_bottom_clock)
            if self_clock_time is None:
                debug_files = save_debug_screenshot(
                    "own_clock_move_change_error", clock_imgs={'bottom': bot_clock_img})
                LOG += "ERROR: Could not find own clock time from move change update. Debug files: {}. \n".format(debug_files)
            else:
                DYNAMIC_INFO["self_clock_times"].append(self_clock_time)
                DYNAMIC_INFO["self_clock_times"] = DYNAMIC_INFO["self_clock_times"][-FEN_NO_CAP:]
        else:
            DYNAMIC_INFO["self_clock_times"].append(self_clock_time)
            DYNAMIC_INFO["self_clock_times"] = DYNAMIC_INFO["self_clock_times"][-FEN_NO_CAP:]
    LOG += "Updated dynamic information from move-change screenshot prompt: \n"
    LOG += "{} \n".format(DYNAMIC_INFO)
    # A move was adopted - the move loop may act on the position again.
    TURN_DETECTED_AT = time.time() if last_board.turn == GAME_INFO["playing_side"] else None
    AWAITING_FRESH_SCAN = False
    BOARD_NOT_VISIBLE = False
    
def _under_time_pressure():
    """ Whether our own clock is low enough to tighten resync confirmation
        delays so animation checks stay fast in a scramble. """
    times = DYNAMIC_INFO["self_clock_times"]
    return bool(times) and times[-1] < RESYNC_CONFIRM_MIN_TIME


def _resync_confirm_delay():
    """Settle delay before re-capturing a suspect (unlinkable or
    highlight-contradicting) board scan."""
    return RESYNC_CONFIRM_LOW_TIME_DELAY if _under_time_pressure() else RESYNC_CONFIRM_DELAY


def _detect_berserk(clock_times, initial_time, who):
    """ Whether `clock_times` show a berserked (halved) clock rather than a
        clock misread.

        Halving the assumed initial time is permanent for the game and feeds
        straight into move-time pacing, so it takes three things to agree
        (see the BERSERK_* constants):

          - the site has berserk at all. chess.com does not, so no reading
            there can mean anything but a misread;
          - BERSERK_CONFIRM_SCANS consecutive readings of that clock sit
            at or below half the initial time, so one bad frame cannot do it;
          - the reading is reachable from a halved clock in the wall-clock
            time the game has actually been running.

        Returns True if the clock should be treated as berserked.
    """
    global LOG
    if not SITE.supports_berserk:
        return False
    if not initial_time:
        return False

    threshold = initial_time / 2
    recent = clock_times[-BERSERK_CONFIRM_SCANS:]
    if len(recent) < BERSERK_CONFIRM_SCANS:
        return False
    if any(t is None or t > threshold for t in recent):
        return False

    started = GAME_INFO.get("game_start_wall")
    if started is not None:
        elapsed = time.time() - started
        if recent[-1] < threshold - elapsed - BERSERK_WALL_SLACK:
            LOG += ("{} clock read {}s, at/below half of {}s, but only {:.1f}s of the game "
                    "have elapsed - too little for a berserked clock to have burnt that "
                    "much. Treating as a clock misread, not a berserk. \n").format(
                        who, recent[-1], initial_time, elapsed)
            return False

    return True


def _berserk_move_window_open(fullmove_number):
    """Whether a low clock reading is still early enough to be a berserk."""
    return fullmove_number <= BERSERK_MAX_FULLMOVE


def _clock_content_vertical_error(clock_img):
    """How far off-centre the ink in a clock crop sits, as a fraction of crop
    height. Used to pick the right Lichess clock-state crop (start1/start2/play)
    when reading a clock before the game has settled into a single state."""
    if clock_img is None or clock_img.size == 0:
        return None
    try:
        gray = (
            cv2.cvtColor(clock_img, cv2.COLOR_BGR2GRAY)
            if clock_img.ndim == 3
            else clock_img
        )
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        if np.mean(binary) > 127:
            binary = 255 - binary
        rows = np.where(np.max(binary, axis=1) > 0)[0]
        if rows.size == 0:
            return None
        y_center = (float(rows.min()) + float(rows.max())) / 2.0
        return abs(y_center - binary.shape[0] / 2.0) / max(1, binary.shape[0])
    except Exception:
        return None


def _read_opponent_start_clock(starting_time):
    """Read the opponent's (top) clock once at game start across the site's
    live clock-state crops, choosing the crop whose ink is vertically centred.

    Returns an integer seconds reading, or None if nothing plausible was read.
    """
    if not starting_time or starting_time <= 0:
        return None
    started = GAME_INFO.get("game_start_wall")
    elapsed = max(0.0, time.time() - started) if started is not None else 0.0
    threshold = starting_time / 2.0
    # Reject implausibly low readings (e.g. a truncated wrong-state crop):
    # a halved clock cannot have burnt more than `elapsed` plus slack.
    lower = max(1.0, threshold - elapsed - BERSERK_WALL_SLACK)
    candidates = []
    for state in getattr(SITE, "live_clock_states", ("play",)):
        try:
            img = capture_top_clock(state=state)
        except Exception:
            continue
        if img is None or img.size == 0:
            continue
        try:
            value = read_clock(img)
        except Exception:
            value = None
        if value is None or value <= 0 or value > starting_time + 2:
            continue
        if value < lower:
            continue
        verr = _clock_content_vertical_error(img)
        if verr is None:
            continue
        candidates.append((verr, -value, value))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return int(round(candidates[0][2]))


def _gather_opponent_start_clock_readings(starting_time, samples=BERSERK_CONFIRM_SCANS):
    readings = []
    attempts = 0
    max_attempts = max(1, samples) + 2
    while len(readings) < samples and attempts < max_attempts:
        if attempts:
            time.sleep(0.08)
        attempts += 1
        value = _read_opponent_start_clock(starting_time)
        if value is not None:
            readings.append(value)
    return readings


def _classify_opponent_start_berserk(readings, starting_time, elapsed):
    """Whether the opponent's starting-clock readings show a halved clock."""
    if not starting_time or starting_time <= 0:
        return False
    recent = readings[-BERSERK_CONFIRM_SCANS:]
    if len(recent) < BERSERK_CONFIRM_SCANS:
        return False
    threshold = starting_time / 2.0
    if any(r is None or r <= 0 or r > threshold for r in recent):
        return False
    if any(r < threshold - elapsed - BERSERK_WALL_SLACK for r in recent):
        return False
    return True


def detect_opponent_berserked_at_start(starting_time):
    """Detect whether the opponent has already berserked when the game starts.

    Lichess shows a berserked player's clock at half the starting time. We
    sample the opponent's (top) clock across the live clock-state crops and
    require two consecutive sub-half readings (with the same wall-clock
    sanity check as _detect_berserk) so a single wrong-state/OCR frame cannot
    misclassify them.
    """
    global LOG
    if not starting_time or starting_time <= 0:
        return False
    if not getattr(SITE, "supports_berserk", False):
        return False
    started = GAME_INFO.get("game_start_wall")
    readings = _gather_opponent_start_clock_readings(starting_time)
    elapsed = max(0.0, time.time() - started) if started is not None else 0.0
    result = _classify_opponent_start_berserk(readings, starting_time, elapsed)
    LOG += (
        "Rule-based berserk: opponent starting-clock readings {} vs initial {}s "
        "(elapsed {:.1f}s) -> opponent {}berserked. \n".format(
            readings, starting_time, elapsed, "" if result else "not "
        )
    )
    return result


def _confirm_board_stable(board_fen, bottom, delay=None, expected_turn=None):
    """ Re-capture the board after a short delay and check the same piece
        placement (and, when requested, the same detected turn) is still on
        screen.

        A frame that fails move-linking or turn detection is either a
        transient mid-animation misread or a genuine resync after missed
        moves. A misread never survives two captures this far apart; a
        settled board does. Under low clock (< RESYNC_CONFIRM_MIN_TIME) a
        tighter delay is used rather than skipping confirmation altogether.
        Returns True if the placement (and optional turn) reproduced.
    """
    if delay is None:
        delay = _resync_confirm_delay()
    time.sleep(delay)
    try:
        board_img = capture_board()
        fen_now = get_fen_from_image(board_img, bottom=bottom)
    except Exception:
        return False
    if scraped_fen_sanity_issues(fen_now):
        return False
    board_now = chess.Board(fen_now)
    if board_now.board_fen() != board_fen:
        return False
    if expected_turn is not None:
        turn_ok = check_turn_from_last_moved(fen_now, board_img, bottom)
        if turn_ok is None:
            return False
        detected_turn = board_now.turn if turn_ok else (not board_now.turn)
        if detected_turn != expected_turn:
            return False
    return True


def _link_candidates_for_unreadable_turn(fen_before, scraped_fen):
    """ Rank both turn readings of an unreadable-turn scrape by link length.

        The scraped fen's turn field is meaningless (the scraper always
        claims white to move), so try linking the last tracked position to
        the scraped placement under both possible turns and return the
        successful (ply_count, fen) candidates shortest-first. Fewest plies
        wins: patch_fens can "confirm" the wrong turn with a piece-shuffle
        line, and accepting the longer link hands the move to the wrong
        side (seen live: f8g7,e2e4 misread as f8h6,e2e4,h6g7, adopting the
        opponent's turn and flagging a won game). Parity means the two
        candidates can never tie.
    """
    candidates = []
    for turn in (chess.WHITE, chess.BLACK):
        dummy_board = chess.Board(scraped_fen)
        dummy_board.turn = turn
        candidate_fen = dummy_board.fen()
        res = patch_fens(fen_before, candidate_fen)
        if res is not None:
            candidates.append((len(res[0]), candidate_fen))
    candidates.sort(key=lambda c: c[0])
    return candidates


def _board_is_blank(board_img):
    """True if the board crop is not a chessboard at all (uniformly dark).

    A blank/loading page or another page/tab has no light squares, so the
    bright-pixel share collapses to ~0 (real boards measure 0.40-0.51).
    """
    if board_img is None or board_img.size == 0:
        return True
    bright = (board_img.max(axis=2) > 150).mean()
    return bright < BOARD_BLANK_BRIGHT_FRACTION


def update_dynamic_info_from_fullimage():
    """ Scrape image information from screenshot and update info dic. """
    global LOG, DYNAMIC_INFO, GAME_INFO, MOVE_TIMING, AWAITING_FRESH_SCAN, PREMOVE_RENDER_PLACEMENT, PREMOVE_FRAME_LOGGED, BOARD_NOT_VISIBLE, TURN_DETECTED_AT
    
    scan_start = time.time()
    
    # Use single-capture optimization: one screenshot, crop all regions
    board_img, top_clock_img, bot_clock_img = capture_all_regions()
    capture_time = time.time()

    # The browser is not showing a board (blank/loading page, tab switched to
    # another page). Skip the scan and wait: acting on the stale position, or
    # saving an error screenshot every scan of a black page, are both wrong.
    if _board_is_blank(board_img):
        if not BOARD_NOT_VISIBLE:
            LOG += "Board frame is blank/dark - the game page is not on screen; waiting. \n"
            BOARD_NOT_VISIBLE = True
        time.sleep(BLANK_BOARD_BACKOFF)
        return
    BOARD_NOT_VISIBLE = False

    bottom = "w" if GAME_INFO["playing_side"] == chess.WHITE else "b"

    our_time = read_clock(bot_clock_img)        
    opp_time = read_clock(top_clock_img)
    clock_time = time.time()
    
    fen = get_fen_from_image(board_img, bottom=bottom) # assumes white turn
    fen_time = time.time()

    # Reject structurally impossible scrapes (e.g. a king hidden behind a
    # capture animation): adopting one poisons the fen history and a
    # king-less position segfaults stockfish downstream. Skip this scan
    # and let the next one see the settled board.
    sanity_issues = scraped_fen_sanity_issues(fen)
    if sanity_issues:
        debug_files = save_debug_screenshot(
            "insane_scraped_fen",
            board_img=board_img,
            extra_info={
                'detected_fen': fen,
                'sanity_issues': sanity_issues,
                'previous_fens': DYNAMIC_INFO["fens"][-3:],
            }
        )
        LOG += "ERROR: Scraped fen {} is structurally impossible ({}), discarding this scan. Debug files: {}. \n".format(
            fen, sanity_issues, debug_files)
        return

    # A queued premove is drawn on the board - the piece already standing on
    # its destination, marked in the site's premove colour - before the
    # opponent has moved and before the server has accepted anything. The
    # board on screen is therefore not the board in the game, and is often a
    # position that could not legally exist at all. Detecting the marking is
    # more dependable than predicting what will be drawn, because it holds
    # however the premove came about and whatever state we think we are in.
    if SITE.renders_premoves_on_board and premove_is_pending(board_img):
        if not PREMOVE_FRAME_LOGGED:
            LOG += "Board is drawing an unconfirmed premove ({}); ignoring scans until it resolves. \n".format(fen)
            PREMOVE_FRAME_LOGGED = True
        return
    PREMOVE_FRAME_LOGGED = False

    # now check the turn
    check_turn_res = check_turn_from_last_moved(fen, board_img, bottom)
    turn_time = time.time()
    
    # Track and log timing stats
    global SCAN_TIMES
    total_scan_ms = (turn_time - scan_start) * 1000
    SCAN_TIMES.append(total_scan_ms)
    
    # Keep only last 50 scan times
    if len(SCAN_TIMES) > 50:
        SCAN_TIMES = SCAN_TIMES[-50:]
    
    # Log performance summary periodically
    if len(SCAN_TIMES) % SCAN_LOG_INTERVAL == 0:
        avg_ms = sum(SCAN_TIMES[-SCAN_LOG_INTERVAL:]) / SCAN_LOG_INTERVAL
        LOG += f"[PERF] Avg scan time (last {SCAN_LOG_INTERVAL}): {avg_ms:.0f}ms, scans/sec: {1000/avg_ms:.1f}\n"
    
    # Log individual slow scans
    if total_scan_ms > 80:  # Log if scan took longer than expected
        LOG += f"[PERF] Slow scan: {total_scan_ms:.0f}ms (capture:{(capture_time-scan_start)*1000:.0f}, clock:{(clock_time-capture_time)*1000:.0f}, fen:{(fen_time-clock_time)*1000:.0f}, turn:{(turn_time-fen_time)*1000:.0f})\n"    
    
    if check_turn_res is None:
        # then there was error, save comprehensive debug files
        debug_files = save_debug_screenshot(
            "turn_detection_error",
            board_img=board_img,
            clock_imgs={'top': top_clock_img, 'bottom': bot_clock_img},
            extra_info={
                'detected_fen': fen,
                'bottom_side': bottom,
                'previous_fens': DYNAMIC_INFO["fens"][-3:] if len(DYNAMIC_INFO["fens"]) >= 3 else DYNAMIC_INFO["fens"],
                'last_moves': DYNAMIC_INFO["last_moves"][-3:] if len(DYNAMIC_INFO["last_moves"]) >= 3 else DYNAMIC_INFO["last_moves"],
                'opp_time_read': opp_time,
                'our_time_read': our_time,
            }
        )
        LOG += "ERROR: Couldn't find turn from fen {} with bottom {}. Debug files saved: {}. Trying to work out from last fen.\n".format(fen, bottom, debug_files)
        
        fen_before = DYNAMIC_INFO["fens"][-1]
        last_board = chess.Board(fen_before)
        candidates = _link_candidates_for_unreadable_turn(fen_before, fen)
        if candidates:
            n_plies, fen_after = candidates[0]
            if len(candidates) > 1:
                LOG += "Both turn readings link from the last fen; adopting the shorter ({} plies): {}. \n".format(n_plies, fen_after)
        else:
            dummy_board = chess.Board(fen)
            dummy_board.turn = last_board.turn
            fen_after = dummy_board.fen()
            # An unlinkable board with an unreadable turn is either a
            # transient animation frame or a genuine resync; only a
            # settled board survives a second capture. Guessing the
            # turn off a transient frame is how moves get played out
            # of turn, so always confirm before adopting (using a shorter
            # delay under low clock).
            if not _confirm_board_stable(dummy_board.board_fen(), bottom):
                LOG += "Unlinkable board with unreadable turn did not survive a confirmation re-capture, discarding this scan as a transient frame. \n"
                return
            LOG += "ERROR: Could not find turn using any method, resorting to the same turn as last turn. \n"
        fen = fen_after
    elif check_turn_res == False:
        # then need to switch the turn
        dummy_board = chess.Board(fen)
        dummy_board.turn = not dummy_board.turn
        fen = dummy_board.fen()
    
    # only update fens if new fen        
    dummy_board = chess.Board(fen)
    last_tracked = chess.Board(DYNAMIC_INFO["fens"][-1])
    if dummy_board.board_fen() == last_tracked.board_fen() and dummy_board.turn == last_tracked.turn:
        # also need the turn to be the same
        # fen has not changed from last position, do nothing and return
        # This is still an adopted scan: an unchanged board after we made
        # clicks is positive evidence the move never registered, so allow
        # the move loop to act (retry) again.
        AWAITING_FRESH_SCAN = False
        return
    elif dummy_board.board_fen() == last_tracked.board_fen() and not _confirm_board_stable(
        dummy_board.board_fen(), bottom, expected_turn=dummy_board.turn
    ):
        # Identical piece placement with the opposite turn: on chess.com the
        # yellow last-move highlights paint on frame 1 before the moving piece
        # leaves its origin square (e.g. 80.Rg7+ still showing Rg6 with g6/g7
        # highlighted), flipping check_turn_from_last_moved on a 0-ply board.
        # Require both the placement AND the flipped turn to reproduce after
        # the animation-settle delay before treating it as a real turn recovery.
        LOG += (
            f"Unchanged board placement {dummy_board.board_fen()} flipped turn "
            f"({last_tracked.turn} -> {dummy_board.turn}) on a single frame "
            "and did not survive confirmation; discarding pre-animation frame. \n"
        )
        return
    
    # Update board fen
    # need to do some adjustments with move numbers
    if len(DYNAMIC_INFO["fens"]) > 0:
        current_move_no = chess.Board(DYNAMIC_INFO["fens"][-1]).fullmove_number
    else:
        current_move_no = None
    
    if dummy_board.turn == chess.WHITE and current_move_no is not None:
        dummy_board.fullmove_number = current_move_no + 1
    elif current_move_no is not None:
        dummy_board.fullmove_number = current_move_no
    
    # set castling rights
    dummy_board.set_castling_fen(CASTLING_RIGHTS_FEN)
    fen = dummy_board.fen()
    
    DYNAMIC_INFO["fens"].append(fen)
    DYNAMIC_INFO["fens"] = DYNAMIC_INFO["fens"][-FEN_NO_CAP:]
    
    # Now update last move
    if len(DYNAMIC_INFO["fens"]) >= 2:
        prev_fen = DYNAMIC_INFO["fens"][-2]
        now_fen = DYNAMIC_INFO["fens"][-1]
        res = patch_fens(prev_fen, now_fen)
        if res is not None:
            last_moves, changed_fens = res
            # A link is the only route into the fen history that is adopted
            # on a single frame, so cross-check it against the last-move
            # highlights, which read the same frame independently. They
            # disagree when the scrape caught a piece mid-slide over a
            # square that happened to spell a legal move (see
            # highlights_contradict_move). Must stay active under low clock
            # too (the in-memory highlight check costs <0.5ms and only
            # re-captures when a contradiction is actually seen — e.g.
            # 87.Rc4+ caught mid-slide over c7 as c8c7).
            if (last_moves
                    and highlights_contradict_move(
                        detect_last_move_from_img(board_img), last_moves[-1], bottom)
                    and not _confirm_board_stable(chess.Board(now_fen).board_fen(), bottom)):
                del DYNAMIC_INFO["fens"][-1]
                LOG += ("Linked move {} disagrees with the last-move highlights, and the new board "
                        "did not survive a confirmation re-capture. Discarding this scan as a "
                        "transient frame. \n").format(last_moves[-1])
                return
            LOG += "Able to find linking move(s) between {} and {}: {} \n".format(prev_fen, now_fen, res)
            # The premove has resolved one way or the other by now.
            PREMOVE_RENDER_PLACEMENT = None
            del DYNAMIC_INFO["fens"][-2:]
            DYNAMIC_INFO["fens"].extend(changed_fens)
            DYNAMIC_INFO["fens"] = DYNAMIC_INFO["fens"][-FEN_NO_CAP:]
            DYNAMIC_INFO["last_moves"].extend(last_moves)
            DYNAMIC_INFO["last_moves"] = DYNAMIC_INFO["last_moves"][-(FEN_NO_CAP-1):]
            # A wipe left a shortened chain for the engine; keep extending
            # it as the fresh window links up again, so it does not stay at
            # the pre-wipe length for the rest of the game.
            fh = DYNAMIC_INFO.get("fens_history")
            if fh is not None:
                if fh and fh[-1] == prev_fen:
                    fh = fh + changed_fens[1:]
                else:
                    fh = link_fen_chain(fh + changed_fens)
                DYNAMIC_INFO["fens_history"] = fh[-FEN_NO_CAP:]
        else:
            # Unlinkable frames are usually mid-animation misreads, not
            # genuine missed-move resyncs; wiping history off one poisons
            # the fen state (and downstream, the engine input). Adopt the
            # resync only if the board reproduces on a second capture -
            # except under time pressure, where we act on first readings.
            # Our own queued premove, drawn but not played. The
            # confirmation re-capture below cannot catch this: the drawing is
            # stable for as long as the premove sits there, so it reproduces
            # perfectly and looks like a settled position rather than a
            # transient misread.
            if (PREMOVE_RENDER_PLACEMENT is not None
                    and chess.Board(now_fen).board_fen() == PREMOVE_RENDER_PLACEMENT):
                del DYNAMIC_INFO["fens"][-1]
                LOG += "Scan shows our own unconfirmed premove drawn on the board ({}), not a real position. Discarding this frame. \n".format(
                    PREMOVE_RENDER_PLACEMENT)
                return

            if not _confirm_board_stable(chess.Board(now_fen).board_fen(), bottom):
                del DYNAMIC_INFO["fens"][-1]
                LOG += "ERROR: Couldn't find linking move between fens {} and {}, and the new board did not survive a confirmation re-capture. Discarding this scan as a transient frame. \n".format(prev_fen, now_fen)
                return
            # Save comprehensive debug info for linking move errors
            debug_files = save_debug_screenshot(
                "linking_move_error",
                board_img=board_img,
                clock_imgs={'top': top_clock_img, 'bottom': bot_clock_img},
                extra_info={
                    'prev_fen': prev_fen,
                    'now_fen': now_fen,
                    'all_tracked_fens': DYNAMIC_INFO["fens"],
                    'last_moves_before_error': DYNAMIC_INFO["last_moves"],
                    'playing_side': str(GAME_INFO.get("playing_side", "unknown")),
                    'castling_rights': CASTLING_RIGHTS_FEN,
                }
            )
            LOG += "ERROR: Couldn't find linking move between fens {} and {}. Debug files saved: {}. Defaulting to singular fen history and wiping last_move history. \n".format(prev_fen, now_fen, debug_files)
            last_moves = []
            _record_fen_history_for_wipe(DYNAMIC_INFO["fens"][:-1], DYNAMIC_INFO["fens"][-1])
            DYNAMIC_INFO["fens"] = DYNAMIC_INFO["fens"][-1:]
            DYNAMIC_INFO["last_moves"] = []
    
    # Now we have worked out the last move, we need to update castling rights
    if len(last_moves) > 0:
        update_castling_rights(last_moves)
    
    
    # Update clock times
    # Only update the side which has just moved
    if dummy_board.turn == GAME_INFO["playing_side"]:
        # then opponent just moved
        if opp_time is None:
            # try capture at start position
            opp_time = _reread_clock_alternate_states(capture_top_clock)
            if opp_time is None:
                # Save comprehensive debug files for clock reading error
                debug_files = save_debug_screenshot(
                    "opp_clock_read_error",
                    board_img=board_img,
                    clock_imgs={'top': top_clock_img, 'bottom': bot_clock_img},
                    extra_info={
                        'current_fen': fen if 'fen' in dir() else 'not available',
                        'last_known_opp_time': DYNAMIC_INFO["opp_clock_times"][-1] if DYNAMIC_INFO["opp_clock_times"] else None,
                    }
                )
                LOG += "ERROR: Couldn't read opponent time, defaulting to last known clock time. Debug files: {}. \n".format(debug_files)
                opp_time = DYNAMIC_INFO["opp_clock_times"][-1]
        DYNAMIC_INFO["opp_clock_times"].append(opp_time)
        DYNAMIC_INFO["opp_clock_times"] = DYNAMIC_INFO["opp_clock_times"][-FEN_NO_CAP:]
        
        # check if opponent has beserked - see _detect_berserk for why one
        # sub-threshold reading is not enough to act on
        curr_move_no = chess.Board(DYNAMIC_INFO["fens"][-1]).fullmove_number
        if _berserk_move_window_open(curr_move_no) and _detect_berserk(
                DYNAMIC_INFO["opp_clock_times"], GAME_INFO["opp_initial_time"], "Opponent"):
            # correct opp initial time
            LOG += "Opponent detected to have BESERKED, reducting opp initial time from {} to {} \n".format(GAME_INFO["opp_initial_time"], GAME_INFO["opp_initial_time"]/2)
            print("Opponent detected to have BESERKED, reducting opp initial time from {} to {} \n".format(GAME_INFO["opp_initial_time"], GAME_INFO["opp_initial_time"]/2))
            GAME_INFO["opp_initial_time"] /= 2
    else:
        # then we have just moved
        if our_time is None:
            # try capture at start position
            our_time = _reread_clock_alternate_states(capture_bottom_clock)
            if our_time is None:
                # Save comprehensive debug files for clock reading error
                debug_files = save_debug_screenshot(
                    "own_clock_read_error",
                    board_img=board_img,
                    clock_imgs={'top': top_clock_img, 'bottom': bot_clock_img},
                    extra_info={
                        'current_fen': fen if 'fen' in dir() else 'not available',
                        'last_known_own_time': DYNAMIC_INFO["self_clock_times"][-1] if DYNAMIC_INFO["self_clock_times"] else None,
                    }
                )
                LOG += "ERROR: Couldn't read our own time, defaulting to last known clock time. Debug files: {}. \n".format(debug_files)
                our_time = DYNAMIC_INFO["self_clock_times"][-1]                
        DYNAMIC_INFO["self_clock_times"].append(our_time)
        DYNAMIC_INFO["self_clock_times"] = DYNAMIC_INFO["self_clock_times"][-FEN_NO_CAP:]
        
        # Check for realised move time (clock changed after our move)
        if MOVE_TIMING["waiting_for_clock"] and MOVE_TIMING["clock_before_move"] is not None:
            if our_time != MOVE_TIMING["clock_before_move"]:
                # Clock has changed - calculate realised move time
                realised_time_ms = (time.time() - MOVE_TIMING["move_decision_time"]) * 1000
                mouse_time_ms = MOVE_TIMING["mouse_time_ms"] or 0
                scan_overhead_ms = realised_time_ms - mouse_time_ms
                clock_diff = MOVE_TIMING["clock_before_move"] - our_time
                
                LOG += f"[PERF] REALISED MOVE TIME for {MOVE_TIMING['move_uci']}: {realised_time_ms:.0f}ms total\n"
                LOG += f"[PERF]   - Mouse execution: {mouse_time_ms:.0f}ms\n"
                LOG += f"[PERF]   - Detection/overhead: {scan_overhead_ms:.0f}ms\n"
                LOG += f"[PERF]   - Clock changed by: {clock_diff}s (server latency included)\n"
                
                # Reset timing state
                MOVE_TIMING["waiting_for_clock"] = False
                MOVE_TIMING["move_decision_time"] = None
                MOVE_TIMING["clock_before_move"] = None
        
        # check if we have beserked - see _detect_berserk for why one
        # sub-threshold reading is not enough to act on
        curr_move_no = chess.Board(DYNAMIC_INFO["fens"][-1]).fullmove_number
        if _berserk_move_window_open(curr_move_no) and _detect_berserk(
                DYNAMIC_INFO["self_clock_times"], GAME_INFO["self_initial_time"], "Own"):
            # correct opp initial time
            LOG += "Detected to have BESERKED, reducting self initial time from {} to {} \n".format(GAME_INFO["self_initial_time"], GAME_INFO["self_initial_time"]/2)
            print("Detected to have BESERKED, reducting self initial time from {} to {} \n".format(GAME_INFO["self_initial_time"], GAME_INFO["self_initial_time"]/2))
            GAME_INFO["self_initial_time"] /= 2
    
    LOG += "Updated dynamic information from full image scans: \n"
    LOG += "{} \n".format(DYNAMIC_INFO)
    # A scan was adopted - the move loop may act on the position again.
    TURN_DETECTED_AT = scan_start if dummy_board.turn == GAME_INFO["playing_side"] else None
    AWAITING_FRESH_SCAN = False
    


def check_our_turn():
    """ Check our dynamic information dictionary to see if it is currently our turn. """
    last_fen = DYNAMIC_INFO["fens"][-1]
    playing_side = GAME_INFO["playing_side"]
    board = chess.Board(last_fen)
    
    return board.turn == playing_side

def check_game_end(arena=False):
    """
    Check whether the game has ended.

    The signals themselves are site-specific and live in sites/ - Lichess
    layers board outcome, result box, notation-panel message and a guarded
    clock-position fallback, while chess.com keys off the result modal that
    covers the board centre (its clock never moves, so clock position says
    nothing about game state there). This function only turns whatever the
    site found into the log line and debug screenshot the client has always
    written.
    """
    global LOG, LAST_GAME_END_SIGNAL

    signal = SITE.detect_game_end(
        fens=DYNAMIC_INFO["fens"],
        arena=arena,
        position_counts=position_counts(),
    )
    if signal is None:
        return False
    LAST_GAME_END_SIGNAL = signal

    last_fen = DYNAMIC_INFO["fens"][-1] if DYNAMIC_INFO["fens"] else None

    if signal.method == "board_outcome":
        # Board outcome is derived from state we already hold, so there is
        # nothing on screen worth capturing for it.
        LOG += "Game end detected via board outcome {} on fen {}. \n".format(
            signal.detail.get('termination'), signal.detail.get('fen'))
        return True

    prefix = {
        'result_template': "game_end_result_match",
        'message': "game_end_message_{}".format(signal.detail.get('message')),
        'clock_fallback': "game_end_clock_fallback",
        'modal': "game_end_modal",
    }.get(signal.method, "game_end_{}".format(signal.method))

    extra = dict(signal.detail)
    extra['last_fen'] = last_fen
    if signal.result:
        extra['result'] = signal.result
    debug_files = save_debug_screenshot(prefix, extra_info=extra)
    LOG += "Game end detected via {}. Debug files: {}. \n".format(
        signal.describe(), debug_files)
    return True

def _clear_queued_premove_state(reset_chain=True):
    """Clear active queued-premove tracking (and optionally the chain counter)."""
    global QUEUED_PREMOVE_UCI, QUEUED_PREMOVE_BASE_BOARD_FEN, CONSECUTIVE_PREMOVE_COUNT, LAST_FOLLOWON_PREMOVE_EPD
    QUEUED_PREMOVE_UCI = None
    QUEUED_PREMOVE_BASE_BOARD_FEN = None
    if reset_chain:
        CONSECUTIVE_PREMOVE_COUNT = 0
        LAST_FOLLOWON_PREMOVE_EPD = None


def _reconstruct_board_with_stack() -> chess.Board:
    """Reconstruct the latest `DYNAMIC_INFO['fens'][-1]` board with the longest
    legal suffix of `DYNAMIC_INFO['last_moves']` pushed onto `move_stack`."""
    fens = DYNAMIC_INFO.get("fens") or []
    moves = DYNAMIC_INFO.get("last_moves") or []
    if not fens:
        return chess.Board()
    target_board = chess.Board(fens[-1])
    if not moves or len(fens) < 2:
        return target_board
    target_placement = target_board.board_fen()
    target_turn = target_board.turn
    for start_fen in fens[:-1]:
        for k in range(len(moves), 0, -1):
            try:
                walker = chess.Board(start_fen)
                ok = True
                for uci in moves[-k:]:
                    mv = chess.Move.from_uci(uci)
                    if mv not in walker.legal_moves:
                        ok = False
                        break
                    walker.push(mv)
                if ok and walker.board_fen() == target_placement and walker.turn == target_turn:
                    return walker
            except Exception:
                continue
    return target_board


def _maybe_handle_fired_premove_and_chain() -> bool:
    """Detect when our queued premove has just fired on the server (leaving it
    immediately the opponent's turn again) and, when safe and appropriate,
    cast a follow-on premove.

    Returns True if a follow-on premove attempt was processed (so `await_move`
    should loop straight back to a fresh full-image scan), else False.
    """
    global LOG, GAME_INFO, LAST_MOVE_SECS, CONSECUTIVE_PREMOVE_COUNT, LAST_FOLLOWON_PREMOVE_EPD

    if QUEUED_PREMOVE_UCI is None or not DYNAMIC_INFO.get("fens"):
        return False
    if check_our_turn():
        # Opponent's move invalidated/cancelled our premove and handed the turn
        # to us; clear premove tracking and let run_game handle our turn.
        _clear_queued_premove_state(reset_chain=True)
        return False

    curr_board = chess.Board(DYNAMIC_INFO["fens"][-1])
    curr_placement = curr_board.board_fen()
    if QUEUED_PREMOVE_BASE_BOARD_FEN is not None and curr_placement == QUEUED_PREMOVE_BASE_BOARD_FEN:
        # Still sitting on the exact opponent-to-move position where we queued
        # the premove -- waiting for opponent's move.
        return False

    # The board has advanced past QUEUED_PREMOVE_BASE_BOARD_FEN while remaining
    # the opponent's turn: verify our queued premove actually fired as the
    # latest linked move.
    fired_uci = QUEUED_PREMOVE_UCI
    last_moves = DYNAMIC_INFO.get("last_moves") or []
    premove_fired = bool(last_moves and last_moves[-1] == fired_uci)
    _clear_queued_premove_state(reset_chain=not premove_fired)

    if not premove_fired:
        LOG += f"Queued premove {fired_uci} cleared without matching last move ({last_moves[-2:] if last_moves else []}); not chaining. \n"
        return False

    CONSECUTIVE_PREMOVE_COUNT += 1
    GAME_INFO["bot_moves"] = GAME_INFO.get("bot_moves", 0) + 1
    LAST_MOVE_SECS = 0.1
    _sync_position_history()
    LOG += f"Detected queued premove {fired_uci} fired (consecutive chain #{CONSECUTIVE_PREMOVE_COUNT}). \n"

    if curr_board.outcome() is not None or is_capslock_on():
        return True

    epd = _repetition_key(curr_board)
    if epd == LAST_FOLLOWON_PREMOVE_EPD:
        return False
    LAST_FOLLOWON_PREMOVE_EPD = epd

    follow_fn = getattr(ENGINE, "get_follow_on_premove", None)
    if not callable(follow_fn):
        return True

    info_dic = DYNAMIC_INFO.copy()
    info_dic["position_counts"] = position_counts()
    info_dic["side"] = GAME_INFO.get("playing_side")
    info_dic["self_initial_time"] = GAME_INFO.get("self_initial_time")
    info_dic["opp_initial_time"] = GAME_INFO.get("opp_initial_time")
    info_dic["base_initial_time"] = (
        GAME_INFO.get("base_initial_time") or GAME_INFO.get("self_initial_time")
    )
    info_dic["opp_rating"] = GAME_INFO.get("opp_rating")
    info_dic["self_rating"] = GAME_INFO.get("self_rating")
    info_dic["prev_move_secs"] = LAST_MOVE_SECS

    board_with_stack = _reconstruct_board_with_stack()
    try:
        next_premove = follow_fn(
            board_with_stack,
            info_dic=info_dic,
            consecutive_count=CONSECUTIVE_PREMOVE_COUNT,
        )
    except Exception as e:
        LOG += f"WARNING: get_follow_on_premove failed ({e}); skipping follow-on premove. \n"
        return True

    if next_premove:
        LOG += f"Casting follow-on premove #{CONSECUTIVE_PREMOVE_COUNT + 1}: {next_premove} on {curr_placement}. \n"
        make_premove(next_premove, expected_board_fen=curr_placement)
        write_log()
    return True


def await_move(arena=False):
    ''' The main update step for the lichess client. We do not scrape any information
        at all, because this can be detected and banned quite quickly.
        
        We shall until it is our move, then we call the engine to decide what to do.
        Function returns True when it is our turn or False when the game has ended.
    '''
    global GAME_INFO, DYNAMIC_INFO, HOVER_SQUARE
    while True:
        # First check if game has ended
        if check_game_end(arena=arena):
            return  False# False
        # Check if manual mode is on
        if is_capslock_on():
            GAME_INFO["caps_lock_used"] = True
            continue
        # Next try full body scan
        update_dynamic_info_from_fullimage()
        if BOARD_NOT_VISIBLE:
            # No board on screen (blank page / tab switched away): the fen is
            # stale, so don't offer it to the engine - keep waiting for the
            # board to come back.
            continue
        
        # See if it is our turn. While AWAITING_FRESH_SCAN is set we have
        # already clicked a move off this position and no scan has been
        # adopted since - the fen is stale (frozen by discarded frames),
        # and returning True here would re-issue the same clicks. Keep
        # scanning: a valid scan clears the flag whether it shows the
        # advanced position (not our turn) or an unchanged one (retry).
        if check_our_turn() == True and not AWAITING_FRESH_SCAN:
            _clear_queued_premove_state(reset_chain=True)
            return True

        # If we had a premove queued and the board just advanced (opponent moved
        # + our premove fired automatically, leaving it opponent's turn again),
        # consider casting a follow-on premove immediately before waiting.
        if not AWAITING_FRESH_SCAN and _maybe_handle_fired_premove_and_chain():
            continue
        
        # In the meantime check for updates via screenshot method. The amount of time we
        # shall spend doing this will be enough so we can scrape again after
        tries = 0
        tries_cap = 2 if QUEUED_PREMOVE_UCI is not None else 5
        while tries < tries_cap:
            # start_time = time.time()
            if GAME_INFO["playing_side"] == chess.WHITE:
                bottom = "w"
            else:
                bottom = "b"
            # Check if manual mode is on
            if is_capslock_on():
                GAME_INFO["caps_lock_used"] = True
                break
            move_change = scrape_move_change(bottom)
            # if there has been a move change detected,
            # we need to check whether it truly corresponds to a move we can play
            # on our last recorded board
            if move_change is not None:
                move1_uci, move2_uci = move_change
                last_board = chess.Board(DYNAMIC_INFO["fens"][-1])
                # for the case of castling, move change will give the two squares of king and rook rather than move squares of the king
                move1 = chess.Move.from_uci(move1_uci)
                if last_board.piece_type_at(move1.from_square) == chess.KING and last_board.color_at(move1.from_square) == chess.WHITE:
                    if move1.from_square == chess.E1 and move1.to_square == chess.H1:
                        move1 = chess.Move(chess.E1, chess.G1)
                    elif move1.from_square == chess.E1 and move1.to_square == chess.A1:
                        move1 = chess.Move(chess.E1, chess.C1)
                elif last_board.piece_type_at(move1.from_square) == chess.KING and last_board.color_at(move1.from_square) == chess.BLACK:
                    if move1.from_square == chess.E8 and move1.to_square == chess.H8:
                        move1 = chess.Move(chess.E8, chess.G8)
                    elif move1.from_square == chess.E8 and move1.to_square == chess.A8:
                        move1 = chess.Move(chess.E8, chess.C8)
                move2 = chess.Move.from_uci(move2_uci)
                if last_board.piece_type_at(move2.from_square) == chess.KING and last_board.color_at(move2.from_square) == chess.WHITE:
                    if move2.from_square == chess.E1 and move2.to_square == chess.H1:
                        move2 = chess.Move(chess.E1, chess.G1)
                    elif move2.from_square == chess.E1 and move2.to_square == chess.A1:
                        move2 = chess.Move(chess.E1, chess.C1)
                elif last_board.piece_type_at(move2.from_square) == chess.KING and last_board.color_at(move2.from_square) == chess.BLACK:
                    if move2.from_square == chess.E8 and move2.to_square == chess.H8:
                        move2 = chess.Move(chess.E8, chess.G8)
                    elif move2.from_square == chess.E8 and move2.to_square == chess.A8:
                        move2 = chess.Move(chess.E8, chess.C8)
                if move1 in last_board.legal_moves:
                    # then we have truly found a move update; only return if
                    # it is now our turn (when AWAITING_FRESH_SCAN held us in
                    # this loop after a discarded transient full-image frame,
                    # move_change can report our own just-completed move).
                    update_dynamic_info_from_screenshot(move1)
                    if check_our_turn():
                        _clear_queued_premove_state(reset_chain=True)
                        return True
                    break
                elif move2 in last_board.legal_moves:
                    # then we have truly found a move update
                    update_dynamic_info_from_screenshot(move2)
                    if check_our_turn():
                        _clear_queued_premove_state(reset_chain=True)
                        return True
                    break
            
            # end_time = time.time()
            
            # Dynamically uppdate the max tries cap depending on how long it is
            # taking us to check ia screenshots
            # one_loop_time = end_time-start_time
            # tries_cap = SCRAPE_EVERY // one_loop_time
            tries += 1
        
        # hover mouse (never displace cursor while a premove is queued, keeping
        # the cursor parked near our premoved piece for fast follow-on chaining)
        if DYNAMIC_INFO["self_clock_times"][-1] > 15 and QUEUED_PREMOVE_UCI is None:
            if HOVER_SQUARE is None:
                if np.random.random() < 0.9:
                    hover(duration=np.random.random()/5)
                else:
                    wander()
            elif np.random.random() < 0.06:
                hover(duration=np.random.random()/5)
            elif np.random.random() < 0.04:
                wander()
            
def wander(max_duration=0.15):
    """ Move the mouse randomly to a position on the board close to our side. """
    global LOG
    # Check if there is human interference
    if is_capslock_on():
        LOG += "Tried to hover, but failed as caps lock is on. \n "
        return False
    
    current_x, current_y = pyautogui.position()
    centre_x = START_X + 4*STEP
    centre_y = START_Y + 4*STEP
    
    m_x = 0.8*current_x + 0.2*centre_x
    m_y = 0.8*current_y + 0.2*centre_y
    
    chosen_x = np.clip(m_x + STEP*np.random.randn(), START_X, START_X + 8*STEP)
    chosen_y  = np.clip(m_y + STEP*np.random.randn(), START_Y, START_Y + 8*STEP)
    
    
    distance =np.sqrt( (chosen_x - current_x)**2 + (chosen_y - current_y)**2 )
    duration = max(min(MOUSE_QUICKNESS/5000 * (0.8 + 0.4*np.random.random()) * np.sqrt(distance), max_duration), 0.01)
    CURSOR.move_to([chosen_x, chosen_y], duration=duration)

# def hover_own_turn(duration=0.15, noise=STEP*2):
#     """ When it is our own turn, input random mouse movements which make us hover over our current pieces,
#         particularly if they are moves we are considering from ponder_dic.   Perhaps 
#         even pick up pieces before changing mind.
#     """
#     global PONDER_DIC, HOVER_SQUARE, LOG, DYNAMIC_INFO
#     while True:
#         stat_time = np.random.uniform(0.1, 0.2)
#         time.sleep(stat_time)
#         #print(is_hovering_dic)
#         if DYNAMIC_INFO['self_clock_times'][-1] <= 15:
#             # don't hover if we have too little time.
#             continue
#         elif np.random.random() < 0.7: # we hover
#             if HOVER_SQUARE is None:
#                 # set new hover square
#                 last_known_board = chess.Board(DYNAMIC_INFO["fens"][-1])
#                 relevant_move_objs = [chess.Move.from_uci(x) for x in PONDER_DIC.values() if last_known_board.color_at(chess.Move.from_uci(x).from_square) == GAME_INFO["playing_side"]]
#                 if len(relevant_move_objs) == 0:
#                     # then choose random own piece to hover
#                     own_piece_squares = list(chess.SquareSet(last_known_board.occupied_co[GAME_INFO["playing_side"]]))
#                     random_square = random.choice(own_piece_squares)
#                 else:
#                     # choose last ponder move relevant
#                     random_square = relevant_move_objs[-1].from_square
#                 HOVER_SQUARE = random_square
#             else:
#                 random_square = HOVER_SQUARE
            
#             if GAME_INFO["playing_side"] == chess.WHITE:
#                 # a1 square is bottom left
#                 rank_fr = chess.square_rank(random_square)
#                 file_fr = chess.square_file(random_square)
#                 to_x = np.clip(START_X + file_fr* STEP + STEP/2 + noise * (np.random.random()-0.5), START_X, START_X+8*STEP)
#                 to_y = np.clip(START_Y + (7-rank_fr)*STEP + STEP/2 + noise * (np.random.random()-0.5), START_Y, START_Y + 8*STEP)
                
#             else:
#                 # a1 square is top right
#                 rank_fr = chess.square_rank(random_square)
#                 file_fr = chess.square_file(random_square)
#                 to_x = np.clip(START_X + (7-file_fr)*STEP + STEP/2 + noise * (np.random.random()-0.5), START_X, START_X + 8*STEP)
#                 to_y = np.clip(START_Y + rank_fr*STEP + STEP/2 + noise * (np.random.random()-0.5), START_Y, START_Y + 8*STEP)
            
#             CURSOR.move_to([to_x, to_y], duration=duration,steady=True)
#         elif np.random.random() < 0.4:
#             # we fake drag
#             if HOVER_SQUARE is None or DYNAMIC_INFO["self_clock_times"][-1] < 15:
#                 # then skip
#                 pass
#             else:
#                 random_square = HOVER_SQUARE
#                 if GAME_INFO["playing_side"] == chess.WHITE:
#                     # a1 square is bottom left
#                     rank_fr = chess.square_rank(random_square)
#                     file_fr = chess.square_file(random_square)
#                     from_x = START_X + file_fr* STEP + STEP/2 + np.clip(noise * (np.random.random()-0.5)/4, STEP/2.2, STEP/2.2)
#                     from_y = START_Y + (7-rank_fr)*STEP + STEP/2 + np.clip(noise * (np.random.random()-0.5)/4, STEP/2.2, STEP/2.2)
                    
#                 else:
#                     # a1 square is top right
#                     rank_fr = chess.square_rank(random_square)
#                     file_fr = chess.square_file(random_square)
#                     from_x = START_X + (7-file_fr)*STEP + STEP/2 + np.clip(noise * (np.random.random()-0.5)/4, STEP/2.2, STEP/2.2)
#                     from_y = START_Y + rank_fr*STEP + STEP/2 + np.clip(noise * (np.random.random()-0.5)/4, STEP/2.2, STEP/2.2)
                
#                 to_x = np.clip(from_x + noise*np.random.randn(), START_X, START_X + 8*STEP)
#                 to_y = np.clip(from_y + noise*np.random.randn(), START_Y, START_Y + 8*STEP)
#                 if abs(to_y - from_y) < 5:
#                 	to_y += 5
#                 if abs(to_x - from_x) < 5:
#                 	to_x += 5
#                 CURSOR.fake_drag([from_x, from_y], [to_x, to_y], duration=duration,steady=True)
#         else:
#             #we wander
#             chosen_x = np.clip(START_X + 4*STEP + 2*STEP*np.random.randn(), START_X, START_X + 8*STEP)
#             chosen_y  = np.clip(START_Y + 4*STEP + 2*STEP*np.random.randn(), START_Y, START_Y + 8*STEP)
            
#             CURSOR.move_to([chosen_x, chosen_y], duration=duration)
#         # time.sleep(DRAG_MOVE_DELAY)

def hover(duration=0.1, noise=STEP*2):
    """ In between moves, input random mouse movements which make us hover over our current pieces,
        particularly if they are moves we are considering from ponder_dic.        
    """
    global PONDER_DIC, HOVER_SQUARE, LOG
    # Check if there is human interference
    if is_capslock_on():
        LOG += "Tried to hover, but failed as caps lock is on. \n "
        return False
    
    if HOVER_SQUARE is None:
        # set new hover square
        last_known_board = chess.Board(DYNAMIC_INFO["fens"][-1])
        relevant_move_objs = [chess.Move.from_uci(x["move"]) for x in PONDER_DIC.values() if last_known_board.color_at(chess.Move.from_uci(x["move"]).from_square) == GAME_INFO["playing_side"]]
        if len(relevant_move_objs) == 0:
            # then choose random own piece to hover
            own_piece_squares = list(chess.SquareSet(last_known_board.occupied_co[GAME_INFO["playing_side"]]))
            random_square = random.choice(own_piece_squares)
        else:
            # choose last ponder move relevant
            random_square = relevant_move_objs[-1].from_square
        HOVER_SQUARE = random_square
    else:
        random_square = HOVER_SQUARE
    
    if GAME_INFO["playing_side"] == chess.WHITE:
        # a1 square is bottom left
        rank_fr = chess.square_rank(random_square)
        file_fr = chess.square_file(random_square)
        to_x = np.clip(START_X + file_fr* STEP + STEP/2 + noise * (np.random.random()-0.5), START_X, START_X+8*STEP)
        to_y = np.clip(START_Y + (7-rank_fr)*STEP + STEP/2 + noise * (np.random.random()-0.5), START_Y, START_Y + 8*STEP)
        
    else:
        # a1 square is top right
        rank_fr = chess.square_rank(random_square)
        file_fr = chess.square_file(random_square)
        to_x = np.clip(START_X + (7-file_fr)*STEP + STEP/2 + noise * (np.random.random()-0.5), START_X, START_X + 8*STEP)
        to_y = np.clip(START_Y + rank_fr*STEP + STEP/2 + noise * (np.random.random()-0.5), START_Y, START_Y + 8*STEP)
    
    CURSOR.move_to([to_x, to_y], duration=duration,steady=True)
    
    
    return True

def _verify_move_registered(move_uci: str, timeout: float = None):
    """
    Poll the board until the moved piece has left its origin square.

    Scanning immediately after the clicks races the board render: a stale
    scan makes the client re-issue the same move, which grabs an
    already-empty square and cancels any queued premove. Returns True once
    the origin square no longer holds our piece; False if that never
    happens within the timeout (the move likely did not register, e.g. the
    game is already over or the drop was rejected).
    """
    if timeout is None:
        timeout = VERIFY_TIMEOUT
    bottom = "w" if GAME_INFO["playing_side"] == chess.WHITE else "b"
    from_square = chess.parse_square(move_uci[:2])
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            board_img = capture_board()
            fen_now = get_fen_from_image(board_img, bottom=bottom, fast_mode=True)
            piece = chess.Board(fen_now).piece_at(from_square)
            if piece is None or piece.color != GAME_INFO["playing_side"]:
                return True
        except Exception:
            pass
        time.sleep(VERIFY_POLL_INTERVAL)
    return False


def _should_retry_failed_move(expected_board_fen: str) -> bool:
    """True if the on-screen board still matches the placement we chose the
    failed move for (genuine click miss / mouse slip worth one retry).

    When a move failed to register because our tracked position was stale or
    misread (e.g. an illegal move rejected by the server while the real board
    already shows a different position), retrying the same move blindly wastes
    another full mouse gesture + 0.5s verification timeout.
    """
    bottom = "w" if GAME_INFO["playing_side"] == chess.WHITE else "b"
    try:
        board_img = capture_board()
        if _board_is_blank(board_img):
            return False
        fen_now = get_fen_from_image(board_img, bottom=bottom, fast_mode=True)
        if scraped_fen_sanity_issues(fen_now):
            return False
        return chess.Board(fen_now).board_fen() == expected_board_fen
    except (OSError, RuntimeError, ValueError):
        return True


def _execute_move_with_retries(move_uci, premove=None,
                               expected_board_fen=None, own_time=None, *,
                               label="Move"):
    """Call ``make_move``, retrying quickly while the board still matches.

    Low-clock failures use a much shorter verification timeout and tighter
    retry spacing than the normal 0.5s/0.1s path, and get more attempts
    before control returns to the scan/engine loop. Returns
    ``(successful, board_diverged)``.
    """
    global LOG
    if own_time is None:
        clocks = DYNAMIC_INFO.get("self_clock_times") or []
        own_time = clocks[-1] if clocks else 60.0
    max_attempts = move_retry_attempts(own_time)
    for attempt in range(1, max_attempts + 1):
        successful = make_move(move_uci, premove=premove)
        if successful:
            if attempt > 1:
                LOG += (
                    f"{label} {move_uci} registered on attempt "
                    f"{attempt}/{max_attempts}. \n"
                )
            return True, False
        if expected_board_fen is None or not _should_retry_failed_move(expected_board_fen):
            LOG += "Board on screen no longer matches tracked position; skipping retry to rescan. \n"
            return False, True
        if attempt < max_attempts:
            delay = move_retry_delay(own_time)
            LOG += (
                f"Didn't make move successfully, trying again "
                f"({attempt + 1}/{max_attempts}) in {delay:.2f}s. \n"
            )
            if delay > 0:
                time.sleep(delay)
    LOG += (
        f"{label} {move_uci} failed to register after {max_attempts} "
        f"attempts; rescanning. \n"
    )
    return False, False


def make_premove(premove_uci: str, expected_board_fen: str) -> bool:
    """Cast a standalone follow-on premove while it is the opponent's turn.

    Boundary-race safeguards:
      1) Fast pre-flight board capture verifies the on-screen board placement
         still matches `expected_board_fen` (and has not already flipped to our
         turn) right before moving the mouse; aborts cleanly with zero clicks
         if the opponent already moved.
      2) Uses an atomic `drag_mouse` gesture rather than two separate square
         clicks so an opponent move arriving mid-gesture never leaves the
         destination square half-selected.
    """
    global LOG, HOVER_SQUARE, PREMOVE_RENDER_PLACEMENT, QUEUED_PREMOVE_UCI, QUEUED_PREMOVE_BASE_BOARD_FEN

    if not premove_uci or not expected_board_fen:
        return False
    if is_capslock_on():
        LOG += f"Tried to make follow-on premove {premove_uci}, but caps lock is on. \n"
        return False

    bottom = "w" if GAME_INFO["playing_side"] == chess.WHITE else "b"
    try:
        board_img = capture_board()
        if _board_is_blank(board_img):
            LOG += f"Aborting follow-on premove {premove_uci}: board blank on pre-flight check. \n"
            return False
        fen_now = get_fen_from_image(board_img, bottom=bottom, fast_mode=True)
        if scraped_fen_sanity_issues(fen_now):
            LOG += f"Aborting follow-on premove {premove_uci}: transient/insane frame on pre-flight check. \n"
            return False
        board_now = chess.Board(fen_now)
        if board_now.board_fen() != expected_board_fen:
            LOG += (
                f"Aborting follow-on premove {premove_uci}: opponent already moved before gesture "
                f"(expected {expected_board_fen}, saw {board_now.board_fen()}). \n"
            )
            return False
        turn_ok = check_turn_from_last_moved(fen_now, board_img, bottom)
        if turn_ok is not None:
            live_turn = board_now.turn if turn_ok else (not board_now.turn)
            if live_turn == GAME_INFO["playing_side"]:
                LOG += f"Aborting follow-on premove {premove_uci}: turn already flipped to us. \n"
                return False
    except Exception as e:
        LOG += f"Aborting follow-on premove {premove_uci}: pre-flight check raised {e}. \n"
        return False

    expected_render = None
    if SITE.renders_premoves_on_board and DYNAMIC_INFO.get("fens"):
        expected_render = premove_render_placement(
            DYNAMIC_INFO["fens"][-1], None, premove_uci
        )

    from_x, from_y, to_x, to_y = find_clicks(premove_uci)
    pm_start = time.time()
    successful = drag_mouse(from_x, from_y, to_x, to_y, tolerance=0.12 * STEP)
    pm_ms = (time.time() - pm_start) * 1000
    if not successful:
        LOG += f"Tried to drag follow-on premove {premove_uci}, but made mouse slip. \n"
        return False

    time.sleep(DRAG_MOVE_DELAY)

    # On sites that draw the queued premove, confirm the board actually shows
    # it before declaring state armed. If the click was rejected (or opened a
    # promotion chooser instead of queueing), clear state so the scan loop
    # never assumes a premove is pending when it is not.
    if SITE.renders_premoves_on_board:
        queued_ok = None
        try:
            check_img = capture_board()
            if not _board_is_blank(check_img):
                queued_ok = premove_is_pending(check_img)
                if not queued_ok and expected_render is not None:
                    try:
                        fen_after = get_fen_from_image(check_img, bottom=bottom, fast_mode=True)
                        if chess.Board(fen_after).board_fen() == expected_render:
                            queued_ok = True
                    except Exception:
                        pass
        except Exception:
            queued_ok = None
        if queued_ok is False:
            LOG += (
                f"Follow-on premove {premove_uci} not shown as queued on the board; "
                "clearing queued state. \n"
            )
            QUEUED_PREMOVE_UCI = None
            QUEUED_PREMOVE_BASE_BOARD_FEN = None
            PREMOVE_RENDER_PLACEMENT = None
            HOVER_SQUARE = None
            return False

    QUEUED_PREMOVE_UCI = premove_uci
    QUEUED_PREMOVE_BASE_BOARD_FEN = expected_board_fen
    if expected_render is not None:
        PREMOVE_RENDER_PLACEMENT = expected_render
    HOVER_SQUARE = None
    LOG += f"[PERF] Follow-on premove {premove_uci} cast in {pm_ms:.0f}ms\n"
    return True


def make_move(move_uci:str, premove:str=None):
    """ Executes mouse clicks for the moves.

        Returns True if clicks were made successfully, else returns False
    """
    global LOG, HOVER_SQUARE, MOVE_TIMING, AWAITING_FRESH_SCAN, PREMOVE_RENDER_PLACEMENT, QUEUED_PREMOVE_UCI, QUEUED_PREMOVE_BASE_BOARD_FEN, CONSECUTIVE_PREMOVE_COUNT, LAST_FOLLOWON_PREMOVE_EPD

    move_start_time = time.time()
    
    # Record timing for realised move comparison
    MOVE_TIMING["move_decision_time"] = move_start_time
    MOVE_TIMING["move_uci"] = move_uci
    if len(DYNAMIC_INFO["self_clock_times"]) > 0:
        MOVE_TIMING["clock_before_move"] = DYNAMIC_INFO["self_clock_times"][-1]
    else:
        MOVE_TIMING["clock_before_move"] = None
    
    # Check if there is human interference
    if is_capslock_on():
        LOG += "Tried to make move {} and premove {}, but failed as caps lock is on. \n ".format(move_uci, premove)
        return False
    
    # First, reset previous clicks by right-clicking the centre of the board
    # centre_X, centre_Y = START_X + 3.5*STEP, START_Y + 3.5*STEP
    # pyautogui.click(centre_X, centre_Y, button='right')
    # Now make the move
    from_x, from_y, to_x, to_y = find_clicks(move_uci)
    # pyautogui.click(from_x, from_y, button='left')
    # pyautogui.click(to_x, to_y, button='left')
    # compute randomised offset from centre of the square
    # sometimes we drag and drop, other times we click two squares
    own_time = max(DYNAMIC_INFO["self_clock_times"][-1],1)
    prob = drag_probability(own_time)

    main_move_start = time.time()
    if np.random.random() < prob:
        LOG += "Dragging move {} \n".format(move_uci)
        successful = drag_mouse(from_x, from_y, to_x, to_y, tolerance=0.12*STEP)
        dragged = True
    else:
        LOG += "Clicking move {} \n".format(move_uci)
        successful = click_to_from_mouse(from_x, from_y, to_x, to_y, tolerance=0.12*STEP)
        dragged = False
    main_move_time = (time.time() - main_move_start) * 1000
    
    if successful:
        LOG += "Made clicks for the move {} \n".format(move_uci)
    else:
        LOG += "Tried to make clicks for move {}, but made mouse slip \n".format(move_uci)
        return False

    # Confirm the move actually landed before queueing the premove or
    # handing control back to the scan loop; stray premove clicks on an
    # unregistered move select the wrong squares and cancel premoves
    if not _verify_move_registered(move_uci, timeout=move_verify_timeout(own_time)):
        debug_files = save_debug_screenshot(
            "move_not_registered",
            extra_info={'move_uci': move_uci, 'premove': premove,
                        'last_fen': DYNAMIC_INFO["fens"][-1] if DYNAMIC_INFO["fens"] else None})
        LOG += "WARNING: Clicks made for move {} but the piece never left {} - move did not register, skipping premove. Debug files: {}. \n".format(
            move_uci, move_uci[:2], debug_files)
        HOVER_SQUARE = None
        return False

    # Reset previous premove chain state as we are playing a live move on our turn.
    _clear_queued_premove_state(reset_chain=True)
    post_move_board_fen = None
    if DYNAMIC_INFO.get("fens"):
        try:
            _b_after = chess.Board(DYNAMIC_INFO["fens"][-1])
            _mv_obj = chess.Move.from_uci(move_uci)
            if _mv_obj in _b_after.legal_moves:
                _b_after.push(_mv_obj)
                post_move_board_fen = _b_after.board_fen()
        except Exception:
            post_move_board_fen = None

    # If there is a premove
    premove_time = 0
    if premove is not None:
        if dragged == True:
            # wait a bit for previous move to lock in
            time.sleep(DRAG_MOVE_DELAY)
            dragged = False
        else:
            time.sleep(CLICK_MOVE_DELAY)
        from_x, from_y, to_x, to_y = find_clicks(premove)
        premove_start = time.time()
        if np.random.random() < prob:
            successful = drag_mouse(from_x, from_y, to_x, to_y, tolerance=0.12*STEP)
            dragged = True
        else:
            successful = click_to_from_mouse(from_x, from_y, to_x, to_y, tolerance=0.12*STEP)
        premove_time = (time.time() - premove_start) * 1000
        if successful:
            LOG += "Made clicks for the premove {} \n".format(premove)
            QUEUED_PREMOVE_UCI = premove
            QUEUED_PREMOVE_BASE_BOARD_FEN = post_move_board_fen
            # Remember what the site will now be drawing, so a scan can tell
            # our own unconfirmed premove apart from a real position.
            if SITE.renders_premoves_on_board and DYNAMIC_INFO["fens"]:
                PREMOVE_RENDER_PLACEMENT = premove_render_placement(
                    DYNAMIC_INFO["fens"][-1], move_uci, premove)
        else:
            LOG += "Tried to make clicks for premove {}, but made mouse slip. \n".format(premove)
    
    # reset hover square
    HOVER_SQUARE = None
    
    if dragged == True:
        # wait a bit for board to update and snap move into place
        time.sleep(DRAG_MOVE_DELAY)
    else:
        time.sleep(CLICK_MOVE_DELAY)
    
    # Log move execution timing
    total_move_time = (time.time() - move_start_time) * 1000
    if premove is not None:
        LOG += f"[PERF] Move execution: {total_move_time:.0f}ms total (main:{main_move_time:.0f}ms, premove:{premove_time:.0f}ms)\n"
    else:
        LOG += f"[PERF] Move execution: {total_move_time:.0f}ms (mouse:{main_move_time:.0f}ms)\n"
    
    # Record timing for realised move time comparison
    MOVE_TIMING["move_execution_end_time"] = time.time()
    MOVE_TIMING["mouse_time_ms"] = total_move_time
    MOVE_TIMING["waiting_for_clock"] = True

    # Block further moves off this position until a scan is adopted
    AWAITING_FRESH_SCAN = True

    return True

def berserk():
    """ Click beserk button in tournaments """
    global LOG
    # can only execute if no human interference.
    if is_capslock_on():
        LOG += "Tried to berserk but failed as caps lock is on. \n "
        return False
    if not SITE.supports_berserk:
        LOG += "Tried to berserk but {} has no berserk button. \n".format(SITE.name)
        return False
    return SITE.berserk(_site_actions())


def _opponent_has_played_first_move():
    """Whether the opponent has already made a move (their berserk window is
    effectively closed once they move without berserking)."""
    fens = DYNAMIC_INFO.get("fens") or []
    if DYNAMIC_INFO.get("last_moves"):
        return True
    if not fens:
        return False
    try:
        board = chess.Board(fens[-1])
        return board.board_fen() != chess.STARTING_BOARD_FEN
    except Exception:
        return False


def _retry_missing_ratings_for_rule(rounds=2, delay=0.12,
                                    budget_seconds=RULE_BERSERK_RATING_RETRY_BUDGET):
    """Retry rating OCR briefly when set_game left one side as None.

    Rule-based berserk cannot decide without both ratings, but this runs
    before move 1 while the clock is ticking: keep the retry on a hard
    wall-clock budget so an unreadable row cannot turn into a Lichess
    "didn't move" noStart forfeit.
    """
    global LOG
    deadline = time.monotonic() + budget_seconds
    for round_idx in range(max(1, rounds)):
        missing = [
            (side, key)
            for side, key in (("own", "self_rating"), ("opp", "opp_rating"))
            if GAME_INFO.get(key) is None
        ]
        if not missing or time.monotonic() >= deadline:
            return
        if round_idx:
            time.sleep(delay)
        for side, key in missing:
            if time.monotonic() >= deadline:
                return
            value = capture_rating_agreed(side=side, deadline=deadline)
            if value is not None:
                GAME_INFO[key] = value
                if key == "self_rating":
                    global LAST_KNOWN_SELF_RATING
                    LAST_KNOWN_SELF_RATING = value
                LOG += "Rule-based berserk: rating retry recovered {}={}. \n".format(key, value)


def maybe_rule_berserk(
    rating_gap=200,
    opp_factor_pct=80.0,
    arena=True,
):
    """Evaluate rule-based berserk for an arena game and click it if qualified.

    Requires the caller to have run set_game() already (ratings, side, initial
    time populated). If we are Black and the opponent has not moved yet, waits
    until their first move so their berserk status is knowable; a player who
    moves without berserking can no longer berserk. Returns True if berserk was
    attempted.
    """
    global LOG
    from common.berserk_rule import opponent_effective_rating, should_rule_berserk

    if GAME_INFO.get("playing_side") == chess.BLACK and not _opponent_has_played_first_move():
        LOG += (
            "Rule-based berserk: waiting for opponent's first move before "
            "deciding (their berserk window closes when they move without berserking). \n"
        )
        write_log()
        if not await_move(arena=arena):
            LOG += "Rule-based berserk: game ended while waiting for opponent's first move. \n"
            write_log()
            return False

    _retry_missing_ratings_for_rule()

    starting_time = GAME_INFO.get("opp_initial_time") or GAME_INFO.get("self_initial_time")
    opp_berserked = detect_opponent_berserked_at_start(starting_time)
    if opp_berserked and GAME_INFO.get("opp_initial_time"):
        GAME_INFO["opp_initial_time"] = GAME_INFO["opp_initial_time"] / 2.0
        LOG += "Rule-based berserk: opponent berserked at start; opp initial time -> {}s. \n".format(
            GAME_INFO["opp_initial_time"]
        )

    self_rating = GAME_INFO.get("self_rating")
    if self_rating is None and LAST_KNOWN_SELF_RATING is not None:
        self_rating = LAST_KNOWN_SELF_RATING
        GAME_INFO["self_rating"] = self_rating
        LOG += "Rule-based berserk: self_rating OCR missed; falling back to last known self rating {}. \n".format(
            self_rating
        )
    opp_rating = GAME_INFO.get("opp_rating")
    effective = opponent_effective_rating(opp_rating, opp_berserked, opp_factor_pct)
    if self_rating is None or effective is None:
        LOG += (
            "Rule-based berserk: missing rating (self={}, opp={}, opp_berserked={}); "
            "not berserking. \n".format(self_rating, opp_rating, opp_berserked)
        )
        write_log()
        return False

    qualifies = should_rule_berserk(
        self_rating, opp_rating, opp_berserked, rating_gap, opp_factor_pct
    )
    needed = effective + float(rating_gap)
    LOG += (
        "Rule-based berserk: self {} vs opp {} -> effective {:.1f} "
        "(opp_berserked={}, factor {:.0f}%); need self > {:.1f} -> {}. \n".format(
            self_rating,
            opp_rating,
            effective,
            opp_berserked,
            opp_factor_pct,
            needed,
            "BERSERKING" if qualifies else "not berserking",
        )
    )
    print(
        "Rule-based berserk: self {} vs effective {} (gap {} needed) -> {}".format(
            self_rating,
            round(effective, 1),
            rating_gap,
            "berserking" if qualifies else "not berserking",
        )
    )
    if not qualifies:
        write_log()
        return False
    write_log()
    result = berserk()
    time.sleep(0.5)
    return bool(result)

def back_to_lobby():
    """ Click button to go back to lobby after tournament game has finished. """
    global LOG
    # can only execute if no human interference.
    if is_capslock_on():
        LOG += "Tried to go back to lobby but failed as caps lock is on. \n "
        write_log()
        return False
    if not SITE.supports_back_to_lobby:
        LOG += "Tried to go back to lobby but {} has no lobby button. \n".format(SITE.name)
        write_log()
        return False
    result = SITE.back_to_lobby(_site_actions())
    write_log()
    return result

def join_tournament(tournament_name=None, tournament_url=None):
    """Click the JOIN button on a Lichess Arena tournament page (navigating via browser if needed)."""
    global LOG
    if is_capslock_on():
        LOG += "Tried to join tournament but failed as caps lock is on. \n "
        write_log()
        return False
    if not hasattr(SITE, "join_tournament"):
        LOG += "Site {} does not support join_tournament. \n".format(SITE.name)
        write_log()
        return False
    result = SITE.join_tournament(
        _site_actions(),
        tournament_name=tournament_name,
        tournament_url=tournament_url,
    )
    write_log()
    return result

def withdraw_tournament():
    """Click PAUSE / WITHDRAW on a Lichess Arena tournament page."""
    global LOG
    if is_capslock_on():
        LOG += "Tried to withdraw from tournament but failed as caps lock is on. \n "
        write_log()
        return False
    if not hasattr(SITE, "withdraw_tournament"):
        LOG += "Site {} does not support withdraw_tournament. \n".format(SITE.name)
        write_log()
        return False
    result = SITE.withdraw_tournament(_site_actions())
    write_log()
    return result

def is_tournament_finished():
    """Return True if the visible tournament page shows the arena is finished."""
    if not hasattr(SITE, "is_tournament_finished"):
        return False
    return bool(SITE.is_tournament_finished())


def is_search_in_progress(time_control=None):
    """Return True if a casual matchmaking search is visibly active on screen."""
    if not hasattr(SITE, "is_search_in_progress"):
        return False
    return bool(SITE.is_search_in_progress(time_control))


def cancel_active_seek():
    """Cancel an active casual matchmaking search before stopping/exiting so a
    delayed pairing cannot start an unattended game after the bot has quit."""
    global LOG
    if is_capslock_on():
        LOG += "Tried to cancel active search, but caps lock is on. \n"
        write_log()
        return False
    if not hasattr(SITE, "cancel_search"):
        return False
    result = SITE.cancel_search(_site_actions())
    write_log()
    return result

def resign():
    global LOG
    # can only execute if no human interference.
    if is_capslock_on():
        LOG += "Tried resign the game but failed as caps lock is on. \n "
        write_log()
        return False

    result = SITE.resign(_site_actions())
    write_log()
    return result

def new_game(time_control="1+0"):
    """
    Click through the UI to start a new game with the specified time control.

    The guards here are client policy and apply on every site; the lobby
    click sequence itself is site-specific and lives in sites/.

    Args:
        time_control: Time control string like "1+0", "3+0", etc.

    Returns:
        True if successful, False if it was not safe (or not possible) to act.
    """
    global LOG
    # can only execute if no human interference.
    if is_capslock_on():
        LOG += "Tried to start new game with time control {} but failed as caps lock is on. \n ".format(time_control)
        write_log()
        return False

    # Never seek while a game is being played: the play-button clicks would
    # land on the running game (this happens when game setup fails during the
    # lobby-to-game page transition). *Which* screen counts as a live game is
    # the site's question, not the client's - the old test here was Lichess's
    # (a clock readable at a live clock position), and on chess.com, whose
    # clock never moves and keeps showing the final time, it was true on every
    # finished board too.
    live = SITE.live_game_on_screen()
    if live is not None:
        debug_files = save_debug_screenshot(
            "new_game_blocked_live_game", extra_info={'reason': live})
        LOG += "ERROR: Tried to seek a new game but a live game appears to be on screen ({}). Not clicking. Debug files: {}. \n".format(
            live, debug_files)
        write_log()
        return False

    LOG += "Seeking a new game at {}. \n".format(time_control)
    result = SITE.start_new_game(_site_actions(), time_control)
    LOG += "Seek click-through {}. \n".format("completed" if result else "did not run")
    write_log()
    return result

def maybe_rematch(time_control="1+0", expected_time=None, probability=None):
    """Optionally offer or accept a rematch after a non-arena game.

    Rolled against ``probability``; on success waits 0.5-2s, clicks the site's
    Rematch / Accept control, then polls for up to 4-7s for the rematch game to
    appear. Returns the new game's starting time in seconds if it started
    during that wait, otherwise ``None`` so the caller can run its normal
    new-game search.
    """
    global LOG
    prob = REMATCH_PROBABILITY if probability is None else float(probability)
    prob = max(0.0, min(1.0, prob))
    if prob <= 0.0:
        LOG += "Rematch skipped (probability is 0). \n"
        write_log()
        return None
    roll = random.random()
    if roll >= prob:
        LOG += "Rematch skipped (roll {:.3f} >= probability {:.3f}). \n".format(roll, prob)
        write_log()
        return None
    if is_capslock_on():
        LOG += "Rematch skipped: caps lock is on. \n"
        write_log()
        return None

    pre_delay = float(random.uniform(*REMATCH_PRE_DELAY_RANGE))
    LOG += "Rematch roll hit ({:.3f} < {:.3f}); waiting {:.2f}s before offering/accepting. \n".format(
        roll, prob, pre_delay)
    write_log()
    time.sleep(pre_delay)

    try:
        action = SITE.rematch(_site_actions())
    except Exception as exc:
        LOG += "Rematch interaction failed: {}. \n".format(exc)
        write_log()
        return None
    if not action:
        LOG += "Rematch control not available; falling back to new game search. \n"
        write_log()
        return None

    LOG += "Rematch {} sent; waiting for a new game response... \n".format(action)
    write_log()
    response_wait = float(random.uniform(*REMATCH_RESPONSE_WAIT_RANGE))
    wait_start = time.time()
    deadline = wait_start + response_wait
    while time.time() < deadline:
        res = new_game_found(expected_time=expected_time)
        if res is not None:
            elapsed = time.time() - wait_start
            play_sound("assets/audio/new_game_found.mp3")
            LOG += "Rematch new game appeared after {:.2f}s. \n".format(elapsed)
            write_log()
            return res
        time.sleep(max(0.05, min(0.25, deadline - time.time())))

    LOG += "No rematch response/new game within {:.2f}s; falling back to new game search. \n".format(
        response_wait)
    write_log()
    return None

def find_clicks(move_uci):
    ''' Given a move in uci form, find the click from and click to positions. '''
    start_x , start_y = START_X, START_Y # this represents top left square of chess board for calibration
    step = STEP
    move_obj = chess.Move.from_uci(move_uci)
    from_square = move_obj.from_square
    to_square = move_obj.to_square
    if GAME_INFO["playing_side"] == chess.WHITE:
        # a1 square is bottom left
        rank_fr = chess.square_rank(from_square)
        file_fr = chess.square_file(from_square)
        click_from_x = start_x + file_fr*step + step/2
        click_from_y = start_y + (7-rank_fr)*step + step/2
        
        rank_to = chess.square_rank(to_square)
        file_to = chess.square_file(to_square)
        click_to_x = start_x + file_to*step + step/2
        click_to_y = start_y + (7-rank_to)*step + step/2
    else:
        # a1 square is top right
        rank_fr = chess.square_rank(from_square)
        file_fr = chess.square_file(from_square)
        click_from_x = start_x + (7-file_fr)*step + step/2
        click_from_y = start_y + rank_fr*step + step/2
        
        rank_to = chess.square_rank(to_square)
        file_to = chess.square_file(to_square)
        click_to_x = start_x + (7-file_to)*step + step/2
        click_to_y = start_y + rank_to*step + step/2
    return click_from_x, click_from_y, click_to_x, click_to_y

def ponder_position():
    """ Given the position is not our turn, get our engine to ponder the position.
    
        Returns a ponder dic
    """
    global DYNAMIC_INFO, GAME_INFO, ENGINE, LOG, PONDER_DIC
    while True:
        time.sleep(0.1)
        # first assert the position we want to ponder is not our turn
        ponder_board = chess.Board(DYNAMIC_INFO["fens"][-1])
        if ponder_board.turn == GAME_INFO["playing_side"]:
            continue
        elif len(DYNAMIC_INFO["fens"]) < 4:
            # do not ponder if we don't have too much previous information
            continue
        
        # Now ponder position
        prev_ponder_board = chess.Board(DYNAMIC_INFO["fens"][-2])
        
        # if low on time, use stockfish ponder
        own_time = DYNAMIC_INFO["self_clock_times"][-1]
        if own_time < 10:
            time_allowed = 0.05
            ponder_width = 2
            LOG += "Pondering position with Stockfish due to time constraint: {}. \n".format(ponder_board.fen())
            # the number of root moves is less so our moves are not too computer like. we shall randomly sample
            no_legal_moves = len(list(ponder_board.legal_moves))
            sample_no = max(int(no_legal_moves/2),1)
            root_moves = random.sample(list(ponder_board.legal_moves), sample_no)
            LOG += "Randomly sample moves for opponent are: {} \n".format(root_moves)
            ponder_dic = ENGINE.stockfish_ponder(ponder_board, time_allowed, ponder_width, use_ponder=True, root_moves=root_moves)
        else:
            time_allowed = GAME_INFO["self_initial_time"]/60
            ponder_width = 1
            search_width = DIFFICULTY
            LOG += "Pondering position {}. \n".format(ponder_board.fen())
            ponder_dic = ENGINE.ponder(ponder_board, time_allowed, search_width, prev_board=prev_ponder_board, ponder_width=ponder_width, use_ponder=True)
        
        if ponder_dic is not None:
            PONDER_DIC.update(ponder_dic)
            LOG += "Engine outputted ponder_dic during ponder time, updating our ponder_dic. \n"
            LOG += "Current ponder dic is: \n {} \n".format(PONDER_DIC)
            write_log()
        

def _persist_game_history(arena=False):
    """Write a local JSONL history entry for the just-finished game."""
    try:
        from common.logging import get_logger
        logger = get_logger()
        session_dir = str(getattr(logger, "session_dir", "") or "")
    except Exception:
        session_dir = ""

    base_t = GAME_INFO.get("base_initial_time")
    self_t = GAME_INFO.get("self_initial_time")
    opp_t = GAME_INFO.get("opp_initial_time")
    init_t = base_t or self_t
    tc_str = f"{int(init_t)}s" if init_t is not None else ""
    self_b = bool(base_t and self_t and float(self_t) <= float(base_t) * 0.55)
    opp_b = bool(base_t and opp_t and float(opp_t) <= float(base_t) * 0.55)
    final_fen = DYNAMIC_INFO["fens"][-1] if DYNAMIC_INFO.get("fens") else ""
    signal = LAST_GAME_END_SIGNAL

    # If Lichess ended via clock_fallback (which carries no winner), wait
    # briefly for the result template / notation message to finish rendering
    # and re-probe once so we can record win/loss/draw immediately.
    if (
        signal is not None
        and getattr(signal, "method", "") == "clock_fallback"
        and not GAME_INFO.get("resigned_by_bot", False)
    ):
        try:
            time.sleep(0.4)
            retry_signal = SITE.detect_game_end(fens=DYNAMIC_INFO.get("fens", []), arena=arena)
            if retry_signal is not None and getattr(signal, "method", "") == "clock_fallback":
                if getattr(retry_signal, "method", "") != "clock_fallback":
                    signal = retry_signal
        except Exception:
            pass

    try:
        record_completed_game(
            site=getattr(SITE, "name", "lichess"),
            account=os.getenv("HCP_ACCOUNT", "").strip(),
            playing_side=GAME_INFO.get("playing_side"),
            started_at=GAME_INFO.get("game_start_wall"),
            time_control=tc_str,
            self_rating=GAME_INFO.get("self_rating"),
            opp_rating=GAME_INFO.get("opp_rating"),
            signal=signal,
            final_fen=final_fen,
            bot_moves=GAME_INFO.get("bot_moves", 0),
            caps_lock_used=GAME_INFO.get("caps_lock_used", False),
            resigned_by_bot=GAME_INFO.get("resigned_by_bot", False),
            session_dir=session_dir,
            base_initial_time=base_t,
            self_initial_time=self_t,
            opp_initial_time=opp_t,
            self_berserk=self_b,
            opp_berserk=opp_b,
            arena=bool(arena),
        )
    except Exception:
        pass


def _enforce_contingent_reaction_floor(
    move_uci: str,
    turn_origin: float,
    own_time: float,
    *,
    is_primary_ponder: bool = False,
    opp_blundered: bool = False,
) -> float:
    """Sleep any remaining difference needed to satisfy the contingent reaction
    floor before clicking ``move_uci``. Returns extra seconds slept (0.0 if none)."""
    global LOG
    fens = DYNAMIC_INFO.get("fens") or []
    if len(fens) < 2:
        return 0.0
    curr_board = chess.Board(fens[-1])
    if curr_board.turn != GAME_INFO["playing_side"]:
        curr_board.turn = GAME_INFO["playing_side"]
    prev_board = chess.Board(fens[-2])
    prev_prev_board = chess.Board(fens[-3]) if len(fens) >= 3 else None
    initial_time = GAME_INFO.get("self_initial_time") or 60.0
    floor_secs, assessment = contingent_reaction_floor_for_move(
        curr_board,
        move_uci,
        own_time,
        initial_time,
        prev_board=prev_board,
        prev_prev_board=prev_prev_board,
        last_moves=DYNAMIC_INFO.get("last_moves") or [],
        is_primary_ponder=is_primary_ponder,
        opp_blundered=opp_blundered,
    )
    if floor_secs is None:
        return 0.0
    elapsed = max(0.0, time.time() - turn_origin)
    projected_total = elapsed + expected_gesture_secs(own_time)
    if projected_total >= floor_secs:
        return 0.0
    extra_sleep = floor_secs - projected_total
    LOG += (
        "Contingent reaction floor ({}): sleeping extra {:.3f}s to reach {:.3f}s "
        "total response floor (elapsed={:.3f}s). \n"
    ).format(assessment.reason, extra_sleep, floor_secs, elapsed)
    time.sleep(extra_sleep)
    return extra_sleep


def run_game(arena=False):
    """ The main lopp for the client while playing the game. """
    global DYNAMIC_INFO, PONDER_DIC, LAST_MOVE_SECS, PONDER_CHAIN_LEN, TURN_DETECTED_AT, GAME_INFO, ENGINE, LOG, AWAITING_FRESH_SCAN
    # ponder_proc = Process(target=ponder_position)
    # ponder_proc.start()
    while True:
        write_log()
            
        result = await_move(arena=arena)
        
        
        write_log()
        if result == False:
            # Then game has ended
            write_log()
            _persist_game_history(arena=arena)
            return
        
        # check if manual mode on
        if is_capslock_on():
            GAME_INFO["caps_lock_used"] = True
            continue
        
        # start timing (anchor turn_origin to the scan that first saw our turn,
        # bounded to 0.6s before `start` so a manual capslock pause never skews it)
        start = time.time()
        if TURN_DETECTED_AT is not None and TURN_DETECTED_AT <= start:
            turn_origin = max(TURN_DETECTED_AT, start - 0.6)
        else:
            turn_origin = start
        TURN_DETECTED_AT = None
        
        # Then it is our move
        # If we have sufficient time, he first thing we check if the current board 
        # position is in our ponder dic.
        # These are positions we have already considered in the past, and their
        # corresponding responses.
        own_time = DYNAMIC_INFO["self_clock_times"][-1]
        # Record the settled window before anything reads the history.
        _sync_position_history()
        current_board_fen = chess.Board(DYNAMIC_INFO["fens"][-1]).board_fen()
        # PONDER_DIC is keyed on placement alone, carries no history and is
        # cleared only at game start, so inside a repetition loop it replays
        # the identical cached reply with no engine call at all -- which is
        # how half the shuffle moves in the 2026-09-05 threefold were played.
        # Once a position comes round a second time, think again.
        repeating_now = current_position_seen_before()
        if repeating_now and current_board_fen in PONDER_DIC:
            LOG += ("Position has occurred before this game; skipping the ponder fast path so the "
                    "repetition is priced properly rather than replayed from cache. \n")
        if own_time > 10:            
            if current_board_fen in PONDER_DIC and not repeating_now:
                response_dic = PONDER_DIC[current_board_fen]
                response_uci = response_dic["move"]
                premove = response_dic["premove"]
                _cb = chess.Board(DYNAMIC_INFO["fens"][-1])
                _rm = chess.Move.from_uci(response_uci)
                _is_cap = _rm in _cb.legal_moves and _cb.is_capture(_rm)
                if not _is_cap and should_skip_ponder_after_deep_think(
                    LAST_MOVE_SECS, GAME_INFO["self_initial_time"]
                ):
                    LOG += "Skipping instant ponder hit right after deep think ({:.2f}s) for pacing continuity. \n".format(
                        LAST_MOVE_SECS or 0.0)
                else:
                    LOG += "Found current position in ponder dic. Responding with corresponding move: {} and premove: {} \n".format(response_uci, premove)
                    
                    # wait a certain amount of time that depends on the time control
                    wait_time = ponder_response_wait(GAME_INFO["self_initial_time"], QUICKNESS,
                                                     pace_sf=ENGINE.ponder_pace_sf,
                                                     prev_move_secs=LAST_MOVE_SECS)
                    LOG += "Spending {} seconds wait for ponder dic response. \n".format(wait_time)
                    time.sleep(wait_time)
                    _enforce_contingent_reaction_floor(
                        response_uci,
                        turn_origin,
                        own_time,
                        is_primary_ponder=bool(response_dic.get("primary", False)),
                    )
                    successful, _diverged = _execute_move_with_retries(
                        response_uci, premove=premove,
                        expected_board_fen=current_board_fen,
                        own_time=own_time, label="Pondered move")
                    if successful:
                        LOG += "Made pondered moves successfully. \n"
                    elif _diverged:
                        AWAITING_FRESH_SCAN = False
                    LAST_MOVE_SECS = time.time() - start
                    # Quick opponent-turn ponder after a fast ponder hit so fast
                    # streaks can chain (0s -> 0s) without runaway chains.
                    if (
                        successful
                        and PONDER_CHAIN_LEN < MAX_PONDER_HIT_CHAIN
                        and own_time > FAST_PONDER_MIN_CLOCK
                        and (getattr(ENGINE, "game_ponder_width", None) or 0) > FAST_PONDER_WIDTH_OFFSET
                        and _rm in _cb.legal_moves
                    ):
                        _after_p = _cb.copy()
                        _after_p.push(_rm)
                        if _after_p.outcome() is None:
                            _fw = min(
                                (ENGINE.game_ponder_width or 0) - FAST_PONDER_WIDTH_OFFSET,
                                FAST_PONDER_MAX_WIDTH,
                            )
                            _chained = ENGINE.stockfish_ponder(
                                _after_p, FAST_PONDER_TIME_ALLOWED, _fw, use_ponder=True
                            )
                            if _chained:
                                for _idx, (_bfen, _ruci) in enumerate(_chained.items()):
                                    PONDER_DIC[_bfen] = {
                                        "move": _ruci,
                                        "premove": None,
                                        "primary": (_idx == 0),
                                    }
                    PONDER_CHAIN_LEN += 1
                    write_log() 
                    continue
            elif len(DYNAMIC_INFO["fens"]) >= 2 and len(PONDER_DIC) >= 1 and not repeating_now:
                # even if the position is not in ponder dic, if the last
                # pondered move was a safe premove in the previous position,
                # with some probability play it if it is legal move
                # (skipped in a repeating position for the same reason as the
                # exact hit above -- the stale move is usually the shuffle)
                last_pondered_move_obj = chess.Move.from_uci(list(PONDER_DIC.values())[-1]["move"])
                last_board = chess.Board(DYNAMIC_INFO["fens"][-2])
                curr_board = chess.Board(DYNAMIC_INFO["fens"][-1])
                #switch the trun
                dummy_board = curr_board.copy()
                dummy_board.turn = GAME_INFO["playing_side"]
                if last_pondered_move_obj in dummy_board.legal_moves:
                    if (last_board.turn != GAME_INFO["playing_side"]
                            and last_board.color_at(last_pondered_move_obj.from_square) == GAME_INFO["playing_side"]
                            and check_safe_premove(last_board, last_pondered_move_obj.uci())
                            and not scramble_fire_veto(dummy_board, last_pondered_move_obj.uci())):
                        # then with some probability play it
                        # the lower the time control the more likely we do this
                        initial_time = GAME_INFO["self_initial_time"]
                        prob = np.sqrt(1/initial_time)
                        if initial_time < 200 and np.random.random() < prob:
                            # then we do it
                            LOG += "Did not find position in ponder_dic, but the last ponder move {} was considered a safe premove in position {}. By chance making this pondered move anyway. \n".format(dummy_board.san(last_pondered_move_obj), last_board.fen())
                            wait_time = ponder_response_wait(initial_time, QUICKNESS,
                                                             pace_sf=ENGINE.ponder_pace_sf,
                                                             prev_move_secs=LAST_MOVE_SECS)
                            LOG += "Spending {} seconds wait for ponder dic response. \n".format(wait_time)
                            time.sleep(wait_time)
                            _enforce_contingent_reaction_floor(
                                last_pondered_move_obj.uci(),
                                turn_origin,
                                own_time,
                                is_primary_ponder=False,
                            )
                            successful, _diverged = _execute_move_with_retries(
                                last_pondered_move_obj.uci(),
                                expected_board_fen=current_board_fen,
                                own_time=own_time, label="Pondered move")
                            if successful:
                                LOG += "Made pondered moves successfully. \n"
                            elif _diverged:
                                AWAITING_FRESH_SCAN = False
                            LAST_MOVE_SECS = time.time() - start
                            write_log()
                            continue
                
        elif own_time < 10 and len(DYNAMIC_INFO["fens"]) >= 2 and len(PONDER_DIC) >= 1:
            last_board = chess.Board(DYNAMIC_INFO["fens"][-2])
            curr_board = chess.Board(DYNAMIC_INFO["fens"][-1])
            dummy_board = curr_board.copy()
            dummy_board.turn = GAME_INFO["playing_side"]
            _opp_hint = DYNAMIC_INFO["last_moves"][-1] if DYNAMIC_INFO.get("last_moves") else None
            # Exact ponder hit first: the opponent played the move we
            # prepared for, so bang out the prepared reply like a human
            # scrambling. Strong humans fire ~60% of their sub-10s moves
            # instantly and those are their SAFEST moves (2500-2800 corpus:
            # emt0 blunder rate 0.070 vs 0.077 thought) -- quality instants
            # come from preparation, not from more blind stale fires.
            # ...unless the position has come round again, where firing the
            # cached reply is what closes the loop. A threefold hands back a
            # won game outright, which costs far more than the ~0.3s of clock
            # that re-thinking spends.
            if current_board_fen in PONDER_DIC and not repeating_now:
                response_dic = PONDER_DIC[current_board_fen]
                response_uci = response_dic["move"]
                if chess.Move.from_uci(response_uci) in dummy_board.legal_moves:
                    LOG += "Found current position in ponder dic during scramble. Firing prepared response: {} and premove: {} \n".format(response_uci, response_dic["premove"])
                    wait_time = scramble_response_wait()
                    LOG += "Spending {} seconds wait for scramble ponder response. \n".format(wait_time)
                    time.sleep(wait_time)
                    _enforce_contingent_reaction_floor(
                        response_uci,
                        turn_origin,
                        own_time,
                        is_primary_ponder=bool(response_dic.get("primary", False)),
                    )
                    successful, _diverged = _execute_move_with_retries(
                        response_uci, premove=response_dic["premove"],
                        expected_board_fen=current_board_fen,
                        own_time=own_time, label="Scramble ponder move")
                    if successful:
                        LOG += "Made pondered moves successfully. \n"
                    elif _diverged:
                        AWAITING_FRESH_SCAN = False
                    LAST_MOVE_SECS = time.time() - start
                    write_log()
                    continue
            # when we are super low on time, we are likely to premove even more.
            # even when it is not a safe pondered move, we may still do it if is legal
            # with some probability
            # Fire eagerness and hang-blindness both follow this game's
            # character: a snappy game fires more stale moves, a low-skill
            # game doesn't check where they land (skill-gated veto -- an
            # unconditional veto collapsed the blunder tail to 0.37x human).
            # Only consider stale moves that were already pre-legal before the
            # opponent's move so blind fires behave like genuine late premoves.
            prob = (30 - own_time)/50 * (ENGINE.game_scramble_fire_sf or 1.0)
            veto_p = ENGINE.scramble_veto_p
            # we consider last 10 pondered moves here instead
            candidate_moves = [
                chess.Move.from_uci(x["move"])
                for x in list(PONDER_DIC.values())[-10:]
                if chess.Move.from_uci(x["move"]) in dummy_board.legal_moves
                and was_move_pre_legal_before_opp(
                    last_board, dummy_board, x["move"], opp_move_uci=_opp_hint
                )
            ]
            fired_scramble_move = False
            for move_obj in candidate_moves:
                if check_safe_premove(last_board, move_obj.uci()) or \
                        (np.random.random() < prob and not (np.random.random() < veto_p and scramble_fire_veto(dummy_board, move_obj.uci()))):
                    # then we do it
                    LOG += "Did not find position in ponder_dic, but the last ponder move {} was considered a safe premove in position {}. By chance making this pondered move anyway. \n".format(dummy_board.san(move_obj), dummy_board.fen())
                    wait_time = scramble_response_wait()
                    LOG += "Spending {} seconds wait for ponder dic response. \n".format(wait_time)
                    time.sleep(wait_time)
                    _enforce_contingent_reaction_floor(
                        move_obj.uci(),
                        turn_origin,
                        own_time,
                        is_primary_ponder=False,
                    )
                    successful, _diverged = _execute_move_with_retries(
                        move_obj.uci(), expected_board_fen=current_board_fen,
                        own_time=own_time, label="Scramble move")
                    if successful:
                        LOG += "Made pondered moves successfully. \n"
                    elif _diverged:
                        AWAITING_FRESH_SCAN = False
                    LAST_MOVE_SECS = time.time() - start
                    fired_scramble_move = True
                    write_log()
                    break
            if fired_scramble_move:
                # The move for this position has been played. Every other
                # ponder fast path continues the outer loop here; falling
                # through instead would ask the engine for a move off the
                # now-superseded DYNAMIC_INFO and click that too, playing a
                # second move chosen for a position that no longer exists --
                # a blind premove that skips scramble_fire_veto and
                # check_safe_premove entirely, fired at the worst possible
                # moment (sub-10s clock, after an opponent deviation).
                continue

        write_log()
        
        # form engine_input_dic
        
        # First make sure the position is not over
        last_board = chess.Board(DYNAMIC_INFO["fens"][-1])
        if last_board.outcome() is not None:
            if len(DYNAMIC_INFO["fens"]) < 2:
                # A terminal board with no linked move history was just wiped
                # by an unlinkable scan (e.g. a rook straddling two squares
                # reading as empty -> K vs K+B insufficient material). Do not
                # abandon the live game on an unlinked misread; rescan until
                # either a linked position or the site's game-over UI confirms.
                LOG += (
                    f"Adopted position {DYNAMIC_INFO['fens'][-1]} has terminal outcome "
                    f"({last_board.outcome().termination}) but no linked move "
                    "history (possible misread). Rescanning instead of ending game. \n"
                )
                write_log()
                continue
            # Linked terminal board: record via check_game_end + history before exiting.
            check_game_end(arena=arena)
            write_log()
            _persist_game_history(arena=arena)
            return
        input_dic = DYNAMIC_INFO.copy()
        # Whole-game repetition counts, which DYNAMIC_INFO["fens"] is far too
        # short to carry. Without these the engine cannot tell a repetition
        # from any other quiet move.
        _sync_position_history()
        input_dic["position_counts"] = position_counts()
        input_dic["side"] = GAME_INFO["playing_side"]
        input_dic["self_initial_time"] = GAME_INFO["self_initial_time"]
        input_dic["opp_initial_time"] = GAME_INFO["opp_initial_time"]
        input_dic["base_initial_time"] = (
            GAME_INFO.get("base_initial_time") or GAME_INFO["self_initial_time"]
        )
        input_dic["opp_rating"] = GAME_INFO["opp_rating"]
        input_dic["self_rating"] = GAME_INFO["self_rating"]
        input_dic["prev_move_secs"] = LAST_MOVE_SECS
        
        # check if manual mode on
        if is_capslock_on():
            continue
        
        try:
            ENGINE.update_info(input_dic)
        except InvalidPositionError as e:
            # A structurally impossible position slipped into the fen
            # history (corrupt scrape). Don't let it kill the client:
            # go back to scanning, the next clean scrape replaces it.
            debug_files = save_debug_screenshot(
                "engine_rejected_position",
                extra_info={'error': str(e), 'fens': DYNAMIC_INFO["fens"]})
            LOG += "ERROR: Engine rejected position as structurally impossible ({}). Rescanning. Debug files: {}. \n".format(
                e, debug_files)
            write_log()
            continue

        # Once we send the information to the engine, first check if
        if ENGINE._decide_resign() == True:
            if not DYNAMIC_INFO["last_moves"]:
                # A resign-worthy position with no linked move history means
                # the fen history was just wiped by an unlinkable scan - far
                # more likely a stable misread (e.g. a piece on a grey
                # premove-highlight square reading as empty) than a real
                # collapse. A genuinely lost position survives to the next
                # linked scan, so resigning waits for one.
                LOG += "Engine wants to resign but the position has no linked move history (possible misread). Not resigning on this scan. \n"
                write_log()
            else:
                LOG += "Engine has decided to resign. Executing resign interaction. \n"
                time.sleep(resign_pause())
                successful = resign()
                if successful == True:
                    GAME_INFO["resigned_by_bot"] = True
                    # The caller seeks a new game right after this returns.
                    # Right after the resign click, the game-over overlay
                    # hasn't rendered yet but the in-game clock is still
                    # readable, so new_game()'s live_game_on_screen guard
                    # sees what looks like a running game and refuses to
                    # seek - wasting a full await_new_game timeout. Wait for
                    # the overlay to actually appear first.
                    wait_start = time.time()
                    while time.time() - wait_start < 5 and not SITE.game_over_screen_visible():
                        time.sleep(0.2)
                    _persist_game_history(arena=arena)
                    return
                else:
                    # was not able to resign, keep playing I guess
                    pass

        # check if manual mode on
        if is_capslock_on():
            GAME_INFO["caps_lock_used"] = True
            continue
        
        output_dic = ENGINE.make_move()
        PONDER_CHAIN_LEN = 0
        
        LOG += "Received output_dic from engine: {} \n".format(output_dic)
        end = time.time()
        LOG += "Time taken to get move from engine: {} \n".format(end-start)
        write_log()
        # if there is time left over, then wait a bit
        intended_break = output_dic["time_take"]
        if end - start - intended_break < -1*MOVE_DELAY:
            time.sleep(intended_break - (end-start) - MOVE_DELAY)
            
        move_made_uci = output_dic["move_made"]
        premove = output_dic["premove"]
        ponder_dic = output_dic["ponder_dic"]
        
        if ponder_dic is not None:
            # update ponder_dic
            PONDER_DIC.update(ponder_dic)
            LOG += "Engine outputted ponder_dic, updating our ponder_dic. \n"
            LOG += "Current ponder dic is: \n {} \n".format(PONDER_DIC)
        write_log()

        _enforce_contingent_reaction_floor(
            move_made_uci,
            turn_origin,
            own_time,
            is_primary_ponder=False,
            opp_blundered=(getattr(ENGINE, "opponent_just_blundered", False) is True),
        )
        successful, _diverged = _execute_move_with_retries(
            move_made_uci, premove=premove,
            expected_board_fen=current_board_fen,
            own_time=own_time, label="Move")
        if successful:
            GAME_INFO["bot_moves"] = GAME_INFO.get("bot_moves", 0) + 1
            LOG += "Made moves and/or premoves successfully. \n"
            if own_time >= 15:
                time.sleep(0.1)
        elif _diverged:
            AWAITING_FRESH_SCAN = False
        LAST_MOVE_SECS = time.time() - start

        # If rating OCR missed at game start (e.g. Lichess layout still shifting
        # from start1 -> play on move 1), retry once after move 2 in play layout.
        if GAME_INFO.get("bot_moves") == 2 and (
            GAME_INFO.get("self_rating") is None or GAME_INFO.get("opp_rating") is None
        ):
            try:
                if GAME_INFO.get("self_rating") is None:
                    GAME_INFO["self_rating"] = capture_rating_agreed(side="own")
                if GAME_INFO.get("opp_rating") is None:
                    GAME_INFO["opp_rating"] = capture_rating_agreed(side="opp")
            except Exception:
                pass
        write_log()
            
            
# if __name__ == "__main__":
#     # while True:
#     games = 6
#     for i in range(games):
#         time.sleep(0.3)
#         res = await_new_game()
#         if res is not None:
#             set_game(res)
#             run_game()
#             print("finished game")
#             if i < games-1:
#                 new_game("1+0")
#             print(i)
        
    
