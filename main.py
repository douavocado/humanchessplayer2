#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan  1 21:22:09 2025

@author: james
"""
import time
import sys
import random
import atexit
import os

import argparse

# Import only the constants module first, delay other imports
import common.constants as constants
from common.logging import init_logging, get_logger, LogLevel
from common.platform_compat import init as init_platform, play_sound

# The policy nets are small single-position CPU models; letting torch spin up
# 8 intra-op threads makes each forward slower and jittery when the live
# client is also running Stockfish. One thread matches the simulator/offline
# workers and keeps inference ~9ms stable (vs ~15ms + spikes).
try:
    import torch as _torch
    _torch.set_num_threads(1)
except Exception:
    pass

# Before anything reads a screen coordinate or captures a frame. On Windows
# this declares DPI awareness; without it every click silently lands at the
# display-scaling fraction of where it should. No-op on Linux.
init_platform()

parser = argparse.ArgumentParser(description="Setting game mode")
parser.add_argument("-t", "--time", type=int, default=60,
                    help="The time control in seconds")
parser.add_argument("-i", "--increment", type=int, default=0,
                    help="The time control increcrement in seconds")
parser.add_argument("-g", "--games", type=int, default=5,
                    help="The number of games to play of the specified time control. Only used when not in tournament mode.")
parser.add_argument("-a", "--arena", help="Tournament arena mode",
                        action="store_true")
berserk_group = parser.add_mutually_exclusive_group()
berserk_group.add_argument("-b", "--berserk", help="Always beserk in tournament arena mode",
                        action="store_true")
berserk_group.add_argument("--rule-berserk", action="store_true",
                    help="In arena mode, berserk only when rating rule qualifies: "
                         "self rating > opponent effective rating + gap. Opponent "
                         "effective rating is their rating, or their rating scaled "
                         "by --rule-berserk-opp-factor if they already berserked.")
parser.add_argument("--rule-berserk-gap", type=float, default=200.0,
                    help="Required rating edge over opponent effective rating "
                         "for --rule-berserk (default 200)")
parser.add_argument("--rule-berserk-opp-factor", type=float, default=80.0,
                    help="Opponent effective rating as a percentage of their "
                         "rating when they have berserked (default 80 = 80%%)")
parser.add_argument("--auto-join", action="store_true",
                    help="In arena mode, automatically click the JOIN button "
                         "on the open Lichess tournament page before waiting "
                         "for pairings")
parser.add_argument("--arena-url", type=str, default=None,
                    help="In arena mode with --auto-join, tournament URL to "
                         "navigate to via the browser address bar before "
                         "clicking JOIN")
parser.add_argument("--arena-name", type=str, default=None,
                    help="In arena mode with --auto-join, tournament name to "
                         "find and click manually via PLAY -> Arena tournaments "
                         "(e.g. 'Hourly Bullet Arena')")
parser.add_argument("--join-at", type=str, default=None,
                    help="In arena mode, wait until this local HH:MM time "
                         "(24-hour) before joining/starting")
parser.add_argument("--arena-max-games", type=int, default=0,
                    help="Maximum games to play in arena mode (0 = play until "
                         "tournament ends). Clicks PAUSE/WITHDRAW on exit.")
parser.add_argument("--auto-start", action="store_true",
                    help="Immediately seek a new game on startup instead of "
                         "waiting for the initial seek timeout (casual mode "
                         "only; skipped if a live game is already on screen)")
parser.add_argument("--rematch-probability", type=float, default=None,
                    help="Probability (0..1) of offering/accepting a rematch "
                         "after a non-arena game. On a miss or timeout the bot "
                         "falls back to its normal new-game search")
parser.add_argument("--seek-timeout", type=int, default=None,
                    help="Seconds to wait per casual seek window before "
                         "re-checking/re-seeking (default: 180s)")
parser.add_argument("-d", "--difficulty", type=int, default=None,
                    help="Engine difficulty level (overrides default from constants)")
parser.add_argument("-q", "--quickness", type=float, default=None,
                    help="Engine quickness (overrides default from constants)")
parser.add_argument("-m", "--mouse-quickness", type=float, default=None,
                    help="Mouse quickness (overrides default from constants)")
parser.add_argument("--target-rating", type=int, default=None,
                    help="PACE dial, not a strength dial: sets move-time "
                         "pacing to match this human rating band, and nothing "
                         "else. Snaps to a supported level "
                         "(common.strength_profiles.STRENGTH_LEVELS) because "
                         "the measured resolution is ~200-300 Elo. Only "
                         "quickness has a fitted rating mapping; move "
                         "agreement and error rates are unaffected. -q wins "
                         "over this")
parser.add_argument("--opening-book-fast-path", action="store_true", default=None,
                    help="Play opening-book moves without running the "
                         "analytics scans first. Raises the opening "
                         "instant-move rate to roughly human (0.37 -> 0.57 vs "
                         "a human 0.565) and queues a book-derived premove. "
                         "Off by default: the added premove volume is not yet "
                         "cleared against blunder_rate_timepressure, which "
                         "needs ~600 games/arm to measure")
parser.add_argument("--reeval-order", choices=("random", "human", "eval"),
                    default=None,
                    help="Which candidates get the deeper second look when "
                         "there is not time for all of them (default "
                         "common.search_constants.REEVAL_ORDER). 'eval' is a "
                         "strength setting: +0.021 t1, but by playing better")
parser.add_argument("--prob-model", default=None,
                    help="Move-probability model: 'legacy' (the original "
                         "phase-scorer blend + alteration, default) or a "
                         "policy checkpoint name in models/model_weights/ "
                         "(e.g. policy_m2_mixed.pt)")
parser.add_argument("--human-search-mode",
                    choices=("legacy", "recalibrated", "myopic_tree"),
                    default=None,
                    help="Human move-selection / tree-traversal strategy "
                         "(default common.search_constants.HUMAN_SEARCH_MODE): "
                         "'myopic_tree' (tension-guided human quiescence), "
                         "'recalibrated', or 'legacy'")
parser.add_argument("--midgame-breadth-bonus", type=int, default=None,
                    help="Extra midgame search breadth (default "
                         "common.search_constants."
                         "MIDGAME_BREADTH_STRENGTH_BONUS). Raises t1 ~+0.022 "
                         "over +0..+3; its effect on blunder rate is not "
                         "measurable at the sample sizes tested")
parser.add_argument("--debug", help="Debug/dry-run mode: only test new game detection with visualisations",
                        action="store_true")
parser.add_argument("--debug-interval", type=float, default=2.0,
                    help="Interval between detection attempts in debug mode (seconds)")
parser.add_argument("--offline", help="Use offline screenshots instead of live capture (for testing without a game)",
                        action="store_true")
parser.add_argument("--offline-dir", type=str, default="auto_calibration/offline_screenshots",
                    help="Directory containing offline screenshots (default: auto_calibration/offline_screenshots)")
parser.add_argument("--log-level", type=str, default="PERF",
                    choices=["DEBUG", "PERF", "INFO", "WARN", "ERROR"],
                    help="Minimum log level (default: PERF, so live sessions record "
                         "[PERF] timing data used to calibrate the simulator)")
parser.add_argument("--verbose", "-v", action="store_true",
                    help="Enable verbose console output")

# Calibration selection (for multi-setup machines)
calib_group = parser.add_mutually_exclusive_group()
calib_group.add_argument("--calibration-file", type=str,
                    help="Path to a calibration JSON file to use (overrides default chess_config.json)")
calib_group.add_argument("--calibration-profile", type=str,
                    help="Named calibration profile to use (auto_calibration/calibrations/<profile>.json)")
args = parser.parse_args()

if args.rule_berserk_gap < 0:
    parser.error("--rule-berserk-gap must be >= 0")
if not (0 < args.rule_berserk_opp_factor <= 100):
    parser.error("--rule-berserk-opp-factor must be in (0, 100]")
if args.rematch_probability is not None and not (0.0 <= args.rematch_probability <= 1.0):
    parser.error("--rematch-probability must be between 0 and 1")

# =============================================================================
# Initialise Unified Logging System
# =============================================================================

# Map string log level to enum
LOG_LEVEL_MAP = {
    "DEBUG": LogLevel.DEBUG,
    "PERF": LogLevel.PERF,
    "INFO": LogLevel.INFO,
    "WARN": LogLevel.WARN,
    "ERROR": LogLevel.ERROR,
}
log_level = LOG_LEVEL_MAP.get(args.log_level.upper(), LogLevel.INFO)

# Initialise the logging system
logger = init_logging(
    client_level=log_level,
    engine_level=log_level,
    console_output=args.verbose
)

# Register cleanup on exit
atexit.register(logger.close)

print(f"📝 Logging to: {logger.session_dir}")

# Snapshot true module defaults before CLI overrides patch them, so live GUI
# updates can revert a cleared field back to its constants.py default.
from common.live_params import capture_defaults, start_stdin_listener
_LIVE_PARAM_DEFAULTS = capture_defaults()

# Set the values, using command line arguments if provided, otherwise use defaults from constants
DIFFICULTY = args.difficulty if args.difficulty is not None else constants.DIFFICULTY
QUICKNESS = args.quickness if args.quickness is not None else constants.QUICKNESS
MOUSE_QUICKNESS = args.mouse_quickness if args.mouse_quickness is not None else constants.MOUSE_QUICKNESS

# Update the constants module with the final values so other modules can access them
constants.DIFFICULTY = DIFFICULTY
constants.QUICKNESS = QUICKNESS
constants.MOUSE_QUICKNESS = MOUSE_QUICKNESS

# Strength/behaviour levers added 2026-07-28. These are read into module
# globals at import time by engine.py, so they must be patched here -- before
# the `from clients.mp_original import ...` below, which is what pulls engine
# in. Same ordering the DIFFICULTY/QUICKNESS patch above relies on.
if args.opening_book_fast_path is not None:
    constants.OPENING_BOOK_FAST_PATH = args.opening_book_fast_path
if args.reeval_order is not None:
    import common.search_constants as _search_constants
    _search_constants.REEVAL_ORDER = args.reeval_order
if args.midgame_breadth_bonus is not None:
    import common.search_constants as _search_constants
    _search_constants.MIDGAME_BREADTH_STRENGTH_BONUS = args.midgame_breadth_bonus
if args.prob_model is not None:
    constants.PROB_MODEL = args.prob_model
    # The env var would otherwise shadow the explicit CLI flag in Engine.
    os.environ.pop("HCP_PROB_MODEL", None)
if args.human_search_mode is not None:
    import common.search_constants as _search_constants
    _search_constants.HUMAN_SEARCH_MODE = args.human_search_mode
    os.environ.pop("HCP_HUMAN_SEARCH_MODE", None)

# Configure which calibration file should be used BEFORE importing gameplay modules.
# This is picked up by auto_calibration.config.get_config() and thus by chessimage/image_scrape_utils.
if getattr(args, "calibration_file", None):
    os.environ["HCP_CALIBRATION_FILE"] = args.calibration_file
    os.environ.pop("HCP_CALIBRATION_PROFILE", None)
elif getattr(args, "calibration_profile", None):
    os.environ["HCP_CALIBRATION_PROFILE"] = args.calibration_profile
    os.environ.pop("HCP_CALIBRATION_FILE", None)

# Now import mp_original after constants are set
from clients.mp_original import (
    run_game,
    await_new_game,
    set_game,
    new_game,
    maybe_rematch,
    back_to_lobby,
    berserk,
    maybe_rule_berserk,
    join_tournament,
    withdraw_tournament,
    is_tournament_finished,
    is_search_in_progress,
    cancel_active_seek,
    ensure_browser_on_site,
)


def _cleanup_engines():
    """Close Stockfish engines so their non-daemon threads don't block interpreter exit."""
    try:
        import clients.mp_original as _mp_original
        eng = getattr(_mp_original, "ENGINE", None)
        if eng is not None:
            eng.close_engines()
    except Exception:
        pass


atexit.register(_cleanup_engines)

# Debug mode imports (only loaded when needed)
def run_debug_mode(interval=2.0, offline=False, offline_dir="auto_calibration/offline_screenshots"):
    """
    Debug/dry-run mode for testing new game detection.
    
    Continuously attempts to detect a new game, saving debug visualisations
    and logging detailed information about the detection process.
    
    Args:
        interval: Time between detection attempts (seconds)
        offline: If True, use offline screenshots instead of live capture
        offline_dir: Directory containing offline screenshots
    """
    import cv2
    import numpy as np
    from datetime import datetime
    from pathlib import Path
    
    from chessimage.image_scrape_utils import (
        capture_bottom_clock, capture_top_clock, capture_board,
        read_clock, get_clock_info, get_coordinates, get_board_info,
        remove_background_colours, TEMPLATES, multitemplate_match_f
    )
    
    # Create debug output directory
    debug_dir = Path("debug_detection_output")
    debug_dir.mkdir(exist_ok=True)
    
    # Create log file
    log_file = debug_dir / f"debug_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    
    def log(message, also_print=True):
        """Log message to file and optionally print."""
        timestamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        formatted = f"[{timestamp}] {message}"
        if also_print:
            print(formatted)
        with open(log_file, 'a') as f:
            f.write(formatted + '\n')
    
    def save_debug_image(img, name, subdir=None):
        """Save debug image with timestamp."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        if subdir:
            save_dir = debug_dir / subdir
            save_dir.mkdir(exist_ok=True)
        else:
            save_dir = debug_dir
        filepath = save_dir / f"{name}_{timestamp}.png"
        cv2.imwrite(str(filepath), img)
        return filepath
    
    def analyse_clock_image(clock_img, state_name):
        """Analyse a clock image and return detailed info."""
        result = {
            'state': state_name,
            'shape': clock_img.shape if clock_img is not None else None,
            'clock_value': None,
            'digit_scores': [],
            'success': False
        }
        
        if clock_img is None:
            result['error'] = "Image is None"
            return result
        
        # Process image for OCR
        if clock_img.ndim == 3:
            processed = remove_background_colours(clock_img, thresh=1.6).astype(np.uint8)
        else:
            processed = clock_img.copy()
        
        result['processed_shape'] = processed.shape
        
        if processed.size == 0 or processed.ndim != 2:
            result['error'] = "Processed image invalid"
            return result
        
        img_height, img_width = processed.shape
        result['width'] = img_width
        result['height'] = img_height

        # Use the production clock reader (handles both Lichess 4-digit and
        # chess.com 3-digit clocks, plus active-clock grey-chip backgrounds).
        prod_val = read_clock(clock_img)
        if prod_val is not None:
            result['clock_value'] = prod_val
            result['success'] = True
            return result
        
        # Get template dimensions
        template_h, template_w = TEMPLATES.shape[1:3]
        
        # Try to get digit positions from config
        try:
            from auto_calibration.config import get_config
            config = get_config()
            digit_pos = config.get_digit_positions()
        except Exception:
            digit_pos = None
        
        if digit_pos and 'd2_start' in digit_pos:
            # Use calibrated positions (as fractions of width); d1 is optional
            # on 3-digit chess.com bullet/blitz clocks.
            d1_start = int(digit_pos['d1_start'] * img_width) if 'd1_start' in digit_pos else 0
            d1_end = int(digit_pos['d1_end'] * img_width) if 'd1_end' in digit_pos else 0
            d2_start = int(digit_pos['d2_start'] * img_width)
            d2_end = int(digit_pos['d2_end'] * img_width)
            d3_start = int(digit_pos['d3_start'] * img_width)
            d3_end = int(digit_pos['d3_end'] * img_width)
            d4_start = int(digit_pos['d4_start'] * img_width)
            d4_end = int(digit_pos['d4_end'] * img_width)
        else:
            # Fallback to scaled positions
            ORIGINAL_WIDTH = 147.0
            scale = img_width / ORIGINAL_WIDTH
            d1_start, d1_end = 0, int(30 * scale)
            d2_start, d2_end = int(34 * scale), int(64 * scale)
            d3_start, d3_end = int(83 * scale), int(113 * scale)
            d4_start, d4_end = int(117 * scale), min(int(147 * scale), img_width)
        
        # Extract digit regions
        d1 = processed[:, d1_start:d1_end]
        d2 = processed[:, d2_start:d2_end]
        d3 = processed[:, d3_start:d3_end]
        d4 = processed[:, d4_start:d4_end]
        
        digits = [d1, d2, d3, d4]
        digit_positions = [(d1_start, d1_end), (d2_start, d2_end), (d3_start, d3_end), (d4_start, d4_end)]
        
        result['digit_positions'] = digit_positions
        
        # Resize and match each digit
        digit_values = []
        for i, (d, pos) in enumerate(zip(digits, digit_positions)):
            if d.size == 0:
                result['digit_scores'].append({'digit': i+1, 'error': 'Empty region'})
                digit_values.append(None)
                continue
            
            try:
                d_resized = cv2.resize(d, (template_w, template_h), interpolation=cv2.INTER_AREA)
                
                # Get matching scores for all templates
                T = TEMPLATES.astype(float)
                I = d_resized.astype(float)
                w, h = d_resized.shape
                T_primes = T - np.expand_dims(1/(w*h)*T.sum(axis=(1,2)), (-1,-2))
                I_prime = I - np.expand_dims(1/(w*h)*I.sum(), (-1))
                T_denom = (T_primes**2).sum(axis=(1,2))
                I_denom = (I_prime**2).sum()
                denoms = np.sqrt(T_denom*I_denom) + 10**(-10)
                nums = (T_primes*np.expand_dims(I_prime,0)).sum(axis=(1,2))
                scores = nums/denoms
                
                best_match = int(scores.argmax())
                best_score = float(scores.max())
                
                result['digit_scores'].append({
                    'digit': i+1,
                    'position': pos,
                    'best_match': best_match,
                    'best_score': round(best_score, 3),
                    'all_scores': [round(s, 3) for s in scores.tolist()]
                })
                
                if best_score >= 0.5:
                    digit_values.append(best_match)
                else:
                    digit_values.append(None)
                    
            except Exception as e:
                result['digit_scores'].append({'digit': i+1, 'error': str(e)})
                digit_values.append(None)
        
        # Calculate clock value if all digits matched
        if all(d is not None for d in digit_values):
            result['clock_value'] = digit_values[0] * 600 + digit_values[1] * 60 + digit_values[2] * 10 + digit_values[3]
            result['success'] = True
            result['digits'] = digit_values
        else:
            result['digits'] = digit_values
        
        return result
    
    def extract_clock_from_screenshot(screenshot, clock_type, state):
        """Extract clock region from a full screenshot using calibrated coordinates."""
        try:
            x, y, w, h = get_clock_info(clock_type, state)
            # Extract region from screenshot
            clock_img = screenshot[y:y+h, x:x+w].copy()
            if clock_img.ndim == 3 and clock_img.shape[2] == 4:
                clock_img = clock_img[:, :, :3]  # Remove alpha channel if present
            return clock_img
        except Exception as e:
            return None
    
    def extract_board_from_screenshot(screenshot):
        """Extract board region from a full screenshot using calibrated coordinates."""
        try:
            board_x, board_y, step = get_board_info()
            board_size = step * 8
            board_img = screenshot[board_y:board_y+board_size, board_x:board_x+board_size].copy()
            if board_img.ndim == 3 and board_img.shape[2] == 4:
                board_img = board_img[:, :, :3]
            return board_img
        except Exception as e:
            return None
    
    def analyse_board_image(board_img, bottom='w'):
        """
        Analyse a board image and return detailed FEN detection info.
        
        Args:
            board_img: BGR board image
            bottom: 'w' if white is at bottom, 'b' if black is at bottom
            
        Returns:
            Dictionary with detection results
        """
        from chessimage.image_scrape_utils import (
            get_fen_from_image, PIECE_TEMPLATES, STEP, PIECE_STEP,
            remove_background_colours, multitemplate_multimatch
        )
        import chess
        
        result = {
            'success': False,
            'fen': None,
            'piece_count': 0,
            'shape': board_img.shape if board_img is not None else None,
            'step': STEP,
            'piece_step': PIECE_STEP,
            'square_details': [],
            'error': None
        }
        
        if board_img is None:
            result['error'] = "Board image is None"
            return result
        
        try:
            # Get FEN
            fen = get_fen_from_image(board_img, bottom=bottom)
            result['fen'] = fen
            
            # Parse FEN to count pieces
            board = chess.Board(fen)
            result['piece_count'] = len(board.piece_map())
            result['board_valid'] = board.is_valid()
            
            # Get detailed square-by-square analysis
            if board_img.ndim == 3:
                processed = remove_background_colours(board_img).astype(np.uint8)
            else:
                processed = board_img.copy()
            
            # Extract all 64 squares
            images = [processed[x*STEP:x*STEP+PIECE_STEP, y*STEP:y*STEP+PIECE_STEP] 
                     for x in range(8) for y in range(8)]
            images = np.stack(images, axis=0)
            
            # Run template matching
            valid_squares, argmaxes = multitemplate_multimatch(images, PIECE_TEMPLATES)
            
            piece_chars = 'RNBKQPrnbkqp'
            
            # Analyse each square
            for sq in range(64):
                row, col = sq // 8, sq % 8
                file_letter = chr(ord('a') + col)
                rank_number = 8 - row
                square_name = f"{file_letter}{rank_number}"
                
                # Calculate match scores for this square
                sq_img = images[sq]
                T = PIECE_TEMPLATES.astype(float)
                I = sq_img.astype(float)
                w, h = sq_img.shape
                T_primes = T - np.expand_dims(1/(w*h)*T.sum(axis=(1,2)), (-1,-2))
                I_prime = I - 1/(w*h)*I.sum()
                T_denom = (T_primes**2).sum(axis=(1,2))
                I_denom = (I_prime**2).sum()
                denoms = np.sqrt(T_denom * I_denom) + 1e-10
                nums = (T_primes * np.expand_dims(I_prime, 0)).sum(axis=(1,2))
                scores = nums / denoms
                
                best_idx = int(scores.argmax())
                best_score = float(scores.max())
                
                is_valid = sq in valid_squares
                detected_piece = piece_chars[argmaxes[sq]] if is_valid else None
                
                result['square_details'].append({
                    'square': square_name,
                    'row': row,
                    'col': col,
                    'detected_piece': detected_piece,
                    'best_match': piece_chars[best_idx],
                    'best_score': round(best_score, 3),
                    'is_valid': is_valid
                })
            
            result['success'] = True
            result['detected_pieces'] = sum(1 for s in result['square_details'] if s['is_valid'])
            
        except Exception as e:
            result['error'] = str(e)
            import traceback
            result['traceback'] = traceback.format_exc()
        
        return result
    
    def create_board_debug_image(board_img, analysis):
        """
        Create a debug image showing detected pieces on the board.
        
        Overlays detection results on the board image.
        """
        if board_img is None:
            return None
        
        debug_img = board_img.copy()
        step = analysis.get('step', 207)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = step / 100  # Scale font based on square size
        thickness = max(1, int(step / 50))
        
        for sq_info in analysis.get('square_details', []):
            row, col = sq_info['row'], sq_info['col']
            x = col * step
            y = row * step
            
            piece = sq_info.get('detected_piece')
            score = sq_info.get('best_score', 0)
            
            if piece:
                # Draw piece letter
                color = (0, 255, 0) if score > 0.7 else (0, 255, 255)  # Green if high confidence, yellow otherwise
                text = piece
                text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
                text_x = x + (step - text_size[0]) // 2
                text_y = y + (step + text_size[1]) // 2
                cv2.putText(debug_img, text, (text_x, text_y), font, font_scale, color, thickness)
            
            # Draw score in corner
            score_text = f"{score:.2f}"
            cv2.putText(debug_img, score_text, (x + 2, y + int(step * 0.15)), 
                       font, font_scale * 0.4, (255, 255, 255), 1)
        
        return debug_img
    
    def save_problematic_squares(board_img, analysis, output_dir):
        """
        Save individual square images for squares with low confidence or misdetections.
        
        Helps diagnose template matching issues.
        """
        from chessimage.image_scrape_utils import STEP, PIECE_STEP, remove_background_colours, PIECE_TEMPLATES
        
        if board_img is None or not analysis.get('success'):
            return
        
        # Process board to get grayscale squares
        if board_img.ndim == 3:
            processed = remove_background_colours(board_img).astype(np.uint8)
        else:
            processed = board_img.copy()
        
        squares_dir = Path(output_dir) / "squares"
        squares_dir.mkdir(parents=True, exist_ok=True)
        
        problem_count = 0
        for sq_info in analysis.get('square_details', []):
            row, col = sq_info['row'], sq_info['col']
            score = sq_info.get('best_score', 0)
            is_valid = sq_info.get('is_valid', False)
            detected = sq_info.get('detected_piece')
            square_name = sq_info.get('square', f'{row}_{col}')
            
            # Save if: low confidence, unexpected detection, or potential misdetection
            should_save = (is_valid and score < 0.6) or (not is_valid and score > 0.4)
            
            if should_save and problem_count < 20:  # Limit to avoid too many files
                # Extract square
                sq_img = processed[row*STEP:row*STEP+PIECE_STEP, col*STEP:col*STEP+PIECE_STEP]
                sq_rgb = board_img[row*STEP:row*STEP+PIECE_STEP, col*STEP:col*STEP+PIECE_STEP]
                
                # Save both processed and RGB versions
                status = 'detected' if is_valid else 'empty'
                piece_str = detected if detected else 'none'
                filename = f"{square_name}_{status}_{piece_str}_{score:.2f}"
                
                cv2.imwrite(str(squares_dir / f"{filename}_processed.png"), sq_img)
                cv2.imwrite(str(squares_dir / f"{filename}_rgb.png"), sq_rgb)
                problem_count += 1
        
        if problem_count > 0:
            log(f"    Saved {problem_count} problematic square images to {squares_dir}")
        
        # Also save the piece templates for comparison
        templates_dir = squares_dir / "templates"
        templates_dir.mkdir(exist_ok=True)
        piece_chars = 'RNBKQPrnbkqp'
        for i, char in enumerate(piece_chars):
            cv2.imwrite(str(templates_dir / f"template_{char}.png"), PIECE_TEMPLATES[i])
    
    # Load offline screenshots if in offline mode
    offline_screenshots = {}
    if offline:
        offline_path = Path(offline_dir)
        if not offline_path.exists():
            print(f"ERROR: Offline directory not found: {offline_path.absolute()}")
            return
        
        # Map screenshot filenames to states
        state_mapping = {
            'start1.png': 'start1',
            'start2.png': 'start2',
            'play.png': 'play',
            'end1.png': 'end1',
            'end2.png': 'end2',
            'draw_stalemate.png': 'draw'
        }
        
        for filename, state in state_mapping.items():
            filepath = offline_path / filename
            if filepath.exists():
                img = cv2.imread(str(filepath))
                if img is not None:
                    offline_screenshots[state] = img
                    print(f"✓ Loaded offline screenshot: {filename} ({img.shape})")
                else:
                    print(f"✗ Failed to load: {filename}")
            else:
                print(f"- Not found: {filename}")
        
        if not offline_screenshots:
            print("ERROR: No offline screenshots loaded!")
            return
    
    mode_str = "OFFLINE" if offline else "LIVE"
    print("\n" + "=" * 70)
    print(f"DEBUG MODE ({mode_str}) - New Game Detection Testing")
    print("=" * 70)
    print(f"Debug output directory: {debug_dir.absolute()}")
    print(f"Log file: {log_file}")
    if offline:
        print(f"Offline screenshots: {len(offline_screenshots)} loaded")
    else:
        print(f"Detection interval: {interval} seconds")
        print("Press Ctrl+C to stop")
    print("=" * 70 + "\n")
    
    # Log calibration info
    log("=== CALIBRATION INFO ===")
    try:
        coords = get_coordinates()
        log(f"Coordinates loaded successfully")
        
        # Board info
        board_x, board_y, step = get_board_info()
        log(f"Board: ({board_x}, {board_y}) step={step}")
        
        # Clock info for each state
        for clock_type in ['bottom_clock', 'top_clock']:
            log(f"\n{clock_type.upper()}:")
            for state in ['play', 'start1', 'start2', 'end1', 'end2']:
                try:
                    x, y, w, h = get_clock_info(clock_type, state)
                    log(f"  {state:8s}: ({x:4d}, {y:4d}) size={w:3d}x{h:2d}")
                except Exception as e:
                    log(f"  {state:8s}: ERROR - {e}")
    except Exception as e:
        log(f"ERROR loading coordinates: {e}")
    
    if offline:
        log("\n=== OFFLINE DETECTION TEST ===\n")
        
        # Test each loaded screenshot
        for screenshot_state, screenshot in offline_screenshots.items():
            log(f"\n{'='*50}")
            log(f"Testing screenshot: {screenshot_state}.png")
            log(f"Screenshot shape: {screenshot.shape}")
            log(f"{'='*50}")
            
            # Create subdirectory for this screenshot
            attempt_dir = f"offline_{screenshot_state}"
            
            # Extract and analyse board
            board_img = None
            try:
                board_img = extract_board_from_screenshot(screenshot)
                if board_img is not None:
                    save_debug_image(board_img, "board", attempt_dir)
                    log(f"Board extracted: shape={board_img.shape}")
                    
                    # Analyse board for both orientations
                    for bottom in ['w', 'b']:
                        analysis = analyse_board_image(board_img, bottom=bottom)
                        
                        if analysis['success']:
                            log(f"  Board (bottom={bottom}): FEN={analysis['fen']}")
                            log(f"    Pieces detected: {analysis['detected_pieces']}/32, Valid board: {analysis.get('board_valid', False)}")
                            
                            # Create and save debug overlay image
                            debug_overlay = create_board_debug_image(board_img, analysis)
                            if debug_overlay is not None:
                                save_debug_image(debug_overlay, f"board_debug_{bottom}", attempt_dir)
                            
                            # Save problematic squares for detailed analysis
                            save_problematic_squares(board_img, analysis, debug_dir / attempt_dir)

                            # Log any squares with low confidence
                            low_conf_squares = [s for s in analysis['square_details'] 
                                              if s['is_valid'] and s['best_score'] < 0.6]
                            if low_conf_squares:
                                log(f"    Low confidence pieces:")
                                for sq in low_conf_squares[:5]:  # Show first 5
                                    log(f"      {sq['square']}: {sq['detected_piece']} (score={sq['best_score']})")
                            
                            # Check for common issues
                            empty_board = analysis['fen'].split()[0] == '8/8/8/8/8/8/8/8'
                            if empty_board:
                                log(f"    ⚠️  WARNING: Empty board detected! Check piece templates.")
                        else:
                            log(f"  Board (bottom={bottom}): FAILED - {analysis.get('error', 'Unknown error')}")
                else:
                    log(f"ERROR: Failed to extract board")
            except Exception as e:
                log(f"ERROR extracting/analysing board: {e}")
                import traceback
                log(f"  {traceback.format_exc()}")
            
            # Test clock extraction for different states
            # For start1.png, we test 'start1' state; for start2.png, test 'start2' state, etc.
            clock_states_to_test = ['start1', 'start2', 'play', 'end1', 'end2']
            detection_results = {}
            
            for clock_state in clock_states_to_test:
                try:
                    # Extract clock region from screenshot
                    clock_img = extract_clock_from_screenshot(screenshot, 'bottom_clock', clock_state)
                    
                    if clock_img is None or clock_img.size == 0:
                        log(f"  ✗ {clock_state:8s}: Failed to extract region")
                        detection_results[clock_state] = {'error': 'Failed to extract'}
                        continue
                    
                    # Save original extracted image
                    save_debug_image(clock_img, f"clock_bottom_{clock_state}", attempt_dir)
                    
                    # Analyse the clock image
                    analysis = analyse_clock_image(clock_img, clock_state)
                    detection_results[clock_state] = analysis
                    
                    # Save processed image
                    if clock_img is not None and clock_img.ndim == 3:
                        processed = remove_background_colours(clock_img, thresh=1.6).astype(np.uint8)
                        save_debug_image(processed, f"clock_bottom_{clock_state}_processed", attempt_dir)
                    
                    # Log results
                    if analysis['success']:
                        log(f"  ✓ {clock_state:8s}: READ SUCCESS - {analysis['clock_value']}s (digits: {analysis.get('digits', [])})")
                    else:
                        log(f"  ✗ {clock_state:8s}: FAILED - shape={analysis.get('shape')}, width={analysis.get('width', 'N/A')}")
                        # Log digit details for failed attempts
                        for d_info in analysis.get('digit_scores', []):
                            if 'error' in d_info:
                                log(f"      Digit {d_info['digit']}: {d_info['error']}")
                            else:
                                log(f"      Digit {d_info['digit']}: best={d_info['best_match']} score={d_info['best_score']:.3f}")
                    
                except Exception as e:
                    log(f"  ✗ {clock_state:8s}: EXCEPTION - {e}")
                    import traceback
                    log(f"      {traceback.format_exc()}")
                    detection_results[clock_state] = {'error': str(e)}
            
            # Summary for this screenshot
            log(f"\n--- Summary for {screenshot_state}.png ---")
            successful_states = [s for s, r in detection_results.items() if r.get('success')]
            if successful_states:
                log(f"✓ Successfully read states: {successful_states}")
                # Check if this is a "start" screenshot and if start detection worked
                if screenshot_state in ['start1', 'start2']:
                    if screenshot_state in successful_states:
                        log(f"🎮 WOULD DETECT NEW GAME from {screenshot_state}.png!")
                        # Play sound
                        try:
                            sound_file = "assets/audio/new_game_found.mp3"
                            play_sound(sound_file)
                        except:
                            pass
                    else:
                        log(f"⚠️  This is a {screenshot_state} screenshot but {screenshot_state} state was NOT successfully read!")
            else:
                log(f"✗ No states successfully read - detection would FAIL")
        
        log(f"\n\n{'='*70}")
        log(f"=== OFFLINE TEST COMPLETE ===")
        log(f"{'='*70}")
        log(f"Debug images saved to: {debug_dir.absolute()}")
        log(f"Check the extracted clock images to diagnose issues.")
        
    else:
        # Live mode - continuous detection
        log("\n=== STARTING DETECTION LOOP ===\n")
        
        detection_count = 0
        success_count = 0
        
        try:
            while True:
                detection_count += 1
                log(f"\n--- Detection Attempt #{detection_count} ---")
                
                # Create subdirectory for this attempt
                attempt_dir = f"attempt_{detection_count:04d}"
                
                # Capture and analyse board
                board_img = None
                try:
                    board_img = capture_board()
                    if board_img is not None:
                        save_debug_image(board_img, "board", attempt_dir)
                        log(f"Board captured: shape={board_img.shape}")
                        
                        # Analyse board (assume white at bottom by default)
                        analysis = analyse_board_image(board_img, bottom='w')
                        
                        if analysis['success']:
                            log(f"  FEN: {analysis['fen']}")
                            log(f"  Pieces: {analysis['detected_pieces']}/32, Valid: {analysis.get('board_valid', False)}")
                            
                            # Create debug overlay
                            debug_overlay = create_board_debug_image(board_img, analysis)
                            if debug_overlay is not None:
                                save_debug_image(debug_overlay, "board_debug", attempt_dir)
                            
                            # Save problematic squares for detailed analysis
                            save_problematic_squares(board_img, analysis, debug_dir / attempt_dir)

                            # Check for empty board
                            if analysis['fen'].split()[0] == '8/8/8/8/8/8/8/8':
                                log(f"  ⚠️  WARNING: Empty board detected!")
                        else:
                            log(f"  Board analysis FAILED: {analysis.get('error', 'Unknown')}")
                except Exception as e:
                    log(f"ERROR capturing/analysing board: {e}")
                
                # Test each clock state
                clock_states = ['start1', 'start2', 'play', 'end1', 'end2']
                detection_results = {}
                
                for state in clock_states:
                    try:
                        # Capture clock image
                        clock_img = capture_bottom_clock(state=state)
                        
                        # Save original image
                        save_debug_image(clock_img, f"clock_bottom_{state}", attempt_dir)
                        
                        # Analyse the clock image
                        analysis = analyse_clock_image(clock_img, state)
                        detection_results[state] = analysis
                        
                        # Save processed image
                        if clock_img is not None and clock_img.ndim == 3:
                            processed = remove_background_colours(clock_img, thresh=1.6).astype(np.uint8)
                            save_debug_image(processed, f"clock_bottom_{state}_processed", attempt_dir)
                        
                        # Log results
                        if analysis['success']:
                            log(f"  ✓ {state:8s}: READ SUCCESS - {analysis['clock_value']}s (digits: {analysis.get('digits', [])})")
                        else:
                            log(f"  ✗ {state:8s}: FAILED - shape={analysis.get('shape')}, width={analysis.get('width', 'N/A')}")
                            # Log digit details for failed attempts
                            for d_info in analysis.get('digit_scores', []):
                                if 'error' in d_info:
                                    log(f"      Digit {d_info['digit']}: {d_info['error']}")
                                else:
                                    log(f"      Digit {d_info['digit']}: best={d_info['best_match']} score={d_info['best_score']:.3f}")
                        
                    except Exception as e:
                        log(f"  ✗ {state:8s}: EXCEPTION - {e}")
                        detection_results[state] = {'error': str(e)}
                
                # Check if new game was detected using the active site's detector
                # (handles both Lichess start1/start2 clocks and chess.com's
                # single play clock + game-controls / modal discriminators).
                import clients.mp_original as _mp_dbg
                site_res = _mp_dbg.SITE.detect_new_game(expected_time=args.time if args.time > 0 else None)
                game_detected = site_res is not None
                detected_time = site_res
                
                if game_detected:
                    success_count += 1
                    log(f"\n🎮 NEW GAME DETECTED! Time: {detected_time} seconds")
                    log(f"   Detection rate: {success_count}/{detection_count} ({100*success_count/detection_count:.1f}%)")
                    
                    # Play sound
                    try:
                        sound_file = "assets/audio/new_game_found.mp3"
                        play_sound(sound_file)
                    except:
                        pass
                else:
                    log(f"\n⏳ No new game detected. ({success_count}/{detection_count} successful)")
                
                # Wait before next attempt
                time.sleep(interval)
                
        except KeyboardInterrupt:
            log(f"\n\n=== DEBUG MODE STOPPED ===")
            log(f"Total attempts: {detection_count}")
            log(f"Successful detections: {success_count}")
            log(f"Success rate: {100*success_count/detection_count:.1f}%" if detection_count > 0 else "N/A")
            log(f"Debug images saved to: {debug_dir.absolute()}")
            print("\nDebug mode stopped.")

def verify_and_patch_constants():
    """Verify that other modules can see the overridden constants and patch them if needed"""
    import clients.mp_original as mp_original
    
    # Patch the constants in mp_original module
    mp_original.DIFFICULTY = DIFFICULTY
    mp_original.QUICKNESS = QUICKNESS  
    mp_original.MOUSE_QUICKNESS = MOUSE_QUICKNESS
    
    # Re-initialize the engine when a lever needs to reach the constructor.
    # Only quickness is forwarded when the user actually set it: Engine's
    # precedence is explicit argument > target_rating > module constant, so
    # always passing it would silently defeat --target-rating.
    if args.difficulty is not None or args.target_rating is not None:
        from engine import Engine
        old_engine = getattr(mp_original, "ENGINE", None)
        if old_engine is not None:
            old_engine.close_engines()
        mp_original.ENGINE = Engine(
            playing_level=DIFFICULTY,
            quickness=(args.quickness if args.quickness is not None else None),
            target_rating=args.target_rating)
        print(f"Re-initialized engine with difficulty: {DIFFICULTY}"
              + (f", target rating: {mp_original.ENGINE.effective_rating}"
                 f" (pace only)" if args.target_rating is not None else ""))
    
    print("\n--- Constants Verification ---")
    print(f"main.py - DIFFICULTY: {DIFFICULTY}, QUICKNESS: {QUICKNESS}, MOUSE_QUICKNESS: {MOUSE_QUICKNESS}")
    print(f"constants module - DIFFICULTY: {constants.DIFFICULTY}, QUICKNESS: {constants.QUICKNESS}, MOUSE_QUICKNESS: {constants.MOUSE_QUICKNESS}")
    print(f"mp_original module - DIFFICULTY: {mp_original.DIFFICULTY}, QUICKNESS: {mp_original.QUICKNESS}, MOUSE_QUICKNESS: {mp_original.MOUSE_QUICKNESS}")
    print(f"mp_original.ENGINE.playing_level: {mp_original.ENGINE.playing_level}")
    print("--- End Verification ---\n")

# Run verification and patching if any constants were overridden  
if (args.difficulty is not None or args.quickness is not None
        or args.mouse_quickness is not None or args.target_rating is not None):
    verify_and_patch_constants()

print("Engine Difficulty: {}, Quickness: {}, Mouse Quickness: {}".format(DIFFICULTY, QUICKNESS, MOUSE_QUICKNESS))

# Debug mode - only test detection, don't play
if args.debug or args.offline:
    run_debug_mode(
        interval=args.debug_interval,
        offline=args.offline,
        offline_dir=args.offline_dir
    )
    sys.exit()

# Get the logger for game start/end tracking
session_logger = get_logger()

# The calibration profile's site decides both behaviour and which site the
# browser must be on. Make the visible page follow the profile before any
# lobby/game detection runs (navigates via the address bar if needed).
if not args.offline:
    try:
        ensure_browser_on_site()
    except Exception as _site_exc:
        session_logger.client_warn(
            f"Could not verify/switch browser to the profile's site: {_site_exc}"
        )

# When launched from the Control Center GUI, listen for zero-latency live
# behaviour-param updates on stdin (blocking daemon thread, no move-loop overhead).
if os.environ.get("HCP_LIVE_CONTROL") == "1":
    import clients.mp_original as _mp_original_live
    start_stdin_listener(
        get_engine=lambda: _mp_original_live.ENGINE,
        mp_module=_mp_original_live,
        logger=session_logger,
        defaults=_LIVE_PARAM_DEFAULTS,
    )

def _crash_handler(exc_type, exc_value, exc_tb):
    """
    Save a fullscreen capture and the traceback when the program dies on an
    unhandled exception, so the screen state that caused it can be debugged
    offline like any other parsing error.
    """
    if exc_type not in (SystemExit, KeyboardInterrupt):
        try:
            import traceback
            from clients.mp_original import save_debug_screenshot
            tb = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            files = save_debug_screenshot("unhandled_crash", extra_info={'traceback': tb})
            session_logger.client_error(f"Unhandled crash, debug files: {files}")
        except Exception:
            pass
    sys.__excepthook__(exc_type, exc_value, exc_tb)

sys.excepthook = _crash_handler

# How long to wait for a game to appear after seeking. This is matchmaking
# time, not page-load time: at 2300+ rating on chess.com a 3+0 pairing
# routinely takes 2-5+ minutes.
NEW_GAME_WAIT = 180

# Consecutive fruitless waits when NO search is visibly active on screen
# before giving up (so a broken/unresponsive lobby ends the run instead of
# clicking forever).
MAX_CONSECUTIVE_MISSES = 3

# Consecutive wait windows allowed while a matchmaking search IS visibly active
# on screen ("Still searching.." on chess.com): 5 x 180s = 15 minutes total.
MAX_ACTIVE_SEARCH_WAITS = 5


def setup_game_with_retries(starting_time, attempts=3):
    """
    Run set_game with retries. Right after a game is found the page can
    still be mid-transition, so a single failed setup does not mean there
    is no live game - and seeking a new game over a live one clicks the
    play button onto the running game.
    """
    for attempt in range(attempts):
        if set_game(starting_time):
            return True
        if attempt < attempts - 1:
            session_logger.client_warn(
                f"Game setup attempt {attempt+1}/{attempts} failed, retrying")
            time.sleep(1.0)
    return False

if args.arena == True:
    # in tournament mode
    from common.lichess_tournaments import seconds_until_local_hhmm
    from clients import mp_original as _mp_arena

    session_logger.client_info("Starting tournament arena mode")

    if args.join_at:
        try:
            wait_s = seconds_until_local_hhmm(args.join_at)
        except ValueError as _exc:
            session_logger.client_warn(f"Ignoring invalid --join-at value: {_exc}")
            wait_s = 0.0
        if wait_s > 0:
            session_logger.client_info(
                f"Waiting {int(wait_s)}s until {args.join_at} before joining arena..."
            )
            deadline = time.monotonic() + wait_s
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                time.sleep(min(15.0, rem))
                rem_after = deadline - time.monotonic()
                if rem_after > 10:
                    session_logger.client_info(
                        f"Arena join countdown: {int(rem_after)}s remaining until {args.join_at}"
                    )

    if args.auto_join:
        if _mp_arena.SITE.live_game_on_screen() is not None:
            session_logger.client_info("Auto-join skipped: live game already on screen")
        else:
            joined = False
            for _attempt in range(1, 4):
                target_note = f" ({args.arena_url or args.arena_name})" if (args.arena_url or args.arena_name) else ""
                session_logger.client_info(
                    f"Auto-join: finding/joining tournament{target_note} (attempt {_attempt}/3)..."
                )
                if join_tournament(
                    tournament_name=args.arena_name,
                    tournament_url=args.arena_url,
                ):
                    session_logger.client_info("Auto-join: clicked JOIN button")
                    joined = True
                    time.sleep(1.5)
                    break
                time.sleep(1.5)
            if not joined:
                session_logger.client_warn(
                    "Auto-join: JOIN button not found (already joined or not on tournament page?)"
                )

    game_num = 0
    max_arena_games = max(0, int(args.arena_max_games or 0))
    idle_cycles = 0
    while True:
        time.sleep(0.5)
        if is_tournament_finished():
            session_logger.client_info("Tournament finished — exiting arena mode.")
            break
        res = await_new_game(
            timeout=60,
            expected_time=args.time if args.time > 0 else None,
            stop_check=is_tournament_finished,
        )
        if res is not None:
            idle_cycles = 0
            session_logger.start_game({
                "Mode": "Arena",
                "Game": game_num + 1,
                "Initial Time": f"{res}s",
                "Berserk": args.berserk,
                "Rule-based Berserk": args.rule_berserk,
            })
            if setup_game_with_retries(res):
                game_num += 1
                if args.berserk:
                    # beserk mode
                    berserk()
                    time.sleep(0.5)
                elif args.rule_berserk:
                    maybe_rule_berserk(
                        rating_gap=args.rule_berserk_gap,
                        opp_factor_pct=args.rule_berserk_opp_factor,
                        arena=True,
                    )
                run_game(arena=True)
                session_logger.end_game()
                print("Finished tournament game.")
            else:
                session_logger.client_error("Tournament game setup failed")
                session_logger.end_game()

            # Go back to tournament lobby
            time.sleep(random.randint(1, 3))
            back_to_lobby()

            if max_arena_games > 0 and game_num >= max_arena_games:
                session_logger.client_info(
                    f"Reached arena max games ({game_num}/{max_arena_games}); pausing/withdrawing..."
                )
                time.sleep(2.0)
                withdraw_tournament()
                break
        else:
            idle_cycles += 1
            if is_tournament_finished():
                session_logger.client_info("Tournament finished — exiting arena mode.")
                break
            if idle_cycles >= 5:
                session_logger.client_info("No arena pairing after 5 minutes; continuing to wait...")
                idle_cycles = 0
else:
    # Map time/increment combination to a Lichess time control string.
    # Fractional glyphs matter: a 15s base clock is "¼+0" (UltraBullet), not "0+0".
    time_control_map = {
        (15, 0): "¼+0",
        (30, 0): "½+0",
        (60, 0): "1+0",
        (120, 1): "2+1",
        (180, 0): "3+0",
        (180, 2): "3+2",
        (300, 0): "5+0",
        (300, 3): "5+3",
        (600, 0): "10+0",
        (600, 5): "10+5",
        (900, 10): "15+10",
    }
    tc_key = (args.time, args.increment)
    if tc_key in time_control_map:
        tc_str = time_control_map[tc_key]
    else:
        from common.time_control import format_time_control
        tc_str = format_time_control(args.time, args.increment)
        print(f"Note: Using constructed time control string: {tc_str}")
    
    print(f"Time control: {tc_str}")
    session_logger.client_info(f"Starting casual mode: {args.games} games at {tc_str}")
    
    games = args.games
    games_played = 0
    consecutive_misses = 0
    active_search_waits = 0
    pending_rematch_res = None
    rematch_probability = (
        args.rematch_probability
        if args.rematch_probability is not None
        else constants.REMATCH_PROBABILITY
    )
    seek_wait = (
        max(10, int(args.seek_timeout))
        if args.seek_timeout is not None
        else NEW_GAME_WAIT
    )
    if args.auto_start:
        from clients import mp_original as _mp_auto
        if _mp_auto.SITE.live_game_on_screen() is None:
            session_logger.client_info(f"Auto-start enabled: seeking {tc_str} immediately")
            print(f"Auto-start enabled: seeking {tc_str} immediately...")
            new_game(tc_str)
        else:
            session_logger.client_info("Auto-start enabled, but a live game is already on screen; skipping initial seek")
            print("Live game already on screen; skipping initial seek.")
    try:
        while games_played < games:
            time.sleep(0.5)
            if pending_rematch_res is not None:
                res = pending_rematch_res
                pending_rematch_res = None
            else:
                res = await_new_game(timeout=seek_wait, expected_time=args.time)
            if res is None:
                if is_search_in_progress(tc_str):
                    # The seek landed and chess.com is genuinely queueing; don't
                    # count this as a missed lobby click.
                    consecutive_misses = 0
                    active_search_waits += 1
                    if active_search_waits >= MAX_ACTIVE_SEARCH_WAITS:
                        total_wait = active_search_waits * seek_wait
                        session_logger.client_error(
                            f"Active matchmaking search for {tc_str} found no game "
                            f"after {total_wait}s ({active_search_waits}x{seek_wait}s); "
                            "cancelling seek and giving up"
                        )
                        print(f"No pairing after {total_wait}s in queue; cancelling search and stopping.")
                        cancel_active_seek()
                        break
                    session_logger.client_info(
                        f"Matchmaking search for {tc_str} still active after "
                        f"{active_search_waits * seek_wait}s "
                        f"(queue window {active_search_waits}/{MAX_ACTIVE_SEARCH_WAITS}); "
                        "continuing to wait"
                    )
                    print(
                        f"Still searching for {tc_str} "
                        f"({active_search_waits}/{MAX_ACTIVE_SEARCH_WAITS} windows of {seek_wait}s)..."
                    )
                    continue

                # No active search visible: lobby click may have missed.
                consecutive_misses += 1
                if consecutive_misses >= MAX_CONSECUTIVE_MISSES:
                    session_logger.client_error(
                        f"No game appeared in {MAX_CONSECUTIVE_MISSES} attempts of "
                        f"{seek_wait}s, giving up")
                    print("No game appeared after several attempts, stopping.")
                    cancel_active_seek()
                    break
                session_logger.client_warn(
                    f"No game within {seek_wait}s (attempt {consecutive_misses}"
                    f"/{MAX_CONSECUTIVE_MISSES}), seeking again")
                print("No game appeared, trying to seek again.")
                new_game(tc_str)
                continue

            consecutive_misses = 0
            active_search_waits = 0
            session_logger.start_game({
                "Mode": "Casual",
                "Game": f"{games_played+1}/{games}",
                "Time Control": tc_str,
                "Initial Time": f"{res}s"
            })
            if setup_game_with_retries(res):
                run_game(arena=False)
                session_logger.end_game()
                games_played += 1
                print(f"Finished game {games_played}")
            else:
                session_logger.client_error("Game setup failed, skipping game")
                print("Game setup failed, skipping.")
                session_logger.end_game()
            if games_played < games:
                pending_rematch_res = maybe_rematch(
                    time_control=tc_str,
                    expected_time=args.time,
                    probability=rematch_probability,
                )
                if pending_rematch_res is None:
                    new_game(tc_str)
    except KeyboardInterrupt:
        session_logger.client_info("Interrupted by user; cancelling any active matchmaking search")
        cancel_active_seek()
        raise

# Final cleanup
session_logger.client_info("Session complete")
_cleanup_engines()
session_logger.close()
sys.exit()