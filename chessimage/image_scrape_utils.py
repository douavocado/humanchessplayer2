#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep 19 11:52:37 2024

@author: james
"""

import matplotlib.pyplot as plt
import cv2
import time
import numpy as np
import chess
import os
import pytesseract
import re
import sys
from datetime import datetime
from pathlib import Path

# Add auto_calibration to path
sys.path.append(str(Path(__file__).parent.parent))

# Imported after the path append so this module still works when it is loaded
# directly rather than as part of the package from the repo root.
from common.platform_compat import make_screen_capture

try:
    from auto_calibration.config import get_config
    chess_config = get_config()
    USE_CONFIG = True
    if not chess_config.is_using_fallback():
        profile_name = chess_config.get_profile_name()
        profile_str = f" (profile: {profile_name})" if profile_name else ""
        print(f"📍 Using auto-calibrated coordinates{profile_str}")
    else:
        print("⚠️  No calibration file found, using fallback coordinates")
except ImportError:
    USE_CONFIG = False
    chess_config = None
    print("⚠️  Auto-calibration not available, using hardcoded coordinates")

def remove_background_colours(img, thresh=1.04):
    """
    Remove coloured background, keeping only grayscale-ish pixels (chess pieces).
    Uses an exact OpenCV SIMD fast path for uint8 inputs at default thresholds.
    """
    if img is None or img.size == 0:
        return np.zeros((10, 10), dtype=np.uint8)
    if img.ndim == 2:
        return img

    bgr = img if img.shape[2] == 3 else img[:, :, :3]
    t = thresh - 1.0

    # Ratio checks blow up near zero (e.g. near-black chess.com pieces like
    # (31,33,34) have a 3-unit spread but a 6% ratio), so an absolute-spread
    # fallback (< 12) is OR'd in. For uint8 inputs with t * 255 <= 11 (which
    # includes the default thresh=1.04 where 0.04 * 255 = 10.2), every triple
    # passing the ratio tests already has max-min <= 10 < 12, making the ratio
    # test a strict subset of (abs_spread < 12) -- verified bit-exact across
    # all 256^3 uint8 BGR triples (~24x faster via OpenCV SIMD).
    if bgr.dtype == np.uint8 and t * 255.0 <= 11.0:
        b, g, r = cv2.split(bgr)
        spread = cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r))
        _, mask = cv2.threshold(spread, 11, 255, cv2.THRESH_BINARY_INV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.bitwise_and(gray, mask)

    # General fallback for wider thresholds (e.g. thresh=1.6) or float inputs
    img_f = bgr.astype(np.float32)
    b, g, r = img_f[:, :, 0], img_f[:, :, 1], img_f[:, :, 2]
    eps = 1e-10
    mask = (
        (np.abs(b / (g + eps) - 1.0) < t) &
        (np.abs(b / (r + eps) - 1.0) < t) &
        (np.abs(g / (r + eps) - 1.0) < t)
    )
    abs_spread = np.max(img_f, axis=-1) - np.min(img_f, axis=-1)
    mask = mask | (abs_spread < 12)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return (gray * mask).astype(np.uint8)

SCREEN_CAPTURE = make_screen_capture()

# Dynamic coordinate loading functions
def get_coordinates():
    """Get coordinates from config or fallback to hardcoded values."""
    if USE_CONFIG:
        return chess_config.get_coordinates()
    else:
        # Fallback hardcoded coordinates
        return {
            'board': {'x': 543, 'y': 179, 'width': 848, 'height': 848},
            'bottom_clock': {
                'play': {'x': 1420, 'y': 742, 'width': 147, 'height': 44},
                'start1': {'x': 1420, 'y': 756, 'width': 147, 'height': 44},
                'start2': {'x': 1420, 'y': 770, 'width': 147, 'height': 44},
                'end1': {'x': 1420, 'y': 811, 'width': 147, 'height': 44},
                'end2': {'x': 1420, 'y': 747, 'width': 147, 'height': 44},
                'end3': {'x': 1420, 'y': 776, 'width': 147, 'height': 44}
            },
            'top_clock': {
                'play': {'x': 1420, 'y': 424, 'width': 147, 'height': 44},
                'start1': {'x': 1420, 'y': 396, 'width': 147, 'height': 44},
                'start2': {'x': 1420, 'y': 410, 'width': 147, 'height': 44},
                'end1': {'x': 1420, 'y': 355, 'width': 147, 'height': 44},
                'end2': {'x': 1420, 'y': 420, 'width': 147, 'height': 44}
            },
            'notation': {'x': 1458, 'y': 591, 'width': 166, 'height': 104},
            'rating': {
                'opp_white': {'x': 1755, 'y': 458, 'width': 40, 'height': 24},
                'own_white': {'x': 1755, 'y': 706, 'width': 40, 'height': 24},
                'opp_black': {'x': 1755, 'y': 473, 'width': 40, 'height': 24},
                'own_black': {'x': 1755, 'y': 691, 'width': 40, 'height': 24}
            }
        }

def get_board_info():
    """Get board position and step size."""
    coords = get_coordinates()
    board = coords['board']
    step = board['width'] // 8  # Chess board is 8x8
    return board['x'], board['y'], step

def get_clock_info(clock_type, state="play"):
    """Get clock position info."""
    coords = get_coordinates()
    if clock_type not in coords:
        raise KeyError(f"Clock type '{clock_type}' not found in coordinates")
    if state not in coords[clock_type]:
        # Try fallback to 'play' state
        if 'play' in coords[clock_type]:
            state = 'play'
        else:
            raise KeyError(f"Clock state '{state}' not found for {clock_type}")
    clock = coords[clock_type][state]
    return clock['x'], clock['y'], clock['width'], clock['height']

# Load coordinates into legacy variable names for backward compatibility
try:
    coords = get_coordinates()
    
    # Board coordinates
    START_X, START_Y, STEP = get_board_info()
    PIECE_STEP = STEP
    
    # Clock coordinates (using 'play' state as default)
    BOTTOM_CLOCK_X, BOTTOM_CLOCK_Y, CLOCK_WIDTH, CLOCK_HEIGHT = get_clock_info('bottom_clock', 'play')
    TOP_CLOCK_X, TOP_CLOCK_Y, _, _ = get_clock_info('top_clock', 'play')
    
    # State-specific Y coordinates for backward compatibility
    _, BOTTOM_CLOCK_Y_START, _, _ = get_clock_info('bottom_clock', 'start1')
    _, BOTTOM_CLOCK_Y_START_2, _, _ = get_clock_info('bottom_clock', 'start2')
    _, BOTTOM_CLOCK_Y_END, _, _ = get_clock_info('bottom_clock', 'end1')
    _, BOTTOM_CLOCK_Y_END_2, _, _ = get_clock_info('bottom_clock', 'end2')
    _, BOTTOM_CLOCK_Y_END_3, _, _ = get_clock_info('bottom_clock', 'end3')
    
    _, TOP_CLOCK_Y_START, _, _ = get_clock_info('top_clock', 'start1')
    _, TOP_CLOCK_Y_START_2, _, _ = get_clock_info('top_clock', 'start2')
    _, TOP_CLOCK_Y_END, _, _ = get_clock_info('top_clock', 'end1')
    _, TOP_CLOCK_Y_END_2, _, _ = get_clock_info('top_clock', 'end2')
    
    # Notation coordinates
    notation = coords['notation']
    W_NOTATION_X, W_NOTATION_Y = notation['x'], notation['y']
    W_NOTATION_WIDTH, W_NOTATION_HEIGHT = notation['width'], notation['height']
    
    # Rating coordinates
    rating = coords['rating']
    RATING_X = rating['opp_white']['x']
    RATING_WIDTH = rating['opp_white']['width']
    RATING_HEIGHT = rating['opp_white']['height']
    OPP_RATING_Y_WHITE = rating['opp_white']['y']
    OWN_RATING_Y_WHITE = rating['own_white']['y']
    OPP_RATING_Y_BLACK = rating['opp_black']['y']
    OWN_RATING_Y_BLACK = rating['own_black']['y']
    
    # Result region coordinates (for game end detection)
    result_region = coords.get('result_region', {'x': 1480, 'y': 522, 'width': 50, 'height': 30})
    RESULT_REGION_X = result_region['x']
    RESULT_REGION_Y = result_region['y']
    RESULT_REGION_WIDTH = result_region['width']
    RESULT_REGION_HEIGHT = result_region['height']
    
except Exception as e:
    print(f"Warning: Error loading coordinates: {e}")
    print("Using fallback hardcoded coordinates")
    # Fallback values
    START_X, START_Y, STEP, PIECE_STEP = 543, 179, 106, 106
    BOTTOM_CLOCK_X, BOTTOM_CLOCK_Y = 1420, 742
    BOTTOM_CLOCK_Y_START, BOTTOM_CLOCK_Y_START_2 = 756, 770
    BOTTOM_CLOCK_Y_END, BOTTOM_CLOCK_Y_END_2, BOTTOM_CLOCK_Y_END_3 = 811, 747, 776
    TOP_CLOCK_X, TOP_CLOCK_Y = 1420, 424
    TOP_CLOCK_Y_START, TOP_CLOCK_Y_START_2 = 396, 410
    TOP_CLOCK_Y_END, TOP_CLOCK_Y_END_2 = 355, 420
    CLOCK_WIDTH, CLOCK_HEIGHT = 147, 44
    W_NOTATION_X, W_NOTATION_Y = 1458, 591
    W_NOTATION_WIDTH, W_NOTATION_HEIGHT = 166, 104
    RATING_X, RATING_WIDTH, RATING_HEIGHT = 1755, 40, 24
    OPP_RATING_Y_WHITE, OWN_RATING_Y_WHITE = 458, 706
    OPP_RATING_Y_BLACK, OWN_RATING_Y_BLACK = 473, 691
    RESULT_REGION_X, RESULT_REGION_Y = 1480, 522
    RESULT_REGION_WIDTH, RESULT_REGION_HEIGHT = 50, 30

# =============================================================================
# TEMPLATE LOADING - Profile-aware template loading
# =============================================================================

def _load_piece_template(piece_name: str, target_size: int) -> np.ndarray:
    """
    Load a piece template, preferring profile-specific templates over fallback.
    
    Args:
        piece_name: Filename like 'w_rook.png'
        target_size: Target size to resize to (PIECE_STEP)
    
    Returns:
        Grayscale template array with background removed
    """
    # Try profile-specific template first
    if USE_CONFIG and chess_config is not None:
        template_dir = chess_config.get_template_dir()
        profile_path = template_dir / "pieces" / piece_name
        if profile_path.exists():
            # Profile templates are already processed (grayscale with background removed
            # and 5% inset applied during extraction), so load as grayscale directly
            img = cv2.imread(str(profile_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                # Resize to target size if different
                if img.shape[0] != target_size or img.shape[1] != target_size:
                    img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)
                
                # Add small blur to match piece processing
                return cv2.GaussianBlur(img, (3, 3), 0)
    
    # Fall back to chessimage/ templates
    fallback_path = f'chessimage/{piece_name}'
    img = cv2.imread(fallback_path)
    if img is not None:
        img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        processed = remove_background_colours(img).astype(np.uint8)
        
        # Apply 5% inset to fallback as well for consistency
        h, w = processed.shape[:2]
        inset = 0.05
        iy1, iy2 = int(h * inset), h - int(h * inset)
        ix1, ix2 = int(w * inset), w - int(w * inset)
        processed = processed[iy1:iy2, ix1:ix2]
        
        res = cv2.resize(processed, (target_size, target_size), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(res, (3, 3), 0)
    
    # Last resort: return zeros
    print(f"WARNING: Could not load piece template: {piece_name}")
    return np.zeros((target_size, target_size), dtype=np.uint8)


def _load_digit_template(digit: int) -> np.ndarray:
    """
    Load a digit template and ensure it's white on black binary.

    Profile templates are stored white-on-black by the extractor and are
    taken as-is. They are deliberately NOT re-checked here: they are cropped
    tightly to the glyph, so polarity is not recoverable from the pixels. A
    bold digit ('0', '2', '8' in chess.com's clock font) covers more than
    half its own tile and so reads as "mostly bright" while already being
    correct, and a tight crop puts the glyph on its own corners too, so
    neither a mean-brightness nor a corner-background test can tell a
    correct bold template from an inverted one. Guessing here is actively
    harmful rather than a harmless safety net: inverting a correct template
    hands the matcher an exact photographic negative, which scores about
    -0.9 against the very digit it represents, making the right answer the
    worst-scoring candidate instead of the best. Polarity is therefore a
    contract of template extraction, enforced where the templates are
    written (auto_calibration/template_extractor.py), not re-derived here.

    The legacy chessimage/ fallback below still thresholds and orients its
    own images, which is safe because those are not tightly cropped.
    """
    # Try profile-specific template first
    if USE_CONFIG and chess_config is not None:
        template_dir = chess_config.get_template_dir()
        profile_path = template_dir / "digits" / f"{digit}.png"
        if profile_path.exists():
            # Profile templates are already processed - load as grayscale directly
            img = cv2.imread(str(profile_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return img
    
    # Fall back to chessimage/ templates (these need processing)
    fallback_path = f'chessimage/{digit}.png'
    img = cv2.imread(fallback_path)
    if img is not None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(thresh) > 127:
            thresh = 255 - thresh
        return thresh
    
    # Last resort: return zeros (44x30 is default digit size)
    return np.zeros((44, 30), dtype=np.uint8)


# Check if we have profile-specific templates
_using_profile_templates = False
if USE_CONFIG and chess_config is not None:
    if chess_config.has_calibrated_templates():
        template_dir = chess_config.get_template_dir()
        print(f"📋 Loading templates from: {template_dir}")
        _using_profile_templates = True
    else:
        print("📋 No profile templates found, using fallback chessimage/ templates")

# Load piece templates
w_rook = _load_piece_template('w_rook.png', PIECE_STEP)
w_knight = _load_piece_template('w_knight.png', PIECE_STEP)
w_bishop = _load_piece_template('w_bishop.png', PIECE_STEP)
w_king = _load_piece_template('w_king.png', PIECE_STEP)
w_queen = _load_piece_template('w_queen.png', PIECE_STEP)
w_pawn = _load_piece_template('w_pawn.png', PIECE_STEP)

b_rook = _load_piece_template('b_rook.png', PIECE_STEP)
b_knight = _load_piece_template('b_knight.png', PIECE_STEP)
b_bishop = _load_piece_template('b_bishop.png', PIECE_STEP)
b_king = _load_piece_template('b_king.png', PIECE_STEP)
b_queen = _load_piece_template('b_queen.png', PIECE_STEP)
b_pawn = _load_piece_template('b_pawn.png', PIECE_STEP)

ALL_PIECES = {'R': w_rook, 'N': w_knight, 'B': w_bishop, 'K': w_king, 'Q': w_queen, 'P': w_pawn,
              'r': b_rook, 'n': b_knight, 'b': b_bishop, 'k': b_king, 'q': b_queen, 'p': b_pawn,}
PIECE_TEMPLATES = np.stack([w_rook, w_knight, w_bishop, w_king, w_queen, w_pawn, b_rook, b_knight, b_bishop, b_king, b_queen, b_pawn], axis=0)

INDEX_MAPPER = {0: "R", 1: "N", 2: "B", 3: "K", 4: "Q", 5: "P",
              6: "r", 7: "n", 8: "b", 9: "k", 10: "q", 11: "p",}

# Load digit templates
zero = _load_digit_template(0)
one = _load_digit_template(1)
two = _load_digit_template(2)
three = _load_digit_template(3)
four = _load_digit_template(4)
five = _load_digit_template(5)
six = _load_digit_template(6)
seven = _load_digit_template(7)
eight = _load_digit_template(8)
nine = _load_digit_template(9)

ALL_NUMBERS = {1: one, 2: two, 3: three, 4: four, 5: five, 6: six,
              7: seven, 8: eight, 9: nine, 0: zero}

TEMPLATES = np.stack([zero, one, two, three, four, five, six, seven, eight, nine], axis=0)

def multitemplate_multimatch(imgs, templates):
    """
    Match multiple images against multiple templates using normalized cross-correlation
    with brightness-aware piece colour detection.
    
    Args:
        imgs: NxWxH array of images to match
        templates: MxWxH array of templates (order: w_rook, w_knight, w_bishop, w_king, w_queen, w_pawn,
                                                      b_rook, b_knight, b_bishop, b_king, b_queen, b_pawn)
    
    Returns:
        valid_squares: indices of squares with valid matches
        arg_maxes: best matching template index for each image
    """
    # Use float32 for significant speedup
    T = templates.astype(np.float32)  # M templates
    I = imgs.astype(np.float32)  # N images
    w, h = imgs.shape[-2:]
    n_pixels = w * h

    # Pre-compute mean-subtracted versions
    T_means = T.mean(axis=(1, 2), keepdims=True)  # Mx1x1
    I_means = I.mean(axis=(1, 2), keepdims=True)  # Nx1x1
    
    T_primes = np.expand_dims(T - T_means, 1)  # Mx1xWxH
    I_primes = np.expand_dims(I - I_means, 0)  # 1xNxWxH

    # Compute denominators
    T_denoms = (T_primes ** 2).sum(axis=(-1, -2))  # Mx1
    I_denoms = (I_primes ** 2).sum(axis=(-1, -2))  # 1xN
    denoms = np.sqrt(T_denoms * I_denoms) + 1e-10  # MxN

    # Compute numerators (cross-correlation)
    nums = (T_primes * I_primes).sum(axis=(-1, -2))  # MxN
    scores = nums / denoms

    # --- Robust Piece Detection ---
    # Use a small inset for brightness and empty detection to ignore edge artifacts
    inset = int(w * 0.1)
    I_crop = I[:, inset:-inset, inset:-inset]
    n_pixels_crop = I_crop.shape[1] * I_crop.shape[2]
    
    # Compute image brightness (non-zero pixels only)
    I_flat = I_crop.reshape(I_crop.shape[0], -1)  # Nx(w_crop*h_crop)
    I_nonzero_mask = I_flat > 1  # Very low threshold to catch dark black pieces
    I_nonzero_counts = I_nonzero_mask.sum(axis=1)
    
    # Square is empty if it has very few non-zero pixels
    is_empty = I_nonzero_counts < (n_pixels_crop * 0.015)
    
    I_nonzero_sums = (I_flat * I_nonzero_mask).sum(axis=1)
    I_piece_brightness = I_nonzero_sums / I_nonzero_counts.clip(min=1)
    
    # --- Robust Piece Colour Detection ---
    # On Lichess, black piece highlights are bright but have low density (fill ratio).
    # White pieces are solid and have high density.
    # Fill ratio = I_nonzero_counts / n_pixels_crop
    fill_ratio = I_nonzero_counts / n_pixels_crop
    
    # A white piece (even a pawn) usually fills > 22% of the inset area.
    # Black piece highlights usually fill < 20%.
    is_white_piece = (I_piece_brightness > 160) & (fill_ratio > 0.22)
    
    # Special case: White pawns can be small. If it's bright and has a pawn-like density.
    is_white_pawn_candidate = (I_piece_brightness > 160) & (fill_ratio > 0.15) & (fill_ratio <= 0.22)
    
    # Find best matches by shape
    # arg_maxes = scores.argmax(axis=0)  # old way
    # maxes = scores.max(axis=0)
    
    arg_maxes_adjusted = np.zeros(len(is_empty), dtype=np.int32)
    maxes = np.zeros(len(is_empty), dtype=np.float32)
    
    for i in range(len(is_empty)):
        if is_empty[i]:
            arg_maxes_adjusted[i] = scores[:, i].argmax()
            maxes[i] = scores[arg_maxes_adjusted[i], i]
            continue
            
        # Determine color
        # A match is actually white if the brightness/density says so
        # OR if it's a very clear shape match to a white piece (special case for small pieces)
        matched_white_idx = np.argmax(scores[0:6, i])
        matched_white_score = scores[matched_white_idx, i]
        
        matched_black_idx = np.argmax(scores[6:12, i]) + 6
        matched_black_score = scores[matched_black_idx, i]
        
        is_actually_white = is_white_piece[i] or (matched_white_idx == 5 and is_white_pawn_candidate[i])
        
        # Bias: If color detection is uncertain, prefer the better shape match
        # But if color detection is strong, force the category
        if is_actually_white:
            arg_maxes_adjusted[i] = matched_white_idx
            maxes[i] = matched_white_score
        else:
            arg_maxes_adjusted[i] = matched_black_idx
            maxes[i] = matched_black_score
    
    valid_squares = np.where((maxes > 0.4) & ~is_empty)[0]
    
    return valid_squares, arg_maxes_adjusted
    

def multitemplate_match_f(img, templates):
    """
    Match a single image against multiple templates.
    Optimised version using float32.
    
    Args:
        img: 2D image (WxH)
        templates: 3D array of templates (NxWxH)
    
    Returns:
        Index of best matching template, or None if no good match
    """
    # Use float32 for speedup
    T = templates.astype(np.float32)
    I = img.astype(np.float32)
    
    # Mean-subtract
    T_means = T.mean(axis=(1, 2), keepdims=True)
    I_mean = I.mean()
    
    T_primes = T - T_means
    I_prime = I - I_mean
    
    # Compute correlation scores
    T_denom = (T_primes ** 2).sum(axis=(1, 2))
    I_denom = (I_prime ** 2).sum()
    denoms = np.sqrt(T_denom * I_denom) + 1e-10
    nums = (T_primes * I_prime).sum(axis=(1, 2))
    
    scores = nums / denoms
    
    # Lowered threshold from 0.5 to 0.4 to handle thin digits like "1"
    if scores.max() < 0.4:
        return None
    return int(scores.argmax())

def template_match_f(img, template):
    # uses cv2.TM_CCOEFF_NORMED from https://docs.opencv.org/2.4/modules/imgproc/doc/object_detection.html
    # assumes img and template are of same shape 
    # assumes img is 3 dimensional NxWxH and template is WxH, where N is the number of images
    
    T = template.astype(float)
    I = img.astype(float)
    w, h = template.shape
    T_prime = T- np.expand_dims(1/(w*h)*T.sum(), (-1,-2))
    I_prime = I - np.expand_dims(1/(w*h)*I.sum(axis=(1,2)), (-1,-2))
    
    T_denom = (T_prime**2).sum()
    I_denom = (I_prime**2).sum(axis=(1,2))
    denom = np.sqrt(T_denom*I_denom) + 10**(-10)
    num = (T_prime*I_prime).sum(axis=(1,2))
    
    return num/denom

def compare_result_images(img1, img2, max_shift=3, threshold=0.95):
    """
    Compare two result images and return a confidence score of their similarity,
    accounting for slight shifts in position.
    
    Args:
        img1: First image (output from capture_result)
        img2: Second image (output from capture_result)
        max_shift: Maximum pixel shift to check in each direction
        threshold: Score threshold above which to stop searching (0 to 1)
        
    Returns:
        float: Confidence score between 0 and 1, where 1 indicates perfect match
    """
    # Convert to grayscale for better comparison
    if img1.ndim == 3:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    else:
        gray1 = img1.copy()
        
    if img2.ndim == 3:
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    else:
        gray2 = img2.copy()
    
    # Get image dimensions
    h1, w1 = gray1.shape
    h2, w2 = gray2.shape
    
    # Ensure images have same dimensions
    min_h = min(h1, h2)
    min_w = min(w1, w2)
    gray1 = gray1[:min_h, :min_w]
    gray2 = gray2[:min_h, :min_w]
    
    best_score = 0
    
    # Try zero shift first
    result = cv2.matchTemplate(gray1, gray2, cv2.TM_CCOEFF_NORMED)
    best_score = float(result[0][0])
    
    # If we already exceed threshold, return early
    if best_score >= threshold:
        return best_score
    
    # Try various small shifts to account for slight perturbations
    shifts = [(y, x) for y in range(-max_shift, max_shift + 1) 
              for x in range(-max_shift, max_shift + 1)
              if not (y == 0 and x == 0)]  # Skip (0,0) as we already checked it
    
    for y_shift, x_shift in shifts:
        # Apply shift to second image
        M = np.float32([[1, 0, x_shift], [0, 1, y_shift]])
        shifted = cv2.warpAffine(gray2, M, (min_w, min_h))
        
        # Calculate normalized cross-correlation coefficient
        result = cv2.matchTemplate(gray1, shifted, cv2.TM_CCOEFF_NORMED)
        score = float(result[0][0])
        
        # Update best score
        if score > best_score:
            best_score = score
            
            # If we exceed threshold, return early
            if best_score >= threshold:
                return best_score
    
    return best_score

def _digits_from_binary(binary):
    """
    Given a white-digits-on-black binary image, find character regions via
    horizontal projection and template-match each one.

    Returns (digits, separators):
      digits: list of (digit, x_center) tuples, sorted by x position.
      separators: x_centers of regions wide enough to survive the initial
        noise filter but too short vertically to be a digit (colon and
        decimal-point candidates), sorted by x position. Their *positions*
        matter, not just their count: the colon is what tells minutes from
        seconds, and a trailing decimal point is what distinguishes
        chess.com's sub-20s "0:SS.T" format from a plain MM:SS reading.
    """
    projection = np.max(binary, axis=0) > 0

    regions = []
    start = None
    for i, val in enumerate(projection):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start > 2:  # Ignore tiny noise
                regions.append((start, i))
            start = None
    if start is not None:
        regions.append((start, len(projection)))

    if not regions:
        return [], []

    template_h, template_w = TEMPLATES.shape[1:3]

    digits = []
    separators = []
    for r_start, r_end in regions:
        region_img = binary[:, r_start:r_end]

        # Check if this region matches a digit
        # Ignore colon/dots which are very narrow or very short (a colon's two
        # vertically stacked dots can span ~35-55% of box height, with a clear
        # empty middle gap separating them — requiring >=18% empty rows avoids
        # misclassifying a thin digit '1' with a 1px binarization break)
        h_proj = np.max(region_img, axis=1) > 0
        h_sum = np.sum(h_proj)
        r_w = r_end - r_start
        is_colon = False
        if h_sum >= binary.shape[0] * 0.3 and r_w <= max(5, int(binary.shape[0] * 0.20)):
            ys = np.where(h_proj)[0]
            if ys.size >= 2:
                span_h = int(ys.max() - ys.min() + 1)
                is_colon = h_sum <= span_h * 0.82
        if h_sum < binary.shape[0] * 0.3 or r_w < 2 or is_colon:
            separators.append((r_start + r_end) / 2)
            continue

        # Trim to the digit's own vertical content bounds before resizing.
        # Templates are stored tightly cropped to their digit, so matching
        # against a region that still carries the clock box's full (mostly
        # blank) height under- or over-scales the digit relative to the
        # template and tanks correlation - most visibly when the calibrated
        # clock box is noticeably taller than the digit glyphs themselves.
        row_has_content = np.where(h_proj)[0]
        y0, y1 = row_has_content.min(), row_has_content.max()
        region_img = region_img[y0:y1 + 1, :]

        # Match against templates
        region_resized = cv2.resize(region_img, (template_w, template_h), interpolation=cv2.INTER_AREA)
        digit = multitemplate_match_f(region_resized, TEMPLATES)
        if digit is not None:
            digits.append((digit, (r_start + r_end) / 2))

    digits.sort(key=lambda x: x[1])
    separators.sort()
    return digits, separators


def _background_relative_binary(gray, margin=2):
    """
    Binarize a clock crop by flagging pixels that differ from the modal
    (background) grey value, rather than assuming a clean two-tone image.

    A three-tone crop (e.g. chess.com's mid-grey "active clock" chip behind
    dark digit strokes, itself sitting on a near-black page) confuses a
    plain global threshold: the rounded chip edges and any thin margin
    outside the chip both get flagged as "content" in every row, merging
    what should be separate per-character regions into one solid blob. Two
    restrictions fix that: exclude a small margin from the very edges
    (where a crop can catch a sliver of whatever sits just outside the
    clock chip), and restrict row selection to rows that are safely inside
    the chip/background band (found via a majority-near-background test),
    so the corner-transition rows at the very top/bottom don't leak content
    into every column.
    """
    h, w = gray.shape
    if w <= margin * 2 or h < 4:
        return np.zeros_like(gray, dtype=np.uint8)
    inner = gray[:, margin:w - margin]

    vals, counts = np.unique(inner, return_counts=True)
    bg = int(vals[np.argmax(counts)])
    row_near_bg = (np.abs(inner.astype(int) - bg) < 30).sum(axis=1) > (inner.shape[1] * 0.5)
    row_idx = np.where(row_near_bg)[0]

    if len(row_idx) >= 4:
        y0, y1 = row_idx.min(), row_idx.max()
        pad = max(1, (y1 - y0) // 6)
        y0, y1 = y0 + pad, max(y0 + pad + 1, y1 - pad)
    else:
        y0, y1 = 0, h

    result = np.zeros((h, w), dtype=np.uint8)
    content = np.abs(inner[y0:y1].astype(int) - bg) > 40
    result[y0:y1, margin:w - margin] = content.astype(np.uint8) * 255
    return result


# How a clock reading was arrived at, best first. read_clock() prefers a
# colon-anchored reading over a bare digit run when both binarizations
# produce something, so a correctly-structured read always wins over a
# salvaged one rather than depending on which threshold happened to run first.
CLOCK_READ_INVALID = 0
CLOCK_READ_DIGIT_RUN = 1
CLOCK_READ_COLON = 2


def _parse_clock_layout(digits, separators):
    """
    Read a clock by its layout around the colon rather than by digit count.

    A clock is always "<minutes>:<two second digits>", optionally followed by
    a decimal point and a tenths digit on chess.com below ~20s. Anchoring on
    the colon makes the parse robust in a way counting digits is not: it
    tells minutes from seconds directly, so MM:SS, M:SS and 0:SS.T stop being
    ambiguous, and any leading junk (chess.com prefixes the clock with a
    small status-icon glyph that can score just high enough to survive as a
    spurious digit) is excluded by position instead of by a brittle
    threshold. It also gives a validity test - a real clock must have at
    least one digit before the colon and two after - which lets the caller
    reject a mis-binarized reading instead of silently returning it.

    Returns (seconds, confidence), confidence being one of the CLOCK_READ_*
    tiers above.
    """
    if not digits:
        return None, CLOCK_READ_INVALID

    # The colon is the first separator with a minutes digit before it and a
    # full seconds pair after it; a trailing decimal point fails that test
    # and so cannot be mistaken for the colon.
    colon = None
    for sep in separators:
        if sum(1 for _, x in digits if x < sep) >= 1 and sum(1 for _, x in digits if x > sep) >= 2:
            colon = sep
            break

    if colon is None:
        # The colon is small and is sometimes missed entirely by the region
        # finder, so a genuine clock can arrive here with no anchor at all -
        # Lichess renders a full "00:57.1" and we may only recover the five
        # digits. Fall back to reading the leading four as MMSS, but require
        # four: a full clock always yields at least that many, while a
        # non-clock crop at the game-over coordinates yields at most two
        # (measured across every play screenshot in both corpora). That gap
        # is what makes the fallback safe, and it is why the threshold is
        # not lower - accepting two-digit readings here turns ordinary board
        # pixels into "a clock is present", which the clients read as the
        # game having ended.
        if len(digits) >= 4:
            vals = [d[0] for d in digits[:4]]
            return vals[0] * 600 + vals[1] * 60 + vals[2] * 10 + vals[3], CLOCK_READ_DIGIT_RUN
        return None, CLOCK_READ_INVALID

    before = [d for d in digits if d[1] < colon]
    after = [d for d in digits if d[1] > colon]
    seconds_digits = after[:2]

    # Minutes: at most two digits, and only ones that actually sit next to
    # the colon. A status icon lands much further left than any inter-digit
    # gap, so measure the gap against the seconds pair's own spacing.
    ref_gap = (seconds_digits[1][1] - seconds_digits[0][1]) if len(seconds_digits) == 2 else None
    minutes_digits = []
    prev_x = colon
    for val, x in reversed(before):
        if ref_gap is not None and (prev_x - x) > 2.5 * ref_gap:
            break
        minutes_digits.insert(0, (val, x))
        prev_x = x
        if len(minutes_digits) == 2:
            break

    if not minutes_digits or len(seconds_digits) < 2:
        return None, CLOCK_READ_INVALID

    minutes = 0
    for val, _ in minutes_digits:
        minutes = minutes * 10 + val
    seconds = seconds_digits[0][0] * 10 + seconds_digits[1][0]

    # Anything after the seconds pair is the tenths digit behind a decimal
    # point; it is dropped rather than rounded, matching how a clock showing
    # "0:11" already means eleven-point-something seconds remain.
    return minutes * 60 + seconds, CLOCK_READ_COLON


def read_clock(clock_image, return_details=False):
    """
    Read time from a clock image using fast horizontal projection + template matching.

    If return_details is True, returns (time_in_seconds, details_dict)
    """
    if clock_image is None or clock_image.size == 0:
        return (None, {}) if return_details else None

    # Convert to grayscale
    if clock_image.ndim == 3:
        gray = cv2.cvtColor(clock_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = clock_image.copy()

    # Use Otsu's thresholding to get a clean binary image
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Ensure white digits on black background
    if np.mean(binary) > 127:
        binary = 255 - binary

    original_height = binary.shape[0]
    v_center = original_height / 2

    # Otsu assumes a clean two-tone image (true for Lichess's plain
    # dark-text-on-cream / white-text-on-dark clocks). chess.com's "active"
    # clock adds a third tone - a mid-grey chip behind the digits - which
    # Otsu handles badly in two different ways: it either lumps the chip in
    # as one giant foreground blob so no individual digits survive, or it
    # thins the strokes enough that a real digit falls under the "tall
    # enough to be a digit" test and gets misfiled as a colon. The second
    # failure is the dangerous one, because it still yields digits and so
    # looks successful while silently dropping a digit ("2:51" read as
    # "25"). Neither binarization is reliably better, so run both and let
    # the layout check decide: a reading whose digits sit correctly around a
    # colon is trusted over one that does not, regardless of which threshold
    # produced it.
    candidates = []
    for b in (binary, _background_relative_binary(gray)):
        digits, separators = _digits_from_binary(b)
        seconds, confidence = _parse_clock_layout(digits, separators)
        candidates.append((confidence, seconds))

    # Require a valid layout rather than salvaging a number from whatever
    # digits happened to match. "Unreadable" is a meaningful answer here, not
    # a failure to work around: game_over_found() in the clients decides a
    # game has ended by checking whether *any* clock reads at the end-state
    # coordinates, so a read_clock that manufactures a plausible time out of
    # a non-clock crop makes the bot walk away from a game still in progress.
    # Refusing anything that is not laid out like a clock is what keeps that
    # signal meaningful, and it also stops a garbled reading from feeding a
    # bogus time into move-time pacing.
    best_confidence, res = max(candidates, key=lambda c: c[0])
    if best_confidence == CLOCK_READ_INVALID:
        return (None, {}) if return_details else None

    if return_details:
        return res, {'v_center': v_center, 'original_height': original_height}
    return res

# =============================================================================
# HIGHLIGHT COLOUR DETECTION - Profile-aware colour matching
# =============================================================================

def _build_highlight_colours() -> np.ndarray:
    """
    Build the highlight colour array from profile config or use fallback.
    
    Returns:
        Nx3 numpy array of highlight colours in BGR format.
    """
    colours = []
    
    # Try to get colours from profile config
    if USE_CONFIG and chess_config is not None:
        scheme = chess_config.get_colour_scheme()
        
        # Add ONLY last move highlight colours (premoves can cause false positives)
        for key in ['highlight_light', 'highlight_dark']:
            if key in scheme:
                base = scheme[key]
                colours.append(base)
                # Add slight variants for tolerance
                for shift in [-3, 3, -6, 6]:
                    variant = [max(0, min(255, c + shift)) for c in base]
                    colours.append(variant)
    
    # Always include fallback last-move highlights for robustness
    fallback_colours = [
        # 4K Lichess green theme - last move highlights
        [144, 151, 100],  # dark square highlight
        [138, 147, 94],   # dark square highlight (variant)
        [205, 209, 177],  # light square highlight
        [189, 207, 174],  # light square highlight (variant)
        # Original 1080p colours (teal/blue)
        [59, 155, 143],
        [145, 211, 205],
        [60, 92, 95],
    ]
    
    colours.extend(fallback_colours)
    
    return np.array(colours, dtype=np.int16)


# Exported function to allow refreshing highlight colours if config changes
def refresh_highlight_colours():
    """Update the global highlight colours array."""
    global _HIGHLIGHT_COLOURS
    _HIGHLIGHT_COLOURS = _build_highlight_colours()


# Pre-computed highlight colours as a single numpy array for vectorized comparison
# Shape: (num_colours, 3) - each row is a BGR colour
_HIGHLIGHT_COLOURS = _build_highlight_colours()

_HIGHLIGHT_TOLERANCE = 10


def _detect_highlights_at_offset(board_img, offset, colours=None):
    """Vectorized highlight detection at a specific pixel offset."""
    if colours is None:
        colours = _HIGHLIGHT_COLOURS
    if len(colours) == 0:
        return np.zeros(64, dtype=bool)
    h, w = board_img.shape[:2]
    
    # Compute sample coordinates for all 64 squares
    cols = np.arange(8)
    rows = np.arange(8)
    
    # Sample at 9 different locations within each square for robustness
    # (Center, 4 corners, and 4 mid-edges)
    offsets = [
        (offset, offset), # top-left
        (STEP - offset, offset), # top-right
        (offset, STEP - offset), # bottom-left
        (STEP - offset, STEP - offset), # bottom-right
        (STEP // 2, STEP // 2), # center
        (STEP // 2, offset), # top-middle
        (STEP // 2, STEP - offset), # bottom-middle
        (offset, STEP // 2), # left-middle
        (STEP - offset, STEP // 2) # right-middle
    ]
    
    combined_res = None
    
    for ox, oy in offsets:
        sample_x = np.clip((cols * STEP + ox).astype(np.int32), 0, w - 1)
        sample_y = np.clip((rows * STEP + oy).astype(np.int32), 0, h - 1)
        
        # Extract all 64 pixels at once
        yy, xx = np.meshgrid(sample_y, sample_x, indexing='ij')
        pixels = board_img[yy, xx].reshape(64, 3).astype(np.int16)
        
        # Vectorized comparison: (64, num_colours, 3)
        diff = np.abs(pixels[:, np.newaxis, :] - colours[np.newaxis, :, :])
        
        # Check tolerance and return boolean mask
        res = np.any(np.all(diff <= _HIGHLIGHT_TOLERANCE, axis=2), axis=1)
        
        if combined_res is None:
            combined_res = res
        else:
            combined_res = combined_res | res
            
    return combined_res


def detect_last_move_from_img(board_img):
    """
    Detect the last move by finding highlighted squares on the board.
    
    Returns list of square indices (0-63) that are highlighted.
    
    Optimized: Uses vectorized operations. Samples at multiple points
    within each square for robustness against piece graphics.
    """
    # Sample at offset 10 (10 pixels from edges/center)
    is_highlighted = _detect_highlights_at_offset(board_img, 10)
    
    return np.where(is_highlighted)[0].tolist()

def _build_premove_colours() -> np.ndarray:
    """
    Colours a site uses to mark a *queued premove*, from the active profile.

    Kept strictly separate from the last-move table, and with no cross-site
    fallbacks: these colours mean the opposite thing. A last-move highlight
    marks a position that has happened, while a premove highlight marks one
    that has not - chess.com draws the premoved piece already standing on its
    destination, in red, before the opponent has moved and before the server
    has accepted anything. Mixing the two tables would make an unconfirmed
    board read as a played move, which is precisely the failure this exists
    to catch.

    Returns an empty array when the profile does not describe them, so a
    site or profile without premove colours simply detects nothing rather
    than matching everything.
    """
    colours = []
    if USE_CONFIG and chess_config is not None:
        scheme = chess_config.get_colour_scheme()
        for key in ['premove_light', 'premove_dark']:
            if key in scheme:
                base = scheme[key]
                colours.append(base)
                for shift in [-3, 3, -6, 6]:
                    colours.append([max(0, min(255, c + shift)) for c in base])
    if not colours:
        return np.empty((0, 3), dtype=np.int16)
    return np.array(colours, dtype=np.int16)


_PREMOVE_COLOURS = _build_premove_colours()


def detect_premove_squares(board_img):
    """Square indices (0-63) currently marked as part of a queued premove."""
    if len(_PREMOVE_COLOURS) == 0:
        return []
    marked = _detect_highlights_at_offset(board_img, 10, colours=_PREMOVE_COLOURS)
    return np.where(marked)[0].tolist()


def premove_is_pending(board_img) -> bool:
    """
    Whether the board is currently drawing an unconfirmed premove.

    A premove takes two squares, so a single stray match is treated as noise
    rather than a premove.
    """
    return len(detect_premove_squares(board_img)) >= 2


def capture_result(arena=False):
    """
    Capture the result area of the screen to check for game end.
    
    Uses pre-loaded calibrated coordinates (RESULT_REGION_X/Y/WIDTH/HEIGHT).
    These are loaded once at module initialization from the config.
    """
    # Use pre-loaded coordinates (loaded at module init, no per-call overhead)
    im = SCREEN_CAPTURE.capture((RESULT_REGION_X, RESULT_REGION_Y, 
                                  RESULT_REGION_WIDTH, RESULT_REGION_HEIGHT)).copy()
    img = im[:,:,:3]
    return img

def capture_board(shift=False):
    if shift:
        im = SCREEN_CAPTURE.capture((int(START_X-7),int(START_Y), int(8*STEP), int(8*STEP))).copy()
    else:
        im = SCREEN_CAPTURE.capture((int(START_X),int(START_Y), int(8*STEP), int(8*STEP))).copy()
    img= im[:,:,:3]
    return img

def capture_all_regions(state="play"):
    """
    Capture board and both clocks in a SINGLE screenshot for better performance.
    Returns (board_img, top_clock_img, bottom_clock_img)
    
    This is ~2-3x faster than making 3 separate capture() calls.
    """
    # Get all region coordinates
    board_x, board_y = int(START_X), int(START_Y)
    board_size = int(8 * STEP)
    
    try:
        top_x, top_y, clock_w, clock_h = get_clock_info('top_clock', state)
        bot_x, bot_y, _, _ = get_clock_info('bottom_clock', state)
    except:
        top_x, top_y = TOP_CLOCK_X, TOP_CLOCK_Y
        bot_x, bot_y = BOTTOM_CLOCK_X, BOTTOM_CLOCK_Y
        clock_w, clock_h = CLOCK_WIDTH, CLOCK_HEIGHT
    
    # Calculate bounding box that encompasses all regions
    min_x = min(board_x, top_x, bot_x)
    min_y = min(board_y, top_y, bot_y)
    max_x = max(board_x + board_size, top_x + clock_w, bot_x + clock_w)
    max_y = max(board_y + board_size, top_y + clock_h, bot_y + clock_h)
    
    # Single screenshot of the entire region
    full_img = SCREEN_CAPTURE.capture((min_x, min_y, max_x - min_x, max_y - min_y)).copy()
    
    # Crop out individual regions (numpy slicing is very fast)
    board_rel_x = board_x - min_x
    board_rel_y = board_y - min_y
    board_img = full_img[board_rel_y:board_rel_y + board_size, board_rel_x:board_rel_x + board_size, :3]
    
    top_rel_x = top_x - min_x
    top_rel_y = top_y - min_y
    top_clock_img = full_img[top_rel_y:top_rel_y + clock_h, top_rel_x:top_rel_x + clock_w, :3]
    
    bot_rel_x = bot_x - min_x
    bot_rel_y = bot_y - min_y
    bot_clock_img = full_img[bot_rel_y:bot_rel_y + clock_h, bot_rel_x:bot_rel_x + clock_w, :3]
    
    return board_img, top_clock_img, bot_clock_img

def capture_bottom_clock(state="play"):
    """Capture bottom clock using dynamic coordinates."""
    try:
        x, y, w, h = get_clock_info('bottom_clock', state)
        im = SCREEN_CAPTURE.capture((x, y, w, h)).copy()
        if im is None:
            raise ValueError(f"Failed to capture bottom clock at ({x}, {y}, {w}, {h})")
    except (KeyError, ValueError) as e:
        # Fallback to legacy variables if config fails
        print(f"Warning: Failed to get clock info for bottom_clock state '{state}': {e}")
        if state == "play":
            im = SCREEN_CAPTURE.capture((BOTTOM_CLOCK_X,BOTTOM_CLOCK_Y, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
        elif state == "start1":
            im = SCREEN_CAPTURE.capture((BOTTOM_CLOCK_X,BOTTOM_CLOCK_Y_START, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
        elif state == "start2":
            im = SCREEN_CAPTURE.capture((BOTTOM_CLOCK_X,BOTTOM_CLOCK_Y_START_2, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
        elif state == "end1":
            im = SCREEN_CAPTURE.capture((BOTTOM_CLOCK_X,BOTTOM_CLOCK_Y_END, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
        elif state == "end2":
            im = SCREEN_CAPTURE.capture((BOTTOM_CLOCK_X,BOTTOM_CLOCK_Y_END_2, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
        elif state == "end3":
            im = SCREEN_CAPTURE.capture((BOTTOM_CLOCK_X,BOTTOM_CLOCK_Y_END_3, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
        else:
            raise ValueError(f"Unknown state '{state}' and fallback failed")
    if im is None or im.size == 0:
        raise ValueError(f"Captured image is None or empty for bottom_clock state '{state}'")
    img= im[:,:,:3]
    return img

def capture_top_clock(state="play"):
    """Capture top clock using dynamic coordinates."""
    try:
        x, y, w, h = get_clock_info('top_clock', state)
        im = SCREEN_CAPTURE.capture((x, y, w, h)).copy()
    except:
        # Fallback to legacy variables if config fails
        if state == "play":
            im = SCREEN_CAPTURE.capture((TOP_CLOCK_X,TOP_CLOCK_Y, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
        elif state == "start1":
            im = SCREEN_CAPTURE.capture((TOP_CLOCK_X,TOP_CLOCK_Y_START, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
        elif state == "start2":
            im = SCREEN_CAPTURE.capture((TOP_CLOCK_X,TOP_CLOCK_Y_START_2, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
        elif state == "end1":
            im = SCREEN_CAPTURE.capture((TOP_CLOCK_X,TOP_CLOCK_Y_END, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
        elif state == "end2":
            im = SCREEN_CAPTURE.capture((TOP_CLOCK_X,TOP_CLOCK_Y_END_2, CLOCK_WIDTH, CLOCK_HEIGHT)).copy()
    img= im[:,:,:3]
    return img

def capture_white_notation():
    im = SCREEN_CAPTURE.capture((W_NOTATION_X,W_NOTATION_Y, W_NOTATION_WIDTH, W_NOTATION_HEIGHT)).copy()
    img= im[:,:,:3]
    return img

def is_our_turn_from_clock(bottom_clock_img):
    colours = bottom_clock_img.reshape(-1,3)
    has_green = (colours[:,1] > 1.1*colours[:,0]).any()
    return has_green

def is_white_turn_from_notation(white_notation_img):    
    colours = white_notation_img.reshape(-1,3)
    has_red = (colours[:,0] > 1.1*colours[:,2]).any()
    return not has_red

def _mover_colour_count(board, squares, bottom):
    """
    Signed tally of how many highlighted squares hold a piece of the side the
    board says is to move. Negative means the pieces standing on the
    highlights belong to the *other* side, i.e. the board's turn is right.
    """
    test_turn = board.turn
    colour_count = 0
    for square in squares:
        if bottom == "w":
            colour = board.color_at(chess.square_mirror(square))
        else:
            colour = board.color_at(chess.square_mirror(63-square))
        if colour is not None:
            colour_count += 2*((colour == test_turn)-0.5)
    return colour_count


def _turn_from_premove_marks(board, board_img, detected_moved, bottom):
    """
    Last-resort turn reading for when the last-move highlights say nothing.

    A queued premove is painted over the last-move highlight, and on Lichess
    the overlay is opaque enough to hide it completely. Since we almost always
    premove with the piece we just moved, the square that goes missing is the
    last move's *destination* - the only one of the pair that carries a piece,
    and so the only one that says anything about whose turn it is. What is
    left is a lone empty origin square, which tallies to nothing; that used to
    be given up on as unreadable, and on Lichess it was the single largest
    source of turn-detection failures.

    Only reached once the plain highlights have come up blank, so this can
    turn "no signal" into a signal but can never overturn one. The premove's
    origin always holds a piece of ours, and a premove is only drawn while we
    are waiting on the opponent, so the recovered square identifies the mover
    correctly.

    Returns the same tri-state as check_turn_from_last_moved: True if the
    board's turn is already right, False if it must be flipped, None if the
    premove marks say nothing either.
    """
    all_premove_squares = detect_premove_squares(board_img)
    premove_squares = [s for s in all_premove_squares
                       if s not in detected_moved]
    if not premove_squares:
        return None
    colour_count = _mover_colour_count(
        board, list(detected_moved) + premove_squares, bottom)
    if colour_count < 0:
        return True
    elif colour_count > 0:
        return False
    # A capture premove whose origin holds our piece and whose target holds an
    # opponent piece (with no visible last-move highlight left uncovered) sums
    # to colour_count == 0. Since premove overlays only appear on our screen
    # while we (`bottom`) are waiting on the opponent's move, >= 2 premove
    # squares unambiguously means it is the opponent's turn.
    if len(all_premove_squares) >= 2:
        expected_turn = chess.BLACK if bottom == "w" else chess.WHITE
        return board.turn == expected_turn
    return None


def _is_lichess_castling_highlight(board, detected_moved, bottom):
    """True only when two empty highlighted squares are Lichess's king+rook
    castling origins ({e1,h1}/{e1,a1} or {e8,h8}/{e8,a8}) AND the castled
    king and rook are standing on their post-castling squares.

    Previously any even count of empty highlighted squares whose first square
    sat on rank 1 or 8 was assumed to be castling — which misclassified
    mid-slide back-rank rook moves (e.g. 90.Rc8-b8 straddling c8/b8 so both
    highlighted squares briefly read empty) as a black castle.
    """
    if len(detected_moved) != 2:
        return None
    if bottom == "w":
        real_squares = {chess.square_mirror(s) for s in detected_moved}
    else:
        real_squares = {chess.square_mirror(63 - s) for s in detected_moved}
    if (
        real_squares == {chess.E1, chess.H1}
        and board.piece_at(chess.G1) == chess.Piece(chess.KING, chess.WHITE)
        and board.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)
    ) or (
        real_squares == {chess.E1, chess.A1}
        and board.piece_at(chess.C1) == chess.Piece(chess.KING, chess.WHITE)
        and board.piece_at(chess.D1) == chess.Piece(chess.ROOK, chess.WHITE)
    ):
        return chess.WHITE
    if (
        real_squares == {chess.E8, chess.H8}
        and board.piece_at(chess.G8) == chess.Piece(chess.KING, chess.BLACK)
        and board.piece_at(chess.F8) == chess.Piece(chess.ROOK, chess.BLACK)
    ) or (
        real_squares == {chess.E8, chess.A8}
        and board.piece_at(chess.C8) == chess.Piece(chess.KING, chess.BLACK)
        and board.piece_at(chess.D8) == chess.Piece(chess.ROOK, chess.BLACK)
    ):
        return chess.BLACK
    return None


def check_turn_from_last_moved(fen, board_img, bottom):
    detected_moved = detect_last_move_from_img(board_img)
    board = chess.Board(fen)
    if len(detected_moved) == 0:
        if board_img is not None:
            pm_turn = _turn_from_premove_marks(board, board_img, detected_moved, bottom)
            if pm_turn is not None:
                return pm_turn
        return board.turn == chess.WHITE # didn't detect any new moves. Can only assume it's white turn from opening position
    test_turn = board.turn
    colour_count = _mover_colour_count(board, detected_moved, bottom)
    if colour_count == 0:
        if len(detected_moved) > 0:
            if len(detected_moved) % 2 == 0:
                castled_side = _is_lichess_castling_highlight(board, detected_moved, bottom)
                if castled_side == chess.WHITE:
                    return test_turn == chess.BLACK
                elif castled_side == chess.BLACK:
                    return test_turn == chess.WHITE
                else:
                    # Not a genuine castling layout (e.g. a piece caught
                    # mid-slide between two empty highlighted squares).
                    return _turn_from_premove_marks(board, board_img, detected_moved, bottom)
            else:
                # then it must have been a move followed by an immediate premove with the same piece.
                # in which case the piece-bearing square of the pair is hidden
                # under the premove marking - recover it from there.
                return _turn_from_premove_marks(board, board_img, detected_moved, bottom)
        # no detected moves, there was error, return None
        return None
    elif colour_count < 0:
        return True # then current turn is correct
    else:
        return False # current turn is incorrect

def check_fen_last_move_bottom(fen, board_img, proposed_bottom):
    detected_moved = detect_last_move_from_img(board_img)
    if len(detected_moved) == 0:
        print("Didn't detect any new moves, returning True")
        return True
    test_board = chess.Board(fen)
    test_turn = test_board.turn # the turn we are testing whether true or not
    colour_count = 0
    for square in detected_moved:
        if proposed_bottom == "w":
            colour = test_board.color_at(chess.square_mirror(square))
        else:
            colour = test_board.color_at(chess.square_mirror(63-square))
        if colour is not None:
            colour_count += 2*((colour == test_turn)-0.5)
    if colour_count == 0:
        # there was error, return False
        return False
    elif colour_count < 0:
        # should happen
        return True
    else:
        return False

def find_initial_side():
    """
    Detect which side we are playing by checking the bottom-left square (a1/h8).

    Reads the full board as if white were at the bottom and inspects the
    corner: at (or near) the game start it holds our rook. This reuses the
    brightness-aware piece classifier used for FEN extraction, which is far
    more reliable than a single raw template match - a black rook is mostly
    dark-on-dark and scores below any workable fixed threshold.

    Returns:
        chess.WHITE (True) if white rook found
        chess.BLACK (False) if black rook found
        None if neither found (potential error/popup)
    """
    board_img = capture_board()
    if board_img is None or board_img.size == 0:
        return None
    try:
        fen = get_fen_from_image(board_img, bottom="w", fast_mode=True)
        corner_piece = chess.Board(fen).piece_at(chess.A1)
    except Exception:
        return None
    if corner_piece == chess.Piece(chess.ROOK, chess.WHITE):
        return chess.WHITE
    if corner_piece == chess.Piece(chess.ROOK, chess.BLACK):
        return chess.BLACK
    return None

# Target size for fast processing (roughly 1080p equivalent)
_TARGET_BOARD_SIZE = 824  # 103 pixels per square * 8


def _strip_flat_grey_backgrounds(imgs):
    """
    Zero out flat grey square backgrounds that survive remove_background_colours.

    Board squares and most Lichess highlights are coloured, so background
    removal leaves them at 0. The premove-destination highlight however is
    grey (R=G=B), passes the grayscale mask, and floods the square with a
    near-uniform value — the flat background then swamps the normalized
    cross-correlation and the piece on it reads as an empty square (this
    resigned a winning game when the bot's queen "vanished" off a premove
    square).

    Detection uses the square's border ring: after background removal a
    normal square's ring is almost entirely zero, while a surviving grey
    highlight fills it with one tight value band. Piece pixels sit well away
    from that band (black fill ~51, outlines ~255 vs highlight ~136), so
    zeroing the band restores a normal piece-on-black image.

    Args:
        imgs: NxHxW uint8 array of per-square images (modified in place)
    """
    h, w = imgs.shape[-2:]
    b = max(1, int(h * 0.12))
    ring_mask = np.zeros((h, w), dtype=bool)
    ring_mask[:b, :] = True
    ring_mask[-b:, :] = True
    ring_mask[:, :b] = True
    ring_mask[:, -b:] = True
    ring_size = ring_mask.sum()

    for i in range(len(imgs)):
        ring = imgs[i][ring_mask]
        nonzero = ring[ring > 1]
        # Normal squares have a near-empty ring (background already removed).
        if len(nonzero) < ring_size * 0.4:
            continue
        # Large pieces poke into the ring, so don't require the ring to be
        # pure - require one value band to dominate it. A surviving grey
        # highlight is near-uniform; piece pixels spread across fill and
        # outline values.
        hist = np.bincount(nonzero, minlength=256)
        mode = int(hist.argmax())
        band_lo, band_hi = max(mode - 16, 2), mode + 16
        if hist[band_lo:band_hi + 1].sum() < ring_size * 0.4:
            continue
        band = (imgs[i] >= band_lo) & (imgs[i] <= band_hi)
        imgs[i][band] = 0
    return imgs

# Pre-computed smaller templates for fast matching (generated on first use)
_SMALL_PIECE_TEMPLATES = None
_SMALL_TEMPLATE_SIZE = 103  # Target piece size for fast matching

# Pre-computed template statistics for faster matching
_TEMPLATE_CACHE = None  # Cached T_primes and T_denoms

def _get_small_templates():
    """Get or create downscaled templates for faster matching."""
    global _SMALL_PIECE_TEMPLATES
    if _SMALL_PIECE_TEMPLATES is None:
        # Downscale templates to target size
        small_templates = []
        for i in range(PIECE_TEMPLATES.shape[0]):
            resized = cv2.resize(PIECE_TEMPLATES[i], 
                               (_SMALL_TEMPLATE_SIZE, _SMALL_TEMPLATE_SIZE), 
                               interpolation=cv2.INTER_AREA)
            small_templates.append(resized)
        _SMALL_PIECE_TEMPLATES = np.stack(small_templates, axis=0)
    return _SMALL_PIECE_TEMPLATES

def _get_template_cache(templates):
    """
    Get or compute cached template statistics for faster matching.
    Returns (T_primes, T_denoms) which are expensive to recompute each frame.
    """
    global _TEMPLATE_CACHE
    
    # Use template shape as cache key
    cache_key = templates.shape
    
    if _TEMPLATE_CACHE is None or _TEMPLATE_CACHE[0] != cache_key:
        T = templates.astype(np.float32)
        T_means = T.mean(axis=(1, 2), keepdims=True)
        T_primes = np.expand_dims(T - T_means, 1)  # Mx1xWxH
        T_denoms = (T_primes ** 2).sum(axis=(-1, -2))  # Mx1
        _TEMPLATE_CACHE = (cache_key, T_primes, T_denoms)
    
    return _TEMPLATE_CACHE[1], _TEMPLATE_CACHE[2]

def multitemplate_multimatch_cached(imgs, templates):
    """
    Match multiple images against multiple templates using pre-cached template statistics.
    This is ~20% faster than multitemplate_multimatch for repeated calls with same templates.
    Includes brightness-aware piece colour detection.
    """
    T_primes, T_denoms = _get_template_cache(templates)
    
    I = imgs.astype(np.float32)
    w, h = imgs.shape[-2:]
    n_pixels = w * h
    
    I_means = I.mean(axis=(1, 2), keepdims=True)
    I_primes = np.expand_dims(I - I_means, 0)  # 1xNxWxH
    
    # Compute denominators
    I_denoms = (I_primes ** 2).sum(axis=(-1, -2))  # 1xN
    denoms = np.sqrt(T_denoms * I_denoms) + 1e-10  # MxN
    
    # Compute numerators (cross-correlation)
    nums = (T_primes * I_primes).sum(axis=(-1, -2))  # MxN
    scores = nums / denoms
    
    # --- Robust Piece Detection ---
    # Use a small inset for brightness and empty detection to ignore edge artifacts
    inset = int(w * 0.1)
    I_crop = I[:, inset:-inset, inset:-inset]
    n_pixels_crop = I_crop.shape[1] * I_crop.shape[2]
    
    # Compute image brightness (non-zero pixels only)
    I_flat = I_crop.reshape(I_crop.shape[0], -1)  # Nx(w_crop*h_crop)
    I_nonzero_mask = I_flat > 1  # Very low threshold to catch dark black pieces
    I_nonzero_counts = I_nonzero_mask.sum(axis=1)
    
    # Square is empty if it has very few non-zero pixels
    is_empty = I_nonzero_counts < (n_pixels_crop * 0.02)
    
    I_nonzero_sums = (I_flat * I_nonzero_mask).sum(axis=1)
    I_piece_brightness = I_nonzero_sums / I_nonzero_counts.clip(min=1)
    
    # Determine white vs black piece
    # Lowered brightness threshold to 140 to account for blurring
    # fill_ratio check helps distinguish solid white pieces from thin black highlights
    fill_ratio = I_nonzero_counts / n_pixels_crop
    is_white_piece = (I_piece_brightness > 140) & (fill_ratio > 0.20)
    is_white_pawn_candidate = (I_piece_brightness > 140) & (fill_ratio > 0.12) & (fill_ratio <= 0.20)
    
    # Find best matches
    arg_maxes_adjusted = np.zeros(len(is_empty), dtype=np.int32)
    maxes = np.zeros(len(is_empty), dtype=np.float32)
    
    for i in range(len(is_empty)):
        matched_white_idx = np.argmax(scores[0:6, i])
        matched_white_score = scores[matched_white_idx, i]
        
        matched_black_idx = np.argmax(scores[6:12, i]) + 6
        matched_black_score = scores[matched_black_idx, i]
        
        # Colour detection:
        # 1. Primary check: brightness and density
        # 2. Secondary check: if it's a white pawn candidate shape
        # 3. Tertiary check: if the white shape match is significantly better than the black one
        is_actually_white = is_white_piece[i] or \
                           (matched_white_idx == 5 and is_white_pawn_candidate[i]) or \
                           (matched_white_score > matched_black_score + 0.15)
        
        if is_actually_white:
            arg_maxes_adjusted[i] = matched_white_idx
            maxes[i] = matched_white_score
        else:
            arg_maxes_adjusted[i] = matched_black_idx
            maxes[i] = matched_black_score
    
    valid_squares = np.where((maxes > 0.4) & ~is_empty)[0]
    
    return valid_squares, arg_maxes_adjusted

def get_fen_from_image(board_image, bottom:str='w', turn:bool=None, fast_mode:bool=True):
    """
    Extract FEN from a board image.
    
    Args:
        board_image: BGR or grayscale image of the chess board
        bottom: 'w' if white is at the bottom, 'b' if black
        turn: Optional turn to set in FEN
        fast_mode: If True, downscale large images for faster processing
    
    Note: Automatically sets castling rights to None (must be handled separately)
    """
    board_height, board_width = board_image.shape[:2]
    
    # Use floating point steps to avoid rounding error accumulation
    step_x = board_width / 8.0
    step_y = board_height / 8.0
    
    # Fast mode: downscale BEFORE background removal for maximum speedup
    if fast_mode and board_width > _TARGET_BOARD_SIZE:
        new_size = (_TARGET_BOARD_SIZE, _TARGET_BOARD_SIZE)
        
        # Downscale the colour image first (much faster than processing full size)
        if board_image.ndim == 3:
            image_small = cv2.resize(board_image, new_size, interpolation=cv2.INTER_AREA)
            image = remove_background_colours(image_small).astype(np.uint8)
        else:
            image = cv2.resize(board_image, new_size, interpolation=cv2.INTER_AREA)
            
        # Use smaller step for the downscaled image
        step_small = _TARGET_BOARD_SIZE / 8.0
        
        # Extract piece images from downscaled board
        images = []
        for r in range(8):
            for c in range(8):
                # Calculate coordinates with floating point precision
                y1 = int(r * step_small)
                y2 = int((r + 1) * step_small)
                x1 = int(c * step_small)
                x2 = int((c + 1) * step_small)
                
                piece = image[y1:y2, x1:x2]
                
                # Apply 5% inset to remove potential edge artifacts
                h, w = piece.shape[:2]
                inset = 0.05
                iy1, iy2 = int(h * inset), h - int(h * inset)
                ix1, ix2 = int(w * inset), w - int(w * inset)
                piece = piece[iy1:iy2, ix1:ix2]
                
                piece = cv2.resize(piece, (int(step_small), int(step_small)))
                images.append(piece)
        images = np.stack(images, axis=0)
        images = _strip_flat_grey_backgrounds(images)

        # Use pre-computed small templates with cached matching for extra speed
        templates = _get_small_templates()
        valid_squares, argmaxes = multitemplate_multimatch_cached(images, templates)
    else:
        # Original full-resolution processing
        if board_image.ndim == 3:
            image = remove_background_colours(board_image).astype(np.uint8)
        else:
            image = board_image.copy()
            
        images = []
        for r in range(8):
            for c in range(8):
                y1 = int(r * step_y)
                y2 = int((r + 1) * step_y)
                x1 = int(c * step_x)
                x2 = int((c + 1) * step_x)
                
                piece = image[y1:y2, x1:x2]
                
                # Apply 5% inset to remove potential edge artifacts
                h, w = piece.shape[:2]
                inset = 0.05
                iy1, iy2 = int(h * inset), h - int(h * inset)
                ix1, ix2 = int(w * inset), w - int(w * inset)
                piece = piece[iy1:iy2, ix1:ix2]
                
                piece = cv2.resize(piece, (PIECE_STEP, PIECE_STEP))
                images.append(piece)
                
        images = np.stack(images, axis=0)
        images = _strip_flat_grey_backgrounds(images)
        templates = PIECE_TEMPLATES
        valid_squares, argmaxes = multitemplate_multimatch(images, templates)
    
    board = chess.Board(fen=None)
    for square in valid_squares:
        key = INDEX_MAPPER[argmaxes[square]]
        if bottom == "w":
            # Image row 0 is rank 8, row 7 is rank 1
            # images[0] is (r=0, c=0) which is a8 (square 56)
            # In python-chess, squares are 0-63 (a1-h8)
            # a1=0, b1=1, ..., h1=7, a2=8, ...
            # images[r*8+c] corresponds to square: (7-r)*8 + c
            # This is exactly square_mirror(square) if square is r*8+c
            output_square = chess.square_mirror(square)
        else:
            # For black at bottom, board is rotated 180 degrees
            # images[0] (r=0, c=0) is h1 (square 7)? No, it's a1! 
            # If black is at bottom, a1 is top-left, h8 is bottom-right? 
            # No, if black is at bottom, h8 is top-left, a1 is bottom-right.
            # So images[0] is h8 (63), images[63] is a1 (0).
            # This is just 63 - square_mirror(square)
            output_square = 63 - chess.square_mirror(square)
        board.set_piece_at(output_square, chess.Piece.from_symbol(key))
    
    if turn is not None:
        board.turn = turn
    return board.fen()

# A rating is three or four digits, optionally wrapped in the parentheses
# chess.com writes it in. Anchored, so a digit run inside a username is only
# a candidate when tesseract splits it off as its own word. The bracket
# classes are wide because tesseract routinely reads "(1429)" as "{1429)" or
# "(1440;" at this font size - what matters is that *a* bracket glyph is
# there, not which one.
_RATING_WORD_RE = re.compile(r"^(?P<open>[(\[{<]?)(?P<rating>\d{3,4})(?P<close>[)\]}>;:]?)$")

# Plausible rating range. Wider than any real bullet pool on purpose - the
# point is to throw out OCR debris, not to judge strength.
RATING_MIN = 100
RATING_MAX = 3999

# Confidence floors. A bare number carries the whole burden of being the
# rating, so it keeps the original threshold; parentheses are independent
# evidence, and over 58 real chess.com frames the bracketed reads bottomed
# out at 66 while every wrong value arrived bare below 50.
RATING_MIN_CONFIDENCE = 75
RATING_BRACKETED_MIN_CONFIDENCE = 60

# A rating read is only trusted once this many independent reads agree on it.
# Reads come from two sources, both needed: several binarisations of one frame
# (_rating_binarisations, which decorrelates the threshold) and several frames
# (capture_rating_agreed, which decorrelates the render).
RATING_MIN_VOTES = 2

# How hard capture_rating_agreed tries before giving up and returning None.
# A missing rating is free -- decision_logic skips the rating factor entirely
# -- while a wrong one biases every move time for the whole game, so abstaining
# is always the better failure.
RATING_AGREEMENT_ATTEMPTS = 3
# Small on purpose: the OCR passes on the previous frame already put ~140ms
# between captures, and this runs at game start with our clock ticking.
RATING_AGREEMENT_DELAY = 0.03

# Tesseract wants glyphs bigger than the ~10px this row is drawn at, and a
# margin around the line; both are free at this crop size.
RATING_UPSCALE = 3
RATING_BORDER = 12


def rating_from_words(words, allow_extra_words=False):
    """ Pick the rating out of one OCR'd line of player info.

        words: iterable of (text, confidence) as tesseract reports them.
        allow_extra_words: Lichess keeps the rating in its own right-aligned
            column, but the crop can also contain the post-game rating delta
            ("2404 +7") or stray OCR debris (a rank icon, punctuation). With
            this flag a single high-confidence bare 3-4 digit number is
            trusted even when other non-numeric tokens share the line;
            multiple bare numbers still abstain.

        Lichess puts the rating alone in its own element, so the whole crop
        is the number. chess.com writes it inline after a username of
        unpredictable length - "squishypup (1453)" - followed by a flag and
        rank bars, so the crop has to be a whole name row and the number has
        to be picked out of it.
    """
    bracketed = None
    bare_candidates = []
    n_words = 0
    for text, confidence in words:
        text = text.strip().rstrip('?')
        if not text:
            continue
        n_words += 1
        match = _RATING_WORD_RE.match(text)
        if match is None:
            continue
        rating = int(match.group('rating'))
        if not (RATING_MIN <= rating <= RATING_MAX):
            continue
        if match.group('open') or match.group('close'):
            # Brackets are structural evidence that this is the rating field
            # and not a digit run inside a username ("AlbertXu2010") or a
            # trophy rank, so the digits themselves carry less of the burden.
            if bracketed is None and confidence >= RATING_BRACKETED_MIN_CONFIDENCE:
                bracketed = rating
        else:
            bare_candidates.append((rating, confidence))

    if bracketed is not None:
        return bracketed

    # Nothing bracketed. The only layout that legitimately shows a bare
    # rating is one that crops the number on its own (or a Lichess column
    # with a rating delta next to it). Otherwise a username split off its
    # digits ("analysis" "2013"), or the pre/post-game layout put the rating
    # on a line with the trophy rank, and the number means nothing. Every
    # wrong value in the 2026-07-25 frames arrived this way.
    if len(bare_candidates) != 1:
        return None
    bare = bare_candidates[0]
    if bare[1] < RATING_MIN_CONFIDENCE:
        return None
    if n_words == 1 or allow_extra_words:
        return bare[0]
    return None


def _drop_non_glyph_blobs(binary):
    """ Strip everything from a thresholded info row that cannot be a letter.

        The chess.com row shares its crop with the board's file letter drawn
        behind it (clipped by the crop, so it spans the full height) and with
        the player avatar. Both are far taller than the ~10px text, and both
        drag the global Otsu threshold around: on 2026-08-23 an avatar corner
        moved it enough that "(1803)" read as "(1203)", which then priced
        every move of that game against a 587-point rating gap that did not
        exist.

        Sizes are measured against the median blob height rather than the crop
        height, so a tight Lichess crop that holds nothing but the number
        keeps all four digits.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    heights = [stats[i, cv2.CC_STAT_HEIGHT] for i in range(1, count)]
    if not heights:
        return binary
    typical = float(np.median(heights))
    kept = np.zeros_like(binary)
    for i in range(1, count):
        height = stats[i, cv2.CC_STAT_HEIGHT]
        width = stats[i, cv2.CC_STAT_WIDTH]
        if not (0.45 * typical <= height <= 2.0 * typical):
            continue
        if width > 3.0 * typical:
            continue
        kept[labels == i] = 255
    return kept


def _rating_binarisations(gray):
    """ The same crop prepared three ways, most accurate first.

        One global threshold over a crop that also holds a board watermark and
        an avatar is a coin toss on a digit (see _drop_non_glyph_blobs), so the
        crop is read more than once and the reads have to agree. The three
        preparations fail differently: the decluttered pass removes what
        pollutes the threshold, plain Otsu is what shipped before, and the
        upscaled pass gives tesseract glyphs at a size it is comfortable with.

        Order matters only for callers that stop early. Over the 291 readable
        rating rows in logs/sessions the decluttered pass disagreed with the
        full vote once, plain Otsu seven times and the upscaled pass 42 times,
        so a one-pass read is the decluttered one.
    """
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield _drop_non_glyph_blobs(otsu)
    yield otsu
    scaled = cv2.resize(otsu, None, fx=RATING_UPSCALE, fy=RATING_UPSCALE,
                        interpolation=cv2.INTER_CUBIC)
    yield cv2.copyMakeBorder(scaled, RATING_BORDER, RATING_BORDER,
                             RATING_BORDER, RATING_BORDER,
                             cv2.BORDER_CONSTANT, value=0)


def _is_dropped_digit(short, long_):
    """ Is `short` just `long_` with one digit lost in the OCR?

        The commonest misread of this row by far: "(1643)" comes back as
        "643", "(1790)" as "790", "(1771)" as "171". The truncation still
        parses as a valid rating, so it competes with the correct read instead
        of being thrown out. Treating it as a vote *for* the longer value is
        safe in the one direction it is applied (never between two reads of
        the same length, so two genuinely different ratings cannot merge).
    """
    short, long_ = str(short), str(long_)
    if len(short) + 1 != len(long_):
        return False
    remaining = iter(long_)
    return all(digit in remaining for digit in short)


def combine_rating_votes(values, min_votes=RATING_MIN_VOTES):
    """ The rating that the reads agree on, or None if they don't.

        values: ratings read independently (different binarisations, different
        frames, or both); None entries are simply reads that found nothing.

        Requires min_votes agreeing reads and no runner-up level with them.
        Abstaining is the cheap failure here, so ties are not broken.
    """
    seen = [value for value in values if value is not None]
    if not seen:
        return None
    tally = {}
    for value in seen:
        # a truncated read is evidence for the full-length one, not against it
        full = next((other for other in seen if _is_dropped_digit(value, other)), value)
        tally[full] = tally.get(full, 0) + 1
    ranked = sorted(tally.items(), key=lambda item: -item[1])
    if ranked[0][1] < min_votes:
        return None
    if len(ranked) > 1 and ranked[1][1] == ranked[0][1]:
        return None
    return ranked[0][0]


def _rating_column_is_solo():
    """Whether the profile's rating crop is a Lichess-style rating column
    (rather than chess.com's whole username+rating row), so stray tokens next
    to the rating don't disqualify a single bare number."""
    if USE_CONFIG and chess_config is not None:
        try:
            return chess_config.get_site() == "lichess"
        except Exception:
            pass
    # Fallback coordinates are the original Lichess 1080p layout.
    return True


def _ocr_rating(processed_img):
    """ One tesseract pass over one prepared crop. """
    # Read word by word rather than treating the crop as one number:
    # int() on the whole string returned None for every chess.com game
    # (2026-07-25), because the line reads "squishypup (1453)".
    try:
        data = pytesseract.image_to_data(processed_img,
                                         output_type=pytesseract.Output.DICT,
                                         config='--oem 3 --psm 7')
    except Exception as e:
        print("Tesseract Error in capture_rating: {} \n".format(e))
        _save_rating_error_image(processed_img)
        return None
    return rating_from_words(
        zip(data['text'], (int(c) for c in data['conf'])),
        allow_extra_words=_rating_column_is_solo(),
    )


def _save_rating_error_image(processed_img):
    """ Keep the crop that broke tesseract, for debugging. """
    try:
        error_dir = "Error_files"
        if not os.path.exists(error_dir):
            os.makedirs(error_dir)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        error_filename = os.path.join(error_dir, f"tesseract_error_{timestamp}.png")
        cv2.imwrite(error_filename, processed_img)
        print(f"Saved error image to {error_filename}")
    except Exception as save_error:
        print(f"Could not save error image: {save_error}")


def read_rating(gray, min_votes=RATING_MIN_VOTES):
    """ Read a rating out of one already-captured, grayscale info row.

        Runs the binarisations in order and stops as soon as enough of them
        agree, so the usual case costs two tesseract passes and only a
        contested crop pays for the third.
    """
    votes = []
    for binary in _rating_binarisations(gray):
        votes.append(_ocr_rating(binary))
        decided = combine_rating_votes(votes, min_votes=min_votes)
        if decided is not None:
            return decided
    return None


def read_rating_once(gray):
    """ A single pass over the row, for a caller that already holds a read to
        corroborate and only needs a second opinion on it.

        Answers "what does this frame say", not "what is the rating" -- one
        pass can never meet the vote threshold on its own. Costs one tesseract
        call instead of two or three, which is what keeps the confirmation
        frames in capture_rating_agreed off the clock at game start.
    """
    for binary in _rating_binarisations(gray):
        val = _ocr_rating(binary)
        if val is not None:
            return val
    return None


def _crop_has_ink(gray):
    """Fast blank-crop guard: skip tesseract when a crop has no visible text."""
    if gray is None or gray.size == 0:
        return False
    background = float(np.median(gray))
    ink = np.abs(gray.astype(np.float32) - background) > 35.0
    return int(ink.sum()) >= 8


def _read_rating_crop(gray, single_pass=False):
    if not _crop_has_ink(gray):
        return None
    if single_pass:
        return read_rating_once(gray)
    # Run each binarisation at most once. If two agree, return immediately;
    # otherwise fall back to the first non-None candidate we already computed
    # (some tight Lichess rows only read on the upscaled pass, and
    # capture_rating_agreed still requires a second frame to confirm it).
    votes = []
    for binary in _rating_binarisations(gray):
        votes.append(_ocr_rating(binary))
        decided = combine_rating_votes(votes, min_votes=RATING_MIN_VOTES)
        if decided is not None:
            return decided
    return next((v for v in votes if v is not None), None)


def _rating_band_geometry(side):
    """Return (x, width, height, y_lo, y_hi) spanning the rating row's
    possible vertical positions for `side` across game states."""
    if USE_CONFIG and chess_config is not None:
        try:
            k1, k2 = (f"{side}_white", f"{side}_black")
            x1, y1, w1, h1 = chess_config.get_rating_position(k1)
            x2, y2, w2, h2 = chess_config.get_rating_position(k2)
            x = int(min(x1, x2))
            width = int(max(x1 + w1, x2 + w2) - x)
            height = int(max(h1, h2))
            y_lo = min(y1, y2)
            y_hi = max(y1 + h1, y2 + h2)
            if _rating_column_is_solo():
                # Lichess right-aligns the rating, so a rating delta or a
                # slightly different render can shift the digits left of the
                # narrow calibrated box (2404 +7 on the post-game panel sat
                # 13px left of it and was cut mid-number). Widen horizontally
                # and allow the full game-over row migration vertically; the
                # tight calibrated crop missed both.
                pad_left = int(round(width * 0.55))
                x = max(0, x - pad_left)
                width = width + pad_left
                margin = int(height * 2.5)
            else:
                margin = int(height * 1.2)
            return x, width, height, max(0, y_lo - margin), y_hi + margin
        except Exception:
            pass
    if side == 'own':
        y1, y2 = OWN_RATING_Y_WHITE, OWN_RATING_Y_BLACK
    else:
        y1, y2 = OPP_RATING_Y_WHITE, OPP_RATING_Y_BLACK
    height = RATING_HEIGHT
    margin = int(height * 1.2)
    y_lo = min(y1, y2) - margin
    return RATING_X, RATING_WIDTH, height, max(0, y_lo), max(y1, y2) + height + margin


_LAST_BAND_RECT = {}


def _capture_rating_rect(rect, single_pass=False):
    x, y, w, h = rect
    try:
        img = SCREEN_CAPTURE.capture((x, y, w, h)).copy()
    except Exception:
        return None
    if img is None or img.size == 0:
        return None
    gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    return _read_rating_crop(gray, single_pass=single_pass)


def _scan_rating_band(side, single_pass=False, deadline=None):
    """Locate the rating line anywhere in its vertical band and OCR it.

    Lichess shifts the player/rating row between start1, start2 and play
    layouts; a profile only stores two Y anchors, so one of the three states
    can sit between them (e.g. bottom rating y~624 when anchors are 638 and
    666). Find the text line from ink rows in the narrow rating column, centre
    a normal-height crop on it, and read that.

    `deadline` (time.monotonic()) bounds the scan so a missing/unreadable row
    cannot hold up the first move while the clock is running.
    """
    if deadline is not None and time.monotonic() >= deadline:
        return None
    x, width, height, y_lo, y_hi = _rating_band_geometry(side)
    band_h = max(1, int(y_hi - y_lo))
    try:
        band_img = SCREEN_CAPTURE.capture((x, y_lo, width, band_h)).copy()
    except Exception:
        return None
    if band_img is None or band_img.size == 0:
        return None
    band = band_img[:, :, :3]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    background = float(np.median(gray))
    ink = np.abs(gray.astype(np.float32) - background) > 35.0
    # Require more than a single dark pixel in a row: the right-panel border
    # is a 1px vertical line that spans the whole band and otherwise merges
    # every row into one giant "text" cluster.
    row_has_ink = ink.sum(axis=1) > 2
    rows = np.where(row_has_ink)[0]
    if rows.size == 0:
        return None
    clusters = []
    start = prev = int(rows[0])
    for r in rows[1:]:
        r = int(r)
        if r > prev + 3:
            clusters.append((start, prev))
            start = r
        prev = r
    clusters.append((start, prev))

    min_h = max(4, int(height * 0.2))
    max_h = max(min_h, int(height * 0.8))
    for a, b in clusters:
        if deadline is not None and time.monotonic() >= deadline:
            return None
        ch = b - a + 1
        if ch < min_h or ch > max_h:
            continue
        center = (y_lo + a + y_lo + b) / 2.0
        local_y = int(round(center - height / 2.0 - y_lo))
        local_y = max(0, min(band_img.shape[0] - height, local_y))
        crop = band_img[local_y:local_y + height, :, :3]
        if crop.size == 0:
            continue
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        value = _read_rating_crop(crop_gray, single_pass=single_pass)
        if value is not None:
            _LAST_BAND_RECT[side] = (x, int(y_lo + local_y), width, height)
            return value
    return None


def capture_rating(side, position, single_pass=False, deadline=None,
                   band_fallback=True):
    """
    Capture and recognize a chess rating from the screen using pytesseract

    Args:
        side (str): Either 'own' or 'opp'
        position (str): Either 'start' or 'playing'
        single_pass (bool): read the crop one way only, for a caller that is
            confirming a rating it already has (see capture_rating_agreed)
        deadline (float): optional time.monotonic() deadline for the slower
            band-scan fallback; the fixed crop is always tried first.
        band_fallback (bool): whether to run the dynamic vertical-band scan
            when the fixed crop misses; capture_rating_agreed turns this off
            for its individual fixed-layout tries and runs the band scan once.

    Returns:
        int: The recognized rating, or None if confidence is too low
    """
    # Determine Y coordinate based on arguments
    if side == 'own':
        if position == 'start':
            y_coord = OWN_RATING_Y_WHITE
        elif position == 'playing':
            y_coord = OWN_RATING_Y_BLACK
        else:
            raise ValueError("position must be 'start' or 'playing'")
    elif side == 'opp':
        if position == 'start':
            y_coord = OPP_RATING_Y_WHITE
        elif position == 'playing':
            y_coord = OPP_RATING_Y_BLACK
        else:
            raise ValueError("position must be 'start' or 'playing'")
    else:
        raise ValueError("side must be 'own' or 'opp'")
    
    # Capture screenshot. Use the widened horizontal portion of the band for
    # Lichess profiles so right-alignment shifts (rating delta appended,
    # slightly different render) don't clip the first digit.
    gx, gw, gh, _, _ = _rating_band_geometry(side)
    rating_img = SCREEN_CAPTURE.capture((gx, y_coord, gw, gh)).copy()

    img = rating_img[:,:,:3]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    value = _read_rating_crop(gray, single_pass=single_pass)
    if value is not None:
        return value
    if not band_fallback:
        return None
    if deadline is not None and time.monotonic() >= deadline:
        return None
    return _scan_rating_band(side, single_pass=single_pass, deadline=deadline)


def capture_rating_agreed(side, attempts=RATING_AGREEMENT_ATTEMPTS,
                          delay=RATING_AGREEMENT_DELAY, deadline=None):
    """ A rating trusted enough to pace a whole game by.

        The rating is read once, at game start, and cached for the rest of the
        game -- so a single bad frame is not a blip, it is a standing bias on
        every move time (decision_logic scales think time by the rating gap).
        One frame is therefore not enough: sample several and only return a
        value the frames agree on.

        Returns the agreed rating, or None if the reads never settle. None is
        the safe outcome: the engine skips the rating factor without it.
    """
    values = []
    # Remember which layout/rect produced the first read so confirmation frames
    # re-read that exact spot first instead of paying for missed crops again.
    winning_pos = None
    winning_band_rect = None
    for attempt in range(attempts):
        if deadline is not None and time.monotonic() >= deadline:
            break
        if attempt:
            # a fresh frame, in case the first caught the row mid-render
            time.sleep(delay)
        # Read the first frame every way we know; once there is a value on the
        # table later frames only have to second it, and one pass does that.
        # A clean game start therefore costs three tesseract calls per side,
        # which matters because our clock is already running here.
        single_pass = bool(values) and values[-1] is not None
        value = None
        if winning_band_rect is not None:
            value = _capture_rating_rect(winning_band_rect, single_pass=single_pass)
        if value is None:
            pos_order = (
                (winning_pos, "playing" if winning_pos == "start" else "start")
                if winning_pos is not None
                else ("start", "playing")
            )
            for pos in pos_order:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                value = capture_rating(side, pos, single_pass=single_pass,
                                       deadline=deadline, band_fallback=False)
                if value is not None:
                    winning_pos = pos
                    winning_band_rect = None
                    break
        if value is None:
            # Both fixed-layout crops missed; scan the vertical band once
            # (not twice, once per position) to find the shifted row.
            if deadline is not None and time.monotonic() >= deadline:
                break
            _LAST_BAND_RECT.pop(side, None)
            value = _scan_rating_band(side, single_pass=single_pass,
                                      deadline=deadline)
            if value is not None and side in _LAST_BAND_RECT:
                winning_band_rect = _LAST_BAND_RECT[side]
        values.append(value)
        decided = combine_rating_votes(values)
        if decided is not None:
            return decided
    return None

if __name__ == "__main__":
    time.sleep(5)
    
    start = time.time()
    
    board_img = capture_board()
    top_clock_img = capture_top_clock()
    bot_clock_img = capture_bottom_clock()
    w_notation_img = capture_white_notation()

    our_turn = is_our_turn_from_clock(bot_clock_img)
    white_turn = is_white_turn_from_notation(w_notation_img)

    if our_turn == white_turn:
        bottom = "w"
    else:
        bottom = "b"

    our_time = read_clock(bot_clock_img)
    opp_time = read_clock(top_clock_img)
    
    fen = get_fen_from_image(board_img, bottom=bottom, turn=white_turn)    
    end = time.time()
    print(fen)
    print(chess.Board(fen))
    print(end-start)
    
    plt.imshow(board_img)