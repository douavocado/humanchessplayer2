#!/usr/bin/env python3
"""
Offline Fitting Module

Fits calibration from saved screenshots instead of live capture.
Useful for:
- Capturing rare game states (stalemate, etc.)
- Calibrating on a different machine than where screenshots were taken
- Re-running calibration without an active game
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List, Tuple, Any
import json
import re

from .utils import (
    load_image,
    get_screenshots_directory,
    remove_background_colours,
    get_output_directory,
    ensure_directory,
)
from .board_detector import BoardDetector
from .clock_detector import ClockDetector
from .coordinate_calculator import CoordinateCalculator
from .visualiser import CalibrationVisualiser
from .config import DEFAULT_SITE, save_config
from .template_extractor import TemplateExtractor
from .colour_extractor import extract_colour_scheme


def _detect_digit_positions_otsu(clock_image: np.ndarray) -> Optional[Dict[str, float]]:
    """
    Theme-agnostic (light-on-dark and dark-on-light) digit position detector
    supporting both 4-digit (``MM:SS``) and 3-digit (``M:SS``) clocks such as
    chess.com's dark/active clocks.

    Anchors on the colon when present so any leading status icon (e.g.
    chess.com's active-clock stopwatch glyph) is excluded by position.
    Returns fractional ``d1..d4`` (for 4-digit clocks) or ``d2..d4`` (for
    3-digit clocks), or ``None`` if no valid clock layout is found.
    """
    gray = (
        cv2.cvtColor(clock_image, cv2.COLOR_BGR2GRAY)
        if clock_image.ndim == 3
        else clock_image.copy()
    )
    if gray.size == 0 or gray.ndim != 2:
        return None

    img_height, img_width = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Ensure foreground glyphs are white (255) on black (0) regardless of theme
    if float(np.mean(binary)) > 127.0:
        binary = 255 - binary

    col_sums = (binary > 0).sum(axis=0)
    content = col_sums > 1
    padded = np.concatenate(([False], content, [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]

    runs = []
    for s, e in zip(starts, ends):
        w = int(e - s)
        if w < 2:
            continue
        ys = np.where(binary[:, s:e] > 0)[0]
        if ys.size == 0:
            continue
        span_h = int(ys.max() - ys.min() + 1)
        max_col = int(col_sums[s:e].max())
        runs.append((int(s), int(e), w, span_h, max_col))

    if len(runs) < 3:
        return None

    # Digit-sized runs: tall enough to be a numeral and not a merged blob
    min_digit_h = max(6, int(img_height * 0.35))
    max_digit_w = max(12, int(img_height * 0.95))
    digit_runs = [r for r in runs if r[3] >= min_digit_h and 3 <= r[2] <= max_digit_w]

    # Colon candidates: narrow, low-ink runs with >=1 digit left and >=2 digits right
    max_colon_w = max(6, int(img_height * 0.28))
    colon = None
    for r in runs:
        s, e, w, _span_h, max_col = r
        if w > max_colon_w or max_col > int(img_height * 0.45):
            continue
        left_digits = [d for d in digit_runs if d[1] <= s]
        right_digits = [d for d in digit_runs if d[0] >= e]
        if len(left_digits) >= 1 and len(right_digits) >= 2:
            colon = r
            break

    padding_left = 1
    padding_right = 1

    def to_fraction(start: int, end: int):
        s = max(0, start - padding_left)
        e = min(img_width, end + padding_right)
        return s / img_width, e / img_width

    if colon is not None:
        left_digits = [d for d in digit_runs if d[1] <= colon[0]]
        right_digits = [d for d in digit_runs if d[0] >= colon[1]]
        d2 = left_digits[-1]
        d3, d4 = right_digits[0], right_digits[1]
        result = {}
        if len(left_digits) >= 2:
            cand_d1 = left_digits[-2]
            gap = d2[0] - cand_d1[1]
            # Only treat the run before d2 as d1 if it sits at digit spacing
            # (not a separated stopwatch icon further left in the chip)
            typical_w = max(d2[2], d3[2], d4[2])
            if gap <= typical_w * 0.65 and cand_d1[2] <= typical_w * 1.4:
                f1 = to_fraction(cand_d1[0], cand_d1[1])
                result['d1_start'], result['d1_end'] = f1[0], f1[1]
        f2 = to_fraction(d2[0], d2[1])
        f3 = to_fraction(d3[0], d3[1])
        f4 = to_fraction(d4[0], d4[1])
        result.update({
            'd2_start': f2[0], 'd2_end': f2[1],
            'd3_start': f3[0], 'd3_end': f3[1],
            'd4_start': f4[0], 'd4_end': f4[1],
        })
        return result

    if len(digit_runs) == 3:
        f2 = to_fraction(digit_runs[0][0], digit_runs[0][1])
        f3 = to_fraction(digit_runs[1][0], digit_runs[1][1])
        f4 = to_fraction(digit_runs[2][0], digit_runs[2][1])
        return {
            'd2_start': f2[0], 'd2_end': f2[1],
            'd3_start': f3[0], 'd3_end': f3[1],
            'd4_start': f4[0], 'd4_end': f4[1],
        }
    if len(digit_runs) >= 4:
        # Take the rightmost 4 digit runs so any leading icon is skipped
        sel = digit_runs[-4:]
        f1 = to_fraction(sel[0][0], sel[0][1])
        f2 = to_fraction(sel[1][0], sel[1][1])
        f3 = to_fraction(sel[2][0], sel[2][1])
        f4 = to_fraction(sel[3][0], sel[3][1])
        return {
            'd1_start': f1[0], 'd1_end': f1[1],
            'd2_start': f2[0], 'd2_end': f2[1],
            'd3_start': f3[0], 'd3_end': f3[1],
            'd4_start': f4[0], 'd4_end': f4[1],
        }
    return None


def detect_digit_positions(clock_image: np.ndarray) -> Optional[Dict[str, float]]:
    """
    Detect digit positions within a clock image.
    
    Analyses the clock to find where the time digits (MM:SS or M:SS) are
    located, returning positions as fractions of clock width for resolution
    independence.
    
    Args:
        clock_image: BGR or grayscale clock image
        
    Returns:
        Dictionary with d1_start..d4_end (or d2_start..d4_end for 3-digit
        M:SS clocks) as fractions of width (0.0 to 1.0), or None if detection
        failed.
    """
    if clock_image is None:
        return None
    
    # Convert to grayscale and process
    if clock_image.ndim == 3:
        processed = remove_background_colours(clock_image, thresh=1.6).astype(np.uint8)
    else:
        processed = clock_image.copy()
    
    if processed.size == 0 or processed.ndim != 2:
        return None
    
    img_height, img_width = processed.shape
    
    # Find dark content (digits are dark on light background)
    dark_mask = processed < 128
    col_sums = dark_mask.sum(axis=0)
    
    # Find content regions
    threshold = 2
    content = col_sums > threshold
    transitions = np.where(np.diff(content.astype(int)) != 0)[0]
    
    if len(transitions) < 6:
        return _detect_digit_positions_otsu(clock_image)
    
    # Extract and split regions (handle "1:" being detected as single region)
    raw_regions = []
    for i in range(0, len(transitions) - 1, 2):
        start = transitions[i] + 1
        end = transitions[i + 1] + 1 if i + 1 < len(transitions) else img_width
        if end - start > 3:
            raw_regions.append((start, end))
    
    # Split regions where there's a big jump in column sums (digit vs colon)
    regions = []
    for start, end in raw_regions:
        region_sums = col_sums[start:end]
        if len(region_sums) == 0:
            continue
        
        max_sum = region_sums.max()
        min_sum = region_sums[region_sums > 0].min() if (region_sums > 0).any() else 0
        
        if max_sum > 20 and min_sum < 10 and max_sum > 3 * min_sum:
            # Split thin digit from colon/decimal
            for j in range(len(region_sums) - 1):
                if region_sums[j] < 10 and region_sums[j+1] > 20:
                    regions.append((start, start + j + 1))
                    regions.append((start + j + 1, end))
                    break
            else:
                regions.append((start, end))
        else:
            regions.append((start, end))
    
    # Filter for digit-sized regions
    digit_regions = []
    for start, end in regions:
        width = end - start
        if width < 3:
            continue
        avg_col_sum = col_sums[start:end].mean()
        if width >= 6 and avg_col_sum < 25:
            digit_regions.append((start, end))
    
    if len(digit_regions) < 4:
        return _detect_digit_positions_otsu(clock_image)

    # Guard against a leading status icon (e.g. chess.com's active-clock
    # stopwatch glyph) being mistaken for d1: real MM digits sit tightly
    # adjacent, whereas an icon sits further left with a wide gap before d2.
    d1_d2_gap = digit_regions[1][0] - digit_regions[0][1]
    typical_digit_w = max(
        digit_regions[1][1] - digit_regions[1][0],
        digit_regions[2][1] - digit_regions[2][0],
        digit_regions[3][1] - digit_regions[3][0],
    )
    if d1_d2_gap > typical_digit_w * 0.65:
        return _detect_digit_positions_otsu(clock_image)
    
    # Add small padding and convert to fractions
    padding_left = 1
    padding_right = 1
    
    def to_fraction(start, end):
        s = max(0, start - padding_left)
        e = min(img_width, end + padding_right)
        return s / img_width, e / img_width
    
    d1_frac = to_fraction(digit_regions[0][0], digit_regions[0][1])
    d2_frac = to_fraction(digit_regions[1][0], digit_regions[1][1])
    d3_frac = to_fraction(digit_regions[2][0], digit_regions[2][1])
    d4_frac = to_fraction(digit_regions[3][0], digit_regions[3][1])
    
    return {
        'd1_start': d1_frac[0], 'd1_end': d1_frac[1],
        'd2_start': d2_frac[0], 'd2_end': d2_frac[1],
        'd3_start': d3_frac[0], 'd3_end': d3_frac[1],
        'd4_start': d4_frac[0], 'd4_end': d4_frac[1]
    }


class OfflineFitter:
    """
    Fits calibration from saved screenshots.
    
    Supports multiple screenshots with different game states,
    combining them into a single comprehensive configuration.
    
    Can also extract templates and colours for complete profile calibration.
    """
    
    def __init__(self, screenshots_dir: Optional[Path] = None, profile_name: Optional[str] = None,
                 site: Optional[str] = None):
        """
        Initialise offline fitter.

        Args:
            screenshots_dir: Directory containing screenshots.
                           If None, uses default location.
            profile_name: Name of the profile for template storage.
                         If None, templates go to generic location.
            site: Which site the screenshots came from. Recorded in
                  calibration_info so ChessConfig.get_site() has a source
                  other than a hand-edited file, and used for the few
                  coordinates whose layout is site-specific.
        """
        if screenshots_dir is None:
            screenshots_dir = get_screenshots_directory()
        self.screenshots_dir = Path(screenshots_dir)
        self.profile_name = profile_name
        self.site = site or DEFAULT_SITE

        self.board_detector = BoardDetector()
        self.clock_detector = ClockDetector()
        self.calculator = CoordinateCalculator(site=self.site)
        
        # Template extractor for the profile
        if profile_name:
            template_dir = Path(__file__).parent / "templates" / profile_name
        else:
            template_dir = Path(__file__).parent / "templates"
        self.template_extractor = TemplateExtractor(template_dir)
    
    def fit_from_screenshots(self, 
                            screenshot_paths: Optional[List[str]] = None,
                            state_hints: Optional[Dict[str, str]] = None,
                            visualise: bool = False,
                            output_root: Optional[Path] = None) -> Optional[Dict]:
        """
        Fit calibration from multiple screenshots.
        
        Args:
            screenshot_paths: List of paths to screenshots.
                            If None, uses all images in screenshots_dir.
            state_hints: Optional mapping of filename to state hint.
                        e.g., {'screenshot_001.png': 'play', 'screenshot_002.png': 'start1'}
            visualise: Whether to save visualisations per screenshot.
            output_root: Optional root directory for visualisations.
        
        Returns:
            Complete calibration configuration, or None if failed.
        """
        base_output_dir: Optional[Path] = None
        if visualise:
            base_output_dir = Path(output_root) if output_root else Path(get_output_directory())
            ensure_directory(base_output_dir)
        
        # Get screenshot paths
        if screenshot_paths is None:
            screenshot_paths = self._find_screenshots()
        
        if not screenshot_paths:
            print("No screenshots found")
            return None
        
        print(f"Found {len(screenshot_paths)} screenshots")
        
        # Process clean live-board states (start*, play*) before end* states
        # when locking the board geometry: on chess.com, end* frames carry a
        # dark result modal (and sometimes ads) over the board that can distort
        # BoardDetector's size estimate if processed first alphabetically.
        def _board_priority(p: str) -> tuple:
            hint = self._extract_state_from_filename(Path(p).name) or ""
            if hint.startswith("start"):
                rank = 0
            elif hint.startswith("play"):
                rank = 1
            elif hint.startswith("end"):
                rank = 3
            else:
                rank = 2
            return (rank, p)

        screenshot_paths = sorted(screenshot_paths, key=_board_priority)

        # Process each screenshot
        all_detections = []
        board_detection = None
        
        for path in screenshot_paths:
            print(f"\nProcessing: {Path(path).name}")
            
            # Load image
            image = load_image(path)
            if image is None:
                print(f"  Failed to load image")
                continue
            
            # Detect board (use first successful detection)
            if board_detection is None:
                board_detection = self.board_detector.detect(image)
                if board_detection:
                    print(f"  Board detected: ({board_detection['x']}, {board_detection['y']}) "
                          f"size={board_detection['size']} conf={board_detection['confidence']:.2f}")
            
            if board_detection is None:
                print(f"  Skipping (no board detected)")
                continue
            
            # Detect clocks
            self.clock_detector.set_board(board_detection)
            clock_detection = self.clock_detector.detect(image)
            
            if clock_detection:
                # Get state hint from filename or provided hints
                filename = Path(path).name
                state_hint = None
                
                if state_hints and filename in state_hints:
                    state_hint = state_hints[filename]
                else:
                    state_hint = self._extract_state_from_filename(filename)
                
                all_detections.append({
                    'path': path,
                    'image': image,
                    'board': board_detection,
                    'clocks': clock_detection,
                    'state_hint': state_hint
                })
                
                print(f"  Clocks detected: {clock_detection['detection_count']} positions")
                if state_hint:
                    print(f"  State hint: {state_hint}")

                # Optional visualisations per screenshot/state
                if visualise and base_output_dir:
                    # Build coordinates for overlays, using state_hint to relabel clocks
                    coords_for_vis, relabelled_clocks = self._build_coordinates_for_visualisation(
                        board_detection, clock_detection, state_hint
                    )
                    state_name = state_hint or "unknown"
                    shot_dir = base_output_dir / state_name / Path(path).stem
                    ensure_directory(shot_dir)
                    visualiser = CalibrationVisualiser(shot_dir)
                    # Pass relabelled clocks so visualiser shows correct state labels
                    visualiser.visualise_all(image, board_detection, relabelled_clocks, coords_for_vis)
                    print(f"  Visualisation saved to: {visualiser.get_output_dir()}")
            else:
                print(f"  No clocks detected")
        
        if not all_detections:
            print("\nNo valid detections from any screenshot")
            return None
        
        # Combine detections
        combined = self._combine_detections(all_detections, board_detection)
        
        return combined

    def _build_coordinates_for_visualisation(
        self,
        board_detection: Dict,
        clock_detection: Optional[Dict],
        state_hint: Optional[str] = None
    ) -> Tuple[Optional[Dict], Optional[Dict]]:
        """
        Build coordinates for visual overlays without affecting the combined fit.
        
        If state_hint is provided, relabels the detected 'play' clocks to the
        appropriate state and only includes states from that family.
        
        Returns:
            (coordinates, relabelled_clock_detection) tuple
        """
        if board_detection is None:
            return None, None

        # Determine which state family we're in based on state_hint
        if state_hint:
            if state_hint.startswith('start'):
                state_family = 'start'
                family_states = ['start1', 'start2']
            elif state_hint.startswith('end'):
                state_family = 'end'
                family_states = ['end1', 'end2', 'end3']
            else:
                state_family = 'play'
                family_states = ['play']
        else:
            state_family = None
            family_states = None

        # If we have a state_hint, relabel detected 'play' clocks to that state
        if state_hint and clock_detection:
            relabelled_detection = {'detection_count': clock_detection.get('detection_count', 0)}
            if 'clock_x' in clock_detection:
                relabelled_detection['clock_x'] = clock_detection['clock_x']
            
            for clock_type in ['bottom_clock', 'top_clock']:
                if clock_type in clock_detection:
                    relabelled_detection[clock_type] = {}
                    for state, coords in clock_detection[clock_type].items():
                        # Relabel 'play' to the state_hint
                        new_state = state_hint if state == 'play' else state
                        relabelled_detection[clock_type][new_state] = coords
            
            clock_detection_to_use = relabelled_detection
        else:
            clock_detection_to_use = clock_detection

        self.calculator.set_board(board_detection)
        self.calculator.set_clocks(clock_detection_to_use)
        coordinates = self.calculator.calculate_all()

        # Only include clocks from the relevant state family
        if family_states:
            for clock_type in ['bottom_clock', 'top_clock']:
                if clock_type in coordinates:
                    # Filter to only family states
                    filtered = {s: c for s, c in coordinates[clock_type].items() 
                               if s in family_states}
                    coordinates[clock_type] = filtered

        return coordinates, clock_detection_to_use
    
    def _load_ground_truth(self, screenshot_path: str) -> Dict[str, Any]:
        """
        Load ground truth data from a corresponding _fen.txt file.
        Format:
          Line 1: FEN
          Line 2: top:SECONDS
          Line 3: bottom:SECONDS
          Line 4: result:white_win|black_win|draw (optional)
          Line 5: move:e2e4 (optional)
        """
        path = Path(screenshot_path)
        gt_file = path.parent / f"{path.stem}_fen.txt"
        
        gt = {'fen': None, 'top_time': None, 'bottom_time': None, 'result': None, 'move': None, 'side': None}
        
        if gt_file.exists():
            try:
                lines = gt_file.read_text().splitlines()
                if len(lines) >= 1:
                    gt['fen'] = lines[0].strip()
                
                for line in lines[1:]:
                    line = line.strip().lower()
                    if line.startswith('top:'):
                        gt['top_time'] = int(line.split(':')[1].strip())
                    elif line.startswith('bottom:'):
                        gt['bottom_time'] = int(line.split(':')[1].strip())
                    elif line.startswith('result:'):
                        gt['result'] = line.split(':')[1].strip()
                    elif line.startswith('move:'):
                        gt['move'] = line.split(':')[1].strip()
                    elif line.startswith('side:'):
                        gt['side'] = line.split(':')[1].strip()
            except Exception as e:
                print(f"  Warning: Error loading ground truth from {gt_file.name}: {e}")
                
        return gt

    def _find_screenshots(self) -> List[str]:
        """Find all screenshot files in the screenshots directory."""
        if not self.screenshots_dir.exists():
            return []
        
        extensions = ['.png', '.jpg', '.jpeg']
        screenshots = []
        
        for ext in extensions:
            screenshots.extend(self.screenshots_dir.glob(f'*{ext}'))
            screenshots.extend(self.screenshots_dir.glob(f'*{ext.upper()}'))
        
        return sorted([str(p) for p in screenshots])
    
    def _extract_state_from_filename(self, filename: str) -> Optional[str]:
        """
        Extract game state hint from filename.
        """
        states = ['play', 'start1', 'start2', 'end1', 'end2', 'end3',
                  'start', 'end', 'resign', 'draw', 'stalemate', 'checkmate',
                  'white_win', 'black_win', 'whitewin', 'blackwin']
        
        filename_lower = filename.lower()
        
        for state in states:
            if state in filename_lower:
                if state == 'start':
                    return 'start1'
                elif state in ['end', 'resign', 'stalemate', 'checkmate']:
                    return 'end1'
                elif state in ['white_win', 'whitewin']:
                    return 'white_win'
                elif state in ['black_win', 'blackwin']:
                    return 'black_win'
                elif state == 'draw':
                    return 'draw'
                else:
                    return state
        
        return None
    
    def _combine_detections(self, detections: List[Dict],
                           board_detection: Dict) -> Dict:
        """
        Combine multiple screenshot detections into single config using
        state-aware grouping (start*, play, end*).
        """
        self.calculator.set_board(board_detection)

        def tighten_clock_vertical(x: int, y: int, w: int, h: int, dets=None):
            """
            Tighten a clock box vertically to the digit content.

            Uses the median of content bounds across the given detections (all
            detections if not specified): a single frame can under-detect thin
            glyph rows (clipping the digits) or binarize background noise
            (inflating the box), but the typical frame gets it right.
            Pads with a small margin.
            """
            starts, ends = [], []
            try:
                for det in (dets if dets is not None else detections):
                    img = det.get('image')
                    if img is None:
                        continue
                    crop = img[y:y + h, x:x + w]
                    if crop.size == 0:
                        continue
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                    if np.mean(binary) > 127:
                        binary = 255 - binary
                    h_sums = np.sum(binary > 0, axis=1)
                    content = h_sums > (binary.shape[1] * 0.05)
                    # The box can also catch slivers of the username text above
                    # and panel borders below: keep only the largest contiguous
                    # content block, which is the digit row.
                    best_run = None
                    run_start = None
                    for i, on in enumerate(list(content) + [False]):
                        if on and run_start is None:
                            run_start = i
                        elif not on and run_start is not None:
                            if best_run is None or (i - run_start) > (best_run[1] - best_run[0]):
                                best_run = (run_start, i - 1)
                            run_start = None
                    if best_run is not None:
                        starts.append(int(best_run[0]))
                        ends.append(int(best_run[1]))
            except Exception:
                pass
            if not starts:
                return y, h
            margin = 3
            v_start = int(np.median(starts))
            v_end = int(np.median(ends))
            y_final = y + v_start - margin
            h_final = (v_end - v_start + 1) + 2 * margin
            return y_final, h_final

        def collect_positions(clock_type: str, labels: List[str], k_clusters: int = 1):
            """
            Collect clock positions for a state family and optionally cluster them.
            Labels length should match k_clusters when k_clusters > 1.
            """
            # Gather raw detections that match the state family, keeping a
            # reference to the source detection so tightening only inspects
            # frames that actually show this clock state
            samples = []
            for det in detections:
                clocks = det['clocks']
                hint = det.get('state_hint')
                if clock_type not in clocks:
                    continue
                for state_name, coords in clocks[clock_type].items():
                    actual_state = hint if hint and state_name == 'play' else state_name
                    if any(actual_state.startswith(prefix.rstrip('123')) for prefix in labels):
                        samples.append((coords, det))
            if not samples:
                return {}

            def fit_group(group):
                coords_list = [s[0] for s in group]
                dets = [s[1] for s in group]
                x = int(np.mean([c['x'] for c in coords_list]))
                y = int(np.mean([c['y'] for c in coords_list]))
                w = int(np.mean([c.get('width', 147) for c in coords_list]))
                h = int(np.mean([c.get('height', 44) for c in coords_list]))
                # STRICT FITTING: Tighten vertical coordinates to the actual digits
                y_final, h_final = tighten_clock_vertical(x, y, w, h, dets=dets)
                return {'x': x, 'y': y_final, 'width': w, 'height': h_final}

            if k_clusters == 1:
                return {labels[0]: fit_group(samples)}

            # Cluster by y position: split sorted samples where consecutive
            # y values jump, so each cluster is one true clock position
            # (equal-size splitting mixes states when counts are uneven)
            samples_sorted = sorted(samples, key=lambda s: (s[0]['y'], s[0]['x']))
            clusters = [[samples_sorted[0]]]
            for sample in samples_sorted[1:]:
                if sample[0]['y'] - clusters[-1][-1][0]['y'] > 12:
                    clusters.append([sample])
                else:
                    clusters[-1].append(sample)

            # If more clusters than labels, keep the best-supported ones
            if len(clusters) > len(labels):
                clusters = sorted(clusters, key=len, reverse=True)[:len(labels)]
                clusters = sorted(clusters, key=lambda g: g[0][0]['y'])

            clustered = {}
            for i, group in enumerate(clusters):
                if i >= len(labels) or not group:
                    continue
                clustered[labels[i]] = fit_group(group)
            return clustered

        def build_clock_dict(clock_type: str):
            # Play: single average
            play_pos = collect_positions(clock_type, ['play'], k_clusters=1)
            # Start: two clusters
            start_pos = collect_positions(clock_type, ['start1', 'start2'], k_clusters=2)
            # End: three clusters
            end_pos = collect_positions(clock_type, ['end1', 'end2', 'end3'], k_clusters=3)
            combined = {}
            combined.update(play_pos)
            combined.update(start_pos)
            combined.update(end_pos)
            return combined

        # Build clocks with grouping
        bottom_clocks = build_clock_dict('bottom_clock')
        top_clocks = build_clock_dict('top_clock')

        clock_x_vals = []
        for det in detections:
            if 'clock_x' in det['clocks']:
                clock_x_vals.append(det['clocks']['clock_x'])
        clock_x = int(np.mean(clock_x_vals)) if clock_x_vals else (board_detection['x'] + board_detection['size'] + 29)

        combined_clocks = {
            'bottom_clock': bottom_clocks,
            'top_clock': top_clocks,
            'clock_x': clock_x,
            'detection_count': len(bottom_clocks) + len(top_clocks)
        }

        self.calculator.set_clocks(combined_clocks)
        coordinates = self.calculator.calculate_all()

        # Refine Lichess result_region and rating boxes directly from the
        # captured screenshots: on Lichess the right-hand card has a fixed
        # ~400px CSS width rather than scaling linearly with board size, so
        # the scaled heuristic can miss the centred score line ("1-0"/"0-1")
        # and right-aligned ratings on 1080p viewports.
        if self.site == "lichess":
            self._refine_lichess_panel_regions(detections, coordinates, clock_x)
        elif self.site == "chess_com":
            self._refine_chess_com_resign_button(detections, coordinates, board_detection)

        # Estimate missing states to fill gaps
        estimated_clocks = self.calculator.estimate_missing_clock_states(combined_clocks)
        for clock_type in ['bottom_clock', 'top_clock']:
            if clock_type in estimated_clocks:
                if clock_type not in coordinates:
                    coordinates[clock_type] = {}
                play_box = coordinates[clock_type].get('play')
                end1_box = coordinates[clock_type].get('end1')
                for state, coords in estimated_clocks[clock_type].items():
                    if state not in coordinates[clock_type]:
                        # Don't let an estimated end* box overlap the play clock
                        # (e.g. ref_bottom_offsets['end2'] = +5px sits right on
                        # top of play and causes 100% false game-end triggers).
                        if (
                            state.startswith('end')
                            and play_box is not None
                            and end1_box is not None
                            and abs(coords['y'] - play_box['y']) < play_box['height']
                        ):
                            coordinates[clock_type][state] = {**end1_box, 'estimated': True}
                        else:
                            coordinates[clock_type][state] = coords

        config = {
            'calibration_info': {
                'method': 'offline_fitting',
                'screenshots_used': len(detections),
                'board_confidence': board_detection.get('confidence', 0),
                'clock_states_detected': list(bottom_clocks.keys()) + list(top_clocks.keys()),
                'site': self.site
            },
            'coordinates': coordinates
        }

        digit_positions = self._detect_digit_positions_from_detections(detections, coordinates)
        if digit_positions:
            config['digit_positions'] = digit_positions
            print(f"✓ Digit positions calibrated")
        else:
            print("⚠ Could not calibrate digit positions, will use fallback")

        board_width = board_detection.get('size', 848)
        piece_size = board_width // 8
        config['template_info'] = {
            'piece_size': piece_size,
            'digit_size': [30, 44],
        }

        return config

    def _refine_chess_com_resign_button(
        self,
        detections: List[Dict],
        coordinates: Dict,
        board_detection: Dict,
    ) -> None:
        """Locate chess.com's bottom-right Resign/Abort button via OCR across play frames."""
        try:
            import pytesseract
        except ImportError:
            return

        bx = int(board_detection['x'])
        by = int(board_detection['y'])
        bsize = int(board_detection['size'])
        boxes = []
        for det in detections:
            if (det.get('state_hint') or '') != 'play':
                continue
            img = det.get('image')
            if img is None:
                continue
            x0 = max(0, bx + bsize)
            x1 = min(img.shape[1], bx + bsize + int(bsize * 0.6))
            y0 = max(0, by + int(bsize * 0.92))
            y1 = min(img.shape[0], by + int(bsize * 1.15))
            strip = img[y0:y1, x0:x1]
            if strip.size == 0:
                continue
            try:
                gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
                if float(np.mean(gray)) < 127.0:
                    gray = 255 - gray
                data = pytesseract.image_to_data(
                    gray, config="--psm 6", output_type=pytesseract.Output.DICT)
            except Exception:
                continue
            for i, raw in enumerate(data.get('text', [])):
                tok = raw.strip().lower()
                if tok in ('resign', 'abort'):
                    rx = x0 + int(data['left'][i])
                    ry = y0 + int(data['top'][i])
                    rw = int(data['width'][i])
                    rh = int(data['height'][i])
                    boxes.append((rx, ry, rw, rh))
        if boxes:
            # Pad left slightly to include the flag icon beside the text label
            rx = int(np.median([b[0] for b in boxes])) - 20
            ry = int(np.median([b[1] for b in boxes])) - 10
            rw = int(np.median([b[2] for b in boxes])) + 26
            rh = int(np.median([b[3] for b in boxes])) + 20
            coordinates['resign_button'] = {
                'x': max(0, rx),
                'y': max(0, ry),
                'width': rw,
                'height': rh,
            }
            print(
                f"✓ Refined chess.com resign_button from {len(boxes)} play frame(s): "
                f"({rx}, {ry}, {rw}x{rh})"
            )

    def _refine_lichess_panel_regions(
        self,
        detections: List[Dict],
        coordinates: Dict,
        clock_x: int,
    ) -> None:
        """Refine Lichess ``result_region`` and ``rating`` boxes from real pixels.

        Leaves ``coordinates`` unchanged if no matching text/card is found.
        """
        try:
            import pytesseract
        except ImportError:
            return

        board = coordinates.get('board', {})
        if not board:
            return
        panel_x0 = max(0, clock_x - 10)
        score_re = re.compile(r"^(?:1\s*[-–—]\s*0|0\s*[-–—]\s*1|1/2\s*[-–—]\s*1/2|½\s*[-–—]\s*½)$")

        # 1. Locate actual score line ("1-0" / "0-1" / "1/2-1/2") on end* frames
        score_boxes = []
        top_end = coordinates.get('top_clock', {}).get('end1') or coordinates.get('top_clock', {}).get('play')
        bot_end = coordinates.get('bottom_clock', {}).get('end1') or coordinates.get('bottom_clock', {}).get('play')
        if top_end and bot_end:
            y0 = top_end['y'] + top_end['height']
            y1 = bot_end['y']
            for det in detections:
                hint = (det.get('state_hint') or '').lower()
                if not any(k in hint for k in ('end', 'white_win', 'black_win', 'draw')):
                    continue
                img = det.get('image')
                if img is None or y1 <= y0 + 20:
                    continue
                panel_x1 = min(img.shape[1], clock_x + 480)
                crop = img[y0:y1, panel_x0:panel_x1]
                if crop.size == 0:
                    continue
                try:
                    data = pytesseract.image_to_data(crop, output_type=pytesseract.Output.DICT)
                except Exception:
                    continue
                for i, txt in enumerate(data.get('text', [])):
                    s = txt.strip()
                    if s and score_re.match(s):
                        lx = data['left'][i] + panel_x0
                        ly = data['top'][i] + y0
                        lw = data['width'][i]
                        lh = data['height'][i]
                        if lw >= 10 and lh >= 6:
                            score_boxes.append((lx, ly, lw, lh))
                            break

        if score_boxes and 'result_region' in coordinates:
            cx = int(np.median([b[0] + b[2] / 2 for b in score_boxes]))
            cy = int(np.median([b[1] + b[3] / 2 for b in score_boxes]))
            med_h = int(np.median([b[3] for b in score_boxes]))
            rw = coordinates['result_region']['width']
            rh = max(coordinates['result_region']['height'], med_h + 4)
            coordinates['result_region'] = {
                'x': max(0, cx - rw // 2),
                'y': max(0, cy - rh // 2),
                'width': rw,
                'height': rh,
            }
            print(
                f"✓ Refined result_region from {len(score_boxes)} ending(s): "
                f"{coordinates['result_region']}"
            )

        # 2. Locate right-aligned 3-4 digit ratings on play and start frames
        top_play = coordinates.get('top_clock', {}).get('play')
        bot_play = coordinates.get('bottom_clock', {}).get('play')
        if top_play and bot_play and 'rating' in coordinates:
            rating_re = re.compile(r"^\d{3,4}$")

            def _scan_rating_boxes(frame_dets, top_y_band, bot_y_band):
                t_boxes, b_boxes = [], []
                for det in frame_dets:
                    img = det.get('image')
                    if img is None:
                        continue
                    panel_x1 = min(img.shape[1], clock_x + 480)
                    for (by0, by1), acc in ((top_y_band, t_boxes), (bot_y_band, b_boxes)):
                        if by1 <= by0 + 10:
                            continue
                        crop = img[by0:by1, panel_x0:panel_x1]
                        if crop.size == 0:
                            continue
                        try:
                            data = pytesseract.image_to_data(crop, output_type=pytesseract.Output.DICT)
                        except Exception:
                            continue
                        row_hits = []
                        for i, txt in enumerate(data.get('text', [])):
                            s = txt.strip().rstrip('?')
                            if rating_re.match(s) and 500 <= int(s) <= 3600:
                                lx = data['left'][i] + panel_x0
                                ly = data['top'][i] + by0
                                lw = data['width'][i]
                                lh = data['height'][i]
                                row_hits.append((lx, ly, lw, lh))
                        if row_hits:
                            acc.append(max(row_hits, key=lambda b: b[0]))
                return t_boxes, b_boxes

            def _make_box(boxes):
                x0 = int(np.median([b[0] for b in boxes])) - 6
                y0 = int(np.median([b[1] for b in boxes])) - 6
                w = int(np.median([b[2] for b in boxes])) + 14
                h = int(np.median([b[3] for b in boxes])) + 12
                return {'x': max(0, x0), 'y': max(0, y0), 'width': w, 'height': h}

            play_dets = [d for d in detections if (d.get('state_hint') or 'play') == 'play'][:6]
            top_play_band = (top_play['y'] + top_play['height'], top_play['y'] + top_play['height'] + 45)
            bot_play_band = (max(0, bot_play['y'] - 45), bot_play['y'])
            top_boxes, bot_boxes = _scan_rating_boxes(play_dets, top_play_band, bot_play_band)

            if top_boxes and bot_boxes:
                top_r = _make_box(top_boxes)
                bot_r = _make_box(bot_boxes)

                # Also locate start-state ratings directly from start* frames
                # (in image_scrape_utils.capture_rating(), *_white = 'start',
                # *_black = 'playing'; opp_* = top player, own_* = bottom player).
                start_dets = [d for d in detections if (d.get('state_hint') or '').startswith('start')][:4]
                top_start_band = (max(0, top_play['y'] - 10), top_play['y'] + top_play['height'] + 60)
                bot_start_band = (max(0, bot_play['y'] - 45), bot_play['y'] + 45)
                ts_boxes, bs_boxes = _scan_rating_boxes(start_dets, top_start_band, bot_start_band)
                # Use two distinct Y positions when start-state ratings differ
                # from play so capture_rating_agreed covers start1, start2 & play.
                top_start_r = _make_box(ts_boxes) if ts_boxes else dict(top_r)
                bot_start_r = _make_box(bs_boxes) if bs_boxes else dict(bot_r)
                if abs(top_start_r['y'] - top_r['y']) < 6:
                    # Pick the shifted start clock offset if available (~14px up)
                    top_start2 = coordinates.get('top_clock', {}).get('start2')
                    top_start1 = coordinates.get('top_clock', {}).get('start1')
                    ref_top = top_start2 or top_start1
                    if ref_top is not None:
                        top_start_r = {**top_r, 'y': max(0, top_r['y'] + (ref_top['y'] - top_play['y']))}
                if abs(bot_start_r['y'] - bot_r['y']) < 6:
                    bot_start1 = coordinates.get('bottom_clock', {}).get('start1')
                    if bot_start1 is not None:
                        bot_start_r = {**bot_r, 'y': max(0, bot_r['y'] + (bot_start1['y'] - bot_play['y']))}

                coordinates['rating'] = {
                    'opp_white': top_start_r,
                    'opp_black': dict(top_r),
                    'own_white': bot_start_r,
                    'own_black': dict(bot_r),
                }
                print(
                    f"✓ Refined Lichess rating boxes from {len(top_boxes)} play frame(s): "
                    f"top_start={top_start_r}, top_play={top_r}, "
                    f"bot_start={bot_start_r}, bot_play={bot_r}"
                )

                # 3. Locate the resign flag icon (rightmost of the 3 control
                # buttons in the row just above the bottom player/rating line)
                if 'resign_button' in coordinates:
                    btn_y0 = max(0, bot_r['y'] - 55)
                    btn_y1 = max(btn_y0 + 1, bot_r['y'] - 4)
                    btn_x0 = clock_x + 40
                    btn_x1 = bot_r['x'] + bot_r['width'] - 20
                    flag_centres = []
                    for det in play_dets:
                        img = det.get('image')
                        if img is None or btn_x1 <= btn_x0 + 40:
                            continue
                        strip = img[btn_y0:btn_y1, btn_x0:btn_x1]
                        if strip.size == 0:
                            continue
                        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
                        # Button icons are medium/dark grey (<185) on white bg (>245)
                        mask = (gray < 185).astype(np.uint8) * 255
                        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
                        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        icons = []
                        for cnt in contours:
                            ix, iy, iw, ih = cv2.boundingRect(cnt)
                            if 12 <= iw <= 50 and 12 <= ih <= 45:
                                icons.append((ix + iw // 2 + btn_x0, iy + ih // 2 + btn_y0))
                        if len(icons) >= 2:
                            icons.sort(key=lambda pt: pt[0])
                            flag_centres.append(icons[-1])
                    if flag_centres:
                        fcx = int(np.median([p[0] for p in flag_centres]))
                        fcy = int(np.median([p[1] for p in flag_centres]))
                        rsize = coordinates['resign_button']['width']
                        coordinates['resign_button'] = {
                            'x': max(0, fcx - rsize // 2),
                            'y': max(0, fcy - rsize // 2),
                            'width': rsize,
                            'height': rsize,
                        }
                        print(
                            f"✓ Refined resign_button from {len(flag_centres)} play frame(s): "
                            f"centre=({fcx}, {fcy})"
                        )

    def extract_templates_and_colours(
        self,
        detections: List[Dict],
        board_detection: Dict,
        config: Dict
    ) -> Dict:
        """
        Extract piece templates, digit templates, and colour scheme from detections.
        Collects multiple instances of each template and averages them with sub-pixel alignment.
        """
        print("\n📋 Extracting templates and colours...")
        
        board_x = board_detection['x']
        board_y = board_detection['y']
        board_size = board_detection['size']
        step = board_size // 8
        
        # Buffers to collect multiple instances for averaging
        piece_instances = {p: [] for p in "RNBQKPrnbqkp"}
        digit_instances = {str(i): [] for i in range(10)}
        result_instances = {'white_win': [], 'black_win': [], 'draw': []}
        
        # Buffer for colour schemes from different frames
        colour_schemes = []
        guided_colour_schemes = []
        
        for detection in detections:
            image = detection.get('image')
            path = detection.get('path')
            
            if image is None or path is None:
                continue
            
            # Load ground truth
            gt = self._load_ground_truth(path)
            fen = gt.get('fen')
            gt_move = gt.get('move')
            state_hint = detection.get('state_hint', '')
            
            # Extract board region
            board_img = image[board_y:board_y + board_size, board_x:board_x + board_size]
            if board_img.size == 0:
                continue
            
            # 1. Collect Piece Instances
            bottom = gt.get('side', 'w')
            if fen:
                # Extract all pieces in this board (returns one per type found)
                pieces = self.template_extractor.extract_pieces_from_fen(board_img, fen, bottom=bottom)
                for piece, template in pieces.items():
                    if piece in piece_instances:
                        piece_instances[piece].append(template)
            
            # 2. Collect Digit Instances
            # Only from play-state frames: we crop at the play-state clock
            # position, and start/end frames have their clocks shifted there
            digit_positions = config.get('digit_positions')
            if digit_positions and (state_hint or 'play') == 'play':
                times = {'top_clock': gt.get('top_time'), 'bottom_clock': gt.get('bottom_time')}
                for clock_type in ['bottom_clock', 'top_clock']:
                    if clock_type in detection['clocks'] and times[clock_type] is not None:
                        known_time = times[clock_type]
                        # Prefer the final tightened coordinates over the raw
                        # detection box, which includes loose vertical padding
                        c = config['coordinates'].get(clock_type, {}).get('play')
                        if c is None:
                            # Use first state available for this clock type
                            state = next(iter(detection['clocks'][clock_type]))
                            c = detection['clocks'][clock_type][state]
                        clock_img = image[c['y']:c['y']+c['height'], c['x']:c['x']+c['width']]
                        
                        if clock_img.size > 0:
                            digits = self.template_extractor.extract_digits_from_clock(
                                clock_img, digit_positions, known_time
                            )
                            for val, template in digits.items():
                                if str(val) in digit_instances:
                                    digit_instances[str(val)].append(template)
            
            # 3. Collect Result Instances
            # Determine result from:
            # 1. Ground truth 'result' field
            # 2. State hint (if it's already 'white_win', etc.)
            # 3. FEN (if it's a checkmate/draw position)
            result_type = gt.get('result')
            
            if not result_type:
                if state_hint in result_instances:
                    result_type = state_hint
                elif fen:
                    import chess
                    try:
                        board = chess.Board(fen)
                        if board.is_game_over():
                            res = board.result()
                            if res == "1-0": result_type = 'white_win'
                            elif res == "0-1": result_type = 'black_win'
                            elif res == "1/2-1/2": result_type = 'draw'
                    except:
                        pass
            
            # On chess.com, result_region is a Lichess side-panel estimate, NOT
            # the centre result modal, and ChessComSite detects endings by modal
            # presence without needing result templates - skip extracting wrong
            # side-panel crops into templates/<profile>/results/.
            if self.site != "chess_com" and result_type and 'result_region' in config['coordinates']:
                r = config['coordinates']['result_region']
                res_img = image[r['y']:r['y']+r['height'], r['x']:r['x']+r['width']]
                if res_img.size > 0:
                    result_instances[result_type].append(res_img)
            
            # 4. Extract Colour Scheme
            # Use FEN and ground truth move if available for precise sampling
            highlighted_squares = None
            if gt_move:
                import chess
                try:
                    move = chess.Move.from_uci(gt_move)
                    highlighted_squares = [move.from_square, move.to_square]
                except Exception:
                    pass
            
            current_scheme = extract_colour_scheme(
                board_img, step=step, fen=fen, bottom=bottom, 
                highlighted_squares=highlighted_squares,
                site=self.site,
            )
            if current_scheme:
                colour_schemes.append(current_scheme)
                if fen or highlighted_squares:
                    guided_colour_schemes.append(current_scheme)

        # Prefer frames with explicit FEN or highlighted_squares when available:
        # unguided midgame play frames assume ranks 3..6 are empty and can pull
        # piece pixels into the highlight-colour average.
        if guided_colour_schemes:
            colour_schemes = guided_colour_schemes

        # --- Finalize Colour Scheme (Average across frames) ---
        if colour_schemes:
            final_scheme = {}
            
            # Base colours: median across frames
            for key in ['light_square', 'dark_square', 'premove_light', 'premove_dark']:
                vals = [s[key] for s in colour_schemes if key in s]
                if vals:
                    final_scheme[key] = np.median(vals, axis=0).astype(int).tolist()
            
            # Highlights: prefer extracted over estimated
            from .colour_extractor import _estimate_highlight_colour
            for key in ['highlight_light', 'highlight_dark']:
                # Find "real" highlights (those that were actually extracted)
                real_highlights = [s[key] for s in colour_schemes if key in s]
                
                if real_highlights:
                    final_scheme[key] = np.median(real_highlights, axis=0).astype(int).tolist()
                    print(f"  ✓ {key} extracted from {len(real_highlights)} frames")
                else:
                    # Fallback to estimate based on the finalized base colour
                    is_light = (key == 'highlight_light')
                    base_colour = final_scheme['light_square'] if is_light else final_scheme['dark_square']
                    final_scheme[key] = _estimate_highlight_colour(base_colour, is_light=is_light)
                    print(f"  ⚠ {key} estimated (no highlights found in any frame)")
            
            config['colour_scheme'] = final_scheme
            print(f"  ✓ Colour scheme finalized (from {len(colour_schemes)} frames)")
        else:
            print("  ⚠ Could not extract colour scheme, will use fallback")

        # --- Finalize Piece Templates (use first clean instance) ---
        pieces_extracted = 0
        print(f"  Finalizing pieces (selecting best instance from {sum(len(v) for v in piece_instances.values())} total)...")
        for piece, instances in piece_instances.items():
            if not instances:
                continue
            
            # Use the first instance directly instead of averaging
            # Averaging tends to blur templates when pieces come from different
            # backgrounds (light/dark squares, highlighted/normal, etc.)
            template = instances[0]
            if template is not None:
                if self.template_extractor.save_piece_template(piece, template, overwrite=True):
                    pieces_extracted += 1

        # --- Finalize Digit Templates (pick best instance) ---
        digits_extracted = 0
        print(f"  Finalizing digits (selecting best instance from {sum(len(v) for v in digit_instances.values())} total)...")
        for digit_str, instances in digit_instances.items():
            if not instances:
                continue
            
            digit_val = int(digit_str)
            
            # Find the "best" instance: the one most similar to the mean of all
            # instances. Outliers polluted by neighbouring content (colon dots,
            # adjacent digits) get trimmed and resized differently, so they
            # correlate poorly with the typical rendering.
            stack = np.stack([inst.astype(np.float32) for inst in instances])
            mean_img = stack.mean(axis=0)
            mean_norm = np.sqrt((mean_img ** 2).sum()) + 1e-9
            best_instance = instances[0]
            best_score = -1.0
            for inst in instances:
                I = inst.astype(np.float32)
                score = float((I * mean_img).sum()) / (np.sqrt((I ** 2).sum()) * mean_norm + 1e-9)
                if score > best_score:
                    best_score = score
                    best_instance = inst
            
            if best_instance is not None:
                if self.template_extractor.save_digit_template(digit_val, best_instance, overwrite=True):
                    digits_extracted += 1

        # --- Fill in missing digits from fallbacks ---
        missing_digits = [i for i in range(10) if not self.template_extractor.progress["digits"][str(i)]]
        if missing_digits:
            print(f"  Generating {len(missing_digits)} missing digits ({', '.join(map(str, missing_digits))}) from fallbacks...")
            for digit in missing_digits:
                if self.template_extractor.generate_digit_from_fallback(digit):
                    digits_extracted += 1

        # --- Finalize Result Templates (Align & Average) ---
        results_extracted = 0
        print(f"  Finalizing results (averaging multiple instances)...")
        for res_type, instances in result_instances.items():
            if not instances:
                continue
            
            # Result templates are in color (BGR)
            # Need to align and average color images
            if len(instances) == 1:
                avg_template = instances[0]
            else:
                # Basic averaging for color images (no sub-pixel alignment for now to keep it simple,
                # but result region is usually very stable)
                stacked = np.stack(instances, axis=0)
                avg_template = np.median(stacked, axis=0).astype(np.uint8)
            
            if self.template_extractor.save_result_template(res_type, avg_template, overwrite=True):
                results_extracted += 1
        
        # Update template info
        if 'template_info' not in config:
            config['template_info'] = {}
        config['template_info']['extracted_from'] = str(self.screenshots_dir)
        config['template_info']['pieces_extracted'] = pieces_extracted
        config['template_info']['digits_extracted'] = digits_extracted
        config['template_info']['results_extracted'] = results_extracted
        
        print(f"\n{self.template_extractor.get_completion_summary()}")
        
        return config
    
    def _extract_digit_templates(self, detections: List[Dict], config: Dict) -> int:
        """
        Extract digit templates from clock images using ground truth times.
        """
        digit_positions = config.get('digit_positions')
        if not digit_positions:
            return 0
        
        extracted = 0
        
        for detection in detections:
            image = detection.get('image')
            clocks = detection.get('clocks', {})
            path = detection.get('path')
            
            if image is None or path is None:
                continue
                
            # Load ground truth for this specific screenshot
            gt = self._load_ground_truth(path)
            
            # Use times from ground truth if available
            times = {
                'top_clock': gt.get('top_time'),
                'bottom_clock': gt.get('bottom_time')
            }
            
            # Extract clock region and digits
            for clock_type in ['bottom_clock', 'top_clock']:
                if clock_type not in clocks or times[clock_type] is None:
                    continue
                
                known_time = times[clock_type]
                
                for state, clock_coords in clocks[clock_type].items():
                    x = clock_coords.get('x', 0)
                    y = clock_coords.get('y', 0)
                    w = clock_coords.get('width', 220)
                    h = clock_coords.get('height', 40)
                    
                    clock_img = image[y:y+h, x:x+w]
                    if clock_img.size == 0:
                        continue
                    
                    count = self.template_extractor.extract_digits_from_known_time(
                        clock_img, digit_positions, known_time, overwrite=True
                    )
                    extracted += count
        
        return extracted
    
    def _detect_digit_positions_from_detections(self, detections: List[Dict],
                                                 coordinates: Dict) -> Optional[Dict]:
        """
        Detect digit positions from the best available clock image.
        
        Args:
            detections: List of detection results with images.
            coordinates: Calculated coordinates.
            
        Returns:
            Digit positions as fractions, or None if detection failed.
        """
        # Prefer the final tightened coordinates: the raw detection boxes carry
        # loose vertical padding that defeats digit segmentation
        tightened = coordinates.get('bottom_clock', {}).get('play')
        if tightened:
            x, y = tightened['x'], tightened['y']
            w, h = tightened['width'], tightened['height']
            for detection in detections:
                image = detection.get('image')
                if image is None:
                    continue
                clock_img = image[y:y+h, x:x+w]
                if clock_img.size > 0:
                    positions = detect_digit_positions(clock_img)
                    if positions:
                        return positions

        # Try to find a 'start1' or 'start2' detection as these show initial time
        for detection in detections:
            if detection['state_hint'] in ['start1', 'start2']:
                image = detection.get('image')
                clocks = detection.get('clocks', {})
                
                if image is not None and 'bottom_clock' in clocks:
                    # Extract clock region from image
                    for state, clock_coords in clocks['bottom_clock'].items():
                        if 'x' in clock_coords and 'y' in clock_coords:
                            x = clock_coords['x']
                            y = clock_coords['y']
                            w = clock_coords.get('width', 220)
                            h = clock_coords.get('height', 40)
                            
                            clock_img = image[y:y+h, x:x+w]
                            if clock_img.size > 0:
                                positions = detect_digit_positions(clock_img)
                                if positions:
                                    return positions
        
        # Fallback: try any detection
        for detection in detections:
            image = detection.get('image')
            clocks = detection.get('clocks', {})
            
            if image is not None and 'bottom_clock' in clocks:
                for state, clock_coords in clocks['bottom_clock'].items():
                    if 'x' in clock_coords and 'y' in clock_coords:
                        x = clock_coords['x']
                        y = clock_coords['y']
                        w = clock_coords.get('width', 220)
                        h = clock_coords.get('height', 40)
                        
                        clock_img = image[y:y+h, x:x+w]
                        if clock_img.size > 0:
                            positions = detect_digit_positions(clock_img)
                            if positions:
                                return positions
        
        return None
    
    def fit_from_single_screenshot(self, screenshot_path: str,
                                   state_hint: Optional[str] = None,
                                   visualise: bool = True) -> Optional[Dict]:
        """
        Fit calibration from a single screenshot.
        
        Args:
            screenshot_path: Path to screenshot.
            state_hint: Optional state hint for the screenshot.
            visualise: Whether to create debug visualisations.
        
        Returns:
            Calibration configuration, or None if failed.
        """
        # Load image
        image = load_image(screenshot_path)
        if image is None:
            print(f"Failed to load: {screenshot_path}")
            return None
        
        print(f"Processing: {screenshot_path}")
        
        # Detect board
        board_detection = self.board_detector.detect(image)
        if board_detection is None:
            print("Board detection failed")
            return None
        
        print(f"Board: ({board_detection['x']}, {board_detection['y']}) "
              f"size={board_detection['size']} conf={board_detection['confidence']:.2f}")
        
        # Detect clocks
        self.clock_detector.set_board(board_detection)
        clock_detection = self.clock_detector.detect(image)
        
        if clock_detection:
            print(f"Clocks: {clock_detection['detection_count']} positions detected")
        else:
            print("Clock detection failed")
        
        # Calculate coordinates
        self.calculator.set_board(board_detection)
        self.calculator.set_clocks(clock_detection)
        coordinates = self.calculator.calculate_all()
        
        # Estimate missing states
        if clock_detection:
            estimated = self.calculator.estimate_missing_clock_states(clock_detection)
            for clock_type in ['bottom_clock', 'top_clock']:
                if clock_type in estimated:
                    for state, coords in estimated[clock_type].items():
                        if state not in coordinates.get(clock_type, {}):
                            if clock_type not in coordinates:
                                coordinates[clock_type] = {}
                            coordinates[clock_type][state] = coords
        
        # Build config
        config = {
            'calibration_info': {
                'method': 'offline_single',
                'source_screenshot': screenshot_path,
                'board_confidence': board_detection.get('confidence', 0),
                'state_hint': state_hint,
                'site': self.site
            },
            'coordinates': coordinates
        }
        
        # Visualise
        if visualise:
            visualiser = CalibrationVisualiser()
            outputs = visualiser.visualise_all(image, board_detection, 
                                               clock_detection, coordinates)
            print(f"\nDebug output saved to: {visualiser.get_output_dir()}")
        
        return config


def fit_from_screenshots(
    screenshots_dir: Optional[str] = None,
    save_to_config: bool = True,
    output_path: Optional[str] = None,
    profile_name: Optional[str] = None,
    site: Optional[str] = None,
    extract_all: bool = False,
    visualise: bool = False,
    output_root: Optional[str] = None
) -> Optional[Dict]:
    """
    Convenience function to fit from screenshots directory.
    
    Args:
        screenshots_dir: Directory with screenshots.
        save_to_config: Whether to save result to chess_config.json.
        output_path: Optional output file path. If None, uses default.
        profile_name: Name of the profile (for template storage).
        site: Which chess site the screenshots came from.
        extract_all: If True, also extract templates and colours.
        visualise: Whether to save visualisations per screenshot.
        output_root: Optional root directory for visualisations.
    
    Returns:
        Configuration dictionary, or None if failed.
    """
    fitter = OfflineFitter(
        Path(screenshots_dir) if screenshots_dir else None,
        profile_name=profile_name,
        site=site
    )
    config = fitter.fit_from_screenshots(
        visualise=visualise,
        output_root=Path(output_root) if output_root else None
    )
    
    if config and extract_all:
        # Re-process to get detections for template extraction, reusing the
        # board geometry already locked by fitter.fit_from_screenshots() so
        # alphabetically-early end* frames (with modals/ads) cannot re-lock a
        # distorted board size during template/colour extraction.
        screenshot_paths = fitter._find_screenshots()
        
        detections = []
        locked_board = config.get('coordinates', {}).get('board')
        if locked_board:
            board_detection = {
                'x': locked_board['x'],
                'y': locked_board['y'],
                'size': locked_board['width'],
                'confidence': config.get('calibration_info', {}).get('board_confidence', 0),
            }
        else:
            board_detection = None
        
        for path in screenshot_paths:
            image = load_image(path)
            if image is None:
                continue
            
            if board_detection is None:
                board_detection = fitter.board_detector.detect(image)
            
            if board_detection:
                fitter.clock_detector.set_board(board_detection)
                clock_detection = fitter.clock_detector.detect(image)
                
                if clock_detection:
                    state_hint = fitter._extract_state_from_filename(Path(path).name)
                    detections.append({
                        'path': path,
                        'image': image,
                        'board': board_detection,
                        'clocks': clock_detection,
                        'state_hint': state_hint
                    })
        
        if detections and board_detection:
            config = fitter.extract_templates_and_colours(detections, board_detection, config)
    
    if config and save_to_config:
        saved_path = save_config(config, output_path=output_path)
        print(f"\nConfiguration saved to: {saved_path}")
    
    return config


def fit_from_single(screenshot_path: str,
                   state_hint: Optional[str] = None,
                   save_to_config: bool = True,
                   output_path: Optional[str] = None,
                   site: Optional[str] = None,
                   visualise: bool = True) -> Optional[Dict]:
    """
    Convenience function to fit from single screenshot.

    Args:
        screenshot_path: Path to screenshot.
        state_hint: Optional state hint.
        save_to_config: Whether to save result to chess_config.json.
        output_path: Optional output file path.
        site: Which chess site the screenshot came from.
        visualise: Whether to create debug visualisations.
    
    Returns:
        Configuration dictionary, or None if failed.
    """
    fitter = OfflineFitter(site=site)
    config = fitter.fit_from_single_screenshot(screenshot_path, state_hint, visualise=visualise)
    
    if config and save_to_config:
        saved_path = save_config(config, output_path=output_path)
        print(f"\nConfiguration saved to: {saved_path}")
    
    return config


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Offline calibration fitter - fits coordinates, extracts templates and colours"
    )
    parser.add_argument("--dir", type=str, help="Screenshots directory")
    parser.add_argument("--file", type=str, help="Single screenshot file")
    parser.add_argument("--state", type=str, help="State hint for single file (required when using --file)")
    parser.add_argument("--no-save", action="store_true", help="Don't save to config")
    parser.add_argument("--extract-all", action="store_true",
                       help="Extract templates and colours in addition to coordinates")
    parser.add_argument("--visualise", "--visualize", action="store_true",
                       help="Save debug visualisations in calibration_outputs/")
    parser.add_argument("--site", type=str, default=DEFAULT_SITE,
                       help="Chess site the screenshots came from (lichess, chess_com). "
                            "Recorded in calibration_info and used for the coordinates "
                            "whose layout differs by site, e.g. the player/rating rows.")

    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument("--profile", type=str,
                             help="Save calibration to a named profile (auto_calibration/calibrations/<profile>.json)")
    output_group.add_argument("--output", type=str,
                             help="Save calibration to an explicit JSON path")
    
    args = parser.parse_args()

    resolved_output: Optional[str] = None
    profile_name: Optional[str] = None
    
    if not args.no_save:
        if getattr(args, "output", None):
            resolved_output = args.output
        elif getattr(args, "profile", None):
            profile_name = args.profile
            resolved_output = str(Path(__file__).parent / "calibrations" / f"{args.profile}.json")
    
    if args.file:
        if not args.state:
            parser.error("--state is required when using --file")
        fit_from_single(
            args.file, 
            args.state, 
            not args.no_save,
            output_path=resolved_output,
            site=args.site,
            visualise=args.visualise
        )
    elif args.dir:
        fit_from_screenshots(
            args.dir,
            not args.no_save,
            output_path=resolved_output,
            profile_name=profile_name,
            site=args.site,
            extract_all=args.extract_all,
            visualise=args.visualise
        )
    else:
        # Use default screenshots directory
        fit_from_screenshots(
            None,
            not args.no_save,
            output_path=resolved_output,
            profile_name=profile_name,
            site=args.site,
            extract_all=args.extract_all,
            visualise=args.visualise
        )
