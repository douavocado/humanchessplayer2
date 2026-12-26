#!/usr/bin/env python3
"""
Button Detection Module for Lichess UI

Dynamically detects UI buttons on Lichess for:
- "PLAY" button in the navigation bar
- Time control buttons (1+0, 2+1, 3+0, etc.) in the play menu

Uses OCR and colour detection to find buttons regardless of screen resolution.
"""

import re
import cv2
import numpy as np
import pytesseract
from typing import Tuple, Optional, Dict, List
from pathlib import Path

from .utils import capture_screenshot, load_image


class ButtonDetector:
    """
    Detects UI buttons on Lichess using OCR and colour matching.
    """
    
    # Lichess navigation bar colour (dark grey) - BGR
    NAV_BAR_COLOUR_BGR = np.array([51, 51, 51])  # #333333
    NAV_BAR_TOLERANCE = 20
    
    # Time control button colours (Lichess uses a light background for buttons)
    BUTTON_BG_LIGHT = np.array([250, 250, 250])  # Light grey/white
    BUTTON_BG_TOLERANCE = 30
    
    # Common time controls to look for
    TIME_CONTROLS = {
        "1+0": "Bullet",
        "2+1": "Bullet", 
        "3+0": "Blitz",
        "3+2": "Blitz",
        "5+0": "Blitz",
        "5+3": "Blitz",
        "10+0": "Rapid",
        "10+5": "Rapid",
        "15+10": "Rapid",
        "30+0": "Classical",
        "30+20": "Classical",
    }
    
    def __init__(self):
        """Initialise the button detector."""
        self._play_button_cache = None
        self._time_control_cache = {}
    
    def find_play_button(self, image: np.ndarray = None) -> Optional[Tuple[int, int]]:
        """
        Find the "PLAY" button in the Lichess navigation bar.
        
        Args:
            image: BGR image to search, or None to capture screenshot.
        
        Returns:
            (x, y) centre coordinates of the PLAY button, or None if not found.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None
        
        img_h, img_w = image.shape[:2]
        
        # The Lichess nav bar is typically in the top portion, after the browser chrome
        # Search from y=100 to y=250 to skip browser tabs/address bar
        nav_top = min(80, img_h // 20)
        nav_bottom = min(250, img_h // 8)
        nav_region = image[nav_top:nav_bottom, :]
        
        # Use precise matching for "PLAY" - exact match only
        result = self._find_exact_play_button(nav_region, offset_y=nav_top)
        if result is not None:
            return result
        
        # Try the full top region if not found in expected location
        top_region = image[0:min(300, img_h), :]
        result = self._find_exact_play_button(top_region, offset_y=0)
        if result is not None:
            return result
        
        return None
    
    def _find_exact_play_button(
        self,
        region: np.ndarray,
        offset_y: int = 0
    ) -> Optional[Tuple[int, int]]:
        """
        Find the exact "PLAY" text (not "Plays" or other variants).
        
        Args:
            region: BGR image region to search.
            offset_y: Y offset to add to result coordinates.
        
        Returns:
            (x, y) centre coordinates, or None if not found.
        """
        if region is None or region.size == 0:
            return None
        
        # Convert to grayscale
        if region.ndim == 3:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        else:
            gray = region.copy()
        
        try:
            # Get OCR data with bounding boxes
            data = pytesseract.image_to_data(
                gray,
                output_type=pytesseract.Output.DICT,
                config='--oem 3 --psm 11'
            )
            
            candidates = []
            
            for i, text in enumerate(data['text']):
                if not text.strip():
                    continue
                
                # Look for exact "PLAY" match (case-insensitive but must be the whole word)
                text_clean = text.strip().upper()
                
                # Must be exactly "PLAY" - not "PLAYS", "PLAYED", etc.
                if text_clean == "PLAY":
                    x = data['left'][i]
                    y = data['top'][i]
                    w = data['width'][i]
                    h = data['height'][i]
                    conf = int(data['conf'][i]) if data['conf'][i] != '-1' else 0
                    
                    centre_x = x + w // 2
                    centre_y = offset_y + y + h // 2
                    
                    candidates.append({
                        'pos': (centre_x, centre_y),
                        'conf': conf,
                        'y': y
                    })
            
            if not candidates:
                return None
            
            # If multiple candidates, prefer the one with highest confidence
            # and that's in a reasonable position (not at the very top which would be browser chrome)
            best = max(candidates, key=lambda c: c['conf'])
            return best['pos']
        
        except Exception as e:
            return None
    
    def find_time_control_button(self, time_control: str, image: np.ndarray = None) -> Optional[Tuple[int, int]]:
        """
        Find a specific time control button (e.g., "1+0", "3+0") in the play menu.
        
        Args:
            time_control: Time control string like "1+0", "3+0", etc.
            image: BGR image to search, or None to capture screenshot.
        
        Returns:
            (x, y) centre coordinates of the button, or None if not found.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None
        
        img_h, img_w = image.shape[:2]
        
        # The Quick Pairing time control grid sits in the centre band of the
        # Lichess lobby (x in 25%..75%, y in 0..60%). Searching that band
        # excludes the "1+0 • Rated • Bullet" game-info badge in the top-left
        # sidebar (x < 25%) on a finished game page, which otherwise produces a
        # false hit if navigation from PLAY is still in flight.
        search_region_top = 0
        search_region_bottom = int(img_h * 0.6)
        search_region_left = int(img_w * 0.25)
        search_region_right = int(img_w * 0.75)
        search_region = image[search_region_top:search_region_bottom,
                              search_region_left:search_region_right]

        # Use OCR to find the time control text
        result = self._find_text_in_region(
            search_region,
            time_control,
            offset_x=search_region_left,
            offset_y=search_region_top,
        )

        if result is not None:
            return result

        # Try with different formatting (some OCR might add spaces)
        alt_format = time_control.replace("+", " + ")
        result = self._find_text_in_region(
            search_region,
            alt_format,
            offset_x=search_region_left,
            offset_y=search_region_top,
        )
        
        return result
    
    def find_all_time_controls(self, image: np.ndarray = None) -> Dict[str, Tuple[int, int]]:
        """
        Find all visible time control buttons.
        
        Args:
            image: BGR image to search, or None to capture screenshot.
        
        Returns:
            Dictionary mapping time control strings to (x, y) coordinates.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return {}
        
        results = {}
        
        # Run OCR once and find all time controls
        img_h, img_w = image.shape[:2]
        search_region_top = 0
        search_region_bottom = int(img_h * 0.6)
        search_region = image[search_region_top:search_region_bottom, :]
        
        # Get all text with positions from OCR
        ocr_results = self._get_all_text_positions(search_region)
        
        for time_control in self.TIME_CONTROLS.keys():
            for text, (x, y, w, h) in ocr_results:
                # Check if this text matches the time control
                if self._text_matches_time_control(text, time_control):
                    # Calculate centre position
                    centre_x = x + w // 2
                    centre_y = search_region_top + y + h // 2
                    results[time_control] = (centre_x, centre_y)
                    break
        
        return results
    
    def find_create_lobby_game_button(
        self,
        image: np.ndarray = None,
        search_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """
        Find the "Create lobby game" submit button in the Lichess custom seek modal.

        The modal heading also reads "Create lobby game" (and can be drawn with
        the same glyphs as the footer button), so the coloured-button scan is
        tried first and the OCR fallback is restricted to the modal's lower half
        to avoid clicking the title.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None

        img_h, img_w = image.shape[:2]
        pattern = re.compile(
            r"\bcreate\s+(?:lobby\s+game|(?:a\s+|the\s+)?game)\b",
            re.IGNORECASE,
        )

        if search_region is None:
            modal_box = (
                int(img_w * 0.20),
                int(img_h * 0.08),
                int(img_w * 0.60),
                int(img_h * 0.86),
            )
            lower_box = (
                int(img_w * 0.20),
                int(img_h * 0.45),
                int(img_w * 0.60),
                int(img_h * 0.50),
            )
        else:
            modal_box = search_region
            rx, ry, rw, rh = search_region
            lower_box = (rx, ry + int(rh * 0.45), rw, int(rh * 0.55))

        region, ox, oy = self._crop_search_region(image, modal_box)
        if region is not None:
            pos = self._find_colored_button_in_region(
                region, pattern, offset_x=ox, offset_y=oy
            )
            if pos is not None:
                return pos

        lower, lox, loy = self._crop_search_region(image, lower_box)
        if lower is None:
            return None
        return self._find_phrase_in_region(
            lower, [pattern], offset_x=lox, offset_y=loy, upscale=2
        )

    def find_new_opponent_button(self, image: np.ndarray = None) -> Optional[Tuple[int, int]]:
        """
        Find the "NEW OPPONENT" button that appears after a game ends.
        
        Args:
            image: BGR image to search, or None to capture screenshot.
        
        Returns:
            (x, y) centre coordinates of the button, or None if not found.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None
        
        # Search in the right portion of the screen (where the panel is)
        img_h, img_w = image.shape[:2]
        search_region_left = int(img_w * 0.5)
        search_region = image[:, search_region_left:]
        
        # Try to find "NEW OPPONENT" text
        result = self._find_text_in_region(
            search_region,
            "NEW OPPONENT",
            offset_x=search_region_left
        )
        if result is not None:
            return result
        
        # Also try "OPPONENT" alone
        result = self._find_text_in_region(
            search_region,
            "OPPONENT",
            offset_x=search_region_left
        )
        
        return result

    def _crop_search_region(
        self,
        image: np.ndarray,
        search_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[Optional[np.ndarray], int, int]:
        """Crop `image` to `search_region` (x, y, w, h) or default right-hand panel."""
        if image is None or image.size == 0:
            return None, 0, 0
        img_h, img_w = image.shape[:2]
        if search_region is not None:
            rx, ry, rw, rh = search_region
            x1 = max(0, min(img_w, int(rx)))
            y1 = max(0, min(img_h, int(ry)))
            x2 = max(x1, min(img_w, int(rx + rw)))
            y2 = max(y1, min(img_h, int(ry + rh)))
        else:
            x1 = int(img_w * 0.55)
            y1 = int(img_h * 0.12)
            x2 = img_w
            y2 = int(img_h * 0.92)
        if x2 <= x1 or y2 <= y1:
            return None, 0, 0
        return image[y1:y2, x1:x2], x1, y1

    def _find_phrase_in_region(
        self,
        region: np.ndarray,
        patterns: List[re.Pattern],
        offset_x: int = 0,
        offset_y: int = 0,
        upscale: int = 1,
    ) -> Optional[Tuple[int, int]]:
        """
        Find a single- or multi-word phrase matching any compiled regex in
        `patterns` using Tesseract word boxes grouped by visual line.

        Handles both dark-theme and light-theme Lichess UIs by ordering
        inverted vs normal grayscale preprocessing based on region brightness.
        """
        if region is None or region.size == 0:
            return None

        scale = max(1, int(upscale))
        work = (
            cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if scale > 1
            else region
        )

        if work.ndim == 3:
            gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        else:
            gray = work.copy()

        gray_inv = 255 - gray
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh_inv = cv2.bitwise_not(thresh)

        is_dark = float(np.mean(gray)) < 127.0
        variants = (
            [gray_inv, thresh_inv, gray, thresh]
            if is_dark
            else [gray, thresh, gray_inv, thresh_inv]
        )

        for img in variants:
            for psm in ("--oem 3 --psm 6", "--oem 3 --psm 11"):
                try:
                    data = pytesseract.image_to_data(
                        img,
                        output_type=pytesseract.Output.DICT,
                        config=psm,
                    )
                except Exception:
                    continue

                words = []
                for i, raw in enumerate(data.get("text", [])):
                    txt = raw.strip()
                    if not txt:
                        continue
                    w = int(data["width"][i])
                    h = int(data["height"][i])
                    if w <= 0 or h <= 0:
                        continue
                    words.append(
                        (
                            int(data["left"][i]),
                            int(data["top"][i]),
                            w,
                            h,
                            txt,
                        )
                    )
                if not words:
                    continue

                # Cluster words into horizontal visual lines by y-centre overlap.
                words.sort(key=lambda item: (item[1], item[0]))
                lines: List[List[Tuple[int, int, int, int, str]]] = []
                for word in words:
                    _, wy, _, wh, _ = word
                    w_cy = wy + wh / 2.0
                    placed = False
                    for line in lines:
                        ly_avg = sum(t[1] + t[3] / 2.0 for t in line) / len(line)
                        lh_avg = sum(t[3] for t in line) / len(line)
                        if abs(w_cy - ly_avg) <= max(wh, lh_avg) * 0.65:
                            line.append(word)
                            placed = True
                            break
                    if not placed:
                        lines.append([word])

                for line in lines:
                    line.sort(key=lambda item: item[0])
                    # Build joined line text with character spans for each word.
                    spans = []
                    parts = []
                    cursor = 0
                    for idx, word in enumerate(line):
                        if idx > 0:
                            parts.append(" ")
                            cursor += 1
                        start = cursor
                        parts.append(word[4])
                        cursor += len(word[4])
                        spans.append((start, cursor, word))
                    line_text = "".join(parts)

                    for pat in patterns:
                        m = pat.search(line_text)
                        if not m:
                            continue
                        matched_words = [
                            w
                            for (s, e, w) in spans
                            if e > m.start() and s < m.end()
                        ]
                        if not matched_words:
                            continue
                        x1 = min(w[0] for w in matched_words)
                        y1 = min(w[1] for w in matched_words)
                        x2 = max(w[0] + w[2] for w in matched_words)
                        y2 = max(w[1] + w[3] for w in matched_words)
                        return (
                            offset_x + (x1 + x2) // (2 * scale),
                            offset_y + (y1 + y2) // (2 * scale),
                        )

        return None

    def find_back_to_tournament_button(
        self,
        image: np.ndarray = None,
        search_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """
        Find the "BACK TO TOURNAMENT" button that appears in the right-hand
        panel after a Lichess Arena game ends.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None

        region, ox, oy = self._crop_search_region(image, search_region)
        if region is None:
            return None

        patterns = [
            re.compile(r"\bback\s+to\s+tournament\b", re.IGNORECASE),
            re.compile(r"\bto\s+tournament\b", re.IGNORECASE),
            re.compile(r"\btournament\b", re.IGNORECASE),
        ]
        return self._find_phrase_in_region(
            region, patterns, offset_x=ox, offset_y=oy, upscale=2
        )

    def _find_berserk_icon_in_region(
        self,
        region: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> Optional[Tuple[int, int]]:
        """
        Locate Lichess's icon-only "Go berserk" button, which sits in the
        player's clock row (right of the clock digits) and is rendered from the
        ``lichess`` icon font.

        The button has no text label, so OCR cannot see it. Its glyph consists
        of a few disconnected strokes spanning a roughly square box about
        one clock-box height tall, while any tournament-rank text beside it is
        much shorter and narrower/wider. Group the ink components in the row
        into clusters and pick the square cluster.
        """
        if region is None or region.size == 0:
            return None

        gray = (
            cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            if region.ndim == 3
            else region
        )
        # The clock row has a uniform background; any glyph ink stands out
        # strongly from the per-crop median (works for light and dark themes).
        background = float(np.median(gray))
        diff = np.abs(gray.astype(np.float32) - background)
        if float(diff.max()) < 35.0:
            return None

        diff_u8 = np.clip(diff, 0, 255).astype(np.uint8)
        _, mask = cv2.threshold(
            diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            mask, 8
        )
        if n_labels <= 1:
            return None

        region_h, region_w = gray.shape[:2]
        min_area = max(4, int(region_w * region_h * 0.0002))
        components = []
        for idx in range(1, n_labels):
            x, y, w, h, area = stats[idx]
            if area < min_area or w <= 0 or h <= 0:
                continue
            components.append((int(x), int(y), int(w), int(h)))
        if not components:
            return None

        # Merge glyph strokes that sit close horizontally (the berserk glyph
        # is several disjoint shapes spanning one footprint). The gap is
        # scaled to the search-row height so 1080p and 4K behave the same.
        gap_limit = max(3, int(round(region_h * 0.14)))
        clusters = []
        for x, y, w, h in sorted(components, key=lambda c: c[0]):
            x2, y2 = x + w, y + h
            merged = False
            for cluster in clusters:
                if (
                    x <= cluster["x2"] + gap_limit
                    and x2 >= cluster["x1"] - gap_limit
                    and not (y2 < cluster["y1"] - gap_limit or y > cluster["y2"] + gap_limit)
                ):
                    cluster["x1"] = min(cluster["x1"], x)
                    cluster["y1"] = min(cluster["y1"], y)
                    cluster["x2"] = max(cluster["x2"], x2)
                    cluster["y2"] = max(cluster["y2"], y2)
                    merged = True
                    break
            if not merged:
                clusters.append({"x1": x, "y1": y, "x2": x2, "y2": y2})

        best = None
        for cluster in clusters:
            bw = cluster["x2"] - cluster["x1"]
            bh = cluster["y2"] - cluster["y1"]
            if bh <= 0 or bw <= 0:
                continue
            aspect = bw / float(bh)
            height_ratio = bh / float(max(1, region_h))
            # Icon: roughly square, ~35-45% of a padded clock-row crop.
            # Rank text ("#12") is far shorter and/or wider.
            if not (0.25 <= height_ratio <= 0.9):
                continue
            if not (0.60 <= aspect <= 1.65):
                continue
            score = abs(aspect - 1.0) + abs(height_ratio - 0.45)
            if best is None or score < best[0]:
                best = (
                    score,
                    offset_x + (cluster["x1"] + cluster["x2"]) // 2,
                    offset_y + (cluster["y1"] + cluster["y2"]) // 2,
                )
        if best is None:
            return None
        return (best[1], best[2])

    def find_berserk_button(
        self,
        image: np.ndarray = None,
        search_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """
        Find the "Go berserk" button at the start of a Lichess Arena game.

        On the live round page this is an icon (no text) rendered next to the
        player's own clock. Older/alternate layouts that show a literal
        "BERSERK" / "GO BERSERK" button are still handled by the OCR fallback.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None

        region, ox, oy = self._crop_search_region(image, search_region)
        if region is None:
            return None

        # Primary path: the icon-only button next to the clock.
        pos = self._find_berserk_icon_in_region(region, offset_x=ox, offset_y=oy)
        if pos is not None:
            return pos

        # Fallback for layouts that do render a text label.
        berserk_re = re.compile(r"\b(go\s+)?berser[kx]\b", re.IGNORECASE)
        pos = self._find_colored_button_in_region(region, berserk_re, offset_x=ox, offset_y=oy)
        if pos is not None:
            return pos

        patterns = [
            re.compile(r"\bgo\s+berser[kx]\b", re.IGNORECASE),
            re.compile(r"\bberser[kx]\b", re.IGNORECASE),
        ]
        return self._find_phrase_in_region(
            region, patterns, offset_x=ox, offset_y=oy, upscale=2
        )

    def _find_colored_button_in_region(
        self,
        region: np.ndarray,
        pattern: re.Pattern,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> Optional[Tuple[int, int]]:
        """
        Locate solid colored UI buttons (e.g. Lichess green JOIN, red/orange
        PAUSE/WITHDRAW) by HSV saturation contour detection, then verify the
        button label via 2x upscaled OCR.

        Much more reliable than full-panel OCR for small white text on a
        saturated button inside a bright page.
        """
        if region is None or region.size == 0 or region.ndim != 3:
            return None

        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        sat_mask = cv2.inRange(hsv, (0, 70, 60), (180, 255, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 7))
        closed = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if not (50 <= w <= 320 and 22 <= h <= 85):
                continue
            if cv2.contourArea(cnt) / float(w * h) < 0.70:
                continue
            crop = region[y:y + h, x:x + w]
            up = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
            _, th_inv = cv2.threshold(gray, 195, 255, cv2.THRESH_BINARY_INV)
            for variant in (th_inv, 255 - gray, gray):
                try:
                    txt = pytesseract.image_to_string(variant, config="--oem 3 --psm 7").strip()
                except Exception:
                    continue
                if pattern.search(txt):
                    return (offset_x + x + w // 2, offset_y + y + h // 2)
        return None

    def find_join_tournament_button(
        self,
        image: np.ndarray = None,
        search_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """
        Find the "JOIN" button on a Lichess Arena tournament lobby page.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None

        img_h, img_w = image.shape[:2]
        # Colored-button contour scan is fast (<0.3s) even across the full
        # vertical height of the tournament column, catching Team Battles where
        # the team leaderboard pushes JOIN down near the bottom of the screen.
        color_region_box = search_region or (
            int(img_w * 0.35),
            int(img_h * 0.10),
            int(img_w * 0.60),
            int(img_h * 0.89),
        )
        color_region, cox, coy = self._crop_search_region(image, color_region_box)
        if color_region is not None:
            pos = self._find_colored_button_in_region(
                color_region,
                re.compile(r"\bjoin\b", re.IGNORECASE),
                offset_x=cox,
                offset_y=coy,
            )
            if pos is not None:
                return pos

        # Keep full-panel OCR fallback scoped to the upper half so it doesn't
        # spend tens of seconds OCRing a long team leaderboard.
        phrase_region_box = search_region or (
            int(img_w * 0.40),
            int(img_h * 0.10),
            int(img_w * 0.56),
            int(img_h * 0.48),
        )
        region, ox, oy = self._crop_search_region(image, phrase_region_box)
        if region is None:
            return None

        patterns = [
            re.compile(r"^\s*join\s*$", re.IGNORECASE),
            re.compile(r"\bjoin\b", re.IGNORECASE),
        ]
        return self._find_phrase_in_region(region, patterns, offset_x=ox, offset_y=oy)

    def find_withdraw_tournament_button(
        self,
        image: np.ndarray = None,
        search_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """
        Find the "PAUSE" or "WITHDRAW" button on a Lichess Arena tournament page.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None

        img_h, img_w = image.shape[:2]
        withdraw_re = re.compile(r"\b(pause|withdraw)\b", re.IGNORECASE)
        color_region_box = search_region or (
            int(img_w * 0.35),
            int(img_h * 0.10),
            int(img_w * 0.60),
            int(img_h * 0.89),
        )
        color_region, cox, coy = self._crop_search_region(image, color_region_box)
        if color_region is not None:
            pos = self._find_colored_button_in_region(
                color_region,
                withdraw_re,
                offset_x=cox,
                offset_y=coy,
            )
            if pos is not None:
                return pos

        phrase_region_box = search_region or (
            int(img_w * 0.40),
            int(img_h * 0.10),
            int(img_w * 0.56),
            int(img_h * 0.48),
        )
        region, ox, oy = self._crop_search_region(image, phrase_region_box)
        if region is None:
            return None

        return self._find_phrase_in_region(region, [withdraw_re], offset_x=ox, offset_y=oy)

    def find_chess_com_resign_button(
        self,
        image: np.ndarray = None,
        search_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """
        Locate the "Resign" control in Chess.com's lower right-hand panel.

        Dynamic lookup is needed because Chess.com occasionally inserts a
        bottom banner (e.g. "<Opponent> is streaming. [Watch]") that pushes
        the Draw / Resign bar ~45-55px upward from its calibrated y-coordinate.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None

        img_h, img_w = image.shape[:2]
        if search_region is None:
            search_region = (
                int(img_w * 0.58),
                int(img_h * 0.78),
                int(img_w * 0.88),
                img_h,
            )
        region, ox, oy = self._crop_search_region(image, search_region)
        if region is None:
            return None

        resign_re = re.compile(r"\bresign\b", re.IGNORECASE)
        return self._find_phrase_in_region(
            region, [resign_re], offset_x=ox, offset_y=oy, upscale=2
        )

    def _find_tournament_closed_banner(
        self,
        region: np.ndarray,
        patterns: List[re.Pattern],
    ) -> bool:
        """
        Detect Lichess's blue info banner (white text on ~#3692e7 / #1b78d0
        background) announcing e.g. "The tournament pairings are now closed.".

        Extracting the blue banner contour and inverting its grayscale channel
        before OCR is far more reliable than full-page OCR for white text on
        medium blue.
        """
        if region is None or region.size == 0 or region.ndim != 3:
            return False

        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, (92, 60, 70), (132, 255, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        closed = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 160 or not (14 <= h <= 90):
                continue
            if w / float(h) < 4.0:
                continue
            if cv2.contourArea(cnt) / float(w * h) < 0.65:
                continue

            crop = region[y:y + h, x:x + w]
            up = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
            inv = 255 - gray
            _, otsu_inv = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            for variant in (inv, otsu_inv):
                for psm in ("--oem 3 --psm 7", "--oem 3 --psm 6"):
                    try:
                        txt = pytesseract.image_to_string(variant, config=psm)
                    except Exception:
                        continue
                    cleaned = " ".join(txt.split())
                    if any(pat.search(cleaned) for pat in patterns):
                        return True
        return False

    def is_tournament_finished_screen(
        self,
        image: np.ndarray = None,
        search_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> bool:
        """
        Return True if the Lichess tournament page shows a completed arena.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return False

        img_h, img_w = image.shape[:2]
        if search_region is None:
            search_region = (
                int(img_w * 0.15),
                int(img_h * 0.08),
                int(img_w * 0.85),
                int(img_h * 0.52),
            )
        region, ox, oy = self._crop_search_region(image, search_region)
        if region is None:
            return False

        # Unambiguous tournament-ended notices (check before active_pat so stray
        # words like "join"/"pause" in chat/rules/controls never mask them).
        explicit_finished_pats = [
            re.compile(r"\bpairings?\s+(?:are\s+)?(?:now\s+)?closed\b", re.IGNORECASE),
            re.compile(r"\btournament\s+(?:is\s+)?(?:complete|finished)\b", re.IGNORECASE),
        ]

        # Fast path: Lichess blue "The tournament pairings are now closed." banner.
        if self._find_tournament_closed_banner(region, explicit_finished_pats):
            return True

        # Single-pass OCR fallback over the upper-center region so negative
        # checks during await_new_game() stay fast (~200-350ms instead of
        # running 24 full-region Tesseract passes).
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if region.ndim == 3 else region
        ocr_img = (255 - gray) if float(np.mean(gray)) < 127.0 else gray
        try:
            text = " ".join(
                pytesseract.image_to_string(ocr_img, config="--oem 3 --psm 6").split()
            )
        except Exception:
            text = ""

        if any(pat.search(text) for pat in explicit_finished_pats):
            return True

        # If JOIN / PAUSE / WITHDRAW is visible, the tournament is still active/upcoming.
        if re.search(r"\b(join|pause|withdraw)\b", text, re.IGNORECASE):
            return False

        soft_finished_pats = [
            re.compile(r"\bfinal\s+standings\b", re.IGNORECASE),
            re.compile(r"\bwinners\b", re.IGNORECASE),
        ]
        return any(pat.search(text) for pat in soft_finished_pats)

    def find_arena_tournaments_menu_item(
        self,
        image: np.ndarray = None,
        search_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """
        Find the "Arena tournaments" entry in the Lichess PLAY hover dropdown.
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None

        img_h, img_w = image.shape[:2]
        if search_region is None:
            search_region = (
                int(img_w * 0.08),
                int(img_h * 0.08),
                int(img_w * 0.35),
                int(img_h * 0.38),
            )
        region, ox, oy = self._crop_search_region(image, search_region)
        if region is None:
            return None

        patterns = [
            re.compile(r"\barena\s+tournaments?\b", re.IGNORECASE),
            re.compile(r"\barena\b", re.IGNORECASE),
        ]
        return self._find_phrase_in_region(region, patterns, offset_x=ox, offset_y=oy)

    def find_tournament_entry(
        self,
        tournament_name: str,
        image: np.ndarray = None,
        search_region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """
        Find a clickable tournament title (e.g. "Hourly Bullet Arena") on the
        Lichess Arena tournaments schedule page (/tournament).
        """
        clean = " ".join(str(tournament_name or "").strip().split())
        if not clean:
            return None

        if image is None:
            image = capture_screenshot()
            if image is None:
                return None

        img_h, img_w = image.shape[:2]
        if search_region is None:
            search_region = (
                int(img_w * 0.04),
                int(img_h * 0.12),
                int(img_w * 0.92),
                int(img_h * 0.82),
            )
        region, ox, oy = self._crop_search_region(image, search_region)
        if region is None:
            return None

        tokens = [re.escape(tok) for tok in clean.split() if tok]
        if not tokens:
            return None

        patterns = [re.compile(r"\b" + r"\s+".join(tokens) + r"\b", re.IGNORECASE)]
        # On narrow timeline blocks Lichess may truncate the trailing "Arena".
        if len(tokens) >= 3:
            patterns.append(re.compile(r"\b" + r"\s+".join(tokens[:-1]) + r"\b", re.IGNORECASE))
        if len(tokens) >= 2:
            patterns.append(re.compile(r"\b" + r"\s+".join(tokens[:2]) + r"\b", re.IGNORECASE))

        return self._find_phrase_in_region(region, patterns, offset_x=ox, offset_y=oy)
    
    def _find_text_in_region(
        self,
        region: np.ndarray,
        target_text: str,
        offset_x: int = 0,
        offset_y: int = 0,
        case_insensitive: bool = False
    ) -> Optional[Tuple[int, int]]:
        """
        Find text in a region using OCR.
        
        Args:
            region: BGR image region to search.
            target_text: Text to find.
            offset_x: X offset to add to result coordinates.
            offset_y: Y offset to add to result coordinates.
            case_insensitive: Whether to do case-insensitive matching.
        
        Returns:
            (x, y) centre coordinates, or None if not found.
        """
        if region is None or region.size == 0:
            return None
        
        # Convert to grayscale
        if region.ndim == 3:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        else:
            gray = region.copy()
        
        # Apply threshold to improve OCR
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Also try inverted for dark backgrounds
        thresh_inv = cv2.bitwise_not(thresh)
        
        for img in [gray, thresh, thresh_inv]:
            try:
                # Get OCR data with bounding boxes
                data = pytesseract.image_to_data(
                    img,
                    output_type=pytesseract.Output.DICT,
                    config='--oem 3 --psm 11'
                )
                
                for i, text in enumerate(data['text']):
                    if not text.strip():
                        continue
                    
                    # Check for match
                    if case_insensitive:
                        match = target_text.lower() in text.lower()
                    else:
                        match = target_text in text
                    
                    if match:
                        x = data['left'][i]
                        y = data['top'][i]
                        w = data['width'][i]
                        h = data['height'][i]
                        
                        centre_x = offset_x + x + w // 2
                        centre_y = offset_y + y + h // 2
                        
                        return (centre_x, centre_y)
            
            except Exception as e:
                continue
        
        return None
    
    def _get_all_text_positions(self, region: np.ndarray) -> List[Tuple[str, Tuple[int, int, int, int]]]:
        """
        Get all detected text and their positions from OCR.
        
        Args:
            region: BGR image region to search.
        
        Returns:
            List of (text, (x, y, width, height)) tuples.
        """
        results = []
        
        if region is None or region.size == 0:
            return results
        
        # Convert to grayscale
        if region.ndim == 3:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        else:
            gray = region.copy()
        
        try:
            data = pytesseract.image_to_data(
                gray,
                output_type=pytesseract.Output.DICT,
                config='--oem 3 --psm 11'
            )
            
            for i, text in enumerate(data['text']):
                if not text.strip():
                    continue
                
                x = data['left'][i]
                y = data['top'][i]
                w = data['width'][i]
                h = data['height'][i]
                
                results.append((text, (x, y, w, h)))
        
        except Exception:
            pass
        
        return results
    
    def _text_matches_time_control(self, text: str, time_control: str) -> bool:
        """
        Check if OCR text matches a time control.
        
        Args:
            text: OCR detected text.
            time_control: Target time control string (e.g., "1+0").
        
        Returns:
            True if they match.
        """
        # Clean up the text
        text = text.strip()
        
        # Exact match
        if text == time_control:
            return True
        
        # Handle common OCR mistakes
        # Remove spaces
        text_clean = text.replace(" ", "")
        tc_clean = time_control.replace(" ", "")
        
        if text_clean == tc_clean:
            return True
        
        # Handle 'l' being read as '1' or vice versa
        text_normalised = text_clean.replace('l', '1').replace('I', '1').replace('O', '0')
        
        if text_normalised == tc_clean:
            return True
        
        return False


class QuickPairingDetector:
    """
    Detects the Quick Pairing buttons on the Lichess home page.
    These are the 9 time control buttons arranged in a 3x3 grid.
    """
    
    # Grid layout for time controls (row, col) -> time_control
    GRID_LAYOUT = {
        (0, 0): "1+0",
        (0, 1): "2+1", 
        (0, 2): "3+0",
        (1, 0): "3+2",
        (1, 1): "5+0",
        (1, 2): "5+3",
        (2, 0): "10+0",
        (2, 1): "10+5",
        (2, 2): "15+10",
    }
    
    # Reverse mapping
    TIME_CONTROL_TO_GRID = {v: k for k, v in GRID_LAYOUT.items()}
    
    def __init__(self):
        self._grid_cache = None
    
    def detect_grid(self, image: np.ndarray = None) -> Optional[Dict]:
        """
        Detect the time control grid on the home page.
        
        Args:
            image: BGR image to search, or None to capture screenshot.
        
        Returns:
            Dictionary with grid information:
            {
                'top_left': (x, y),
                'cell_width': int,
                'cell_height': int,
                'time_controls': {time_control: (x, y), ...}
            }
        """
        if image is None:
            image = capture_screenshot()
            if image is None:
                return None
        
        img_h, img_w = image.shape[:2]
        
        # Use OCR to find at least one time control to anchor the grid
        button_detector = ButtonDetector()
        
        # Find "1+0" as anchor point (top-left of grid)
        anchor_pos = button_detector.find_time_control_button("1+0", image)
        
        if anchor_pos is None:
            # Try other time controls
            for tc in ["2+1", "3+0", "5+0"]:
                anchor_pos = button_detector.find_time_control_button(tc, image)
                if anchor_pos is not None:
                    break
        
        if anchor_pos is None:
            return None
        
        # Try to find more buttons to estimate grid size
        all_buttons = button_detector.find_all_time_controls(image)
        
        if len(all_buttons) < 2:
            return None
        
        # Estimate cell size from button positions
        x_coords = [pos[0] for pos in all_buttons.values()]
        y_coords = [pos[1] for pos in all_buttons.values()]
        
        # Find unique x and y positions (cluster similar values)
        x_unique = self._cluster_coordinates(x_coords)
        y_unique = self._cluster_coordinates(y_coords)
        
        if len(x_unique) < 2 or len(y_unique) < 2:
            return None
        
        # Calculate cell dimensions
        x_sorted = sorted(x_unique)
        y_sorted = sorted(y_unique)
        
        cell_width = int(np.mean(np.diff(x_sorted))) if len(x_sorted) > 1 else 100
        cell_height = int(np.mean(np.diff(y_sorted))) if len(y_sorted) > 1 else 60
        
        # Estimate top-left of grid
        grid_left = min(x_sorted) - cell_width // 2
        grid_top = min(y_sorted) - cell_height // 2
        
        result = {
            'top_left': (grid_left, grid_top),
            'cell_width': cell_width,
            'cell_height': cell_height,
            'time_controls': all_buttons
        }
        
        self._grid_cache = result
        return result
    
    def get_button_position(
        self,
        time_control: str,
        image: np.ndarray = None,
        use_cache: bool = True
    ) -> Optional[Tuple[int, int]]:
        """
        Get the position of a specific time control button.
        
        Args:
            time_control: Time control string (e.g., "1+0", "3+0").
            image: BGR image to search, or None to capture screenshot.
            use_cache: Whether to use cached grid information.
        
        Returns:
            (x, y) centre coordinates of the button, or None if not found.
        """
        # First try direct OCR detection
        button_detector = ButtonDetector()
        result = button_detector.find_time_control_button(time_control, image)
        
        if result is not None:
            return result
        
        # Fall back to grid-based estimation
        if use_cache and self._grid_cache is not None:
            grid_info = self._grid_cache
        else:
            grid_info = self.detect_grid(image)
        
        if grid_info is None:
            return None
        
        # Check if this time control was directly detected
        if time_control in grid_info['time_controls']:
            return grid_info['time_controls'][time_control]
        
        # Estimate position based on grid layout
        if time_control not in self.TIME_CONTROL_TO_GRID:
            return None
        
        row, col = self.TIME_CONTROL_TO_GRID[time_control]
        
        x = grid_info['top_left'][0] + col * grid_info['cell_width'] + grid_info['cell_width'] // 2
        y = grid_info['top_left'][1] + row * grid_info['cell_height'] + grid_info['cell_height'] // 2
        
        return (x, y)
    
    def _cluster_coordinates(self, coords: List[int], threshold: int = 30) -> List[int]:
        """
        Cluster nearby coordinates together.
        
        Args:
            coords: List of coordinates.
            threshold: Maximum distance to consider coordinates as same.
        
        Returns:
            List of cluster centres.
        """
        if not coords:
            return []
        
        sorted_coords = sorted(coords)
        clusters = [[sorted_coords[0]]]
        
        for coord in sorted_coords[1:]:
            if coord - clusters[-1][-1] <= threshold:
                clusters[-1].append(coord)
            else:
                clusters.append([coord])
        
        # Return cluster centres
        return [int(np.mean(cluster)) for cluster in clusters]


# Convenience functions

def find_play_button(image: np.ndarray = None) -> Optional[Tuple[int, int]]:
    """Find the PLAY button position."""
    detector = ButtonDetector()
    return detector.find_play_button(image)


def find_time_control_button(time_control: str, image: np.ndarray = None) -> Optional[Tuple[int, int]]:
    """Find a specific time control button position."""
    detector = QuickPairingDetector()
    return detector.get_button_position(time_control, image)


def find_create_lobby_game_button(
    image: np.ndarray = None,
    search_region: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """Find the "Create lobby game" button in the Lichess custom seek modal."""
    detector = ButtonDetector()
    return detector.find_create_lobby_game_button(
        image, search_region=search_region
    )


def find_new_opponent_button(image: np.ndarray = None) -> Optional[Tuple[int, int]]:
    """Find the NEW OPPONENT button position."""
    detector = ButtonDetector()
    return detector.find_new_opponent_button(image)


def find_back_to_tournament_button(
    image: np.ndarray = None,
    search_region: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """Find the BACK TO TOURNAMENT button position in Lichess Arena mode."""
    detector = ButtonDetector()
    return detector.find_back_to_tournament_button(image, search_region=search_region)


def find_berserk_button(
    image: np.ndarray = None,
    search_region: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """Find the BERSERK / GO BERSERK button position in Lichess Arena mode."""
    detector = ButtonDetector()
    return detector.find_berserk_button(image, search_region=search_region)


def find_join_tournament_button(
    image: np.ndarray = None,
    search_region: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """Find the JOIN button on a Lichess Arena tournament page."""
    detector = ButtonDetector()
    return detector.find_join_tournament_button(image, search_region=search_region)


def find_withdraw_tournament_button(
    image: np.ndarray = None,
    search_region: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """Find the PAUSE or WITHDRAW button on a Lichess Arena tournament page."""
    detector = ButtonDetector()
    return detector.find_withdraw_tournament_button(image, search_region=search_region)


def is_tournament_finished_screen(
    image: np.ndarray = None,
    search_region: Optional[Tuple[int, int, int, int]] = None,
) -> bool:
    """Return True if the Lichess tournament page shows a finished tournament."""
    detector = ButtonDetector()
    return detector.is_tournament_finished_screen(image, search_region=search_region)


def find_arena_tournaments_menu_item(
    image: np.ndarray = None,
    search_region: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """Find 'Arena tournaments' inside the Lichess PLAY hover dropdown."""
    detector = ButtonDetector()
    return detector.find_arena_tournaments_menu_item(image, search_region=search_region)


def find_tournament_entry(
    tournament_name: str,
    image: np.ndarray = None,
    search_region: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """Find a tournament by name on the Lichess /tournament schedule page."""
    detector = ButtonDetector()
    return detector.find_tournament_entry(tournament_name, image=image, search_region=search_region)


def find_chess_com_resign_button(
    image: np.ndarray = None,
    search_region: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[Tuple[int, int]]:
    """Find the 'Resign' control in Chess.com's lower right-hand game panel."""
    detector = ButtonDetector()
    return detector.find_chess_com_resign_button(image=image, search_region=search_region)


# Test function
def test_detection(image_path: str = None):
    """
    Test button detection on an image or live screenshot.
    
    Args:
        image_path: Path to image file, or None to use live screenshot.
    """
    if image_path:
        image = load_image(image_path)
        if image is None:
            print(f"Failed to load image: {image_path}")
            return
        print(f"Testing on image: {image_path}")
    else:
        image = capture_screenshot()
        if image is None:
            print("Failed to capture screenshot")
            return
        print("Testing on live screenshot")
    
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")
    
    # Test PLAY button detection
    print("\n--- PLAY Button Detection ---")
    play_pos = find_play_button(image)
    if play_pos:
        print(f"✓ Found PLAY button at: {play_pos}")
    else:
        print("✗ PLAY button not found")
    
    # Test NEW OPPONENT button detection
    print("\n--- NEW OPPONENT Button Detection ---")
    new_opp_pos = find_new_opponent_button(image)
    if new_opp_pos:
        print(f"✓ Found NEW OPPONENT button at: {new_opp_pos}")
    else:
        print("✗ NEW OPPONENT button not found")
    
    # Test time control detection
    print("\n--- Time Control Detection ---")
    detector = ButtonDetector()
    all_tc = detector.find_all_time_controls(image)
    
    if all_tc:
        print(f"✓ Found {len(all_tc)} time controls:")
        for tc, pos in all_tc.items():
            print(f"  - {tc}: {pos}")
    else:
        print("✗ No time controls found")
    
    # Test grid detection
    print("\n--- Grid Detection ---")
    grid_detector = QuickPairingDetector()
    grid_info = grid_detector.detect_grid(image)
    
    if grid_info:
        print(f"✓ Grid detected:")
        print(f"  - Top-left: {grid_info['top_left']}")
        print(f"  - Cell size: {grid_info['cell_width']}x{grid_info['cell_height']}")
    else:
        print("✗ Grid not detected")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        test_detection(sys.argv[1])
    else:
        test_detection()
