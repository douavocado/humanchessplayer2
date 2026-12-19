"""Live Auto-Calibrator: watches you play and builds a calibration profile.

Runs alongside a live chess window (e.g. ``DISPLAY=:2`` in Xephyr or a normal
X11/Windows desktop), watches the screen automatically using the repo's own
``BoardDetector`` and ``ClockDetector``, snapshots every needed game state with
matching ``*_fen.txt`` sidecars, records lossless playthrough footage (FFV1
``.mkv``) for future offline re-calibration, runs ``offline_fitter --extract-all``
when you stop (Ctrl+C), and prints an audit of anything still missing.

Re-running later with the same ``--profile`` keeps existing screenshots in the
profile directory and combines them with new captures so you can top up missing
digits, highlights, or game outcomes (e.g. a draw) incrementally.

Usage:
    # Live capture + automatic lossless recording
    DISPLAY=:2 venv/bin/python -m auto_calibration.live_calibrator \\
        --profile xephyr --site lichess

    # Re-run calibration offline from recorded footage (no display needed)
    venv/bin/python -m auto_calibration.live_calibrator \\
        --profile xephyr --site lichess --replay auto_calibration/recordings/xephyr --fresh
"""

from __future__ import annotations

import argparse
import json
import re
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from common.platform_compat import init as init_platform
from common.platform_compat import make_screen_capture

from .board_detector import BoardDetector
from .clock_detector import ClockDetector
from .config import DEFAULT_SITE
from .offline_fitter import fit_from_screenshots

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ALL_PIECES = list("RNBQKPrnbqkp")
ALL_DIGITS = [str(d) for d in range(10)]
ALL_RESULTS = ["white_win", "black_win", "draw"]

# Clock OCR regex: MM:SS with optional .t tenths (e.g. "00:38.1", "01:00", "0:59")
_CLOCK_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:;]\s*(\d{2})(?:\s*[.,]\s*\d)?(?!\d)")


# ---------------------------------------------------------------------------
# Frame analysis helpers (pure functions, unit-testable offline)
# ---------------------------------------------------------------------------

def square_occupancy_matrix(board_img: np.ndarray) -> np.ndarray:
    """Return an 8x8 boolean matrix of occupied squares (row 0 = top rank).

    Works theme-independently without piece templates by comparing each
    square's interior against its own corner background colour.
    """
    h, w = board_img.shape[:2]
    step_y = h / 8.0
    step_x = w / 8.0
    occupied = np.zeros((8, 8), dtype=bool)

    for row in range(8):
        y0 = round(row * step_y)
        y1 = round((row + 1) * step_y)
        sq_h = y1 - y0
        for col in range(8):
            x0 = round(col * step_x)
            x1 = round((col + 1) * step_x)
            sq_w = x1 - x0
            sq = board_img[y0:y1, x0:x1]
            if sq.size == 0 or sq_h < 12 or sq_w < 12:
                continue

            # Estimate this square's background colour from its 4 corner patches
            c = max(2, min(sq_h, sq_w) // 10)
            corners = np.concatenate([
                sq[:c, :c].reshape(-1, 3),
                sq[:c, -c:].reshape(-1, 3),
                sq[-c:, :c].reshape(-1, 3),
                sq[-c:, -c:].reshape(-1, 3),
            ], axis=0)
            bg = np.median(corners, axis=0)

            # Inspect central 60% of the square (avoids rank/file coord labels)
            my = int(sq_h * 0.20)
            mx = int(sq_w * 0.20)
            center = sq[my:sq_h - my, mx:sq_w - mx].astype(np.float32)
            diff = np.linalg.norm(center - bg.astype(np.float32), axis=2)
            fg_ratio = float((diff > 28.0).mean())
            occupied[row, col] = fg_ratio > 0.08

    return occupied


def detect_starting_position(board_img: np.ndarray) -> str | None:
    """Check if ``board_img`` shows the initial chess position.

    Returns ``'w'`` (white at bottom), ``'b'`` (black at bottom), or ``None``
    if the board is not in the starting position.
    """
    occ = square_occupancy_matrix(board_img)
    # Ranks 0,1 and 6,7 must all be occupied; middle ranks 2..5 all empty
    if not (occ[0:2, :].all() and occ[6:8, :].all() and not occ[2:6, :].any()):
        return None

    h, w = board_img.shape[:2]
    step_y = h / 8.0
    step_x = w / 8.0

    def rank_pair_fg_brightness(rows: tuple[int, int]) -> float:
        vals = []
        for row in rows:
            y0 = round(row * step_y)
            y1 = round((row + 1) * step_y)
            sq_h = y1 - y0
            for col in range(8):
                x0 = round(col * step_x)
                x1 = round((col + 1) * step_x)
                sq_w = x1 - x0
                sq = board_img[y0:y1, x0:x1]
                c = max(2, min(sq_h, sq_w) // 10)
                corners = np.concatenate([
                    sq[:c, :c].reshape(-1, 3),
                    sq[:c, -c:].reshape(-1, 3),
                    sq[-c:, :c].reshape(-1, 3),
                    sq[-c:, -c:].reshape(-1, 3),
                ], axis=0)
                bg = np.median(corners, axis=0).astype(np.float32)
                my, mx = int(sq_h * 0.20), int(sq_w * 0.20)
                center = sq[my:sq_h - my, mx:sq_w - mx].astype(np.float32)
                diff = np.linalg.norm(center - bg, axis=2)
                fg = center[diff > 28.0]
                if fg.size > 0:
                    # BGR -> luminance
                    lum = 0.114 * fg[:, 0] + 0.587 * fg[:, 1] + 0.299 * fg[:, 2]
                    vals.append(float(np.percentile(lum, 85)))
        return float(np.median(vals)) if vals else 0.0

    top_lum = rank_pair_fg_brightness((0, 1))
    bot_lum = rank_pair_fg_brightness((6, 7))
    if abs(bot_lum - top_lum) < 15.0:
        # Fallback to white at bottom if indistinguishable
        return "w"
    return "w" if bot_lum > top_lum else "b"


def detect_one_ply_from_start(board_img: np.ndarray) -> bool:
    """Return True if exactly one move has been played from the start position.

    Exactly 1 square vacated on ranks 0..1 or 6..7 and 1 square occupied on
    ranks 2..5 (handles pawn pushes and knight jumps on ply 1).
    """
    occ = square_occupancy_matrix(board_img)
    top_occ = int(occ[0:2, :].sum())
    bot_occ = int(occ[6:8, :].sum())
    mid_occ = int(occ[2:6, :].sum())
    return (
        mid_occ == 1
        and ((top_occ == 16 and bot_occ == 15) or (top_occ == 15 and bot_occ == 16))
    )


def estimate_base_square_colours(
    board_img: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate median BGR colours for light and dark squares from square corners."""
    h, w = board_img.shape[:2]
    step_y = h / 8.0
    step_x = w / 8.0
    light_cols: list[np.ndarray] = []
    dark_cols: list[np.ndarray] = []

    for row in range(8):
        y0 = round(row * step_y)
        y1 = round((row + 1) * step_y)
        sq_h = y1 - y0
        for col in range(8):
            x0 = round(col * step_x)
            x1 = round((col + 1) * step_x)
            sq_w = x1 - x0
            sq = board_img[y0:y1, x0:x1]
            c = max(2, min(sq_h, sq_w) // 10)
            # Sample top-right and bottom-left corners (avoids Lichess coord labels)
            sample = np.concatenate([
                sq[:c, -c:].reshape(-1, 3),
                sq[-c:, :c].reshape(-1, 3),
            ], axis=0)
            med = np.median(sample, axis=0)
            if (row + col) % 2 == 0:
                light_cols.append(med)
            else:
                dark_cols.append(med)

    return np.median(light_cols, axis=0), np.median(dark_cols, axis=0)


def detect_highlighted_move(
    board_img: np.ndarray,
    base_light: np.ndarray,
    base_dark: np.ndarray,
    bottom: str = "w",
) -> tuple[str | None, bool, bool]:
    """Detect the 2 last-move highlighted squares on ``board_img``.

    Returns ``(uci_pair, has_light_hl, has_dark_hl)`` where ``uci_pair`` is a
    4-char square pair like ``'e2e4'`` suitable for ``offline_fitter``'s
    ``move:`` sidecar field (order doesn't matter for colour extraction), or
    ``None`` if an exact 2-square highlight pair wasn't found.
    """
    h, w = board_img.shape[:2]
    step_y = h / 8.0
    step_x = w / 8.0
    outliers: list[tuple[float, int, int, bool]] = []

    for row in range(8):
        y0 = round(row * step_y)
        y1 = round((row + 1) * step_y)
        sq_h = y1 - y0
        for col in range(8):
            x0 = round(col * step_x)
            x1 = round((col + 1) * step_x)
            sq_w = x1 - x0
            sq = board_img[y0:y1, x0:x1]
            c = max(2, min(sq_h, sq_w) // 10)
            sample = np.concatenate([
                sq[:c, -c:].reshape(-1, 3),
                sq[-c:, :c].reshape(-1, 3),
            ], axis=0)
            med = np.median(sample, axis=0).astype(np.float32)
            is_light = (row + col) % 2 == 0
            base = (base_light if is_light else base_dark).astype(np.float32)
            dist = float(np.linalg.norm(med - base))
            if dist > 20.0:
                outliers.append((dist, row, col, is_light))

    if len(outliers) != 2:
        return None, False, False

    def rc_to_alg(r: int, c: int) -> str:
        if bottom == "w":
            file_ch = chr(ord("a") + c)
            rank_ch = str(8 - r)
        else:
            file_ch = chr(ord("a") + (7 - c))
            rank_ch = str(r + 1)
        return file_ch + rank_ch

    sq1 = rc_to_alg(outliers[0][1], outliers[0][2])
    sq2 = rc_to_alg(outliers[1][1], outliers[1][2])
    has_light = any(o[3] for o in outliers)
    has_dark = any(not o[3] for o in outliers)
    return sq1 + sq2, has_light, has_dark


def parse_clock_text(raw_text: str) -> int | None:
    """Parse an OCR'd clock string (``MM:SS`` or ``MM:SS.t``) into integer seconds.

    Drops any trailing tenths digit (matching ``image_scrape_utils._parse_clock_layout``)
    so accounts with Lichess "Show clock tenths of seconds: Always" work cleanly.
    """
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    m = _CLOCK_RE.search(cleaned)
    if not m:
        return None
    mins = int(m.group(1))
    secs = int(m.group(2))
    if mins > 99 or secs >= 60:
        return None
    return mins * 60 + secs


def ocr_clock_seconds(clock_img: np.ndarray) -> int | None:
    """Run Tesseract OCR on a cropped clock image and return seconds, or None."""
    if clock_img is None or clock_img.size == 0:
        return None
    gray = cv2.cvtColor(clock_img, cv2.COLOR_BGR2GRAY) if clock_img.ndim == 3 else clock_img
    # Upscale 2x and binarise so Tesseract reads clean dark text on white bg
    up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Ensure dark text on white background for Tesseract
    if float(np.mean(thresh)) < 127.0:
        thresh = 255 - thresh
    try:
        txt = pytesseract.image_to_string(
            thresh,
            config="--psm 7 -c tessedit_char_whitelist=0123456789:.",
        )
    except (pytesseract.TesseractError, OSError, RuntimeError):
        return None
    return parse_clock_text(txt)


def parse_result_text(raw_text: str) -> str | None:
    """Parse OCR'd text from the Lichess middle panel into a result label."""
    if not raw_text:
        return None
    t = raw_text.lower()
    if "1/2" in t or "½" in t or "draw" in t or "stalemate" in t or "repetition" in t:
        return "draw"
    if re.search(r"\b1\s*[-–—]\s*0\b", t) or "white is victorious" in t or "black resigned" in t or "black time out" in t:
        return "white_win"
    if re.search(r"\b0\s*[-–—]\s*1\b", t) or "black is victorious" in t or "white resigned" in t or "white time out" in t:
        return "black_win"
    return None


def ocr_result_panel(
    frame: np.ndarray,
    top_clock: dict[str, int],
    bottom_clock: dict[str, int],
    board: dict[str, int],
) -> str | None:
    """OCR the region between top and bottom clocks to detect a game result."""
    x0 = max(0, min(top_clock["x"], bottom_clock["x"]) - 10)
    x1 = min(frame.shape[1], board["x"] + board["size"] + int(board["size"] * 0.45))
    y0 = top_clock["y"] + top_clock["height"]
    y1 = bottom_clock["y"]
    if y1 - y0 < 30 or x1 - x0 < 50:
        return None

    crop = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float(np.mean(thresh)) < 127.0:
        thresh = 255 - thresh
    try:
        txt = pytesseract.image_to_string(thresh, config="--psm 6")
    except (pytesseract.TesseractError, OSError, RuntimeError):
        return None
    return parse_result_text(txt)


# chess.com centre result-modal geometry and dark-pixel test, matching
# sites/chess_com.py so the calibrator recognises chess.com endings (and avoids
# saving modal-obscured boards as start1/play frames).
CHESS_COM_MODAL_HALF_W = 0.107
CHESS_COM_MODAL_HALF_H = 0.15
CHESS_COM_MODAL_DARK_MAX_CH = 70
CHESS_COM_MODAL_DARK_FRACTION = 0.20


def parse_chess_com_modal_text(raw_text: str, bottom_side: str | None = None) -> str | None:
    """Parse OCR'd text from the chess.com centre result modal into a result label."""
    if not raw_text:
        return None
    t = raw_text.lower()
    if "aborted" in t:
        return "aborted"
    if "draw" in t or "stalemate" in t or "repetition" in t or "agreement" in t:
        return "draw"
    if "white won" in t:
        return "white_win"
    if "black won" in t:
        return "black_win"
    if "you won" in t:
        if bottom_side == "w":
            return "white_win"
        if bottom_side == "b":
            return "black_win"
    return None


def detect_chess_com_modal(
    frame: np.ndarray,
    board: dict[str, int],
    bottom_side: str | None = None,
) -> tuple[bool, str | None]:
    """Detect whether chess.com's dark game-over modal is covering the board centre.

    Returns ``(modal_visible, result_label)``. When no modal is present,
    returns ``(False, None)`` without running OCR.
    """
    bx, by, bsize = board["x"], board["y"], board["size"]
    cx = bx + bsize // 2
    cy = by + bsize // 2
    half_w = int(bsize * CHESS_COM_MODAL_HALF_W)
    half_h = int(bsize * CHESS_COM_MODAL_HALF_H)
    x0 = max(0, cx - half_w)
    x1 = min(frame.shape[1], cx + half_w)
    y0 = max(0, cy - half_h)
    y1 = min(frame.shape[0], cy + half_h)
    if x1 <= x0 or y1 <= y0:
        return False, None

    band = frame[y0:y1, x0:x1]
    dark_frac = float((band.max(axis=2) < CHESS_COM_MODAL_DARK_MAX_CH).mean())
    if dark_frac < CHESS_COM_MODAL_DARK_FRACTION:
        return False, None

    # Modal is visible — OCR its upper half (using a slightly wider crop than
    # the conservative dark-fraction band so titles like "White Won" / "Game
    # Aborted" are never clipped at the edges).
    ocr_half_w = int(bsize * 0.16)
    ox0 = max(0, cx - ocr_half_w)
    ox1 = min(frame.shape[1], cx + ocr_half_w)
    oy1 = max(y0 + 1, cy)
    title_band = frame[y0:oy1, ox0:ox1]
    gray = cv2.cvtColor(title_band, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float(np.mean(thresh)) < 127.0:
        thresh = 255 - thresh
    try:
        txt = pytesseract.image_to_string(thresh, config="--psm 6")
    except (pytesseract.TesseractError, OSError, RuntimeError):
        return True, None
    return True, parse_chess_com_modal_text(txt, bottom_side=bottom_side)


def digits_in_time(seconds: int, leading_zero_minutes: bool = True) -> set[str]:
    """Return the set of digit characters shown for ``seconds``.

    When ``leading_zero_minutes`` is False (chess.com renders ``1:45`` rather
    than ``01:45``), the tens-of-minutes zero is only included when minutes
    >= 10 so ``0`` is not falsely marked as captured from e.g. ``1:45``.
    """
    mins = seconds // 60
    secs = seconds % 60
    digits = {str(mins % 10), str(secs // 10), str(secs % 10)}
    if leading_zero_minutes or mins >= 10:
        digits.add(str(mins // 10))
    return digits


def write_sidecar(
    image_path: Path,
    fen: str | None = None,
    top_time: int | None = None,
    bottom_time: int | None = None,
    side: str | None = None,
    move: str | None = None,
    result: str | None = None,
) -> Path:
    """Write a ``<stem>_fen.txt`` sidecar in the exact format ``offline_fitter`` reads."""
    lines = [fen or ""]
    if top_time is not None:
        lines.append(f"top:{top_time}")
    if bottom_time is not None:
        lines.append(f"bottom:{bottom_time}")
    if result:
        lines.append(f"result:{result}")
    if move:
        lines.append(f"move:{move}")
    if side:
        lines.append(f"side:{side}")
    gt_path = image_path.parent / f"{image_path.stem}_fen.txt"
    gt_path.write_text("\n".join(lines) + "\n")
    return gt_path


# ---------------------------------------------------------------------------
# Coverage tracking & missing-item audit
# ---------------------------------------------------------------------------

@dataclass
class CaptureCoverage:
    """Tracks everything captured across existing + new screenshots."""

    states: dict[str, int] = field(default_factory=dict)
    has_start_fen: bool = False
    digit_counts: dict[str, int] = field(default_factory=lambda: {d: 0 for d in ALL_DIGITS})
    results: set[str] = field(default_factory=set)
    has_highlight_light: bool = False
    has_highlight_dark: bool = False

    def load_existing(self, output_dir: Path, site: str = DEFAULT_SITE) -> None:
        """Scan an existing screenshot folder so sessions can be resumed."""
        if not output_dir.exists():
            return
        leading_zero = site != "chess_com"
        for png in sorted(output_dir.glob("*.png")):
            stem = png.stem.lower()
            for state in ("start1", "start2", "play", "end1", "end2"):
                if state in stem:
                    self.states[state] = self.states.get(state, 0) + 1
                    break
            gt_file = png.parent / f"{png.stem}_fen.txt"
            if not gt_file.exists():
                continue
            lines = gt_file.read_text().splitlines()
            if lines and lines[0].strip():
                self.has_start_fen = True
            for line in lines[1:]:
                low = line.strip().lower()
                if low.startswith(("top:", "bottom:")):
                    try:
                        secs = int(low.split(":", 1)[1].strip())
                        if "play" in stem:
                            for d in digits_in_time(secs, leading_zero_minutes=leading_zero):
                                self.digit_counts[d] = self.digit_counts.get(d, 0) + 1
                    except ValueError:
                        pass
                elif low.startswith("result:"):
                    res = low.split(":", 1)[1].strip()
                    if res in ALL_RESULTS:
                        self.results.add(res)
                elif low.startswith("move:"):
                    mv = low.split(":", 1)[1].strip()
                    if len(mv) == 4:
                        for sq_name in (mv[:2], mv[2:]):
                            f_idx = ord(sq_name[0]) - ord("a")
                            r_idx = int(sq_name[1]) - 1
                            if (f_idx + r_idx) % 2 == 1:
                                self.has_highlight_light = True
                            else:
                                self.has_highlight_dark = True

    def missing_digits(self) -> list[str]:
        return [d for d in ALL_DIGITS if self.digit_counts.get(d, 0) == 0]

    def missing_results(self) -> list[str]:
        return [r for r in ALL_RESULTS if r not in self.results]

    def status_line(self, site: str = DEFAULT_SITE) -> str:
        if site == "chess_com":
            state_keys = ("start1", "play", "end1")
        else:
            state_keys = ("start1", "start2", "play", "end1")
        states_str = ", ".join(
            f"{s}:{self.states.get(s, 0)}" for s in state_keys
        )
        digits_str = "".join(d if self.digit_counts.get(d, 0) > 0 else "." for d in ALL_DIGITS)
        hl_str = (
            ("L" if self.has_highlight_light else ".")
            + ("D" if self.has_highlight_dark else ".")
        )
        fen_str = "OK" if self.has_start_fen else "MISSING"
        base = (
            f"states=[{states_str}] | pieces(start_fen)={fen_str} | "
            f"digits=[{digits_str}] | hl=[{hl_str}]"
        )
        if site == "chess_com":
            return base
        res_str = ",".join(sorted(self.results)) if self.results else "none"
        return f"{base} | results=[{res_str}]"


def build_missing_report(
    coverage: CaptureCoverage,
    config: dict | None,
    profile_name: str,
    site: str,
) -> tuple[list[str], list[str]]:
    """Build ``(critical_gaps, optional_gaps)`` lists after fitting."""
    critical: list[str] = []
    optional: list[str] = []

    if config is None:
        critical.append(
            "Calibration fit failed — no frames with both a detected board and clocks were captured. "
            "Make sure a live game with clocks is visible on screen while playing."
        )
        return critical, optional

    coords = config.get("coordinates", {})
    detected_states = set(config.get("calibration_info", {}).get("clock_states_detected", []))

    if "play" not in detected_states:
        critical.append(
            "Missing `play` state clocks — play at least a few moves while clocks are ticking."
        )
    if "start1" not in detected_states:
        critical.append(
            "Missing `start1` state (game start before move 1) — let the watcher see the initial "
            "board for ~1s before playing move 1."
        )
    if site == "chess_com":
        # On chess.com clocks never move between game states and game end is
        # detected from the dark centre modal without end-state clock coords.
        if "end1" not in detected_states:
            optional.append(
                "No `end1` game-over modal screenshot captured (optional on chess.com — "
                "game end is detected from the centre modal without end-state clock coords)."
            )
    else:
        if "end1" not in detected_states:
            critical.append(
                "Missing `end1` state (game over screen) — finish a game (mate/resign/flag) and pause "
                "~2s on the game-over screen before starting a new game."
            )

        if "start2" not in detected_states:
            optional.append(
                "`start2` clock state was estimated rather than directly observed "
                "(optional; captured right after move 1 before move 2)."
            )
        if "end2" not in detected_states:
            optional.append(
                "`end2` clock state was estimated rather than directly observed "
                "(optional; Lichess alternate game-end layout)."
            )

    if not config.get("digit_positions"):
        critical.append(
            "Digit positions could not be calibrated from clock images (will use fallback positions)."
        )

    # Check extracted templates on disk
    progress_file = Path(__file__).parent / "templates" / profile_name / "extraction_progress.json"
    progress = {}
    if progress_file.exists():
        try:
            progress = json.loads(progress_file.read_text())
        except (OSError, json.JSONDecodeError):
            progress = {}

    pieces_prog = progress.get("pieces", {})
    missing_pieces = [p for p in ALL_PIECES if not pieces_prog.get(p)]
    if missing_pieces:
        critical.append(
            f"Missing piece templates ({len(missing_pieces)}/12): {', '.join(missing_pieces)}. "
            "Capture at least one `start1` frame showing the full starting board."
        )

    missing_real_digits = coverage.missing_digits()
    if missing_real_digits:
        optional.append(
            f"Clock digits not directly captured from live footage: {', '.join(missing_real_digits)} "
            "(filled from scaled fallbacks by offline_fitter). Play a little longer across more "
            "clock seconds (e.g. a 1+0 or 3+0 game ticking past :59..:10) to capture them natively."
        )

    if not coverage.has_highlight_light or not coverage.has_highlight_dark:
        which = []
        if not coverage.has_highlight_light:
            which.append("highlight_light")
        if not coverage.has_highlight_dark:
            which.append("highlight_dark")
        optional.append(
            f"Board highlight colour(s) not directly sampled from a known move: {', '.join(which)} "
            "(offline_fitter fell back to outlier/estimated values). Playing a few moves covering "
            "both light and dark squares fixes this."
        )

    results_prog = progress.get("results", {})
    missing_results = [r for r in ALL_RESULTS if not results_prog.get(r)]
    if missing_results and site == "lichess":
        optional.append(
            f"Missing game-end result template(s): {', '.join(missing_results)}. "
            "Re-run with the same `--profile` later and finish games with those outcomes "
            "(existing captures are kept and merged)."
        )

    if "board" not in coords:
        critical.append("Board coordinates missing from fitted config.")

    return critical, optional


# ---------------------------------------------------------------------------
# Lossless playthrough recorder & reader
# ---------------------------------------------------------------------------

class PlaythroughRecorder:
    """Writes bit-exact lossless FFV1 ``.mkv`` footage + frame timestamps."""

    def __init__(self, video_path: Path, fps: float = 2.5):
        self.video_path = Path(video_path)
        self.video_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.video_path.with_suffix(".meta.json")
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None
        self._t0: float | None = None
        self.timestamps: list[float] = []
        self.frame_size: tuple[int, int] | None = None  # (width, height)

    def write(self, frame_bgr: np.ndarray, timestamp: float | None = None) -> None:
        h, w = frame_bgr.shape[:2]
        if self._writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"FFV1")
            writer = cv2.VideoWriter(str(self.video_path), fourcc, self.fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open lossless FFV1 VideoWriter at {self.video_path}")
            self._writer = writer
            self.frame_size = (w, h)
        elif (w, h) != self.frame_size:
            # Keep writer geometry consistent if window size somehow changed
            frame_bgr = cv2.resize(frame_bgr, self.frame_size, interpolation=cv2.INTER_NEAREST)

        now = time.monotonic() if timestamp is None else timestamp
        if self._t0 is None:
            self._t0 = now
        self.timestamps.append(round(now - self._t0, 4))
        self._writer.write(frame_bgr)

    def close(self) -> int:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            meta = {
                "codec": "FFV1",
                "fps": self.fps,
                "frame_count": len(self.timestamps),
                "frame_size": list(self.frame_size) if self.frame_size else None,
                "timestamps": self.timestamps,
            }
            self.meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        return len(self.timestamps)


def iter_recorded_frames(video_path: Path):
    """Yield ``(timestamp_seconds, frame_bgr)`` from a recorded video file."""
    meta_path = video_path.with_suffix(".meta.json")
    timestamps: list[float] | None = None
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if isinstance(meta.get("timestamps"), list):
                timestamps = [float(t) for t in meta["timestamps"]]
        except (OSError, json.JSONDecodeError, ValueError):
            timestamps = None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open recorded video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 2.5
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ts = timestamps[idx] if (timestamps and idx < len(timestamps)) else (idx / fps)
            yield ts, frame
            idx += 1
    finally:
        cap.release()


def resolve_replay_videos(replay_path: Path) -> list[Path]:
    """Return sorted list of video files from a single path or directory."""
    if replay_path.is_file():
        return [replay_path]
    if replay_path.is_dir():
        exts = (".mkv", ".mp4", ".avi")
        files = [p for p in sorted(replay_path.iterdir()) if p.is_file() and p.suffix.lower() in exts]
        return files
    return []


# ---------------------------------------------------------------------------
# Live watcher loop
# ---------------------------------------------------------------------------

class LiveCalibrator:
    """Watches the screen (or replays recordings) and saves labelled calibration frames."""

    def __init__(
        self,
        profile: str,
        site: str = DEFAULT_SITE,
        output_dir: Path | None = None,
        interval: float = 0.4,
        visualise: bool = True,
        auto_fit: bool = True,
        record: bool = True,
        record_path: Path | None = None,
        replay: Path | None = None,
        fresh: bool = False,
    ):
        self.profile = profile
        self.site = site
        self.output_dir = (
            Path(output_dir)
            if output_dir
            else Path(__file__).parent / "offline_screenshots" / profile
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if fresh:
            removed = 0
            for pattern in ("*.png", "*_fen.txt"):
                for old_file in self.output_dir.glob(pattern):
                    old_file.unlink()
                    removed += 1
            if removed:
                print(f"Cleared {removed} existing capture files in {self.output_dir} (--fresh)")

        self.interval = interval
        self.visualise = visualise
        self.auto_fit = auto_fit
        self.replay = Path(replay) if replay else None

        # Only construct live screen capture / recorder when NOT replaying offline
        self.capture = None if self.replay else make_screen_capture()
        self.recorder: PlaythroughRecorder | None = None
        if record and not self.replay:
            if record_path is not None:
                vid_path = Path(record_path)
            else:
                ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
                vid_path = (
                    Path(__file__).parent / "recordings" / profile / f"{profile}_{ts_tag}.mkv"
                )
            fps = round(1.0 / max(0.05, interval), 2)
            self.recorder = PlaythroughRecorder(vid_path, fps=fps)

        self.board_detector = BoardDetector()
        self.clock_detector = ClockDetector()
        self.coverage = CaptureCoverage()
        self.coverage.load_existing(self.output_dir, site=self.site)

        self._stop_requested = False
        self._board: dict | None = None
        self._base_light: np.ndarray | None = None
        self._base_dark: np.ndarray | None = None
        self._current_side: str = "w"

        # Dynamic state tracking across frames
        self._start1_bottom_y: int | None = None
        self._play_bottom_y: int | None = None
        self._play_top_y: int | None = None
        self._prev_times: tuple[int | None, int | None] | None = None
        self._same_clock_since: float = 0.0
        self._last_saved_ts: dict[str, float] = {}
        self._frame_seq = self._next_sequence_number()
        self._last_status_printed = ""

    def _reset_session_tracking(self) -> None:
        """Reset transient per-video state between replayed recordings."""
        self._board = None
        self._base_light = None
        self._base_dark = None
        self._start1_bottom_y = None
        self._play_bottom_y = None
        self._play_top_y = None
        self._prev_times = None
        self._same_clock_since = 0.0
        self._last_saved_ts = {}

    def _next_sequence_number(self) -> int:
        existing = list(self.output_dir.glob("*.png"))
        return len(existing) + 1

    def _can_save(self, bucket: str, cooldown: float, now: float) -> bool:
        last = self._last_saved_ts.get(bucket)
        if last is None:
            return True
        return (now - last) >= cooldown

    def _save_capture(
        self,
        state: str,
        frame: np.ndarray,
        now: float,
        fen: str | None = None,
        top_time: int | None = None,
        bottom_time: int | None = None,
        side: str | None = None,
        move: str | None = None,
        result: str | None = None,
        note: str = "",
    ) -> Path:
        tag = f"{state}_{result}" if result and result not in state else state
        filename = f"{tag}_{self._frame_seq:03d}.png"
        self._frame_seq += 1
        img_path = self.output_dir / filename
        cv2.imwrite(str(img_path), frame)
        write_sidecar(
            img_path,
            fen=fen,
            top_time=top_time,
            bottom_time=bottom_time,
            side=side,
            move=move,
            result=result,
        )

        # Update coverage
        self.coverage.states[state] = self.coverage.states.get(state, 0) + 1
        if fen:
            self.coverage.has_start_fen = True
        if state == "play":
            leading_zero = self.site != "chess_com"
            for t_val in (top_time, bottom_time):
                if t_val is not None:
                    for d in digits_in_time(t_val, leading_zero_minutes=leading_zero):
                        self.coverage.digit_counts[d] = self.coverage.digit_counts.get(d, 0) + 1
        if result in ALL_RESULTS:
            self.coverage.results.add(result)

        self._last_saved_ts[tag] = now
        extra = f" ({note})" if note else ""
        print(f"  [+] Saved {filename}{extra}")
        self._print_status(force=True)
        return img_path

    def _print_status(self, force: bool = False) -> None:
        line = self.coverage.status_line(site=self.site)
        if force or line != self._last_status_printed:
            print(f"  Status: {line}")
            self._last_status_printed = line

    def _extract_clock_box(self, clock_det: dict, key: str) -> dict[str, int] | None:
        states = clock_det.get(key) or {}
        if not states:
            return None
        return next(iter(states.values()))

    def _process_frame(self, frame_bgr: np.ndarray, now: float | None = None) -> None:
        if now is None:
            now = time.monotonic()
        # 1. Detect or validate board
        board = self._board
        if board is None:
            board = self.board_detector.detect(frame_bgr)
            if board is None or board.get("confidence", 0) < 0.5:
                return
            self._board = board
            self.clock_detector.set_board(board)
            print(
                f"  [board] Locked at ({board['x']}, {board['y']}) "
                f"size={board['size']}px (conf={board['confidence']:.2f})"
            )

        bx, by, bsize = board["x"], board["y"], board["size"]
        if by + bsize > frame_bgr.shape[0] or bx + bsize > frame_bgr.shape[1]:
            self._board = None
            return
        board_img = frame_bgr[by:by + bsize, bx:bx + bsize]

        # Re-check board validity occasionally if colours look non-chessboard
        clock_det = self.clock_detector.detect(frame_bgr)
        if not clock_det:
            # Board may have navigated away (lobby); allow re-detection next tick
            fresh = self.board_detector.detect(frame_bgr)
            if fresh is None:
                self._board = None
            return

        top_box = self._extract_clock_box(clock_det, "top_clock")
        bot_box = self._extract_clock_box(clock_det, "bottom_clock")
        if not top_box or not bot_box:
            return

        top_crop = frame_bgr[
            top_box["y"]:top_box["y"] + top_box["height"],
            top_box["x"]:top_box["x"] + top_box["width"],
        ]
        bot_crop = frame_bgr[
            bot_box["y"]:bot_box["y"] + bot_box["height"],
            bot_box["x"]:bot_box["x"] + bot_box["width"],
        ]
        top_time = ocr_clock_seconds(top_crop)
        bot_time = ocr_clock_seconds(bot_crop)
        if top_time is None or bot_time is None:
            # Skip frames where ClockDetector matched non-clock text (e.g. lobby/editor)
            return

        cur_times = (top_time, bot_time)
        clock_ticked = False
        if self._prev_times is not None and cur_times != self._prev_times:
            # Verify plausible tick (at least one clock changed cleanly)
            t_changed = (
                top_time is not None
                and self._prev_times[0] is not None
                and 0 < abs(self._prev_times[0] - top_time) <= 10
            )
            b_changed = (
                bot_time is not None
                and self._prev_times[1] is not None
                and 0 < abs(self._prev_times[1] - bot_time) <= 10
            )
            if t_changed or b_changed:
                clock_ticked = True
                self._same_clock_since = now
        elif self._prev_times is None:
            self._same_clock_since = now
        self._prev_times = cur_times

        # 1b. chess.com centre result modal check — MUST run before start1/play
        # so a modal covering the board centre (including an aborted starting
        # board) is never saved as a start1 or play frame.
        if self.site == "chess_com":
            modal_visible, modal_result = detect_chess_com_modal(
                frame_bgr, board, bottom_side=self._current_side
            )
            if modal_visible:
                bucket = f"end1_{modal_result}" if modal_result else "end1"
                need_result = (
                    modal_result in ALL_RESULTS
                    and modal_result not in self.coverage.results
                )
                need_end_state = self.coverage.states.get("end1", 0) < 2
                if (need_result or need_end_state) and self._can_save(bucket, 6.0, now):
                    self._save_capture(
                        state="end1",
                        frame=frame_bgr,
                        now=now,
                        top_time=top_time,
                        bottom_time=bot_time,
                        side=self._current_side,
                        result=modal_result if modal_result in ALL_RESULTS else None,
                        note=f"game-over modal ({modal_result or 'title unread'})",
                    )
                return

        # 2. Check for starting position (start1)
        start_side = detect_starting_position(board_img)
        if start_side is not None:
            self._current_side = start_side
            self._base_light, self._base_dark = estimate_base_square_colours(board_img)
            if not clock_ticked:
                self._start1_bottom_y = bot_box["y"]
            if not clock_ticked and self.coverage.states.get("start1", 0) < 2 and self._can_save("start1", 4.0, now):
                self._save_capture(
                    state="start1",
                    frame=frame_bgr,
                    now=now,
                    fen=START_FEN,
                    top_time=top_time,
                    bottom_time=bot_time,
                    side=start_side,
                    note=f"starting board, side={start_side}, all 12 pieces",
                )
            return

        # Make sure we have base colours even if watcher started mid-game
        if self._base_light is None or self._base_dark is None:
            self._base_light, self._base_dark = estimate_base_square_colours(board_img)

        # 3 & 4 (Lichess-only): start2 shifted-clock state and side-panel /
        # shifted-clock game-end detection. On chess.com clocks never shift and
        # game-over modals were already handled in step 1b above.
        if self.site != "chess_com":
            # 3. Check for 1-ply-from-start (start2) before clocks start ticking.
            # Only tag as start2 when the clock actually shifted vertically from start1;
            # otherwise (e.g. Black waiting to reply to 1. e4) it is still the start1 layout.
            clock_shifted_from_start1 = (
                self._start1_bottom_y is not None
                and abs(bot_box["y"] - self._start1_bottom_y) >= 8
            )
            if (
                not clock_ticked
                and clock_shifted_from_start1
                and detect_one_ply_from_start(board_img)
                and top_time == bot_time
                and self.coverage.states.get("start2", 0) < 2
                and self._can_save("start2", 4.0, now)
            ):
                mv, hl_l, hl_d = detect_highlighted_move(
                    board_img, self._base_light, self._base_dark, bottom=self._current_side
                )
                if hl_l:
                    self.coverage.has_highlight_light = True
                if hl_d:
                    self.coverage.has_highlight_dark = True
                self._save_capture(
                    state="start2",
                    frame=frame_bgr,
                    now=now,
                    top_time=top_time,
                    bottom_time=bot_time,
                    side=self._current_side,
                    move=mv,
                    note="after move 1",
                )
                return

            # 4. Check for game end (shifted clocks or detected result text while clocks frozen)
            clocks_shifted_end = (
                self._play_bottom_y is not None
                and self._play_top_y is not None
                and (
                    (bot_box["y"] - self._play_bottom_y) >= 20
                    or (self._play_top_y - top_box["y"]) >= 20
                )
            )
            clocks_frozen = (now - self._same_clock_since) >= 2.5

            if clocks_shifted_end or clocks_frozen:
                result_label = ocr_result_panel(frame_bgr, top_box, bot_box, board)
                if result_label is not None or clocks_shifted_end:
                    bucket = f"end1_{result_label}" if result_label else "end1"
                    need_result = result_label is not None and result_label not in self.coverage.results
                    need_end_state = self.coverage.states.get("end1", 0) < 2
                    if (need_result or need_end_state) and self._can_save(bucket, 6.0, now):
                        self._save_capture(
                            state="end1",
                            frame=frame_bgr,
                            now=now,
                            top_time=top_time,
                            bottom_time=bot_time,
                            side=self._current_side,
                            result=result_label,
                            note=f"game end ({result_label or 'result text unread'})",
                        )
                    return

        # 5. Active play state: record play clock Y and capture useful digits / highlights
        if clock_ticked or (
            self._play_bottom_y is not None
            and abs(bot_box["y"] - self._play_bottom_y) <= 8
            and abs(top_box["y"] - self._play_top_y) <= 8
        ):
            if clock_ticked and self._play_bottom_y is None:
                self._play_bottom_y = bot_box["y"]
                self._play_top_y = top_box["y"]
                print(
                    f"  [play] Locked play-state clock Y: top={self._play_top_y}, "
                    f"bottom={self._play_bottom_y}"
                )

            mv, hl_l, hl_d = detect_highlighted_move(
                board_img, self._base_light, self._base_dark, bottom=self._current_side
            )

            # Decide if this play frame adds new coverage (skip tenths-of-a-second
            # clocks: <10s on Lichess, <20s on chess.com)
            min_digit_time = 20 if self.site == "chess_com" else 10
            leading_zero = self.site != "chess_com"
            digit_top = top_time if top_time >= min_digit_time else None
            digit_bot = bot_time if bot_time >= min_digit_time else None
            frame_digits: set[str] = set()
            if digit_top is not None:
                frame_digits |= digits_in_time(digit_top, leading_zero_minutes=leading_zero)
            if digit_bot is not None:
                frame_digits |= digits_in_time(digit_bot, leading_zero_minutes=leading_zero)

            adds_new_digit = any(self.coverage.digit_counts.get(d, 0) == 0 for d in frame_digits)
            adds_sparse_digit = any(self.coverage.digit_counts.get(d, 0) < 3 for d in frame_digits)
            adds_highlight = (
                (hl_l and not self.coverage.has_highlight_light)
                or (hl_d and not self.coverage.has_highlight_dark)
            )
            need_base_play = self.coverage.states.get("play", 0) < 3

            should_save = False
            reason_parts = []
            if need_base_play and self._can_save("play", 1.5, now):
                should_save = True
                reason_parts.append("play layout")
            if adds_new_digit and self._can_save("play_digit", 0.5, now):
                should_save = True
                new_ds = sorted(d for d in frame_digits if self.coverage.digit_counts.get(d, 0) == 0)
                reason_parts.append(f"new digits {''.join(new_ds)}")
            elif adds_highlight and self._can_save("play_hl", 0.8, now):
                should_save = True
                reason_parts.append(f"highlight {mv}")
            elif adds_sparse_digit and self._can_save("play_sparse", 2.0, now):
                should_save = True
                reason_parts.append("extra digit sample")

            if should_save:
                if hl_l:
                    self.coverage.has_highlight_light = True
                if hl_d:
                    self.coverage.has_highlight_dark = True
                time_desc = f"top={top_time}s bot={bot_time}s"
                self._save_capture(
                    state="play",
                    frame=frame_bgr,
                    now=now,
                    top_time=digit_top,
                    bottom_time=digit_bot,
                    side=self._current_side,
                    move=mv,
                    note=", ".join(reason_parts) + f" | {time_desc}",
                )

    def _run_replay(self) -> None:
        assert self.replay is not None
        videos = resolve_replay_videos(self.replay)
        if not videos:
            print(f"No recorded video files found at: {self.replay}")
            return

        print("=" * 70)
        print(f"Offline Replay Calibrator  |  profile='{self.profile}'  site='{self.site}'")
        print(f"Replaying {len(videos)} recording(s) from: {self.replay}")
        print(f"Saving extracted screenshots to: {self.output_dir}")
        print("=" * 70)
        self._print_status(force=True)

        total_frames = 0
        for vid in videos:
            print(f"\n[replay] {vid.name}")
            self._reset_session_tracking()
            vid_frames = 0
            for ts, frame_bgr in iter_recorded_frames(vid):
                if self._stop_requested:
                    break
                try:
                    self._process_frame(frame_bgr, now=ts)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [warn] replay frame error at t={ts:.1f}s: {exc}")
                vid_frames += 1
            total_frames += vid_frames
            print(f"  Processed {vid_frames} frames from {vid.name}")
            if self._stop_requested:
                break

        print(f"\nReplay finished ({total_frames} total frames processed).")

    def _run_live(self) -> None:
        assert self.capture is not None
        print("=" * 70)
        print(f"Live Auto-Calibrator  |  profile='{self.profile}'  site='{self.site}'")
        print(f"Saving screenshots to: {self.output_dir}")
        if self.recorder is not None:
            print(f"Recording lossless playthrough to: {self.recorder.video_path}")
        print("Play 1-2 games normally in your chess window.")
        print("Press Ctrl+C when finished to fit the profile and audit coverage.")
        print("=" * 70)
        self._print_status(force=True)

        try:
            while not self._stop_requested:
                t0 = time.monotonic()
                try:
                    raw = self.capture.capture()
                    frame_bgr = raw[:, :, :3].copy()
                    if self.recorder is not None:
                        self.recorder.write(frame_bgr, timestamp=t0)
                    self._process_frame(frame_bgr, now=t0)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [warn] capture/process error: {exc}")
                elapsed = time.monotonic() - t0
                sleep_for = max(0.05, self.interval - elapsed)
                # Short slices so Ctrl+C feels instant
                end_t = time.monotonic() + sleep_for
                while not self._stop_requested and time.monotonic() < end_t:
                    time.sleep(min(0.1, end_t - time.monotonic()))
        finally:
            if self.recorder is not None:
                n_frames = self.recorder.close()
                if n_frames > 0:
                    size_mb = self.recorder.video_path.stat().st_size / (1024 * 1024)
                    print(
                        f"\nSaved lossless recording ({n_frames} frames, {size_mb:.1f} MiB):\n"
                        f"  {self.recorder.video_path}"
                    )

    def run(self) -> dict | None:
        """Run live capture or offline replay, then fit calibration and audit gaps."""
        def _handle_sigint(signum, frame):
            self._stop_requested = True

        prev_handler = signal.signal(signal.SIGINT, _handle_sigint)
        try:
            if self.replay is not None:
                self._run_replay()
            else:
                self._run_live()
        finally:
            signal.signal(signal.SIGINT, prev_handler)

        print("\n" + "=" * 70)
        print("Running offline calibration fit...")
        print("=" * 70)

        config = None
        if self.auto_fit:
            output_json = str(
                Path(__file__).parent / "calibrations" / f"{self.profile}.json"
            )
            config = fit_from_screenshots(
                screenshots_dir=str(self.output_dir),
                save_to_config=True,
                output_path=output_json,
                profile_name=self.profile,
                site=self.site,
                extract_all=True,
                visualise=self.visualise,
            )

        self._print_audit_report(config)
        return config

    def _print_audit_report(self, config: dict | None) -> None:
        critical, optional = build_missing_report(
            self.coverage, config, self.profile, self.site
        )
        print("\n" + "=" * 70)
        print(f"CALIBRATION COVERAGE AUDIT — profile '{self.profile}'")
        print("=" * 70)
        print(f"Captured summary: {self.coverage.status_line(site=self.site)}")

        if not critical and not optional:
            print("\nALL GOOD! Every state, piece, digit, highlight, and result was captured.")
        else:
            if critical:
                print("\n[MISSING — REQUIRED FOR RELIABLE PLAY]")
                for item in critical:
                    print(f"  ✗ {item}")
            else:
                print("\n[REQUIRED ITEMS] All required calibration items are present!")

            if optional:
                print("\n[MISSING — OPTIONAL / NICE-TO-HAVE]")
                for item in optional:
                    print(f"  ⚠ {item}")

        print(
            "\nTo top up anything missing, just re-run the same command — "
            "existing captures in\n"
            f"  {self.output_dir}\n"
            "are kept and combined automatically."
        )
        if self.recorder is not None and self.recorder.video_path.exists():
            print(
                "\nRe-calibrate offline later from your saved recording(s) with:\n"
                f"  venv/bin/python -m auto_calibration.live_calibrator "
                f"--profile {self.profile} --site {self.site} "
                f"--replay {self.recorder.video_path.parent} --fresh"
            )
        if config is not None and not critical:
            print(
                "\nTest your profile live with:\n"
                f"  venv/bin/python main.py --calibration-profile {self.profile} --debug"
            )
        print("=" * 70)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Watch live games (or replay recorded playthroughs), capture calibration "
            "screenshots automatically, fit profile, and audit missing coverage."
        )
    )
    parser.add_argument(
        "--profile",
        type=str,
        required=True,
        help="Calibration profile name (saved to auto_calibration/calibrations/<profile>.json)",
    )
    parser.add_argument(
        "--site",
        type=str,
        default=DEFAULT_SITE,
        choices=["lichess", "chess_com"],
        help=f"Chess site being played (default: {DEFAULT_SITE})",
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Screenshot directory (default: auto_calibration/offline_screenshots/<profile>)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.4,
        help="Polling interval in seconds (default: 0.4)",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Disable automatic lossless playthrough recording during live capture",
    )
    parser.add_argument(
        "--record-path",
        type=str,
        default=None,
        help="Custom output .mkv path for lossless recording (default: auto_calibration/recordings/<profile>/...)",
    )
    parser.add_argument(
        "--replay",
        type=str,
        default=None,
        help="Replay a recorded .mkv file or directory of recordings offline (no display needed)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Clear existing screenshots in the profile folder before capturing/replaying",
    )
    parser.add_argument(
        "--no-visualise",
        action="store_true",
        help="Skip saving overlay visualisations during the final fit",
    )
    parser.add_argument(
        "--no-fit",
        action="store_true",
        help="Only capture/extract screenshots; skip running offline_fitter at the end",
    )
    args = parser.parse_args(argv)

    if not args.replay:
        init_platform()

    calibrator = LiveCalibrator(
        profile=args.profile,
        site=args.site,
        output_dir=Path(args.dir) if args.dir else None,
        interval=args.interval,
        visualise=not args.no_visualise,
        auto_fit=not args.no_fit,
        record=not args.no_record,
        record_path=Path(args.record_path) if args.record_path else None,
        replay=Path(args.replay) if args.replay else None,
        fresh=args.fresh,
    )
    config = calibrator.run()
    return 0 if (args.no_fit or config is not None) else 1


if __name__ == "__main__":
    sys.exit(main())
