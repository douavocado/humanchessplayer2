"""
chess.com site behaviour.

The important divergence from Lichess is game-end detection. Lichess moves its
clock when a game ends, which is what makes "a clock reads at the end-state
coordinates" a usable signal there. chess.com's clock sits at identical
coordinates in every game state, so that test is true during ordinary play and
carries no information - it is therefore not merely reordered here, it is
absent. chess.com instead covers the board centre with a result modal, and
that modal is what this site keys off.
"""

import re
import time

import chess
import cv2
import numpy as np
import pytesseract

from chessimage.image_scrape_utils import (
    SCREEN_CAPTURE,
    START_X,
    START_Y,
    STEP,
    capture_board,
    capture_bottom_clock,
    capture_top_clock,
    get_fen_from_image,
    read_clock,
)

from .base import GameEndSignal, Site, parse_rematch_action

# Modal geometry, as fractions of board size. Measured across the end-state
# screenshot corpus: the modal is horizontally fixed and vertically centred on
# the board centre, 0.214 x board size wide, with only its height varying by
# ending type (392-492px on an 1872px board). The search band is padded
# generously in y to contain the tallest of them.
MODAL_HALF_WIDTH_RATIO = 0.107
MODAL_HALF_HEIGHT_RATIO = 0.15

# A pixel is "modal dark" when every channel is below this. The modal body is
# near-black (~(33,36,38)); board squares are far brighter in at least one
# channel for every theme measured.
MODAL_DARK_MAX_CHANNEL = 70

# Fraction of the centre band that must be modal-dark to call the game over.
# Measured separation across the corpus: 0.401-0.647 for the eight ended
# games, 0.000-0.067 for the twenty-one in-play frames. This threshold sits in
# a 6x gap, so it is not finely tuned and should not need to be.
MODAL_DARK_FRACTION = 0.20

# A dark centre band is only a result modal if the board OUTSIDE the band is
# still on screen: any black frame (blank/loading page, another tab or window,
# a browser that navigated away mid-game) is dark *everywhere*, and the band
# test alone calls that a game over. Measured: real end-state frames 0.01-0.28
# dark outside the band (board squares made up of light and dark colours), a
# blank black page 1.0. This threshold sits in the middle of that gap.
MODAL_OUTSIDE_MAX_DARK_FRACTION = 0.60

# Confidence needed to name which ending the modal shows.
TITLE_MATCH_THRESHOLD = 0.75

# Dismissed-modal post-game fallback: when a move click lands right as the
# game ends (e.g. a 0:00 timeout scramble), clicking the board dismisses the
# centre modal. The right-hand panel still shows the bright green "Game
# Review" button above "+ New X min" / "Rematch". A <1ms HSV pre-check gates
# OCR so active play (where green_fraction is ~0.00) pays zero OCR cost.
POST_GAME_GREEN_MIN_FRACTION = 0.08
POST_GAME_OCR_INTERVAL = 1.5
_POST_GAME_PANEL_RE = re.compile(
    r"(?:game\s+review|\brematch\b|\bnew\s+\d+\s*min\b|\bnext\s+arena\b)",
    re.IGNORECASE,
)
_NEXT_ARENA_RE = re.compile(r"next\s+arena", re.IGNORECASE)
_ARENA_FINISHED_RE = re.compile(
    r"(?:\bfinished\b|\bcompleted\b|tournament\s+ended|\b00:00\b)",
    re.IGNORECASE,
)
_VARIANT_EXCLUSIONS = ("swiss", "bughouse", "kingofthehill", "crazyhouse", "3check", "chess960", "quad")
_TC_ARENA_SHORTHAND = {
    "1+0": "1+0bulletarena",
    "2+1": "2+1bulletarena",
    "3+0": "3+0blitzarena",
    "3+2": "3+2blitzarena",
    "5+0": "5+0blitzarena",
    "10+0": "10+0rapidarena",
}

# --- lobby geometry -------------------------------------------------------
# Offsets are in board steps from the board origin, matching how the Lichess
# client has always expressed its lobby positions. Measured from the
# find_new_game_* screenshots. The left-nav entries are really anchored to the
# window rather than the board, so board-relative is a convention borrowed for
# consistency rather than a claim about how the page reflows.
PLAY_MENU_OFFSET = (-2.71, 0.06)        # left nav "Play"
PLAY_ONLINE_OFFSET = (9.14, 0.40)       # "Play Online" card on the /play panel
TIME_CONTROL_DROPDOWN_OFFSET = (9.21, 0.25)   # the "1 min (Bullet)" selector
START_GAME_FALLBACK_OFFSET = (9.21, 0.52)     # used only if colour search fails

# How long to wait for the New Game panel after asking for it. Page loads
# vary from instant to seconds, and every click after this point is at a
# fixed position, so a fixed sleep is the wrong tool - see
# _wait_for_new_game_panel.
NEW_GAME_PANEL_TIMEOUT = 6.0
NEW_GAME_PANEL_POLL = 0.4
# Give the first Play Online click time to navigate before re-clicking the
# card; otherwise a slow load makes the retry land on the already-loaded
# New Game panel at the card's coordinates (which is inside its time-control
# dropdown) and opens the grid unexpectedly.
NEW_GAME_PANEL_SETTLE = 0.8

# The time-control grid, once the dropdown is open: three columns by category
# row. chess.com's default grid has no 5+3, so that control is unreachable
# here without "More Time Controls".
#
# The right-hand lobby panel is ~432 CSS px wide at both 1080p and 4K while the
# board scales with the window, so panel controls are NOT reliably placed by
# board-relative offsets. Locate them from the green Start Game button's box
# (whose width equals the grid width) and OCR; the old board-relative offsets
# below are last-resort only for the case where that box couldn't be measured.
_TC_COLUMN_OFFSETS = (8.58, 9.20, 9.83)
_TC_ROW_OFFSETS = {'bullet': 1.09, 'blitz': 1.45, 'rapid': 1.81}
# Offsets in board steps from the collapsed Start Game button's centre to the
# centre of each expanded grid row, and to the collapsed dropdown above it.
_TC_ROW_OFFSETS_FROM_START_CENTER = {'bullet': 1.25, 'blitz': 2.08, 'rapid': 2.90}
_TC_DROPDOWN_FROM_START_CENTER = -0.60

# Waiting for the expanded grid / for a clicked control to register must be
# polled, not fixed-slept: a slow page load can push the grid's render past a
# short fixed delay, and a missed selection silently leaves chess.com on its
# default 1+0 (60s) - which then fails new-game detection against an expected
# 180s clock.
TC_GRID_TIMEOUT = 3.0
TC_GRID_POLL = 0.15
TC_SELECTION_SETTLE = 0.5
TC_SELECTION_RECHECK = 0.3
TC_SELECTION_ATTEMPTS = 3
TIME_CONTROL_CELLS = {
    "1+0":   (0, 'bullet'),
    "1+1":   (1, 'bullet'),
    "2+1":   (2, 'bullet'),
    "3+0":   (0, 'blitz'),
    "3+2":   (1, 'blitz'),
    "5+0":   (2, 'blitz'),
    "10+0":  (0, 'rapid'),
    "10+5":  (1, 'rapid'),
    "15+10": (2, 'rapid'),
}

# Search box for the green "Start Game" button, board-relative.
START_GAME_SEARCH_BOX = (8.27, -0.15, 1.88, 3.63)   # x, y, w, h in steps

# --- "are we on a game page at all?" --------------------------------------
# The move-navigation bar (|< < > > >|) under the moves list. It exists on
# every game page and on no lobby screen, which is the one thing the clock and
# the board cannot tell us apart: the lobby renders a full-time clock over a
# starting-position preview board, and so does a game that has just begun.
#
# Board-relative like the other panel geometry here, and measured across the
# corpus at 3840x2160 (x 2700-3180, y 2040-2102 in absolute pixels).
GAME_CONTROLS_BOX = (8.18, 7.93, 2.05, 0.27)   # x, y, w, h in steps

# The bar is read as "content brighter than the panel it sits on" rather than
# as an absolute colour, so a theme change moves both together. Measured
# separation over the corpus: 0.063-0.135 of the band on every game page
# (playing, ended, aborted), and 0.000 on every lobby screen - the lobby panel
# is *perfectly* flat there, so the threshold is only guarding against stray
# antialiasing, not splitting a distribution.
GAME_CONTROLS_CONTRAST = 12
GAME_CONTROLS_MIN_FRACTION = 0.03

# --- "is a game still being played?" ---------------------------------------
# Asked before seeking, where the answer has to be liveness, not "a clock is
# readable" - chess.com's clock keeps showing the final time on a finished
# board, so the readable test is true forever after a game ends. A ticking
# clock is the one unambiguous statement that a game is in progress: at least
# one side's clock always runs during play (white's from the moment the game
# starts), and both freeze the instant it ends.
#
# The wait is affordable *here* - it happens between games - which is why the
# same test is deliberately not used in detect_new_game, where it would cost
# a second of our own clock at the start of every game.
CLOCK_TICK_WAIT = 1.2
# A tick over that wait is a second or two. Anything larger is not a tick but
# a different clock (a new game, a misread), and must not read as liveness.
CLOCK_TICK_MAX_DROP = 6


class ChessComSite(Site):
    name = "chess_com"
    home_url = "https://www.chess.com/play/online"

    # The clock never moves between game states, so clock position cannot be
    # used to infer that a game has started or ended. There is exactly one
    # clock box to calibrate and no end-state box at all, which is why
    # end_clock_states is empty rather than a repeat of the play coordinates.
    clock_position_varies_by_state = False
    live_clock_states = ("play",)
    end_clock_states = ()

    # chess.com has no berserk mechanic, but its arenas have a "Next Arena Game"
    # button that queues back into the arena lobby after each game.
    supports_berserk = False
    supports_back_to_lobby = True

    # A queued premove is drawn at its destination square before the server
    # confirms it, so the scraped position can legitimately run ahead of the
    # confirmed game state.
    renders_premoves_on_board = True

    # chess.com's modal title is player-relative when we win ("You Won!") but
    # colour-relative when we lose ("White Won"), so the logical names are not
    # symmetric. Every entry is optional - naming the ending is a bonus, since
    # modal *presence* already answers whether the game is over.
    result_template_files = {
        'we_won':    'we_won_result.png',
        'white_won': 'whitewin_result.png',
        'black_won': 'blackwin_result.png',
        'draw':      'draw_result.png',
        'aborted':   'aborted_result.png',
    }
    optional_result_templates = frozenset(result_template_files)

    def __init__(self):
        self._title_refs = None
        self._screen_size = None

    def _get_screen_size(self):
        """Lazily query (width, height) of the active screen, or None if unavailable."""
        if self._screen_size is None:
            try:
                full = SCREEN_CAPTURE.capture()
                if full is not None and full.ndim >= 2 and full.shape[0] > 0 and full.shape[1] > 0:
                    self._screen_size = (int(full.shape[1]), int(full.shape[0]))
            except Exception:
                return None
        return self._screen_size

    def _capture_clamped(self, x0, y0, w, h):
        """Capture a region clamped to screen bounds (avoids X11 BadMatch on 4K/narrow displays)."""
        x0 = max(0, int(x0))
        y0 = max(0, int(y0))
        w = int(w)
        h = int(h)
        screen = self._get_screen_size()
        if screen is not None:
            sw, sh = screen
            if x0 >= sw or y0 >= sh:
                return None
            w = min(w, sw - x0)
            h = min(h, sh - y0)
        if w <= 0 or h <= 0:
            return None
        try:
            shot = SCREEN_CAPTURE.capture((x0, y0, w, h))
            if shot is None or shot.size == 0:
                return None
            return shot.copy()[:, :, :3], (x0, y0)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # templates
    # ------------------------------------------------------------------
    def _title_references(self):
        if self._title_refs is None:
            refs = []
            try:
                from auto_calibration.config import get_config
                from auto_calibration.template_extractor import TemplateExtractor
                extractor = TemplateExtractor(
                    template_dir=str(get_config().get_template_dir()))
                templates = extractor.load_result_templates(self.result_template_files)
                for name, ref in (templates or {}).items():
                    if ref is not None:
                        refs.append((name, cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)))
            except Exception:
                refs = []
            self._title_refs = refs
        return self._title_refs

    # ------------------------------------------------------------------
    # modal
    # ------------------------------------------------------------------
    def _centre_band(self):
        """The board-centre crop the modal would occupy, or None."""
        board = capture_board()
        if board is None or board.size == 0:
            return None
        h, w = board.shape[:2]
        half_w = int(w * MODAL_HALF_WIDTH_RATIO)
        half_h = int(h * MODAL_HALF_HEIGHT_RATIO)
        cx, cy = w // 2, h // 2
        return board[cy - half_h:cy + half_h, cx - half_w:cx + half_w]

    @staticmethod
    def _dark_fraction(band):
        return float((band.max(axis=2) < MODAL_DARK_MAX_CHANNEL).mean())

    def _modal_band_scores(self):
        """(band, band_dark_fraction, outside_dark_fraction) for the centre
        crop, or None when the board cannot be captured.

        ``outside_dark_fraction`` is the dark fraction of the rest of the board
        crop after removing the band: a real result modal sits on a still
        visible chessboard, while a dark/broken page is dark everywhere.
        """
        board = capture_board()
        if board is None or board.size == 0:
            return None
        h, w = board.shape[:2]
        half_w = int(w * MODAL_HALF_WIDTH_RATIO)
        half_h = int(h * MODAL_HALF_HEIGHT_RATIO)
        cx, cy = w // 2, h // 2
        y0, y1 = cy - half_h, cy + half_h
        x0, x1 = cx - half_w, cx + half_w
        dark = board.max(axis=2) < MODAL_DARK_MAX_CHANNEL
        band = board[y0:y1, x0:x1]
        band_dark = float(dark[y0:y1, x0:x1].mean())
        outside = np.ones((h, w), dtype=bool)
        outside[y0:y1, x0:x1] = False
        outside_dark = float(dark[outside].mean())
        return band, band_dark, outside_dark

    def _result_modal_band(self):
        """The centre band when a result modal is genuinely on screen, else None.

        Requires both a modal-dark centre band and a still-visible board around
        it. The band test alone also fires on a completely dark frame (blank
        page, loading screen, tab switched to another page), which used to end
        the game in the bot's view while the real game carried on (2026-12-22
        Game 1: an extension onboarding tab replaced the game page mid-game).
        """
        scores = self._modal_band_scores()
        if scores is None:
            return None
        band, band_dark, outside_dark = scores
        if band_dark < MODAL_DARK_FRACTION:
            return None
        if outside_dark >= MODAL_OUTSIDE_MAX_DARK_FRACTION:
            return None
        return band

    def _identify_ending(self, band):
        """Best-matching modal title within the band, or None."""
        refs = self._title_references()
        if not refs:
            return None, 0.0
        try:
            band_gray = cv2.cvtColor(np.ascontiguousarray(band), cv2.COLOR_BGR2GRAY)
        except Exception:
            return None, 0.0
        best_name, best_score = None, 0.0
        for name, ref in refs:
            if band_gray.shape[0] < ref.shape[0] or band_gray.shape[1] < ref.shape[1]:
                continue
            score = float(cv2.matchTemplate(band_gray, ref, cv2.TM_CCOEFF_NORMED).max())
            if score > best_score:
                best_name, best_score = name, score
        if best_score > TITLE_MATCH_THRESHOLD:
            return best_name, best_score
        return None, best_score

    # ------------------------------------------------------------------
    # new game
    # ------------------------------------------------------------------
    def detect_new_game(self, expected_time=None):
        """
        A new game is a readable clock at the (only) clock position, showing
        the expected starting time, over a starting-position board, on a page
        that is actually a game.

        Unlike Lichess there is no start-state clock position to look for and
        so no vertical-offset check to distinguish it from the play clock -
        the board and the game-page test are doing that work here instead.
        """
        res = read_clock(capture_bottom_clock(state="play"))
        if res is None:
            return None
        if not self.clock_matches_new_game(res, expected_time):
            return None

        # A start-like board plus a full clock is not enough on its own here,
        # because two screens that are not a live game look exactly like one.
        # An *aborted* game leaves the starting position on the board with the
        # clock still at full time, and the lobby renders a preview board at
        # the starting position beside a clock showing the selected time
        # control. Lichess separates these with its start-state clock
        # coordinates; chess.com's clock never moves, so the discriminators
        # have to come from the rest of the screen.
        if self.game_over_screen_visible():
            return None

        # Positive evidence that this is a game page, not a lobby one. The
        # Start Game button alone is not that evidence: it is absent on the
        # /play panel once a seek is running ("Searching.." replaces it) and
        # on any other lobby state that does not happen to show it, and the
        # board and clock look identical throughout. Both were live false
        # positives - the bot "found" a game on the Play Online page and again
        # while queueing, then played into a board nobody was moving.
        if self._game_controls_visible() is False:
            return None
        if self._find_start_game_button() is not None:
            # The Start Game button only exists in the lobby.
            return None
        if self._is_arena_lobby_visible():
            # Arena lobby shows a starting preview board + full clock while
            # waiting for pairing, and its dark "X Cancel" button sits inside
            # GAME_CONTROLS_BOX.
            return None
        if self._is_casual_lobby_visible():
            # An expanded time-control dropdown on /play/online pushes
            # "Custom Challenge / Play a Friend / Tournaments" into
            # GAME_CONTROLS_BOX and pushes Start Game down the panel; likewise
            # the "Searching.. / Cancel" queue screen is not a started game.
            return None

        try:
            start_like = self.start_like_board_fens()
            board_img = capture_board()
            for bottom in ("w", "b"):
                fen = get_fen_from_image(board_img, bottom=bottom, fast_mode=True)
                if chess.Board(fen).board_fen() in start_like:
                    return res
        except Exception:
            return None
        return None

    # ------------------------------------------------------------------
    # is a game still being played?
    # ------------------------------------------------------------------
    def _read_clocks(self):
        readings = []
        for capture in (capture_bottom_clock, capture_top_clock):
            try:
                readings.append(read_clock(capture(state="play")))
            except Exception:
                readings.append(None)
        return readings

    def _clock_is_ticking(self, wait=CLOCK_TICK_WAIT):
        """Whether either clock counts down over `wait` seconds."""
        before = self._read_clocks()
        if all(reading is None for reading in before):
            return False
        time.sleep(wait)
        after = self._read_clocks()
        for was, now in zip(before, after):
            if was is None or now is None:
                continue
            if 0 < was - now <= CLOCK_TICK_MAX_DROP:
                return True
        return False

    def live_game_on_screen(self):
        """
        Whether a game is still being played, for the pre-seek guard.

        The inherited "a clock is readable at a live clock position" test
        cannot answer this here: chess.com has one clock position, it never
        moves, and a finished game goes on showing the time it ended with. So
        the test was true on every dead board, and the only thing standing
        between it and a refused seek was the result modal - which chess.com
        replaces with its analysis panel a few seconds after the game ends.
        The bot therefore refused to seek after most of its games, and only
        got away with it on the *retry* after the new-game wait timed out.

        Ticking is asked instead, which is what the guard actually means.
        """
        # Conclusive and free, and it skips the wait below.
        if self.game_over_screen_visible():
            return None
        if not self._clock_is_ticking():
            return None
        return "a clock is ticking at the play position"

    # ------------------------------------------------------------------
    # interaction
    # ------------------------------------------------------------------
    def resign(self, actions):
        """
        Locate and click the resign control on chess.com.

        Tries dynamic OCR in the lower right-hand panel first so bottom
        overlays (such as the "<Opponent> is streaming" banner that shifts the
        Draw / Resign bar ~50px upward) don't cause the click to miss, falling
        back to the calibrated static coordinate if OCR finds nothing.

        A single click resigns outright on chess.com - there is no
        confirmation step to handle.
        """
        cal_pos = None
        try:
            from auto_calibration.config import get_config
            cal_pos = get_config().get_resign_button_position()
        except Exception:
            cal_pos = None

        dyn_pos = None
        try:
            from auto_calibration.button_detector import find_chess_com_resign_button
            full_img = SCREEN_CAPTURE.capture()
            if full_img is not None and full_img.size > 0:
                img_h, img_w = full_img.shape[:2]
                if cal_pos is not None:
                    cx, cy = cal_pos
                    search_region = (
                        max(0, int(cx) - 260),
                        max(0, int(cy) - 180),
                        min(img_w, int(cx) + 260),
                        min(img_h, int(cy) + 80),
                    )
                else:
                    search_region = None
                dyn_pos = find_chess_com_resign_button(
                    image=full_img[:, :, :3],
                    search_region=search_region,
                )
        except Exception:
            dyn_pos = None

        if dyn_pos is not None:
            x, y = dyn_pos
            actions.log(f"chess.com resign dynamic click at ({x}, {y}). \n")
            actions.click(x, y, tolerance=6, clicks=1, duration=np.random.uniform(0.3, 0.7))
            return True

        if cal_pos is None:
            actions.log("chess.com resign: no dynamic or calibrated resign button position. \n")
            return False

        x, y = cal_pos
        actions.log(f"chess.com resign fallback click at ({x}, {y}). \n")
        actions.click(x, y, tolerance=10, clicks=1, duration=np.random.uniform(0.3, 0.7))
        return True

    @staticmethod
    def _at(offset):
        dx, dy = offset
        return START_X + dx * STEP, START_Y + dy * STEP

    def _find_start_game_box(self):
        """
        Locate the green "Start Game" button by colour, returning
        ``(x, y, width, height)`` in full-screen coordinates, or ``None``.

        Its position is not fixed: opening the time-control dropdown pushes it
        down the panel (measured at y=308 collapsed vs y=788 expanded), and
        whether selecting a control collapses the dropdown again is not
        something the screenshots settle. Searching for the button rather than
        assuming a position sidesteps that entirely - and a click that missed
        would land on the variant selector, silently changing the game type.
        """
        x0 = int(START_X + START_GAME_SEARCH_BOX[0] * STEP)
        y0 = int(START_Y + START_GAME_SEARCH_BOX[1] * STEP)
        # Span the full right-hand panel (4K panel is ~1.9 steps wide; 1080p
        # panel is a fixed ~480px CSS width, ~4.7 steps) and tall enough to
        # catch Start Game even when the expanded time-control dropdown pushes
        # it down to ~y=788-850 at 1080p (8.3 steps below START_Y; clamped to
        # screen bounds by _capture_clamped).
        w = int(max(START_GAME_SEARCH_BOX[2], 5.5) * STEP)
        h = int(max(START_GAME_SEARCH_BOX[3], 8.3) * STEP)
        captured = self._capture_clamped(x0, y0, w, h)
        if captured is None:
            return None
        panel, (cx0, cy0) = captured
        b = panel[:, :, 0].astype(int)
        g = panel[:, :, 1].astype(int)
        r = panel[:, :, 2].astype(int)
        # chess.com's action green: green channel dominant, mid-brightness.
        mask = ((g > 110) & (g < 200) & (g - b > 40) & (g - r > 25)).astype(np.uint8) * 255
        n_labels, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
        min_area = 0.03 * STEP * STEP
        min_w = int(1.2 * STEP)
        best = None
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if (area >= min_area and bw >= min_w and bh > 0 and (bw / bh) >= 2.2
                    and (best is None or area > best[0])):
                best = (area, i)
        if best is None:
            return None
        _area, i = best
        bx, by, bw, bh = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                          int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        return cx0 + bx, cy0 + by, bw, bh

    def _find_start_game_button(self):
        """Return the (cx, cy) centre of the green 'Start Game' button, or None."""
        box = self._find_start_game_box()
        if box is None:
            return None
        bx, by, bw, bh = box
        return bx + bw // 2, by + bh // 2

    def _game_controls_visible(self):
        """
        Whether the move-navigation bar is on screen, i.e. whether this is a
        game page at all.

        Returns None - not False - when the band could not be captured, so
        that a window narrower than the calibration (where the panel is off
        the captured area entirely) degrades to the old behaviour rather than
        wedging the bot into never finding a game.
        """
        x0 = int(START_X + GAME_CONTROLS_BOX[0] * STEP)
        y0 = int(START_Y + GAME_CONTROLS_BOX[1] * STEP)
        w = int(GAME_CONTROLS_BOX[2] * STEP)
        h = int(GAME_CONTROLS_BOX[3] * STEP)
        try:
            band = SCREEN_CAPTURE.capture((x0, y0, w, h))
        except Exception:
            return None
        if band is None or band.size == 0:
            return None
        band = band.copy()[:, :, :3]
        # A clipped capture is not the region we measured the thresholds on.
        if band.shape[0] < 0.8 * h or band.shape[1] < 0.8 * w:
            return None
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).astype(np.int16)
        background = np.median(gray)
        fraction = float((gray >= background + GAME_CONTROLS_CONTRAST).mean())
        return fraction >= GAME_CONTROLS_MIN_FRACTION

    def _wait_for_new_game_panel(self, actions, timeout=NEW_GAME_PANEL_TIMEOUT,
                                 retry_click=None):
        """
        Wait for the New Game panel, returning the Start Game button position.

        The green Start Game button exists only on that panel, so finding it
        is the same question as "did the page we asked for actually load?".
        Everything clicked after this point is at a fixed board-relative
        position, so getting this wrong does not merely miss - it clicks
        whatever else the page happens to be showing there.

        If ``retry_click`` is given and the 'Play Online' card shows up while
        waiting (meaning our earlier click landed while /play was still
        loading), click it once so the seek recovers instead of timing out.
        """
        deadline = time.time() + timeout
        retried_play_online = False
        while True:
            found = self._find_start_game_button()
            if found is not None:
                return found
            if retry_click is not None and not retried_play_online:
                card = self._find_play_online_card()
                if card is not None:
                    # The card OCR takes time; the first click may have just
                    # navigated to the New Game panel. Re-check before clicking
                    # the card coordinates, which land on the panel's
                    # time-control dropdown once the panel is up.
                    found = self._find_start_game_button()
                    if found is not None:
                        return found
                    retried_play_online = True
                    actions.log(
                        "chess.com: Play Online card appeared after slow /play load; "
                        "clicking {} to open New Game panel. \n".format(card))
                    retry_click(card)
            if time.time() >= deadline:
                return None
            actions.sleep(NEW_GAME_PANEL_POLL)

    def _panel_ocr_words(self, top_y_offset=-0.2, height_steps=5.5):
        """OCR the right-hand lobby panel and return (words, panel_bbox).

        Each word is (text_lower, x, y, w, h) in full-screen coordinates.
        Returns ([], None) if capture or OCR is unavailable.
        """
        x0 = int(START_X + START_GAME_SEARCH_BOX[0] * STEP)
        y0 = int(START_Y + top_y_offset * STEP)
        w = int(5.2 * STEP)
        h = int(height_steps * STEP)
        captured = self._capture_clamped(x0, y0, w, h)
        if captured is None:
            return [], None
        panel, (cx0, cy0) = captured
        try:
            import pytesseract
            gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
            # Invert dark-theme panels so Tesseract sees dark text on light bg.
            if float(np.mean(gray)) < 127.0:
                gray = 255 - gray
            data = pytesseract.image_to_data(
                gray, config="--psm 6", output_type=pytesseract.Output.DICT)
        except Exception:
            return [], None

        words = []
        for i, raw in enumerate(data.get("text", [])):
            t = raw.strip().lower()
            if not t:
                continue
            words.append((
                t,
                cx0 + int(data["left"][i]),
                cy0 + int(data["top"][i]),
                int(data["width"][i]),
                int(data["height"][i]),
            ))
        return words, (cx0, cy0, panel.shape[1], panel.shape[0])

    def _find_play_nav_button(self):
        """Locate the left-nav 'Play' button via OCR, or None.

        The left sidebar is window-anchored rather than board-anchored, so
        PLAY_MENU_OFFSET can drift near the top edge of 'Play' across
        resolutions/toolbars. Starts below the browser tab/address bar
        (START_Y - 0.4 * STEP) so tab titles containing 'Play' are ignored.
        """
        y0 = max(int(START_Y - 0.4 * STEP), 80)
        w = max(int(START_X - 0.3 * STEP), 120)
        h = int(2.5 * STEP)
        captured = self._capture_clamped(0, y0, w, h)
        if captured is None:
            return None
        nav, (cx0, cy0) = captured
        try:
            import pytesseract
            gray = cv2.cvtColor(nav, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray)) < 127.0:
                gray = 255 - gray
            data = pytesseract.image_to_data(
                gray, config="--psm 6", output_type=pytesseract.Output.DICT)
        except Exception:
            return None
        for i, raw in enumerate(data.get("text", [])):
            if raw.strip().lower() == "play":
                cx = cx0 + int(data["left"][i]) + int(data["width"][i]) // 2
                cy = cy0 + int(data["top"][i]) + int(data["height"][i]) // 2
                return (cx, cy)
        return None

    def _find_play_online_card(self):
        """Locate the 'Play Online' card centre on /play via OCR, or None."""
        words, _ = self._panel_ocr_words(top_y_offset=0.0, height_steps=3.0)
        for i in range(len(words) - 1):
            t1, x1, y1, _w1, h1 = words[i]
            t2, x2, y2, w2, h2 = words[i + 1]
            if t1 == "play" and t2 == "online" and abs(y1 - y2) < max(h1, h2):
                cx = (x1 + x2 + w2) // 2
                cy = (y1 + max(y1 + h1, y2 + h2)) // 2
                return (cx, cy)
        return None

    def _find_tc_dropdown(self):
        """Locate the time-control dropdown button (e.g. '1 min (Bullet)')."""
        words, _ = self._panel_ocr_words(top_y_offset=0.0, height_steps=2.0)
        for t, x, y, w, h in words:
            if any(cat in t for cat in ("bullet", "blitz", "rapid")):
                return (x + w // 2, y + h // 2)
        return None

    @staticmethod
    def _is_collapsed_start_box(start_box):
        """True when ``start_box`` sits in its normal collapsed upper-panel slot
        rather than pushed ~500px down by an expanded time-control grid."""
        if start_box is None:
            return False
        _bx, by, _bw, _bh = start_box
        return by < START_Y + 3.5 * STEP

    def _find_active_seek_cancel(self):
        """If chess.com is currently in the casual matchmaking queue
        ('Searching' / 'Still searching..' with a 'Cancel' control), return the
        (cx, cy) of 'Cancel'; otherwise None."""
        words, _ = self._panel_ocr_words(top_y_offset=0.2, height_steps=6.8)
        if not words:
            return None
        has_searching = False
        cancel_center = None
        for t, x, y, w, h in words:
            norm = re.sub(r"[^a-z]", "", t)
            if norm.startswith("searching"):
                has_searching = True
            elif norm == "cancel" and cancel_center is None:
                cancel_center = (x + w // 2, y + h // 2)
        if has_searching and cancel_center is not None:
            return cancel_center
        return None

    def is_search_in_progress(self, time_control=None):
        """True when chess.com's 'Searching.. / Cancel' queue card is on screen
        (and not contradicted by the preview clock for ``time_control``)."""
        if self._find_active_seek_cancel() is None:
            return False
        if time_control is not None and self._tc_clock_matches(time_control) is False:
            return False
        return True

    def cancel_search(self, actions):
        """Click 'Cancel' on an active chess.com matchmaking search if present."""
        cancel_pos = self._find_active_seek_cancel()
        if cancel_pos is None:
            return False
        actions.log(f"chess.com: cancelling active matchmaking search at {cancel_pos}. \n")
        actions.click(
            cancel_pos[0], cancel_pos[1],
            tolerance=10, clicks=1,
            duration=np.random.uniform(0.3, 0.7),
        )
        actions.sleep(0.5)
        return True

    def _is_casual_lobby_visible(self):
        """Return True if the right-hand panel shows /play, /play/online, an
        expanded time-control selector, or an active matchmaking search rather
        than an in-game move list."""
        words, _ = self._panel_ocr_words(top_y_offset=0.0, height_steps=7.5)
        if not words:
            return False
        norms = [re.sub(r"[^a-z]", "", w[0]) for w in words]
        norms = [n for n in norms if n]
        token_set = set(norms)
        # Every live chess.com game page has the 'Moves' tab above the notation.
        if "moves" in token_set:
            return False
        if any(n.startswith("searching") for n in norms):
            return True
        if sum(1 for row in ("bullet", "blitz", "rapid") if row in token_set) >= 2:
            return True
        joined = " ".join(norms)
        return any(
            phrase in joined
            for phrase in (
                "custom challenge",
                "play a friend",
                "play online",
                "more time controls",
            )
        )

    def _fallback_tc_dropdown(self, start_box):
        """Approximate dropdown centre from the Start Game button, or old offset."""
        if start_box is not None:
            bx, by, bw, bh = start_box
            return (
                int(bx + bw / 2.0),
                int(by + bh / 2.0 + _TC_DROPDOWN_FROM_START_CENTER * STEP),
            )
        return self._at(TIME_CONTROL_DROPDOWN_OFFSET)

    def _fallback_tc_cell(self, start_box, column, row):
        """Approximate a grid cell from the Start Game button's box."""
        if start_box is not None:
            bx, by, bw, bh = start_box
            return (
                int(bx + (column + 0.5) * bw / 3.0),
                int(by + bh / 2.0 + _TC_ROW_OFFSETS_FROM_START_CENTER[row] * STEP),
            )
        return (
            int(START_X + _TC_COLUMN_OFFSETS[column] * STEP),
            int(START_Y + _TC_ROW_OFFSETS[row] * STEP),
        )

    def _find_tc_cell(self, column, row, panel_x_bounds=None):
        """Locate a cell in the expanded 3x3 time-control grid by row header.

        Uses ``panel_x_bounds = (left, right)`` (from the green Start Game
        button, which shares the exact container width of the 3-column grid at
        every resolution from 1080p to 4K) when available.
        """
        words, bbox = self._panel_ocr_words(top_y_offset=1.0, height_steps=4.5)
        if not words or bbox is None:
            return None
        px0, _py0, pw, _ph = bbox
        # Find row headers ('bullet', 'blitz', 'rapid') in the grid region.
        # Normalise punctuation/spacing because OCR sometimes splits the label.
        header = None
        for t, x, y, w, h in words:
            if re.sub(r"[^a-z]", "", t) == row:
                header = (x, y, w, h)
                break
        if header is None:
            return None
        hx, hy, _hw, hh = header
        if panel_x_bounds is not None:
            grid_x0, grid_x1 = panel_x_bounds
        else:
            # Fallback if Start Game bounds weren't measured
            grid_x0 = max(px0, hx - int(0.2 * STEP))
            grid_x1 = min(px0 + pw - int(0.35 * STEP), px0 + int(4.65 * STEP))
        cell_w = (grid_x1 - grid_x0) / 3.0
        if cell_w < 30:
            return None
        cx = int(grid_x0 + (column + 0.5) * cell_w)
        cy = int(hy + hh + 0.28 * STEP)
        return (cx, cy)

    def _tc_grid_open(self):
        """Whether the expanded 3x3 time-control grid is on screen."""
        words, _ = self._panel_ocr_words(top_y_offset=1.0, height_steps=4.5)
        headers = {re.sub(r"[^a-z]", "", t) for t, *_ in words}
        return sum(1 for row in ("bullet", "blitz", "rapid") if row in headers) >= 2

    @staticmethod
    def _expected_tc_seconds(time_control):
        """Base starting clock in seconds for a time control string."""
        try:
            return int(time_control.split("+")[0]) * 60
        except (ValueError, IndexError):
            return None

    def _tc_label_matches(self, time_control):
        """True/False from the collapsed dropdown label, None if unreadable."""
        cell = TIME_CONTROL_CELLS.get(time_control)
        if cell is None:
            return None
        words, _ = self._panel_ocr_words(top_y_offset=0.0, height_steps=1.0)
        if not words:
            return None
        text = "".join(re.sub(r"[^a-z0-9]", "", t) for t in (w[0] for w in words))
        if not text:
            return None
        try:
            minutes, increment = (int(part) for part in time_control.split("+"))
        except (ValueError, TypeError):
            return None
        token = f"{minutes}min" if increment == 0 else f"{minutes}{increment}"
        return token in text and cell[1] in text

    def _tc_clock_matches(self, time_control):
        """True/False from the lobby preview clock, None if unreadable."""
        expected = self._expected_tc_seconds(time_control)
        if expected is None:
            return None
        try:
            reading = read_clock(capture_bottom_clock(state="play"))
        except Exception:
            return None
        if reading is None:
            return None
        return abs(int(reading) - int(expected)) <= 5

    def _time_control_selected(self, time_control):
        """Confirm the requested control is actually selected on the lobby.

        One independent reading is enough, but a positive mismatch from either
        reading rejects the selection. That matters because chess.com leaves
        the default 1 min (Bullet) selected when a grid click misses; going on
        to Start Game would start a 60s game that new-game detection then
        rejects while expecting 180s.
        """
        label_ok = self._tc_label_matches(time_control)
        clock_ok = self._tc_clock_matches(time_control)
        confirmed = (
            label_ok is not False
            and clock_ok is not False
            and (label_ok is True or clock_ok is True)
        )
        return confirmed, label_ok, clock_ok

    def start_new_game(self, actions, time_control="1+0"):
        """
        Seek a game: Play -> Play Online -> time-control dropdown -> the
        control -> Start Game.

        "Play" in the left nav does open a hover submenu containing its own
        Play Online entry, but clicking it navigates to /play, and the
        submenu goes with the old page. The Play Online that matters is
        therefore the card on the right-hand panel of /play, not the submenu
        entry - driving the submenu left the bot clicking a menu that was no
        longer on screen and it never reached the time-control grid.

        Unsupported time controls are refused rather than approximated. The
        default grid has no 5+3, and clicking the nearest cell would silently
        start a game at the wrong time control, which would then mis-pace
        every move the engine makes.
        """
        cell = TIME_CONTROL_CELLS.get(time_control)
        if cell is None:
            actions.log(
                "chess.com: time control {} is not on the default grid; not seeking. \n".format(
                    time_control))
            return False

        def click(pos, tolerance=10):
            actions.click(pos[0], pos[1], tolerance=tolerance, clicks=1,
                          duration=np.random.uniform(0.3, 0.7))

        # 0. Never navigate away from an already-running matchmaking search by
        #    clicking left-nav "Play": if chess.com pairs that seek while the
        #    tab leaves /play/online, the unseen game forfeits ~15-20s later as
        #    "Game Abandoned" (2026-12-26_12-26-33). Keep a matching search
        #    alive; cancel a mismatched one cleanly before re-seeking.
        active_cancel = self._find_active_seek_cancel()
        if active_cancel is not None:
            clock_ok = self._tc_clock_matches(time_control)
            if clock_ok is not False:
                actions.log(
                    f"chess.com: matchmaking search for {time_control} is already "
                    "active on screen; keeping existing seek alive. \n"
                )
                return True
            actions.log(
                f"chess.com: active search does not match {time_control}; "
                f"clicking Cancel at {active_cancel} before re-seeking. \n"
            )
            click(active_cancel)
            actions.sleep(0.8)

        # 1. left nav "Play" -> the /play page and its right-hand panel
        play_nav = self._find_play_nav_button() or self._at(PLAY_MENU_OFFSET)
        click(play_nav)
        actions.sleep(1.0)

        # 2. "Play Online" on that panel opens the New Game panel. Skipped if
        #    that panel is already up, which is the normal case when a
        #    previous seek left us there - clicking Play Online again from
        #    the New Game panel would land on the time-control selector.
        if self._find_start_game_button() is None:
            play_online = self._find_play_online_card() or self._at(PLAY_ONLINE_OFFSET)
            click(play_online)
            actions.sleep(NEW_GAME_PANEL_SETTLE)
            if self._wait_for_new_game_panel(actions, retry_click=click) is None:
                actions.log(
                    "chess.com: New Game panel never appeared after Play -> Play Online; "
                    "not seeking rather than clicking blind. \n")
                return False

        # 3/4. open the time-control dropdown and pick the requested control.
        # Poll for the expanded grid instead of sleeping a fixed amount, then
        # verify the selection actually took before trusting Start Game. A
        # missed click leaves the default 1 min (Bullet) selected, which would
        # otherwise start a 60s game against an expected 180s clock.
        column, row = cell
        selected = False
        initial_box = self._find_start_game_box()
        collapsed_start_box = (
            initial_box if self._is_collapsed_start_box(initial_box) else None
        )
        for attempt in range(1, TC_SELECTION_ATTEMPTS + 1):
            # The Start Game button gives the panel's horizontal span at any y,
            # while vertical fallback offsets require its collapsed y-position.
            start_box = self._find_start_game_box()
            if self._is_collapsed_start_box(start_box):
                collapsed_start_box = start_box
            anchor_box = (
                start_box if self._is_collapsed_start_box(start_box)
                else collapsed_start_box
            )
            box_for_x = start_box if start_box is not None else collapsed_start_box
            panel_x_bounds = (
                (box_for_x[0], box_for_x[0] + box_for_x[2])
                if box_for_x is not None else None
            )
            grid_open = self._tc_grid_open() or (
                start_box is not None and not self._is_collapsed_start_box(start_box)
            )
            tc_pos = (
                self._find_tc_cell(column, row, panel_x_bounds=panel_x_bounds)
                if grid_open else None
            )
            if tc_pos is None and not grid_open:
                dropdown = self._find_tc_dropdown()
                source = "ocr"
                if dropdown is None:
                    source = "fallback"
                    dropdown = self._fallback_tc_dropdown(anchor_box)
                actions.log(
                    f"chess.com: opening time-control dropdown at {dropdown} ({source}). \n"
                )
                click(dropdown)
                deadline = time.time() + TC_GRID_TIMEOUT
                while time.time() < deadline:
                    actions.sleep(TC_GRID_POLL)
                    tc_pos = self._find_tc_cell(
                        column, row, panel_x_bounds=panel_x_bounds)
                    if tc_pos is not None:
                        break
            if tc_pos is None:
                tc_pos = self._fallback_tc_cell(anchor_box, column, row)
                actions.log(
                    f"chess.com: time-control cell {time_control} not located by OCR; "
                    f"using fallback {tc_pos}. \n"
                )
            else:
                actions.log(
                    f"chess.com: clicking time control {time_control} at {tc_pos}. \n"
                )
            click(tc_pos, tolerance=12)
            actions.sleep(TC_SELECTION_SETTLE)
            confirmed, label_ok, clock_ok = self._time_control_selected(time_control)
            if not confirmed:
                # Give a slow page one more look before calling the click a miss.
                actions.sleep(TC_SELECTION_RECHECK)
                confirmed, label_ok, clock_ok = self._time_control_selected(time_control)
            if confirmed:
                # Re-confirm after a settle: a still-loading lobby can finish
                # rendering and snap back to its default 1 min after the first
                # visual selection. Also locate Start Game before the final
                # check so the click follows verification as closely as possible.
                actions.sleep(TC_SELECTION_SETTLE)
                start = self._find_start_game_button()
                confirmed, label_ok, clock_ok = self._time_control_selected(time_control)
            if confirmed:
                actions.log(
                    f"chess.com: time control {time_control} selected "
                    f"(label={label_ok}, clock={clock_ok}). \n"
                )
                selected = True
                break
            actions.log(
                f"chess.com: time control {time_control} not confirmed after attempt "
                f"{attempt}/{TC_SELECTION_ATTEMPTS} "
                f"(label={label_ok}, clock={clock_ok}); retrying. \n"
            )
            # A miss inside an open grid leaves it expanded; close it so the
            # next attempt's dropdown click opens rather than toggles it shut,
            # and so giving up on attempt 3 never leaves an open grid pushing
            # lobby buttons down into GAME_CONTROLS_BOX.
            cur_box = self._find_start_game_box()
            if self._tc_grid_open() or (
                cur_box is not None and not self._is_collapsed_start_box(cur_box)
            ):
                dropdown = self._find_tc_dropdown() or self._fallback_tc_dropdown(
                    anchor_box
                )
                click(dropdown)
                actions.sleep(0.4)
        if not selected:
            actions.log(
                "chess.com: could not select time control {}; not clicking Start Game. \n".format(
                    time_control))
            return False

        # 5. Start Game, located by colour because opening the dropdown moves it
        if start is None:
            start = self._at(START_GAME_FALLBACK_OFFSET)
            actions.log("chess.com: Start Game button not found by colour, using fallback position. \n")
        else:
            actions.log("chess.com: found Start Game button at {}. \n".format(start))
        click(start)
        return True

    def _capture_post_game_panel(self):
        """Capture the lower-right panel where Game Review / Rematch / Next Arena Game appear."""
        rx = int(START_X + 8 * STEP)
        ry = int(START_Y + 5.6 * STEP)
        rw = int(5.2 * STEP)
        rh = int(3.2 * STEP)
        if rw <= 0 or rh <= 0:
            return None
        captured = self._capture_clamped(rx, ry, rw, rh)
        if captured is None:
            return None
        panel, _origin = captured
        return panel

    def _ocr_action_words_in_box(self, x0, y0, w, h):
        """OCR a region and return (text, screen_cx, screen_cy) words."""
        captured = self._capture_clamped(int(x0), int(y0), int(w), int(h))
        if captured is None:
            return []
        crop, (cx0, cy0) = captured
        try:
            gray = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_BGR2GRAY)
            # Result modal / post-game panel are dark with light text; decide
            # inversion from the centre, where a modal covers the board.
            ch, cw = gray.shape[:2]
            centre = gray[ch // 4:max(ch // 4 + 1, 3 * ch // 4),
                          cw // 4:max(cw // 4 + 1, 3 * cw // 4)]
            if float(np.mean(centre)) < 127.0:
                gray = 255 - gray
            data = pytesseract.image_to_data(
                gray, config="--oem 3 --psm 6",
                output_type=pytesseract.Output.DICT,
            )
        except Exception:
            return []
        words = []
        for i, raw in enumerate(data.get("text", [])):
            text = str(raw or "").strip()
            if not text:
                continue
            cx = cx0 + int(data["left"][i]) + int(data["width"][i]) // 2
            cy = cy0 + int(data["top"][i]) + int(data["height"][i]) // 2
            words.append((text, cx, cy))
        return words

    def find_rematch_control(self):
        """Locate chess.com's Rematch / Accept control in modal or post-game panel."""
        words = []
        # Result modal (inside the board) or the dismissed-modal right panel.
        words.extend(self._ocr_action_words_in_box(
            int(START_X), int(START_Y), int(8 * STEP), int(8 * STEP)))
        words.extend(self._ocr_action_words_in_box(
            int(START_X + 8 * STEP), int(START_Y + 5.6 * STEP),
            int(5.2 * STEP), int(3.2 * STEP)))
        return parse_rematch_action(words)

    def rematch(self, actions):
        control = self.find_rematch_control()
        if control is None:
            actions.log("chess.com: no rematch control found on the post-game screen. \n")
            return ""
        kind, (x, y) = control
        label = "Accept rematch" if kind == "accepted" else "Rematch"
        actions.log(f"chess.com: clicking {label} button at ({x}, {y}). \n")
        actions.click(
            x, y, tolerance=10, clicks=1,
            duration=np.random.uniform(0.3, 0.7),
        )
        return kind

    def _find_green_button_matching(self, x0, y0, w, h, pattern):
        """Find a chess.com action-green button inside ``(x0, y0, w, h)`` whose
        white text matches ``pattern``. Returns ``(cx, cy, matched_text)`` or None.
        """
        captured = self._capture_clamped(x0, y0, w, h)
        if captured is None:
            return None
        crop, (cx0, cy0) = captured
        b = crop[:, :, 0].astype(int)
        g = crop[:, :, 1].astype(int)
        r = crop[:, :, 2].astype(int)
        mask = ((g > 110) & (g < 220) & (g - b > 40) & (g - r > 20)).astype(np.uint8) * 255
        n_labels, _labels, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
        min_area = 0.03 * STEP * STEP
        min_w = int(1.0 * STEP)
        candidates = []
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area >= min_area and bw >= min_w and bh > 15 and (bw / bh) >= 2.0:
                bx = int(stats[i, cv2.CC_STAT_LEFT])
                by = int(stats[i, cv2.CC_STAT_TOP])
                candidates.append((area, bx, by, bw, bh))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _area, bx, by, bw, bh in candidates:
            btn = crop[by:by + bh, bx:bx + bw]
            white_mask = (
                (btn[:, :, 0] > 190) & (btn[:, :, 1] > 190) & (btn[:, :, 2] > 190)
            ).astype(np.uint8) * 255
            try:
                txt = pytesseract.image_to_string(
                    255 - white_mask, config="--oem 3 --psm 7",
                ).strip()
            except Exception:
                continue
            if pattern.search(txt or ""):
                return (cx0 + bx + bw // 2, cy0 + by + bh // 2, txt)
        return None

    def _find_next_arena_game_button(self, prefer_modal=True):
        """Locate the green 'Next Arena Game' button (in the result modal or right panel)."""
        if prefer_modal:
            try:
                if self._result_modal_band() is not None:
                    modal_btn = self._find_green_button_matching(
                        int(START_X), int(START_Y), int(8 * STEP), int(8 * STEP),
                        _NEXT_ARENA_RE,
                    )
                    if modal_btn is not None:
                        return (modal_btn[0], modal_btn[1])
            except Exception:
                pass
        panel_btn = self._find_green_button_matching(
            int(START_X + 8 * STEP), int(START_Y + 5.6 * STEP),
            int(5.2 * STEP), int(3.2 * STEP),
            _NEXT_ARENA_RE,
        )
        if panel_btn is not None:
            return (panel_btn[0], panel_btn[1])
        return None

    def _find_cancel_button(self):
        """Locate the 'X Cancel' button at the bottom of the arena standings panel."""
        words, _ = self._panel_ocr_words(top_y_offset=7.5, height_steps=1.6)
        for t, x, y, w, h in words:
            if t == "cancel":
                return (x + w // 2, y + h // 2)
        return None

    def _is_arena_lobby_visible(self):
        """Return True if the right-hand panel shows an arena standings/queue lobby."""
        top_words, _ = self._panel_ocr_words(top_y_offset=0.0, height_steps=2.2)
        top_tokens = {w[0] for w in top_words}
        if "standings" in top_tokens and "moves" not in top_tokens:
            return True
        return self._find_cancel_button() is not None

    def _find_tournaments_button(self):
        """Locate the 'Tournaments' card/button on /play or /play/online."""
        words, _ = self._panel_ocr_words(top_y_offset=0.0, height_steps=7.0)
        for t, x, y, w, h in words:
            if "tournament" in t:
                return (x + w // 2, y + h // 2)
        return None

    @staticmethod
    def _normalize_arena_text(text):
        """Normalize OCR or user tournament text for robust matching."""
        s = (text or "").lower()
        # Tesseract sometimes reads '0' as 'o' right next to '+' (e.g. '5+oblitzarena').
        s = re.sub(r"\+\s*o\b", "+0", s)
        s = re.sub(r"\+o(?=[a-z])", "+0", s)
        return re.sub(r"[^a-z0-9+]+", "", s)

    def _find_tournaments_modal_join(self, tournament_name=None):
        """Scan the chess.com Tournaments modal overlay and return the (cx, cy)
        of the 'Join' button for the matching arena row, or None.

        Returns ``("not_open", None)`` if the Tournaments modal isn't on screen,
        ``("open", None)`` if it is open but the target row isn't currently visible,
        or ``("found", (cx, cy))`` when a matching row + Join button is located.
        """
        screen = self._get_screen_size()
        if screen is None:
            return "not_open", None
        sw, sh = screen
        captured = self._capture_clamped(
            int(sw * 0.10), int(sh * 0.14), int(sw * 0.86), int(sh * 0.80),
        )
        if captured is None:
            return "not_open", None
        crop, (cx0, cy0) = captured
        try:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray)) < 127.0:
                gray = 255 - gray
            data = pytesseract.image_to_data(
                gray, config="--psm 6", output_type=pytesseract.Output.DICT,
            )
        except Exception:
            return "not_open", None

        words = []
        for i, raw in enumerate(data.get("text", [])):
            t = raw.strip().lower()
            if t:
                words.append((
                    t,
                    cx0 + int(data["left"][i]),
                    cy0 + int(data["top"][i]),
                    int(data["width"][i]),
                    int(data["height"][i]),
                ))

        tokens = {w[0] for w in words}
        if not ("tournaments" in tokens and ("current" in tokens or "schedule" in tokens or "join" in tokens)):
            return "not_open", None

        # Group words into table rows by y-coordinate proximity.
        lines = []
        for wd in sorted(words, key=lambda item: (item[2], item[1])):
            placed = False
            for ln in lines:
                if abs(wd[2] - ln[0][2]) < 18:
                    ln.append(wd)
                    placed = True
                    break
            if not placed:
                lines.append([wd])

        raw_target = (tournament_name or "").strip()
        norm_target = self._normalize_arena_text(raw_target)
        if norm_target in _TC_ARENA_SHORTHAND:
            norm_target = _TC_ARENA_SHORTHAND[norm_target]

        # Collect x-centre of visible 'join' buttons so even if OCR misses 'join'
        # on one specific row, we still know the Join column x-coordinate.
        join_xs = [
            x + w // 2
            for t, x, _y, w, _h in words
            if t == "join" and x > cx0 + int(crop.shape[1] * 0.65)
        ]
        fallback_join_x = int(np.median(join_xs)) if join_xs else None

        for ln in lines:
            ln.sort(key=lambda item: item[1])
            line_text = " ".join(item[0] for item in ln)
            norm_line = self._normalize_arena_text(line_text)
            if "arena" not in norm_line:
                continue
            # Exclude variant/Swiss arenas unless the caller explicitly asked for them.
            if any(ex in norm_line and ex not in norm_target for ex in _VARIANT_EXCLUSIONS):
                continue
            if norm_target and norm_target not in norm_line:
                continue
            row_joins = [
                item for item in ln
                if item[0] == "join" and item[1] > cx0 + int(crop.shape[1] * 0.65)
            ]
            if row_joins:
                _t, jx, jy, jw, jh = row_joins[-1]
                return "found", (jx + jw // 2, jy + jh // 2)
            if fallback_join_x is not None:
                row_y = int(np.median([item[2] + item[4] // 2 for item in ln]))
                return "found", (fallback_join_x, row_y)

        return "open", None

    def back_to_lobby(self, actions):
        """Queue for the next game in a chess.com arena via 'Next Arena Game'."""
        pos = self._find_next_arena_game_button(prefer_modal=True)
        if pos is not None:
            x, y = pos
            actions.log(f"chess.com: clicking 'Next Arena Game' at ({x}, {y}). \n")
            actions.click(x, y, tolerance=10, clicks=1, duration=np.random.uniform(0.3, 0.7))
            actions.sleep(float(np.random.uniform(0.6, 1.2)))
            return True
        if self._is_arena_lobby_visible():
            actions.log("chess.com: already in arena lobby (Standings/Cancel visible). \n")
            return True
        actions.log("chess.com: 'Next Arena Game' button not found on screen. \n")
        return False

    def withdraw_tournament(self, actions):
        """Click 'X Cancel' in the chess.com arena lobby to leave the pairing queue."""
        pos = self._find_cancel_button()
        if pos is None:
            actions.log("chess.com: arena Cancel button not found on screen. \n")
            return False
        x, y = pos
        actions.log(f"chess.com: clicking arena Cancel button at ({x}, {y}). \n")
        actions.click(x, y, tolerance=8, clicks=1, duration=np.random.uniform(0.3, 0.7))
        return True

    def is_tournament_finished(self):
        """Return True if the visible chess.com arena lobby page shows the arena has ended."""
        top_words, _ = self._panel_ocr_words(top_y_offset=0.0, height_steps=2.2)
        top_tokens = {w[0] for w in top_words}
        if "standings" not in top_tokens or "moves" in top_tokens:
            return False
        if self._find_cancel_button() is not None:
            return False
        header_text = " ".join(w[0] for w in top_words)
        return _ARENA_FINISHED_RE.search(header_text) is not None

    def join_tournament(self, actions, tournament_name=None, tournament_url=None):
        """Join a chess.com Arena tournament.

        Supports:
        1. Already queued in an arena lobby (Cancel button visible -> returns True).
        2. Direct ``tournament_url`` navigation via ``actions.navigate_url``.
        3. Navigating to the Tournaments overlay (``/play/online/tournaments``),
           scrolling to find ``tournament_name`` (e.g. ``"1+0"``, ``"1 + 0 Bullet Arena"``,
           ``"3 + 0 Blitz Arena"``), and clicking its row's ``Join`` button.
        """
        def click(pos, tolerance=10):
            actions.click(pos[0], pos[1], tolerance=tolerance, clicks=1,
                          duration=np.random.uniform(0.3, 0.7))

        if self._find_cancel_button() is not None:
            actions.log("chess.com: already queued in arena lobby (Cancel button visible). \n")
            return True

        clean_url = str(tournament_url or "").strip()
        if clean_url and getattr(actions, "navigate_url", None) is not None:
            actions.log(f"chess.com: navigating to arena URL {clean_url}. \n")
            actions.navigate_url(clean_url)
            actions.sleep(2.5)
            for _ in range(4):
                if self._find_cancel_button() is not None:
                    actions.log("chess.com: arena already joined after URL navigation. \n")
                    return True
                join_btn = self._find_green_button_matching(
                    int(START_X + 8 * STEP), int(START_Y + 5.6 * STEP),
                    int(5.2 * STEP), int(3.4 * STEP),
                    re.compile(r"\bjoin\b", re.IGNORECASE),
                )
                if join_btn is not None:
                    actions.log(f"chess.com: clicking arena Join button at ({join_btn[0]}, {join_btn[1]}). \n")
                    click((join_btn[0], join_btn[1]))
                    return True
                actions.sleep(1.0)
            actions.log(f"chess.com: navigated to {clean_url}, but Join button was not found. \n")
            return False

        # Check if the Tournaments modal is already open; otherwise open it.
        state, join_pos = self._find_tournaments_modal_join(tournament_name)
        if state == "not_open":
            tourn_btn = self._find_tournaments_button()
            if tourn_btn is None:
                play_nav = self._find_play_nav_button() or self._at(PLAY_MENU_OFFSET)
                click(play_nav)
                actions.sleep(1.2)
                tourn_btn = self._find_tournaments_button()
            if tourn_btn is not None:
                actions.log(f"chess.com: clicking Tournaments button at {tourn_btn}. \n")
                click(tourn_btn)
                actions.sleep(2.0)
            elif getattr(actions, "navigate_url", None) is not None:
                actions.log("chess.com: navigating to https://www.chess.com/play/online/tournaments. \n")
                actions.navigate_url("https://www.chess.com/play/online/tournaments")
                actions.sleep(2.5)
            else:
                actions.log("chess.com: Tournaments button not found on screen. \n")
                return False
            state, join_pos = self._find_tournaments_modal_join(tournament_name)

        if state == "found" and join_pos is not None:
            actions.log(f"chess.com: clicking Join for arena '{tournament_name or 'any'}' at {join_pos}. \n")
            click(join_pos, tolerance=8)
            return True

        # Scroll down inside the Tournaments table if the desired arena is below the fold.
        scroll_fn = getattr(actions, "scroll", None)
        screen = self._get_screen_size()
        if state == "open" and scroll_fn is not None and screen is not None:
            sw, sh = screen
            for _ in range(4):
                scroll_fn(-5, int(sw * 0.50), int(sh * 0.60))
                actions.sleep(0.5)
                state, join_pos = self._find_tournaments_modal_join(tournament_name)
                if state == "found" and join_pos is not None:
                    actions.log(
                        f"chess.com: clicking Join for arena '{tournament_name or 'any'}' "
                        f"at {join_pos} after scroll. \n"
                    )
                    click(join_pos, tolerance=8)
                    return True

        actions.log(
            f"chess.com: could not find matching arena '{tournament_name or 'any'}' "
            f"in Tournaments modal (state={state}). \n"
        )
        return False

    def _detect_post_game_panel(self):
        """Detect an ended game whose centre modal was dismissed, via the
        green 'Next Arena Game' or 'Game Review' + 'Rematch' / 'New X min' controls."""
        try:
            panel = self._capture_post_game_panel()
            if panel is None or panel.size == 0:
                return None
            hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
            green = cv2.inRange(hsv, (32, 90, 110), (65, 255, 255))
            green_frac = float(np.count_nonzero(green)) / float(green.size)
            if green_frac < POST_GAME_GREEN_MIN_FRACTION:
                return None
            now = time.monotonic()
            last_ocr = getattr(self, "_last_post_game_ocr_time", None)
            if last_ocr is not None and (now - last_ocr) < POST_GAME_OCR_INTERVAL:
                return None
            self._last_post_game_ocr_time = now
            # Check white-on-green arena button first (standard panel grayscale
            # inversion has low contrast on bright green buttons).
            arena_btn = self._find_green_button_matching(
                int(START_X + 8 * STEP), int(START_Y + 5.6 * STEP),
                int(5.2 * STEP), int(3.2 * STEP),
                _NEXT_ARENA_RE,
            )
            if arena_btn is not None:
                return GameEndSignal(
                    method="post_game_panel",
                    detail={
                        'green_fraction': round(green_frac, 3),
                        'match': arena_btn[2],
                    },
                )
            gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
            txt = pytesseract.image_to_string(255 - gray, config="--oem 3 --psm 6")
            match = _POST_GAME_PANEL_RE.search(txt or "")
            if match is None:
                return None
            return GameEndSignal(
                method="post_game_panel",
                detail={
                    'green_fraction': round(green_frac, 3),
                    'match': match.group(0),
                },
            )
        except Exception:
            return None

    def game_over_screen_visible(self):
        try:
            if self._result_modal_band() is not None:
                return True
        except Exception:
            pass
        return self._detect_post_game_panel() is not None

    def detect_game_end(self, fens=None, arena=False, position_counts=None):
        fens = fens or []

        # Board outcome first - site-independent and reliable once reached via
        # linked moves (len(fens) >= 2). Never fire board.outcome() off a
        # single unlinked post-wipe FEN (len(fens) == 1): a piece caught
        # straddling two squares mid-slide reads as empty (e.g. 90.Rb8 turning
        # KR vs KB into bare K vs KB -> fake INSUFFICIENT_MATERIAL on a live
        # game). If a real game ever ended across an unlinked jump, the result
        # modal / post-game panel below still catches it.
        if len(fens) > 0:
            try:
                board = chess.Board(fens[-1])
                outcome = board.outcome() if len(fens) >= 2 else None
                if outcome is not None:
                    res_name = (
                        "draw" if outcome.winner is None
                        else ("white_win" if outcome.winner == chess.WHITE else "black_win")
                    )
                    return GameEndSignal(
                        method="board_outcome",
                        result=res_name,
                        detail={'termination': outcome.termination, 'fen': fens[-1]},
                    )
                if position_counts and position_counts.get(board.epd(), 0) >= 3:
                    return GameEndSignal(
                        method="board_outcome",
                        result="draw",
                        detail={
                            'termination': chess.Termination.THREEFOLD_REPETITION,
                            'fen': fens[-1],
                        },
                    )
            except Exception:
                pass

        # The result modal covering the board centre. Presence answers whether
        # the game ended; the title only names which ending it was, so an
        # unrecognised or missing title still ends the game rather than
        # leaving the bot playing on into a dead board. A modal must still be
        # a modal *on the board* - a dark frame with no board around it is not
        # a game over (see _result_modal_band).
        try:
            scores = self._modal_band_scores()
            if scores is not None:
                band, dark, outside_dark = scores
                if (dark >= MODAL_DARK_FRACTION
                        and outside_dark < MODAL_OUTSIDE_MAX_DARK_FRACTION):
                    name, score = self._identify_ending(band)
                    return GameEndSignal(
                        method="modal",
                        result=name,
                        detail={
                            'dark_fraction': round(dark, 3),
                            'outside_dark_fraction': round(outside_dark, 3),
                            'title_score': round(score, 3),
                        },
                    )
        except Exception:
            pass

        # Fallback when the centre modal was dismissed (e.g. a move click
        # landed right as the clock hit 0:00): detect the right-hand post-game
        # panel ("Game Review" + "Rematch" / "New X min").
        return self._detect_post_game_panel()
