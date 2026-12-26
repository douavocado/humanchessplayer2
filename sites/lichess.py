"""
Lichess site behaviour.

This is a move of logic that previously lived in clients/mp_original.py, with
its ordering, thresholds and (deliberately broad) exception handling
preserved exactly. It is the behavioural anchor for the site split: any change
in Lichess's offline readback numbers while this class is in play is a bug in
the extraction, not an improvement.
"""

import re
import time

import chess
import cv2
import numpy as np
import pytesseract

from chessimage.image_scrape_utils import (
    BOTTOM_CLOCK_X,
    BOTTOM_CLOCK_Y,
    CLOCK_HEIGHT,
    SCREEN_CAPTURE,
    START_X,
    START_Y,
    STEP,
    TOP_CLOCK_X,
    TOP_CLOCK_Y,
    capture_board,
    capture_bottom_clock,
    capture_result,
    capture_white_notation,
    compare_result_images,
    get_clock_info,
    get_fen_from_image,
    read_clock,
)

from .base import GameEndSignal, Site, parse_rematch_action

# Confidence needed to accept a notation-panel game-over message.
GAME_OVER_MESSAGE_MATCH_THRESHOLD = 0.75

# Right-hand status/notation panel geometry relative to the board and play
# clocks. The vertical trim (0.24..0.82 of the gap between top and bottom play
# clocks) excludes the top player row, the move-navigation toolbar, and the
# bottom player row so player usernames can never trigger a false match, while
# capturing the full move/status area and post-game buttons ("Black didn't
# move", "Game aborted", "NEW OPPONENT", "REMATCH", "BACK TO TOURNAMENT").
STATUS_PANEL_WIDTH_RATIO = 0.52
STATUS_PANEL_TOP_TRIM = 0.24
STATUS_PANEL_BOTTOM_TRIM = 0.82

# Throttling for status-panel OCR inside the hot detect_game_end() loop.
# Aborts and "didn't move" endings only happen on 0- or 1-ply (start-like)
# boards where clocks are not yet ticking, so polling once per second has zero
# impact on active play. Once the game moves past ply 1, OCR is suppressed
# completely unless the position has been completely static for several seconds
# (catching any unrecognised ending, e.g. a draw on a profile without a draw
# template, without adding jitter to time scrambles).
GAME_OVER_OCR_START_INTERVAL = 1.0
GAME_OVER_OCR_STALL_DELAY = 5.0
GAME_OVER_OCR_STALL_INTERVAL = 3.0

# Human-like pause after clicking the Berserk button before starting move 1:
# gives time to visually register the halved clock and shift focus back to the
# board (runs once at game start, zero impact on gameplay latency).
BERSERK_POST_CLICK_DELAY_RANGE = (0.45, 1.05)

_GAME_OVER_PANEL_PATTERNS = (
    ('didnt_move', re.compile(r"didn['’`]?t\s+move", re.IGNORECASE)),
    ('aborted', re.compile(r"\baborted\b", re.IGNORECASE)),
    ('new_opponent', re.compile(r"\bnew\s+opponent\b", re.IGNORECASE)),
    ('back_to_tournament', re.compile(r"\bback\s+to\s+tournament\b", re.IGNORECASE)),
    ('rematch', re.compile(r"\brematch\b", re.IGNORECASE)),
    ('draw_repetition', re.compile(r"\b(?:threefold|fivefold)\s+repetition\b", re.IGNORECASE)),
    ('draw_agreed', re.compile(r"\bdraw\s+by\s+agreement\b", re.IGNORECASE)),
    ('draw_insufficient', re.compile(r"\binsufficient\s+material\b", re.IGNORECASE)),
    ('draw_stalemate', re.compile(r"\bstalemate\b", re.IGNORECASE)),
    ('draw_50_move', re.compile(r"\bfifty[- ]move\s+rule\b", re.IGNORECASE)),
    ('draw_result', re.compile(r"(?:½\s*[-–]\s*½|1/2\s*[-–]\s*1/2)")),
)


def _parse_game_over_panel_text(text):
    """Return a logical message name if OCR text from the status panel shows a game-over state."""
    if not text:
        return None
    for name, pattern in _GAME_OVER_PANEL_PATTERNS:
        if pattern.search(text):
            return name
    return None

# Profile-extracted result templates are matched strictly; the legacy
# chessimage/ references may come from a different screen layout, so they keep
# their historic looser threshold.
PROFILE_RESULT_THRESHOLD = 0.8
LEGACY_RESULT_THRESHOLD = 0.70

_LEGACY_RESULT_FILES = {
    'black_win': 'blackwin_result',
    'white_win': 'whitewin_result',
    'draw': 'draw_result',
}


class LichessSite(Site):
    name = "lichess"
    home_url = "https://lichess.org"

    # Lichess repositions the clock between start, play and end states, which
    # is what makes the end-coordinate clock probe a usable end-of-game signal.
    clock_position_varies_by_state = True
    live_clock_states = ("play", "start1", "start2")
    end_clock_states = ("end1", "end2", "end3")

    supports_berserk = True
    supports_back_to_lobby = True

    result_template_files = {
        'white_win': 'whitewin_result.png',
        'black_win': 'blackwin_result.png',
        'draw': 'draw_result.png',
    }
    optional_result_templates = frozenset()

    game_over_message_files = {
        'aborted': 'aborted_result.png',
        'didnt_move': 'didnt_move_result.png',
    }

    def __init__(self):
        self._result_refs = None
        self._message_refs = None
        self._last_panel_ocr_time = None
        self._last_observed_fen = None
        self._fen_unchanged_since = None
        self._screen_size = None

    def _reset_ocr_throttle(self):
        self._last_panel_ocr_time = None
        self._last_observed_fen = None
        self._fen_unchanged_since = None

    # ------------------------------------------------------------------
    # templates
    # ------------------------------------------------------------------
    def _template_dir(self):
        from auto_calibration.config import get_config
        return get_config().get_template_dir()

    def _result_references(self):
        """Result reference images as (name, image, threshold) triples."""
        if self._result_refs is not None:
            return self._result_refs
        refs = []
        try:
            from auto_calibration.template_extractor import TemplateExtractor
            extractor = TemplateExtractor(template_dir=str(self._template_dir()))
            profile_templates = extractor.load_result_templates(self.result_template_files)
            for name, ref in (profile_templates or {}).items():
                if ref is not None:
                    refs.append((name, ref, PROFILE_RESULT_THRESHOLD))
        except Exception:
            pass
        if not refs:
            for name, stem in _LEGACY_RESULT_FILES.items():
                ref = cv2.imread(f"chessimage/{stem}.png")
                if ref is not None:
                    refs.append((name, ref, LEGACY_RESULT_THRESHOLD))
        self._result_refs = refs
        return refs

    def _message_references(self):
        if self._message_refs is None:
            try:
                from auto_calibration.template_extractor import TemplateExtractor
                extractor = TemplateExtractor(template_dir=str(self._template_dir()))
                templates = extractor.load_game_over_message_templates()
                self._message_refs = list(templates.items())
            except Exception:
                self._message_refs = []
        return self._message_refs

    # ------------------------------------------------------------------
    # new game
    # ------------------------------------------------------------------
    def detect_new_game(self, expected_time=None):
        # try to read bot clock for start position. if none is found, then
        # haven't started the game
        for state in ["start1", "start2"]:
            res, details = read_clock(capture_bottom_clock(state=state), return_details=True)
            if res is not None:
                # In 'start' states, the digits should be roughly vertically
                # centered in the crop. If they are significantly shifted, it
                # might be the 'play' clock being seen.
                v_center = details.get('v_center', 0)
                orig_h = details.get('original_height', 66)
                v_error = abs(v_center - orig_h / 2)

                if v_error > orig_h * 0.1:  # Tightened to 10% off-center
                    continue

                # Validate against expected time. The window is asymmetric
                # (see Site.clock_matches_new_game): a clock only counts down,
                # so being below the start time just means we were late to
                # notice, while being above it means a different time control.
                if not self.clock_matches_new_game(res, expected_time):
                    continue

                # Starting Board Verification (the "strict" check). If we
                # found a valid clock, verify the board is at (or one white
                # move into) the starting position: as black the opponent may
                # already have moved before we scan
                board_img = capture_board()
                # Side is not known yet; try 'w' first as it's most common
                try:
                    start_like = self.start_like_board_fens()
                    test_fen = get_fen_from_image(board_img, bottom="w", fast_mode=True)
                    if chess.Board(test_fen).board_fen() not in start_like:
                        # Could be we are playing as black, try other orientation
                        test_fen_b = get_fen_from_image(board_img, bottom="b", fast_mode=True)
                        if chess.Board(test_fen_b).board_fen() not in start_like:
                            continue  # Not a start-like board in either orientation
                except Exception:
                    continue

                # An aborted / "didn't move" game leaves a start-like board
                # (0 or 1 ply) and a full clock at the start1 position because
                # the compact post-abort panel does not push the clock down to
                # end1. Reject any screen showing a game-over message or result.
                if self.game_over_screen_visible():
                    return None

                return res

        return None  # either returns None, no clock found

    # ------------------------------------------------------------------
    # game end
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # interaction
    # ------------------------------------------------------------------
    def resign(self, actions):
        try:
            from auto_calibration.config import get_config
            x, y = get_config().get_resign_button_position()
            actions.log(f"Using calibrated resign button position: ({x}, {y})\n")
        except Exception:
            x, y = START_X + 10.5 * STEP, START_Y + 4.8 * STEP
            actions.log(f"Using hardcoded resign button position: ({x}, {y})\n")
        actions.click(x, y, tolerance=10, clicks=2, duration=np.random.uniform(0.3, 0.7))
        return True

    def _right_panel_bbox(self):
        """Bounding box (x, y, w, h) covering the right-hand game/arena panel."""
        return (int(START_X + 8 * STEP), max(0, int(START_Y)), int(6 * STEP), int(8.5 * STEP))

    def _berserk_search_region(self):
        """Return (search_region, fallback_point) around the player's clock row.

        Lichess renders the icon-only "Go berserk" button in the same flex row
        as the player's own clock (``div.rclock-bottom``): the clock box is on
        the left, then the icon (and, in a tournament, the rank badge) on the
        right. The calibrated clock boxes tell us the row's vertical band for
        every start/play state, and the rating box's right edge anchors the
        right side of the panel.
        """
        from auto_calibration.config import get_config

        cfg = get_config()
        clock_boxes = [
            cfg.get_clock_position("bottom_clock", state)
            for state in ("start1", "start2", "play")
        ]
        clock_h = max(box[3] for box in clock_boxes)
        pad_y = int(round(clock_h * 0.35))
        x1 = max(box[0] + box[2] for box in clock_boxes)
        y1 = max(0, min(box[1] for box in clock_boxes) - pad_y)
        y2 = max(box[1] + box[3] for box in clock_boxes) + pad_y

        rating_rights = []
        for key in ("own_white", "own_black", "opp_white", "opp_black"):
            try:
                rx, _ry, rw, _rh = cfg.get_rating_position(key)
            except Exception:
                continue
            if rw > 0:
                rating_rights.append(rx + rw)
        if rating_rights:
            panel_right = max(rating_rights) + max(2, int(round(clock_h * 0.15)))
        else:
            panel_right = x1 + int(round(clock_boxes[-1][2] * 0.85))
        if panel_right <= x1 + 4:
            panel_right = x1 + max(60, int(round(clock_boxes[-1][2] * 0.85)))

        region = (int(x1), int(y1), int(panel_right - x1), int(y2 - y1))
        # If the icon cannot be detected (e.g. a theme/zoom edge case), aim
        # at the free space to the right of the clock where Lichess puts it.
        fallback = (
            int(x1 + 0.38 * (panel_right - x1)),
            int(y1 + (y2 - y1) / 2),
        )
        return region, fallback

    def berserk(self, actions):
        pos = None
        try:
            from auto_calibration.button_detector import find_berserk_button
            search_region, fallback = self._berserk_search_region()
        except Exception:
            search_region, fallback = self._right_panel_bbox(), (
                START_X + 10.2 * STEP,
                START_Y + 6.4 * STEP,
            )
        try:
            full_img = SCREEN_CAPTURE.capture()
            if full_img is not None and full_img.size > 0:
                pos = find_berserk_button(
                    image=full_img[:, :, :3],
                    search_region=search_region,
                )
        except Exception:
            pos = None

        if pos is not None:
            x, y = pos
            actions.log(f"Found Berserk button dynamically at ({x}, {y})\n")
        else:
            x, y = fallback
            actions.log(f"Berserk button not found dynamically, using fallback position: ({x:.0f}, {y:.0f})\n")
        actions.click(x, y, tolerance=10, clicks=1, duration=np.random.uniform(0.3, 0.7))
        pause = float(np.random.uniform(*BERSERK_POST_CLICK_DELAY_RANGE))
        actions.log(f"Post-berserk pause: {pause:.2f}s\n")
        time.sleep(pause)
        return True

    def back_to_lobby(self, actions):
        pos = None
        try:
            from auto_calibration.button_detector import find_back_to_tournament_button
            full_img = SCREEN_CAPTURE.capture()
            if full_img is not None and full_img.size > 0:
                pos = find_back_to_tournament_button(
                    image=full_img[:, :, :3],
                    search_region=self._right_panel_bbox(),
                )
        except Exception:
            pos = None

        if pos is not None:
            x, y = pos
            actions.log(f"Found BACK TO TOURNAMENT button dynamically at ({x}, {y})\n")
        else:
            x, y = START_X + 10.5 * STEP, START_Y + 4.1 * STEP
            actions.log(f"BACK TO TOURNAMENT button not found dynamically, using fallback position: ({x:.0f}, {y:.0f})\n")
        actions.click(x, y, tolerance=10, clicks=1, duration=np.random.uniform(0.3, 0.7))
        pause = float(np.random.uniform(*BERSERK_POST_CLICK_DELAY_RANGE))
        actions.log(f"Post-berserk pause: {pause:.2f}s\n")
        time.sleep(pause)
        return True

    def join_tournament(self, actions, tournament_name=None, tournament_url=None):
        """Locate and click JOIN on a Lichess Arena tournament page.

        If JOIN is not already visible:
        - When ``tournament_url`` is supplied and ``actions.navigate_url`` is
          available, clicks the browser address bar, types the URL, and presses
          Enter before scanning for JOIN.
        - Otherwise, when ``tournament_name`` is supplied, navigates via
          PLAY -> Arena tournaments -> tournament name -> JOIN.
        """
        from auto_calibration.button_detector import (
            find_arena_tournaments_menu_item,
            find_join_tournament_button,
            find_play_button,
            find_tournament_entry,
        )

        def _capture_bgr():
            full = SCREEN_CAPTURE.capture()
            if full is None or full.size == 0:
                return None
            return full[:, :, :3]

        def _find_join_with_scroll(initial_img, max_scrolls=2):
            pos = find_join_tournament_button(image=initial_img)
            if pos is not None:
                return pos
            scroll_fn = getattr(actions, "scroll", None)
            if scroll_fn is None or initial_img is None:
                return None
            h, w = initial_img.shape[:2]
            # Team Battles place a tall team leaderboard above the JOIN button,
            # pushing it to or below the bottom edge of the viewport.
            for _ in range(max_scrolls):
                scroll_fn(-5, int(w * 0.50), int(h * 0.50))
                actions.sleep(0.4)
                scrolled_img = _capture_bgr()
                if scrolled_img is None:
                    break
                pos = find_join_tournament_button(image=scrolled_img)
                if pos is not None:
                    return pos
            return None

        # 1. If already on the tournament page, click JOIN right away.
        #    Only scroll here when no tournament_url was given (if a URL was
        #    supplied and JOIN isn't visible yet, navigate to the URL first,
        #    then scroll there if a Team Battle leaderboard pushes JOIN down).
        clean_url = str(tournament_url or "").strip()
        img = _capture_bgr()
        if img is None:
            return False
        pos = _find_join_with_scroll(img, max_scrolls=(0 if clean_url else 2))
        if pos is not None:
            x, y = pos
            actions.log(f"Found JOIN tournament button at ({x}, {y})\n")
            actions.click(x, y, tolerance=8, clicks=1, duration=np.random.uniform(0.3, 0.7))
            return True

        if clean_url and getattr(actions, "navigate_url", None) is not None:
            actions.log(f"Navigating to tournament URL via address bar: {clean_url}\n")
            actions.navigate_url(clean_url)
            actions.sleep(2.5)
            for attempt in range(4):
                t_img = _capture_bgr()
                if t_img is not None:
                    # Try scrolling on the 2nd+ attempt once the page has rendered.
                    pos = _find_join_with_scroll(t_img, max_scrolls=(2 if attempt >= 1 else 0))
                    if pos is not None:
                        x, y = pos
                        actions.log(f"Found JOIN tournament button at ({x}, {y})\n")
                        actions.click(x, y, tolerance=8, clicks=1, duration=np.random.uniform(0.3, 0.7))
                        return True
                actions.sleep(1.0)
            actions.log(f"Navigated to {clean_url}, but JOIN button was not found on screen.\n")
            return False

        clean_name = str(tournament_name or "").strip()
        if not clean_name:
            actions.log("JOIN tournament button not found on screen.\n")
            return False

        # 2. Check if we are already on the /tournament schedule page showing this arena.
        entry_pos = find_tournament_entry(clean_name, image=img)
        if entry_pos is None:
            # Navigate manually: hover PLAY -> click "Arena tournaments"
            play_pos = find_play_button(image=img)
            if play_pos is None:
                actions.log("Could not find PLAY navbar button to navigate to Arena tournaments.\n")
                return False
            px, py = play_pos
            actions.log(f"Hovering PLAY at ({px}, {py}) to open Arena tournaments menu...\n")
            actions.click(px, py, tolerance=4, clicks=0, duration=np.random.uniform(0.25, 0.5))
            actions.sleep(0.6)

            menu_img = _capture_bgr()
            menu_pos = find_arena_tournaments_menu_item(image=menu_img) if menu_img is not None else None
            if menu_pos is None:
                actions.log("Could not find 'Arena tournaments' in PLAY dropdown.\n")
                return False
            mx, my = menu_pos
            actions.log(f"Clicking 'Arena tournaments' at ({mx}, {my})...\n")
            actions.click(mx, my, tolerance=6, clicks=1, duration=np.random.uniform(0.25, 0.5))
            actions.sleep(2.0)

            sched_img = _capture_bgr()
            if sched_img is None:
                return False
            entry_pos = find_tournament_entry(clean_name, image=sched_img)
            if entry_pos is None:
                actions.log(f"Could not find tournament '{clean_name}' on Arena schedule page.\n")
                return False

        ex, ey = entry_pos
        actions.log(f"Clicking tournament '{clean_name}' at ({ex}, {ey})...\n")
        actions.click(ex, ey, tolerance=6, clicks=1, duration=np.random.uniform(0.3, 0.6))
        actions.sleep(2.0)

        # 3. Now find and click JOIN on the opened tournament page.
        for _ in range(3):
            t_img = _capture_bgr()
            if t_img is not None:
                pos = find_join_tournament_button(image=t_img)
                if pos is not None:
                    x, y = pos
                    actions.log(f"Found JOIN tournament button at ({x}, {y})\n")
                    actions.click(x, y, tolerance=8, clicks=1, duration=np.random.uniform(0.3, 0.7))
                    return True
            actions.sleep(1.0)

        actions.log(f"Opened '{clean_name}', but JOIN button was not found on screen.\n")
        return False

    def withdraw_tournament(self, actions):
        """Locate and click PAUSE / WITHDRAW on a Lichess Arena tournament page."""
        try:
            from auto_calibration.button_detector import find_withdraw_tournament_button
            full_img = SCREEN_CAPTURE.capture()
            if full_img is None or full_img.size == 0:
                return False
            pos = find_withdraw_tournament_button(image=full_img[:, :, :3])
        except Exception:
            pos = None

        if pos is None:
            actions.log("PAUSE/WITHDRAW tournament button not found on screen.\n")
            return False

        x, y = pos
        actions.log(f"Found PAUSE/WITHDRAW tournament button at ({x}, {y})\n")
        actions.click(x, y, tolerance=8, clicks=1, duration=np.random.uniform(0.3, 0.7))
        return True

    def is_tournament_finished(self):
        """Return True if the visible Lichess tournament page has finished."""
        try:
            from auto_calibration.button_detector import is_tournament_finished_screen
            full_img = SCREEN_CAPTURE.capture()
            if full_img is None or full_img.size == 0:
                return False
            return bool(is_tournament_finished_screen(image=full_img[:, :, :3]))
        except Exception:
            return False
    #: time-control button cannot be found by template detection.
    _TIME_CONTROL_OFFSETS = {
        "1+0":   (1.7, 0.7),
        "2+1":   (3.7, 0.7),
        "3+0":   (5.7, 0.7),
        "3+2":   (1.7, 1.7),
        "5+0":   (3.7, 1.7),
        "5+3":   (5.7, 1.7),
        "10+0":  (1.7, 2.7),
        "10+5":  (3.7, 2.7),
        "15+10": (5.7, 2.7),
    }

    def _click_time_control_fallback(self, actions, time_control):
        """Hardcoded lobby positions when dynamic detection fails."""
        dx, dy = self._TIME_CONTROL_OFFSETS.get(time_control,
                                                self._TIME_CONTROL_OFFSETS["1+0"])
        actions.click(START_X + dx * STEP, START_Y + dy * STEP,
                      tolerance=20, clicks=1, duration=np.random.uniform(0.3, 0.7))

    @staticmethod
    def _custom_seek_url(time_control):
        """URL that opens Lichess's custom seek modal prefilled for sub-minute TCs.

        Lichess quick pairing has no UltraBullet button, so a 15s game is
        sought through the lobby modal: ``minutesPerSide=0.25`` is 15 seconds
        and ``gameMode=rated`` keeps it a rated seek.
        """
        m = re.fullmatch(r"\s*([¼½¾]|\d*\.?\d+)\+(\d+)\s*", str(time_control or ""))
        if not m:
            return None
        base, inc = m.groups()
        minutes = {"¼": 0.25, "½": 0.5, "¾": 0.75}.get(base)
        if minutes is None:
            try:
                minutes = float(base)
            except ValueError:
                return None
        if minutes >= 1.0:
            return None
        return (
            "https://lichess.org/?minutesPerSide={}&increment={}&gameMode=rated#hook"
            .format(f"{minutes:g}", int(inc))
        )

    def _start_custom_seek(self, actions, time_control, url):
        navigate = getattr(actions, "navigate_url", None)
        if navigate is None:
            actions.log(
                f"Cannot seek {time_control} via custom lobby: URL navigation unavailable. \n"
            )
            return False
        actions.log(
            f"Opening custom seek for {time_control} at {url}. \n"
        )
        navigate(url)
        actions.sleep(2.5)
        try:
            from auto_calibration.button_detector import (
                find_create_lobby_game_button,
            )
        except ImportError:
            actions.log("Button detector unavailable for custom seek. \n")
            return False
        for _attempt in range(4):
            full_img = SCREEN_CAPTURE.capture()
            if full_img is not None and getattr(full_img, "size", 0) > 0:
                pos = find_create_lobby_game_button(image=full_img[:, :, :3])
                if pos is not None:
                    x, y = pos
                    actions.log(
                        f"Found Create lobby game button at ({x}, {y}). \n"
                    )
                    actions.click(x, y, tolerance=12, clicks=1,
                                  duration=np.random.uniform(0.3, 0.7))
                    return True
            actions.sleep(1.0)
        actions.log(
            f"Create lobby game button not found for {time_control}. \n"
        )
        return False

    def start_new_game(self, actions, time_control="1+0"):
        custom_url = self._custom_seek_url(time_control)
        if custom_url is not None:
            return self._start_custom_seek(actions, time_control, custom_url)
        try:
            from auto_calibration.button_detector import (
                find_play_button, find_time_control_button)
            dynamic = True
        except ImportError:
            dynamic = False

        if dynamic:
            actions.log("Using dynamic button detection for new game with time control {}. \n".format(time_control))

            # Step 1: Click the PLAY button
            play_pos = find_play_button()
            if play_pos is not None:
                play_button_x, play_button_y = play_pos
                actions.log("Found PLAY button at ({}, {}). \n".format(play_button_x, play_button_y))
            else:
                actions.log("PLAY button not found dynamically, using fallback position. \n")
                play_button_x, play_button_y = START_X - 1.9 * STEP, START_Y - 0.4 * STEP

            actions.click(play_button_x, play_button_y, tolerance=10, clicks=1,
                          duration=np.random.uniform(0.3, 0.7))
            actions.sleep(1.5)  # Wait for menu to appear

            # Step 2: Click the time control button
            tc_pos = find_time_control_button(time_control)
            if tc_pos is not None:
                to_x, to_y = tc_pos
                actions.log("Found time control {} button at ({}, {}). \n".format(time_control, to_x, to_y))
                actions.click(to_x, to_y, tolerance=20, clicks=1,
                              duration=np.random.uniform(0.3, 0.7))
            else:
                actions.log("Time control {} button not found dynamically, trying fallback. \n".format(time_control))
                self._click_time_control_fallback(actions, time_control)
        else:
            actions.log("Using hardcoded positions for new game with time control {}. \n".format(time_control))
            play_button_x, play_button_y = START_X - 1.9 * STEP, START_Y - 0.4 * STEP
            actions.click(play_button_x, play_button_y, tolerance=10, clicks=1,
                          duration=np.random.uniform(0.3, 0.7))
            actions.sleep(1.5)
            self._click_time_control_fallback(actions, time_control)

        return True

    def clock_readable_at_end_positions(self):
        """
        Whether any end-state clock coordinate yields a reading.

        Only meaningful because Lichess moves its clock when the game ends.
        Kept public because the client uses it as a guarded fallback.
        """
        for state in self.end_clock_states:
            if read_clock(capture_bottom_clock(state=state)) is not None:
                return True
        return False

    def _status_panel_bbox(self):
        """
        Compute the (x, y, width, height) of the inner right-hand status and
        notation panel, between the top and bottom play clocks and trimmed to
        exclude both player-name rows and the move-navigation toolbar.
        """
        try:
            top_x, top_y, _, top_h = get_clock_info('top_clock', 'play')
            bot_x, bot_y, _, _ = get_clock_info('bottom_clock', 'play')
        except Exception:
            top_x, top_y, top_h = TOP_CLOCK_X, TOP_CLOCK_Y, CLOCK_HEIGHT
            bot_x, bot_y = BOTTOM_CLOCK_X, BOTTOM_CLOCK_Y

        gap_top = top_y + top_h
        gap_h = bot_y - gap_top
        panel_w = int(8 * STEP * STATUS_PANEL_WIDTH_RATIO)
        if gap_h <= 20 or panel_w <= 20:
            return None

        inner_y = int(gap_top + STATUS_PANEL_TOP_TRIM * gap_h)
        inner_h = int((STATUS_PANEL_BOTTOM_TRIM - STATUS_PANEL_TOP_TRIM) * gap_h)
        if inner_h <= 10:
            return None
        return (int(min(top_x, bot_x)), inner_y, panel_w, inner_h)

    def _capture_status_panel(self):
        """Capture the trimmed inner status/notation panel as a BGR array."""
        bbox = self._status_panel_bbox()
        if bbox is None:
            return None
        x, y, w, h = max(0, bbox[0]), max(0, bbox[1]), bbox[2], bbox[3]
        if self._screen_size is None:
            try:
                full = SCREEN_CAPTURE.capture()
                if full is not None and full.ndim >= 2 and full.shape[0] > 0 and full.shape[1] > 0:
                    self._screen_size = (int(full.shape[1]), int(full.shape[0]))
            except Exception:
                pass
        if self._screen_size is not None:
            sw, sh = self._screen_size
            if x >= sw or y >= sh:
                return None
            w = min(w, sw - x)
            h = min(h, sh - y)
        if w <= 0 or h <= 0:
            return None
        im = SCREEN_CAPTURE.capture((x, y, w, h))
        if im is None or im.size == 0:
            return None
        return im[:, :, :3].copy()

    def _ocr_status_panel_words(self):
        """OCR the status panel and return (text, screen_cx, screen_cy) words."""
        bbox = self._status_panel_bbox()
        if bbox is None:
            return []
        try:
            full = SCREEN_CAPTURE.capture()
        except Exception:
            return []
        if full is None or full.size == 0 or full.ndim < 2:
            return []
        x = max(0, int(bbox[0]))
        y = max(0, int(bbox[1]))
        w = int(bbox[2])
        h = int(bbox[3])
        sh, sw = full.shape[:2]
        if x >= sw or y >= sh:
            return []
        w = min(w, sw - x)
        h = min(h, sh - y)
        if w <= 0 or h <= 0:
            return []
        crop = full[y:y + h, x:x + w]
        if crop.ndim == 3:
            crop = crop[:, :, :3]
        try:
            gray = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray)) < 127.0:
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
            cx = x + int(data["left"][i]) + int(data["width"][i]) // 2
            cy = y + int(data["top"][i]) + int(data["height"][i]) // 2
            words.append((text, cx, cy))
        return words

    def find_rematch_control(self, attempts=3, retry_delay=0.35):
        """Locate Lichess's REMATCH / ACCEPT control in the status panel.

        OCR occasionally misses the button on the first pass while the
        post-game panel is still settling, so retry briefly before giving up
        and falling back to matchmaking.
        """
        for attempt in range(max(1, int(attempts))):
            control = parse_rematch_action(self._ocr_status_panel_words())
            if control is not None:
                return control
            if attempt + 1 < attempts:
                time.sleep(retry_delay)
        return None

    def rematch(self, actions):
        control = self.find_rematch_control()
        if control is None:
            actions.log(
                "Lichess: no rematch control found on the post-game screen "
                "after 3 OCR attempts. \n"
            )
            return ""
        kind, (x, y) = control
        label = "Accept rematch" if kind == "accepted" else "Rematch"
        actions.log(
            f"Lichess: clicking {label} button at ({x}, {y}). \n"
        )
        actions.click(
            x, y, tolerance=10, clicks=1,
            duration=np.random.uniform(0.3, 0.7),
        )
        return kind

    def _ocr_status_panel(self):
        """
        OCR the trimmed right-hand status panel to recognise aborted /
        didn't-move endings (and other game-over banners) without requiring
        pre-captured per-profile message templates.
        """
        try:
            region = self._capture_status_panel()
            if region is None or region.size == 0:
                return None
            gray = cv2.cvtColor(np.ascontiguousarray(region), cv2.COLOR_BGR2GRAY)
            # Support dark themes: tesseract expects dark text on a light background.
            if float(np.mean(gray)) < 127.0:
                gray = 255 - gray
            txt = pytesseract.image_to_string(gray, config="--psm 6")
            return _parse_game_over_panel_text(txt)
        except Exception:
            return None

    def find_game_over_message(self, allow_ocr=True):
        """
        Detect a game that ended without a result box, via its notation-panel
        message: "White/Black aborted the game", "White/Black didn't move",
        or post-game buttons ("NEW OPPONENT", "BACK TO TOURNAMENT", "REMATCH").

        These endings leave none of the usual game-end signals: the board is
        still start-like (0 or 1 ply, so no board outcome), there is no result
        box for the result templates to match, and the compact post-abort
        panel leaves the bottom clock sitting at the live play/start1 position
        so the clock-position fallback never fires either.

        Tries fast template matching first when profile message templates are
        present (searching the full status panel rather than only the narrow
        white-notation column, which clips centred messages), then falls back
        to OCR over the trimmed status panel when ``allow_ocr`` is True.

        Returns the matched message name (truthy) or None.
        """
        refs = self._message_references()
        if refs:
            try:
                region = self._capture_status_panel()
                if region is None or region.size == 0:
                    region = capture_white_notation()
                if region is not None and region.size > 0:
                    region_gray = cv2.cvtColor(np.ascontiguousarray(region), cv2.COLOR_BGR2GRAY)
                    for name, ref in refs:
                        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
                        if (region_gray.shape[0] < ref_gray.shape[0]
                                or region_gray.shape[1] < ref_gray.shape[1]):
                            continue
                        score = cv2.matchTemplate(region_gray, ref_gray, cv2.TM_CCOEFF_NORMED).max()
                        if score > GAME_OVER_MESSAGE_MATCH_THRESHOLD:
                            return name
            except Exception:
                pass

        if allow_ocr:
            return self._ocr_status_panel()
        return None

    def game_over_screen_visible(self):
        if self.find_game_over_message(allow_ocr=True) is not None:
            return True
        try:
            result_img = capture_result(arena=False)
            if result_img is not None and result_img.size > 0:
                for _name, ref, threshold in self._result_references():
                    if compare_result_images(result_img, ref) > threshold:
                        return True
        except Exception:
            pass
        return False

    def detect_game_end(self, fens=None, arena=False, position_counts=None):
        fens = fens or []

        # Method 1: board outcome (checkmate/stalemate/insufficient material,
        # gated on len(fens) >= 2 so an unlinked single-FEN resync wipe where
        # a piece read as empty cannot fabricate INSUFFICIENT_MATERIAL) plus
        # automatic Lichess threefold repetition from whole-game
        # position_counts (Board(fens[-1]) alone has no move_stack).
        if len(fens) > 0:
            board = chess.Board(fens[-1])
            outcome = board.outcome() if len(fens) >= 2 else None
            if outcome is not None:
                self._reset_ocr_throttle()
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
                self._reset_ocr_throttle()
                return GameEndSignal(
                    method="board_outcome",
                    result="draw",
                    detail={
                        'termination': chess.Termination.THREEFOLD_REPETITION,
                        'fen': fens[-1],
                    },
                )

        # Method 2: result image comparison, using calibrated coordinates
        try:
            result_img = capture_result(arena=arena)
            if result_img is not None and result_img.size > 0:
                for name, ref, threshold in self._result_references():
                    score = compare_result_images(result_img, ref)
                    if score > threshold:
                        self._reset_ocr_throttle()
                        return GameEndSignal(
                            method="result_template",
                            result=name,
                            detail={'score': round(float(score), 3), 'threshold': threshold},
                        )
        except Exception:
            # Don't fail the game check if result image comparison fails
            pass

        # Method 2b (fast): template-matched game-over message if the profile
        # supplies aborted/didnt_move templates
        message = self.find_game_over_message(allow_ocr=False)
        if message:
            self._reset_ocr_throttle()
            return GameEndSignal(method="message", detail={'message': message})

        # Method 3: fallback - clock readable at end positions but NOT at play
        # position, catching a UI change caused by the game ending.
        # Guard: at game start ("play the first move" state) the clock also
        # sits away from the play position and can bleed into an end-state
        # region, so a start-position board is never treated as a game end here.
        try:
            start_placement = chess.STARTING_FEN.split()[0]
            board_start_like = (len(fens) > 0 and fens[-1].split()[0] == start_placement)
            if not board_start_like:
                play_clock = read_clock(capture_bottom_clock(state="play"))
                if play_clock is None and self.clock_readable_at_end_positions():
                    self._reset_ocr_throttle()
                    return GameEndSignal(method="clock_fallback")
        except Exception:
            pass

        # Method 2b (OCR fallback): catches aborted / "didn't move" endings
        # without requiring per-profile message templates, and acts as a
        # stalled-board safety net for any ending missing a result template.
        now = time.monotonic()
        last_placement = fens[-1].split()[0] if fens else None
        if last_placement != self._last_observed_fen or self._fen_unchanged_since is None:
            self._last_observed_fen = last_placement
            self._fen_unchanged_since = now

        is_start_like = (
            last_placement is None
            or last_placement in self.start_like_board_fens()
        )
        since_last_ocr = (
            float('inf')
            if self._last_panel_ocr_time is None
            else (now - self._last_panel_ocr_time)
        )
        should_ocr = (
            (is_start_like and since_last_ocr >= GAME_OVER_OCR_START_INTERVAL)
            or (
                not is_start_like
                and (now - self._fen_unchanged_since) >= GAME_OVER_OCR_STALL_DELAY
                and since_last_ocr >= GAME_OVER_OCR_STALL_INTERVAL
            )
        )
        if should_ocr:
            self._last_panel_ocr_time = now
            message = self._ocr_status_panel()
            if message:
                self._reset_ocr_throttle()
                res_name = "draw" if message.startswith("draw_") else None
                return GameEndSignal(
                    method="message",
                    result=res_name,
                    detail={'message': message},
                )

        return None
