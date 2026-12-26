"""PySide6 desktop Control Center for HumanChessPlayer."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPixmap, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from common.lichess_tournaments import LichessTournament, fetch_public_tournaments

# Standard recurring Chess.com arenas (Chess.com has no public global live-arena API).
_CHESS_COM_ARENA_PRESETS = [
    ("1 + 0 Bullet Arena", 60, 0),
    ("2 + 1 Bullet Arena", 120, 1),
    ("3 + 0 Blitz Arena", 180, 0),
    ("3 + 2 Blitz Arena", 180, 2),
    ("5 + 0 Blitz Arena", 300, 0),
    ("10 + 0 Rapid Arena", 600, 0),
]
_CHESS_COM_ARENA_PRESET_MAP = {p[0]: p for p in _CHESS_COM_ARENA_PRESETS}
from gui.config import (
    LauncherConfig,
    ProfileInfo,
    REPO_ROOT,
    SITE_URLS,
    build_debug_cmd,
    build_live_calibrator_cmd,
    build_offline_fitter_cmd,
    build_play_cmd,
    build_readback_test_cmd,
    build_xephyr_cmd,
    discover_prob_models,
    discover_profiles,
    format_command,
    normalize_display,
    resolve_python_executable,
)
from gui.history_tab import HistoryTab
from gui.reconcile_tab import ReconcileTab
from gui.process_manager import (
    LogEvent,
    ManagedProcess,
    is_xephyr_running,
    run_oneshot_command,
)
from gui.theme import COLORS, Card, CollapsibleSection, build_stylesheet, set_pill_state

IS_LINUX = sys.platform.startswith("linux")

TC_PRESETS = [
    ("¼+0", 15, 0),
    ("1+0", 60, 0),
    ("2+1", 120, 1),
    ("3+0", 180, 0),
    ("3+2", 180, 2),
    ("5+0", 300, 0),
    ("10+0", 600, 0),
]

RATING_OPTIONS = ["Default", "2200", "2450", "2700", "2850"]
REEVAL_OPTIONS = ["Default", "human", "random", "eval"]
HUMAN_SEARCH_OPTIONS = ["Default", "myopic_tree", "recalibrated", "legacy"]
LOG_LEVEL_OPTIONS = ["PERF", "INFO", "DEBUG", "WARN", "ERROR"]
RESOLUTION_OPTIONS = ["1920x1080", "2560x1440", "1600x900", "1280x720"]
BROWSER_OPTIONS = ["auto", "chrome", "chromium", "firefox", "none"]
GLAMOR_OPTIONS = ["auto", "yes", "no"]


def _field_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("FieldLabel")
    return lbl


class HumanChessLauncherApp(QMainWindow):
    _arenas_fetched_sig = Signal(object, object)
    _xephyr_oneshot_done_sig = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("HumanChessPlayer — Control Center")
        self.resize(1120, 840)
        self.setMinimumSize(940, 680)

        icon_path = REPO_ROOT / "assets" / "icons" / "controller.png"
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.python_exe = resolve_python_executable(REPO_ROOT)
        self.cfg = LauncherConfig.load()
        self.profiles: List[ProfileInfo] = []
        self.profile_map: Dict[str, ProfileInfo] = {}
        self._arena_tournaments: List[LichessTournament] = []
        self._arena_label_map: Dict[str, LichessTournament] = {}

        self.event_queue: "queue.Queue[LogEvent]" = queue.Queue()
        self.proc = ManagedProcess(self.event_queue)
        self._xephyr_running = False
        self._console_expanded = True
        self._console_saved_sizes: List[int] = [560, 220]
        self._console_user_pref = True
        self._loading_ui = True

        self._arenas_fetched_sig.connect(self._on_arenas_fetched)
        self._xephyr_oneshot_done_sig.connect(
            lambda: QTimer.singleShot(250, self._refresh_xephyr_badge)
        )

        self._live_push_timer = QTimer(self)
        self._live_push_timer.setSingleShot(True)
        self._live_push_timer.timeout.connect(self._push_live_params)

        self._build_layout()
        self._load_config_into_widgets()
        self._refresh_profiles(initial=True)
        self._loading_ui = False
        self._sync_arena_state()
        self._update_command_preview()

        self._event_timer = QTimer(self)
        self._event_timer.timeout.connect(self._poll_events)
        self._event_timer.start(60)

        self._xephyr_timer = QTimer(self)
        self._xephyr_timer.timeout.connect(self._refresh_xephyr_badge)
        if IS_LINUX:
            self._refresh_xephyr_badge()
            self._xephyr_timer.start(2000)

    # ------------------------------------------------------------------
    # Layout construction
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        central = QWidget()
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(12, 8, 12, 10)
        body_lay.setSpacing(6)

        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)

        top_widget = QWidget()
        top_lay = QVBoxLayout(top_widget)
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.setSpacing(6)

        self.tabs = QTabWidget()
        self.tab_play = self._build_play_tab()
        self.tab_xephyr = self._build_xephyr_tab()
        self.tab_calib = self._build_calib_tab()
        self.tab_reconcile = ReconcileTab(get_account=self._reconcile_account)
        self.tab_history = HistoryTab(
            get_extra_profile_dirs=self._get_chrome_profile_dirs,
            get_account=self._reconcile_account,
            open_reconcile_cb=self._open_reconcile_for_game,
        )

        self.tabs.addTab(self.tab_play, "Play")
        self.tabs.addTab(self.tab_xephyr, "Xephyr")
        self.tabs.addTab(self.tab_calib, "Calibration && Debug")
        self.tabs.addTab(self.tab_history, "History")
        self.tabs.addTab(self.tab_reconcile, "Reconcile")
        self.tabs.currentChanged.connect(self._on_tab_changed)

        top_lay.addWidget(self.tabs, 1)
        top_lay.addWidget(self._build_command_preview())

        self.console_container = self._build_console()

        self.splitter.addWidget(top_widget)
        self.splitter.addWidget(self.console_container)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([560, 210])

        body_lay.addWidget(self.splitter, 1)
        root.addWidget(body, 1)

    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("HeaderBar")
        lay = QHBoxLayout(header)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(10)

        # App icon + title
        icon_path = REPO_ROOT / "assets" / "icons" / "controller.png"
        if icon_path.is_file():
            lbl_icon = QLabel()
            pix = QPixmap(str(icon_path)).scaled(
                30,
                30,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            lbl_icon.setPixmap(pix)
            lay.addWidget(lbl_icon)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(1)
        lbl_title = QLabel("HumanChessPlayer")
        lbl_title.setObjectName("AppTitle")
        self.lbl_header_subtitle = QLabel("Control Center")
        self.lbl_header_subtitle.setObjectName("AppSubtitle")
        title_col.addWidget(lbl_title)
        title_col.addWidget(self.lbl_header_subtitle)
        lay.addLayout(title_col)

        lay.addStretch(1)

        # Tools dropdown
        btn_tools = QPushButton("Tools ▾")
        btn_tools.setObjectName("SmallButton")
        tools_menu = QMenu(btn_tools)
        tools_menu.addAction("Model Explorer", self._launch_model_explorer)
        tools_menu.addAction("Cheat Detection & Simulator", self._launch_cheat_detection)
        tools_menu.addSeparator()
        tools_menu.addAction("Open Logs Directory", self._open_logs_dir)
        btn_tools.setMenu(tools_menu)
        lay.addWidget(btn_tools)

        # Xephyr pill + quick button (Linux only)
        self.lbl_xephyr_pill = QLabel("○ Xephyr :2")
        self.lbl_xephyr_pill.setObjectName("StatusPill")
        self.btn_header_xephyr = QPushButton("Start Xephyr")
        self.btn_header_xephyr.setObjectName("SmallButton")
        self.btn_header_xephyr.clicked.connect(self._toggle_xephyr)

        if IS_LINUX:
            lay.addWidget(self.lbl_xephyr_pill)
            lay.addWidget(self.btn_header_xephyr)

        # Task status pill + global Stop
        self.lbl_task_pill = QLabel("○ Idle")
        self.lbl_task_pill.setObjectName("StatusPill")
        lay.addWidget(self.lbl_task_pill)

        self.btn_header_stop = QPushButton("■ Stop")
        self.btn_header_stop.setObjectName("DangerButton")
        self.btn_header_stop.setEnabled(False)
        self.btn_header_stop.clicked.connect(self._stop_active_task)
        lay.addWidget(self.btn_header_stop)

        return header

    # ------------------------------------------------------------------
    # Tab 1: Play
    # ------------------------------------------------------------------

    def _build_play_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        scroll.setWidget(inner)

        page = QVBoxLayout(inner)
        page.setContentsMargins(4, 6, 4, 6)
        page.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        # ---- Left Card: Session & Game Mode ----
        left_card = Card("Session & Time Control")
        lg = QGridLayout()
        lg.setHorizontalSpacing(10)
        lg.setVerticalSpacing(8)
        lg.setColumnStretch(1, 1)

        lg.addWidget(_field_label("Profile"), 0, 0)
        prof_row = QHBoxLayout()
        prof_row.setSpacing(6)
        self.cmb_play_profile = QComboBox()
        self.cmb_play_profile.currentTextChanged.connect(self._on_play_profile_selected)
        prof_row.addWidget(self.cmb_play_profile, 1)
        btn_ref = QPushButton("↻")
        btn_ref.setObjectName("SmallButton")
        btn_ref.setFixedWidth(32)
        btn_ref.setToolTip("Refresh calibration profiles")
        btn_ref.clicked.connect(lambda: self._refresh_profiles(initial=False))
        prof_row.addWidget(btn_ref)
        lg.addLayout(prof_row, 0, 1)

        self.lbl_profile_meta = QLabel("")
        self.lbl_profile_meta.setObjectName("MutedLabel")
        lg.addWidget(self.lbl_profile_meta, 1, 1)

        # Mode segmented selector
        lg.addWidget(_field_label("Mode"), 2, 0)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        self.btn_mode_casual = QPushButton("Casual")
        self.btn_mode_casual.setObjectName("SegmentButton")
        self.btn_mode_casual.setCheckable(True)
        self.btn_mode_arena = QPushButton("Arena Tournament")
        self.btn_mode_arena.setObjectName("SegmentButton")
        self.btn_mode_arena.setCheckable(True)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self.btn_mode_casual, 0)
        self._mode_group.addButton(self.btn_mode_arena, 1)
        self._mode_group.idClicked.connect(lambda _id: self._sync_arena_state())

        mode_row.addWidget(self.btn_mode_casual)
        mode_row.addWidget(self.btn_mode_arena)
        mode_row.addStretch(1)
        lg.addLayout(mode_row, 2, 1)

        # Quick time-control presets
        lg.addWidget(_field_label("Presets"), 3, 0)
        preset_row = QHBoxLayout()
        preset_row.setSpacing(5)
        for label, secs, inc in TC_PRESETS:
            b = QPushButton(label)
            b.setObjectName("PresetButton")
            b.clicked.connect(lambda _checked=False, s=secs, i=inc: self._apply_tc_preset(s, i))
            preset_row.addWidget(b)
        preset_row.addStretch(1)
        lg.addLayout(preset_row, 3, 1)

        # Spinboxes: Time / Increment / Games
        tc_grid = QGridLayout()
        tc_grid.setHorizontalSpacing(8)
        tc_grid.setVerticalSpacing(3)

        self.spn_time = QSpinBox()
        self.spn_time.setRange(10, 3600)
        self.spn_time.setSingleStep(10)
        self.spn_time.valueChanged.connect(self._update_command_preview)

        self.spn_increment = QSpinBox()
        self.spn_increment.setRange(0, 60)
        self.spn_increment.valueChanged.connect(self._update_command_preview)

        self.spn_games = QSpinBox()
        self.spn_games.setRange(1, 500)
        self.spn_games.valueChanged.connect(self._update_command_preview)

        tc_grid.addWidget(_field_label("Time (s)"), 0, 0)
        tc_grid.addWidget(_field_label("Increment (s)"), 0, 1)
        tc_grid.addWidget(_field_label("Games"), 0, 2)
        tc_grid.addWidget(self.spn_time, 1, 0)
        tc_grid.addWidget(self.spn_increment, 1, 1)
        tc_grid.addWidget(self.spn_games, 1, 2)
        lg.addLayout(tc_grid, 4, 0, 1, 2)

        # Session checkboxes
        self.chk_use_xephyr = QCheckBox("Run inside Xephyr window")
        self.chk_use_xephyr.toggled.connect(self._on_use_xephyr_toggled)
        if not IS_LINUX:
            self.chk_use_xephyr.setEnabled(False)
            self.chk_use_xephyr.setToolTip("Xephyr nested X11 sessions are available on Linux only.")
        lg.addWidget(self.chk_use_xephyr, 5, 0, 1, 2)

        self.chk_auto_start = QCheckBox("Auto-start new game on launch")
        self.chk_auto_start.toggled.connect(self._update_command_preview)
        lg.addWidget(self.chk_auto_start, 6, 0, 1, 2)

        rematch_row = QHBoxLayout()
        rematch_row.setSpacing(8)
        self.lbl_rematch_probability = _field_label("Rematch probability")
        rematch_row.addWidget(self.lbl_rematch_probability)
        self.spn_rematch_probability = QSpinBox()
        self.spn_rematch_probability.setRange(0, 100)
        self.spn_rematch_probability.setSingleStep(5)
        self.spn_rematch_probability.setSuffix("%")
        self.spn_rematch_probability.setFixedWidth(72)
        self.spn_rematch_probability.setToolTip(
            "Chance to offer or accept a rematch after a casual game.\n"
            "The bot waits 0.5–2s before clicking, then 4–7s for a new game "
            "before falling back to normal matchmaking."
        )
        self.spn_rematch_probability.valueChanged.connect(self._update_command_preview)
        rematch_row.addWidget(self.spn_rematch_probability)
        rematch_row.addStretch(1)
        lg.addLayout(rematch_row, 7, 0, 1, 2)

        left_card.body.addLayout(lg)
        left_card.body.addStretch(1)

        # ---- Right Card: Engine & Pacing ----
        self.lbl_live_badge = QLabel("LIVE")
        self.lbl_live_badge.setObjectName("LiveBadge")
        self.lbl_live_badge.setVisible(False)
        right_card = Card("Engine & Pacing", right_widget=self.lbl_live_badge)

        rg = QGridLayout()
        rg.setHorizontalSpacing(10)
        rg.setVerticalSpacing(8)
        rg.setColumnStretch(1, 1)
        rg.setColumnStretch(3, 1)

        self.edt_difficulty = QLineEdit()
        self.edt_difficulty.setPlaceholderText("3")
        self.edt_difficulty.textChanged.connect(self._on_live_text_changed)

        self.edt_quickness = QLineEdit()
        self.edt_quickness.setPlaceholderText("2.5")
        self.edt_quickness.textChanged.connect(self._on_live_text_changed)

        self.edt_mouse_quickness = QLineEdit()
        self.edt_mouse_quickness.setPlaceholderText("4")
        self.edt_mouse_quickness.textChanged.connect(self._on_live_text_changed)

        self.cmb_target_rating = QComboBox()
        self.cmb_target_rating.addItems(RATING_OPTIONS)
        self.cmb_target_rating.currentIndexChanged.connect(self._on_live_instant_changed)

        rg.addWidget(_field_label("Difficulty"), 0, 0)
        rg.addWidget(self.edt_difficulty, 0, 1)
        rg.addWidget(_field_label("Quickness"), 0, 2)
        rg.addWidget(self.edt_quickness, 0, 3)

        rg.addWidget(_field_label("Mouse Speed"), 1, 0)
        rg.addWidget(self.edt_mouse_quickness, 1, 1)
        rg.addWidget(_field_label("Target Rating"), 1, 2)
        rg.addWidget(self.cmb_target_rating, 1, 3)

        hint = QLabel("Leave blank for defaults (d=3, q=2.5, m=4). Larger quickness / mouse = slower.")
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        rg.addWidget(hint, 2, 0, 1, 4)

        quick_opts = QHBoxLayout()
        quick_opts.setSpacing(10)
        self.chk_sounds = QCheckBox("Enable alert sounds")
        self.chk_sounds.toggled.connect(self._on_live_instant_changed)
        quick_opts.addWidget(self.chk_sounds)
        quick_opts.addStretch(1)
        btn_reset = QPushButton("Reset Overrides")
        btn_reset.setObjectName("SmallButton")
        btn_reset.clicked.connect(self._reset_engine_overrides)
        quick_opts.addWidget(btn_reset)
        rg.addLayout(quick_opts, 3, 0, 1, 4)

        right_card.body.addLayout(rg)

        # Collapsible Advanced Engine & Logging section
        self.adv_section = CollapsibleSection("Advanced Engine && Logging", expanded=False)
        ag = QGridLayout()
        ag.setHorizontalSpacing(10)
        ag.setVerticalSpacing(8)
        ag.setColumnStretch(1, 1)
        ag.setColumnStretch(3, 1)

        self.cmb_reeval_order = QComboBox()
        self.cmb_reeval_order.addItems(REEVAL_OPTIONS)
        self.cmb_reeval_order.currentIndexChanged.connect(self._on_live_instant_changed)

        self.edt_breadth_bonus = QLineEdit()
        self.edt_breadth_bonus.setPlaceholderText("0")
        self.edt_breadth_bonus.textChanged.connect(self._on_live_text_changed)

        self.cmb_log_level = QComboBox()
        self.cmb_log_level.addItems(LOG_LEVEL_OPTIONS)
        self.cmb_log_level.currentIndexChanged.connect(self._on_live_instant_changed)

        self.chk_verbose = QCheckBox("Verbose console")
        self.chk_verbose.toggled.connect(self._on_live_instant_changed)

        self.chk_opening_fast_path = QCheckBox("Opening book fast path")
        self.chk_opening_fast_path.toggled.connect(self._on_live_instant_changed)

        self.cmb_prob_model = QComboBox()
        self.cmb_prob_model.addItems(["Default"] + discover_prob_models())
        self.cmb_prob_model.currentIndexChanged.connect(self._on_live_instant_changed)

        self.cmb_human_search_mode = QComboBox()
        self.cmb_human_search_mode.addItems(HUMAN_SEARCH_OPTIONS)
        self.cmb_human_search_mode.setToolTip(
            "Human tree-traversal mode: myopic_tree (tension-guided human quiescence, default), "
            "recalibrated, or legacy"
        )
        self.cmb_human_search_mode.currentIndexChanged.connect(self._on_live_instant_changed)

        ag.addWidget(_field_label("Re-eval Order"), 0, 0)
        ag.addWidget(self.cmb_reeval_order, 0, 1)
        ag.addWidget(_field_label("Breadth Bonus"), 0, 2)
        ag.addWidget(self.edt_breadth_bonus, 0, 3)

        ag.addWidget(_field_label("Move Model"), 1, 0)
        ag.addWidget(self.cmb_prob_model, 1, 1, 1, 3)

        ag.addWidget(_field_label("Search Mode"), 2, 0)
        ag.addWidget(self.cmb_human_search_mode, 2, 1, 1, 3)

        ag.addWidget(_field_label("Log Level"), 3, 0)
        ag.addWidget(self.cmb_log_level, 3, 1)
        ag.addWidget(self.chk_verbose, 3, 2, 1, 2)

        ag.addWidget(self.chk_opening_fast_path, 4, 0, 1, 4)

        self.adv_section.content_layout.addLayout(ag)
        right_card.body.addWidget(self.adv_section)

        self.lbl_live_status = QLabel("Edits apply live once the bot is running.")
        self.lbl_live_status.setObjectName("MutedLabel")
        right_card.body.addWidget(self.lbl_live_status)
        right_card.body.addStretch(1)

        top_row.addWidget(left_card, 1)
        top_row.addWidget(right_card, 1)
        page.addLayout(top_row)

        # ---- Arena Tournament Card (shown only in Arena Mode) ----
        self.arena_card = Card(
            "Arena Tournament",
            subtitle="Lichess public arena picker or Chess.com arena presets, auto-join, and berserk",
        )
        self._arena_site_mode: Optional[str] = None
        arg = QGridLayout()
        arg.setHorizontalSpacing(10)
        arg.setVerticalSpacing(8)
        arg.setColumnStretch(1, 1)

        arg.addWidget(_field_label("Available Arenas"), 0, 0)
        picker_row = QHBoxLayout()
        picker_row.setSpacing(6)
        self.cmb_arena_tournament = QComboBox()
        self.cmb_arena_tournament.currentTextChanged.connect(self._on_arena_tournament_selected)
        picker_row.addWidget(self.cmb_arena_tournament, 1)

        self.btn_fetch_arenas = QPushButton("Fetch Public Arenas")
        self.btn_fetch_arenas.setObjectName("SmallButton")
        self.btn_fetch_arenas.clicked.connect(self._fetch_public_arenas)
        picker_row.addWidget(self.btn_fetch_arenas)

        self.btn_open_arena_xephyr = QPushButton("Open in Xephyr")
        self.btn_open_arena_xephyr.setObjectName("SmallButton")
        self.btn_open_arena_xephyr.setEnabled(IS_LINUX)
        self.btn_open_arena_xephyr.clicked.connect(lambda: self._open_arena_in_xephyr())
        picker_row.addWidget(self.btn_open_arena_xephyr)
        arg.addLayout(picker_row, 0, 1)

        arg.addWidget(_field_label("Tournament URL"), 1, 0)
        url_row = QHBoxLayout()
        url_row.setSpacing(8)
        self.edt_arena_url = QLineEdit()
        self.edt_arena_url.setPlaceholderText("https://lichess.org/tournament/...")
        self.edt_arena_url.textChanged.connect(self._update_command_preview)
        url_row.addWidget(self.edt_arena_url, 1)

        self.lbl_arena_fetch_status = QLabel("Click Fetch or paste URL")
        self.lbl_arena_fetch_status.setObjectName("MutedLabel")
        url_row.addWidget(self.lbl_arena_fetch_status)
        arg.addLayout(url_row, 1, 1)

        # Join options
        join_row = QHBoxLayout()
        join_row.setSpacing(12)
        self.chk_arena_auto_join = QCheckBox("Auto-join tournament")
        self.chk_arena_auto_join.toggled.connect(self._update_command_preview)
        join_row.addWidget(self.chk_arena_auto_join)

        join_row.addWidget(_field_label("Join at (HH:MM)"))
        self.edt_arena_join_at = QLineEdit()
        self.edt_arena_join_at.setPlaceholderText("21:00")
        self.edt_arena_join_at.setFixedWidth(76)
        self.edt_arena_join_at.textChanged.connect(self._update_command_preview)
        join_row.addWidget(self.edt_arena_join_at)

        join_row.addWidget(_field_label("Max Games (0 = all)"))
        self.spn_arena_max_games = QSpinBox()
        self.spn_arena_max_games.setRange(0, 200)
        self.spn_arena_max_games.setFixedWidth(72)
        self.spn_arena_max_games.valueChanged.connect(self._update_command_preview)
        join_row.addWidget(self.spn_arena_max_games)
        join_row.addStretch(1)
        arg.addLayout(join_row, 2, 0, 1, 2)

        # Berserk strategy unified inside Arena card
        arg.addWidget(_field_label("Berserk"), 3, 0)
        berserk_row = QHBoxLayout()
        berserk_row.setSpacing(6)
        self.btn_berserk_off = QPushButton("Off")
        self.btn_berserk_off.setObjectName("SegmentButton")
        self.btn_berserk_off.setCheckable(True)
        self.btn_berserk_always = QPushButton("Always")
        self.btn_berserk_always.setObjectName("SegmentButton")
        self.btn_berserk_always.setCheckable(True)
        self.btn_berserk_rule = QPushButton("Rule-based")
        self.btn_berserk_rule.setObjectName("SegmentButton")
        self.btn_berserk_rule.setCheckable(True)

        self._berserk_group = QButtonGroup(self)
        self._berserk_group.setExclusive(True)
        self._berserk_group.addButton(self.btn_berserk_off, 0)
        self._berserk_group.addButton(self.btn_berserk_always, 1)
        self._berserk_group.addButton(self.btn_berserk_rule, 2)
        self._berserk_group.idClicked.connect(lambda _id: self._sync_berserk_inputs())

        berserk_row.addWidget(self.btn_berserk_off)
        berserk_row.addWidget(self.btn_berserk_always)
        berserk_row.addWidget(self.btn_berserk_rule)
        berserk_row.addSpacing(12)

        berserk_row.addWidget(_field_label("Rating edge >"))
        self.spn_rule_berserk_gap = QSpinBox()
        self.spn_rule_berserk_gap.setRange(0, 1000)
        self.spn_rule_berserk_gap.setSingleStep(10)
        self.spn_rule_berserk_gap.setFixedWidth(74)
        self.spn_rule_berserk_gap.valueChanged.connect(self._update_command_preview)
        berserk_row.addWidget(self.spn_rule_berserk_gap)

        berserk_row.addWidget(_field_label("Elo   •   Opp factor:"))
        self.spn_rule_berserk_opp_factor = QSpinBox()
        self.spn_rule_berserk_opp_factor.setRange(1, 100)
        self.spn_rule_berserk_opp_factor.setSuffix("%")
        self.spn_rule_berserk_opp_factor.setFixedWidth(72)
        self.spn_rule_berserk_opp_factor.valueChanged.connect(self._update_command_preview)
        berserk_row.addWidget(self.spn_rule_berserk_opp_factor)
        berserk_row.addStretch(1)
        arg.addLayout(berserk_row, 3, 1)

        self._arena_name_str = ""
        self.arena_card.body.addLayout(arg)
        page.addWidget(self.arena_card)
        page.addStretch(1)

        # ---- Pinned Bottom Action Bar (always visible even in Arena mode) ----
        wrapper = QWidget()
        wlay = QVBoxLayout(wrapper)
        wlay.setContentsMargins(0, 0, 0, 0)
        wlay.setSpacing(8)
        wlay.addWidget(scroll, 1)

        actions = QHBoxLayout()
        actions.setContentsMargins(4, 2, 4, 2)
        actions.setSpacing(10)
        self.btn_start_bot = QPushButton("▶  Start Bot")
        self.btn_start_bot.setObjectName("PrimaryButton")
        self.btn_start_bot.clicked.connect(self._start_play)
        actions.addWidget(self.btn_start_bot)

        self.btn_stop_bot = QPushButton("■  Stop Bot")
        self.btn_stop_bot.setObjectName("DangerButton")
        self.btn_stop_bot.setEnabled(False)
        self.btn_stop_bot.clicked.connect(self._stop_active_task)
        actions.addWidget(self.btn_stop_bot)
        actions.addStretch(1)

        wlay.addLayout(actions)
        return wrapper

    # ------------------------------------------------------------------
    # Tab 2: Xephyr
    # ------------------------------------------------------------------

    def _build_xephyr_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        scroll.setWidget(inner)

        page = QVBoxLayout(inner)
        page.setContentsMargins(4, 6, 4, 6)
        page.setSpacing(10)

        if not IS_LINUX:
            notice = QFrame()
            notice.setObjectName("TipBanner")
            nl = QHBoxLayout(notice)
            nl.setContentsMargins(12, 10, 12, 10)
            lbl = QLabel(
                "Xephyr nested X11 sessions are Linux-only. On Windows/macOS, run the bot directly against your desktop browser."
            )
            lbl.setObjectName("MutedLabel")
            lbl.setWordWrap(True)
            nl.addWidget(lbl)
            page.addWidget(notice)

        card = Card(
            "Nested X11 (Xephyr) Session",
            subtitle="Isolated virtual display so the bot can play in the background without taking over your mouse",
        )
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(9)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)

        self.edt_xephyr_display = QLineEdit()
        self.edt_xephyr_display.textChanged.connect(self._update_command_preview)

        self.cmb_xephyr_size = QComboBox()
        self.cmb_xephyr_size.setEditable(True)
        self.cmb_xephyr_size.addItems(RESOLUTION_OPTIONS)
        self.cmb_xephyr_size.currentTextChanged.connect(self._update_command_preview)

        self.cmb_xephyr_browser = QComboBox()
        self.cmb_xephyr_browser.addItems(BROWSER_OPTIONS)
        self.cmb_xephyr_browser.currentTextChanged.connect(self._update_command_preview)

        self.cmb_xephyr_glamor = QComboBox()
        self.cmb_xephyr_glamor.addItems(GLAMOR_OPTIONS)
        self.cmb_xephyr_glamor.currentTextChanged.connect(self._update_command_preview)

        g.addWidget(_field_label("Display"), 0, 0)
        g.addWidget(self.edt_xephyr_display, 0, 1)
        g.addWidget(_field_label("Resolution"), 0, 2)
        g.addWidget(self.cmb_xephyr_size, 0, 3)

        g.addWidget(_field_label("Browser"), 1, 0)
        g.addWidget(self.cmb_xephyr_browser, 1, 1)
        g.addWidget(_field_label("Glamor 2D Accel"), 1, 2)
        g.addWidget(self.cmb_xephyr_glamor, 1, 3)

        g.addWidget(_field_label("Initial URL"), 2, 0)
        url_row = QHBoxLayout()
        url_row.setSpacing(6)
        self.edt_xephyr_url = QLineEdit()
        self.edt_xephyr_url.textChanged.connect(self._update_command_preview)
        url_row.addWidget(self.edt_xephyr_url, 1)
        b_li = QPushButton("Lichess")
        b_li.setObjectName("SmallButton")
        b_li.clicked.connect(lambda: self.edt_xephyr_url.setText(SITE_URLS["lichess"]))
        url_row.addWidget(b_li)
        b_cc = QPushButton("Chess.com")
        b_cc.setObjectName("SmallButton")
        b_cc.clicked.connect(lambda: self.edt_xephyr_url.setText(SITE_URLS["chess_com"]))
        url_row.addWidget(b_cc)
        g.addLayout(url_row, 2, 1, 1, 3)

        g.addWidget(_field_label("Browser Profile Dir"), 3, 0)
        pdir_row = QHBoxLayout()
        pdir_row.setSpacing(6)
        self.edt_xephyr_profile_dir = QLineEdit()
        self.edt_xephyr_profile_dir.setPlaceholderText("Optional custom Chrome/Chromium profile directory")
        self.edt_xephyr_profile_dir.textChanged.connect(self._update_command_preview)
        pdir_row.addWidget(self.edt_xephyr_profile_dir, 1)
        b_browse = QPushButton("Browse...")
        b_browse.setObjectName("SmallButton")
        b_browse.clicked.connect(self._browse_xephyr_profile_dir)
        pdir_row.addWidget(b_browse)
        g.addLayout(pdir_row, 3, 1, 1, 3)

        self.chk_xephyr_mute = QCheckBox("Mute browser audio inside Xephyr")
        self.chk_xephyr_mute.toggled.connect(self._update_command_preview)
        g.addWidget(self.chk_xephyr_mute, 4, 0, 1, 4)

        card.body.addLayout(g)

        tip_box = QFrame()
        tip_box.setObjectName("TipBanner")
        tl = QVBoxLayout(tip_box)
        tl.setContentsMargins(10, 8, 10, 8)
        tip = QLabel(
            "Tip: On Wayland, 'auto' skips Xephyr -glamor (avoiding Mutter 1 Hz occlusion throttling) while Chrome "
            "still uses ANGLE Vulkan. Avoid minimizing Xephyr — covering it or moving it to another workspace works fine."
        )
        tip.setObjectName("MutedLabel")
        tip.setWordWrap(True)
        tl.addWidget(tip)
        card.body.addWidget(tip_box)

        page.addWidget(card)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.btn_xephyr_start = QPushButton("▶  Start Xephyr")
        self.btn_xephyr_start.setObjectName("PrimaryButton")
        self.btn_xephyr_start.setEnabled(IS_LINUX)
        self.btn_xephyr_start.clicked.connect(lambda: self._run_xephyr("start"))
        actions.addWidget(self.btn_xephyr_start)

        self.btn_xephyr_stop = QPushButton("■  Stop Xephyr")
        self.btn_xephyr_stop.setObjectName("DangerButton")
        self.btn_xephyr_stop.setEnabled(IS_LINUX)
        self.btn_xephyr_stop.clicked.connect(lambda: self._run_xephyr("stop"))
        actions.addWidget(self.btn_xephyr_stop)

        self.btn_xephyr_status = QPushButton("Check Status")
        self.btn_xephyr_status.setEnabled(IS_LINUX)
        self.btn_xephyr_status.clicked.connect(lambda: self._run_xephyr("status"))
        actions.addWidget(self.btn_xephyr_status)
        actions.addStretch(1)

        page.addLayout(actions)
        page.addStretch(1)
        return scroll

    # ------------------------------------------------------------------
    # Tab 3: Calibration & Debug
    # ------------------------------------------------------------------

    def _build_calib_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        scroll.setWidget(inner)

        page = QVBoxLayout(inner)
        page.setContentsMargins(4, 6, 4, 6)
        page.setSpacing(10)

        # Shared profile bar
        shared_card = QFrame()
        shared_card.setObjectName("Card")
        sb = QHBoxLayout(shared_card)
        sb.setContentsMargins(14, 10, 14, 10)
        sb.setSpacing(10)

        sb.addWidget(_field_label("Profile"))
        self.cmb_calib_profile = QComboBox()
        self.cmb_calib_profile.setEditable(True)
        self.cmb_calib_profile.setMinimumWidth(190)
        self.cmb_calib_profile.currentTextChanged.connect(self._update_command_preview)
        sb.addWidget(self.cmb_calib_profile)

        sb.addWidget(_field_label("Site"))
        self.cmb_calib_site = QComboBox()
        self.cmb_calib_site.addItems(["lichess", "chess_com"])
        self.cmb_calib_site.setFixedWidth(120)
        self.cmb_calib_site.currentTextChanged.connect(self._update_command_preview)
        sb.addWidget(self.cmb_calib_site)

        self.chk_use_xephyr_calib = QCheckBox("Run live tools in Xephyr")
        self.chk_use_xephyr_calib.toggled.connect(self._on_use_xephyr_calib_toggled)
        if not IS_LINUX:
            self.chk_use_xephyr_calib.setEnabled(False)
        sb.addWidget(self.chk_use_xephyr_calib)
        sb.addStretch(1)
        page.addWidget(shared_card)

        cols = QHBoxLayout()
        cols.setSpacing(10)

        # ---- Left: Live Auto-Calibrator ----
        live_card = Card(
            "Live Auto-Calibrator",
            subtitle="Records a live session or replays an .mkv to fit board & clock geometry",
        )
        lg = QGridLayout()
        lg.setHorizontalSpacing(10)
        lg.setVerticalSpacing(8)
        lg.setColumnStretch(1, 1)

        self.edt_calib_interval = QLineEdit()
        self.edt_calib_interval.setFixedWidth(90)
        self.edt_calib_interval.textChanged.connect(self._update_command_preview)
        lg.addWidget(_field_label("Poll Interval (s)"), 0, 0)
        lg.addWidget(self.edt_calib_interval, 0, 1, Qt.AlignmentFlag.AlignLeft)

        lg.addWidget(_field_label("Replay (.mkv / dir)"), 1, 0)
        rep_row = QHBoxLayout()
        rep_row.setSpacing(6)
        self.edt_calib_replay = QLineEdit()
        self.edt_calib_replay.setPlaceholderText("Optional recording to replay")
        self.edt_calib_replay.textChanged.connect(self._update_command_preview)
        rep_row.addWidget(self.edt_calib_replay, 1)
        b_rep = QPushButton("...")
        b_rep.setObjectName("SmallButton")
        b_rep.setFixedWidth(34)
        b_rep.clicked.connect(self._browse_replay)
        rep_row.addWidget(b_rep)
        lg.addLayout(rep_row, 1, 1)

        opts_row = QHBoxLayout()
        opts_row.setSpacing(12)
        self.chk_calib_fresh = QCheckBox("Fresh profile")
        self.chk_calib_fresh.toggled.connect(self._update_command_preview)
        self.chk_calib_no_record = QCheckBox("Skip recording")
        self.chk_calib_no_record.toggled.connect(self._update_command_preview)
        self.chk_calib_no_visualise = QCheckBox("No visualise")
        self.chk_calib_no_visualise.toggled.connect(self._update_command_preview)
        opts_row.addWidget(self.chk_calib_fresh)
        opts_row.addWidget(self.chk_calib_no_record)
        opts_row.addWidget(self.chk_calib_no_visualise)
        opts_row.addStretch(1)
        lg.addLayout(opts_row, 2, 0, 1, 2)

        live_card.body.addLayout(lg)

        live_btns = QHBoxLayout()
        live_btns.setSpacing(8)
        self.btn_start_live_calib = QPushButton("▶  Start Calibrator")
        self.btn_start_live_calib.setObjectName("PrimaryButton")
        self.btn_start_live_calib.clicked.connect(self._start_live_calibrator)
        live_btns.addWidget(self.btn_start_live_calib)

        self.btn_stop_live_calib = QPushButton("■  Finish && Fit")
        self.btn_stop_live_calib.setObjectName("DangerButton")
        self.btn_stop_live_calib.setEnabled(False)
        self.btn_stop_live_calib.clicked.connect(self._stop_active_task)
        live_btns.addWidget(self.btn_stop_live_calib)
        live_btns.addStretch(1)
        live_card.body.addLayout(live_btns)
        live_card.body.addStretch(1)

        # ---- Right column: Offline Fitter & Debug ----
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        off_card = Card("Offline Fitter & Readback")
        og = QGridLayout()
        og.setHorizontalSpacing(10)
        og.setVerticalSpacing(8)
        og.setColumnStretch(1, 1)

        og.addWidget(_field_label("Screenshots Dir"), 0, 0)
        dir_row = QHBoxLayout()
        dir_row.setSpacing(6)
        self.edt_offline_dir = QLineEdit()
        self.edt_offline_dir.textChanged.connect(self._update_command_preview)
        dir_row.addWidget(self.edt_offline_dir, 1)
        b_dir = QPushButton("...")
        b_dir.setObjectName("SmallButton")
        b_dir.setFixedWidth(34)
        b_dir.clicked.connect(self._browse_offline_dir)
        dir_row.addWidget(b_dir)
        og.addLayout(dir_row, 0, 1)

        off_opts = QHBoxLayout()
        off_opts.setSpacing(12)
        self.chk_offline_extract = QCheckBox("Extract all templates")
        self.chk_offline_extract.toggled.connect(self._update_command_preview)
        self.chk_offline_vis = QCheckBox("Visualise fit")
        self.chk_offline_vis.toggled.connect(self._update_command_preview)
        off_opts.addWidget(self.chk_offline_extract)
        off_opts.addWidget(self.chk_offline_vis)
        off_opts.addStretch(1)
        og.addLayout(off_opts, 1, 0, 1, 2)
        off_card.body.addLayout(og)

        off_btns = QHBoxLayout()
        off_btns.setSpacing(8)
        self.btn_offline_fit = QPushButton("Run Offline Fitter")
        self.btn_offline_fit.clicked.connect(self._start_offline_fitter)
        off_btns.addWidget(self.btn_offline_fit)

        self.btn_readback = QPushButton("Run Readback Test")
        self.btn_readback.clicked.connect(self._start_readback_test)
        off_btns.addWidget(self.btn_readback)
        off_btns.addStretch(1)
        off_card.body.addLayout(off_btns)

        dbg_card = Card("Debug / Dry-Run", subtitle="Inspect board & clock detection without making moves")
        dbg_row = QHBoxLayout()
        dbg_row.setSpacing(10)
        dbg_row.addWidget(_field_label("Interval (s)"))
        self.edt_debug_interval = QLineEdit()
        self.edt_debug_interval.setFixedWidth(64)
        self.edt_debug_interval.textChanged.connect(self._update_command_preview)
        dbg_row.addWidget(self.edt_debug_interval)

        self.chk_debug_offline = QCheckBox("Offline mode")
        self.chk_debug_offline.toggled.connect(self._update_command_preview)
        dbg_row.addWidget(self.chk_debug_offline)
        dbg_row.addStretch(1)

        self.btn_debug = QPushButton("▶  Run Debug")
        self.btn_debug.setObjectName("AccentButton")
        self.btn_debug.clicked.connect(self._start_debug)
        dbg_row.addWidget(self.btn_debug)
        dbg_card.body.addLayout(dbg_row)

        right_col.addWidget(off_card)
        right_col.addWidget(dbg_card)
        right_col.addStretch(1)

        cols.addWidget(live_card, 1)
        cols.addLayout(right_col, 1)
        page.addLayout(cols)
        page.addStretch(1)
        return scroll

    # ------------------------------------------------------------------
    # Command preview & Console
    # ------------------------------------------------------------------

    def _build_command_preview(self) -> QWidget:
        self.cmd_bar = QWidget()
        lay = QHBoxLayout(self.cmd_bar)
        lay.setContentsMargins(2, 2, 2, 0)
        lay.setSpacing(6)

        lbl = QLabel("CLI")
        lbl.setObjectName("MutedLabel")
        lay.addWidget(lbl)

        self.edt_preview = QLineEdit()
        self.edt_preview.setObjectName("CmdPreview")
        self.edt_preview.setReadOnly(True)
        lay.addWidget(self.edt_preview, 1)

        btn_copy = QPushButton("Copy")
        btn_copy.setObjectName("SmallButton")
        btn_copy.clicked.connect(self._copy_preview)
        lay.addWidget(btn_copy)

        return self.cmd_bar

    def _build_console(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(4)

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(2, 0, 2, 0)
        toolbar.setSpacing(8)

        self.btn_toggle_console = QPushButton("▾  Live Output Console")
        self.btn_toggle_console.setObjectName("GhostButton")
        self.btn_toggle_console.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_console.clicked.connect(self._toggle_console_user)
        toolbar.addWidget(self.btn_toggle_console)

        toolbar.addStretch(1)

        self.chk_autoscroll = QCheckBox("Auto-scroll")
        self.chk_autoscroll.setChecked(True)
        toolbar.addWidget(self.chk_autoscroll)

        btn_clear = QPushButton("Clear")
        btn_clear.setObjectName("SmallButton")
        btn_clear.clicked.connect(self._clear_log)
        toolbar.addWidget(btn_clear)

        btn_copy = QPushButton("Copy Log")
        btn_copy.setObjectName("SmallButton")
        btn_copy.clicked.connect(self._copy_log)
        toolbar.addWidget(btn_copy)

        btn_logs = QPushButton("Open Logs")
        btn_logs.setObjectName("SmallButton")
        btn_logs.clicked.connect(self._open_logs_dir)
        toolbar.addWidget(btn_logs)

        lay.addLayout(toolbar)

        self.txt_console = QPlainTextEdit()
        self.txt_console.setObjectName("ConsoleView")
        self.txt_console.setReadOnly(True)
        self.txt_console.setMaximumBlockCount(5000)
        lay.addWidget(self.txt_console, 1)

        self._console_formats: Dict[str, QTextCharFormat] = {}
        for tag, color_hex in (
            ("stdout", COLORS["fg"]),
            ("system", "#60a5fa"),
            ("error", "#f87171"),
            ("exit_ok", "#4ade80"),
        ):
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color_hex))
            self._console_formats[tag] = fmt

        return box

    def _toggle_console_user(self) -> None:
        self._console_user_pref = not self._console_expanded
        self._set_console_expanded(self._console_user_pref)

    def _set_console_expanded(self, expanded: bool) -> None:
        if expanded == self._console_expanded:
            return
        self._console_expanded = expanded
        if expanded:
            self.btn_toggle_console.setText("▾  Live Output Console")
            self.txt_console.setVisible(True)
            self.console_container.setMaximumHeight(16777215)
            self.splitter.setSizes(self._console_saved_sizes)
        else:
            sizes = self.splitter.sizes()
            if len(sizes) == 2 and sizes[1] > 60:
                self._console_saved_sizes = sizes
            self.btn_toggle_console.setText("▸  Live Output Console")
            self.txt_console.setVisible(False)
            self.console_container.setMaximumHeight(34)

    # ------------------------------------------------------------------
    # Config load / collect
    # ------------------------------------------------------------------

    def _load_config_into_widgets(self) -> None:
        c = self.cfg
        # Xephyr
        self.edt_xephyr_display.setText(c.xephyr_display)
        self.cmb_xephyr_size.setCurrentText(c.xephyr_size)
        self._set_combo_text(self.cmb_xephyr_browser, c.xephyr_browser)
        self.edt_xephyr_url.setText(c.xephyr_url)
        self.edt_xephyr_profile_dir.setText(c.xephyr_profile_dir)
        self._set_combo_text(self.cmb_xephyr_glamor, c.xephyr_glamor)
        self.chk_xephyr_mute.setChecked(c.xephyr_mute_audio)

        # Play
        self.chk_use_xephyr.setChecked(c.use_xephyr and IS_LINUX)
        self.chk_use_xephyr_calib.setChecked(c.use_xephyr and IS_LINUX)
        self.spn_time.setValue(max(10, min(3600, int(c.time_seconds))))
        self.spn_increment.setValue(max(0, min(60, int(c.increment_seconds))))
        self.spn_games.setValue(max(1, min(500, int(c.games))))

        if c.arena:
            self.btn_mode_arena.setChecked(True)
        else:
            self.btn_mode_casual.setChecked(True)

        if c.berserk:
            self.btn_berserk_always.setChecked(True)
        elif c.rule_berserk:
            self.btn_berserk_rule.setChecked(True)
        else:
            self.btn_berserk_off.setChecked(True)

        self.spn_rule_berserk_gap.setValue(self._safe_int(c.rule_berserk_rating_gap, 200))
        self.spn_rule_berserk_opp_factor.setValue(self._safe_int(c.rule_berserk_opp_factor, 80))

        self.chk_arena_auto_join.setChecked(c.arena_auto_join)
        self.edt_arena_join_at.setText(c.arena_join_at)
        self.spn_arena_max_games.setValue(max(0, min(200, int(c.arena_max_games))))
        self.edt_arena_url.setText(c.arena_tournament_url)
        self._arena_name_str = c.arena_tournament_name
        self.chk_auto_start.setChecked(c.auto_start)
        try:
            rematch_pct = int(round(float(c.rematch_probability) * 100))
        except (TypeError, ValueError):
            rematch_pct = 50
        self.spn_rematch_probability.setValue(max(0, min(100, rematch_pct)))

        # Engine & Pacing
        self.edt_difficulty.setText(c.difficulty)
        self.edt_quickness.setText(c.quickness)
        self.edt_mouse_quickness.setText(c.mouse_quickness)
        self._set_combo_text(self.cmb_target_rating, c.target_rating or "Default")
        self.chk_opening_fast_path.setChecked(c.opening_book_fast_path)
        self._set_combo_text(self.cmb_reeval_order, c.reeval_order or "Default")
        self._set_combo_text(self.cmb_prob_model, c.prob_model or "Default")
        self._set_combo_text(self.cmb_human_search_mode, c.human_search_mode or "Default")
        self.edt_breadth_bonus.setText(c.midgame_breadth_bonus)
        self._set_combo_text(self.cmb_log_level, c.log_level or "PERF")
        self.chk_verbose.setChecked(c.verbose)
        self.chk_sounds.setChecked(c.sounds_enabled)

        # Calibration & Debug
        self.cmb_calib_profile.setCurrentText(c.calib_profile)
        self._set_combo_text(self.cmb_calib_site, c.calib_site)
        self.edt_calib_interval.setText(c.calib_interval)
        self.chk_calib_fresh.setChecked(c.calib_fresh)
        self.chk_calib_no_record.setChecked(c.calib_no_record)
        self.chk_calib_no_visualise.setChecked(c.calib_no_visualise)
        self.edt_calib_replay.setText(c.calib_replay_path)

        self.edt_offline_dir.setText(c.offline_dir)
        self.chk_offline_extract.setChecked(c.offline_extract_all)
        self.chk_offline_vis.setChecked(c.offline_visualise)

        self.edt_debug_interval.setText(c.debug_interval)
        self.chk_debug_offline.setChecked(c.debug_offline)

    @staticmethod
    def _set_combo_text(combo: QComboBox, value: str) -> None:
        idx = combo.findText(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    @staticmethod
    def _safe_int(raw: str, default: int) -> int:
        try:
            return int(str(raw).strip())
        except ValueError:
            return default

    def _collect_config(self) -> LauncherConfig:
        rating = self.cmb_target_rating.currentText().strip()
        reeval = self.cmb_reeval_order.currentText().strip()
        prob_model = self.cmb_prob_model.currentText().strip()
        human_search = self.cmb_human_search_mode.currentText().strip()
        play_prof = self.cmb_play_profile.currentText().strip()
        if play_prof.startswith("<"):
            play_prof = ""

        is_arena = self.btn_mode_arena.isChecked()
        return LauncherConfig(
            xephyr_display=self.edt_xephyr_display.text().strip() or ":2",
            xephyr_size=self.cmb_xephyr_size.currentText().strip() or "1920x1080",
            xephyr_browser=self.cmb_xephyr_browser.currentText().strip() or "auto",
            xephyr_url=self.edt_xephyr_url.text().strip() or "https://lichess.org",
            xephyr_profile_dir=self.edt_xephyr_profile_dir.text().strip(),
            xephyr_glamor=self.cmb_xephyr_glamor.currentText().strip() or "auto",
            xephyr_mute_audio=self.chk_xephyr_mute.isChecked(),
            use_xephyr=self.chk_use_xephyr.isChecked() and IS_LINUX,
            calibration_profile=play_prof,
            time_seconds=self.spn_time.value(),
            increment_seconds=self.spn_increment.value(),
            games=self.spn_games.value(),
            arena=is_arena,
            berserk=is_arena and self.btn_berserk_always.isChecked(),
            rule_berserk=is_arena and self.btn_berserk_rule.isChecked(),
            rule_berserk_rating_gap=str(self.spn_rule_berserk_gap.value()),
            rule_berserk_opp_factor=str(self.spn_rule_berserk_opp_factor.value()),
            arena_auto_join=self.chk_arena_auto_join.isChecked(),
            arena_join_at=self.edt_arena_join_at.text().strip(),
            arena_max_games=self.spn_arena_max_games.value(),
            arena_tournament_url=self.edt_arena_url.text().strip(),
            arena_tournament_name=self._arena_name_str.strip(),
            auto_start=self.chk_auto_start.isChecked(),
            rematch_probability=self.spn_rematch_probability.value() / 100.0,
            difficulty=self.edt_difficulty.text().strip(),
            quickness=self.edt_quickness.text().strip(),
            mouse_quickness=self.edt_mouse_quickness.text().strip(),
            target_rating="" if rating == "Default" else rating,
            opening_book_fast_path=self.chk_opening_fast_path.isChecked(),
            reeval_order="" if reeval == "Default" else reeval,
            prob_model="" if prob_model == "Default" else prob_model,
            human_search_mode="" if human_search == "Default" else human_search,
            midgame_breadth_bonus=self.edt_breadth_bonus.text().strip(),
            log_level=self.cmb_log_level.currentText().strip() or "PERF",
            verbose=self.chk_verbose.isChecked(),
            sounds_enabled=self.chk_sounds.isChecked(),
            calib_profile=self.cmb_calib_profile.currentText().strip(),
            calib_site=self.cmb_calib_site.currentText().strip() or "lichess",
            calib_interval=self.edt_calib_interval.text().strip() or "0.4",
            calib_fresh=self.chk_calib_fresh.isChecked(),
            calib_no_record=self.chk_calib_no_record.isChecked(),
            calib_no_visualise=self.chk_calib_no_visualise.isChecked(),
            calib_replay_path=self.edt_calib_replay.text().strip(),
            offline_dir=self.edt_offline_dir.text().strip(),
            offline_extract_all=self.chk_offline_extract.isChecked(),
            offline_visualise=self.chk_offline_vis.isChecked(),
            debug_interval=self.edt_debug_interval.text().strip() or "2.0",
            debug_offline=self.chk_debug_offline.isChecked(),
        )

    # ------------------------------------------------------------------
    # State sync & UI helpers
    # ------------------------------------------------------------------

    def _on_use_xephyr_toggled(self, checked: bool) -> None:
        if self.chk_use_xephyr_calib.isChecked() != checked:
            self.chk_use_xephyr_calib.blockSignals(True)
            self.chk_use_xephyr_calib.setChecked(checked)
            self.chk_use_xephyr_calib.blockSignals(False)
        self._update_command_preview()

    def _on_use_xephyr_calib_toggled(self, checked: bool) -> None:
        if self.chk_use_xephyr.isChecked() != checked:
            self.chk_use_xephyr.blockSignals(True)
            self.chk_use_xephyr.setChecked(checked)
            self.chk_use_xephyr.blockSignals(False)
        self._update_command_preview()

    def _refresh_profiles(self, initial: bool = False) -> None:
        self.profiles = discover_profiles()
        self.profile_map = {p.name: p for p in self.profiles}
        names = [p.name for p in self.profiles]
        play_values = names + ["<none (default 1080p)>"]

        cur_play = self.cfg.calibration_profile if initial else self.cmb_play_profile.currentText().strip()
        cur_calib = self.cfg.calib_profile if initial else self.cmb_calib_profile.currentText().strip()

        self.cmb_play_profile.blockSignals(True)
        self.cmb_play_profile.clear()
        self.cmb_play_profile.addItems(play_values)
        if cur_play and cur_play in names:
            self.cmb_play_profile.setCurrentText(cur_play)
        elif names:
            self.cmb_play_profile.setCurrentIndex(0)
        else:
            self.cmb_play_profile.setCurrentIndex(0)
        self.cmb_play_profile.blockSignals(False)

        self.cmb_calib_profile.blockSignals(True)
        self.cmb_calib_profile.clear()
        self.cmb_calib_profile.addItems(names)
        if cur_calib:
            self.cmb_calib_profile.setCurrentText(cur_calib)
        elif names:
            self.cmb_calib_profile.setCurrentIndex(0)
        self.cmb_calib_profile.blockSignals(False)

        self._update_profile_meta()

    def _on_play_profile_selected(self, name: str) -> None:
        self._update_profile_meta()
        name = name.strip()
        if not self._loading_ui and name in self.profile_map:
            info = self.profile_map[name]
            self.cmb_calib_profile.setCurrentText(info.name)
            self._set_combo_text(self.cmb_calib_site, info.site)
            if info.site in SITE_URLS:
                self.edt_xephyr_url.setText(SITE_URLS[info.site])
        self._update_command_preview()

    def _current_play_site(self) -> str:
        name = self.cmb_play_profile.currentText().strip()
        info = self.profile_map.get(name)
        return info.site if info is not None else "lichess"

    def _update_profile_meta(self) -> None:
        name = self.cmb_play_profile.currentText().strip()
        info = self.profile_map.get(name)
        if info is None:
            self.lbl_profile_meta.setText("Fallback hardcoded 1080p coordinates")
            self.lbl_header_subtitle.setText("Control Center  •  Default 1080p")
        else:
            ts = info.timestamp[:16].replace("T", " ") if info.timestamp else "unknown"
            self.lbl_profile_meta.setText(
                f"Site: {info.site}  •  Board: {info.board_size}px  •  Fitted: {ts}"
            )
            self.lbl_header_subtitle.setText(f"Profile: {info.name}  •  {info.site}")
        self._sync_arena_site_ui()

    def _apply_tc_preset(self, secs: int, inc: int) -> None:
        self.spn_time.setValue(secs)
        self.spn_increment.setValue(inc)
        self._update_command_preview()

    def _sync_arena_state(self) -> None:
        is_arena = self.btn_mode_arena.isChecked()
        self.arena_card.setVisible(is_arena)
        self.chk_auto_start.setVisible(not is_arena)
        self.lbl_rematch_probability.setVisible(not is_arena)
        self.spn_rematch_probability.setVisible(not is_arena)
        self._sync_arena_site_ui()
        self._sync_berserk_inputs()
        self._update_command_preview()

    def _sync_arena_site_ui(self) -> None:
        if not hasattr(self, "arena_card"):
            return
        site = self._current_play_site()
        is_chess_com = site == "chess_com"
        self.btn_fetch_arenas.setVisible(not is_chess_com)
        self.btn_berserk_always.setEnabled(not is_chess_com)
        self.btn_berserk_rule.setEnabled(not is_chess_com)
        if is_chess_com and not self.btn_berserk_off.isChecked():
            self.btn_berserk_off.setChecked(True)

        if self._arena_site_mode == site:
            return
        self._arena_site_mode = site

        if is_chess_com:
            self.edt_arena_url.setPlaceholderText(
                "Optional: https://www.chess.com/play/arena/... (or leave blank to join preset)"
            )
            if "lichess.org" in self.edt_arena_url.text():
                self.edt_arena_url.clear()
            preset_labels = [p[0] for p in _CHESS_COM_ARENA_PRESETS]
            self.cmb_arena_tournament.blockSignals(True)
            self.cmb_arena_tournament.clear()
            self.cmb_arena_tournament.addItems(preset_labels)
            if self._arena_name_str in preset_labels:
                self.cmb_arena_tournament.setCurrentText(self._arena_name_str)
            else:
                self.cmb_arena_tournament.setCurrentIndex(0)
                if not self._loading_ui:
                    self._arena_name_str = preset_labels[0]
            self.cmb_arena_tournament.blockSignals(False)
            self.lbl_arena_fetch_status.setText("Pick a Chess.com arena preset or paste URL")
        else:
            self.edt_arena_url.setPlaceholderText("https://lichess.org/tournament/...")
            if "chess.com" in self.edt_arena_url.text():
                self.edt_arena_url.clear()
            self.cmb_arena_tournament.blockSignals(True)
            self.cmb_arena_tournament.clear()
            if self._arena_label_map:
                self.cmb_arena_tournament.addItems(list(self._arena_label_map.keys()))
            self.cmb_arena_tournament.blockSignals(False)
            self.lbl_arena_fetch_status.setText("Click Fetch or paste URL")

    def _sync_berserk_inputs(self) -> None:
        is_chess_com = self._current_play_site() == "chess_com"
        rule_on = (
            not is_chess_com
            and self.btn_mode_arena.isChecked()
            and self.btn_berserk_rule.isChecked()
        )
        self.spn_rule_berserk_gap.setEnabled(rule_on)
        self.spn_rule_berserk_opp_factor.setEnabled(rule_on)
        self._update_command_preview()

    def _reset_engine_overrides(self) -> None:
        self.edt_difficulty.clear()
        self.edt_quickness.clear()
        self.edt_mouse_quickness.clear()
        self.cmb_target_rating.setCurrentText("Default")
        self.cmb_reeval_order.setCurrentText("Default")
        self.cmb_prob_model.setCurrentText("Default")
        self.cmb_human_search_mode.setCurrentText("Default")
        self.edt_breadth_bonus.clear()
        self.chk_opening_fast_path.setChecked(False)
        self._update_command_preview()

    # ------------------------------------------------------------------
    # Live parameter sync
    # ------------------------------------------------------------------

    def _on_live_instant_changed(self, *_args) -> None:
        if self._loading_ui:
            return
        self._update_command_preview()
        self._schedule_live_param_push(delay_ms=0)

    def _on_live_text_changed(self, *_args) -> None:
        if self._loading_ui:
            return
        self._update_command_preview()
        self._schedule_live_param_push(delay_ms=250)

    def _schedule_live_param_push(self, delay_ms: int = 250) -> None:
        if not (self.proc.is_running and self.proc.task_name == "Play (main.py)"):
            return
        self._live_push_timer.stop()
        if delay_ms <= 0:
            self._push_live_params()
        else:
            self._live_push_timer.start(delay_ms)

    def _build_live_params_payload(self) -> Dict[str, Any]:
        def _opt_int(raw: str, name: str, positive: bool = False) -> Optional[int]:
            s = raw.strip()
            if not s:
                return None
            val = int(s)
            if positive and val <= 0:
                raise ValueError(f"{name} must be > 0")
            return val

        def _opt_float(raw: str, name: str, positive: bool = False) -> Optional[float]:
            s = raw.strip()
            if not s:
                return None
            val = float(s)
            if positive and val <= 0:
                raise ValueError(f"{name} must be > 0")
            return val

        rating_raw = self.cmb_target_rating.currentText().strip()
        target_rating = None if (not rating_raw or rating_raw == "Default") else int(rating_raw)
        reeval_raw = self.cmb_reeval_order.currentText().strip()
        prob_raw = self.cmb_prob_model.currentText().strip()
        search_raw = self.cmb_human_search_mode.currentText().strip()
        return {
            "difficulty": _opt_int(self.edt_difficulty.text(), "Difficulty", positive=True),
            "prob_model": None if (not prob_raw or prob_raw == "Default") else prob_raw,
            "human_search_mode": None if (not search_raw or search_raw == "Default") else search_raw,
            "quickness": _opt_float(self.edt_quickness.text(), "Quickness", positive=True),
            "mouse_quickness": _opt_float(self.edt_mouse_quickness.text(), "Mouse speed", positive=True),
            "target_rating": target_rating,
            "reeval_order": None if (not reeval_raw or reeval_raw == "Default") else reeval_raw,
            "midgame_breadth_bonus": _opt_int(self.edt_breadth_bonus.text(), "Breadth bonus"),
            "opening_book_fast_path": bool(self.chk_opening_fast_path.isChecked()),
            "log_level": self.cmb_log_level.currentText().strip() or None,
            "verbose": bool(self.chk_verbose.isChecked()),
            "sounds_enabled": bool(self.chk_sounds.isChecked()),
        }

    def _push_live_params(self) -> None:
        if not (self.proc.is_running and self.proc.task_name == "Play (main.py)"):
            return
        try:
            payload = self._build_live_params_payload()
        except ValueError as exc:
            self.lbl_live_status.setText(f"⚠ Live sync paused ({exc})")
            self.lbl_live_status.setStyleSheet(f"color: {COLORS['amber']}; font-size: 11px;")
            return
        line = json.dumps({"type": "update_params", "params": payload})
        if self.proc.send_line(line):
            self.lbl_live_status.setText("● Live sync active — changes sent to running engine")
            self.lbl_live_status.setStyleSheet(f"color: {COLORS['green']}; font-size: 11px;")

    # ------------------------------------------------------------------
    # Arena picker
    # ------------------------------------------------------------------

    def _fetch_public_arenas(self) -> None:
        self.btn_fetch_arenas.setEnabled(False)
        self.lbl_arena_fetch_status.setText("Fetching public Lichess arenas...")

        def _worker() -> None:
            try:
                tournaments = fetch_public_tournaments()
                self._arenas_fetched_sig.emit(tournaments, None)
            except Exception as exc:
                self._arenas_fetched_sig.emit([], str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_arenas_fetched(self, tournaments: List[LichessTournament], error: Optional[str]) -> None:
        self.btn_fetch_arenas.setEnabled(True)
        if error:
            self.lbl_arena_fetch_status.setText(f"Fetch failed: {error[:55]}")
            self._append_log("error", f"[Arena] Failed to fetch public tournaments: {error}\n")
            return

        self._arena_tournaments = tournaments
        self._arena_label_map = {}
        labels = []
        for t in tournaments:
            lbl = t.format_label()
            self._arena_label_map[lbl] = t
            labels.append(lbl)

        self.cmb_arena_tournament.blockSignals(True)
        self.cmb_arena_tournament.clear()
        self.cmb_arena_tournament.addItems(labels)
        self.cmb_arena_tournament.blockSignals(False)

        if labels:
            self.cmb_arena_tournament.setCurrentIndex(0)
            self._on_arena_tournament_selected(labels[0])
            self.lbl_arena_fetch_status.setText(f"Found {len(labels)} standard arenas")
        else:
            self.lbl_arena_fetch_status.setText("No upcoming/live standard arenas found")

    def _on_arena_tournament_selected(self, lbl: str) -> None:
        if self._current_play_site() == "chess_com":
            preset = _CHESS_COM_ARENA_PRESET_MAP.get(lbl)
            if preset is None:
                return
            name, secs, inc = preset
            self._arena_name_str = name
            if not self._loading_ui:
                if "lichess.org" in self.edt_arena_url.text():
                    self.edt_arena_url.clear()
                self.spn_time.setValue(secs)
                self.spn_increment.setValue(inc)
                self.chk_arena_auto_join.setChecked(True)
                self._update_command_preview()
            return

        t = self._arena_label_map.get(lbl)
        if t is None:
            return
        self.edt_arena_url.setText(t.url)
        self._arena_name_str = t.full_name
        self.edt_xephyr_url.setText(t.url)
        self.spn_time.setValue(max(10, min(3600, int(t.clock_limit))))
        self.spn_increment.setValue(max(0, min(60, int(t.clock_increment))))
        self.chk_arena_auto_join.setChecked(True)
        self.edt_arena_join_at.setText(t.start_local_hhmm if t.status == "created" else "")
        self._update_command_preview()

    def _open_arena_in_xephyr(self) -> None:
        default_url = (
            "https://www.chess.com/play/online/tournaments"
            if self._current_play_site() == "chess_com"
            else "https://lichess.org/tournament"
        )
        url = self.edt_arena_url.text().strip() or default_url
        cfg = self._collect_config()
        cfg.save()
        cmd = build_xephyr_cmd("open-url", cfg, url_override=url)
        self._append_log("system", f"\n=== Opening Arena in Xephyr ===\n$ {format_command(cmd)}\n")
        run_oneshot_command(
            cmd=cmd,
            task_name="xephyr open-url",
            event_queue=self.event_queue,
            on_done=self._xephyr_oneshot_done_sig.emit,
        )

    # ------------------------------------------------------------------
    # Tabs & command preview
    # ------------------------------------------------------------------

    def _get_chrome_profile_dirs(self) -> List[str]:
        pdir = self.edt_xephyr_profile_dir.text().strip()
        return [pdir] if pdir else []

    def _reconcile_account(self) -> str:
        return os.environ.get("HCP_ACCOUNT", "").strip()

    def _open_reconcile_for_game(self, rec) -> None:
        """Jump to the Reconcile tab showing one game's result (from History)."""
        self.tab_reconcile.show_results([rec], status=f"Reconciled {rec.url or rec.game_id}")
        self.tabs.setCurrentWidget(self.tab_reconcile)

    def _on_tab_changed(self, idx: int) -> None:
        is_history = idx == 3
        is_reconcile = idx == 4
        self.cmd_bar.setVisible(not (is_history or is_reconcile))
        if is_history:
            self.tab_history.refresh()
        if is_reconcile:
            self.tab_reconcile._reload_sessions()
        if is_history or is_reconcile:
            self._set_console_expanded(False)
        else:
            self._set_console_expanded(self._console_user_pref)
        self._update_command_preview()

    def _update_command_preview(self, *_args) -> None:
        if self._loading_ui:
            return
        try:
            cfg = self._collect_config()
            idx = self.tabs.currentIndex()
            if idx == 0:
                cmd, env = build_play_cmd(self.python_exe, cfg)
                self.edt_preview.setText(format_command(cmd, env))
            elif idx == 1:
                cmd = build_xephyr_cmd("start", cfg)
                self.edt_preview.setText(format_command(cmd))
            elif idx == 2:
                cmd, env = build_live_calibrator_cmd(self.python_exe, cfg)
                self.edt_preview.setText(format_command(cmd, env))
            else:
                self.edt_preview.setText("")
        except ValueError as exc:
            self.edt_preview.setText(f"Invalid option: {exc}")
        self.edt_preview.setCursorPosition(0)

    # ------------------------------------------------------------------
    # Actions: Xephyr, Managed Tasks & Companion Tools
    # ------------------------------------------------------------------

    def _launch_model_explorer(self) -> None:
        cmd = [self.python_exe, str(REPO_ROOT / "model_gui" / "app.py")]
        try:
            subprocess.Popen(cmd, cwd=str(REPO_ROOT))
            self._append_log("system", f"$ {format_command(cmd)}\n")
        except Exception as exc:
            QMessageBox.critical(self, "Launch Failed", f"Could not launch Model Explorer:\n{exc}")

    def _launch_cheat_detection(self) -> None:
        cmd = [self.python_exe, "-m", "cheat_detection.gui"]
        try:
            subprocess.Popen(cmd, cwd=str(REPO_ROOT))
            self._append_log("system", f"$ {format_command(cmd)}\n")
        except Exception as exc:
            QMessageBox.critical(self, "Launch Failed", f"Could not launch Cheat Detection GUI:\n{exc}")

    def _toggle_xephyr(self) -> None:
        self._run_xephyr("stop" if self._xephyr_running else "start")

    def _run_xephyr(self, action: str) -> None:
        cfg = self._collect_config()
        cfg.save()
        cmd = build_xephyr_cmd(action, cfg)
        self._append_log("system", f"$ {format_command(cmd)}\n")
        run_oneshot_command(
            cmd=cmd,
            task_name=f"xephyr {action}",
            event_queue=self.event_queue,
            on_done=self._xephyr_oneshot_done_sig.emit,
        )

    def _launch_managed_task(
        self,
        task_name: str,
        cmd: List[str],
        env: Dict[str, str],
        warn_xephyr: bool = False,
        stdin_pipe: bool = False,
    ) -> None:
        if self.proc.is_running:
            QMessageBox.warning(
                self,
                "Task Already Running",
                f"Stop '{self.proc.task_name}' before starting '{task_name}'.",
            )
            return
        if warn_xephyr and IS_LINUX and self.chk_use_xephyr.isChecked():
            disp = normalize_display(self.edt_xephyr_display.text())
            if not is_xephyr_running(disp):
                reply = QMessageBox.question(
                    self,
                    "Xephyr Not Running",
                    f"Xephyr on DISPLAY={disp} does not appear to be running.\n\n"
                    "Start the task anyway? (You can click 'Start Xephyr' in the top bar first.)",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return

        self._collect_config().save()
        self._set_console_expanded(True)
        self._console_user_pref = True
        self._append_log("system", f"\n=== Starting {task_name} ===\n$ {format_command(cmd, env)}\n")
        try:
            self.proc.start(cmd=cmd, task_name=task_name, env_overrides=env, stdin_pipe=stdin_pipe)
        except Exception as exc:
            self._append_log("error", f"[GUI] Could not start {task_name}: {exc}\n")
            QMessageBox.critical(self, "Launch Failed", str(exc))
            return
        self._set_running_ui(True, task_name)

    def _start_play(self) -> None:
        try:
            cfg = self._collect_config()
            cmd, env = build_play_cmd(self.python_exe, cfg)
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Configuration", str(exc))
            return
        env = dict(env)
        env["HCP_LIVE_CONTROL"] = "1"
        self._launch_managed_task("Play (main.py)", cmd, env, warn_xephyr=True, stdin_pipe=True)

    def _start_live_calibrator(self) -> None:
        try:
            cfg = self._collect_config()
            cmd, env = build_live_calibrator_cmd(self.python_exe, cfg)
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Configuration", str(exc))
            return
        warn_xephyr = not bool(cfg.calib_replay_path)
        self._launch_managed_task("Live Calibrator", cmd, env, warn_xephyr=warn_xephyr)

    def _start_offline_fitter(self) -> None:
        try:
            cfg = self._collect_config()
            cmd, env = build_offline_fitter_cmd(self.python_exe, cfg)
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Configuration", str(exc))
            return
        self._launch_managed_task("Offline Fitter", cmd, env, warn_xephyr=False)

    def _start_readback_test(self) -> None:
        try:
            cfg = self._collect_config()
            cmd, env = build_readback_test_cmd(self.python_exe, cfg)
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Configuration", str(exc))
            return
        self._launch_managed_task("Readback Test", cmd, env, warn_xephyr=False)

    def _start_debug(self) -> None:
        try:
            cfg = self._collect_config()
            cmd, env = build_debug_cmd(self.python_exe, cfg)
        except ValueError as exc:
            QMessageBox.critical(self, "Invalid Configuration", str(exc))
            return
        self._launch_managed_task("Debug Mode", cmd, env, warn_xephyr=not cfg.debug_offline)

    def _stop_active_task(self) -> None:
        if not self.proc.stop():
            self._set_running_ui(False, "")

    def _set_running_ui(self, running: bool, task_name: str) -> None:
        for btn in (
            self.btn_start_bot,
            self.btn_start_live_calib,
            self.btn_offline_fit,
            self.btn_readback,
            self.btn_debug,
        ):
            btn.setEnabled(not running)

        for btn in (self.btn_header_stop, self.btn_stop_bot, self.btn_stop_live_calib):
            btn.setEnabled(running)

        is_play = running and task_name == "Play (main.py)"
        self.lbl_live_badge.setVisible(is_play)

        if running:
            set_pill_state(self.lbl_task_pill, f"● {task_name}", "green")
            if is_play:
                self.lbl_live_status.setText("● Live sync active — edits apply immediately")
                self.lbl_live_status.setStyleSheet(f"color: {COLORS['green']}; font-size: 11px;")
            else:
                self.lbl_live_status.setText("Edits apply live once the bot is running.")
                self.lbl_live_status.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")
        else:
            set_pill_state(self.lbl_task_pill, "○ Idle", "muted")
            self.lbl_live_status.setText("Edits apply live once the bot is running.")
            self.lbl_live_status.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")

    # ------------------------------------------------------------------
    # Polling, Console & File Dialogs
    # ------------------------------------------------------------------

    def _poll_events(self) -> None:
        try:
            for _ in range(100):
                ev = self.event_queue.get_nowait()
                if ev.kind == "exit":
                    tag = "exit_ok" if ev.returncode == 0 else "error"
                    self._append_log(tag, ev.text)
                    self._set_running_ui(False, "")
                    if "Calibrator" in ev.task_name or "Fitter" in ev.task_name:
                        self._refresh_profiles()
                    if "Play" in ev.task_name:
                        self.tab_history.refresh()
                else:
                    self._append_log(ev.kind, ev.text)
        except queue.Empty:
            pass

    def _refresh_xephyr_badge(self) -> None:
        if not IS_LINUX:
            return
        disp = normalize_display(self.edt_xephyr_display.text())
        running = is_xephyr_running(disp)
        self._xephyr_running = running
        if running:
            set_pill_state(self.lbl_xephyr_pill, f"● Xephyr {disp}", "green")
            self.btn_header_xephyr.setText("Stop Xephyr")
        else:
            set_pill_state(self.lbl_xephyr_pill, f"○ Xephyr {disp}", "muted")
            self.btn_header_xephyr.setText("Start Xephyr")

    def _append_log(self, tag: str, text: str) -> None:
        cursor = self.txt_console.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        fmt = self._console_formats.get(tag, self._console_formats["stdout"])
        cursor.insertText(text, fmt)
        if self.chk_autoscroll.isChecked():
            self.txt_console.setTextCursor(cursor)
            self.txt_console.ensureCursorVisible()

    def _clear_log(self) -> None:
        self.txt_console.clear()

    def _copy_log(self) -> None:
        QApplication.clipboard().setText(self.txt_console.toPlainText())

    def _copy_preview(self) -> None:
        QApplication.clipboard().setText(self.edt_preview.text())

    def _open_logs_dir(self) -> None:
        logs_dir = REPO_ROOT / "logs"
        logs_dir.mkdir(exist_ok=True)
        try:
            if sys.platform.startswith("linux"):
                subprocess.Popen(["xdg-open", str(logs_dir)])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(logs_dir)])
            else:
                os.startfile(str(logs_dir))  # type: ignore[attr-defined]
        except Exception as exc:
            self._append_log("error", f"[GUI] Could not open logs directory: {exc}\n")

    def _browse_xephyr_profile_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Browser Profile Directory")
        if chosen:
            self.edt_xephyr_profile_dir.setText(chosen)

    def _browse_offline_dir(self) -> None:
        initial = str(REPO_ROOT / "auto_calibration" / "offline_screenshots")
        chosen = QFileDialog.getExistingDirectory(self, "Select Offline Screenshots Directory", initial)
        if chosen:
            self.edt_offline_dir.setText(chosen)

    def _browse_replay(self) -> None:
        initial = str(REPO_ROOT / "auto_calibration" / "recordings")
        if not Path(initial).is_dir():
            initial = str(REPO_ROOT)
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Select Recording (.mkv)",
            initial,
            "Matroska Video (*.mkv);;All Files (*)",
        )
        if chosen:
            self.edt_calib_replay.setText(chosen)

    def closeEvent(self, event) -> None:
        self._collect_config().save()
        if self.proc.is_running:
            reply = QMessageBox.question(
                self,
                "Task Still Running",
                f"'{self.proc.task_name}' is still running.\n\nStop it and exit the launcher?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.proc.stop(graceful_timeout=3.0)
        self.tab_history.shutdown()
        event.accept()


def main() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "HumanChessPlayer.ControlCenter"
            )
        except Exception:
            pass

    QGuiApplication.setApplicationName("HumanChessPlayer")
    QGuiApplication.setDesktopFileName("hcp-controller")
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    icon_path = REPO_ROOT / "assets" / "icons" / "controller.png"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))

    app.setStyleSheet(build_stylesheet())

    win = HumanChessLauncherApp()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
