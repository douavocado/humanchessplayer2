"""Tkinter desktop Control Center for HumanChessPlayer."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional

from common.lichess_tournaments import LichessTournament, fetch_public_tournaments
from common.window_icon import apply_window_icon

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
    discover_profiles,
    format_command,
    normalize_display,
    resolve_python_executable,
)
from gui.history_tab import HistoryTab
from gui.process_manager import (
    LogEvent,
    ManagedProcess,
    is_xephyr_running,
    run_oneshot_command,
)


# Dark slate palette
COLORS = {
    "bg": "#151922",
    "panel": "#1d2330",
    "panel_alt": "#232b3a",
    "input": "#11151d",
    "border": "#303a4f",
    "fg": "#e6edf3",
    "muted": "#93a1b8",
    "accent": "#3b82f6",
    "accent_hover": "#2563eb",
    "green": "#22c55e",
    "green_bg": "#166534",
    "green_hover": "#15803d",
    "red": "#ef4444",
    "red_bg": "#991b1b",
    "red_hover": "#b91c1c",
    "yellow": "#f59e0b",
    "console_bg": "#0d1117",
}

TC_PRESETS = [
    ("1+0", 60, 0),
    ("2+1", 120, 1),
    ("3+0", 180, 0),
    ("3+2", 180, 2),
    ("5+0", 300, 0),
    ("10+0", 600, 0),
]

RATING_OPTIONS = ["Default", "2200", "2450", "2700", "2850"]
REEVAL_OPTIONS = ["Default", "human", "random", "eval"]
LOG_LEVEL_OPTIONS = ["PERF", "INFO", "DEBUG", "WARN", "ERROR"]
RESOLUTION_OPTIONS = ["1920x1080", "2560x1440", "1600x900", "1280x720"]
BROWSER_OPTIONS = ["auto", "chrome", "chromium", "firefox", "none"]
GLAMOR_OPTIONS = ["auto", "yes", "no"]


class HumanChessLauncherApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__(className="hcp-controller")
        self.title("HumanChessPlayer — Control Center")
        apply_window_icon(self, "controller.png")
        self.geometry("1080x820")
        self.minsize(920, 700)
        self.configure(bg=COLORS["bg"])

        self.python_exe = resolve_python_executable(REPO_ROOT)
        self.cfg = LauncherConfig.load()
        self.profiles: List[ProfileInfo] = []
        self.profile_map: Dict[str, ProfileInfo] = {}
        self._arena_tournaments: List[LichessTournament] = []
        self._arena_label_map: Dict[str, LichessTournament] = {}

        self.event_queue: "queue.Queue[LogEvent]" = queue.Queue()
        self.proc = ManagedProcess(self.event_queue)
        self._xephyr_running = False

        self._setup_styles()
        self._init_vars()
        self._build_layout()
        self._refresh_profiles(initial=True)
        self._bind_preview_traces()
        self._update_command_preview()
        self._poll_events()
        self._poll_xephyr_status()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # Styling & Tk Variables
    # ------------------------------------------------------------------

    def _setup_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        base_font = ("DejaVu Sans", 10)
        bold_font = ("DejaVu Sans", 10, "bold")
        title_font = ("DejaVu Sans", 13, "bold")
        small_font = ("DejaVu Sans", 9)

        self.option_add("*Font", base_font)
        self.option_add("*TCombobox*Listbox.background", COLORS["panel_alt"])
        self.option_add("*TCombobox*Listbox.foreground", COLORS["fg"])
        self.option_add("*TCombobox*Listbox.selectBackground", COLORS["accent"])
        self.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

        style.configure(".", background=COLORS["bg"], foreground=COLORS["fg"], bordercolor=COLORS["border"])
        style.configure("TFrame", background=COLORS["bg"])
        style.configure("Card.TFrame", background=COLORS["panel"], relief="flat")
        style.configure("Header.TFrame", background=COLORS["panel"])

        style.configure("TLabel", background=COLORS["bg"], foreground=COLORS["fg"], font=base_font)
        style.configure("Card.TLabel", background=COLORS["panel"], foreground=COLORS["fg"], font=base_font)
        style.configure("Muted.TLabel", background=COLORS["panel"], foreground=COLORS["muted"], font=small_font)
        style.configure("BgMuted.TLabel", background=COLORS["bg"], foreground=COLORS["muted"], font=small_font)
        style.configure("Title.TLabel", background=COLORS["panel"], foreground=COLORS["fg"], font=title_font)
        style.configure("Section.TLabel", background=COLORS["panel"], foreground=COLORS["fg"], font=bold_font)

        style.configure(
            "TLabelframe",
            background=COLORS["panel"],
            foreground=COLORS["fg"],
            bordercolor=COLORS["border"],
            borderwidth=1,
            relief="solid",
        )
        style.configure(
            "TLabelframe.Label",
            background=COLORS["panel"],
            foreground=COLORS["accent"],
            font=bold_font,
        )

        style.configure(
            "TNotebook",
            background=COLORS["bg"],
            borderwidth=0,
            tabmargins=(2, 4, 2, 0),
        )
        style.configure(
            "TNotebook.Tab",
            background=COLORS["panel"],
            foreground=COLORS["muted"],
            padding=(14, 7),
            font=bold_font,
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLORS["panel_alt"]), ("active", COLORS["panel_alt"])],
            foreground=[("selected", COLORS["fg"]), ("active", COLORS["fg"])],
        )

        style.configure(
            "TEntry",
            fieldbackground=COLORS["input"],
            foreground=COLORS["fg"],
            insertcolor=COLORS["fg"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["border"],
            darkcolor=COLORS["border"],
            padding=(6, 4),
        )
        style.configure(
            "TSpinbox",
            fieldbackground=COLORS["input"],
            foreground=COLORS["fg"],
            arrowcolor=COLORS["fg"],
            bordercolor=COLORS["border"],
            padding=(6, 4),
        )
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["input"],
            background=COLORS["panel_alt"],
            foreground=COLORS["fg"],
            arrowcolor=COLORS["fg"],
            bordercolor=COLORS["border"],
            padding=(6, 4),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", COLORS["input"])],
            foreground=[("readonly", COLORS["fg"])],
        )

        style.configure(
            "TCheckbutton",
            background=COLORS["panel"],
            foreground=COLORS["fg"],
            font=base_font,
        )
        style.map(
            "TCheckbutton",
            background=[("active", COLORS["panel"])],
            foreground=[("disabled", COLORS["muted"])],
        )
        style.configure("Bg.TCheckbutton", background=COLORS["bg"], foreground=COLORS["fg"])
        style.map("Bg.TCheckbutton", background=[("active", COLORS["bg"])])

        style.configure(
            "TButton",
            background=COLORS["panel_alt"],
            foreground=COLORS["fg"],
            bordercolor=COLORS["border"],
            padding=(10, 6),
            font=base_font,
        )
        style.map(
            "TButton",
            background=[("active", COLORS["border"]), ("disabled", COLORS["panel"])],
            foreground=[("disabled", COLORS["muted"])],
        )

        style.configure(
            "Primary.TButton",
            background=COLORS["green_bg"],
            foreground="#ffffff",
            bordercolor=COLORS["green"],
            padding=(14, 7),
            font=bold_font,
        )
        style.map(
            "Primary.TButton",
            background=[("active", COLORS["green_hover"]), ("disabled", COLORS["panel_alt"])],
            foreground=[("disabled", COLORS["muted"])],
        )

        style.configure(
            "Danger.TButton",
            background=COLORS["red_bg"],
            foreground="#ffffff",
            bordercolor=COLORS["red"],
            padding=(14, 7),
            font=bold_font,
        )
        style.map(
            "Danger.TButton",
            background=[("active", COLORS["red_hover"]), ("disabled", COLORS["panel_alt"])],
            foreground=[("disabled", COLORS["muted"])],
        )

        style.configure(
            "Accent.TButton",
            background=COLORS["accent"],
            foreground="#ffffff",
            bordercolor=COLORS["accent"],
            padding=(10, 6),
            font=bold_font,
        )
        style.map(
            "Accent.TButton",
            background=[("active", COLORS["accent_hover"]), ("disabled", COLORS["panel_alt"])],
            foreground=[("disabled", COLORS["muted"])],
        )

        style.configure("Small.TButton", background=COLORS["panel_alt"], foreground=COLORS["fg"], padding=(7, 3), font=small_font)
        style.map("Small.TButton", background=[("active", COLORS["border"])])

        style.configure("TPanedwindow", background=COLORS["bg"])
        style.configure("Sash", sashthickness=6, background=COLORS["border"])

    def _init_vars(self) -> None:
        c = self.cfg
        # Xephyr
        self.var_xephyr_display = tk.StringVar(value=c.xephyr_display)
        self.var_xephyr_size = tk.StringVar(value=c.xephyr_size)
        self.var_xephyr_browser = tk.StringVar(value=c.xephyr_browser)
        self.var_xephyr_url = tk.StringVar(value=c.xephyr_url)
        self.var_xephyr_profile_dir = tk.StringVar(value=c.xephyr_profile_dir)
        self.var_xephyr_glamor = tk.StringVar(value=c.xephyr_glamor)
        self.var_xephyr_mute_audio = tk.BooleanVar(value=c.xephyr_mute_audio)

        # Play
        self.var_use_xephyr = tk.BooleanVar(value=c.use_xephyr)
        self.var_play_profile = tk.StringVar(value=c.calibration_profile)
        self.var_time = tk.StringVar(value=str(c.time_seconds))
        self.var_increment = tk.StringVar(value=str(c.increment_seconds))
        self.var_games = tk.StringVar(value=str(c.games))
        self.var_arena = tk.BooleanVar(value=c.arena)
        self.var_berserk = tk.BooleanVar(value=c.berserk)
        self.var_rule_berserk = tk.BooleanVar(value=c.rule_berserk)
        self.var_rule_berserk_gap = tk.StringVar(value=c.rule_berserk_rating_gap)
        self.var_rule_berserk_opp_factor = tk.StringVar(value=c.rule_berserk_opp_factor)
        self.var_arena_auto_join = tk.BooleanVar(value=c.arena_auto_join)
        self.var_arena_join_at = tk.StringVar(value=c.arena_join_at)
        self.var_arena_max_games = tk.StringVar(value=str(c.arena_max_games))
        self.var_arena_url = tk.StringVar(value=c.arena_tournament_url)
        self.var_arena_name = tk.StringVar(value=c.arena_tournament_name)
        self.var_arena_selected = tk.StringVar(value="")
        self.var_auto_start = tk.BooleanVar(value=c.auto_start)

        self.var_difficulty = tk.StringVar(value=c.difficulty)
        self.var_quickness = tk.StringVar(value=c.quickness)
        self.var_mouse_quickness = tk.StringVar(value=c.mouse_quickness)
        self.var_target_rating = tk.StringVar(value=c.target_rating or "Default")
        self.var_opening_fast_path = tk.BooleanVar(value=c.opening_book_fast_path)
        self.var_reeval_order = tk.StringVar(value=c.reeval_order or "Default")
        self.var_breadth_bonus = tk.StringVar(value=c.midgame_breadth_bonus)
        self.var_log_level = tk.StringVar(value=c.log_level or "PERF")
        self.var_verbose = tk.BooleanVar(value=c.verbose)
        self.var_sounds_enabled = tk.BooleanVar(value=c.sounds_enabled)

        # Calibration & Debug
        self.var_calib_profile = tk.StringVar(value=c.calib_profile)
        self.var_calib_site = tk.StringVar(value=c.calib_site)
        self.var_calib_interval = tk.StringVar(value=c.calib_interval)
        self.var_calib_fresh = tk.BooleanVar(value=c.calib_fresh)
        self.var_calib_no_record = tk.BooleanVar(value=c.calib_no_record)
        self.var_calib_no_visualise = tk.BooleanVar(value=c.calib_no_visualise)
        self.var_calib_replay = tk.StringVar(value=c.calib_replay_path)

        self.var_offline_dir = tk.StringVar(value=c.offline_dir)
        self.var_offline_extract_all = tk.BooleanVar(value=c.offline_extract_all)
        self.var_offline_visualise = tk.BooleanVar(value=c.offline_visualise)

        self.var_debug_interval = tk.StringVar(value=c.debug_interval)
        self.var_debug_offline = tk.BooleanVar(value=c.debug_offline)

        # UI helpers
        self.var_preview = tk.StringVar(value="")
        self.var_autoscroll = tk.BooleanVar(value=True)

    # ------------------------------------------------------------------
    # Layout Construction
    # ------------------------------------------------------------------

    def _build_layout(self) -> None:
        self._build_header()

        paned = ttk.PanedWindow(self, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(6, 10))

        top_container = ttk.Frame(paned)
        bottom_container = ttk.Frame(paned)
        paned.add(top_container, weight=3)
        paned.add(bottom_container, weight=2)

        # Notebook tabs
        self.notebook = ttk.Notebook(top_container)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_play = ttk.Frame(self.notebook)
        self.tab_xephyr = ttk.Frame(self.notebook)
        self.tab_calib = ttk.Frame(self.notebook)
        self.tab_history = HistoryTab(
            self.notebook,
            colors=COLORS,
            get_extra_profile_dirs=self._get_chrome_profile_dirs,
        )

        self.notebook.add(self.tab_play, text="  Play (main.py)  ")
        self.notebook.add(self.tab_xephyr, text="  Xephyr Window  ")
        self.notebook.add(self.tab_calib, text="  Calibration & Debug  ")
        self.notebook.add(self.tab_history, text="  History  ")

        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self._build_play_tab()
        self._build_xephyr_tab()
        self._build_calib_tab()
        self._build_command_preview(top_container)
        self._build_console(bottom_container)

    def _build_header(self) -> None:
        header = ttk.Frame(self, style="Header.TFrame", padding=(14, 10))
        header.pack(fill=tk.X)

        left = ttk.Frame(header, style="Header.TFrame")
        left.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(left, text="HumanChessPlayer", style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(left, text=f"Python: {self.python_exe}", style="Muted.TLabel").pack(anchor=tk.W)

        right = ttk.Frame(header, style="Header.TFrame")
        right.pack(side=tk.RIGHT)

        # Xephyr quick status & toggle
        self.lbl_xephyr_status = tk.Label(
            right,
            text="● Xephyr :2 Stopped",
            bg=COLORS["panel_alt"],
            fg=COLORS["muted"],
            font=("DejaVu Sans", 9, "bold"),
            padx=10,
            pady=5,
        )
        self.lbl_xephyr_status.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_header_xephyr = ttk.Button(
            right,
            text="Start Xephyr",
            style="Accent.TButton",
            command=self._toggle_xephyr,
        )
        self.btn_header_xephyr.pack(side=tk.LEFT, padx=(0, 14))

        # Task quick status & stop
        self.lbl_task_status = tk.Label(
            right,
            text="○ Idle",
            bg=COLORS["panel_alt"],
            fg=COLORS["muted"],
            font=("DejaVu Sans", 9, "bold"),
            padx=10,
            pady=5,
        )
        self.lbl_task_status.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_header_stop = ttk.Button(
            right,
            text="Stop Task",
            style="Danger.TButton",
            command=self._stop_active_task,
            state=tk.DISABLED,
        )
        self.btn_header_stop.pack(side=tk.LEFT)

    def _build_play_tab(self) -> None:
        body = ttk.Frame(self.tab_play, padding=10)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)

        # ---- Left Card: Session & Game Mode ----
        left_card = ttk.LabelFrame(body, text=" Session & Game Mode ", padding=12)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        left_card.columnconfigure(1, weight=1)

        ttk.Label(left_card, text="Calibration Profile", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, pady=4)
        prof_row = ttk.Frame(left_card, style="Card.TFrame")
        prof_row.grid(row=0, column=1, sticky="ew", pady=4)
        prof_row.columnconfigure(0, weight=1)

        self.cmb_play_profile = ttk.Combobox(prof_row, textvariable=self.var_play_profile, state="readonly")
        self.cmb_play_profile.grid(row=0, column=0, sticky="ew")
        self.cmb_play_profile.bind("<<ComboboxSelected>>", self._on_play_profile_selected)
        ttk.Button(prof_row, text="↻", width=3, style="Small.TButton", command=self._refresh_profiles).grid(
            row=0, column=1, padx=(6, 0)
        )

        self.lbl_profile_meta = ttk.Label(left_card, text="", style="Muted.TLabel")
        self.lbl_profile_meta.grid(row=1, column=1, sticky=tk.W, pady=(0, 6))

        self.chk_use_xephyr_play = ttk.Checkbutton(
            left_card,
            text="Run inside Xephyr (uses DISPLAY from Xephyr tab)",
            variable=self.var_use_xephyr,
        )
        self.chk_use_xephyr_play.grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(2, 10))

        # TC presets
        ttk.Label(left_card, text="Quick Presets", style="Card.TLabel").grid(row=3, column=0, sticky=tk.W, pady=4)
        preset_frame = ttk.Frame(left_card, style="Card.TFrame")
        preset_frame.grid(row=3, column=1, sticky=tk.W, pady=4)
        for label, secs, inc in TC_PRESETS:
            ttk.Button(
                preset_frame,
                text=label,
                style="Small.TButton",
                command=lambda s=secs, i=inc: self._apply_tc_preset(s, i),
            ).pack(side=tk.LEFT, padx=(0, 4))

        # Time / Increment / Games
        tc_row = ttk.Frame(left_card, style="Card.TFrame")
        tc_row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=6)
        for idx in range(3):
            tc_row.columnconfigure(idx, weight=1)

        self._labeled_spin(tc_row, 0, "Time (s) [-t]", self.var_time, 10, 3600, 10)
        self._labeled_spin(tc_row, 1, "Increment (s) [-i]", self.var_increment, 0, 60, 1)
        self._labeled_spin(tc_row, 2, "Games [-g]", self.var_games, 1, 500, 1)

        # Arena / Berserk
        mode_row = ttk.Frame(left_card, style="Card.TFrame")
        mode_row.grid(row=5, column=0, columnspan=2, sticky=tk.W, pady=(8, 2))
        ttk.Checkbutton(
            mode_row,
            text="Arena Tournament Mode (-a)",
            variable=self.var_arena,
            command=self._sync_arena_state,
        ).pack(side=tk.LEFT, padx=(0, 14))
        self.chk_berserk = ttk.Checkbutton(
            mode_row,
            text="Always Berserk (-b)",
            variable=self.var_berserk,
            command=self._on_always_berserk_toggle,
        )
        self.chk_berserk.pack(side=tk.LEFT, padx=(0, 12))
        self.chk_rule_berserk = ttk.Checkbutton(
            mode_row,
            text="Rule-based Berserk",
            variable=self.var_rule_berserk,
            command=self._on_rule_berserk_toggle,
        )
        self.chk_rule_berserk.pack(side=tk.LEFT)

        self.chk_auto_start = ttk.Checkbutton(
            left_card,
            text="Auto-start new game on launch (--auto-start)",
            variable=self.var_auto_start,
        )
        self.chk_auto_start.grid(row=6, column=0, columnspan=2, sticky=tk.W, pady=(4, 0))

        # ---- Right Card: Engine, Pacing & Logging ----
        right_card = ttk.LabelFrame(body, text=" Engine, Pacing & Logging ", padding=12)
        right_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        right_card.columnconfigure(1, weight=1)
        right_card.columnconfigure(3, weight=1)

        ttk.Label(right_card, text="Difficulty (-d)", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, pady=4)
        ttk.Entry(right_card, textvariable=self.var_difficulty, width=10).grid(row=0, column=1, sticky="ew", padx=(6, 12), pady=4)

        ttk.Label(right_card, text="Quickness (-q)", style="Card.TLabel").grid(row=0, column=2, sticky=tk.W, pady=4)
        ttk.Entry(right_card, textvariable=self.var_quickness, width=10).grid(row=0, column=3, sticky="ew", padx=(6, 0), pady=4)

        ttk.Label(right_card, text="Mouse Quick. (-m)", style="Card.TLabel").grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Entry(right_card, textvariable=self.var_mouse_quickness, width=10).grid(row=1, column=1, sticky="ew", padx=(6, 12), pady=4)

        ttk.Label(right_card, text="Target Rating", style="Card.TLabel").grid(row=1, column=2, sticky=tk.W, pady=4)
        ttk.Combobox(
            right_card,
            textvariable=self.var_target_rating,
            values=RATING_OPTIONS,
            state="readonly",
            width=10,
        ).grid(row=1, column=3, sticky="ew", padx=(6, 0), pady=4)

        ttk.Label(right_card, text="Re-eval Order", style="Card.TLabel").grid(row=2, column=0, sticky=tk.W, pady=4)
        ttk.Combobox(
            right_card,
            textvariable=self.var_reeval_order,
            values=REEVAL_OPTIONS,
            state="readonly",
            width=10,
        ).grid(row=2, column=1, sticky="ew", padx=(6, 12), pady=4)

        ttk.Label(right_card, text="Breadth Bonus", style="Card.TLabel").grid(row=2, column=2, sticky=tk.W, pady=4)
        ttk.Entry(right_card, textvariable=self.var_breadth_bonus, width=10).grid(row=2, column=3, sticky="ew", padx=(6, 0), pady=4)

        ttk.Label(
            right_card,
            text="Leave numeric overrides blank to use constants.py defaults (d=3, q=2.5, m=4). Larger q/m = slower.",
            style="Muted.TLabel",
            wraplength=430,
        ).grid(row=3, column=0, columnspan=4, sticky=tk.W, pady=(2, 8))

        ttk.Checkbutton(
            right_card,
            text="Opening book fast path (--opening-book-fast-path)",
            variable=self.var_opening_fast_path,
        ).grid(row=4, column=0, columnspan=4, sticky=tk.W, pady=2)

        log_row = ttk.Frame(right_card, style="Card.TFrame")
        log_row.grid(row=5, column=0, columnspan=4, sticky="ew", pady=(8, 0))
        ttk.Label(log_row, text="Log Level:", style="Card.TLabel").pack(side=tk.LEFT)
        ttk.Combobox(
            log_row,
            textvariable=self.var_log_level,
            values=LOG_LEVEL_OPTIONS,
            state="readonly",
            width=8,
        ).pack(side=tk.LEFT, padx=(6, 14))
        ttk.Checkbutton(log_row, text="Verbose console (-v)", variable=self.var_verbose).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Checkbutton(log_row, text="Sounds", variable=self.var_sounds_enabled).pack(side=tk.LEFT)

        self.lbl_live_params = tk.Label(
            right_card,
            text="Edits here apply live once Play (main.py) is running",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("TkDefaultFont", 8),
            anchor="w",
        )
        self.lbl_live_params.grid(row=6, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        self._live_push_after_id: Optional[str] = None

        # ---- Arena Tournament Card (shown only when Arena Mode is checked) ----
        self.arena_card = ttk.LabelFrame(body, text=" Lichess Arena Tournament (Opt-in Public Picker & Auto-Join) ", padding=10)
        self.arena_card.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.arena_card.columnconfigure(1, weight=1)

        ttk.Label(self.arena_card, text="Available Arenas", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, pady=3)
        picker_row = ttk.Frame(self.arena_card, style="Card.TFrame")
        picker_row.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=3)
        picker_row.columnconfigure(0, weight=1)

        self.cmb_arena_tournament = ttk.Combobox(
            picker_row,
            textvariable=self.var_arena_selected,
            state="readonly",
        )
        self.cmb_arena_tournament.grid(row=0, column=0, sticky="ew")
        self.cmb_arena_tournament.bind("<<ComboboxSelected>>", self._on_arena_tournament_selected)

        self.btn_fetch_arenas = ttk.Button(
            picker_row,
            text="Fetch Public Arenas",
            style="Small.TButton",
            command=self._fetch_public_arenas,
        )
        self.btn_fetch_arenas.grid(row=0, column=1, padx=(6, 0))

        self.btn_open_arena_xephyr = ttk.Button(
            picker_row,
            text="Open in Xephyr",
            style="Small.TButton",
            command=self._open_arena_in_xephyr,
        )
        self.btn_open_arena_xephyr.grid(row=0, column=2, padx=(6, 0))

        ttk.Label(self.arena_card, text="Tournament URL", style="Card.TLabel").grid(row=1, column=0, sticky=tk.W, pady=3)
        url_meta_row = ttk.Frame(self.arena_card, style="Card.TFrame")
        url_meta_row.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=3)
        url_meta_row.columnconfigure(0, weight=1)
        ttk.Entry(url_meta_row, textvariable=self.var_arena_url).grid(row=0, column=0, sticky="ew")
        self.lbl_arena_fetch_status = ttk.Label(
            url_meta_row,
            text="Opt-in: click Fetch Public Arenas or paste URL",
            style="Muted.TLabel",
        )
        self.lbl_arena_fetch_status.grid(row=0, column=1, sticky=tk.E, padx=(10, 0))

        arena_opts = ttk.Frame(self.arena_card, style="Card.TFrame")
        arena_opts.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        ttk.Checkbutton(
            arena_opts,
            text="Auto-join tournament (--auto-join)",
            variable=self.var_arena_auto_join,
        ).pack(side=tk.LEFT, padx=(0, 16))
        ttk.Label(arena_opts, text="Join at (HH:MM):", style="Card.TLabel").pack(side=tk.LEFT)
        ttk.Entry(arena_opts, textvariable=self.var_arena_join_at, width=7).pack(side=tk.LEFT, padx=(6, 16))
        ttk.Label(arena_opts, text="Max Games (0=all):", style="Card.TLabel").pack(side=tk.LEFT)
        ttk.Spinbox(arena_opts, from_=0, to=200, increment=1, textvariable=self.var_arena_max_games, width=5).pack(
            side=tk.LEFT, padx=(6, 0)
        )

        rule_opts = ttk.Frame(self.arena_card, style="Card.TFrame")
        rule_opts.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        ttk.Label(rule_opts, text="Rule-based berserk: rating edge >", style="Card.TLabel").pack(side=tk.LEFT)
        self.spn_rule_berserk_gap = ttk.Spinbox(
            rule_opts, from_=0, to=1000, increment=10,
            textvariable=self.var_rule_berserk_gap, width=5,
        )
        self.spn_rule_berserk_gap.pack(side=tk.LEFT, padx=(6, 4))
        ttk.Label(rule_opts, text="Elo; opponent effective if berserked:", style="Card.TLabel").pack(side=tk.LEFT)
        self.spn_rule_berserk_opp_factor = ttk.Spinbox(
            rule_opts, from_=1, to=100, increment=1,
            textvariable=self.var_rule_berserk_opp_factor, width=4,
        )
        self.spn_rule_berserk_opp_factor.pack(side=tk.LEFT, padx=(6, 4))
        ttk.Label(rule_opts, text="% of rating", style="Card.TLabel").pack(side=tk.LEFT)

        # ---- Bottom Action Bar ----
        actions = ttk.Frame(body)
        actions.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        self._sync_arena_state()

        self.btn_start_bot = ttk.Button(
            actions,
            text="▶  Start Bot",
            style="Primary.TButton",
            command=self._start_play,
        )
        self.btn_start_bot.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_stop_bot = ttk.Button(
            actions,
            text="■  Stop Bot (Ctrl+C)",
            style="Danger.TButton",
            command=self._stop_active_task,
            state=tk.DISABLED,
        )
        self.btn_stop_bot.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Button(
            actions,
            text="Reset Engine Overrides",
            command=self._reset_engine_overrides,
        ).pack(side=tk.RIGHT)

    def _build_xephyr_tab(self) -> None:
        body = ttk.Frame(self.tab_xephyr, padding=10)
        body.pack(fill=tk.BOTH, expand=True)

        card = ttk.LabelFrame(body, text=" Nested X11 (Xephyr) Session Configuration ", padding=12)
        card.pack(fill=tk.X)
        card.columnconfigure(1, weight=1)
        card.columnconfigure(3, weight=1)

        ttk.Label(card, text="Display", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Entry(card, textvariable=self.var_xephyr_display, width=12).grid(row=0, column=1, sticky="ew", padx=(8, 16), pady=5)

        ttk.Label(card, text="Resolution", style="Card.TLabel").grid(row=0, column=2, sticky=tk.W, pady=5)
        ttk.Combobox(card, textvariable=self.var_xephyr_size, values=RESOLUTION_OPTIONS, width=14).grid(
            row=0, column=3, sticky="ew", padx=(8, 0), pady=5
        )

        ttk.Label(card, text="Browser", style="Card.TLabel").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Combobox(card, textvariable=self.var_xephyr_browser, values=BROWSER_OPTIONS, state="readonly", width=12).grid(
            row=1, column=1, sticky="ew", padx=(8, 16), pady=5
        )

        ttk.Label(card, text="Glamor 2D Accel", style="Card.TLabel").grid(row=1, column=2, sticky=tk.W, pady=5)
        ttk.Combobox(card, textvariable=self.var_xephyr_glamor, values=GLAMOR_OPTIONS, state="readonly", width=14).grid(
            row=1, column=3, sticky="ew", padx=(8, 0), pady=5
        )

        ttk.Label(card, text="Initial URL", style="Card.TLabel").grid(row=2, column=0, sticky=tk.W, pady=5)
        url_row = ttk.Frame(card, style="Card.TFrame")
        url_row.grid(row=2, column=1, columnspan=3, sticky="ew", padx=(8, 0), pady=5)
        url_row.columnconfigure(0, weight=1)
        ttk.Entry(url_row, textvariable=self.var_xephyr_url).grid(row=0, column=0, sticky="ew")
        ttk.Button(
            url_row,
            text="Lichess",
            style="Small.TButton",
            command=lambda: self.var_xephyr_url.set(SITE_URLS["lichess"]),
        ).grid(row=0, column=1, padx=(6, 0))
        ttk.Button(
            url_row,
            text="Chess.com",
            style="Small.TButton",
            command=lambda: self.var_xephyr_url.set(SITE_URLS["chess_com"]),
        ).grid(row=0, column=2, padx=(4, 0))

        ttk.Label(card, text="Browser Profile Dir", style="Card.TLabel").grid(row=3, column=0, sticky=tk.W, pady=5)
        pdir_row = ttk.Frame(card, style="Card.TFrame")
        pdir_row.grid(row=3, column=1, columnspan=3, sticky="ew", padx=(8, 0), pady=5)
        pdir_row.columnconfigure(0, weight=1)
        ttk.Entry(pdir_row, textvariable=self.var_xephyr_profile_dir).grid(row=0, column=0, sticky="ew")
        ttk.Button(pdir_row, text="Browse...", style="Small.TButton", command=self._browse_xephyr_profile_dir).grid(
            row=0, column=1, padx=(6, 0)
        )

        ttk.Checkbutton(
            card,
            text="Mute browser audio inside Xephyr (--mute)",
            variable=self.var_xephyr_mute_audio,
        ).grid(row=4, column=0, columnspan=4, sticky=tk.W, pady=(6, 2))

        ttk.Label(
            card,
            text=(
                "Tip: On Wayland, 'auto' skips Xephyr -glamor (avoiding Mutter 1 Hz occlusion throttling) while Chrome "
                "still uses ANGLE Vulkan. Avoid minimizing Xephyr — covering it or moving it to another workspace works fine."
            ),
            style="Muted.TLabel",
            wraplength=960,
        ).grid(row=5, column=0, columnspan=4, sticky=tk.W, pady=(6, 2))

        actions = ttk.Frame(body)
        actions.pack(fill=tk.X, pady=(12, 0))
        ttk.Button(actions, text="▶  Start Xephyr", style="Primary.TButton", command=lambda: self._run_xephyr("start")).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(actions, text="■  Stop Xephyr", style="Danger.TButton", command=lambda: self._run_xephyr("stop")).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(actions, text="Check Status", command=lambda: self._run_xephyr("status")).pack(side=tk.LEFT)

    def _build_calib_tab(self) -> None:
        body = ttk.Frame(self.tab_calib, padding=10)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)

        # Shared profile bar
        shared = ttk.Frame(body)
        shared.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(shared, text="Profile:").pack(side=tk.LEFT)
        self.cmb_calib_profile = ttk.Combobox(shared, textvariable=self.var_calib_profile, width=22)
        self.cmb_calib_profile.pack(side=tk.LEFT, padx=(6, 14))
        ttk.Label(shared, text="Site:").pack(side=tk.LEFT)
        ttk.Combobox(
            shared,
            textvariable=self.var_calib_site,
            values=["lichess", "chess_com"],
            state="readonly",
            width=12,
        ).pack(side=tk.LEFT, padx=(6, 14))
        ttk.Checkbutton(
            shared,
            text="Run live tools in Xephyr",
            variable=self.var_use_xephyr,
            style="Bg.TCheckbutton",
        ).pack(side=tk.LEFT)

        # ---- Left: Live Auto-Calibrator ----
        live_card = ttk.LabelFrame(body, text=" Live Auto-Calibrator (live_calibrator) ", padding=10)
        live_card.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        live_card.columnconfigure(1, weight=1)

        ttk.Label(live_card, text="Poll Interval (s)", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, pady=3)
        ttk.Entry(live_card, textvariable=self.var_calib_interval, width=10).grid(row=0, column=1, sticky=tk.W, padx=6, pady=3)

        ttk.Label(live_card, text="Replay (.mkv / dir)", style="Card.TLabel").grid(row=1, column=0, sticky=tk.W, pady=3)
        rep_row = ttk.Frame(live_card, style="Card.TFrame")
        rep_row.grid(row=1, column=1, sticky="ew", padx=6, pady=3)
        rep_row.columnconfigure(0, weight=1)
        ttk.Entry(rep_row, textvariable=self.var_calib_replay).grid(row=0, column=0, sticky="ew")
        ttk.Button(rep_row, text="...", width=3, style="Small.TButton", command=self._browse_replay).grid(
            row=0, column=1, padx=(4, 0)
        )

        opts = ttk.Frame(live_card, style="Card.TFrame")
        opts.grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=4)
        ttk.Checkbutton(opts, text="--fresh", variable=self.var_calib_fresh).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(opts, text="--no-record", variable=self.var_calib_no_record).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(opts, text="--no-visualise", variable=self.var_calib_no_visualise).pack(side=tk.LEFT)

        live_btns = ttk.Frame(live_card, style="Card.TFrame")
        live_btns.grid(row=3, column=0, columnspan=2, sticky=tk.W, pady=(8, 0))
        self.btn_start_live_calib = ttk.Button(
            live_btns,
            text="▶ Start Live Calibrator",
            style="Primary.TButton",
            command=self._start_live_calibrator,
        )
        self.btn_start_live_calib.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_stop_live_calib = ttk.Button(
            live_btns,
            text="■ Finish & Fit (Ctrl+C)",
            style="Danger.TButton",
            command=self._stop_active_task,
            state=tk.DISABLED,
        )
        self.btn_stop_live_calib.pack(side=tk.LEFT)

        # ---- Right: Offline Fitter & Debug ----
        right_col = ttk.Frame(body)
        right_col.grid(row=1, column=1, sticky="nsew", padx=(6, 0))
        right_col.columnconfigure(0, weight=1)

        off_card = ttk.LabelFrame(right_col, text=" Offline Fitter & Readback ", padding=10)
        off_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        off_card.columnconfigure(1, weight=1)

        ttk.Label(off_card, text="Screenshots Dir", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, pady=3)
        dir_row = ttk.Frame(off_card, style="Card.TFrame")
        dir_row.grid(row=0, column=1, sticky="ew", padx=6, pady=3)
        dir_row.columnconfigure(0, weight=1)
        ttk.Entry(dir_row, textvariable=self.var_offline_dir).grid(row=0, column=0, sticky="ew")
        ttk.Button(dir_row, text="...", width=3, style="Small.TButton", command=self._browse_offline_dir).grid(
            row=0, column=1, padx=(4, 0)
        )

        off_opts = ttk.Frame(off_card, style="Card.TFrame")
        off_opts.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=3)
        ttk.Checkbutton(off_opts, text="--extract-all", variable=self.var_offline_extract_all).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(off_opts, text="--visualise", variable=self.var_offline_visualise).pack(side=tk.LEFT)

        off_btns = ttk.Frame(off_card, style="Card.TFrame")
        off_btns.grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(6, 0))
        self.btn_offline_fit = ttk.Button(
            off_btns,
            text="Run Offline Fitter",
            style="Accent.TButton",
            command=self._start_offline_fitter,
        )
        self.btn_offline_fit.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_readback = ttk.Button(
            off_btns,
            text="Run Readback Test",
            command=self._start_readback_test,
        )
        self.btn_readback.pack(side=tk.LEFT)

        dbg_card = ttk.LabelFrame(right_col, text=" Debug / Dry-Run (main.py --debug) ", padding=10)
        dbg_card.grid(row=1, column=0, sticky="ew")
        dbg_row = ttk.Frame(dbg_card, style="Card.TFrame")
        dbg_row.pack(fill=tk.X)
        ttk.Label(dbg_row, text="Interval (s):", style="Card.TLabel").pack(side=tk.LEFT)
        ttk.Entry(dbg_row, textvariable=self.var_debug_interval, width=6).pack(side=tk.LEFT, padx=(6, 12))
        ttk.Checkbutton(dbg_row, text="--offline", variable=self.var_debug_offline).pack(side=tk.LEFT, padx=(0, 12))
        self.btn_debug = ttk.Button(dbg_row, text="▶ Run --debug", style="Accent.TButton", command=self._start_debug)
        self.btn_debug.pack(side=tk.RIGHT)

    def _build_command_preview(self, parent: ttk.Frame) -> None:
        bar = ttk.Frame(parent, padding=(0, 6, 0, 2))
        bar.pack(fill=tk.X)
        ttk.Label(bar, text="Command:", style="BgMuted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        entry = ttk.Entry(bar, textvariable=self.var_preview, state="readonly")
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(bar, text="Copy", style="Small.TButton", command=self._copy_preview).pack(side=tk.LEFT, padx=(6, 0))

    def _build_console(self, parent: ttk.Frame) -> None:
        toolbar = ttk.Frame(parent, padding=(0, 2, 0, 4))
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text="Live Output Console", style="BgMuted.TLabel").pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Open Logs Dir", style="Small.TButton", command=self._open_logs_dir).pack(side=tk.RIGHT)
        ttk.Button(toolbar, text="Copy Log", style="Small.TButton", command=self._copy_log).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Button(toolbar, text="Clear", style="Small.TButton", command=self._clear_log).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Checkbutton(
            toolbar,
            text="Auto-scroll",
            variable=self.var_autoscroll,
            style="Bg.TCheckbutton",
        ).pack(side=tk.RIGHT, padx=(0, 10))

        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True)

        self.txt_console = tk.Text(
            frame,
            bg=COLORS["console_bg"],
            fg=COLORS["fg"],
            insertbackground=COLORS["fg"],
            font=("DejaVu Sans Mono", 9),
            wrap=tk.WORD,
            relief="flat",
            borderwidth=1,
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            state=tk.DISABLED,
        )
        scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.txt_console.yview)
        self.txt_console.configure(yscrollcommand=scroll.set)

        self.txt_console.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.txt_console.tag_configure("stdout", foreground=COLORS["fg"])
        self.txt_console.tag_configure("system", foreground="#60a5fa")
        self.txt_console.tag_configure("error", foreground="#f87171")
        self.txt_console.tag_configure("exit_ok", foreground="#4ade80")

    def _labeled_spin(self, parent: ttk.Frame, col: int, label: str, var: tk.StringVar, frm: int, to: int, inc: int) -> None:
        box = ttk.Frame(parent, style="Card.TFrame")
        box.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 6, 0))
        ttk.Label(box, text=label, style="Muted.TLabel").pack(anchor=tk.W)
        ttk.Spinbox(box, from_=frm, to=to, increment=inc, textvariable=var, width=8).pack(fill=tk.X, pady=(2, 0))

    # ------------------------------------------------------------------
    # State Sync & Helpers
    # ------------------------------------------------------------------

    def _collect_config(self) -> LauncherConfig:
        def _safe_int(raw: str, default: int) -> int:
            try:
                return int(str(raw).strip())
            except ValueError:
                return default

        rating = self.var_target_rating.get().strip()
        reeval = self.var_reeval_order.get().strip()
        play_prof = self.var_play_profile.get().strip()
        if play_prof.startswith("<"):
            play_prof = ""

        return LauncherConfig(
            xephyr_display=self.var_xephyr_display.get().strip() or ":2",
            xephyr_size=self.var_xephyr_size.get().strip() or "1920x1080",
            xephyr_browser=self.var_xephyr_browser.get().strip() or "auto",
            xephyr_url=self.var_xephyr_url.get().strip() or "https://lichess.org",
            xephyr_profile_dir=self.var_xephyr_profile_dir.get().strip(),
            xephyr_glamor=self.var_xephyr_glamor.get().strip() or "auto",
            xephyr_mute_audio=self.var_xephyr_mute_audio.get(),
            use_xephyr=self.var_use_xephyr.get(),
            calibration_profile=play_prof,
            time_seconds=_safe_int(self.var_time.get(), 60),
            increment_seconds=_safe_int(self.var_increment.get(), 0),
            games=_safe_int(self.var_games.get(), 5),
            arena=self.var_arena.get(),
            berserk=self.var_berserk.get(),
            rule_berserk=self.var_rule_berserk.get(),
            rule_berserk_rating_gap=self.var_rule_berserk_gap.get().strip(),
            rule_berserk_opp_factor=self.var_rule_berserk_opp_factor.get().strip(),
            arena_auto_join=self.var_arena_auto_join.get(),
            arena_join_at=self.var_arena_join_at.get().strip(),
            arena_max_games=_safe_int(self.var_arena_max_games.get(), 0),
            arena_tournament_url=self.var_arena_url.get().strip(),
            arena_tournament_name=self.var_arena_name.get().strip(),
            auto_start=self.var_auto_start.get(),
            difficulty=self.var_difficulty.get().strip(),
            quickness=self.var_quickness.get().strip(),
            mouse_quickness=self.var_mouse_quickness.get().strip(),
            target_rating="" if rating == "Default" else rating,
            opening_book_fast_path=self.var_opening_fast_path.get(),
            reeval_order="" if reeval == "Default" else reeval,
            midgame_breadth_bonus=self.var_breadth_bonus.get().strip(),
            log_level=self.var_log_level.get().strip() or "PERF",
            verbose=self.var_verbose.get(),
            sounds_enabled=self.var_sounds_enabled.get(),
            calib_profile=self.var_calib_profile.get().strip(),
            calib_site=self.var_calib_site.get().strip() or "lichess",
            calib_interval=self.var_calib_interval.get().strip() or "0.4",
            calib_fresh=self.var_calib_fresh.get(),
            calib_no_record=self.var_calib_no_record.get(),
            calib_no_visualise=self.var_calib_no_visualise.get(),
            calib_replay_path=self.var_calib_replay.get().strip(),
            offline_dir=self.var_offline_dir.get().strip(),
            offline_extract_all=self.var_offline_extract_all.get(),
            offline_visualise=self.var_offline_visualise.get(),
            debug_interval=self.var_debug_interval.get().strip() or "2.0",
            debug_offline=self.var_debug_offline.get(),
        )

    def _refresh_profiles(self, initial: bool = False) -> None:
        self.profiles = discover_profiles()
        self.profile_map = {p.name: p for p in self.profiles}
        names = [p.name for p in self.profiles]
        play_values = names + ["<none (default 1080p)>"]
        self.cmb_play_profile["values"] = play_values
        self.cmb_calib_profile["values"] = names

        cur = self.var_play_profile.get().strip()
        if initial and not cur and names:
            self.var_play_profile.set(names[0])
        elif cur and cur not in names and not cur.startswith("<"):
            self.var_play_profile.set(play_values[0])
        elif not cur:
            self.var_play_profile.set(play_values[0])

        if not self.var_calib_profile.get().strip() and names:
            self.var_calib_profile.set(names[0])

        self._update_profile_meta()

    def _on_play_profile_selected(self, _event=None) -> None:
        self._update_profile_meta()
        name = self.var_play_profile.get().strip()
        if name in self.profile_map:
            info = self.profile_map[name]
            self.var_calib_profile.set(info.name)
            self.var_calib_site.set(info.site)
            if info.site in SITE_URLS:
                self.var_xephyr_url.set(SITE_URLS[info.site])
        self._update_command_preview()

    def _update_profile_meta(self) -> None:
        name = self.var_play_profile.get().strip()
        info = self.profile_map.get(name)
        if info is None:
            self.lbl_profile_meta.configure(text="Fallback hardcoded 1080p coordinates")
        else:
            ts = info.timestamp[:16].replace("T", " ") if info.timestamp else "unknown"
            self.lbl_profile_meta.configure(
                text=f"Site: {info.site}  •  Board: {info.board_size}px  •  Fitted: {ts}"
            )

    def _apply_tc_preset(self, secs: int, inc: int) -> None:
        self.var_time.set(str(secs))
        self.var_increment.set(str(inc))
        self._update_command_preview()

    def _sync_arena_state(self) -> None:
        if self.var_arena.get():
            self.chk_berserk.configure(state=tk.NORMAL)
            self.chk_rule_berserk.configure(state=tk.NORMAL)
            if hasattr(self, "spn_rule_berserk_gap"):
                self.spn_rule_berserk_gap.configure(state=tk.NORMAL)
                self.spn_rule_berserk_opp_factor.configure(state=tk.NORMAL)
            self.chk_auto_start.configure(state=tk.DISABLED)
            if hasattr(self, "arena_card"):
                self.arena_card.grid()
        else:
            self.var_berserk.set(False)
            self.var_rule_berserk.set(False)
            self.chk_berserk.configure(state=tk.DISABLED)
            self.chk_rule_berserk.configure(state=tk.DISABLED)
            if hasattr(self, "spn_rule_berserk_gap"):
                self.spn_rule_berserk_gap.configure(state=tk.DISABLED)
                self.spn_rule_berserk_opp_factor.configure(state=tk.DISABLED)
            self.chk_auto_start.configure(state=tk.NORMAL)
            if hasattr(self, "arena_card"):
                self.arena_card.grid_remove()
        self._update_command_preview()

    def _on_always_berserk_toggle(self) -> None:
        if self.var_berserk.get():
            self.var_rule_berserk.set(False)
        self._update_command_preview()

    def _on_rule_berserk_toggle(self) -> None:
        if self.var_rule_berserk.get():
            self.var_berserk.set(False)
        self._update_command_preview()

    def _fetch_public_arenas(self) -> None:
        self.btn_fetch_arenas.configure(state=tk.DISABLED)
        self.lbl_arena_fetch_status.configure(text="Fetching public Lichess arenas...")

        def _worker() -> None:
            try:
                tournaments = fetch_public_tournaments()
                self.after(0, lambda t=tournaments: self._on_arenas_fetched(t, None))
            except Exception as exc:
                self.after(0, lambda e=str(exc): self._on_arenas_fetched([], e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_arenas_fetched(self, tournaments: List[LichessTournament], error: Optional[str]) -> None:
        self.btn_fetch_arenas.configure(state=tk.NORMAL)
        if error:
            self.lbl_arena_fetch_status.configure(text=f"Fetch failed: {error[:60]}")
            self._append_log("error", f"[Arena] Failed to fetch public tournaments: {error}\n")
            return

        self._arena_tournaments = tournaments
        self._arena_label_map = {}
        labels = []
        for t in tournaments:
            lbl = t.format_label()
            self._arena_label_map[lbl] = t
            labels.append(lbl)

        self.cmb_arena_tournament["values"] = labels
        if labels:
            self.var_arena_selected.set(labels[0])
            self._on_arena_tournament_selected()
            self.lbl_arena_fetch_status.configure(text=f"Found {len(labels)} standard arenas")
        else:
            self.var_arena_selected.set("")
            self.lbl_arena_fetch_status.configure(text="No upcoming/live standard arenas found")

    def _on_arena_tournament_selected(self, _event=None) -> None:
        lbl = self.var_arena_selected.get()
        t = self._arena_label_map.get(lbl)
        if t is None:
            return
        self.var_arena_url.set(t.url)
        self.var_arena_name.set(t.full_name)
        self.var_xephyr_url.set(t.url)
        self.var_time.set(str(t.clock_limit))
        self.var_increment.set(str(t.clock_increment))
        self.var_arena_auto_join.set(True)
        if t.status == "created":
            self.var_arena_join_at.set(t.start_local_hhmm)
        else:
            self.var_arena_join_at.set("")
        self._update_command_preview()

    def _open_arena_in_xephyr(self, on_done=None) -> None:
        url = self.var_arena_url.get().strip() or "https://lichess.org/tournament"
        cfg = self._collect_config()
        cfg.save()
        cmd = build_xephyr_cmd("open-url", cfg, url_override=url)
        self._append_log("system", f"\n=== Opening Arena in Xephyr ===\n$ {format_command(cmd)}\n")

        def _after() -> None:
            self.after(200, self._refresh_xephyr_badge)
            if on_done is not None:
                self.after(2500, on_done)

        run_oneshot_command(
            cmd=cmd,
            task_name="xephyr open-url",
            event_queue=self.event_queue,
            on_done=_after,
        )

    def _reset_engine_overrides(self) -> None:
        self.var_difficulty.set("")
        self.var_quickness.set("")
        self.var_mouse_quickness.set("")
        self.var_target_rating.set("Default")
        self.var_reeval_order.set("Default")
        self.var_breadth_bonus.set("")
        self.var_opening_fast_path.set(False)
        self._update_command_preview()

    def _bind_preview_traces(self) -> None:
        tracked = [
            self.var_xephyr_display,
            self.var_xephyr_size,
            self.var_xephyr_browser,
            self.var_xephyr_url,
            self.var_xephyr_profile_dir,
            self.var_xephyr_glamor,
            self.var_xephyr_mute_audio,
            self.var_use_xephyr,
            self.var_play_profile,
            self.var_time,
            self.var_increment,
            self.var_games,
            self.var_arena,
            self.var_berserk,
            self.var_rule_berserk,
            self.var_rule_berserk_gap,
            self.var_rule_berserk_opp_factor,
            self.var_arena_auto_join,
            self.var_arena_join_at,
            self.var_arena_max_games,
            self.var_arena_url,
            self.var_arena_name,
            self.var_auto_start,
            self.var_difficulty,
            self.var_quickness,
            self.var_mouse_quickness,
            self.var_target_rating,
            self.var_opening_fast_path,
            self.var_reeval_order,
            self.var_breadth_bonus,
            self.var_log_level,
            self.var_verbose,
            self.var_sounds_enabled,
            self.var_calib_profile,
            self.var_calib_site,
            self.var_calib_interval,
            self.var_calib_fresh,
            self.var_calib_no_record,
            self.var_calib_no_visualise,
            self.var_calib_replay,
            self.var_offline_dir,
            self.var_offline_extract_all,
            self.var_offline_visualise,
            self.var_debug_interval,
            self.var_debug_offline,
        ]
        for v in tracked:
            v.trace_add("write", lambda *_args: self._update_command_preview())

        # Live parameter sync while Play (main.py) is running: immediate for
        # toggles/dropdowns, lightly debounced for numeric entry fields.
        for v in (
            self.var_target_rating,
            self.var_reeval_order,
            self.var_opening_fast_path,
            self.var_log_level,
            self.var_verbose,
            self.var_sounds_enabled,
        ):
            v.trace_add("write", lambda *_args: self._schedule_live_param_push(delay_ms=0))
        for v in (
            self.var_difficulty,
            self.var_quickness,
            self.var_mouse_quickness,
            self.var_breadth_bonus,
        ):
            v.trace_add("write", lambda *_args: self._schedule_live_param_push(delay_ms=250))

    def _schedule_live_param_push(self, delay_ms: int = 250) -> None:
        if not (self.proc.is_running and self.proc.task_name == "Play (main.py)"):
            return
        if self._live_push_after_id is not None:
            try:
                self.after_cancel(self._live_push_after_id)
            except Exception:
                pass
            self._live_push_after_id = None
        if delay_ms <= 0:
            self._push_live_params()
        else:
            self._live_push_after_id = self.after(delay_ms, self._push_live_params)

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

        rating_raw = self.var_target_rating.get().strip()
        target_rating = None if (not rating_raw or rating_raw == "Default") else int(rating_raw)
        return {
            "difficulty": _opt_int(self.var_difficulty.get(), "Difficulty", positive=True),
            "quickness": _opt_float(self.var_quickness.get(), "Quickness", positive=True),
            "mouse_quickness": _opt_float(self.var_mouse_quickness.get(), "Mouse quickness", positive=True),
            "target_rating": target_rating,
            "reeval_order": self.var_reeval_order.get().strip() or None,
            "midgame_breadth_bonus": _opt_int(self.var_breadth_bonus.get(), "Breadth bonus"),
            "opening_book_fast_path": bool(self.var_opening_fast_path.get()),
            "log_level": self.var_log_level.get().strip() or None,
            "verbose": bool(self.var_verbose.get()),
            "sounds_enabled": bool(self.var_sounds_enabled.get()),
        }

    def _push_live_params(self) -> None:
        self._live_push_after_id = None
        if not (self.proc.is_running and self.proc.task_name == "Play (main.py)"):
            return
        try:
            payload = self._build_live_params_payload()
        except ValueError as exc:
            self.lbl_live_params.configure(
                text=f"⚠ Live sync paused ({exc})",
                fg=COLORS["amber"],
            )
            return
        line = json.dumps({"type": "update_params", "params": payload})
        if self.proc.send_line(line):
            self.lbl_live_params.configure(
                text="● Live sync active — changes sent to running engine",
                fg=COLORS["green"],
            )

    def _get_chrome_profile_dirs(self) -> List[str]:
        pdir = self.var_xephyr_profile_dir.get().strip()
        return [pdir] if pdir else []

    def _on_tab_changed(self, _event=None) -> None:
        if self.notebook.index(self.notebook.select()) == 3:
            self.tab_history.refresh()
        self._update_command_preview()

    def _update_command_preview(self) -> None:
        try:
            cfg = self._collect_config()
            tab_idx = self.notebook.index(self.notebook.select())
            if tab_idx == 0:
                cmd, env = build_play_cmd(self.python_exe, cfg)
                self.var_preview.set(format_command(cmd, env))
            elif tab_idx == 1:
                cmd = build_xephyr_cmd("start", cfg)
                self.var_preview.set(format_command(cmd))
            elif tab_idx == 2:
                cmd, env = build_live_calibrator_cmd(self.python_exe, cfg)
                self.var_preview.set(format_command(cmd, env))
            else:
                self.var_preview.set("Local history: logs/game_history.jsonl + read-only Chrome History (zero network)")
        except ValueError as exc:
            self.var_preview.set(f"Invalid option: {exc}")

    # ------------------------------------------------------------------
    # Actions: Xephyr & Managed Tasks
    # ------------------------------------------------------------------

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
            on_done=lambda: self.after(200, self._refresh_xephyr_badge),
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
            messagebox.showwarning("Task Already Running", f"Stop '{self.proc.task_name}' before starting '{task_name}'.")
            return
        if warn_xephyr and self.var_use_xephyr.get():
            disp = normalize_display(self.var_xephyr_display.get())
            if not is_xephyr_running(disp):
                proceed = messagebox.askyesno(
                    "Xephyr Not Running",
                    f"Xephyr on DISPLAY={disp} does not appear to be running.\n\n"
                    "Start the task anyway? (You can click 'Start Xephyr' in the top bar first.)",
                )
                if not proceed:
                    return

        self._collect_config().save()
        self._append_log("system", f"\n=== Starting {task_name} ===\n$ {format_command(cmd, env)}\n")
        try:
            self.proc.start(cmd=cmd, task_name=task_name, env_overrides=env, stdin_pipe=stdin_pipe)
        except Exception as exc:
            self._append_log("error", f"[GUI] Could not start {task_name}: {exc}\n")
            messagebox.showerror("Launch Failed", str(exc))
            return
        self._set_running_ui(True, task_name)

    def _start_play(self) -> None:
        try:
            cfg = self._collect_config()
            cmd, env = build_play_cmd(self.python_exe, cfg)
        except ValueError as exc:
            messagebox.showerror("Invalid Configuration", str(exc))
            return
        env = dict(env)
        env["HCP_LIVE_CONTROL"] = "1"
        self._launch_managed_task("Play (main.py)", cmd, env, warn_xephyr=True, stdin_pipe=True)

    def _start_live_calibrator(self) -> None:
        try:
            cfg = self._collect_config()
            cmd, env = build_live_calibrator_cmd(self.python_exe, cfg)
        except ValueError as exc:
            messagebox.showerror("Invalid Configuration", str(exc))
            return
        warn_xephyr = not bool(cfg.calib_replay_path)
        self._launch_managed_task("Live Calibrator", cmd, env, warn_xephyr=warn_xephyr)

    def _start_offline_fitter(self) -> None:
        try:
            cfg = self._collect_config()
            cmd, env = build_offline_fitter_cmd(self.python_exe, cfg)
        except ValueError as exc:
            messagebox.showerror("Invalid Configuration", str(exc))
            return
        self._launch_managed_task("Offline Fitter", cmd, env, warn_xephyr=False)

    def _start_readback_test(self) -> None:
        try:
            cfg = self._collect_config()
            cmd, env = build_readback_test_cmd(self.python_exe, cfg)
        except ValueError as exc:
            messagebox.showerror("Invalid Configuration", str(exc))
            return
        self._launch_managed_task("Readback Test", cmd, env, warn_xephyr=False)

    def _start_debug(self) -> None:
        try:
            cfg = self._collect_config()
            cmd, env = build_debug_cmd(self.python_exe, cfg)
        except ValueError as exc:
            messagebox.showerror("Invalid Configuration", str(exc))
            return
        self._launch_managed_task("Debug Mode", cmd, env, warn_xephyr=not cfg.debug_offline)

    def _stop_active_task(self) -> None:
        if not self.proc.stop():
            self._set_running_ui(False, "")

    def _set_running_ui(self, running: bool, task_name: str) -> None:
        start_state = tk.DISABLED if running else tk.NORMAL
        stop_state = tk.NORMAL if running else tk.DISABLED

        for btn in (
            self.btn_start_bot,
            self.btn_start_live_calib,
            self.btn_offline_fit,
            self.btn_readback,
            self.btn_debug,
        ):
            btn.configure(state=start_state)

        for btn in (self.btn_header_stop, self.btn_stop_bot, self.btn_stop_live_calib):
            btn.configure(state=stop_state)

        if running:
            self.lbl_task_status.configure(text=f"● Running: {task_name}", fg=COLORS["green"])
            if task_name == "Play (main.py)":
                self.lbl_live_params.configure(
                    text="● Live sync active — edits here apply immediately",
                    fg=COLORS["green"],
                )
            else:
                self.lbl_live_params.configure(
                    text="Edits here apply live once Play (main.py) is running",
                    fg=COLORS["muted"],
                )
        else:
            self.lbl_task_status.configure(text="○ Idle", fg=COLORS["muted"])
            self.lbl_live_params.configure(
                text="Edits here apply live once Play (main.py) is running",
                fg=COLORS["muted"],
            )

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
        self.after(60, self._poll_events)

    def _refresh_xephyr_badge(self) -> None:
        disp = normalize_display(self.var_xephyr_display.get())
        running = is_xephyr_running(disp)
        self._xephyr_running = running
        if running:
            self.lbl_xephyr_status.configure(text=f"● Xephyr {disp} Running", fg=COLORS["green"])
            self.btn_header_xephyr.configure(text="Stop Xephyr", style="Danger.TButton")
        else:
            self.lbl_xephyr_status.configure(text=f"○ Xephyr {disp} Stopped", fg=COLORS["muted"])
            self.btn_header_xephyr.configure(text="Start Xephyr", style="Accent.TButton")

    def _poll_xephyr_status(self) -> None:
        self._refresh_xephyr_badge()
        self.after(2000, self._poll_xephyr_status)

    def _append_log(self, tag: str, text: str) -> None:
        self.txt_console.configure(state=tk.NORMAL)
        self.txt_console.insert(tk.END, text, tag)
        # Keep console bounded (~5000 lines) so long sessions stay snappy
        line_count = int(self.txt_console.index("end-1c").split(".")[0])
        if line_count > 5000:
            self.txt_console.delete("1.0", f"{line_count - 4000}.0")
        if self.var_autoscroll.get():
            self.txt_console.see(tk.END)
        self.txt_console.configure(state=tk.DISABLED)

    def _clear_log(self) -> None:
        self.txt_console.configure(state=tk.NORMAL)
        self.txt_console.delete("1.0", tk.END)
        self.txt_console.configure(state=tk.DISABLED)

    def _copy_log(self) -> None:
        content = self.txt_console.get("1.0", tk.END)
        self.clipboard_clear()
        self.clipboard_append(content)

    def _copy_preview(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.var_preview.get())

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
        chosen = filedialog.askdirectory(title="Select Browser Profile Directory")
        if chosen:
            self.var_xephyr_profile_dir.set(chosen)

    def _browse_offline_dir(self) -> None:
        initial = str(REPO_ROOT / "auto_calibration" / "offline_screenshots")
        chosen = filedialog.askdirectory(title="Select Offline Screenshots Directory", initialdir=initial)
        if chosen:
            self.var_offline_dir.set(chosen)

    def _browse_replay(self) -> None:
        initial = str(REPO_ROOT / "auto_calibration" / "recordings")
        chosen = filedialog.askopenfilename(
            title="Select Recording (.mkv)",
            initialdir=initial if Path(initial).is_dir() else str(REPO_ROOT),
            filetypes=[("Matroska Video", "*.mkv"), ("All Files", "*.*")],
        )
        if chosen:
            self.var_calib_replay.set(chosen)

    def _on_close(self) -> None:
        self._collect_config().save()
        if self.proc.is_running:
            confirm = messagebox.askyesno(
                "Task Still Running",
                f"'{self.proc.task_name}' is still running.\n\nStop it and exit the launcher?",
            )
            if not confirm:
                return
            self.proc.stop(graceful_timeout=3.0)
        self.destroy()


def main() -> None:
    app = HumanChessLauncherApp()
    app.mainloop()


if __name__ == "__main__":
    main()
