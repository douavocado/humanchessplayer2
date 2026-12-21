"""Tkinter GUI for the human-likeness diagnostic, simulator, and off-policy tools.

Run:  venv/bin/python -m cheat_detection.gui

Tabs:
- **Diagnostic**: profile a Lichess or Chess.com account (or local PGN) against
  a human baseline, or view any saved report with z-score overview and
  per-feature distribution drill-downs.
- **Sessions (Real Games)**: slice real bot games from `logs/game_history.jsonl`
  by session, date, site, or git commit (`analyze session`).
- **Off-Policy & Suite**: run teacher-forcing replay on real human games
  (`analyze replay`) or the fast position Monte Carlo regression suite
  (`analyze suite`).
- **Simulation**: configure self-play or human-seeded branch rollouts
  (`simulation.run --seed-pgn`) and hand finished PGNs straight to Diagnostic.
- **Guide**: built-in plain-English quick start and metric glossary.
"""

from __future__ import annotations

import glob
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from common.platform_compat import process_group_popen_kwargs, terminate_process_group
from common.window_icon import apply_window_icon

from .analyze import parse_tc_seconds
from .config import AnalysisConfig  # noqa: E402
from .fetch_session import parse_iso_timestamp
from .orchestrate import DiagnosticSpec, run_diagnostic, save_result  # noqa: E402
from .pgn_loader import TimeControlMismatchError
from .position_suite import DEFAULT_SUITE_PATH
from .report import FEATURE_META  # noqa: E402

_HERE = os.path.dirname(__file__)
_BASELINES_DIR = os.path.join(_HERE, "baselines")
_RUNS_DIR = os.path.join(_HERE, "runs")

_GUIDE_TEXT = """\
CHEAT DETECTION & HUMANNESS DIAGNOSTIC — QUICK GUIDE
====================================================

1. WHICH TAB SHOULD I USE?
--------------------------
• Diagnostic (View Results / Run Account Check)
    Use this to inspect any saved report JSON (use the "Recent report" dropdown
    at the top!) OR to fetch & score a live Lichess / Chess.com account (or a
    local PGN) against a human rating-band baseline.

• Sessions (Real Games)
    Use this right after playing live games with the bot. It reads
    logs/game_history.jsonl, exports the exact games from your recent sessions
    or a specific git commit, and scores them against real humans. Click
    "View in Diagnostic tab →" when done to see the chart & histograms.

• Off-Policy & Suite
    - Off-Policy Replay: feeds real human-vs-human positions + real clocks to
      the bot and compares the bot's move & think time directly against the
      actual human move on the exact same positions (eliminates self-play bias).
    - Position Suite: fast (~10–20s) Monte Carlo regression check on specific
      tricky positions (like winning-position traps & sharp tactics).

• Simulation
    Runs closed-loop bot-vs-bot games (optionally branched from real human
    middlegames via "Human-seed PGN") and hands the finished PGN to Diagnostic.


2. HOW TO READ THE DIAGNOSTIC RESULTS
-------------------------------------
• Overall divergence (mean |z|)
    Average distance from the human mean across all features, in units of
    human game-to-game standard deviation (σ).
      < 1.0  : within normal human variation
      1.0–2.0: noticeably distinguishable
      > 2.0  : strongly distinguishable

• Feature table columns
    - Human m±sd : mean and game-to-game std of real humans in that rating band.
    - Bot        : your bot's average across the analysed games.
    - z          : (Bot - Human mean) / Human std. Red rows have |z| >= 2.
    - p (Welch)  : two-sample t-test p-value (only decides flags if Test = Welch).
    - σ ratio    : Bot game-to-game std / Human std. Amber rows (var p < 0.05)
                   mean the bot is un-humanly consistent (ratio < 1) or erratic
                   (ratio > 1) from game to game.

• Distribution drill-down (click any row!)
    Clicking a feature in the table replaces the bar chart with a histogram of
    real human per-game values (blue) overlaid with your bot's per-game values
    (orange). Click "⟵ Overview" to return to the z-score bar chart.

• Baseline vs. Dispersion JSON
    - Baseline JSON   : pooled per-game stats for a human rating band
                        (e.g. bullet_1plus0_2500_2800.json).
    - Dispersion JSON : between-player spread (how much real individual human
                        accounts differ from each other). Used by outlier_check
                        in Sessions & Off-Policy tabs; target mean|player_z| ~0.8.


3. COMMON WORKFLOWS
-------------------
A) Inspect results from a previous run:
   Diagnostic tab → pick a file from "Recent report" (or click "Open report...")
   → click any feature row to inspect its distribution.

B) Audit live games you just played on the current commit:
   Sessions tab → set "Last N sessions" (or paste a Commit SHA) → Run session
   audit → click "View in Diagnostic tab →".

C) Test an engine tweak before running a full 50-game sim:
   1. Off-Policy & Suite tab → "Run position suite" (~10s sanity check).
   2. Off-Policy & Suite tab → "Run off-policy replay" (20–60 units).
   3. Simulation tab → run 50 full games → "Analyze in Diagnostic tab →".

See cheat_detection/GUI_GUIDE.md and cheat_detection/README.md for CLI equivalents.
"""


def _discover_json_files(directory: str, *, include_dispersion: bool) -> list[str]:
    """Return sorted JSON filenames in ``directory`` matching the role."""
    if not os.path.isdir(directory):
        return []
    out: list[str] = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".json"):
            continue
        is_disp = name.startswith("dispersion_")
        if is_disp == include_dispersion:
            out.append(os.path.join(directory, name))
    return out


def _discover_recent_reports(runs_dir: str, limit: int = 25) -> list[str]:
    """Return newest report JSON paths under ``cheat_detection/runs/``."""
    if not os.path.isdir(runs_dir):
        return []
    matches = glob.glob(os.path.join(runs_dir, "**", "*report*.json"), recursive=True)
    matches.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return matches[:limit]


def _short_label(path: str, base_dir: str) -> str:
    try:
        rel = os.path.relpath(path, base_dir)
        return rel if not rel.startswith("..") else os.path.basename(path)
    except ValueError:
        return os.path.basename(path)


class DiagnosticGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Bot Human-Likeness Diagnostic")
        self.root.geometry("1260x820")
        self._configure_styles()
        self.q: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.last_result = None
        self.sim_proc: subprocess.Popen | None = None
        self.sess_proc: subprocess.Popen | None = None
        self.off_proc: subprocess.Popen | None = None
        self.sess_report_json: str = ""
        self.off_report_json: str = ""
        self._recent_map: dict[str, str] = {}
        self._baseline_map: dict[str, str] = {}
        self._disp_map: dict[str, str] = {}

        self._refresh_preset_maps()

        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True)
        self.nb = nb
        self.tab_diag = ttk.Frame(nb)
        self.tab_sess = ttk.Frame(nb)
        self.tab_off = ttk.Frame(nb)
        self.tab_sim = ttk.Frame(nb)
        self.tab_guide = ttk.Frame(nb)
        nb.add(self.tab_diag, text="Diagnostic")
        nb.add(self.tab_sess, text="Sessions (Real Games)")
        nb.add(self.tab_off, text="Off-Policy & Suite")
        nb.add(self.tab_sim, text="Simulation")
        nb.add(self.tab_guide, text="Guide")

        self._build_inputs()
        self._build_body()
        self._build_session_tab()
        self._build_offpolicy_tab()
        self._build_sim_tab()
        self._build_guide_tab()
        self.root.after(120, self._drain_queue)

    def _configure_styles(self) -> None:
        """Set explicit Treeview row height so rows never overlap on Linux/HiDPI."""
        style = ttk.Style(self.root)
        try:
            linespace = tkfont.nametofont("TkDefaultFont").metrics("linespace")
        except tk.TclError:
            linespace = 16
        rowheight = max(26, linespace + 10)
        style.configure("Diag.Treeview", rowheight=rowheight)
        style.configure("Diag.Treeview.Heading", padding=(4, 4))

    def _refresh_preset_maps(self) -> None:
        self._baseline_map = {
            os.path.basename(p): p
            for p in _discover_json_files(_BASELINES_DIR, include_dispersion=False)
        }
        self._disp_map = {
            os.path.basename(p): p
            for p in _discover_json_files(_BASELINES_DIR, include_dispersion=True)
        }
        self._recent_map = {
            _short_label(p, _RUNS_DIR): p
            for p in _discover_recent_reports(_RUNS_DIR)
        }

    def _resolve_baseline(self, val: str) -> str:
        s = val.strip()
        return self._baseline_map.get(s, s)

    def _resolve_dispersion(self, val: str) -> str:
        s = val.strip()
        return self._disp_map.get(s, s)

    def _add_banner(self, parent: ttk.Frame, text: str) -> None:
        ttk.Label(
            parent, text=text, foreground="#555", wraplength=1100, justify="left"
        ).pack(anchor="w", padx=10, pady=(6, 2))

    # --------------------------------------------------------- diagnostic tab
    def _build_inputs(self):
        self._add_banner(
            self.tab_diag,
            "Compare a Lichess/Chess.com account or local PGN against a human baseline, "
            "or open any saved report below. Click a row in the table to inspect its histogram.",
        )

        # Quick-view bar for recent reports
        qbar = ttk.Frame(self.tab_diag)
        qbar.pack(fill="x", padx=8, pady=(2, 2))
        ttk.Label(qbar, text="Recent report:").pack(side="left", padx=(2, 4))
        self.v_recent = tk.StringVar(value="")
        self.cb_recent = ttk.Combobox(
            qbar, textvariable=self.v_recent, width=48, state="readonly",
            values=list(self._recent_map.keys()),
        )
        self.cb_recent.pack(side="left")
        self.cb_recent.bind("<<ComboboxSelected>>", self._on_recent_selected)
        ttk.Button(qbar, text="Refresh", width=8,
                   command=self._refresh_recent_dropdown).pack(side="left", padx=4)
        ttk.Button(qbar, text="Open report JSON...",
                   command=self._open_report).pack(side="left", padx=4)
        ttk.Button(qbar, text="Save report...",
                   command=self._save_report).pack(side="left", padx=4)

        f = ttk.LabelFrame(self.tab_diag, text="Run New Diagnostic", padding=8)
        f.pack(fill="x", padx=8, pady=(2, 4))

        default_base = (
            "bullet_1plus0_2500_2800.json"
            if "bullet_1plus0_2500_2800.json" in self._baseline_map
            else next(iter(self._baseline_map), os.path.join(_BASELINES_DIR, "bullet_1plus0_2300_plus.json"))
        )

        self.v_user = tk.StringVar(value="JXu2019")
        self.v_site = tk.StringVar(value="lichess")
        self.v_since = tk.StringVar(value="")
        self.v_until = tk.StringVar(value="")
        self.v_rmin = tk.StringVar(value="2500")
        self.v_rmax = tk.StringVar(value="2800")
        self.v_perf = tk.StringVar(value="bullet")
        self.v_tc = tk.StringVar(value="60+0")
        self.v_baseline = tk.StringVar(value=default_base)
        self.v_corpus = tk.StringVar(
            value=os.path.join(_HERE, "corpora", "bullet_1plus0_2300_plus.pgn")
        )
        self.v_botpgn = tk.StringVar(value="")
        self.v_botmax = tk.StringVar(value="150")
        self.v_basemax = tk.StringVar(value="")
        self.v_depth = tk.StringVar(value="10")
        self.v_multipv = tk.StringVar(value="5")
        self.v_workers = tk.StringVar(value="4")
        self.v_test = tk.StringVar(value="effect-size")
        self.v_alpha = tk.StringVar(value="0.05")
        self.v_oppmin = tk.StringVar(value="")
        self.v_oppmax = tk.StringVar(value="")
        self.v_diffmin = tk.StringVar(value="")
        self.v_diffmax = tk.StringVar(value="")

        # Row 0: Source (Account + Site + optional local PGN)
        r0 = ttk.Frame(f)
        r0.pack(fill="x", pady=2)
        ttk.Label(r0, text="Account", width=10).pack(side="left")
        ttk.Entry(r0, textvariable=self.v_user, width=18).pack(side="left")
        ttk.Label(r0, text="  Site").pack(side="left")
        ttk.Combobox(
            r0, textvariable=self.v_site, width=10, state="readonly",
            values=["lichess", "chess_com"],
        ).pack(side="left", padx=(4, 0))
        ttk.Label(r0, text="  Local PGN (optional)").pack(side="left")
        ttk.Entry(r0, textvariable=self.v_botpgn, width=32).pack(side="left", padx=(4, 0))
        ttk.Button(
            r0, text="...", width=3,
            command=lambda: self._pick(self.v_botpgn, [("PGN", "*.pgn")]),
        ).pack(side="left", padx=2)

        # Row 1: Baseline preset + TC + Games
        r1 = ttk.Frame(f)
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="Baseline", width=10).pack(side="left")
        ttk.Combobox(
            r1, textvariable=self.v_baseline, width=32,
            values=list(self._baseline_map.keys()),
        ).pack(side="left")
        ttk.Button(
            r1, text="...", width=3,
            command=lambda: self._pick(self.v_baseline, [("JSON", "*.json")]),
        ).pack(side="left", padx=2)
        ttk.Label(r1, text="  Speed").pack(side="left")
        ttk.Combobox(
            r1, textvariable=self.v_perf, width=9, state="readonly",
            values=["bullet", "blitz", "rapid", "classical"],
        ).pack(side="left", padx=(3, 0))
        ttk.Label(r1, text="  TC").pack(side="left")
        ttk.Entry(r1, textvariable=self.v_tc, width=7).pack(side="left", padx=(3, 0))
        ttk.Label(r1, text="  Max games").pack(side="left")
        ttk.Entry(r1, textvariable=self.v_botmax, width=5).pack(side="left", padx=(3, 0))
        ttk.Label(r1, text="  Workers").pack(side="left")
        ttk.Entry(r1, textvariable=self.v_workers, width=4).pack(side="left", padx=(3, 0))

        # Collapsible Advanced & Filters frame (hidden by default)
        self._adv_open = False
        self.adv_frame = ttk.Frame(f)

        ra1 = ttk.Frame(self.adv_frame)
        ra1.pack(fill="x", pady=2)
        ttk.Label(ra1, text="Since").pack(side="left")
        ttk.Entry(ra1, textvariable=self.v_since, width=11).pack(side="left", padx=(3, 6))
        ttk.Label(ra1, text="Until").pack(side="left")
        ttk.Entry(ra1, textvariable=self.v_until, width=11).pack(side="left", padx=(3, 8))
        ttk.Label(ra1, text="Rating band").pack(side="left")
        ttk.Entry(ra1, textvariable=self.v_rmin, width=5).pack(side="left", padx=(3, 1))
        ttk.Label(ra1, text="-").pack(side="left")
        ttk.Entry(ra1, textvariable=self.v_rmax, width=5).pack(side="left", padx=(1, 8))
        for lbl, var, w in [("Depth", self.v_depth, 4), ("MultiPV", self.v_multipv, 4),
                            ("Base cap", self.v_basemax, 5)]:
            ttk.Label(ra1, text=lbl).pack(side="left", padx=(4, 2))
            ttk.Entry(ra1, textvariable=var, width=w).pack(side="left")
        ttk.Label(ra1, text="  Test").pack(side="left")
        ttk.Combobox(
            ra1, textvariable=self.v_test, width=11, state="readonly",
            values=["effect-size", "Welch t-test"],
        ).pack(side="left", padx=(3, 4))
        ttk.Label(ra1, text="α").pack(side="left")
        ttk.Entry(ra1, textvariable=self.v_alpha, width=5).pack(side="left", padx=(2, 0))

        ra2 = ttk.Frame(self.adv_frame)
        ra2.pack(fill="x", pady=2)
        ttk.Label(ra2, text="Corpus PGN").pack(side="left")
        ttk.Entry(ra2, textvariable=self.v_corpus, width=36).pack(side="left", padx=(4, 2))
        ttk.Button(
            ra2, text="...", width=3,
            command=lambda: self._pick(self.v_corpus, [("PGN", "*.pgn")]),
        ).pack(side="left", padx=(0, 8))
        ttk.Label(ra2, text="Opp Elo").pack(side="left")
        ttk.Entry(ra2, textvariable=self.v_oppmin, width=5).pack(side="left", padx=(3, 1))
        ttk.Label(ra2, text="-").pack(side="left")
        ttk.Entry(ra2, textvariable=self.v_oppmax, width=5).pack(side="left", padx=(1, 8))
        ttk.Label(ra2, text="Elo diff").pack(side="left")
        ttk.Entry(ra2, textvariable=self.v_diffmin, width=5).pack(side="left", padx=(3, 1))
        ttk.Label(ra2, text="-").pack(side="left")
        ttk.Entry(ra2, textvariable=self.v_diffmax, width=5).pack(side="left", padx=(1, 0))

        # Action row
        btns = ttk.Frame(f)
        btns.pack(fill="x", pady=(6, 0))
        self.run_btn = ttk.Button(btns, text="Run diagnostic", command=self._on_run)
        self.run_btn.pack(side="left", padx=(0, 6))
        self.adv_btn = ttk.Button(
            btns, text="Advanced & Filters ▸", command=self._toggle_advanced
        )
        self.adv_btn.pack(side="left", padx=4)
        self.phase_lbl = ttk.Label(btns, text="idle", foreground="#888")
        self.phase_lbl.pack(side="left", padx=12)

    def _toggle_advanced(self):
        self._adv_open = not self._adv_open
        if self._adv_open:
            self.adv_frame.pack(fill="x", pady=(4, 0))
            self.adv_btn.configure(text="Advanced & Filters ▾")
        else:
            self.adv_frame.pack_forget()
            self.adv_btn.configure(text="Advanced & Filters ▸")

    def _refresh_recent_dropdown(self):
        self._refresh_preset_maps()
        self.cb_recent.configure(values=list(self._recent_map.keys()))

    def _on_recent_selected(self, _event=None):
        key = self.v_recent.get()
        path = self._recent_map.get(key)
        if path:
            self._load_report_to_diag(path)

    def _pick(self, var, types, initialdir: str | None = None):
        path = filedialog.askopenfilename(
            initialdir=initialdir or _HERE,
            filetypes=types + [("All", "*.*")],
        )
        if path:
            var.set(path)

    # ------------------------------------------------------------------ body
    def _build_body(self):
        body = ttk.PanedWindow(self.tab_diag, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=4)

        left = ttk.Frame(body)
        body.add(left, weight=5)
        self.verdict = ttk.Label(left, text="", font=("TkDefaultFont", 10, "bold"),
                                 wraplength=560, justify="left")
        self.verdict.pack(anchor="w")
        chart_bar = ttk.Frame(left)
        chart_bar.pack(anchor="w", pady=(2, 0))
        ttk.Button(chart_bar, text="⟵ Overview",
                   command=self._show_overview).pack(side="left")
        self.chart_hint = ttk.Label(
            chart_bar, foreground="#888",
            text="  click a feature in the table to see its distribution",
        )
        self.chart_hint.pack(side="left")
        self.fig = Figure(figsize=(5.4, 5.2), dpi=96)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._draw_empty()

        right = ttk.Frame(body)
        body.add(right, weight=6)
        tree_wrap = ttk.Frame(right)
        tree_wrap.pack(fill="both", expand=True)
        tree_wrap.rowconfigure(0, weight=1)
        tree_wrap.columnconfigure(0, weight=1)

        cols = ("feature", "human", "bot", "z", "p", "vratio", "vp")
        self.tree = ttk.Treeview(
            tree_wrap, columns=cols, show="headings", height=16, style="Diag.Treeview"
        )
        col_specs = [
            ("feature", "Feature", 190, 140, True, "w"),
            ("human", "Human m±sd", 105, 95, False, "e"),
            ("bot", "Bot", 68, 60, False, "e"),
            ("z", "z", 54, 48, False, "e"),
            ("p", "p (Welch)", 72, 65, False, "e"),
            ("vratio", "σ ratio", 58, 52, False, "e"),
            ("vp", "var p", 64, 58, False, "e"),
        ]
        for c, txt, w, mw, stretch, anchor in col_specs:
            self.tree.heading(c, text=txt, anchor=anchor)
            self.tree.column(c, width=w, minwidth=mw, stretch=stretch, anchor=anchor)

        ysb = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree.yview)
        xsb = ttk.Scrollbar(tree_wrap, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        self.tree.bind("<<TreeviewSelect>>", self._on_feature_select)

        logf = ttk.LabelFrame(self.tab_diag, text="Log", padding=4)
        logf.pack(fill="x", padx=8, pady=(0, 8))
        self.log = tk.Text(logf, height=6, wrap="word")
        self.log.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        sb.pack(side="right", fill="y")
        self.log.configure(yscrollcommand=sb.set)

    def _draw_empty(self):
        self.ax.clear()
        self.ax.text(
            0.5, 0.5,
            "Pick a Recent report above, or click Run diagnostic",
            ha="center", va="center", color="#888",
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.draw()

    # ------------------------------------------------------------ session tab
    def _build_session_tab(self):
        t = self.tab_sess
        self._add_banner(
            t,
            "Audit real bot games recorded in logs/game_history.jsonl. Slice by recent sessions, "
            "git commit SHA, date, or platform (Lichess / Chess.com) without mixing old configs.",
        )
        f = ttk.LabelFrame(t, text="Session Slice", padding=8)
        f.pack(fill="x", padx=8, pady=(4, 4))

        default_base = (
            "bullet_1plus0_2500_2800.json"
            if "bullet_1plus0_2500_2800.json" in self._baseline_map
            else next(iter(self._baseline_map), "")
        )
        default_disp = (
            "dispersion_2500_2800.json"
            if "dispersion_2500_2800.json" in self._disp_map
            else next(iter(self._disp_map), "")
        )

        self.se_last = tk.StringVar(value="3")
        self.se_ids = tk.StringVar(value="")
        self.se_commit = tk.StringVar(value="")
        self.se_site = tk.StringVar(value="all")
        self.se_tc = tk.StringVar(value="60+0")
        self.se_ccuser = tk.StringVar(value="")
        self.se_since = tk.StringVar(value="")
        self.se_until = tk.StringVar(value="")
        self.se_workers = tk.StringVar(value="4")
        self.se_baseline = tk.StringVar(value=default_base)
        self.se_dispersion = tk.StringVar(value=default_disp)

        r0 = ttk.Frame(f)
        r0.pack(fill="x", pady=2)
        ttk.Label(r0, text="Last N sessions").pack(side="left", padx=(2, 3))
        ttk.Entry(r0, textvariable=self.se_last, width=5).pack(side="left")
        ttk.Label(r0, text="  Commit SHA").pack(side="left")
        ttk.Entry(r0, textvariable=self.se_commit, width=10).pack(side="left", padx=(3, 0))
        ttk.Label(r0, text="  Session ID(s)").pack(side="left")
        ttk.Entry(r0, textvariable=self.se_ids, width=26).pack(side="left", padx=(3, 0))
        ttk.Label(r0, text="  Site").pack(side="left")
        ttk.Combobox(
            r0, textvariable=self.se_site, width=10, state="readonly",
            values=["all", "lichess", "chess_com"],
        ).pack(side="left", padx=(3, 0))

        r1 = ttk.Frame(f)
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="TC").pack(side="left", padx=(2, 3))
        ttk.Entry(r1, textvariable=self.se_tc, width=7).pack(side="left")
        ttk.Label(r1, text="  Since").pack(side="left")
        ttk.Entry(r1, textvariable=self.se_since, width=11).pack(side="left", padx=(3, 0))
        ttk.Label(r1, text="  Until").pack(side="left")
        ttk.Entry(r1, textvariable=self.se_until, width=11).pack(side="left", padx=(3, 0))
        ttk.Label(r1, text="  Chess.com user").pack(side="left")
        ttk.Entry(r1, textvariable=self.se_ccuser, width=16).pack(side="left", padx=(3, 0))
        ttk.Label(r1, text="  Workers").pack(side="left")
        ttk.Entry(r1, textvariable=self.se_workers, width=4).pack(side="left", padx=(3, 0))

        r2 = ttk.Frame(f)
        r2.pack(fill="x", pady=2)
        ttk.Label(r2, text="Baseline").pack(side="left", padx=(2, 3))
        ttk.Combobox(
            r2, textvariable=self.se_baseline, width=32,
            values=list(self._baseline_map.keys()),
        ).pack(side="left")
        ttk.Button(
            r2, text="...", width=3,
            command=lambda: self._pick(self.se_baseline, [("JSON", "*.json")], _BASELINES_DIR),
        ).pack(side="left", padx=2)
        ttk.Label(r2, text="  Dispersion").pack(side="left")
        ttk.Combobox(
            r2, textvariable=self.se_dispersion, width=28,
            values=list(self._disp_map.keys()),
        ).pack(side="left", padx=(3, 0))
        ttk.Button(
            r2, text="...", width=3,
            command=lambda: self._pick(self.se_dispersion, [("JSON", "*.json")], _BASELINES_DIR),
        ).pack(side="left", padx=2)

        btns = ttk.Frame(t)
        btns.pack(anchor="w", padx=8, pady=4)
        self.sess_run_btn = ttk.Button(btns, text="Run session audit", command=self._on_sess_run)
        self.sess_run_btn.pack(side="left", padx=4)
        self.sess_stop_btn = ttk.Button(btns, text="Stop", state="disabled", command=self._on_sess_stop)
        self.sess_stop_btn.pack(side="left", padx=4)
        self.sess_open_btn = ttk.Button(
            btns, text="View in Diagnostic tab →", state="disabled",
            command=lambda: self._load_report_to_diag(self.sess_report_json),
        )
        self.sess_open_btn.pack(side="left", padx=12)
        self.sess_status = ttk.Label(btns, text="idle", foreground="#888")
        self.sess_status.pack(side="left", padx=8)

        logf = ttk.LabelFrame(t, text="Session audit output", padding=4)
        logf.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.sess_log = tk.Text(logf, height=22, wrap="word")
        self.sess_log.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(logf, command=self.sess_log.yview)
        sb.pack(side="right", fill="y")
        self.sess_log.configure(yscrollcommand=sb.set)

    def _session_cmd(self) -> tuple[list[str], str]:
        workdir = os.path.join(_RUNS_DIR, "gui_session")
        out_json = os.path.join(workdir, "session_report.json")
        out_md = os.path.join(workdir, "session_report.md")
        argv = [
            sys.executable, "-u", "-m", "cheat_detection.analyze", "session",
            "--tc", self.se_tc.get().strip() or "60+0",
            "--site", self.se_site.get(),
            "--baseline", self._resolve_baseline(self.se_baseline.get()),
            "--workers", str(int(self.se_workers.get() or 1)),
            "--workdir", workdir,
            "--out-json", out_json,
            "--out-md", out_md,
        ]
        disp = self._resolve_dispersion(self.se_dispersion.get())
        if disp:
            argv += ["--dispersion", disp]
        if self.se_last.get().strip():
            argv += ["--last-sessions", str(int(self.se_last.get().strip()))]
        for sid in self.se_ids.get().strip().split():
            argv += ["--session", sid]
        if self.se_commit.get().strip():
            argv += ["--commit", self.se_commit.get().strip()]
        if self.se_since.get().strip():
            argv += ["--since", self.se_since.get().strip()]
        if self.se_until.get().strip():
            argv += ["--until", self.se_until.get().strip()]
        if self.se_ccuser.get().strip():
            argv += ["--chesscom-user", self.se_ccuser.get().strip()]
        return argv, out_json

    def _on_sess_run(self):
        if self.sess_proc and self.sess_proc.poll() is None:
            messagebox.showinfo("Busy", "A session audit is already running.")
            return
        try:
            argv, out_json = self._session_cmd()
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return
        self.sess_report_json = out_json
        self.sess_log.delete("1.0", "end")
        self.q.put(("sesslog", "$ " + " ".join(argv[3:])))
        self.sess_run_btn.configure(state="disabled")
        self.sess_stop_btn.configure(state="normal")
        self.sess_open_btn.configure(state="disabled")
        self.sess_status.configure(text="running...")
        self.sess_proc = subprocess.Popen(
            argv, cwd=os.path.dirname(_HERE),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, **process_group_popen_kwargs(),
        )

        def pump(proc):
            for line in proc.stdout:
                self.q.put(("sesslog", line.rstrip("\n")))
            self.q.put(("sessdone", proc.wait()))

        threading.Thread(target=pump, args=(self.sess_proc,), daemon=True).start()

    def _on_sess_stop(self):
        if self.sess_proc and self.sess_proc.poll() is None:
            terminate_process_group(self.sess_proc)
            self.q.put(("sesslog", "[stopped by user]"))

    # ------------------------------------------------- off-policy & suite tab
    def _build_offpolicy_tab(self):
        t = self.tab_off
        self._add_banner(
            t,
            "Test the bot on real human positions without self-play drift: run a fast ~10s "
            "Position Suite sanity check, or a paired Off-Policy Replay on human-vs-human games.",
        )

        default_base = (
            "bullet_1plus0_2500_2800.json"
            if "bullet_1plus0_2500_2800.json" in self._baseline_map
            else next(iter(self._baseline_map), "")
        )
        default_disp = (
            "dispersion_2500_2800.json"
            if "dispersion_2500_2800.json" in self._disp_map
            else next(iter(self._disp_map), "")
        )

        rf = ttk.LabelFrame(t, text="Off-Policy Replay (Teacher Forcing)", padding=8)
        rf.pack(fill="x", padx=8, pady=(4, 4))
        self.op_pgn = tk.StringVar(
            value=os.path.join(_HERE, "corpora", "bullet_1plus0_2300_plus.pgn")
        )
        self.op_rmin = tk.StringVar(value="2500")
        self.op_rmax = tk.StringVar(value="2800")
        self.op_tc = tk.StringVar(value="60+0")
        self.op_units = tk.StringVar(value="20")
        self.op_workers = tk.StringVar(value="4")
        self.op_seed = tk.StringVar(value="1")
        self.op_from_jsonl = tk.StringVar(value="")
        self.op_baseline = tk.StringVar(value=default_base)
        self.op_dispersion = tk.StringVar(value=default_disp)

        r0 = ttk.Frame(rf)
        r0.pack(fill="x", pady=2)
        ttk.Label(r0, text="Corpus PGN", width=11).pack(side="left")
        ttk.Entry(r0, textvariable=self.op_pgn, width=54).pack(side="left")
        ttk.Button(
            r0, text="...", width=3,
            command=lambda: self._pick(self.op_pgn, [("PGN", "*.pgn")]),
        ).pack(side="left", padx=2)

        r1 = ttk.Frame(rf)
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="Elo", width=11).pack(side="left")
        ttk.Entry(r1, textvariable=self.op_rmin, width=5).pack(side="left")
        ttk.Label(r1, text="-").pack(side="left")
        ttk.Entry(r1, textvariable=self.op_rmax, width=5).pack(side="left")
        for lbl, var, w in [("TC", self.op_tc, 6), ("Units", self.op_units, 5),
                            ("Workers", self.op_workers, 4), ("Seed", self.op_seed, 5)]:
            ttk.Label(r1, text=f"  {lbl}").pack(side="left")
            ttk.Entry(r1, textvariable=var, width=w).pack(side="left", padx=(3, 0))
        ttk.Label(r1, text="  Saved JSONL").pack(side="left")
        ttk.Entry(r1, textvariable=self.op_from_jsonl, width=20).pack(side="left", padx=(3, 0))
        ttk.Button(
            r1, text="...", width=3,
            command=lambda: self._pick(self.op_from_jsonl, [("JSONL", "*.jsonl")], _RUNS_DIR),
        ).pack(side="left", padx=2)

        r2 = ttk.Frame(rf)
        r2.pack(fill="x", pady=2)
        ttk.Label(r2, text="Baseline", width=11).pack(side="left")
        ttk.Combobox(
            r2, textvariable=self.op_baseline, width=32,
            values=list(self._baseline_map.keys()),
        ).pack(side="left")
        ttk.Label(r2, text="  Dispersion").pack(side="left")
        ttk.Combobox(
            r2, textvariable=self.op_dispersion, width=28,
            values=list(self._disp_map.keys()),
        ).pack(side="left", padx=(3, 0))

        sf = ttk.LabelFrame(t, text="Curated Position Monte Carlo Suite (~10–20s)", padding=8)
        sf.pack(fill="x", padx=8, pady=4)
        self.su_path = tk.StringVar(value=DEFAULT_SUITE_PATH)
        self.su_draws = tk.StringVar(value="10")
        self.su_tc = tk.StringVar(value="60+0")
        sr = ttk.Frame(sf)
        sr.pack(fill="x")
        ttk.Label(sr, text="Suite JSON", width=11).pack(side="left")
        ttk.Entry(sr, textvariable=self.su_path, width=48).pack(side="left")
        ttk.Button(
            sr, text="...", width=3,
            command=lambda: self._pick(self.su_path, [("JSON", "*.json")]),
        ).pack(side="left", padx=2)
        ttk.Label(sr, text="  Draws").pack(side="left")
        ttk.Entry(sr, textvariable=self.su_draws, width=4).pack(side="left", padx=(3, 0))
        ttk.Label(sr, text="  TC").pack(side="left")
        ttk.Entry(sr, textvariable=self.su_tc, width=6).pack(side="left", padx=(3, 0))

        btns = ttk.Frame(t)
        btns.pack(anchor="w", padx=8, pady=4)
        self.su_run_btn = ttk.Button(btns, text="Run position suite", command=self._on_suite_run)
        self.su_run_btn.pack(side="left", padx=4)
        self.op_run_btn = ttk.Button(btns, text="Run off-policy replay", command=self._on_replay_run)
        self.op_run_btn.pack(side="left", padx=4)
        self.off_stop_btn = ttk.Button(btns, text="Stop", state="disabled", command=self._on_off_stop)
        self.off_stop_btn.pack(side="left", padx=4)
        self.off_open_btn = ttk.Button(
            btns, text="View baseline report in Diagnostic →", state="disabled",
            command=lambda: self._load_report_to_diag(self.off_report_json),
        )
        self.off_open_btn.pack(side="left", padx=10)
        self.off_status = ttk.Label(btns, text="idle", foreground="#888")
        self.off_status.pack(side="left", padx=8)

        logf = ttk.LabelFrame(t, text="Off-policy / Suite output", padding=4)
        logf.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.off_log = tk.Text(logf, height=18, wrap="word")
        self.off_log.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(logf, command=self.off_log.yview)
        sb.pack(side="right", fill="y")
        self.off_log.configure(yscrollcommand=sb.set)

    def _replay_cmd(self) -> tuple[list[str], str]:
        workdir = os.path.join(_RUNS_DIR, "gui_offpolicy")
        out_json = os.path.join(workdir, "replay_report.json")
        out_jsonl = os.path.join(workdir, "replays.jsonl")
        argv = [
            sys.executable, "-u", "-m", "cheat_detection.analyze", "replay",
            "--tc", self.op_tc.get().strip() or "60+0",
            "--max-units", str(int(self.op_units.get())),
            "--workers", str(int(self.op_workers.get() or 1)),
            "--seed", str(int(self.op_seed.get() or 1)),
            "--out-json", out_json,
        ]
        from_jsonl = self.op_from_jsonl.get().strip()
        if from_jsonl:
            argv += ["--from-jsonl", from_jsonl]
        else:
            argv += [
                "--pgn", self.op_pgn.get().strip(),
                "--rating", str(int(self.op_rmin.get())), str(int(self.op_rmax.get())),
                "--out-jsonl", out_jsonl,
            ]
        base = self._resolve_baseline(self.op_baseline.get())
        if base:
            argv += ["--baseline", base]
        disp = self._resolve_dispersion(self.op_dispersion.get())
        if disp:
            argv += ["--dispersion", disp]
        return argv, out_json

    def _suite_cmd(self) -> list[str]:
        return [
            sys.executable, "-u", "-m", "cheat_detection.analyze", "suite",
            "--suite", self.su_path.get().strip() or DEFAULT_SUITE_PATH,
            "--draws", str(int(self.su_draws.get() or 10)),
            "--tc", self.su_tc.get().strip() or "60+0",
        ]

    def _start_off_proc(self, argv: list[str], report_json: str = ""):
        if self.off_proc and self.off_proc.poll() is None:
            messagebox.showinfo("Busy", "An off-policy or suite job is already running.")
            return
        self.off_report_json = report_json
        self.off_log.delete("1.0", "end")
        self.q.put(("offlog", "$ " + " ".join(argv[3:])))
        self.op_run_btn.configure(state="disabled")
        self.su_run_btn.configure(state="disabled")
        self.off_stop_btn.configure(state="normal")
        self.off_open_btn.configure(state="disabled")
        self.off_status.configure(text="running...")
        self.off_proc = subprocess.Popen(
            argv, cwd=os.path.dirname(_HERE),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, **process_group_popen_kwargs(),
        )

        def pump(proc):
            for line in proc.stdout:
                self.q.put(("offlog", line.rstrip("\n")))
            self.q.put(("offdone", proc.wait()))

        threading.Thread(target=pump, args=(self.off_proc,), daemon=True).start()

    def _on_replay_run(self):
        try:
            argv, out_json = self._replay_cmd()
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return
        self._start_off_proc(argv, report_json=out_json)

    def _on_suite_run(self):
        try:
            argv = self._suite_cmd()
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return
        self._start_off_proc(argv, report_json="")

    def _on_off_stop(self):
        if self.off_proc and self.off_proc.poll() is None:
            terminate_process_group(self.off_proc)
            self.q.put(("offlog", "[stopped by user]"))

    # ---------------------------------------------------------- simulation tab
    def _build_sim_tab(self):
        from common.constants import DIFFICULTY, MOUSE_QUICKNESS, QUICKNESS

        t = self.tab_sim
        self._add_banner(
            t,
            "Run closed-loop bot-vs-bot games (from move 1, or branched from real human "
            "middlegames via Human-seed PGN), then hand the finished PGN to Diagnostic.",
        )

        gen = ttk.LabelFrame(t, text="Match", padding=8)
        gen.pack(fill="x", padx=8, pady=(4, 4))
        self.s_games = tk.StringVar(value="20")
        self.s_tc = tk.StringVar(value="60+0")
        self.s_seed = tk.StringVar(value="0")
        self.s_workers = tk.StringVar(value="5")
        self.s_sides = tk.StringVar(value="alternate")
        self.s_out = tk.StringVar(value="")
        self.s_full = tk.BooleanVar(value=True)
        self.s_seedpgn = tk.StringVar(value="")
        self.s_seedrmin = tk.StringVar(value="2500")
        self.s_seedrmax = tk.StringVar(value="2800")
        self.s_bplymin = tk.StringVar(value="16")
        self.s_bplymax = tk.StringVar(value="36")

        row = ttk.Frame(gen)
        row.pack(anchor="w")
        for lbl, var, w in [("Games", self.s_games, 6), ("TC", self.s_tc, 7),
                            ("Seed", self.s_seed, 7), ("Workers", self.s_workers, 5)]:
            ttk.Label(row, text=lbl).pack(side="left", padx=(6, 2))
            ttk.Entry(row, textvariable=var, width=w).pack(side="left")
        ttk.Label(row, text="Sides").pack(side="left", padx=(8, 2))
        ttk.Combobox(
            row, textvariable=self.s_sides, width=10, state="readonly",
            values=["fixed", "alternate"],
        ).pack(side="left")
        ttk.Checkbutton(
            row, text="Simulate full (no adjudication)", variable=self.s_full
        ).pack(side="left", padx=(10, 0))

        row2 = ttk.Frame(gen)
        row2.pack(anchor="w", fill="x", pady=(4, 0))
        ttk.Label(row2, text="Output PGN (blank = auto)").pack(side="left", padx=(6, 2))
        ttk.Entry(row2, textvariable=self.s_out, width=48).pack(side="left")
        ttk.Label(row2, foreground="#888",
                  text="  keep workers ≲ cores/3").pack(side="left")

        row3 = ttk.Frame(gen)
        row3.pack(anchor="w", fill="x", pady=(4, 0))
        ttk.Label(row3, text="Human-seed PGN (optional)").pack(side="left", padx=(6, 2))
        ttk.Entry(row3, textvariable=self.s_seedpgn, width=36).pack(side="left")
        ttk.Button(
            row3, text="...", width=3,
            command=lambda: self._pick(self.s_seedpgn, [("PGN", "*.pgn")]),
        ).pack(side="left", padx=2)
        ttk.Label(row3, text="Elo").pack(side="left", padx=(6, 2))
        ttk.Entry(row3, textvariable=self.s_seedrmin, width=5).pack(side="left")
        ttk.Label(row3, text="-").pack(side="left")
        ttk.Entry(row3, textvariable=self.s_seedrmax, width=5).pack(side="left")
        ttk.Label(row3, text="Branch ply").pack(side="left", padx=(6, 2))
        ttk.Entry(row3, textvariable=self.s_bplymin, width=4).pack(side="left")
        ttk.Label(row3, text="-").pack(side="left")
        ttk.Entry(row3, textvariable=self.s_bplymax, width=4).pack(side="left")

        bots = ttk.Frame(t)
        bots.pack(fill="x", padx=8, pady=4)
        self.s_bot = {}
        defaults = {"name": ("SimBotWhite", "SimBotBlack"), "rating": ("2550", "2550"),
                    "difficulty": ("", ""), "quickness": ("", ""), "mouse": ("", "")}
        hints = {"difficulty": f"blank = {DIFFICULTY}",
                 "quickness": f"blank = {QUICKNESS}",
                 "mouse": f"blank = {MOUSE_QUICKNESS}"}
        for i, tag in enumerate(("a", "b")):
            lf = ttk.LabelFrame(
                bots, padding=8,
                text=f"Bot {tag.upper()}" + (" (white when sides=fixed)" if tag == "a" else ""),
            )
            lf.pack(side="left", fill="both", expand=True, padx=(0 if i == 0 else 8, 0))
            self.s_bot[tag] = {}
            for r, field in enumerate(("name", "rating", "difficulty", "quickness", "mouse")):
                var = tk.StringVar(value=defaults[field][i])
                self.s_bot[tag][field] = var
                ttk.Label(lf, text=field.capitalize()).grid(row=r, column=0, sticky="w", padx=2, pady=1)
                ttk.Entry(lf, textvariable=var, width=14).grid(row=r, column=1, sticky="w", padx=2, pady=1)
                if field in hints:
                    ttk.Label(lf, text=hints[field], foreground="#888").grid(
                        row=r, column=2, sticky="w", padx=4
                    )

        btns = ttk.Frame(t)
        btns.pack(anchor="w", padx=8, pady=4)
        self.sim_run_btn = ttk.Button(btns, text="Run simulation", command=self._on_sim_run)
        self.sim_run_btn.pack(side="left", padx=4)
        self.sim_stop_btn = ttk.Button(btns, text="Stop", state="disabled", command=self._on_sim_stop)
        self.sim_stop_btn.pack(side="left", padx=4)
        self.sim_analyze_btn = ttk.Button(
            btns, text="Analyze in Diagnostic tab →", state="disabled",
            command=self._sim_to_diagnostic,
        )
        self.sim_analyze_btn.pack(side="left", padx=12)
        self.sim_status = ttk.Label(btns, text="idle", foreground="#888")
        self.sim_status.pack(side="left", padx=12)

        logf = ttk.LabelFrame(t, text="Simulation log", padding=4)
        logf.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.sim_log = tk.Text(logf, height=16, wrap="word")
        self.sim_log.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(logf, command=self.sim_log.yview)
        sb.pack(side="right", fill="y")
        self.sim_log.configure(yscrollcommand=sb.set)

    def _sim_cmd(self) -> tuple[list[str], str]:
        tc = self.s_tc.get().strip()
        seed = int(self.s_seed.get())
        out = self.s_out.get().strip() or os.path.join(
            os.path.dirname(_HERE), "simulation", "games",
            f"gui_{tc.replace('+', 'plus')}_seed{seed}.pgn",
        )
        argv = [
            sys.executable, "-u", "-m", "simulation.run", "--plain",
            "--games", str(int(self.s_games.get())),
            "--tc", tc, "--seed", str(seed),
            "--workers", str(int(self.s_workers.get())),
            "--sides", self.s_sides.get(), "--out", out,
        ]
        if self.s_full.get():
            argv.append("--simulate-full")
        seed_pgn = self.s_seedpgn.get().strip()
        if seed_pgn:
            argv += [
                "--seed-pgn", seed_pgn,
                "--seed-rating", str(int(self.s_seedrmin.get())), str(int(self.s_seedrmax.get())),
                "--branch-ply", str(int(self.s_bplymin.get())), str(int(self.s_bplymax.get())),
            ]
        for tag in ("a", "b"):
            for field, flag in [("name", "name"), ("rating", "rating"),
                                ("difficulty", "difficulty"),
                                ("quickness", "quickness"), ("mouse", "mouse")]:
                v = self.s_bot[tag][field].get().strip()
                if v:
                    argv += [f"--{tag}-{flag}", v]
        return argv, out

    def _on_sim_run(self):
        if self.sim_proc and self.sim_proc.poll() is None:
            messagebox.showinfo("Busy", "A simulation is already running.")
            return
        try:
            argv, out = self._sim_cmd()
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return
        self.sim_out_path = out
        self.sim_log.delete("1.0", "end")
        self.q.put(("simlog", "$ " + " ".join(argv[3:])))
        self.sim_run_btn.configure(state="disabled")
        self.sim_stop_btn.configure(state="normal")
        self.sim_analyze_btn.configure(state="disabled")
        self.sim_status.configure(text="running...")
        self.sim_proc = subprocess.Popen(
            argv, cwd=os.path.dirname(_HERE),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, **process_group_popen_kwargs(),
        )

        def pump(proc):
            for line in proc.stdout:
                self.q.put(("simlog", line.rstrip("\n")))
            self.q.put(("simdone", proc.wait()))

        threading.Thread(target=pump, args=(self.sim_proc,), daemon=True).start()

    def _on_sim_stop(self):
        if self.sim_proc and self.sim_proc.poll() is None:
            terminate_process_group(self.sim_proc)
            self.q.put(("simlog", "[stopped by user]"))

    def _sim_to_diagnostic(self):
        self.v_botpgn.set(self.sim_out_path)
        self.v_user.set(self.s_bot["a"]["name"].get().strip() or "SimBotWhite")
        self.nb.select(self.tab_diag)
        self._log("Loaded simulation PGN into Local PGN; account set to bot A.")

    # --------------------------------------------------------------- guide tab
    def _build_guide_tab(self):
        t = self.tab_guide
        txt = tk.Text(t, wrap="word", padx=14, pady=12, font=("TkFixedFont", 10))
        txt.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(t, command=txt.yview)
        sb.pack(side="right", fill="y")
        txt.configure(yscrollcommand=sb.set)
        txt.insert("1.0", _GUIDE_TEXT)
        txt.configure(state="disabled")

    # ------------------------------------------------------------- run/thread
    def _log(self, msg: str):
        self.q.put(("log", msg))

    def _cfg(self) -> AnalysisConfig:
        cfg = AnalysisConfig()
        cfg.depth = int(self.v_depth.get())
        cfg.multipv = int(self.v_multipv.get())
        cfg.workers = int(self.v_workers.get() or 1)
        cfg.test_mode = "welch" if self.v_test.get() == "Welch t-test" else "effect_size"
        cfg.flag_pvalue = float(self.v_alpha.get())
        cfg.initial_time = parse_tc_seconds(self.v_tc.get().strip() or "60+0")
        return cfg

    def _on_run(self):
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Busy", "A diagnostic is already running.")
            return

        def band(vmin, vmax):
            a = vmin.get().strip().replace("−", "-")
            b = vmax.get().strip().replace("−", "-")
            if not a and not b:
                return None
            return (int(a) if a else -9999, int(b) if b else 9999)

        try:
            since = parse_iso_timestamp(self.v_since.get()) if self.v_since.get().strip() else None
            until = parse_iso_timestamp(self.v_until.get()) if self.v_until.get().strip() else None
            spec = DiagnosticSpec(
                username=self.v_user.get().strip(),
                rating_band=(int(self.v_rmin.get()), int(self.v_rmax.get())),
                site=self.v_site.get(),
                perf=self.v_perf.get(),
                time_control=self.v_tc.get().strip() or None,
                bot_pgn=self.v_botpgn.get().strip() or None,
                baseline_path=self._resolve_baseline(self.v_baseline.get()),
                corpus_pgn=self.v_corpus.get().strip() or None,
                bot_max_games=int(self.v_botmax.get()),
                baseline_max_games=int(self.v_basemax.get()) if self.v_basemax.get() else None,
                fetch_max_games=int(self.v_botmax.get()),
                since=since,
                until=until,
                opponent_band=band(self.v_oppmin, self.v_oppmax),
                diff_range=band(self.v_diffmin, self.v_diffmax),
            )
            if spec.time_control:
                from .fetch_lichess import parse_time_control

                parse_time_control(spec.time_control)
            cfg = self._cfg()
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return

        self.run_btn.configure(state="disabled")
        self.log.delete("1.0", "end")

        def work():
            try:
                result = run_diagnostic(
                    cfg, spec, _RUNS_DIR,
                    on_log=lambda m: self.q.put(("log", m)),
                    on_progress=lambda n: self.q.put(("progress", n)),
                    on_phase=lambda p: self.q.put(("phase", p)),
                )
                self.q.put(("done", result))
            except TimeControlMismatchError as e:
                self.q.put(("error", str(e)))
            except Exception as e:
                self.q.put(("error", f"{type(e).__name__}: {e}"))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _drain_queue(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self.log.insert("end", payload + "\n")
                    self.log.see("end")
                elif kind == "progress":
                    self.phase_lbl.configure(text=f"analysing game {payload}...")
                elif kind == "phase":
                    self.phase_lbl.configure(text=f"phase: {payload}")
                elif kind == "error":
                    self.run_btn.configure(state="normal")
                    self.phase_lbl.configure(text="error")
                    messagebox.showerror("Diagnostic failed", payload)
                elif kind == "done":
                    self.run_btn.configure(state="normal")
                    self.phase_lbl.configure(text="done")
                    self.last_result = payload
                    self._render(payload.report)
                    self._refresh_recent_dropdown()
                elif kind == "simlog":
                    self.sim_log.insert("end", payload + "\n")
                    self.sim_log.see("end")
                    if payload.startswith("[progress]"):
                        self.sim_status.configure(text=payload[len("[progress] "):])
                elif kind == "simdone":
                    self.sim_run_btn.configure(state="normal")
                    self.sim_stop_btn.configure(state="disabled")
                    ok = payload == 0
                    self.sim_status.configure(text="done" if ok else f"exited ({payload})")
                    if ok:
                        self.sim_analyze_btn.configure(state="normal")
                elif kind == "sesslog":
                    self.sess_log.insert("end", payload + "\n")
                    self.sess_log.see("end")
                elif kind == "sessdone":
                    self.sess_run_btn.configure(state="normal")
                    self.sess_stop_btn.configure(state="disabled")
                    ok = payload == 0
                    self.sess_status.configure(text="done" if ok else f"exited ({payload})")
                    if ok and os.path.exists(self.sess_report_json):
                        self.sess_open_btn.configure(state="normal")
                        self._refresh_recent_dropdown()
                elif kind == "offlog":
                    self.off_log.insert("end", payload + "\n")
                    self.off_log.see("end")
                elif kind == "offdone":
                    self.op_run_btn.configure(state="normal")
                    self.su_run_btn.configure(state="normal")
                    self.off_stop_btn.configure(state="disabled")
                    ok = payload == 0
                    self.off_status.configure(text="done" if ok else f"exited ({payload})")
                    if ok and self.off_report_json and os.path.exists(self.off_report_json):
                        self.off_open_btn.configure(state="normal")
                        self._refresh_recent_dropdown()
        except queue.Empty:
            pass
        self.root.after(120, self._drain_queue)

    # -------------------------------------------------------------- rendering
    def _render(self, report: dict):
        self.current_report = report
        feats = report["features"]
        scored = [f for f in feats if f.get("zscore") is not None]
        mean_abs_z = sum(abs(f["zscore"]) for f in scored) / len(scored) if scored else 0.0
        verdict = (
            "within normal human variation" if mean_abs_z < 1
            else "noticeably distinguishable" if mean_abs_z < 2
            else "strongly distinguishable"
        )
        n_flag = sum(1 for f in feats if f.get("flagged"))
        welch = report.get("test_mode") == "welch"
        if welch:
            alpha = report.get("flag_pvalue", 0.05)
            flag_desc = f"{n_flag} feature(s) significant at p<{alpha:g} (Welch)"
        else:
            flag_desc = f"{n_flag} feature(s) beyond 2σ"
        n_vflag = sum(1 for f in feats if f.get("var_flagged"))
        self.verdict.configure(
            text=f"Overall divergence: mean |z| = {mean_abs_z:.2f}  ({verdict}); "
                 f"{flag_desc}; {n_vflag} with un-human game-to-game variance"
        )

        self._draw_overview()

        self.tree.delete(*self.tree.get_children())
        if welch:
            order = sorted(
                feats,
                key=lambda f: f.get("p_value") if f.get("p_value") is not None else 2.0,
            )
        else:
            order = sorted(
                feats,
                key=lambda f: -(abs(f["zscore"]) if f.get("zscore") is not None else -1),
            )
        for f in order:
            label = FEATURE_META.get(f["key"], (f["key"],))[0]
            hm, hs = f.get("human_mean"), f.get("human_std")
            human = f"{hm:.3f}±{hs:.3f}" if hm is not None and hs is not None else "n/a"
            bot = "n/a" if f.get("bot_value") is None else f"{f['bot_value']:.3f}"
            z = "n/a" if f.get("zscore") is None else f"{f['zscore']:.2f}"
            p = "n/a" if f.get("p_value") is None else f"{f['p_value']:.4f}"
            vr = "n/a" if f.get("var_ratio") is None else f"{f['var_ratio']:.2f}"
            vp = "n/a" if f.get("var_pvalue") is None else f"{f['var_pvalue']:.4f}"
            tag = "flag" if f.get("flagged") else "varflag" if f.get("var_flagged") else ""
            self.tree.insert("", "end", iid=f["key"],
                             values=(label, human, bot, z, p, vr, vp), tags=(tag,))
        self.tree.tag_configure("flag", background="#ffe0e0")
        self.tree.tag_configure("varflag", background="#fff2d8")

    def _draw_overview(self):
        report = getattr(self, "current_report", None)
        if not report:
            self._draw_empty()
            return
        scored = [f for f in report["features"] if f.get("zscore") is not None]
        rows = sorted(scored, key=lambda f: abs(f["zscore"]))
        labels = [FEATURE_META.get(f["key"], (f["key"],))[0] for f in rows]
        zs = [f["zscore"] for f in rows]
        colors = [
            "#d62728" if f.get("flagged")
            else "#ff7f0e" if abs(f["zscore"]) >= 1 else "#4c78a8"
            for f in rows
        ]
        self.ax.clear()
        self.ax.barh(range(len(zs)), zs, color=colors)
        self.ax.set_yticks(range(len(zs)))
        self.ax.set_yticklabels(labels, fontsize=7)
        self.ax.axvline(0, color="#333", lw=0.8)
        for x in (-2, 2):
            self.ax.axvline(x, color="#d62728", lw=0.7, ls="--", alpha=0.6)
        self.ax.set_xlabel("z-score vs human baseline  (0 = perfectly human)")
        self.ax.set_title("Divergence per feature")
        self.fig.tight_layout()
        self.canvas.draw()

    def _show_overview(self):
        for sel in self.tree.selection():
            self.tree.selection_remove(sel)
        self._draw_overview()

    def _on_feature_select(self, _event=None):
        sel = self.tree.selection()
        if sel:
            self._draw_drilldown(sel[0])

    def _draw_drilldown(self, key: str):
        report = getattr(self, "current_report", None)
        if not report:
            return
        feat = next((f for f in report["features"] if f["key"] == key), None)
        if feat is None:
            return
        label, meaning = FEATURE_META.get(key, (key, ""))
        hvals = (report.get("human_values") or {}).get(key) or []
        bvals = (report.get("bot_values") or {}).get(key) or []
        hmean, hstd = feat.get("human_mean"), feat.get("human_std")
        bval, z = feat.get("bot_value"), feat.get("zscore")
        pval = feat.get("p_value")

        self.ax.clear()
        if hvals:
            self.ax.hist(hvals, bins=30, density=True, color="#4c78a8", alpha=0.55,
                         label=f"human per-game ({len(hvals)})")
        elif hmean is not None and hstd:
            import math

            xs = [hmean + hstd * (i / 25 - 4) for i in range(201)]
            ys = [math.exp(-((x - hmean) ** 2) / (2 * hstd ** 2))
                  / (hstd * math.sqrt(2 * math.pi)) for x in xs]
            self.ax.plot(xs, ys, color="#4c78a8",
                         label="human (normal fit; rebuild baseline for histogram)")
        if bvals:
            self.ax.hist(bvals, bins=30, density=True, color="#ff7f0e", alpha=0.55,
                         label=f"bot per-game ({len(bvals)})")
        if hmean is not None:
            self.ax.axvline(hmean, color="#4c78a8", lw=1.4, ls="--", label="human mean")
            if hstd:
                for k in (-2, 2):
                    self.ax.axvline(hmean + k * hstd, color="#d62728", lw=0.8,
                                    ls=":", alpha=0.7)
        if bval is not None:
            self.ax.axvline(bval, color="#ff7f0e", lw=1.8, label="bot mean")
        ztxt = "n/a" if z is None else f"{z:+.2f}"
        ptxt = "" if pval is None else f", p = {pval:.4f}"
        self.ax.set_title(f"{label}   (z = {ztxt}{ptxt})", fontsize=10)
        self.ax.set_xlabel(meaning, fontsize=8)
        self.ax.set_ylabel("density")
        self.ax.legend(fontsize=7)
        self.fig.tight_layout()
        self.canvas.draw()

    # ---------------------------------------------------------------- io
    def _load_report_to_diag(self, path: str):
        if not path or not os.path.exists(path):
            messagebox.showinfo("No report", "Report JSON not found.")
            return
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            report = data.get("baseline_report", data)
            self._render(report)
            self.nb.select(self.tab_diag)
            self._log(f"Loaded {_short_label(path, _RUNS_DIR)}")
        except (OSError, ValueError, KeyError) as e:
            messagebox.showerror("Cannot open", str(e))

    def _open_report(self):
        path = filedialog.askopenfilename(
            initialdir=_RUNS_DIR if os.path.isdir(_RUNS_DIR) else _HERE,
            filetypes=[("JSON", "*.json"), ("All", "*.*")],
        )
        if path:
            self._load_report_to_diag(path)

    def _save_report(self):
        if not self.last_result:
            messagebox.showinfo("Nothing to save", "Run a diagnostic first.")
            return
        path = filedialog.asksaveasfilename(
            initialdir=_RUNS_DIR if os.path.isdir(_RUNS_DIR) else _HERE,
            defaultextension=".md",
            filetypes=[("Markdown", "*.md")],
        )
        if not path:
            return
        save_result(self.last_result, path, os.path.splitext(path)[0] + ".json")
        self._refresh_recent_dropdown()
        self._log(f"Saved report to {path}")


def main():
    root = tk.Tk(className="hcp-cheat-detection")
    apply_window_icon(root, "cheat_detection.png")
    DiagnosticGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
