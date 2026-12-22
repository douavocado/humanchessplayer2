"""PySide6 GUI for the human-likeness diagnostic, simulator, and off-policy tools.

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
import math
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QPixmap, QTextCursor  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from common.platform_compat import process_group_popen_kwargs, terminate_process_group  # noqa: E402
from gui.theme import COLORS, Card, CollapsibleSection, build_stylesheet, set_pill_state  # noqa: E402

from .analyze import parse_tc_seconds  # noqa: E402
from .config import AnalysisConfig  # noqa: E402
from .fetch_session import parse_iso_timestamp  # noqa: E402
from .orchestrate import DiagnosticSpec, run_diagnostic, save_result  # noqa: E402
from .pgn_loader import TimeControlMismatchError  # noqa: E402
from .position_suite import DEFAULT_SUITE_PATH  # noqa: E402
from .report import FEATURE_META  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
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
    (amber). Click "⟵ Overview" to return to the z-score bar chart.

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
   3. Simulation tab → run 50 full games → "Send PGN to Diagnostic →".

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


class _WidgetVar:
    """Thin adapter exposing `.get()` / `.set()` over Qt input widgets."""

    def __init__(self, widget: QWidget) -> None:
        self.widget = widget

    def get(self) -> Any:
        if isinstance(self.widget, QLineEdit):
            return self.widget.text()
        if isinstance(self.widget, QComboBox):
            return self.widget.currentText()
        if isinstance(self.widget, QCheckBox):
            return self.widget.isChecked()
        raise TypeError(f"Unsupported widget type: {type(self.widget)!r}")

    def set(self, value: Any) -> None:
        if isinstance(self.widget, QLineEdit):
            self.widget.setText("" if value is None else str(value))
        elif isinstance(self.widget, QComboBox):
            text = "" if value is None else str(value)
            idx = self.widget.findText(text)
            if idx >= 0:
                self.widget.setCurrentIndex(idx)
            elif self.widget.isEditable():
                self.widget.setCurrentText(text)
        elif isinstance(self.widget, QCheckBox):
            self.widget.setChecked(bool(value))
        else:
            raise TypeError(f"Unsupported widget type: {type(self.widget)!r}")


def _field_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("FieldLabel")
    return lbl


def _make_line_edit(
    value: str = "",
    *,
    placeholder: str = "",
    fixed_width: Optional[int] = None,
    min_width: Optional[int] = None,
) -> tuple[QLineEdit, _WidgetVar]:
    edit = QLineEdit(value)
    if placeholder:
        edit.setPlaceholderText(placeholder)
    if fixed_width is not None:
        edit.setFixedWidth(fixed_width)
    if min_width is not None:
        edit.setMinimumWidth(min_width)
    return edit, _WidgetVar(edit)


def _make_combo(
    values: list[str],
    value: str = "",
    *,
    editable: bool = False,
    fixed_width: Optional[int] = None,
    min_width: Optional[int] = None,
) -> tuple[QComboBox, _WidgetVar]:
    cb = QComboBox()
    cb.setEditable(editable)
    cb.addItems(values)
    var = _WidgetVar(cb)
    if value:
        var.set(value)
    if fixed_width is not None:
        cb.setFixedWidth(fixed_width)
    if min_width is not None:
        cb.setMinimumWidth(min_width)
    return cb, var


def _make_checkbox(text: str, checked: bool = False) -> tuple[QCheckBox, _WidgetVar]:
    chk = QCheckBox(text)
    chk.setChecked(checked)
    return chk, _WidgetVar(chk)


def _make_tip_banner(text: str) -> QFrame:
    frame = QFrame()
    frame.setObjectName("TipBanner")
    lay = QHBoxLayout(frame)
    lay.setContentsMargins(12, 8, 12, 8)
    lbl = QLabel(text)
    lbl.setObjectName("MutedLabel")
    lbl.setWordWrap(True)
    lay.addWidget(lbl)
    return frame


def _make_console(min_height: int = 120) -> QPlainTextEdit:
    txt = QPlainTextEdit()
    txt.setObjectName("ConsoleView")
    txt.setReadOnly(True)
    txt.setMinimumHeight(min_height)
    return txt


def _make_browse_btn(callback) -> QPushButton:
    btn = QPushButton("...")
    btn.setObjectName("SmallButton")
    btn.setFixedWidth(32)
    btn.clicked.connect(callback)
    return btn


def _wrap_scroll(content: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidget(content)
    return scroll


class DiagnosticGUI(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Cheat Detection & Simulator")
        self.resize(1340, 880)
        self.setMinimumSize(1020, 700)

        icon_path = REPO_ROOT / "assets" / "icons" / "cheat_detection.png"
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.q: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.last_result = None
        self.current_report: dict | None = None
        self.sim_proc: subprocess.Popen | None = None
        self.sess_proc: subprocess.Popen | None = None
        self.off_proc: subprocess.Popen | None = None
        self.sim_out_path: str = ""
        self.sess_report_json: str = ""
        self.off_report_json: str = ""
        self._recent_map: dict[str, str] = {}
        self._baseline_map: dict[str, str] = {}
        self._disp_map: dict[str, str] = {}

        self._refresh_preset_maps()
        self._build_layout()

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._drain_queue)
        self._poll_timer.start(100)

    # -------------------------------------------------------------- presets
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

    def _default_baseline(self) -> str:
        if "bullet_1plus0_2500_2800.json" in self._baseline_map:
            return "bullet_1plus0_2500_2800.json"
        return next(iter(self._baseline_map), os.path.join(_BASELINES_DIR, "bullet_1plus0_2300_plus.json"))

    def _default_dispersion(self) -> str:
        if "dispersion_2500_2800.json" in self._disp_map:
            return "dispersion_2500_2800.json"
        return next(iter(self._disp_map), "")

    # --------------------------------------------------------------- layout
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

        self.nb = QTabWidget()
        self.tab_diag = QWidget()
        self.tab_sess = QWidget()
        self.tab_off = QWidget()
        self.tab_sim = QWidget()
        self.tab_guide = QWidget()

        self._build_diag_tab()
        self._build_session_tab()
        self._build_offpolicy_tab()
        self._build_sim_tab()
        self._build_guide_tab()

        self.nb.addTab(self.tab_diag, "Diagnostic")
        self.nb.addTab(self.tab_sess, "Sessions (Real Games)")
        self.nb.addTab(self.tab_off, "Off-Policy && Suite")
        self.nb.addTab(self.tab_sim, "Simulation")
        self.nb.addTab(self.tab_guide, "Guide")

        body_lay.addWidget(self.nb, 1)
        root.addWidget(body, 1)

    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("HeaderBar")
        lay = QHBoxLayout(header)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(10)

        icon_path = REPO_ROOT / "assets" / "icons" / "cheat_detection.png"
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
        lbl_title = QLabel("Cheat Detection & Simulator")
        lbl_title.setObjectName("AppTitle")
        lbl_sub = QLabel(
            "Bot human-likeness diagnostic, session audits, off-policy replay & self-play simulator"
        )
        lbl_sub.setObjectName("AppSubtitle")
        title_col.addWidget(lbl_title)
        title_col.addWidget(lbl_sub)
        lay.addLayout(title_col, 1)

        self.header_status_pill = QLabel()
        self.header_status_pill.setObjectName("StatusPill")
        set_pill_state(self.header_status_pill, "○ Idle", "muted")
        lay.addWidget(self.header_status_pill)

        return header

    def _update_header_pill(self) -> None:
        running = []
        if self.worker and self.worker.is_alive():
            running.append("Diagnostic")
        if self.sess_proc and self.sess_proc.poll() is None:
            running.append("Session")
        if self.off_proc and self.off_proc.poll() is None:
            running.append("Off-Policy / Suite")
        if self.sim_proc and self.sim_proc.poll() is None:
            running.append("Simulation")
        if running:
            set_pill_state(self.header_status_pill, f"● Running: {', '.join(running)}", "green")
        else:
            set_pill_state(self.header_status_pill, "○ Idle", "muted")

    # ------------------------------------------------------- diagnostic tab
    def _build_diag_tab(self) -> None:
        outer = QVBoxLayout(self.tab_diag)
        outer.setContentsMargins(2, 6, 2, 2)
        outer.setSpacing(8)

        outer.addWidget(
            _make_tip_banner(
                "Compare a Lichess/Chess.com account or local PGN against a human baseline, "
                "or open any saved report below. Click a row in the table to inspect its histogram."
            )
        )

        # Quick-view bar for recent reports
        qbar = QHBoxLayout()
        qbar.setContentsMargins(2, 0, 2, 0)
        qbar.setSpacing(6)
        qbar.addWidget(_field_label("Recent report:"))
        self.cb_recent, self.v_recent = _make_combo(
            list(self._recent_map.keys()), editable=False, min_width=360
        )
        self.cb_recent.setCurrentIndex(-1)
        self.cb_recent.activated.connect(self._on_recent_selected)
        qbar.addWidget(self.cb_recent, 1)

        btn_refresh = QPushButton("Refresh")
        btn_refresh.setObjectName("SmallButton")
        btn_refresh.clicked.connect(self._refresh_recent_dropdown)
        qbar.addWidget(btn_refresh)

        btn_open = QPushButton("Open report JSON...")
        btn_open.setObjectName("SmallButton")
        btn_open.clicked.connect(self._open_report)
        qbar.addWidget(btn_open)

        btn_save = QPushButton("Save report...")
        btn_save.setObjectName("SmallButton")
        btn_save.clicked.connect(self._save_report)
        qbar.addWidget(btn_save)
        outer.addLayout(qbar)

        # Run New Diagnostic card
        self.phase_lbl = QLabel()
        self.phase_lbl.setObjectName("StatusPill")
        set_pill_state(self.phase_lbl, "idle", "muted")

        self.run_btn = QPushButton("Run diagnostic")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self._on_run)

        right_controls = QWidget()
        rc_lay = QHBoxLayout(right_controls)
        rc_lay.setContentsMargins(0, 0, 0, 0)
        rc_lay.setSpacing(8)
        rc_lay.addWidget(self.phase_lbl)
        rc_lay.addWidget(self.run_btn)

        cfg_card = Card("Run New Diagnostic", right_widget=right_controls)
        outer.addWidget(cfg_card)

        default_base = self._default_baseline()

        edt_user, self.v_user = _make_line_edit("JXu2019", min_width=140)
        cb_site, self.v_site = _make_combo(["lichess", "chess_com"], "lichess", fixed_width=110)
        edt_botpgn, self.v_botpgn = _make_line_edit("", placeholder="Optional local PGN path", min_width=240)
        cb_base, self.v_baseline = _make_combo(
            list(self._baseline_map.keys()), default_base, editable=True, min_width=250
        )
        cb_perf, self.v_perf = _make_combo(
            ["bullet", "blitz", "rapid", "classical"], "bullet", fixed_width=100
        )
        edt_tc, self.v_tc = _make_line_edit("60+0", fixed_width=70)
        edt_botmax, self.v_botmax = _make_line_edit("150", fixed_width=64)
        edt_workers, self.v_workers = _make_line_edit("4", fixed_width=52)

        # Row 0: Source
        r0 = QHBoxLayout()
        r0.setSpacing(8)
        r0.addWidget(_field_label("Account"))
        r0.addWidget(edt_user)
        r0.addWidget(_field_label("Site"))
        r0.addWidget(cb_site)
        r0.addWidget(_field_label("Local PGN"))
        r0.addWidget(edt_botpgn, 1)
        r0.addWidget(_make_browse_btn(lambda: self._pick(self.v_botpgn, "PGN Files (*.pgn)")))
        cfg_card.body.addLayout(r0)

        # Row 1: Baseline & speed
        r1 = QHBoxLayout()
        r1.setSpacing(8)
        r1.addWidget(_field_label("Baseline"))
        r1.addWidget(cb_base, 1)
        r1.addWidget(
            _make_browse_btn(lambda: self._pick(self.v_baseline, "JSON Files (*.json)", _BASELINES_DIR))
        )
        r1.addWidget(_field_label("Speed"))
        r1.addWidget(cb_perf)
        r1.addWidget(_field_label("TC"))
        r1.addWidget(edt_tc)
        r1.addWidget(_field_label("Max games"))
        r1.addWidget(edt_botmax)
        r1.addWidget(_field_label("Workers"))
        r1.addWidget(edt_workers)
        cfg_card.body.addLayout(r1)

        # Collapsible Advanced & Filters
        self.adv_section = CollapsibleSection("Advanced && Filters", expanded=False)
        edt_since, self.v_since = _make_line_edit("", placeholder="YYYY-MM-DD", fixed_width=110)
        edt_until, self.v_until = _make_line_edit("", placeholder="YYYY-MM-DD", fixed_width=110)
        edt_rmin, self.v_rmin = _make_line_edit("2500", fixed_width=60)
        edt_rmax, self.v_rmax = _make_line_edit("2800", fixed_width=60)
        edt_depth, self.v_depth = _make_line_edit("10", fixed_width=48)
        edt_multipv, self.v_multipv = _make_line_edit("5", fixed_width=48)
        edt_basemax, self.v_basemax = _make_line_edit("", placeholder="all", fixed_width=56)
        cb_test, self.v_test = _make_combo(["effect-size", "Welch t-test"], "effect-size", fixed_width=118)
        edt_alpha, self.v_alpha = _make_line_edit("0.05", fixed_width=56)

        ra1 = QHBoxLayout()
        ra1.setSpacing(6)
        ra1.addWidget(_field_label("Since"))
        ra1.addWidget(edt_since)
        ra1.addWidget(_field_label("Until"))
        ra1.addWidget(edt_until)
        ra1.addWidget(_field_label("Rating band"))
        ra1.addWidget(edt_rmin)
        ra1.addWidget(_field_label("–"))
        ra1.addWidget(edt_rmax)
        ra1.addWidget(_field_label("Depth"))
        ra1.addWidget(edt_depth)
        ra1.addWidget(_field_label("MultiPV"))
        ra1.addWidget(edt_multipv)
        ra1.addWidget(_field_label("Base cap"))
        ra1.addWidget(edt_basemax)
        ra1.addWidget(_field_label("Test"))
        ra1.addWidget(cb_test)
        ra1.addWidget(_field_label("α"))
        ra1.addWidget(edt_alpha)
        ra1.addStretch(1)
        self.adv_section.content_layout.addLayout(ra1)

        edt_corpus, self.v_corpus = _make_line_edit(
            os.path.join(_HERE, "corpora", "bullet_1plus0_2300_plus.pgn"), min_width=240
        )
        edt_oppmin, self.v_oppmin = _make_line_edit("", fixed_width=58)
        edt_oppmax, self.v_oppmax = _make_line_edit("", fixed_width=58)
        edt_diffmin, self.v_diffmin = _make_line_edit("", fixed_width=58)
        edt_diffmax, self.v_diffmax = _make_line_edit("", fixed_width=58)

        ra2 = QHBoxLayout()
        ra2.setSpacing(6)
        ra2.addWidget(_field_label("Corpus PGN"))
        ra2.addWidget(edt_corpus, 1)
        ra2.addWidget(_make_browse_btn(lambda: self._pick(self.v_corpus, "PGN Files (*.pgn)")))
        ra2.addWidget(_field_label("Opp Elo"))
        ra2.addWidget(edt_oppmin)
        ra2.addWidget(_field_label("–"))
        ra2.addWidget(edt_oppmax)
        ra2.addWidget(_field_label("Elo diff"))
        ra2.addWidget(edt_diffmin)
        ra2.addWidget(_field_label("–"))
        ra2.addWidget(edt_diffmax)
        self.adv_section.content_layout.addLayout(ra2)

        cfg_card.body.addWidget(self.adv_section)

        # Vertical splitter: [Results (Chart | Table)] over [Log]
        vsplit = QSplitter(Qt.Orientation.Vertical)
        vsplit.setChildrenCollapsible(False)

        hsplit = QSplitter(Qt.Orientation.Horizontal)
        hsplit.setChildrenCollapsible(False)

        # Left: Chart card
        btn_overview = QPushButton("⟵ Overview")
        btn_overview.setObjectName("SmallButton")
        btn_overview.clicked.connect(self._show_overview)
        chart_card = Card(
            "Divergence Chart",
            subtitle="Click a feature row to inspect its per-game distribution",
            right_widget=btn_overview,
        )

        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)
        self.verdict.setStyleSheet(f"font-weight: 700; font-size: 12.5px; color: {COLORS['fg']};")
        self.verdict.setVisible(False)
        chart_card.body.addWidget(self.verdict)

        self.fig = Figure(figsize=(5.6, 4.6), dpi=96, facecolor=COLORS["console_bg"])
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        chart_card.body.addWidget(self.canvas, 1)
        self._draw_empty()

        # Right: Feature table card
        table_card = Card(
            "Feature Breakdown",
            subtitle="Red: flagged mean (|z| ≥ 2 or Welch) · Amber: un-human variance",
        )
        self.tree = QTableWidget(0, 7)
        self.tree.setHorizontalHeaderLabels(
            ["Feature", "Human m±sd", "Bot", "z", "p (Welch)", "σ ratio", "var p"]
        )
        self.tree.setAlternatingRowColors(True)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tree.verticalHeader().setVisible(False)
        self.tree.verticalHeader().setDefaultSectionSize(26)
        hdr = self.tree.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col_idx, width in [(1, 126), (2, 74), (3, 66), (4, 88), (5, 70), (6, 74)]:
            hdr.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Interactive)
            self.tree.setColumnWidth(col_idx, width)
        self.tree.itemSelectionChanged.connect(self._on_feature_select)
        table_card.body.addWidget(self.tree, 1)

        hsplit.addWidget(chart_card)
        hsplit.addWidget(table_card)
        hsplit.setStretchFactor(0, 5)
        hsplit.setStretchFactor(1, 6)
        hsplit.setSizes([580, 720])

        # Bottom: Diagnostic log
        log_card = Card("Diagnostic Log")
        self.log = _make_console(min_height=64)
        log_card.body.addWidget(self.log, 1)

        vsplit.addWidget(hsplit)
        vsplit.addWidget(log_card)
        vsplit.setStretchFactor(0, 6)
        vsplit.setStretchFactor(1, 1)
        vsplit.setSizes([520, 84])

        outer.addWidget(vsplit, 1)

    def _style_axes(self, ax) -> None:
        ax.set_facecolor(COLORS["console_bg"])
        ax.tick_params(colors=COLORS["muted"], labelsize=8)
        ax.xaxis.label.set_color(COLORS["muted"])
        ax.yaxis.label.set_color(COLORS["muted"])
        ax.title.set_color(COLORS["fg"])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(COLORS["border"])

    def _draw_empty(self) -> None:
        self.ax.clear()
        self._style_axes(self.ax)
        self.ax.text(
            0.5,
            0.5,
            "Pick a Recent report above, or click Run diagnostic",
            ha="center",
            va="center",
            color=COLORS["muted"],
            fontsize=10,
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.draw()

    def _refresh_recent_dropdown(self) -> None:
        self._refresh_preset_maps()
        current = self.cb_recent.currentText()
        self.cb_recent.blockSignals(True)
        self.cb_recent.clear()
        self.cb_recent.addItems(list(self._recent_map.keys()))
        idx = self.cb_recent.findText(current)
        self.cb_recent.setCurrentIndex(idx)
        self.cb_recent.blockSignals(False)

    def _on_recent_selected(self, _index: int = -1) -> None:
        key = self.v_recent.get()
        path = self._recent_map.get(key)
        if path:
            self._load_report_to_diag(path)

    def _pick(self, var: _WidgetVar, file_filter: str, initialdir: str | None = None) -> None:
        start_dir = initialdir or _HERE
        path, _ = QFileDialog.getOpenFileName(
            self, "Select File", start_dir, f"{file_filter};;All Files (*)"
        )
        if path:
            var.set(path)

    # ---------------------------------------------------------- session tab
    def _build_session_tab(self) -> None:
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(2, 6, 2, 2)
        lay.setSpacing(10)

        lay.addWidget(
            _make_tip_banner(
                "Audit real bot games recorded in logs/game_history.jsonl. Slice by recent sessions, "
                "git commit SHA, date, or platform (Lichess / Chess.com) without mixing old configs."
            )
        )

        card = Card("Session Slice")
        lay.addWidget(card)

        default_base = self._default_baseline()
        default_disp = self._default_dispersion()

        edt_last, self.se_last = _make_line_edit("3", fixed_width=56)
        edt_commit, self.se_commit = _make_line_edit("", placeholder="e.g. 0f71898", fixed_width=110)
        edt_ids, self.se_ids = _make_line_edit("", placeholder="Space-separated session IDs", min_width=220)
        cb_site, self.se_site = _make_combo(["all", "lichess", "chess_com"], "all", fixed_width=110)

        r0 = QHBoxLayout()
        r0.setSpacing(8)
        r0.addWidget(_field_label("Last N sessions"))
        r0.addWidget(edt_last)
        r0.addWidget(_field_label("Commit SHA"))
        r0.addWidget(edt_commit)
        r0.addWidget(_field_label("Session ID(s)"))
        r0.addWidget(edt_ids, 1)
        r0.addWidget(_field_label("Site"))
        r0.addWidget(cb_site)
        card.body.addLayout(r0)

        edt_tc, self.se_tc = _make_line_edit("60+0", fixed_width=70)
        edt_since, self.se_since = _make_line_edit("", placeholder="YYYY-MM-DD", fixed_width=115)
        edt_until, self.se_until = _make_line_edit("", placeholder="YYYY-MM-DD", fixed_width=115)
        edt_ccuser, self.se_ccuser = _make_line_edit("", placeholder="Chess.com username", min_width=150)
        edt_workers, self.se_workers = _make_line_edit("4", fixed_width=52)

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        r1.addWidget(_field_label("TC"))
        r1.addWidget(edt_tc)
        r1.addWidget(_field_label("Since"))
        r1.addWidget(edt_since)
        r1.addWidget(_field_label("Until"))
        r1.addWidget(edt_until)
        r1.addWidget(_field_label("Chess.com user"))
        r1.addWidget(edt_ccuser, 1)
        r1.addWidget(_field_label("Workers"))
        r1.addWidget(edt_workers)
        card.body.addLayout(r1)

        cb_base, self.se_baseline = _make_combo(
            list(self._baseline_map.keys()), default_base, editable=True, min_width=260
        )
        cb_disp, self.se_dispersion = _make_combo(
            list(self._disp_map.keys()), default_disp, editable=True, min_width=240
        )

        r2 = QHBoxLayout()
        r2.setSpacing(8)
        r2.addWidget(_field_label("Baseline"))
        r2.addWidget(cb_base, 1)
        r2.addWidget(
            _make_browse_btn(lambda: self._pick(self.se_baseline, "JSON Files (*.json)", _BASELINES_DIR))
        )
        r2.addWidget(_field_label("Dispersion"))
        r2.addWidget(cb_disp, 1)
        r2.addWidget(
            _make_browse_btn(lambda: self._pick(self.se_dispersion, "JSON Files (*.json)", _BASELINES_DIR))
        )
        card.body.addLayout(r2)

        # Actions
        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.sess_run_btn = QPushButton("Run session audit")
        self.sess_run_btn.setObjectName("PrimaryButton")
        self.sess_run_btn.clicked.connect(self._on_sess_run)
        btns.addWidget(self.sess_run_btn)

        self.sess_stop_btn = QPushButton("Stop")
        self.sess_stop_btn.setObjectName("DangerButton")
        self.sess_stop_btn.setEnabled(False)
        self.sess_stop_btn.clicked.connect(self._on_sess_stop)
        btns.addWidget(self.sess_stop_btn)

        self.sess_open_btn = QPushButton("View in Diagnostic tab →")
        self.sess_open_btn.setEnabled(False)
        self.sess_open_btn.clicked.connect(lambda: self._load_report_to_diag(self.sess_report_json))
        btns.addWidget(self.sess_open_btn)

        self.sess_status = QLabel()
        self.sess_status.setObjectName("StatusPill")
        set_pill_state(self.sess_status, "idle", "muted")
        btns.addWidget(self.sess_status)
        btns.addStretch(1)
        lay.addLayout(btns)

        log_card = Card("Session Audit Output")
        self.sess_log = _make_console(min_height=260)
        log_card.body.addWidget(self.sess_log, 1)
        lay.addWidget(log_card, 1)

        tab_lay = QVBoxLayout(self.tab_sess)
        tab_lay.setContentsMargins(0, 0, 0, 0)
        tab_lay.addWidget(_wrap_scroll(content))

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

    def _on_sess_run(self) -> None:
        if self.sess_proc and self.sess_proc.poll() is None:
            QMessageBox.information(self, "Busy", "A session audit is already running.")
            return
        try:
            argv, out_json = self._session_cmd()
        except ValueError as e:
            QMessageBox.critical(self, "Bad input", str(e))
            return
        self.sess_report_json = out_json
        self.sess_log.clear()
        self.q.put(("sesslog", "$ " + " ".join(argv[3:])))
        self.sess_run_btn.setEnabled(False)
        self.sess_stop_btn.setEnabled(True)
        self.sess_open_btn.setEnabled(False)
        set_pill_state(self.sess_status, "running...", "accent")
        self.sess_proc = subprocess.Popen(
            argv,
            cwd=os.path.dirname(_HERE),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            **process_group_popen_kwargs(),
        )
        self._update_header_pill()

        def pump(proc):
            assert proc.stdout is not None
            for line in proc.stdout:
                self.q.put(("sesslog", line.rstrip("\n")))
            self.q.put(("sessdone", proc.wait()))

        threading.Thread(target=pump, args=(self.sess_proc,), daemon=True).start()

    def _on_sess_stop(self) -> None:
        if self.sess_proc and self.sess_proc.poll() is None:
            terminate_process_group(self.sess_proc)
            self.q.put(("sesslog", "[stopped by user]"))

    # ----------------------------------------------- off-policy & suite tab
    def _build_offpolicy_tab(self) -> None:
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(2, 6, 2, 2)
        lay.setSpacing(10)

        lay.addWidget(
            _make_tip_banner(
                "Test the bot on real human positions without self-play drift: run a fast ~10s "
                "Position Suite sanity check, or a paired Off-Policy Replay on human-vs-human games."
            )
        )

        default_base = self._default_baseline()
        default_disp = self._default_dispersion()

        # Off-Policy Replay card
        rf = Card("Off-Policy Replay (Teacher Forcing)")
        lay.addWidget(rf)

        edt_pgn, self.op_pgn = _make_line_edit(
            os.path.join(_HERE, "corpora", "bullet_1plus0_2300_plus.pgn"), min_width=320
        )
        edt_rmin, self.op_rmin = _make_line_edit("2500", fixed_width=60)
        edt_rmax, self.op_rmax = _make_line_edit("2800", fixed_width=60)
        edt_tc, self.op_tc = _make_line_edit("60+0", fixed_width=68)
        edt_units, self.op_units = _make_line_edit("20", fixed_width=56)
        edt_workers, self.op_workers = _make_line_edit("4", fixed_width=52)
        edt_seed, self.op_seed = _make_line_edit("1", fixed_width=56)
        edt_jsonl, self.op_from_jsonl = _make_line_edit("", placeholder="Optional saved JSONL", min_width=160)
        cb_base, self.op_baseline = _make_combo(
            list(self._baseline_map.keys()), default_base, editable=True, min_width=260
        )
        cb_disp, self.op_dispersion = _make_combo(
            list(self._disp_map.keys()), default_disp, editable=True, min_width=240
        )

        r0 = QHBoxLayout()
        r0.setSpacing(8)
        r0.addWidget(_field_label("Corpus PGN"))
        r0.addWidget(edt_pgn, 1)
        r0.addWidget(_make_browse_btn(lambda: self._pick(self.op_pgn, "PGN Files (*.pgn)")))
        rf.body.addLayout(r0)

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        r1.addWidget(_field_label("Elo"))
        r1.addWidget(edt_rmin)
        r1.addWidget(_field_label("–"))
        r1.addWidget(edt_rmax)
        r1.addWidget(_field_label("TC"))
        r1.addWidget(edt_tc)
        r1.addWidget(_field_label("Units"))
        r1.addWidget(edt_units)
        r1.addWidget(_field_label("Workers"))
        r1.addWidget(edt_workers)
        r1.addWidget(_field_label("Seed"))
        r1.addWidget(edt_seed)
        r1.addWidget(_field_label("Saved JSONL"))
        r1.addWidget(edt_jsonl, 1)
        r1.addWidget(
            _make_browse_btn(lambda: self._pick(self.op_from_jsonl, "JSONL Files (*.jsonl)", _RUNS_DIR))
        )
        rf.body.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(8)
        r2.addWidget(_field_label("Baseline"))
        r2.addWidget(cb_base, 1)
        r2.addWidget(
            _make_browse_btn(lambda: self._pick(self.op_baseline, "JSON Files (*.json)", _BASELINES_DIR))
        )
        r2.addWidget(_field_label("Dispersion"))
        r2.addWidget(cb_disp, 1)
        r2.addWidget(
            _make_browse_btn(lambda: self._pick(self.op_dispersion, "JSON Files (*.json)", _BASELINES_DIR))
        )
        rf.body.addLayout(r2)

        # Position Suite card
        sf = Card("Curated Position Monte Carlo Suite (~10–20s)")
        lay.addWidget(sf)

        edt_su, self.su_path = _make_line_edit(DEFAULT_SUITE_PATH, min_width=320)
        edt_draws, self.su_draws = _make_line_edit("10", fixed_width=56)
        edt_sutc, self.su_tc = _make_line_edit("60+0", fixed_width=68)

        sr = QHBoxLayout()
        sr.setSpacing(8)
        sr.addWidget(_field_label("Suite JSON"))
        sr.addWidget(edt_su, 1)
        sr.addWidget(_make_browse_btn(lambda: self._pick(self.su_path, "JSON Files (*.json)")))
        sr.addWidget(_field_label("Draws"))
        sr.addWidget(edt_draws)
        sr.addWidget(_field_label("TC"))
        sr.addWidget(edt_sutc)
        sf.body.addLayout(sr)

        # Actions
        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.su_run_btn = QPushButton("Run position suite")
        self.su_run_btn.setObjectName("AccentButton")
        self.su_run_btn.clicked.connect(self._on_suite_run)
        btns.addWidget(self.su_run_btn)

        self.op_run_btn = QPushButton("Run off-policy replay")
        self.op_run_btn.setObjectName("PrimaryButton")
        self.op_run_btn.clicked.connect(self._on_replay_run)
        btns.addWidget(self.op_run_btn)

        self.off_stop_btn = QPushButton("Stop")
        self.off_stop_btn.setObjectName("DangerButton")
        self.off_stop_btn.setEnabled(False)
        self.off_stop_btn.clicked.connect(self._on_off_stop)
        btns.addWidget(self.off_stop_btn)

        self.off_open_btn = QPushButton("View baseline report in Diagnostic →")
        self.off_open_btn.setEnabled(False)
        self.off_open_btn.clicked.connect(lambda: self._load_report_to_diag(self.off_report_json))
        btns.addWidget(self.off_open_btn)

        self.off_status = QLabel()
        self.off_status.setObjectName("StatusPill")
        set_pill_state(self.off_status, "idle", "muted")
        btns.addWidget(self.off_status)
        btns.addStretch(1)
        lay.addLayout(btns)

        log_card = Card("Off-Policy / Suite Output")
        self.off_log = _make_console(min_height=210)
        log_card.body.addWidget(self.off_log, 1)
        lay.addWidget(log_card, 1)

        tab_lay = QVBoxLayout(self.tab_off)
        tab_lay.setContentsMargins(0, 0, 0, 0)
        tab_lay.addWidget(_wrap_scroll(content))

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

    def _start_off_proc(self, argv: list[str], report_json: str = "") -> None:
        if self.off_proc and self.off_proc.poll() is None:
            QMessageBox.information(self, "Busy", "An off-policy or suite job is already running.")
            return
        self.off_report_json = report_json
        self.off_log.clear()
        self.q.put(("offlog", "$ " + " ".join(argv[3:])))
        self.op_run_btn.setEnabled(False)
        self.su_run_btn.setEnabled(False)
        self.off_stop_btn.setEnabled(True)
        self.off_open_btn.setEnabled(False)
        set_pill_state(self.off_status, "running...", "accent")
        self.off_proc = subprocess.Popen(
            argv,
            cwd=os.path.dirname(_HERE),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            **process_group_popen_kwargs(),
        )
        self._update_header_pill()

        def pump(proc):
            assert proc.stdout is not None
            for line in proc.stdout:
                self.q.put(("offlog", line.rstrip("\n")))
            self.q.put(("offdone", proc.wait()))

        threading.Thread(target=pump, args=(self.off_proc,), daemon=True).start()

    def _on_replay_run(self) -> None:
        try:
            argv, out_json = self._replay_cmd()
        except ValueError as e:
            QMessageBox.critical(self, "Bad input", str(e))
            return
        self._start_off_proc(argv, report_json=out_json)

    def _on_suite_run(self) -> None:
        try:
            argv = self._suite_cmd()
        except ValueError as e:
            QMessageBox.critical(self, "Bad input", str(e))
            return
        self._start_off_proc(argv, report_json="")

    def _on_off_stop(self) -> None:
        if self.off_proc and self.off_proc.poll() is None:
            terminate_process_group(self.off_proc)
            self.q.put(("offlog", "[stopped by user]"))

    # -------------------------------------------------------- simulation tab
    def _build_sim_tab(self) -> None:
        from common.constants import DIFFICULTY, MOUSE_QUICKNESS, QUICKNESS

        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(2, 6, 2, 2)
        lay.setSpacing(10)

        lay.addWidget(
            _make_tip_banner(
                "Run closed-loop bot-vs-bot games (from move 1, or branched from real human "
                "middlegames via Human-seed PGN), then hand the finished PGN to Diagnostic."
            )
        )

        # Match card
        gen = Card("Match Configuration")
        lay.addWidget(gen)

        edt_games, self.s_games = _make_line_edit("20", fixed_width=60)
        edt_tc, self.s_tc = _make_line_edit("60+0", fixed_width=68)
        edt_seed, self.s_seed = _make_line_edit("0", fixed_width=64)
        edt_workers, self.s_workers = _make_line_edit("5", fixed_width=52)
        cb_sides, self.s_sides = _make_combo(["fixed", "alternate"], "alternate", fixed_width=104)
        chk_full, self.s_full = _make_checkbox("Simulate full (no adjudication)", checked=True)

        r0 = QHBoxLayout()
        r0.setSpacing(8)
        r0.addWidget(_field_label("Games"))
        r0.addWidget(edt_games)
        r0.addWidget(_field_label("TC"))
        r0.addWidget(edt_tc)
        r0.addWidget(_field_label("Seed"))
        r0.addWidget(edt_seed)
        r0.addWidget(_field_label("Workers"))
        r0.addWidget(edt_workers)
        r0.addWidget(_field_label("Sides"))
        r0.addWidget(cb_sides)
        r0.addSpacing(8)
        r0.addWidget(chk_full)
        r0.addStretch(1)
        gen.body.addLayout(r0)

        edt_out, self.s_out = _make_line_edit("", placeholder="Blank = auto path in simulation/games/", min_width=320)
        lbl_cores = QLabel("keep workers ≲ cores/3")
        lbl_cores.setObjectName("MutedLabel")

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        r1.addWidget(_field_label("Output PGN"))
        r1.addWidget(edt_out, 1)
        r1.addWidget(lbl_cores)
        gen.body.addLayout(r1)

        edt_seedpgn, self.s_seedpgn = _make_line_edit(
            "", placeholder="Optional human corpus PGN for middlegame branching", min_width=260
        )
        edt_seedrmin, self.s_seedrmin = _make_line_edit("2500", fixed_width=60)
        edt_seedrmax, self.s_seedrmax = _make_line_edit("2800", fixed_width=60)
        edt_bplymin, self.s_bplymin = _make_line_edit("16", fixed_width=50)
        edt_bplymax, self.s_bplymax = _make_line_edit("36", fixed_width=50)

        r2 = QHBoxLayout()
        r2.setSpacing(8)
        r2.addWidget(_field_label("Human-seed PGN"))
        r2.addWidget(edt_seedpgn, 1)
        r2.addWidget(_make_browse_btn(lambda: self._pick(self.s_seedpgn, "PGN Files (*.pgn)")))
        r2.addWidget(_field_label("Elo"))
        r2.addWidget(edt_seedrmin)
        r2.addWidget(_field_label("–"))
        r2.addWidget(edt_seedrmax)
        r2.addWidget(_field_label("Branch ply"))
        r2.addWidget(edt_bplymin)
        r2.addWidget(_field_label("–"))
        r2.addWidget(edt_bplymax)
        gen.body.addLayout(r2)

        # Bot A & Bot B side by side
        bots_row = QHBoxLayout()
        bots_row.setSpacing(10)
        self.s_bot: dict[str, dict[str, _WidgetVar]] = {}
        defaults = {
            "name": ("SimBotWhite", "SimBotBlack"),
            "rating": ("2550", "2550"),
            "difficulty": ("", ""),
            "quickness": ("", ""),
            "mouse": ("", ""),
        }
        hints = {
            "difficulty": f"blank = {DIFFICULTY}",
            "quickness": f"blank = {QUICKNESS}",
            "mouse": f"blank = {MOUSE_QUICKNESS}",
        }
        for i, tag in enumerate(("a", "b")):
            title = f"Bot {tag.upper()}"
            sub = "White when sides = fixed" if tag == "a" else "Black when sides = fixed"
            bcard = Card(title, subtitle=sub)
            grid = QGridLayout()
            grid.setHorizontalSpacing(10)
            grid.setVerticalSpacing(6)
            self.s_bot[tag] = {}
            for r, field in enumerate(("name", "rating", "difficulty", "quickness", "mouse")):
                edt, var = _make_line_edit(
                    defaults[field][i],
                    min_width=150,
                )
                self.s_bot[tag][field] = var
                grid.addWidget(_field_label(field.capitalize()), r, 0)
                grid.addWidget(edt, r, 1)
                if field in hints:
                    hlbl = QLabel(hints[field])
                    hlbl.setObjectName("MutedLabel")
                    grid.addWidget(hlbl, r, 2)
            grid.setColumnStretch(1, 1)
            bcard.body.addLayout(grid)
            bots_row.addWidget(bcard, 1)
        lay.addLayout(bots_row)

        # Actions
        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.sim_run_btn = QPushButton("Run simulation")
        self.sim_run_btn.setObjectName("PrimaryButton")
        self.sim_run_btn.clicked.connect(self._on_sim_run)
        btns.addWidget(self.sim_run_btn)

        self.sim_stop_btn = QPushButton("Stop")
        self.sim_stop_btn.setObjectName("DangerButton")
        self.sim_stop_btn.setEnabled(False)
        self.sim_stop_btn.clicked.connect(self._on_sim_stop)
        btns.addWidget(self.sim_stop_btn)

        self.sim_analyze_btn = QPushButton("Send PGN to Diagnostic →")
        self.sim_analyze_btn.setEnabled(False)
        self.sim_analyze_btn.clicked.connect(self._sim_to_diagnostic)
        btns.addWidget(self.sim_analyze_btn)

        self.sim_status = QLabel()
        self.sim_status.setObjectName("StatusPill")
        set_pill_state(self.sim_status, "idle", "muted")
        btns.addWidget(self.sim_status)
        btns.addStretch(1)
        lay.addLayout(btns)

        log_card = Card("Simulation Log")
        self.sim_log = _make_console(min_height=180)
        log_card.body.addWidget(self.sim_log, 1)
        lay.addWidget(log_card, 1)

        tab_lay = QVBoxLayout(self.tab_sim)
        tab_lay.setContentsMargins(0, 0, 0, 0)
        tab_lay.addWidget(_wrap_scroll(content))

    def _sim_cmd(self) -> tuple[list[str], str]:
        tc = self.s_tc.get().strip()
        seed = int(self.s_seed.get())
        out = self.s_out.get().strip() or os.path.join(
            os.path.dirname(_HERE),
            "simulation",
            "games",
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
            for field, flag in [
                ("name", "name"),
                ("rating", "rating"),
                ("difficulty", "difficulty"),
                ("quickness", "quickness"),
                ("mouse", "mouse"),
            ]:
                v = self.s_bot[tag][field].get().strip()
                if v:
                    argv += [f"--{tag}-{flag}", v]
        return argv, out

    def _on_sim_run(self) -> None:
        if self.sim_proc and self.sim_proc.poll() is None:
            QMessageBox.information(self, "Busy", "A simulation is already running.")
            return
        try:
            argv, out = self._sim_cmd()
        except ValueError as e:
            QMessageBox.critical(self, "Bad input", str(e))
            return
        self.sim_out_path = out
        self.sim_log.clear()
        self.q.put(("simlog", "$ " + " ".join(argv[3:])))
        self.sim_run_btn.setEnabled(False)
        self.sim_stop_btn.setEnabled(True)
        self.sim_analyze_btn.setEnabled(False)
        set_pill_state(self.sim_status, "running...", "accent")
        self.sim_proc = subprocess.Popen(
            argv,
            cwd=os.path.dirname(_HERE),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            **process_group_popen_kwargs(),
        )
        self._update_header_pill()

        def pump(proc):
            assert proc.stdout is not None
            for line in proc.stdout:
                self.q.put(("simlog", line.rstrip("\n")))
            self.q.put(("simdone", proc.wait()))

        threading.Thread(target=pump, args=(self.sim_proc,), daemon=True).start()

    def _on_sim_stop(self) -> None:
        if self.sim_proc and self.sim_proc.poll() is None:
            terminate_process_group(self.sim_proc)
            self.q.put(("simlog", "[stopped by user]"))

    def _sim_to_diagnostic(self) -> None:
        self.v_botpgn.set(self.sim_out_path)
        self.v_user.set(self.s_bot["a"]["name"].get().strip() or "SimBotWhite")
        self.nb.setCurrentWidget(self.tab_diag)
        self._log("Loaded simulation PGN into Local PGN; account set to bot A.")

    # ------------------------------------------------------------- guide tab
    def _build_guide_tab(self) -> None:
        lay = QVBoxLayout(self.tab_guide)
        lay.setContentsMargins(2, 6, 2, 2)
        lay.setSpacing(8)

        card = Card("Quick Start & Metric Glossary", subtitle="Plain-English reference for all tabs and scores")
        txt = _make_console(min_height=300)
        txt.setPlainText(_GUIDE_TEXT)
        card.body.addWidget(txt, 1)
        lay.addWidget(card, 1)

    # ----------------------------------------------------------- run/thread
    def _log(self, msg: str) -> None:
        self.q.put(("log", msg))

    def _append_console(self, widget: QPlainTextEdit, line: str) -> None:
        cursor = widget.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(line + "\n")
        widget.setTextCursor(cursor)
        widget.ensureCursorVisible()

    def _cfg(self) -> AnalysisConfig:
        cfg = AnalysisConfig()
        cfg.depth = int(self.v_depth.get())
        cfg.multipv = int(self.v_multipv.get())
        cfg.workers = int(self.v_workers.get() or 1)
        cfg.test_mode = "welch" if self.v_test.get() == "Welch t-test" else "effect_size"
        cfg.flag_pvalue = float(self.v_alpha.get())
        cfg.initial_time = parse_tc_seconds(self.v_tc.get().strip() or "60+0")
        return cfg

    def _on_run(self) -> None:
        if self.worker and self.worker.is_alive():
            QMessageBox.information(self, "Busy", "A diagnostic is already running.")
            return

        def band(vmin: _WidgetVar, vmax: _WidgetVar):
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
            QMessageBox.critical(self, "Bad input", str(e))
            return

        self.run_btn.setEnabled(False)
        self.log.clear()
        set_pill_state(self.phase_lbl, "starting...", "accent")

        def work():
            try:
                result = run_diagnostic(
                    cfg,
                    spec,
                    _RUNS_DIR,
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
        self._update_header_pill()

    def _drain_queue(self) -> None:
        try:
            for _ in range(100):
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self._append_console(self.log, payload)
                elif kind == "progress":
                    set_pill_state(self.phase_lbl, f"analysing game {payload}...", "accent")
                elif kind == "phase":
                    set_pill_state(self.phase_lbl, f"phase: {payload}", "accent")
                elif kind == "error":
                    self.run_btn.setEnabled(True)
                    set_pill_state(self.phase_lbl, "error", "red")
                    self._update_header_pill()
                    QMessageBox.critical(self, "Diagnostic failed", payload)
                elif kind == "done":
                    self.run_btn.setEnabled(True)
                    set_pill_state(self.phase_lbl, "done", "green")
                    self.last_result = payload
                    self._render(payload.report)
                    self._refresh_recent_dropdown()
                    self._update_header_pill()
                elif kind == "simlog":
                    self._append_console(self.sim_log, payload)
                    if payload.startswith("[progress]"):
                        set_pill_state(self.sim_status, payload[len("[progress] "):], "accent")
                elif kind == "simdone":
                    self.sim_run_btn.setEnabled(True)
                    self.sim_stop_btn.setEnabled(False)
                    ok = payload == 0
                    set_pill_state(
                        self.sim_status,
                        "done" if ok else f"exited ({payload})",
                        "green" if ok else "red",
                    )
                    if ok:
                        self.sim_analyze_btn.setEnabled(True)
                    self._update_header_pill()
                elif kind == "sesslog":
                    self._append_console(self.sess_log, payload)
                elif kind == "sessdone":
                    self.sess_run_btn.setEnabled(True)
                    self.sess_stop_btn.setEnabled(False)
                    ok = payload == 0
                    set_pill_state(
                        self.sess_status,
                        "done" if ok else f"exited ({payload})",
                        "green" if ok else "red",
                    )
                    if ok and os.path.exists(self.sess_report_json):
                        self.sess_open_btn.setEnabled(True)
                        self._refresh_recent_dropdown()
                    self._update_header_pill()
                elif kind == "offlog":
                    self._append_console(self.off_log, payload)
                elif kind == "offdone":
                    self.op_run_btn.setEnabled(True)
                    self.su_run_btn.setEnabled(True)
                    self.off_stop_btn.setEnabled(False)
                    ok = payload == 0
                    set_pill_state(
                        self.off_status,
                        "done" if ok else f"exited ({payload})",
                        "green" if ok else "red",
                    )
                    if ok and self.off_report_json and os.path.exists(self.off_report_json):
                        self.off_open_btn.setEnabled(True)
                        self._refresh_recent_dropdown()
                    self._update_header_pill()
        except queue.Empty:
            pass

    # ------------------------------------------------------------ rendering
    def _render(self, report: dict) -> None:
        self.current_report = report
        feats = report["features"]
        scored = [f for f in feats if f.get("zscore") is not None]
        mean_abs_z = sum(abs(f["zscore"]) for f in scored) / len(scored) if scored else 0.0
        verdict = (
            "within normal human variation"
            if mean_abs_z < 1
            else "noticeably distinguishable"
            if mean_abs_z < 2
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

        verdict_color = (
            COLORS["green"] if mean_abs_z < 1 else COLORS["amber"] if mean_abs_z < 2 else COLORS["red"]
        )
        self.verdict.setStyleSheet(f"font-weight: 700; font-size: 12.5px; color: {verdict_color};")
        self.verdict.setText(
            f"Overall divergence: mean |z| = {mean_abs_z:.2f}  ({verdict}); "
            f"{flag_desc}; {n_vflag} with un-human game-to-game variance"
        )
        self.verdict.setVisible(True)

        self._draw_overview()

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

        self.tree.blockSignals(True)
        self.tree.setRowCount(0)
        for row_idx, f in enumerate(order):
            self.tree.insertRow(row_idx)
            label = FEATURE_META.get(f["key"], (f["key"],))[0]
            hm, hs = f.get("human_mean"), f.get("human_std")
            human = f"{hm:.3f}±{hs:.3f}" if hm is not None and hs is not None else "n/a"
            bot = "n/a" if f.get("bot_value") is None else f"{f['bot_value']:.3f}"
            z = "n/a" if f.get("zscore") is None else f"{f['zscore']:.2f}"
            p = "n/a" if f.get("p_value") is None else f"{f['p_value']:.4f}"
            vr = "n/a" if f.get("var_ratio") is None else f"{f['var_ratio']:.2f}"
            vp = "n/a" if f.get("var_pvalue") is None else f"{f['var_pvalue']:.4f}"

            bg: Optional[QColor] = None
            fg: Optional[QColor] = None
            if f.get("flagged"):
                bg = QColor(COLORS["red_soft"])
                fg = QColor("#fca5a5")
            elif f.get("var_flagged"):
                bg = QColor(COLORS["amber_soft"])
                fg = QColor("#fcd34d")

            vals = (label, human, bot, z, p, vr, vp)
            for col_idx, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col_idx == 0:
                    item.setData(Qt.ItemDataRole.UserRole, f["key"])
                    item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                else:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
                if bg is not None:
                    item.setBackground(bg)
                if fg is not None:
                    item.setForeground(fg)
                self.tree.setItem(row_idx, col_idx, item)
        self.tree.blockSignals(False)

    def _draw_overview(self) -> None:
        report = getattr(self, "current_report", None)
        if not report:
            self._draw_empty()
            return
        scored = [f for f in report["features"] if f.get("zscore") is not None]
        rows = sorted(scored, key=lambda f: abs(f["zscore"]))
        labels = [FEATURE_META.get(f["key"], (f["key"],))[0] for f in rows]
        zs = [f["zscore"] for f in rows]
        colors = [
            COLORS["red"]
            if f.get("flagged")
            else COLORS["amber"]
            if abs(f["zscore"]) >= 1
            else COLORS["accent"]
            for f in rows
        ]
        self.ax.clear()
        self._style_axes(self.ax)
        self.ax.barh(range(len(zs)), zs, color=colors, edgecolor="none", height=0.72)
        self.ax.set_yticks(range(len(zs)))
        y_fontsize = 5.8 if len(zs) > 24 else 6.5 if len(zs) > 16 else 7.5
        self.ax.set_yticklabels(labels, fontsize=y_fontsize, color=COLORS["fg"])
        self.ax.set_ylim(-0.7, len(zs) - 0.3)
        self.ax.axvline(0, color=COLORS["muted"], lw=0.9)
        for x in (-2, 2):
            self.ax.axvline(x, color=COLORS["red"], lw=0.8, ls="--", alpha=0.65)
        self.ax.grid(axis="x", color=COLORS["border"], alpha=0.35, lw=0.6)
        self.ax.set_xlabel("z-score vs human baseline  (0 = perfectly human)", fontsize=8)
        self.ax.set_title("Divergence per feature", fontsize=9.5, pad=5)
        self.fig.tight_layout(pad=0.6)
        self.canvas.draw()

    def _show_overview(self) -> None:
        self.tree.clearSelection()
        self._draw_overview()

    def _on_feature_select(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            return
        row = items[0].row()
        first = self.tree.item(row, 0)
        if first is not None:
            key = first.data(Qt.ItemDataRole.UserRole)
            if key:
                self._draw_drilldown(key)

    def _draw_drilldown(self, key: str) -> None:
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
        self._style_axes(self.ax)
        if hvals:
            self.ax.hist(
                hvals,
                bins=30,
                density=True,
                color=COLORS["accent"],
                alpha=0.5,
                label=f"human per-game ({len(hvals)})",
            )
        elif hmean is not None and hstd:
            xs = [hmean + hstd * (i / 25 - 4) for i in range(201)]
            ys = [
                math.exp(-((x - hmean) ** 2) / (2 * hstd ** 2)) / (hstd * math.sqrt(2 * math.pi))
                for x in xs
            ]
            self.ax.plot(
                xs,
                ys,
                color=COLORS["accent"],
                label="human (normal fit; rebuild baseline for histogram)",
            )
        if bvals:
            self.ax.hist(
                bvals,
                bins=30,
                density=True,
                color=COLORS["amber"],
                alpha=0.55,
                label=f"bot per-game ({len(bvals)})",
            )
        if hmean is not None:
            self.ax.axvline(hmean, color=COLORS["accent"], lw=1.5, ls="--", label="human mean")
            if hstd:
                for k in (-2, 2):
                    self.ax.axvline(hmean + k * hstd, color=COLORS["red"], lw=0.85, ls=":", alpha=0.7)
        if bval is not None:
            self.ax.axvline(bval, color=COLORS["amber"], lw=1.8, label="bot mean")
        ztxt = "n/a" if z is None else f"{z:+.2f}"
        ptxt = "" if pval is None else f", p = {pval:.4f}"
        self.ax.set_title(f"{label}   (z = {ztxt}{ptxt})", fontsize=10, pad=8)
        self.ax.set_xlabel(meaning, fontsize=8.5)
        self.ax.set_ylabel("density", fontsize=8.5)
        self.ax.grid(color=COLORS["border"], alpha=0.3, lw=0.6)
        leg = self.ax.legend(
            fontsize=7.5,
            facecolor=COLORS["surface"],
            edgecolor=COLORS["border"],
            labelcolor=COLORS["fg"],
        )
        if leg is not None:
            leg.get_frame().set_alpha(0.92)
        self.fig.tight_layout()
        self.canvas.draw()

    # ------------------------------------------------------------------ io
    def _load_report_to_diag(self, path: str) -> None:
        if not path or not os.path.exists(path):
            QMessageBox.information(self, "No report", "Report JSON not found.")
            return
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            report = data.get("baseline_report", data)
            self._render(report)
            self.nb.setCurrentWidget(self.tab_diag)
            self._log(f"Loaded {_short_label(path, _RUNS_DIR)}")
        except (OSError, ValueError, KeyError) as e:
            QMessageBox.critical(self, "Cannot open", str(e))

    def _open_report(self) -> None:
        start_dir = _RUNS_DIR if os.path.isdir(_RUNS_DIR) else _HERE
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Report JSON", start_dir, "JSON Files (*.json);;All Files (*)"
        )
        if path:
            self._load_report_to_diag(path)

    def _save_report(self) -> None:
        if not self.last_result:
            QMessageBox.information(self, "Nothing to save", "Run a diagnostic first.")
            return
        start_dir = _RUNS_DIR if os.path.isdir(_RUNS_DIR) else _HERE
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Report", start_dir, "Markdown (*.md)"
        )
        if not path:
            return
        if not path.endswith(".md"):
            path += ".md"
        save_result(self.last_result, path, os.path.splitext(path)[0] + ".json")
        self._refresh_recent_dropdown()
        self._log(f"Saved report to {path}")

    def closeEvent(self, event) -> None:
        active = [
            p for p in (self.sim_proc, self.sess_proc, self.off_proc)
            if p is not None and p.poll() is None
        ]
        if active:
            reply = QMessageBox.question(
                self,
                "Tasks Still Running",
                f"{len(active)} background task(s) are still running.\n\nStop them and exit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            for proc in active:
                terminate_process_group(proc)
        event.accept()


def main() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "HumanChessPlayer.CheatDetection"
            )
        except Exception:
            pass

    QGuiApplication.setApplicationName("Cheat Detection & Simulator")
    QGuiApplication.setDesktopFileName("hcp-cheat-detection")
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    icon_path = REPO_ROOT / "assets" / "icons" / "cheat_detection.png"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))

    app.setStyleSheet(build_stylesheet())

    win = DiagnosticGUI()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
