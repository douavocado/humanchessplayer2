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
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from common.game_history import (  # noqa: E402
    DEFAULT_HISTORY_FILE,
    load_game_history,
    resolve_record_speeds,
)
from common.platform_compat import process_group_popen_kwargs, terminate_process_group  # noqa: E402
from gui.theme import COLORS, Card, CollapsibleSection, build_stylesheet, set_pill_state  # noqa: E402

from .analyze import parse_tc_seconds  # noqa: E402
from .auto_audit import (  # noqa: E402
    DEFAULT_AUDIT_STORE,
    DEFAULT_SETTINGS_PATH,
    AutoAuditDaemon,
    AutoAuditSettings,
    audit_records_batch,
    load_audit_store,
)
from .config import AnalysisConfig  # noqa: E402
from .context_index import DEFAULT_INDEX_PATH, ContextBaselineIndex  # noqa: E402
from .danger_score import (  # noqa: E402
    FAMILIES,
    GameAuditResult,
    RollingRiskSnapshot,
    compute_rolling_series,
    format_risk_badge,
    risk_color_hex,
    risk_tier,
)
from .fetch_session import parse_iso_timestamp  # noqa: E402
from .orchestrate import DiagnosticSpec, run_diagnostic, save_result  # noqa: E402
from .peer_audit import retarget_peer_audit, select_peers  # noqa: E402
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

• Peers & Robustness (LOPO + Real Human Peer Comparison)
    - Compares your bot (or any saved report) side-by-side against K randomly
      sampled real human accounts from the rating band AND/OR specific Lichess
      or Chess.com usernames (from the corpus or fetched live).
    - Click "↻ Resample Peers" to instantly draw new random humans from the
      loaded corpus without re-running, or click any feature row to see where
      your bot and each human peer sit on the real per-account histogram.
    - Switch View to "Metric Robustness (LOPO FPR)" to check Leave-One-Player-Out
      false-positive rates (|player_z| >= 2 and >= 3) on innocent humans.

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
    matches = [
        p for p in glob.glob(os.path.join(runs_dir, "**", "*report*.json"), recursive=True)
        if "peer_audit" not in os.path.basename(p)
    ]
    matches.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return matches[:limit]


def _discover_corpora(corpora_dir: str) -> list[str]:
    if not os.path.isdir(corpora_dir):
        return []
    return sorted(glob.glob(os.path.join(corpora_dir, "*.pgn")))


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
    def __init__(self, *, start_auto_audit: bool = True) -> None:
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
        self.peer_proc: subprocess.Popen | None = None
        self.sim_out_path: str = ""
        self.sess_report_json: str = ""
        self.off_report_json: str = ""
        self.peer_audit_json: str = ""
        self.current_peer_audit: dict | None = None
        self._peer_selected_key: str | None = None
        self._recent_map: dict[str, str] = {}
        self._baseline_map: dict[str, str] = {}
        self._disp_map: dict[str, str] = {}
        self._corpora_list: list[str] = []

        # Live & History auto-audit state
        self._audit_settings = AutoAuditSettings.load(DEFAULT_SETTINGS_PATH)
        self._hist_records: list = []
        self._hist_speeds: dict[str, str] = {}
        self._hist_audits: dict[str, GameAuditResult] = {}
        self._hist_rolling: dict[str, RollingRiskSnapshot] = {}
        self._hist_row_records: list = []
        self._hist_selected_gid: str | None = None
        self._hist_audit_worker: threading.Thread | None = None
        self._hist_last_audit_mtime: float = -1.0
        self._hist_last_settings_mtime: float = -1.0
        self._hist_last_hist_mtime: float = -1.0
        self._auto_daemon: AutoAuditDaemon | None = None

        self._refresh_preset_maps()
        self._build_layout()

        if start_auto_audit:
            self._auto_daemon = AutoAuditDaemon(
                on_result=lambda _r: self.q.put(("audit_tick", None)),
            )
            self._auto_daemon.start()

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._drain_queue)
        self._poll_timer.start(100)

        self._hist_poll_timer = QTimer(self)
        self._hist_poll_timer.timeout.connect(self._poll_live_history)
        self._hist_poll_timer.start(3000)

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
        self._corpora_list = _discover_corpora(os.path.join(_HERE, "corpora"))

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
        self.tab_live = QWidget()
        self.tab_diag = QWidget()
        self.tab_sess = QWidget()
        self.tab_off = QWidget()
        self.tab_peers = QWidget()
        self.tab_sim = QWidget()
        self.tab_guide = QWidget()

        self._build_live_history_tab()
        self._build_diag_tab()
        self._build_session_tab()
        self._build_offpolicy_tab()
        self._build_peers_tab()
        self._build_sim_tab()
        self._build_guide_tab()

        self.nb.addTab(self.tab_live, "Live && History")
        self.nb.addTab(self.tab_diag, "Diagnostic")
        self.nb.addTab(self.tab_sess, "Sessions (Real Games)")
        self.nb.addTab(self.tab_off, "Off-Policy && Suite")
        self.nb.addTab(self.tab_peers, "Peers && Robustness")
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
        if self.peer_proc and self.peer_proc.poll() is None:
            running.append("Peers / LOPO")
        if self._hist_audit_worker and self._hist_audit_worker.is_alive():
            running.append("History Audit")
        elif self._auto_daemon and self._auto_daemon.is_busy:
            running.append("Auto-Audit")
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
        if hasattr(self, "cb_pr_target"):
            cur_t = self.cb_pr_target.currentText()
            self.cb_pr_target.blockSignals(True)
            self.cb_pr_target.clear()
            self.cb_pr_target.addItems([""] + list(self._recent_map.keys()))
            self.cb_pr_target.setCurrentText(cur_t)
            self.cb_pr_target.blockSignals(False)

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

    # ------------------------------------------------- peers & robustness tab
    def _build_peers_tab(self) -> None:
        outer = QVBoxLayout(self.tab_peers)
        outer.setContentsMargins(2, 6, 2, 2)
        outer.setSpacing(8)

        outer.addWidget(
            _make_tip_banner(
                "Compare your bot (or any saved report) against randomly sampled and/or specified "
                "real human accounts, and verify Leave-One-Player-Out (LOPO) false-positive rates across "
                "all held-out real accounts in the corpus."
            )
        )

        cfg_card = Card("Human Peer Comparison && LOPO Robustness Setup")
        outer.addWidget(cfg_card)

        recent_keys = [""] + list(self._recent_map.keys())
        default_target = recent_keys[1] if len(recent_keys) > 1 else ""
        self.cb_pr_target, self.pr_target_report = _make_combo(
            recent_keys, default_target, editable=True, min_width=240
        )
        self.cb_pr_target.currentIndexChanged.connect(self._on_peer_target_changed)

        default_corpus = os.path.join(_HERE, "corpora", "bullet_1plus0_2300_plus.pgn")
        corpora_choices = self._corpora_list or [default_corpus]
        if default_corpus not in corpora_choices and corpora_choices:
            default_corpus = corpora_choices[0]
        self.cb_pr_corpus, self.pr_corpus = _make_combo(
            corpora_choices, default_corpus, editable=True, min_width=260
        )
        self.cb_pr_corpus.currentTextChanged.connect(self._on_peer_corpus_changed)

        edt_rmin, self.pr_rmin = _make_line_edit("2500", fixed_width=58)
        edt_rmax, self.pr_rmax = _make_line_edit("2800", fixed_width=58)
        edt_tc, self.pr_tc = _make_line_edit("60+0", fixed_width=66)
        edt_ming, self.pr_min_games = _make_line_edit("20", fixed_width=48)
        edt_rand, self.pr_random_k = _make_line_edit("6", fixed_width=46)
        edt_seed, self.pr_seed = _make_line_edit("42", fixed_width=52)
        edt_workers, self.pr_workers = _make_line_edit("6", fixed_width=46)
        edt_users, self.pr_users = _make_line_edit(
            "", placeholder="Optional usernames (comma/space, corpus or live)", min_width=200
        )
        cb_psite, self.pr_site = _make_combo(["lichess", "chess_com"], "lichess", fixed_width=102)
        chk_fetch, self.pr_fetch_live = _make_checkbox("Fetch missing live", checked=True)

        r0 = QHBoxLayout()
        r0.setSpacing(8)
        r0.addWidget(_field_label("Target report"))
        r0.addWidget(self.cb_pr_target, 1)
        r0.addWidget(
            _make_browse_btn(lambda: self._pick(self.pr_target_report, "JSON Files (*.json)", _RUNS_DIR))
        )
        r0.addWidget(_field_label("Corpus PGN"))
        r0.addWidget(self.cb_pr_corpus, 1)
        r0.addWidget(
            _make_browse_btn(lambda: self._pick(self.pr_corpus, "PGN Files (*.pgn)", os.path.join(_HERE, "corpora")))
        )
        cfg_card.body.addLayout(r0)

        r1 = QHBoxLayout()
        r1.setSpacing(7)
        r1.addWidget(_field_label("Elo"))
        r1.addWidget(edt_rmin)
        r1.addWidget(_field_label("–"))
        r1.addWidget(edt_rmax)
        r1.addWidget(_field_label("TC"))
        r1.addWidget(edt_tc)
        r1.addWidget(_field_label("Min games"))
        r1.addWidget(edt_ming)
        r1.addWidget(_field_label("Random peers"))
        r1.addWidget(edt_rand)
        r1.addWidget(_field_label("Seed"))
        r1.addWidget(edt_seed)
        r1.addWidget(_field_label("Workers"))
        r1.addWidget(edt_workers)
        r1.addWidget(_field_label("Users"))
        r1.addWidget(edt_users, 1)
        r1.addWidget(cb_psite)
        r1.addWidget(chk_fetch)
        cfg_card.body.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(8)
        self.pr_run_btn = QPushButton("Run Peer && LOPO Audit")
        self.pr_run_btn.setObjectName("PrimaryButton")
        self.pr_run_btn.clicked.connect(self._on_peers_run)
        r2.addWidget(self.pr_run_btn)

        self.pr_resample_btn = QPushButton("↻ Resample Peers")
        self.pr_resample_btn.setObjectName("AccentButton")
        self.pr_resample_btn.setToolTip("Draw a fresh random set of human peers from the loaded audit")
        self.pr_resample_btn.clicked.connect(self._on_peers_resample)
        r2.addWidget(self.pr_resample_btn)

        r2.addWidget(_field_label("View"))
        self.cb_pr_view, self.pr_view_mode = _make_combo(
            ["Human Peer Comparison", "Metric Robustness (LOPO FPR)"],
            "Human Peer Comparison",
            fixed_width=230,
        )
        self.cb_pr_view.currentIndexChanged.connect(lambda _i: self._render_peer_audit())
        r2.addWidget(self.cb_pr_view)

        btn_open_pa = QPushButton("Open Audit JSON...")
        btn_open_pa.setObjectName("SmallButton")
        btn_open_pa.clicked.connect(self._on_open_peer_audit)
        r2.addWidget(btn_open_pa)

        self.pr_stop_btn = QPushButton("Stop")
        self.pr_stop_btn.setObjectName("DangerButton")
        self.pr_stop_btn.setEnabled(False)
        self.pr_stop_btn.clicked.connect(self._on_peers_stop)
        r2.addWidget(self.pr_stop_btn)

        self.pr_status = QLabel()
        self.pr_status.setObjectName("StatusPill")
        set_pill_state(self.pr_status, "idle", "muted")
        r2.addWidget(self.pr_status)
        r2.addStretch(1)
        cfg_card.body.addLayout(r2)

        vsplit = QSplitter(Qt.Orientation.Vertical)
        vsplit.setChildrenCollapsible(False)

        hsplit = QSplitter(Qt.Orientation.Horizontal)
        hsplit.setChildrenCollapsible(False)

        btn_pr_overview = QPushButton("⟵ Overview")
        btn_pr_overview.setObjectName("SmallButton")
        btn_pr_overview.clicked.connect(self._show_peer_overview)
        p_chart_card = Card(
            "Peer && LOPO Chart",
            subtitle="Click any feature row on the right to inspect the per-account human distribution & peer pins",
            right_widget=btn_pr_overview,
        )

        self.peer_summary_lbl = QLabel("")
        self.peer_summary_lbl.setWordWrap(True)
        self.peer_summary_lbl.setStyleSheet(
            f"font-weight: 600; font-size: 11.5px; color: {COLORS['fg']};"
        )
        self.peer_summary_lbl.setVisible(False)
        p_chart_card.body.addWidget(self.peer_summary_lbl)

        self.peer_fig = Figure(figsize=(5.6, 4.6), dpi=96, facecolor=COLORS["console_bg"])
        self.peer_ax = self.peer_fig.add_subplot(111)
        self.peer_canvas = FigureCanvasQTAgg(self.peer_fig)
        self.peer_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        p_chart_card.body.addWidget(self.peer_canvas, 1)
        self._draw_peer_empty()

        p_table_card = Card(
            "Account Comparison / Metric Robustness Table",
            subtitle="Red: |player_z| ≥ 2 (or LOPO FPR > 12%) · Amber: |player_z| ≥ 1.5 (or FPR 8–12%)",
        )
        self.peer_tree = QTableWidget(0, 6)
        self.peer_tree.setAlternatingRowColors(True)
        self.peer_tree.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.peer_tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.peer_tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.peer_tree.verticalHeader().setVisible(False)
        self.peer_tree.verticalHeader().setDefaultSectionSize(26)
        self.peer_tree.itemSelectionChanged.connect(self._on_peer_feature_select)
        p_table_card.body.addWidget(self.peer_tree, 1)

        hsplit.addWidget(p_chart_card)
        hsplit.addWidget(p_table_card)
        hsplit.setStretchFactor(0, 5)
        hsplit.setStretchFactor(1, 6)
        hsplit.setSizes([580, 740])

        p_log_card = Card("Peer && LOPO Audit Log")
        self.peer_log = _make_console(min_height=76)
        p_log_card.body.addWidget(self.peer_log, 1)

        vsplit.addWidget(hsplit)
        vsplit.addWidget(p_log_card)
        vsplit.setStretchFactor(0, 6)
        vsplit.setStretchFactor(1, 1)
        vsplit.setSizes([560, 95])

        outer.addWidget(vsplit, 1)

        default_audit = os.path.join(_RUNS_DIR, "gui_peers", "peer_audit.json")
        if os.path.isfile(default_audit):
            try:
                self._load_peer_audit_json(default_audit)
            except Exception:
                pass

    def _on_peer_target_changed(self, _index: int = -1) -> None:
        if not self.current_peer_audit:
            return
        target_p = self._resolve_peer_target_path()
        if not target_p or not os.path.isfile(target_p):
            return
        try:
            retarget_peer_audit(self.current_peer_audit, target_p)
            self._render_peer_audit()
        except (OSError, ValueError, KeyError):
            pass

    def _on_peer_corpus_changed(self, text: str) -> None:
        base = os.path.basename(text).lower()
        if "blitz_3plus0" in base or "180" in base:
            self.pr_tc.set("180+0")
            if self.pr_min_games.get().strip() == "20":
                self.pr_min_games.set("12")
        elif "bullet_1plus0" in base or "60" in base:
            self.pr_tc.set("60+0")
            if self.pr_min_games.get().strip() == "12":
                self.pr_min_games.set("20")

    def _parse_peer_users(self) -> list[str]:
        raw = self.pr_users.get().replace(",", " ")
        return [u.strip() for u in raw.split() if u.strip()]

    def _resolve_peer_target_path(self) -> str:
        raw = self.pr_target_report.get().strip()
        if not raw:
            return ""
        return self._recent_map.get(raw, raw)

    def _peers_cmd(self) -> tuple[list[str], str]:
        workdir = os.path.join(_RUNS_DIR, "gui_peers")
        out_json = os.path.join(workdir, "peer_audit.json")
        out_md = os.path.join(workdir, "peer_audit.md")
        corpus = self.pr_corpus.get().strip()
        if not corpus:
            raise ValueError("Provide a Corpus PGN path.")
        argv = [
            sys.executable, "-u", "-m", "cheat_detection.analyze", "peers",
            "--corpus", corpus,
            "--rating", str(int(self.pr_rmin.get())), str(int(self.pr_rmax.get())),
            "--tc", self.pr_tc.get().strip() or "60+0",
            "--min-games", str(int(self.pr_min_games.get() or 12)),
            "--random-peers", str(int(self.pr_random_k.get() or 0)),
            "--seed", str(int(self.pr_seed.get() or 42)),
            "--workers", str(int(self.pr_workers.get() or 4)),
            "--peer-site", self.pr_site.get().strip() or "lichess",
            "--out-json", out_json,
            "--out-md", out_md,
        ]
        target_p = self._resolve_peer_target_path()
        if target_p:
            argv += ["--target-report", target_p]
        users = self._parse_peer_users()
        if users:
            argv += ["--peer-users", *users]
        if not self.pr_fetch_live.get():
            argv.append("--no-fetch-missing")
        return argv, out_json

    def _on_peers_run(self) -> None:
        if self.peer_proc and self.peer_proc.poll() is None:
            QMessageBox.information(self, "Busy", "A peer audit is already running.")
            return
        try:
            argv, out_json = self._peers_cmd()
        except ValueError as e:
            QMessageBox.critical(self, "Bad input", str(e))
            return
        self.peer_audit_json = out_json
        self.peer_log.clear()
        self.q.put(("peerlog", "$ " + " ".join(argv[3:])))
        self.pr_run_btn.setEnabled(False)
        self.pr_stop_btn.setEnabled(True)
        set_pill_state(self.pr_status, "running...", "accent")
        self.peer_proc = subprocess.Popen(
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
                self.q.put(("peerlog", line.rstrip("\n")))
            self.q.put(("peerdone", proc.wait()))

        threading.Thread(target=pump, args=(self.peer_proc,), daemon=True).start()

    def _on_peers_stop(self) -> None:
        if self.peer_proc and self.peer_proc.poll() is None:
            terminate_process_group(self.peer_proc)
            self.q.put(("peerlog", "[stopped by user]"))

    def _on_open_peer_audit(self) -> None:
        start_dir = os.path.join(_RUNS_DIR, "gui_peers")
        if not os.path.isdir(start_dir):
            start_dir = _RUNS_DIR if os.path.isdir(_RUNS_DIR) else _HERE
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Peer Audit JSON", start_dir, "JSON Files (*.json);;All Files (*)"
        )
        if path:
            self._load_peer_audit_json(path)

    def _load_peer_audit_json(self, path: str) -> None:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            if "lopo_features" not in data or "corpus_accounts" not in data:
                raise ValueError("Selected JSON is not a Peer & LOPO Audit file.")
            self.current_peer_audit = data
            self._peer_selected_key = None
            self._render_peer_audit()
        except (OSError, ValueError, KeyError) as e:
            QMessageBox.critical(self, "Cannot open peer audit", str(e))

    def _on_peers_resample(self) -> None:
        if not self.current_peer_audit:
            QMessageBox.information(
                self,
                "No Peer Audit Loaded",
                "Run a Peer & LOPO Audit first (or open a saved peer_audit.json), "
                "then click Resample Peers to draw fresh random humans instantly.",
            )
            return
        try:
            new_seed = int(self.pr_seed.get() or 42) + 1
            k = max(0, int(self.pr_random_k.get() or 6))
        except ValueError:
            new_seed, k = 43, 6
        self.pr_seed.set(str(new_seed))
        users = self._parse_peer_users()
        self.current_peer_audit["selected_peers"] = select_peers(
            self.current_peer_audit,
            random_peers=k,
            peer_users=users,
            seed=new_seed,
        )
        missing = [
            u for u in users
            if u.lower() not in {p["player"].lower() for p in self.current_peer_audit["selected_peers"]}
        ]
        if missing:
            self._append_console(
                self.peer_log,
                f"[note] Username(s) not in loaded corpus: {', '.join(missing)} — click 'Run Peer & LOPO Audit' to fetch them live.",
            )
        self._render_peer_audit()

    def _draw_peer_empty(self) -> None:
        self.peer_ax.clear()
        self._style_axes(self.peer_ax)
        self.peer_ax.set_xticks([])
        self.peer_ax.set_yticks([])
        self.peer_ax.text(
            0.5,
            0.5,
            "Run Peer & LOPO Audit to compare against\nrandom or specified real human accounts",
            ha="center",
            va="center",
            color=COLORS["muted"],
            fontsize=10.5,
            transform=self.peer_ax.transAxes,
        )
        self.peer_canvas.draw()

    def _show_peer_overview(self) -> None:
        self._peer_selected_key = None
        self.peer_tree.clearSelection()
        self._draw_peer_chart()

    def _on_peer_feature_select(self) -> None:
        items = self.peer_tree.selectedItems()
        if not items:
            return
        first = self.peer_tree.item(items[0].row(), 0)
        if first is not None:
            key = first.data(Qt.ItemDataRole.UserRole)
            if key:
                self._peer_selected_key = key
                self._draw_peer_chart()

    def _render_peer_audit(self) -> None:
        audit = self.current_peer_audit
        if not audit:
            self._draw_peer_empty()
            return

        hs = audit["human_account_summary"]
        target = audit.get("target")
        peers = audit.get("selected_peers") or []
        peer_str = ", ".join(
            f"{p['player']} ({p['n_outliers']} out, |pz|={p['mean_abs_pz']:.2f})"
            for p in peers[:6]
        )
        if len(peers) > 6:
            peer_str += f", +{len(peers) - 6} more"
        n_features = len(audit.get("lopo_features") or [])
        t_str = (
            f"Target {target['player']}: {target['n_outliers']}/{n_features} outliers, "
            f"mean|pz|={target['mean_abs_pz']:.2f}, max|pz|={target['max_abs_pz']:.2f}  ·  "
            if target
            else ""
        )
        self.peer_summary_lbl.setText(
            f"{t_str}Human LOPO ({audit['n_qualifying_accounts']} accts): "
            f"median {hs['outliers_median']:.0f} out (p95={hs['outliers_p95']:.0f}), "
            f"median mean|pz|={hs['mean_abs_pz_median']:.2f}  ·  Peers: {peer_str or 'none'}"
        )
        self.peer_summary_lbl.setVisible(True)

        is_lopo_mode = "Robustness" in self.pr_view_mode.get()
        self.peer_tree.blockSignals(True)
        self.peer_tree.setRowCount(0)

        if is_lopo_mode:
            cols = ["Feature", "nAcc", "Human Pop ± bt_sd", "SNR", "LOPO ≥2σ", "LOPO ≥3σ", "Target (pz / pct)"]
            self.peer_tree.setColumnCount(len(cols))
            self.peer_tree.setHorizontalHeaderLabels(cols)
            hdr = self.peer_tree.horizontalHeader()
            hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            for ci, w in [(1, 52), (2, 134), (3, 56), (4, 78), (5, 78), (6, 146)]:
                hdr.setSectionResizeMode(ci, QHeaderView.ResizeMode.Interactive)
                self.peer_tree.setColumnWidth(ci, w)

            rows = sorted(
                audit["lopo_features"],
                key=lambda r: -(abs(r["target_pz"]) if r.get("target_pz") is not None else (r.get("fpr_2sigma_pct") or 0.0) / 20.0),
            )
            for ri, lf in enumerate(rows):
                self.peer_tree.insertRow(ri)
                pm = (
                    f"{lf['pop_mean']:.3f}±{lf['between_std']:.3f}"
                    if lf.get("pop_mean") is not None and lf.get("between_std") is not None
                    else "n/a"
                )
                snr = f"{lf['bt_to_raw']:.2f}" if lf.get("bt_to_raw") is not None else "n/a"
                f2 = lf.get("fpr_2sigma_pct")
                f3 = lf.get("fpr_3sigma_pct")
                f2_s = f"{f2:.1f}%" if f2 is not None else "n/a"
                f3_s = f"{f3:.1f}%" if f3 is not None else "n/a"
                if lf.get("target_value") is not None:
                    pz_v = lf.get("target_pz")
                    pz_s = f"{pz_v:+.2f}" if pz_v is not None else "band"
                    pct_v = lf.get("target_human_pct")
                    pct_s = f"p{pct_v:.0f}" if pct_v is not None else ""
                    t_s = f"{lf['target_value']:.3f} ({pz_s} {pct_s})"
                else:
                    t_s = "—"

                vals = (lf["label"], str(lf["n_accounts"]), pm, snr, f2_s, f3_s, t_s)
                for ci, txt in enumerate(vals):
                    item = QTableWidgetItem(txt)
                    if ci == 0:
                        item.setData(Qt.ItemDataRole.UserRole, lf["key"])
                        item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                    else:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
                    if ci == 4 and f2 is not None:
                        if f2 > 12.0:
                            item.setBackground(QColor(COLORS["red_soft"]))
                            item.setForeground(QColor("#fca5a5"))
                        elif f2 > 8.0:
                            item.setBackground(QColor(COLORS["amber_soft"]))
                            item.setForeground(QColor("#fcd34d"))
                    elif ci == 6 and lf.get("target_outlier"):
                        item.setBackground(QColor(COLORS["red_soft"]))
                        item.setForeground(QColor("#fca5a5"))
                    self.peer_tree.setItem(ri, ci, item)
        else:
            headers = ["Feature", "Human Pop ± bt_sd"]
            if target:
                headers.append(f"★ {target['player']} ({target['n_games']}g)")
            for p in peers:
                elo_tag = f"{p['elo_mean']:.0f}," if p.get("elo_mean") else ""
                headers.append(f"{p['player']} ({elo_tag}{p['n_games']}g)")

            self.peer_tree.setColumnCount(len(headers))
            self.peer_tree.setHorizontalHeaderLabels(headers)
            hdr = self.peer_tree.horizontalHeader()
            hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
            self.peer_tree.setColumnWidth(0, 210)
            hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
            self.peer_tree.setColumnWidth(1, 128)
            for ci in range(2, len(headers)):
                hdr.setSectionResizeMode(ci, QHeaderView.ResizeMode.Interactive)
                self.peer_tree.setColumnWidth(ci, 134)

            rows = sorted(
                audit["lopo_features"],
                key=lambda r: -(abs(r["target_pz"]) if r.get("target_pz") is not None else 0.0),
            )
            accts_cols = ([target] if target else []) + peers
            for ri, lf in enumerate(rows):
                self.peer_tree.insertRow(ri)
                key = lf["key"]
                pm = (
                    f"{lf['pop_mean']:.3f}±{lf['between_std']:.3f}"
                    if lf.get("pop_mean") is not None and lf.get("between_std") is not None
                    else "n/a"
                )
                it0 = QTableWidgetItem(lf["label"])
                it0.setData(Qt.ItemDataRole.UserRole, key)
                it0.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                self.peer_tree.setItem(ri, 0, it0)

                it1 = QTableWidgetItem(pm)
                it1.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
                self.peer_tree.setItem(ri, 1, it1)

                for offset, acct in enumerate(accts_cols):
                    val = (acct["features"].get(key) or {}).get("mean")
                    pz = acct["player_z"].get(key)
                    is_out = key in (acct.get("outliers") or [])
                    if val is None:
                        txt = "n/a"
                    elif pz is not None:
                        txt = f"{val:.3f} ({pz:+.2f})"
                    else:
                        txt = f"{val:.3f}"
                    item = QTableWidgetItem(txt)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
                    if is_out:
                        item.setBackground(QColor(COLORS["red_soft"]))
                        item.setForeground(QColor("#fca5a5"))
                    elif pz is not None and abs(pz) >= 1.5:
                        item.setBackground(QColor(COLORS["amber_soft"]))
                        item.setForeground(QColor("#fcd34d"))
                    self.peer_tree.setItem(ri, 2 + offset, item)

        self.peer_tree.blockSignals(False)
        self._draw_peer_chart()

    def _draw_peer_chart(self) -> None:
        audit = self.current_peer_audit
        if not audit:
            self._draw_peer_empty()
            return
        if self._peer_selected_key:
            self._draw_peer_drilldown(self._peer_selected_key)
            return

        is_lopo_mode = "Robustness" in self.pr_view_mode.get()
        self.peer_ax.clear()
        self._style_axes(self.peer_ax)

        if is_lopo_mode:
            rows = [r for r in audit["lopo_features"] if r.get("fpr_2sigma_pct") is not None]
            rows.sort(key=lambda r: r["fpr_2sigma_pct"])
            labels = [r["label"] for r in rows]
            fprs = [r["fpr_2sigma_pct"] for r in rows]
            colors = [
                COLORS["red"]
                if v > 12.0
                else COLORS["amber"]
                if v > 8.0
                else COLORS["accent"]
                for v in fprs
            ]
            self.peer_ax.barh(range(len(fprs)), fprs, color=colors, edgecolor="none", height=0.72)
            self.peer_ax.set_yticks(range(len(fprs)))
            self.peer_ax.set_yticklabels(labels, fontsize=5.8 if len(fprs) > 22 else 6.8, color=COLORS["fg"])
            self.peer_ax.set_ylim(-0.7, max(len(fprs) - 0.3, 1))
            self.peer_ax.axvline(5.0, color="#4ade80", lw=1.1, ls="--", label="nominal 5% (2σ)")
            self.peer_ax.axvline(10.0, color=COLORS["amber"], lw=0.9, ls=":", alpha=0.8)
            self.peer_ax.grid(axis="x", color=COLORS["border"], alpha=0.35, lw=0.6)
            self.peer_ax.set_xlabel("Held-out real human false-positive rate (%)", fontsize=8)
            self.peer_ax.set_title(
                f"LOPO Innocent-Human False-Positive Rate ({audit['n_qualifying_accounts']} accounts)",
                fontsize=9.2,
                pad=5,
            )
            leg = self.peer_ax.legend(
                fontsize=7.2, facecolor=COLORS["surface"], edgecolor=COLORS["border"], labelcolor=COLORS["fg"]
            )
            if leg is not None:
                leg.get_frame().set_alpha(0.9)
        else:
            target = audit.get("target")
            peers = audit.get("selected_peers") or []
            corpus_accts = audit.get("corpus_accounts") or []
            rows = [r for r in audit["lopo_features"] if r.get("between_std") is not None]
            rows.sort(key=lambda r: abs(r["target_pz"]) if r.get("target_pz") is not None else 0.0)
            keys = [r["key"] for r in rows]
            labels = [r["label"] for r in rows]

            # Background grey cloud of all real corpus accounts' LOPO player_z
            bg_x, bg_y = [], []
            for yi, k in enumerate(keys):
                for a in corpus_accts:
                    pz = a["player_z"].get(k)
                    if pz is not None and abs(pz) <= 6.5:
                        bg_x.append(pz)
                        bg_y.append(yi)
            if bg_x:
                self.peer_ax.scatter(
                    bg_x, bg_y, s=11, color=COLORS["muted"], alpha=0.18, linewidths=0,
                    label=f"all corpus humans ({len(corpus_accts)})",
                )

            peer_palette = ["#38bdf8", "#4ade80", "#c084fc", "#f472b6", "#2dd4bf", "#a3e635", "#fb923c", "#818cf8"]
            for pi, p in enumerate(peers[:8]):
                px, py = [], []
                for yi, k in enumerate(keys):
                    pz = p["player_z"].get(k)
                    if pz is not None:
                        px.append(max(-6.2, min(6.2, pz)))
                        py.append(yi)
                if px:
                    self.peer_ax.scatter(
                        px, py, s=26, color=peer_palette[pi % len(peer_palette)], alpha=0.88,
                        edgecolors="none", zorder=3,
                        label=f"{p['player']} ({p['n_outliers']} out)",
                    )

            if target:
                tx, ty = [], []
                for yi, k in enumerate(keys):
                    pz = target["player_z"].get(k)
                    if pz is not None:
                        tx.append(max(-6.2, min(6.2, pz)))
                        ty.append(yi)
                if tx:
                    self.peer_ax.scatter(
                        tx, ty, s=46, marker="D", color=COLORS["amber"], edgecolors="#ffffff",
                        linewidths=0.6, zorder=5,
                        label=f"★ {target['player']} ({target['n_outliers']} out)",
                    )

            self.peer_ax.set_yticks(range(len(keys)))
            self.peer_ax.set_yticklabels(labels, fontsize=5.8 if len(keys) > 22 else 6.8, color=COLORS["fg"])
            self.peer_ax.set_ylim(-0.7, max(len(keys) - 0.3, 1))
            self.peer_ax.axvline(0, color=COLORS["muted"], lw=0.9)
            for x in (-2, 2):
                self.peer_ax.axvline(x, color=COLORS["red"], lw=0.85, ls="--", alpha=0.7)
            self.peer_ax.grid(axis="x", color=COLORS["border"], alpha=0.3, lw=0.6)
            self.peer_ax.set_xlabel("calibrated player_z  (±2σ dashed = 95% human account band)", fontsize=8)
            self.peer_ax.set_title("Target vs. Real Human Peers Across All Features", fontsize=9.2, pad=5)
            leg = self.peer_ax.legend(
                fontsize=6.6, loc="lower right", facecolor=COLORS["surface"],
                edgecolor=COLORS["border"], labelcolor=COLORS["fg"], ncol=1,
            )
            if leg is not None:
                leg.get_frame().set_alpha(0.9)

        self.peer_fig.tight_layout(pad=0.6)
        self.peer_canvas.draw()

    def _draw_peer_drilldown(self, key: str) -> None:
        audit = self.current_peer_audit
        if not audit:
            return
        lf = next((r for r in audit["lopo_features"] if r["key"] == key), None)
        if lf is None:
            return
        label, meaning = FEATURE_META.get(key, (key, ""))
        h_means = lf.get("human_account_means") or []
        target = audit.get("target")
        peers = audit.get("selected_peers") or []

        self.peer_ax.clear()
        self._style_axes(self.peer_ax)

        if h_means:
            self.peer_ax.hist(
                h_means,
                bins=min(28, max(10, len(h_means) // 5)),
                density=True,
                color=COLORS["accent"],
                alpha=0.42,
                label=f"real human account means (n={len(h_means)})",
            )
        if lf.get("band_2p5") is not None and lf.get("band_97p5") is not None:
            self.peer_ax.axvline(lf["band_2p5"], color=COLORS["red"], lw=0.85, ls=":", alpha=0.75, label="human 2.5–97.5% band")
            self.peer_ax.axvline(lf["band_97p5"], color=COLORS["red"], lw=0.85, ls=":", alpha=0.75)

        peer_palette = ["#38bdf8", "#4ade80", "#c084fc", "#f472b6", "#2dd4bf", "#a3e635", "#fb923c", "#818cf8"]
        for pi, p in enumerate(peers[:8]):
            pv = (p["features"].get(key) or {}).get("mean")
            pz = p["player_z"].get(key)
            if pv is not None:
                pzs = f", pz={pz:+.2f}" if pz is not None else ""
                self.peer_ax.axvline(
                    pv,
                    color=peer_palette[pi % len(peer_palette)],
                    lw=1.35,
                    ls="--",
                    alpha=0.9,
                    label=f"{p['player']}: {pv:.3f}{pzs}",
                )

        if target:
            tv = (target["features"].get(key) or {}).get("mean")
            tpz = target["player_z"].get(key)
            if tv is not None:
                tpzs = f", pz={tpz:+.2f}" if tpz is not None else ""
                pct = f", p{lf['target_human_pct']:.0f}" if lf.get("target_human_pct") is not None else ""
                self.peer_ax.axvline(
                    tv,
                    color=COLORS["amber"],
                    lw=2.3,
                    label=f"★ {target['player']}: {tv:.3f}{tpzs}{pct}",
                )

        f2 = f"{lf['fpr_2sigma_pct']:.1f}%" if lf.get("fpr_2sigma_pct") is not None else "n/a"
        self.peer_ax.set_title(f"{label}   (LOPO human FPR ≥2σ: {f2})", fontsize=9.6, pad=7)
        self.peer_ax.set_xlabel(meaning, fontsize=8.2)
        self.peer_ax.set_ylabel("account density", fontsize=8.2)
        self.peer_ax.grid(color=COLORS["border"], alpha=0.3, lw=0.6)
        leg = self.peer_ax.legend(
            fontsize=6.8, facecolor=COLORS["surface"], edgecolor=COLORS["border"], labelcolor=COLORS["fg"]
        )
        if leg is not None:
            leg.get_frame().set_alpha(0.92)
        self.peer_fig.tight_layout()
        self.peer_canvas.draw()

    # ---------------------------------------------------- live & history tab
    def _build_live_history_tab(self) -> None:
        outer = QVBoxLayout(self.tab_live)
        outer.setContentsMargins(2, 6, 2, 2)
        outer.setSpacing(8)

        outer.addWidget(
            _make_tip_banner(
                "Automatic post-game human-likeness monitor (1 low-priority background thread, synced with "
                "the Controller GUI History tab). Every game is scored against a multi-factor baseline "
                "conditioned on effective clock, Arena berserk asymmetry, rating band, and rating difference. "
                "Click any row to inspect its 5 behavioural families."
            )
        )

        # Control bar
        ctrl = Card("Auto-Audit & Rolling Window")
        outer.addWidget(ctrl)

        r1 = QHBoxLayout()
        r1.setSpacing(10)

        self.chk_live_auto = QCheckBox("Auto-Audit (1 low-priority thread)")
        self.chk_live_auto.setChecked(self._audit_settings.enabled)
        self.chk_live_auto.toggled.connect(self._on_live_settings_changed)
        r1.addWidget(self.chk_live_auto)

        self.chk_live_dyn = QCheckBox("Dynamic TC expand")
        self.chk_live_dyn.setChecked(self._audit_settings.dynamic_expand_tc)
        self.chk_live_dyn.setToolTip(
            "Automatically stream & index missing time controls on demand from the local Lichess .pgn.zst dump"
        )
        self.chk_live_dyn.toggled.connect(self._on_live_settings_changed)
        r1.addWidget(self.chk_live_dyn)

        r1.addWidget(_field_label("Rolling window:"))
        self.spn_live_window = QSpinBox()
        self.spn_live_window.setRange(2, 100)
        self.spn_live_window.setSuffix("g")
        self.spn_live_window.setFixedWidth(68)
        self.spn_live_window.setValue(self._audit_settings.rolling_window)
        self.spn_live_window.valueChanged.connect(self._on_live_settings_changed)
        r1.addWidget(self.spn_live_window)

        r1.addWidget(_field_label("Pool:"))
        self.cb_live_pool = QComboBox()
        self.cb_live_pool.addItem("All Pools")
        self.cb_live_pool.setMinimumWidth(160)
        self.cb_live_pool.currentIndexChanged.connect(self._render_live_history)
        r1.addWidget(self.cb_live_pool)

        r1.addStretch(1)

        self.btn_live_audit = QPushButton("Audit Unanalysed")
        self.btn_live_audit.setObjectName("PrimaryButton")
        self.btn_live_audit.clicked.connect(lambda: self._run_live_backfill(force=False))
        r1.addWidget(self.btn_live_audit)

        self.btn_live_reaudit = QPushButton("Re-audit All")
        self.btn_live_reaudit.setObjectName("SmallButton")
        self.btn_live_reaudit.clicked.connect(lambda: self._run_live_backfill(force=True))
        r1.addWidget(self.btn_live_reaudit)

        btn_ref = QPushButton("↻ Refresh")
        btn_ref.setObjectName("SmallButton")
        btn_ref.clicked.connect(self._refresh_live_history)
        r1.addWidget(btn_ref)

        ctrl.body.addLayout(r1)

        # Status & summary row
        r2 = QHBoxLayout()
        r2.setSpacing(10)
        self.live_risk_pill = QLabel()
        self.live_risk_pill.setObjectName("StatusPill")
        set_pill_state(self.live_risk_pill, "○ No audited games", "muted")
        r2.addWidget(self.live_risk_pill)

        self.live_index_lbl = QLabel("")
        self.live_index_lbl.setObjectName("MutedLabel")
        r2.addWidget(self.live_index_lbl, 1)

        self.live_back_btn = QPushButton("⟵ Trajectory")
        self.live_back_btn.setObjectName("SmallButton")
        self.live_back_btn.setVisible(False)
        self.live_back_btn.clicked.connect(self._live_back_to_trajectory)
        r2.addWidget(self.live_back_btn)

        self.live_status_pill = QLabel()
        self.live_status_pill.setObjectName("StatusPill")
        set_pill_state(self.live_status_pill, "idle", "muted")
        r2.addWidget(self.live_status_pill)
        ctrl.body.addLayout(r2)

        # Splitter: Trajectory / Family chart (top) + Historic games table (bottom)
        split = QSplitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)

        self.live_fig = Figure(figsize=(8.0, 3.3), dpi=100, facecolor=COLORS["console_bg"])
        self.live_ax = self.live_fig.add_subplot(111)
        self._style_axes(self.live_ax)
        self.live_canvas = FigureCanvasQTAgg(self.live_fig)
        self.live_canvas.setMinimumHeight(210)
        split.addWidget(self.live_canvas)

        self.live_table = QTableWidget(0, 9)
        self.live_table.setHorizontalHeaderLabels([
            "Date / Time",
            "Site",
            "TC / Mode",
            "Elo vs Opp",
            "Moves",
            "Matched Cell",
            "Game Risk",
            f"Rolling ({self._audit_settings.rolling_window}g)",
            "Top Tells",
        ])
        self.live_table.setAlternatingRowColors(True)
        self.live_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.live_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.live_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.live_table.verticalHeader().setVisible(False)
        self.live_table.verticalHeader().setDefaultSectionSize(24)
        self.live_table.itemSelectionChanged.connect(self._on_live_row_selected)

        lhdr = self.live_table.horizontalHeader()
        for col, w in enumerate([138, 76, 118, 96, 54, 210, 94, 98]):
            lhdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.live_table.setColumnWidth(col, w)
        lhdr.setSectionResizeMode(8, QHeaderView.ResizeMode.Stretch)
        split.addWidget(self.live_table)

        split.setSizes([290, 310])
        outer.addWidget(split, 1)

        self._refresh_live_history()

    def _poll_live_history(self) -> None:
        try:
            a_m = DEFAULT_AUDIT_STORE.stat().st_mtime if DEFAULT_AUDIT_STORE.is_file() else -1.0
            s_m = DEFAULT_SETTINGS_PATH.stat().st_mtime if DEFAULT_SETTINGS_PATH.is_file() else -1.0
            h_m = DEFAULT_HISTORY_FILE.stat().st_mtime if DEFAULT_HISTORY_FILE.is_file() else -1.0
            if s_m != self._hist_last_settings_mtime:
                self._hist_last_settings_mtime = s_m
                st = AutoAuditSettings.load(DEFAULT_SETTINGS_PATH)
                self._audit_settings = st
                self.chk_live_auto.blockSignals(True)
                self.chk_live_auto.setChecked(st.enabled)
                self.chk_live_auto.blockSignals(False)
                self.chk_live_dyn.blockSignals(True)
                self.chk_live_dyn.setChecked(st.dynamic_expand_tc)
                self.chk_live_dyn.blockSignals(False)
                if self.spn_live_window.value() != st.rolling_window:
                    self.spn_live_window.blockSignals(True)
                    self.spn_live_window.setValue(st.rolling_window)
                    self.spn_live_window.blockSignals(False)
                    self._refresh_live_history()
            if a_m != self._hist_last_audit_mtime or h_m != self._hist_last_hist_mtime:
                self._refresh_live_history()
            elif self._auto_daemon is not None:
                set_pill_state(
                    self.live_status_pill,
                    self._auto_daemon.status_text,
                    "accent" if self._auto_daemon.is_busy else "muted",
                )
        except OSError:
            pass

    def _on_live_settings_changed(self, *_args) -> None:
        self._audit_settings.enabled = self.chk_live_auto.isChecked()
        self._audit_settings.dynamic_expand_tc = self.chk_live_dyn.isChecked()
        self._audit_settings.rolling_window = int(self.spn_live_window.value())
        self._audit_settings.save(DEFAULT_SETTINGS_PATH)
        if self._audit_settings.enabled and self._auto_daemon is not None:
            self._auto_daemon.wake()
        hdr_item = self.live_table.horizontalHeaderItem(7)
        if hdr_item is not None:
            hdr_item.setText(f"Rolling ({self._audit_settings.rolling_window}g)")
        self._recompute_live_rolling()
        self._render_live_history()

    def _refresh_live_history(self) -> None:
        try:
            self._hist_last_hist_mtime = DEFAULT_HISTORY_FILE.stat().st_mtime if DEFAULT_HISTORY_FILE.is_file() else -1.0
            self._hist_last_audit_mtime = DEFAULT_AUDIT_STORE.stat().st_mtime if DEFAULT_AUDIT_STORE.is_file() else -1.0
            self._hist_last_settings_mtime = DEFAULT_SETTINGS_PATH.stat().st_mtime if DEFAULT_SETTINGS_PATH.is_file() else -1.0
        except OSError:
            pass

        self._hist_records = load_game_history(DEFAULT_HISTORY_FILE, enrich_urls=True)
        self._hist_speeds = resolve_record_speeds(self._hist_records)
        self._hist_audits = load_audit_store(DEFAULT_AUDIT_STORE)
        self._recompute_live_rolling()

        idx = ContextBaselineIndex.load(DEFAULT_INDEX_PATH)
        if idx.cells:
            self.live_index_lbl.setText(
                f"Indexed grid: {len(idx.cells)} cells • TCs: {', '.join(idx.indexed_tcs)} • "
                f"Audited: {len(self._hist_audits)}/{len(self._hist_records)}"
            )
        else:
            self.live_index_lbl.setText("Baseline index not found (context_index.json).")

        prev_pool = self.cb_live_pool.currentText()
        pools = sorted({
            f"{r.site} • {self._hist_speeds.get(r.game_id, 'unknown')}"
            for r in self._hist_records
        })
        self.cb_live_pool.blockSignals(True)
        self.cb_live_pool.clear()
        self.cb_live_pool.addItem("All Pools")
        for p in pools:
            self.cb_live_pool.addItem(p)
        pidx = self.cb_live_pool.findText(prev_pool)
        self.cb_live_pool.setCurrentIndex(pidx if pidx >= 0 else 0)
        self.cb_live_pool.blockSignals(False)

        self._render_live_history()

    def _recompute_live_rolling(self) -> None:
        w = int(self.spn_live_window.value())
        ordered = [
            (r.game_id, (r.site or "unknown", r.account or "", self._hist_speeds.get(r.game_id, "unknown")))
            for r in self._hist_records
        ]
        self._hist_rolling = compute_rolling_series(ordered, self._hist_audits, window=w)

    def _filtered_live_records(self) -> list:
        sel = self.cb_live_pool.currentText()
        if not sel or sel == "All Pools":
            return list(self._hist_records)
        return [
            r for r in self._hist_records
            if f"{r.site} • {self._hist_speeds.get(r.game_id, 'unknown')}" == sel
        ]

    def _render_live_history(self) -> None:
        recs = self._filtered_live_records()
        # Update KPI pill from latest audited rolling snapshot
        latest_snap: RollingRiskSnapshot | None = None
        for r in reversed(recs):
            sn = self._hist_rolling.get(r.game_id)
            if sn is not None and sn.rolling_risk is not None:
                latest_snap = sn
                break
        if latest_snap is not None and latest_snap.rolling_risk is not None:
            sc = latest_snap.rolling_risk
            tier = risk_tier(sc)
            pill_kind = "green" if sc < 45 else ("amber" if sc < 65 else "red")
            top = f" • {latest_snap.top_tells[0].label} ({latest_snap.top_tells[0].z:+.1f}σ)" if latest_snap.top_tells else ""
            set_pill_state(
                self.live_risk_pill,
                f"● Rolling ({latest_snap.window_n}/{latest_snap.window_target}g): {round(sc)} / 100 {tier}{top}",
                pill_kind,
            )
        else:
            set_pill_state(self.live_risk_pill, "○ No audited games in filter", "muted")

        self._hist_row_records = list(reversed(recs))
        self.live_table.blockSignals(True)
        self.live_table.setRowCount(len(self._hist_row_records))
        muted_col = QColor(COLORS["muted"])
        for row, rec in enumerate(self._hist_row_records):
            aud = self._hist_audits.get(rec.game_id)
            snap = self._hist_rolling.get(rec.game_id)
            tc_mode = (
                f"{aud.effective_tc} ({aud.berserk_mode})"
                if aud and aud.effective_tc
                else (rec.time_control or "—")
            )
            elo_vs = f"{aud.self_elo or rec.self_rating or '?'} vs {aud.opp_elo or rec.opp_rating or '?'}" if aud else (
                f"{rec.self_rating or '?'} vs {rec.opp_rating or '?'}"
            )
            moves_txt = str(aud.n_moves) if aud and aud.n_moves else str(rec.bot_moves)
            cell_txt = aud.matched_cell if aud and aud.matched_cell else (aud.note if aud else "pending")
            gr_txt = format_risk_badge(aud.game_risk, aud.status) if aud else "—"
            rr_txt = (
                f"{round(snap.rolling_risk)} ({risk_tier(snap.rolling_risk)})"
                if snap and snap.rolling_risk is not None
                else "—"
            )
            tells_txt = (
                ", ".join(f"{t.get('label')} ({t.get('z', 0):+.1f}σ)" for t in aud.top_tells[:3])
                if aud and aud.top_tells
                else ""
            )
            vals = [
                rec.started_dt.strftime("%Y-%m-%d %H:%M"),
                rec.site,
                tc_mode,
                elo_vs,
                moves_txt,
                cell_txt,
                gr_txt,
                rr_txt,
                tells_txt,
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col in (4, 6, 7):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                else:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                if col == 6:
                    item.setForeground(QColor(risk_color_hex(aud.game_risk if aud else None, muted=COLORS["muted"])))
                elif col == 7:
                    item.setForeground(QColor(risk_color_hex(snap.rolling_risk if snap else None, muted=COLORS["muted"])))
                elif col == 5 and (aud is None or not aud.matched_cell):
                    item.setForeground(muted_col)
                self.live_table.setItem(row, col, item)
        self.live_table.blockSignals(False)
        self._draw_live_chart()

    def _on_live_row_selected(self) -> None:
        row = self.live_table.currentRow()
        if 0 <= row < len(self._hist_row_records):
            gid = self._hist_row_records[row].game_id
            if gid in self._hist_audits and self._hist_audits[gid].status == "ok":
                self._hist_selected_gid = gid
                self.live_back_btn.setVisible(True)
                self._draw_live_chart()

    def _live_back_to_trajectory(self) -> None:
        self._hist_selected_gid = None
        self.live_back_btn.setVisible(False)
        self.live_table.clearSelection()
        self._draw_live_chart()

    def _draw_live_chart(self) -> None:
        self.live_ax.clear()
        self._style_axes(self.live_ax)

        if self._hist_selected_gid and self._hist_selected_gid in self._hist_audits:
            aud = self._hist_audits[self._hist_selected_gid]
            fams = [f for f in FAMILIES if f in aud.family_scores]
            vals = [aud.family_scores[f] for f in fams]
            if fams:
                colors = [
                    COLORS["red"] if v >= 2.2 else (COLORS["amber"] if v >= 1.3 else COLORS["accent"])
                    for v in vals
                ]
                self.live_ax.barh(range(len(fams)), vals, color=colors, height=0.58)
                self.live_ax.set_yticks(range(len(fams)))
                self.live_ax.set_yticklabels([f.capitalize() for f in fams], fontsize=8.5, color=COLORS["fg"])
                self.live_ax.axvline(2.0, color=COLORS["red"], ls="--", lw=0.9, alpha=0.75)
                self.live_ax.set_xlabel("context-adjusted family anomaly (σ)", fontsize=8.5)
                self.live_ax.set_title(
                    f"Game {aud.game_id}  •  Risk {aud.game_risk:.1f}/100 ({risk_tier(aud.game_risk)})  •  {aud.matched_cell}",
                    fontsize=9.2,
                    pad=6,
                )
                self.live_ax.grid(axis="x", color=COLORS["border"], alpha=0.3, lw=0.6)
            self.live_fig.tight_layout()
            self.live_canvas.draw()
            return

        recs = self._filtered_live_records()
        xs_g, ys_g, cs_g = [], [], []
        xs_r, ys_r = [], []
        for idx, rec in enumerate(recs, start=1):
            aud = self._hist_audits.get(rec.game_id)
            snap = self._hist_rolling.get(rec.game_id)
            if aud and aud.game_risk is not None:
                xs_g.append(idx)
                ys_g.append(aud.game_risk)
                cs_g.append(risk_color_hex(aud.game_risk))
            if snap and snap.rolling_risk is not None:
                xs_r.append(idx)
                ys_r.append(snap.rolling_risk)

        # Risk tier bands
        self.live_ax.axhspan(0, 45, color="#4ade80", alpha=0.05)
        self.live_ax.axhspan(45, 65, color="#fbbf24", alpha=0.06)
        self.live_ax.axhspan(65, 82, color="#fb923c", alpha=0.07)
        self.live_ax.axhspan(82, 100, color="#f87171", alpha=0.08)
        for yline, col in ((45, "#fbbf24"), (65, "#fb923c"), (82, "#f87171")):
            self.live_ax.axhline(yline, color=col, lw=0.75, ls=":", alpha=0.65)

        if xs_g:
            self.live_ax.scatter(xs_g, ys_g, c=cs_g, s=22, alpha=0.72, zorder=3, label="single-game risk")
        if xs_r:
            self.live_ax.plot(
                xs_r, ys_r, color="#38bdf8", lw=2.0, zorder=4,
                label=f"rolling ({self._audit_settings.rolling_window}g) pool risk",
            )
        if not xs_g and not xs_r:
            self.live_ax.text(
                0.5, 0.5, "No audited games yet — click 'Audit Unanalysed' or enable Auto-Audit.",
                transform=self.live_ax.transAxes, ha="center", va="center", color=COLORS["muted"], fontsize=9,
            )

        self.live_ax.set_ylim(0, 100)
        self.live_ax.set_ylabel("Danger Score (0–100)", fontsize=8.5)
        self.live_ax.set_xlabel("Chronological game # (in selected pool)", fontsize=8.5)
        self.live_ax.set_title(
            f"Human-Likeness Danger Trajectory — {self.cb_live_pool.currentText()}",
            fontsize=9.5,
            pad=6,
        )
        self.live_ax.grid(axis="x", color=COLORS["border"], alpha=0.25, lw=0.6)
        if xs_g or xs_r:
            leg = self.live_ax.legend(
                fontsize=7.5, loc="upper left", facecolor=COLORS["surface"],
                edgecolor=COLORS["border"], labelcolor=COLORS["fg"],
            )
            if leg is not None:
                leg.get_frame().set_alpha(0.9)
        self.live_fig.tight_layout()
        self.live_canvas.draw()

    def _run_live_backfill(self, *, force: bool = False) -> None:
        if self._hist_audit_worker and self._hist_audit_worker.is_alive():
            return
        self.btn_live_audit.setEnabled(False)
        self.btn_live_reaudit.setEnabled(False)
        set_pill_state(self.live_status_pill, "auditing history…", "accent")
        records = load_game_history(DEFAULT_HISTORY_FILE, enrich_urls=True)

        def _work() -> None:
            try:
                res = audit_records_batch(
                    records,
                    threads=1,
                    dynamic_expand_tc=self._audit_settings.dynamic_expand_tc,
                    force=force,
                    on_progress=lambda d, t, lbl: self.q.put(("audit_prog", f"{d}/{t} {lbl}")),
                )
                self.q.put(("audit_done", (len(res), "")))
            except Exception as exc:
                self.q.put(("audit_done", (0, str(exc))))

        self._hist_audit_worker = threading.Thread(target=_work, name="cd-gui-backfill", daemon=True)
        self._hist_audit_worker.start()
        self._update_header_pill()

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
                elif kind == "audit_tick":
                    self._refresh_live_history()
                    self._update_header_pill()
                elif kind == "audit_prog":
                    set_pill_state(self.live_status_pill, str(payload), "accent")
                elif kind == "audit_done":
                    cnt, err = payload
                    self.btn_live_audit.setEnabled(True)
                    self.btn_live_reaudit.setEnabled(True)
                    self._refresh_live_history()
                    self._update_header_pill()
                    if err:
                        set_pill_state(self.live_status_pill, "error", "red")
                        QMessageBox.warning(self, "History Audit Failed", err)
                    else:
                        set_pill_state(self.live_status_pill, f"audited {cnt} game(s)", "green")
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
                elif kind == "peerlog":
                    self._append_console(self.peer_log, payload)
                elif kind == "peerdone":
                    self.pr_run_btn.setEnabled(True)
                    self.pr_stop_btn.setEnabled(False)
                    ok = payload == 0
                    set_pill_state(
                        self.pr_status,
                        "done" if ok else f"exited ({payload})",
                        "green" if ok else "red",
                    )
                    if ok and self.peer_audit_json and os.path.exists(self.peer_audit_json):
                        self._load_peer_audit_json(self.peer_audit_json)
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
            p for p in (self.sim_proc, self.sess_proc, self.off_proc, self.peer_proc)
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
        if self._auto_daemon is not None:
            self._auto_daemon.stop()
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
