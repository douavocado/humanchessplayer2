"""100% local Game History tab (KPIs, antialiased rating chart, and clickable URL table)."""
from __future__ import annotations

import csv
import os
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from common.game_history import (
    DEFAULT_HISTORY_FILE,
    GameRecord,
    load_game_history,
    resolve_record_speeds,
)
from common.game_reconcile import (
    STATUS_COLORS,
    GameReconciliation,
    findings_text,
    load_reconcile_store,
    reconcile_record,
    save_reconcile_store,
    status_label,
)
from gui.theme import COLORS, Card

_SPEED_ORDER = ("bullet", "blitz", "rapid", "classical", "unknown")
_SPEED_LABELS = {
    "bullet": "Bullet",
    "blitz": "Blitz",
    "rapid": "Rapid",
    "classical": "Classical",
    "unknown": "Other",
}
_SPEED_COLORS = {
    "bullet": "#f59e0b",
    "blitz": "#3b82f6",
    "rapid": "#22c55e",
    "classical": "#a855f7",
    "unknown": "#60a5fa",
}
_SITE_TITLES = {"lichess": "Lichess", "chess_com": "Chess.com"}


def _pool_label(site: str, account: str, speed: str, show_account: bool = False) -> str:
    site_str = _SITE_TITLES.get(site, site or "Unknown")
    acct_str = f" ({account or 'default'})" if (account or show_account) else ""
    speed_str = _SPEED_LABELS.get(speed, speed.capitalize())
    return f"{site_str}{acct_str} • {speed_str}"


class _RatingChartWidget(QWidget):
    """Antialiased multi-pool (site × account × speed) rating progression chart."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._records: List[GameRecord] = []
        self._speeds: Dict[str, str] = {}
        self._hit_points: List[Tuple[float, float, GameRecord, str]] = []
        self.setMinimumHeight(155)
        self.setMouseTracking(True)

    def set_records(self, records: List[GameRecord], speeds: Dict[str, str]) -> None:
        self._records = list(records)
        self._speeds = dict(speeds)
        pools = self._group_pools()
        rows = 2 if len(pools) > 2 else 1
        target_h = 260 if rows > 1 else 155
        if self.minimumHeight() != target_h:
            self.setMinimumHeight(target_h)
        self.update()

    def _group_pools(self) -> List[Tuple[Tuple[str, str, str], List[GameRecord]]]:
        rated = [r for r in self._records if r.self_rating is not None]
        grouped: Dict[Tuple[str, str, str], List[GameRecord]] = {}
        for rec in rated:
            key = (rec.site or "unknown", rec.account or "", self._speeds.get(rec.game_id, "unknown"))
            grouped.setdefault(key, []).append(rec)

        def _sort_key(k: Tuple[str, str, str]) -> Tuple[int, str, int]:
            site, acct, speed = k
            site_rank = 0 if site == "lichess" else (1 if site == "chess_com" else 2)
            speed_rank = _SPEED_ORDER.index(speed) if speed in _SPEED_ORDER else 99
            return (site_rank, acct.lower(), speed_rank)

        return [(k, grouped[k]) for k in sorted(grouped.keys(), key=_sort_key)]

    @staticmethod
    def _nice_y_bounds(ratings: List[int]) -> Tuple[int, int, List[int]]:
        r_min = min(ratings)
        r_max = max(ratings)
        span = r_max - r_min
        if span == 0:
            step = 10
            mid = int(round(r_min / step)) * step
            lo, hi = mid - step, mid + step
            return lo, hi, [lo, mid, hi]

        raw_step = max(span / 2.0, 5.0)
        step = 100
        for cand in (5, 10, 20, 25, 50, 100, 200):
            if cand >= raw_step:
                step = cand
                break
        else:
            step = int(((raw_step + 99) // 100) * 100)

        lo = (r_min // step) * step
        hi = ((r_max + step - 1) // step) * step
        if hi == lo:
            hi = lo + step
        if (hi - lo) == step:
            lo -= step // 2
            hi += step // 2
            return lo, hi, [lo, (lo + hi) // 2, hi]

        ticks = list(range(lo, hi + 1, step))
        if len(ticks) > 5:
            ticks = [lo, (lo + hi) // 2, hi]
        return lo, hi, ticks

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        c = COLORS

        # Rounded dark chart surface
        bg_path = QPainterPath()
        bg_path.addRoundedRect(0.5, 0.5, w - 1.0, h - 1.0, 7.0, 7.0)
        painter.fillPath(bg_path, QColor(c["console_bg"]))
        painter.setPen(QPen(QColor(c["border"]), 1.0))
        painter.drawPath(bg_path)

        self._hit_points.clear()
        pools = self._group_pools()
        if not pools:
            painter.setPen(QColor(c["muted"]))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "No rated games recorded yet — finished games will appear here automatically.",
            )
            return

        distinct_accounts = {k[1] for k, _ in pools}
        show_account = len(distinct_accounts) > 1 or any(a != "" for a in distinct_accounts)

        n_pools = len(pools)
        cols = 1 if n_pools == 1 else 2
        rows = (n_pools + cols - 1) // cols
        col_gap = 14.0 if cols > 1 else 0.0
        row_gap = 10.0 if rows > 1 else 0.0
        panel_w = (w - col_gap * (cols - 1)) / cols
        panel_h = (h - row_gap * (rows - 1)) / rows

        for idx, ((site, acct, speed), pts) in enumerate(pools):
            r_idx = idx // cols
            c_idx = idx % cols
            x0 = c_idx * (panel_w + col_gap)
            y0 = r_idx * (panel_h + row_gap)
            x1 = x0 + panel_w
            y1 = y0 + panel_h

            if c_idx > 0:
                sep_x = x0 - col_gap / 2.0
                painter.setPen(QPen(QColor(c["border"]), 1.0))
                painter.drawLine(QPointF(sep_x, y0 + 10.0), QPointF(sep_x, y1 - 10.0))
            if r_idx > 0 and c_idx == 0:
                sep_y = y0 - row_gap / 2.0
                painter.setPen(QPen(QColor(c["border"]), 1.0))
                painter.drawLine(QPointF(10.0, sep_y), QPointF(w - 10.0, sep_y))

            title = _pool_label(site, acct, speed, show_account=show_account)
            line_hex = _SPEED_COLORS.get(speed, c["accent"])
            self._draw_subplot(
                painter,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                title=title,
                speed=speed,
                line_hex=line_hex,
                points=pts,
            )

    def _draw_subplot(
        self,
        painter: QPainter,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        title: str,
        speed: str,
        line_hex: str,
        points: List[GameRecord],
    ) -> None:
        c = COLORS
        pad_l, pad_r, pad_t, pad_b = 58.0, 18.0, 28.0, 14.0
        plot_l = x0 + pad_l
        plot_r = x1 - pad_r
        plot_t = y0 + pad_t
        plot_b = y1 - pad_b
        plot_w = max(10.0, plot_r - plot_l)
        plot_h = max(10.0, plot_b - plot_t)

        ratings = [int(r.self_rating) for r in points if r.self_rating is not None]
        lo, hi, ticks = self._nice_y_bounds(ratings)
        y_span = max(1, hi - lo)

        # Title
        title_font = QFont(self.font())
        title_font.setPointSize(9)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor(c["fg"]))
        painter.drawText(
            QPointF(plot_l, y0 + 17.0),
            f"{title}   •   latest {ratings[-1]}   (n={len(points)})",
        )

        # Gridlines & Y labels
        tick_font = QFont(self.font())
        tick_font.setPointSize(8)
        painter.setFont(tick_font)
        grid_pen = QPen(QColor(c["surface_alt"]), 1.0, Qt.PenStyle.DashLine)
        for val in ticks:
            frac = (val - lo) / y_span
            y = plot_t + plot_h * (1.0 - frac)
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(plot_l, y), QPointF(plot_r, y))
            painter.setPen(QColor(c["muted"]))
            painter.drawText(
                int(x0 + 4),
                int(y - 7),
                int(pad_l - 12),
                14,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                str(val),
            )

        # Coordinates
        coords: List[Tuple[float, float, GameRecord]] = []
        n = len(points)
        for idx, rec in enumerate(points):
            assert rec.self_rating is not None
            x = plot_l + (plot_w * 0.5 if n == 1 else plot_w * idx / (n - 1))
            y = plot_t + plot_h * (1.0 - (rec.self_rating - lo) / y_span)
            coords.append((x, y, rec))
            self._hit_points.append((x, y, rec, speed))

        line_color = QColor(line_hex)
        if len(coords) >= 2:
            # Subtle gradient fill under line
            area = QPainterPath()
            area.moveTo(coords[0][0], plot_b)
            for x, y, _ in coords:
                area.lineTo(x, y)
            area.lineTo(coords[-1][0], plot_b)
            area.closeSubpath()

            grad = QLinearGradient(0.0, plot_t, 0.0, plot_b)
            top_col = QColor(line_color)
            top_col.setAlpha(55)
            bot_col = QColor(line_color)
            bot_col.setAlpha(0)
            grad.setColorAt(0.0, top_col)
            grad.setColorAt(1.0, bot_col)
            painter.fillPath(area, QBrush(grad))

            # Line
            line_path = QPainterPath()
            line_path.moveTo(coords[0][0], coords[0][1])
            for x, y, _ in coords[1:]:
                line_path.lineTo(x, y)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(line_color, 2.0))
            painter.drawPath(line_path)

        dot_colors = {
            "win": "#4ade80",
            "loss": "#f87171",
            "draw": "#fbbf24",
        }
        r_px = 4.0 if n <= 45 else 2.5
        outline = QPen(QColor(c["console_bg"]), 1.2)
        for x, y, rec in coords:
            painter.setPen(outline)
            painter.setBrush(QColor(dot_colors.get(rec.result, c["muted"])))
            painter.drawEllipse(QPointF(x, y), r_px, r_px)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        best: Optional[Tuple[float, GameRecord, str]] = None
        for x, y, rec, speed in self._hit_points:
            d2 = (x - pos.x()) ** 2 + (y - pos.y()) ** 2
            if d2 <= 100.0 and (best is None or d2 < best[0]):
                best = (d2, rec, speed)
        if best is not None:
            rec, speed = best[1], best[2]
            delta = f" ({rec.rating_delta:+d})" if rec.rating_delta is not None else ""
            opp = f" vs {rec.opp_rating}" if rec.opp_rating is not None else ""
            acct = f" ({rec.account})" if rec.account else ""
            speed_lbl = _SPEED_LABELS.get(speed, speed.capitalize())
            tip = (
                f"{rec.started_dt.strftime('%Y-%m-%d %H:%M')}  •  {rec.site}{acct} • {speed_lbl}\n"
                f"{rec.result.capitalize()} ({rec.side.capitalize()}, {rec.time_control or '—'})\n"
                f"Rating: {rec.self_rating}{delta}{opp}"
            )
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)


class HistoryTab(QWidget):
    """Displays locally recorded games, rating progression, and local Chrome URLs."""

    #: (done, total, label) emitted from the reconcile worker thread.
    _reconcile_progress = Signal(int, int, str)
    #: (results, error message) emitted when the reconcile worker finishes.
    _reconcile_finished = Signal(object, str)

    def __init__(
        self,
        get_extra_profile_dirs: Callable[[], List[str]],
        history_file: Path = DEFAULT_HISTORY_FILE,
        get_account: Optional[Callable[[], str]] = None,
        open_reconcile_cb: Optional[Callable[[GameReconciliation], None]] = None,
        reconcile_store: Optional[Path] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.get_extra_profile_dirs = get_extra_profile_dirs
        self.history_file = history_file
        self._get_account = get_account or (lambda: os.environ.get("HCP_ACCOUNT", "").strip())
        self._open_reconcile_cb = open_reconcile_cb
        self._reconcile_store = reconcile_store

        self._all_records: List[GameRecord] = []
        self._filtered_records: List[GameRecord] = []
        self._row_records: List[GameRecord] = []
        self._speeds: Dict[str, str] = {}
        self._last_mtime: float = -1.0
        #: game_id -> latest reconciliation result.
        self._reconcile_cache: Dict[str, GameReconciliation] = {}
        self._reconcile_worker: Optional[threading.Thread] = None

        self._reconcile_progress.connect(self._on_reconcile_progress)
        self._reconcile_finished.connect(self._on_reconcile_finished)

        self._build_ui()
        self.refresh()

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_history_file)
        self._poll_timer.start(3000)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 4)
        root.setSpacing(10)

        # ---- Filter & action bar ----
        bar = QHBoxLayout()
        bar.setSpacing(8)

        lbl_site = QLabel("Site")
        lbl_site.setObjectName("FieldLabel")
        bar.addWidget(lbl_site)

        self.cmb_site = QComboBox()
        self.cmb_site.addItems(["All Sites", "lichess", "chess_com"])
        self.cmb_site.setFixedWidth(112)
        self.cmb_site.currentIndexChanged.connect(self._apply_filters)
        bar.addWidget(self.cmb_site)

        lbl_speed = QLabel("Speed")
        lbl_speed.setObjectName("FieldLabel")
        bar.addWidget(lbl_speed)

        self.cmb_speed = QComboBox()
        self.cmb_speed.addItems(["All Speeds", "Bullet", "Blitz", "Rapid", "Classical"])
        self.cmb_speed.setFixedWidth(112)
        self.cmb_speed.currentIndexChanged.connect(self._apply_filters)
        bar.addWidget(self.cmb_speed)

        self.lbl_account = QLabel("Account")
        self.lbl_account.setObjectName("FieldLabel")
        self.lbl_account.setVisible(False)
        bar.addWidget(self.lbl_account)

        self.cmb_account = QComboBox()
        self.cmb_account.addItems(["All Accounts"])
        self.cmb_account.setFixedWidth(124)
        self.cmb_account.setVisible(False)
        self.cmb_account.currentIndexChanged.connect(self._apply_filters)
        bar.addWidget(self.cmb_account)

        lbl_range = QLabel("Range")
        lbl_range.setObjectName("FieldLabel")
        bar.addWidget(lbl_range)

        self.cmb_range = QComboBox()
        self.cmb_range.addItems(["All Time", "Today", "Last 24h", "Last 7d"])
        self.cmb_range.setFixedWidth(108)
        self.cmb_range.currentIndexChanged.connect(self._apply_filters)
        bar.addWidget(self.cmb_range)

        btn_refresh = QPushButton("↻ Refresh")
        btn_refresh.setObjectName("SmallButton")
        btn_refresh.clicked.connect(self.refresh)
        bar.addWidget(btn_refresh)

        bar.addStretch(1)

        btn_open = QPushButton("Open URL")
        btn_open.setObjectName("SmallButton")
        btn_open.clicked.connect(self._open_selected_url)
        bar.addWidget(btn_open)

        btn_copy = QPushButton("Copy URL")
        btn_copy.setObjectName("SmallButton")
        btn_copy.clicked.connect(self._copy_selected_url)
        bar.addWidget(btn_copy)

        btn_export = QPushButton("Export CSV")
        btn_export.setObjectName("SmallButton")
        btn_export.clicked.connect(self._export_csv)
        bar.addWidget(btn_export)

        self.btn_reconcile = QPushButton("Reconcile Selected")
        self.btn_reconcile.setObjectName("SmallButton")
        self.btn_reconcile.setToolTip(
            "Fetch the site PGN for the selected game and compare it with the bot's logs"
        )
        self.btn_reconcile.clicked.connect(self._reconcile_selected)
        bar.addWidget(self.btn_reconcile)

        root.addLayout(bar)

        # ---- Reconciliation progress (hidden unless a reconcile is running) ----
        self.progress_row = QWidget()
        prog_lay = QHBoxLayout(self.progress_row)
        prog_lay.setContentsMargins(0, 0, 0, 0)
        prog_lay.setSpacing(8)
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(1)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%v / %m")
        self.progress_bar.setFixedHeight(16)
        prog_lay.addWidget(self.progress_bar, 1)
        self.lbl_progress = QLabel("")
        self.lbl_progress.setObjectName("MutedLabel")
        prog_lay.addWidget(self.lbl_progress)
        self.progress_row.setVisible(False)
        root.addWidget(self.progress_row)

        # ---- KPI summary row ----
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.lbl_kpi_games = self._make_kpi_card(kpi_row, "Games")
        self.lbl_kpi_wdl = self._make_kpi_card(kpi_row, "Record (W–D–L)")
        self.lbl_kpi_delta = self._make_kpi_card(kpi_row, "Net Rating Δ")
        self.lbl_kpi_rating = self._make_kpi_card(kpi_row, "Latest Rating")
        root.addLayout(kpi_row)

        # ---- Rating progression card ----
        chart_card = Card(
            "Rating Progression",
            subtitle="Separated by site × account × speed (hover points for details)",
        )
        self.chart = _RatingChartWidget()
        chart_card.body.addWidget(self.chart)
        root.addWidget(chart_card)

        # ---- Games table ----
        self.table = QTableWidget(0, 13)
        self.table.setHorizontalHeaderLabels([
            "Date / Time",
            "Site",
            "Side",
            "TC",
            "Result",
            "Rating",
            "Δ",
            "Opp",
            "Moves",
            "Mode",
            "Reconciled",
            "Findings",
            "Game URL (double-click to open)",
        ])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.doubleClicked.connect(lambda _idx: self._open_selected_url())

        hdr = self.table.horizontalHeader()
        widths = [148, 78, 66, 68, 70, 66, 54, 66, 58, 94, 88, 120]
        for col, w in enumerate(widths):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(col, w)
        hdr.setSectionResizeMode(12, QHeaderView.ResizeMode.Stretch)

        root.addWidget(self.table, 1)

    def _make_kpi_card(self, parent_layout: QHBoxLayout, title: str) -> QLabel:
        frame = QFrame()
        frame.setObjectName("KpiCard")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(3)

        lbl_t = QLabel(title)
        lbl_t.setObjectName("KpiTitle")
        lay.addWidget(lbl_t)

        lbl_v = QLabel("—")
        lbl_v.setObjectName("KpiValue")
        lay.addWidget(lbl_v)

        parent_layout.addWidget(frame, 1)
        return lbl_v

    # ------------------------------------------------------------------
    # Data loading & rendering
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        try:
            self._last_mtime = self.history_file.stat().st_mtime if self.history_file.is_file() else -1.0
        except OSError:
            self._last_mtime = -1.0
        extra_dirs = self.get_extra_profile_dirs()
        self._all_records = load_game_history(
            history_file=self.history_file,
            enrich_urls=True,
            extra_profile_dirs=extra_dirs,
        )
        self._speeds = resolve_record_speeds(self._all_records)
        self._load_reconcile_cache()
        self._sync_account_filter()
        self._apply_filters()

    def _load_reconcile_cache(self) -> None:
        """(Re)load the persisted reconciliation results for the table columns."""
        if self._reconcile_store is not None:
            self._reconcile_cache = load_reconcile_store(self._reconcile_store)
        else:
            self._reconcile_cache = load_reconcile_store()

    def _sync_account_filter(self) -> None:
        accounts = sorted({r.account for r in self._all_records if r.account})
        has_named = len(accounts) > 0
        has_default = any(not r.account for r in self._all_records)
        show = len(accounts) > 1 or (has_named and has_default)

        prev = self.cmb_account.currentText()
        self.cmb_account.blockSignals(True)
        self.cmb_account.clear()
        self.cmb_account.addItem("All Accounts")
        if has_default and has_named:
            self.cmb_account.addItem("(default)")
        for acct in accounts:
            self.cmb_account.addItem(acct)
        idx = self.cmb_account.findText(prev)
        self.cmb_account.setCurrentIndex(idx if idx >= 0 else 0)
        self.cmb_account.blockSignals(False)

        self.lbl_account.setVisible(show)
        self.cmb_account.setVisible(show)

    def _poll_history_file(self) -> None:
        try:
            mtime = self.history_file.stat().st_mtime if self.history_file.is_file() else -1.0
            if mtime != self._last_mtime:
                self.refresh()
        except OSError:
            pass

    def _apply_filters(self) -> None:
        site_f = self.cmb_site.currentText()
        speed_f = self.cmb_speed.currentText().lower()
        acct_f = self.cmb_account.currentText()
        range_f = self.cmb_range.currentText()
        now = time.time()

        min_ts = 0.0
        if range_f == "Today":
            today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            min_ts = today.timestamp()
        elif range_f == "Last 24h":
            min_ts = now - 86400
        elif range_f == "Last 7d":
            min_ts = now - 7 * 86400

        filtered: List[GameRecord] = []
        for rec in self._all_records:
            if site_f != "All Sites" and rec.site != site_f:
                continue
            if speed_f != "all speeds" and self._speeds.get(rec.game_id, "unknown") != speed_f:
                continue
            if acct_f == "(default)":
                if rec.account:
                    continue
            elif acct_f != "All Accounts" and rec.account != acct_f:
                continue
            if rec.started_at < min_ts:
                continue
            filtered.append(rec)

        self._filtered_records = filtered
        self._render_kpis()
        self._render_table()
        self.chart.set_records(self._filtered_records, self._speeds)

    def _render_kpis(self) -> None:
        c = COLORS
        recs = self._filtered_records
        total = len(recs)
        caps_cnt = sum(1 for r in recs if r.caps_lock_used)

        wins = sum(1 for r in recs if r.result == "win")
        draws = sum(1 for r in recs if r.result == "draw")
        losses = sum(1 for r in recs if r.result == "loss")
        decided = wins + draws + losses

        games_txt = f"{total}" + (f"  ({caps_cnt} Caps)" if caps_cnt else "")
        self.lbl_kpi_games.setText(games_txt)
        self.lbl_kpi_games.setStyleSheet(f"color: {c['fg']};")

        if decided > 0:
            pct = 100.0 * (wins + 0.5 * draws) / decided
            self.lbl_kpi_wdl.setText(f"{wins}–{draws}–{losses}  ({pct:.0f}%)")
            self.lbl_kpi_wdl.setStyleSheet(f"color: {c['fg']};")
        else:
            self.lbl_kpi_wdl.setText("0–0–0")
            self.lbl_kpi_wdl.setStyleSheet(f"color: {c['muted']};")

        rated = [r for r in recs if r.self_rating is not None]
        if rated:
            pools: Dict[Tuple[str, str, str], List[GameRecord]] = {}
            for r in rated:
                key = (r.site or "unknown", r.account or "", self._speeds.get(r.game_id, "unknown"))
                pools.setdefault(key, []).append(r)

            if len(pools) == 1:
                pts = next(iter(pools.values()))
                latest = pts[-1].self_rating
                assert latest is not None
                lo = min(r.self_rating for r in pts if r.self_rating is not None)
                hi = max(r.self_rating for r in pts if r.self_rating is not None)
                self.lbl_kpi_rating.setText(f"{latest}  ({lo}–{hi})")
                self.lbl_kpi_rating.setStyleSheet(f"color: {c['fg']};")
            else:
                parts = []
                for (_site, _acct, spd), pts in pools.items():
                    parts.append(f"{_SPEED_LABELS.get(spd, spd)} {pts[-1].self_rating}")
                summary = "  •  ".join(parts[:2])
                if len(parts) > 2:
                    summary += f"  +{len(parts) - 2}"
                self.lbl_kpi_rating.setText(summary)
                self.lbl_kpi_rating.setStyleSheet(f"color: {c['fg']}; font-size: 13px; font-weight: 700;")

            # Sum net rating change per pool (never subtracting across different pools)
            pool_nets: List[int] = []
            for pts in pools.values():
                deltas = [r.rating_delta for r in pts if r.rating_delta is not None]
                if deltas:
                    pool_nets.append(sum(deltas))
                elif len(pts) >= 2 and pts[0].self_rating is not None and pts[-1].self_rating is not None:
                    pool_nets.append(pts[-1].self_rating - pts[0].self_rating)

            if pool_nets:
                net = sum(pool_nets)
                sign = "+" if net > 0 else ""
                color = "#4ade80" if net > 0 else ("#f87171" if net < 0 else c["fg"])
                self.lbl_kpi_delta.setText(f"{sign}{net}")
                self.lbl_kpi_delta.setStyleSheet(f"color: {color};")
            else:
                self.lbl_kpi_delta.setText("—")
                self.lbl_kpi_delta.setStyleSheet(f"color: {c['muted']};")
        else:
            self.lbl_kpi_rating.setText("—")
            self.lbl_kpi_rating.setStyleSheet(f"color: {c['muted']};")
            self.lbl_kpi_delta.setText("—")
            self.lbl_kpi_delta.setStyleSheet(f"color: {c['muted']};")

    def _render_table(self) -> None:
        self._row_records = list(reversed(self._filtered_records))
        self.table.setRowCount(len(self._row_records))

        result_colors = {
            "win": QColor("#4ade80"),
            "loss": QColor("#f87171"),
            "draw": QColor("#fbbf24"),
        }
        muted_col = QColor(COLORS["muted"])
        right_cols = {5, 6, 7, 8}
        center_cols = {2, 3, 4, 9, 10}

        for row, rec in enumerate(self._row_records):
            delta_str = f"{rec.rating_delta:+d}" if rec.rating_delta is not None else "—"
            recon = self._reconcile_cache.get(rec.game_id)
            if recon is None:
                recon_status, recon_findings = "—", ""
            else:
                recon_status = status_label(recon.status)
                recon_findings = findings_text(recon)
            vals = [
                rec.started_dt.strftime("%Y-%m-%d %H:%M"),
                rec.site,
                rec.side.capitalize(),
                rec.time_control or "—",
                rec.result.capitalize(),
                str(rec.self_rating) if rec.self_rating is not None else "—",
                delta_str,
                str(rec.opp_rating) if rec.opp_rating is not None else "—",
                str(rec.bot_moves),
                "Caps Lock" if rec.caps_lock_used else "Bot",
                recon_status,
                recon_findings or ("—" if recon is not None else ""),
                rec.url or "—",
            ]
            row_color = result_colors.get(rec.result, muted_col)
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col in right_cols:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                elif col in center_cols:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                else:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                if col in (4, 6):
                    item.setForeground(row_color)
                elif col == 10 and recon is not None:
                    item.setForeground(QColor(STATUS_COLORS.get(recon.status, COLORS["muted"])))
                elif col == 10:
                    item.setForeground(muted_col)
                elif col in (11,) and recon is not None and recon.has_errors:
                    item.setForeground(QColor(COLORS["red"]))
                elif col == 12 and not rec.url:
                    item.setForeground(muted_col)
                self.table.setItem(row, col, item)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Reconciliation actions
    # ------------------------------------------------------------------

    def _selected_record(self) -> Optional[GameRecord]:
        row = self.table.currentRow()
        if 0 <= row < len(self._row_records):
            return self._row_records[row]
        return None

    def _reconcile_selected(self) -> None:
        rec = self._selected_record()
        if rec is None:
            QMessageBox.information(self, "Reconcile", "Select a game first.")
            return
        if not rec.url:
            QMessageBox.information(
                self, "Reconcile",
                "This game has no matched URL, so its PGN cannot be fetched from the site.",
            )
            return
        if self._reconcile_worker is not None and self._reconcile_worker.is_alive():
            return
        account = (self._get_account() or "").strip() or None
        self.btn_reconcile.setEnabled(False)
        self.progress_bar.setMaximum(2)
        self.progress_bar.setValue(0)
        self.lbl_progress.setText(f"Reconciling {rec.url} …")
        self.progress_row.setVisible(True)

        def _work() -> None:
            try:
                self._reconcile_progress.emit(0, 2, f"Fetching PGN for {rec.url}")
                result = reconcile_record(rec, account=account)
                self._reconcile_progress.emit(1, 2, "Comparing moves…")
                try:
                    if self._reconcile_store is not None:
                        save_reconcile_store([result], self._reconcile_store)
                    else:
                        save_reconcile_store([result])
                except Exception:
                    pass
                self._reconcile_progress.emit(2, 2, "Done")
                self._reconcile_finished.emit([result], "")
            except Exception as exc:  # pragma: no cover - surfaced in the UI
                self._reconcile_finished.emit([], str(exc))

        self._reconcile_worker = threading.Thread(
            target=_work, name="hcp-reconcile-one", daemon=True)
        self._reconcile_worker.start()

    def _on_reconcile_progress(self, done: int, total: int, label: str) -> None:
        self.progress_bar.setMaximum(max(total, 1))
        self.progress_bar.setValue(min(done, total))
        if label:
            self.lbl_progress.setText(label)

    def _on_reconcile_finished(self, results: object, error: str) -> None:
        self.btn_reconcile.setEnabled(True)
        res_list: List[GameReconciliation] = list(results) if results else []
        for r in res_list:
            if r.game_id:
                self._reconcile_cache[r.game_id] = r
        self.lbl_progress.setText("")
        if error:
            self.progress_row.setVisible(False)
            QMessageBox.warning(self, "Reconcile failed", error)
        else:
            self._render_table()
            if res_list:
                r = res_list[0]
                if self._open_reconcile_cb is not None:
                    self._open_reconcile_cb(r)
                self.progress_bar.setValue(self.progress_bar.maximum())
                # keep the bar briefly visible so the user sees it finish
                QTimer.singleShot(1200, lambda: self.progress_row.setVisible(False))

    def _open_selected_url(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        if not rec.url:
            QMessageBox.information(
                self,
                "No URL Matched",
                "No local Chrome History URL was matched for this game.\n"
                "Make sure Chrome has flushed its History (or click Refresh).",
            )
            return
        webbrowser.open(rec.url)

    def _copy_selected_url(self) -> None:
        rec = self._selected_record()
        if rec is None or not rec.url:
            return
        QApplication.clipboard().setText(rec.url)

    def _export_csv(self) -> None:
        if not self._filtered_records:
            QMessageBox.information(self, "Export CSV", "No games to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Game History to CSV",
            "",
            "CSV Files (*.csv);;All Files (*)",
        )
        if not path:
            return
        fieldnames = [
            "started_at",
            "ended_at",
            "site",
            "account",
            "side",
            "time_control",
            "result",
            "result_source",
            "self_rating",
            "rating_delta",
            "opp_rating",
            "bot_moves",
            "caps_lock_used",
            "reconciled",
            "findings",
            "url",
        ]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self._filtered_records:
                row = rec.to_dict()
                row["started_at"] = rec.started_dt.isoformat(timespec="seconds")
                row["ended_at"] = datetime.fromtimestamp(rec.ended_at).isoformat(timespec="seconds")
                recon = self._reconcile_cache.get(rec.game_id)
                row["reconciled"] = status_label(recon.status) if recon is not None else ""
                row["findings"] = findings_text(recon) if recon is not None else ""
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        QMessageBox.information(
            self,
            "Export CSV",
            f"Exported {len(self._filtered_records)} games to {path}",
        )
