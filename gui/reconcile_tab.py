"""Reconcile tab: checks each logged game against the site's ground-truth PGN.

For every game recorded in the session logs, the bot fetches the game's PGN
from Lichess or Chess.com (public endpoints, no login), compares the moves
and positions the bot actually used against what was really played, and lists
any mismatches. This is the in-GUI front for ``common/game_reconcile.py``.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from common.game_reconcile import (
    STATUS_COLORS,
    GameReconciliation,
    load_report,
    reconcile_session,
    save_reconcile_store,
    session_summary,
    status_label,
    write_report,
)
from gui.config import REPO_ROOT
from gui.theme import COLORS

def _list_sessions(logs_dir: Path) -> List[Path]:
    sessions = logs_dir / "sessions"
    if not sessions.is_dir():
        return []
    dirs = [p for p in sessions.iterdir() if p.is_dir()]
    dirs.sort(key=lambda p: p.name, reverse=True)
    return dirs


class ReconcileTab(QWidget):
    """Session-vs-PGN reconciliation view."""

    _done = Signal(object, str)  # results, message

    def __init__(
        self,
        get_account: Callable[[], str],
        logs_dir: Path = REPO_ROOT / "logs",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._get_account = get_account
        self._logs_dir = logs_dir
        self._results: List[GameReconciliation] = []
        self._row_results: List[GameReconciliation] = []
        self._worker: Optional[threading.Thread] = None

        self._done.connect(self._on_done)
        self._build_ui()
        default_account = (get_account() or "").strip()
        if default_account:
            self.edt_account.setPlaceholderText(default_account)
        self._reload_sessions()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 4)
        root.setSpacing(10)

        bar = QHBoxLayout()
        bar.setSpacing(8)

        lbl_session = QLabel("Session")
        lbl_session.setObjectName("FieldLabel")
        bar.addWidget(lbl_session)

        self.cmb_session = QComboBox()
        self.cmb_session.setMinimumWidth(190)
        self.cmb_session.currentTextChanged.connect(self._on_session_changed)
        bar.addWidget(self.cmb_session)

        lbl_acct = QLabel("Chess.com username")
        lbl_acct.setObjectName("FieldLabel")
        lbl_acct.setToolTip(
            "Only needed for Chess.com games: their PGNs are looked up in the "
            "public monthly archive by this username. Lichess games use the "
            "game IDs in the logged URLs and need no username."
        )
        bar.addWidget(lbl_acct)
        self.edt_account = QLineEdit()
        self.edt_account.setPlaceholderText("for Chess.com archive lookup")
        self.edt_account.setFixedWidth(180)
        bar.addWidget(self.edt_account)

        self.btn_run = QPushButton("⟳ Reconcile")
        self.btn_run.setObjectName("SmallButton")
        self.btn_run.clicked.connect(self._run)
        bar.addWidget(self.btn_run)

        self.btn_load = QPushButton("Load report…")
        self.btn_load.setObjectName("SmallButton")
        self.btn_load.clicked.connect(self._load_report_file)
        bar.addWidget(self.btn_load)

        self.btn_export = QPushButton("Save report…")
        self.btn_export.setObjectName("SmallButton")
        self.btn_export.clicked.connect(self._save_report_file)
        bar.addWidget(self.btn_export)

        self.chk_show_info = QCheckBox("Show info notes")
        self.chk_show_info.setChecked(False)
        self.chk_show_info.toggled.connect(self._render)
        bar.addWidget(self.chk_show_info)

        bar.addStretch(1)
        root.addLayout(bar)

        # KPI row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.lbl_kpi_total = self._make_kpi(kpi_row, "Games")
        self.lbl_kpi_ok = self._make_kpi(kpi_row, "Clean")
        self.lbl_kpi_bad = self._make_kpi(kpi_row, "Mismatched")
        self.lbl_kpi_missing = self._make_kpi(kpi_row, "No PGN")
        self.lbl_kpi_status = self._make_kpi(kpi_row, "Status")
        root.addLayout(kpi_row)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels([
            "Game", "Site", "Side", "Result (log → site)", "Plies",
            "Engine moves", "Status", "Game URL",
        ])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        hdr = self.table.horizontalHeader()
        widths = [56, 78, 62, 150, 54, 84, 90]
        for col, w in enumerate(widths):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(col, w)
        hdr.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        split.addWidget(self.table)

        self.detail = QTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMinimumWidth(340)
        split.addWidget(self.detail)
        split.setSizes([640, 460])

        root.addWidget(split, 1)

    def _make_kpi(self, layout: QHBoxLayout, title: str) -> QLabel:
        frame = QFrame()
        frame.setObjectName("KpiCard")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(3)
        t = QLabel(title)
        t.setObjectName("KpiTitle")
        lay.addWidget(t)
        v = QLabel("—")
        v.setObjectName("KpiValue")
        lay.addWidget(v)
        layout.addWidget(frame, 1)
        return v

    # ------------------------------------------------------------------
    # Session picker
    # ------------------------------------------------------------------

    def _reload_sessions(self) -> None:
        current = self.cmb_session.currentText()
        self.cmb_session.blockSignals(True)
        self.cmb_session.clear()
        self.cmb_session.addItem("latest (logs/latest)")
        for d in _list_sessions(self._logs_dir):
            self.cmb_session.addItem(d.name)
        idx = self.cmb_session.findText(current)
        self.cmb_session.setCurrentIndex(idx if idx >= 0 else 0)
        self.cmb_session.blockSignals(False)

    def _selected_session_dir(self) -> Optional[Path]:
        txt = self.cmb_session.currentText().strip()
        if not txt or txt.startswith("latest"):
            latest = self._logs_dir / "latest"
            if latest.exists():
                return latest.resolve()
            dirs = _list_sessions(self._logs_dir)
            return dirs[0] if dirs else None
        p = self._logs_dir / "sessions" / txt
        return p if p.is_dir() else None

    def _on_session_changed(self, _txt: str) -> None:
        # Clear stale results when switching sessions.
        self._results = []
        self._render()
        self._run()

    # ------------------------------------------------------------------
    # Run / load / save
    # ------------------------------------------------------------------

    def _run(self) -> None:
        session_dir = self._selected_session_dir()
        if session_dir is None:
            self.lbl_kpi_status.setText("No session")
            return
        if self._worker is not None and self._worker.is_alive():
            return
        account = (
            self.edt_account.text().strip()
            or (self._get_account() or "").strip()
            or os.environ.get("HCP_ACCOUNT", "").strip()
        )
        self.btn_run.setEnabled(False)
        self.lbl_kpi_status.setText("Reconciling…")
        self.lbl_kpi_status.setStyleSheet(f"color: {COLORS['amber']};")

        def _work() -> None:
            try:
                results = reconcile_session(session_dir, account=account or None)
                try:
                    save_reconcile_store(results)
                except Exception:
                    pass  # the store is a cache; never fail the view over it
                self._done.emit(results, f"Reconciled {len(results)} game(s) from {session_dir.name}")
            except Exception as exc:  # pragma: no cover - surfaced in the UI
                self._done.emit([], f"Reconcile failed: {exc}")

        self._worker = threading.Thread(target=_work, name="hcp-reconcile", daemon=True)
        self._worker.start()

    def _on_done(self, results: object, message: str) -> None:
        self._results = list(results) if results else []
        self.btn_run.setEnabled(True)
        self._render()
        if message:
            self.lbl_kpi_status.setText(message if not self._results else "")
            if self._results:
                self.lbl_kpi_status.setText("Done")

    # ------------------------------------------------------------------
    # Single-game view (jumped to from the History tab)
    # ------------------------------------------------------------------

    def show_results(self, results: Sequence[GameReconciliation], status: str = "") -> None:
        """Display an arbitrary list of results (e.g. one game reconciled
        from the History tab) without touching the session picker."""
        self._results = list(results)
        self._render()
        if status:
            self.lbl_kpi_status.setText(status)

    def _load_report_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load reconciliation report", str(self._logs_dir), "JSON Files (*.json);;All Files (*)"
        )
        if not path:
            return
        try:
            self._results = load_report(Path(path))
        except Exception as exc:
            self.detail.setPlainText(f"Could not load report: {exc}")
            return
        self._render()

    def _save_report_file(self) -> None:
        if not self._results:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save reconciliation report", str(self._logs_dir / "reconciliation_report.json"),
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        write_report(self._results, Path(path))
        self.detail.setPlainText(f"Report saved to {path}")

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _visible_findings(self, rec: GameReconciliation):
        for f in rec.findings:
            if f.severity == "info" and not self.chk_show_info.isChecked():
                continue
            yield f

    def _render(self) -> None:
        summary = session_summary(self._results)
        self.lbl_kpi_total.setText(str(summary["total"]))
        self.lbl_kpi_ok.setText(str(summary["ok"]))
        self.lbl_kpi_bad.setText(str(summary["mismatch"]))
        self.lbl_kpi_bad.setStyleSheet(
            f"color: {COLORS['red'] if summary['mismatch'] else COLORS['fg']};"
        )
        self.lbl_kpi_missing.setText(str(summary["missing_ground_truth"]))
        self.lbl_kpi_status.setText("")

        shown = list(self._results)
        self._row_results = list(shown)
        self.table.setRowCount(len(shown))
        for row, rec in enumerate(shown):
            result_txt = f"{rec.logged_result or '?'} → {rec.ground_truth_result or '?'}"
            vals = [
                str(rec.game_number) if rec.game_number is not None else "—",
                rec.site or "—",
                rec.side.capitalize() if rec.side else "—",
                result_txt,
                str(rec.pgn_plies) if rec.pgn_plies is not None else "—",
                str(rec.engine_moves),
                status_label(rec.status),
                rec.url or "—",
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col == 6:
                    item.setForeground(QColor(STATUS_COLORS.get(rec.status, COLORS["muted"])))
                if col == 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, col, item)
        self.detail.setPlainText("" if shown else "No reconciliation results. Click Reconcile.")

    def _on_row_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._row_results):
            return
        rec = self._row_results[row]
        lines = [
            f"GAME {rec.game_number if rec.game_number is not None else '?'}  {rec.url or ''}",
            f"site: {rec.site}   side: {rec.side}   status: {rec.status}",
            f"result: log={rec.logged_result or '?'}  site={rec.ground_truth_result or '?'}  "
            f"termination: {rec.termination or '?'}",
            f"players: {rec.white} vs {rec.black}",
            f"plies: {rec.pgn_plies}   our moves: {rec.ours_moves}   engine moves logged: {rec.engine_moves}",
        ]
        if rec.end_detected:
            lines.append(f"end detected by: {rec.end_detected}")
        if rec.logged_final_fen:
            lines.append(f"logged final FEN: {rec.logged_final_fen}")
        if rec.ground_truth_final_fen:
            lines.append(f"site final FEN:   {rec.ground_truth_final_fen}")
        lines.append("")
        findings = list(self._visible_findings(rec))
        if not findings:
            lines.append("No findings.")
        else:
            for f in findings:
                lines.append(f"[{f.severity.upper()}] {f.code}: {f.message}")
        self.detail.setPlainText("\n".join(lines))
