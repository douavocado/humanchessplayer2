"""Modern dark slate theme, QSS stylesheet, and reusable card widgets for PySide6."""
from __future__ import annotations

from typing import Dict, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

COLORS: Dict[str, str] = {
    "bg": "#0f141d",
    "surface": "#161d29",
    "surface_alt": "#1d2636",
    "surface_hover": "#243044",
    "input": "#0c1018",
    "border": "#263145",
    "border_focus": "#3b82f6",
    "fg": "#e6edf5",
    "muted": "#8b9ab2",
    "subtle": "#64748b",
    "accent": "#3b82f6",
    "accent_hover": "#2563eb",
    "accent_soft": "#172554",
    "green": "#22c55e",
    "green_bg": "#15803d",
    "green_hover": "#16a34a",
    "green_soft": "#052e16",
    "red": "#ef4444",
    "red_bg": "#b91c1c",
    "red_hover": "#dc2626",
    "red_soft": "#450a0a",
    "amber": "#f59e0b",
    "amber_soft": "#451a03",
    "console_bg": "#0b0f17",
}


def build_stylesheet() -> str:
    c = COLORS
    return f"""
    * {{
        font-family: "Inter", "Segoe UI", "DejaVu Sans", sans-serif;
        font-size: 13px;
        color: {c["fg"]};
    }}

    QMainWindow, QWidget#CentralRoot {{
        background-color: {c["bg"]};
    }}

    QWidget {{
        background-color: transparent;
    }}

    /* Header bar */
    QFrame#HeaderBar {{
        background-color: {c["surface"]};
        border-bottom: 1px solid {c["border"]};
    }}

    QLabel#AppTitle {{
        font-size: 16px;
        font-weight: 700;
        color: {c["fg"]};
    }}

    QLabel#AppSubtitle {{
        font-size: 11px;
        color: {c["muted"]};
    }}

    /* Cards */
    QFrame#Card {{
        background-color: {c["surface"]};
        border: 1px solid {c["border"]};
        border-radius: 10px;
    }}

    QFrame#KpiCard {{
        background-color: {c["surface"]};
        border: 1px solid {c["border"]};
        border-radius: 8px;
    }}

    QFrame#TipBanner {{
        background-color: {c["surface_alt"]};
        border: 1px solid {c["border"]};
        border-radius: 7px;
    }}

    QFrame#CardDivider {{
        background-color: {c["border"]};
        max-height: 1px;
        min-height: 1px;
    }}

    QLabel#CardTitle {{
        font-size: 13px;
        font-weight: 700;
        color: {c["fg"]};
    }}

    QLabel#MutedLabel {{
        font-size: 11px;
        color: {c["muted"]};
    }}

    QLabel#FieldLabel {{
        font-size: 12px;
        color: {c["muted"]};
        font-weight: 500;
    }}

    QLabel#KpiTitle {{
        font-size: 11px;
        color: {c["muted"]};
        font-weight: 500;
    }}

    QLabel#KpiValue {{
        font-size: 16px;
        font-weight: 700;
        color: {c["fg"]};
    }}

    /* Status pills */
    QLabel#StatusPill {{
        background-color: {c["surface_alt"]};
        border: 1px solid {c["border"]};
        border-radius: 12px;
        padding: 4px 11px;
        font-size: 12px;
        font-weight: 600;
        color: {c["muted"]};
    }}

    QLabel#LiveBadge {{
        background-color: {c["green_soft"]};
        border: 1px solid {c["green_bg"]};
        border-radius: 9px;
        padding: 2px 8px;
        font-size: 10px;
        font-weight: 700;
        color: {c["green"]};
    }}

    /* Tabs */
    QTabWidget::pane {{
        border: none;
        background-color: {c["bg"]};
        margin-top: 4px;
    }}

    QTabBar::tab {{
        background-color: transparent;
        color: {c["muted"]};
        padding: 9px 18px;
        margin-right: 4px;
        border: none;
        border-bottom: 2px solid transparent;
        font-size: 13px;
        font-weight: 600;
    }}

    QTabBar::tab:hover {{
        color: {c["fg"]};
        background-color: {c["surface"]};
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
    }}

    QTabBar::tab:selected {{
        color: {c["fg"]};
        border-bottom: 2px solid {c["accent"]};
    }}

    /* Inputs */
    QLineEdit, QSpinBox, QComboBox {{
        background-color: {c["input"]};
        color: {c["fg"]};
        border: 1px solid {c["border"]};
        border-radius: 6px;
        padding: 5px 9px;
        min-height: 20px;
        selection-background-color: {c["accent"]};
    }}

    QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{
        border: 1px solid {c["border_focus"]};
    }}

    QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{
        background-color: {c["surface"]};
        color: {c["subtle"]};
        border-color: #1e2738;
    }}

    QLineEdit#CmdPreview {{
        font-family: "JetBrains Mono", "Fira Code", "DejaVu Sans Mono", monospace;
        font-size: 11px;
        color: {c["muted"]};
        background-color: {c["console_bg"]};
        padding: 4px 8px;
    }}

    QComboBox::drop-down {{
        border: none;
        width: 22px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {c["surface_alt"]};
        color: {c["fg"]};
        border: 1px solid {c["border"]};
        selection-background-color: {c["accent"]};
        selection-color: #ffffff;
        outline: 0;
        padding: 3px;
    }}

    QSpinBox::up-button, QSpinBox::down-button {{
        width: 18px;
        border: none;
        background-color: {c["surface_alt"]};
    }}

    QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
        background-color: {c["surface_hover"]};
    }}

    /* Checkboxes */
    QCheckBox {{
        spacing: 8px;
        color: {c["fg"]};
        font-size: 12.5px;
    }}

    QCheckBox:disabled {{
        color: {c["subtle"]};
    }}

    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {c["border"]};
        background-color: {c["input"]};
    }}

    QCheckBox::indicator:hover {{
        border-color: {c["accent"]};
    }}

    QCheckBox::indicator:checked {{
        background-color: {c["accent"]};
        border-color: {c["accent"]};
    }}

    QCheckBox::indicator:disabled {{
        background-color: {c["surface"]};
        border-color: #1e2738;
    }}

    /* Buttons */
    QPushButton {{
        background-color: {c["surface_alt"]};
        color: {c["fg"]};
        border: 1px solid {c["border"]};
        border-radius: 6px;
        padding: 6px 13px;
        font-weight: 600;
        font-size: 12.5px;
    }}

    QPushButton:hover {{
        background-color: {c["surface_hover"]};
        border-color: #364561;
    }}

    QPushButton:pressed {{
        background-color: {c["input"]};
    }}

    QPushButton:disabled {{
        background-color: {c["surface"]};
        color: {c["subtle"]};
        border-color: #1e2738;
    }}

    QPushButton#PrimaryButton {{
        background-color: {c["green_bg"]};
        border: 1px solid {c["green"]};
        color: #ffffff;
        padding: 7px 18px;
    }}

    QPushButton#PrimaryButton:hover {{
        background-color: {c["green_hover"]};
    }}

    QPushButton#PrimaryButton:disabled {{
        background-color: {c["surface_alt"]};
        border-color: {c["border"]};
        color: {c["subtle"]};
    }}

    QPushButton#DangerButton {{
        background-color: {c["red_bg"]};
        border: 1px solid {c["red"]};
        color: #ffffff;
        padding: 7px 16px;
    }}

    QPushButton#DangerButton:hover {{
        background-color: {c["red_hover"]};
    }}

    QPushButton#DangerButton:disabled {{
        background-color: {c["surface_alt"]};
        border-color: {c["border"]};
        color: {c["subtle"]};
    }}

    QPushButton#AccentButton {{
        background-color: {c["accent"]};
        border: 1px solid {c["accent"]};
        color: #ffffff;
    }}

    QPushButton#AccentButton:hover {{
        background-color: {c["accent_hover"]};
    }}

    QPushButton#SmallButton {{
        padding: 4px 10px;
        font-size: 11.5px;
        border-radius: 5px;
    }}

    QPushButton#PresetButton {{
        padding: 4px 10px;
        font-size: 11.5px;
        border-radius: 5px;
        background-color: {c["input"]};
    }}

    QPushButton#PresetButton:hover {{
        border-color: {c["accent"]};
        background-color: {c["surface_alt"]};
    }}

    QPushButton#SegmentButton {{
        padding: 6px 14px;
        border-radius: 6px;
        background-color: {c["input"]};
        color: {c["muted"]};
        border: 1px solid {c["border"]};
    }}

    QPushButton#SegmentButton:checked {{
        background-color: {c["accent_soft"]};
        color: #ffffff;
        border: 1px solid {c["accent"]};
    }}

    QPushButton#GhostButton {{
        background-color: transparent;
        border: none;
        color: {c["muted"]};
        padding: 4px 6px;
        font-size: 12px;
        text-align: left;
    }}

    QPushButton#GhostButton:hover {{
        color: {c["fg"]};
        background-color: {c["surface_alt"]};
        border-radius: 5px;
    }}

    /* Menus */
    QMenu {{
        background-color: {c["surface_alt"]};
        border: 1px solid {c["border"]};
        border-radius: 7px;
        padding: 4px;
    }}

    QMenu::item {{
        padding: 7px 16px;
        border-radius: 4px;
        color: {c["fg"]};
    }}

    QMenu::item:selected {{
        background-color: {c["accent"]};
        color: #ffffff;
    }}

    /* Console */
    QPlainTextEdit#ConsoleView {{
        background-color: {c["console_bg"]};
        color: {c["fg"]};
        border: 1px solid {c["border"]};
        border-radius: 8px;
        font-family: "JetBrains Mono", "Fira Code", "DejaVu Sans Mono", monospace;
        font-size: 11.5px;
        padding: 6px;
    }}

    /* Tables */
    QTableWidget {{
        background-color: {c["console_bg"]};
        alternate-background-color: #101622;
        color: {c["fg"]};
        gridline-color: #1c2434;
        border: 1px solid {c["border"]};
        border-radius: 8px;
        selection-background-color: {c["accent_soft"]};
        selection-color: #ffffff;
        outline: 0;
    }}

    QTableWidget::item {{
        padding: 4px 8px;
    }}

    QHeaderView::section {{
        background-color: {c["surface_alt"]};
        color: {c["muted"]};
        border: none;
        border-bottom: 1px solid {c["border"]};
        border-right: 1px solid #1e2738;
        padding: 6px 8px;
        font-weight: 700;
        font-size: 11.5px;
    }}

    /* Scroll areas & scrollbars */
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 9px;
        margin: 2px 1px;
    }}

    QScrollBar::handle:vertical {{
        background: {c["border"]};
        border-radius: 4px;
        min-height: 28px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: #3b4b68;
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
        height: 0px;
    }}

    QScrollBar:horizontal {{
        background: transparent;
        height: 9px;
        margin: 1px 2px;
    }}

    QScrollBar::handle:horizontal {{
        background: {c["border"]};
        border-radius: 4px;
        min-width: 28px;
    }}

    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: none;
        width: 0px;
    }}

    /* Splitter */
    QSplitter::handle {{
        background-color: {c["border"]};
        height: 3px;
        border-radius: 1px;
        margin: 2px 24px;
    }}

    QSplitter::handle:hover {{
        background-color: {c["accent"]};
    }}
    """


class Card(QFrame):
    """Flat elevated surface card with a crisp header and optional right widget."""

    def __init__(
        self,
        title: str,
        subtitle: Optional[str] = None,
        right_widget: Optional[QWidget] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(14, 12, 14, 12)
        self._outer.setSpacing(10)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)

        lbl_title = QLabel(title)
        lbl_title.setObjectName("CardTitle")
        title_col.addWidget(lbl_title)

        if subtitle:
            lbl_sub = QLabel(subtitle)
            lbl_sub.setObjectName("MutedLabel")
            title_col.addWidget(lbl_sub)

        header.addLayout(title_col, 1)
        if right_widget is not None:
            header.addWidget(right_widget, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._outer.addLayout(header)

        divider = QFrame()
        divider.setObjectName("CardDivider")
        self._outer.addWidget(divider)

        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(8)
        self._outer.addLayout(self.body)


class CollapsibleSection(QWidget):
    """Compact toggleable drawer for secondary/advanced settings."""

    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        expanded: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._title = title
        self._expanded = expanded

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 2, 0, 0)
        root.setSpacing(6)

        self._btn = QPushButton()
        self._btn.setObjectName("GhostButton")
        self._btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn.clicked.connect(self._on_toggle)
        root.addWidget(self._btn)

        self._content = QWidget()
        self.content_layout = QVBoxLayout(self._content)
        self.content_layout.setContentsMargins(4, 2, 0, 2)
        self.content_layout.setSpacing(8)
        root.addWidget(self._content)

        self.set_expanded(expanded)

    def _on_toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        arrow = "▾" if self._expanded else "▸"
        self._btn.setText(f"{arrow}  {self._title}")
        self._content.setVisible(self._expanded)
        self.toggled.emit(self._expanded)

    def is_expanded(self) -> bool:
        return self._expanded


def set_pill_state(pill: QLabel, text: str, tone: str = "muted") -> None:
    """Style a StatusPill QLabel with a subtle colored background and border."""
    c = COLORS
    styles = {
        "green": (c["green_soft"], c["green_bg"], c["green"]),
        "red": (c["red_soft"], c["red_bg"], c["red"]),
        "amber": (c["amber_soft"], "#92400e", c["amber"]),
        "accent": (c["accent_soft"], c["accent"], "#93c5fd"),
        "muted": (c["surface_alt"], c["border"], c["muted"]),
    }
    bg, border, fg = styles.get(tone, styles["muted"])
    pill.setText(text)
    pill.setStyleSheet(
        f"background-color: {bg}; border: 1px solid {border}; "
        f"border-radius: 12px; padding: 4px 11px; font-size: 12px; "
        f"font-weight: 600; color: {fg};"
    )
