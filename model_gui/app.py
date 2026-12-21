"""PySide6 Model Explorer / Chess Move Scorer Visualiser."""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import chess.pgn
import chess.svg
import joblib
from cairosvg import svg2png
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.board_information import (
    get_lucas_analytics,
    is_under_mate_threat,
    king_danger,
    phase_of_game,
)
from gui.theme import COLORS, Card, build_stylesheet, set_pill_state
from model_gui.alter_move_prob import alter_move_probabilties
from model_gui.visualizer import get_move_arrows
from models.alter_move_prob_nn import AlterMoveProbNN
from models.models import MoveScorer

DEFAULT_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
WEIGHT_TYPES = ["opening", "midgame", "endgame", "defensive_tactics", "automatic"]
MOODS = ["confident", "cocky", "cautious", "tilted", "hurry", "flagging", "NN"]

PIECE_MATERIAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def _field_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("FieldLabel")
    return lbl


def _material_balance(board: chess.Board) -> int:
    score = 0
    for piece_type, value in PIECE_MATERIAL.items():
        score += len(board.pieces(piece_type, chess.WHITE)) * value
        score -= len(board.pieces(piece_type, chess.BLACK)) * value
    return score


class BoardView(QLabel):
    """Square-preserving board display that scales a high-res QPixmap smoothly."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._source_pixmap: Optional[QPixmap] = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 320)
        self.setStyleSheet(
            f"background-color: {COLORS['console_bg']}; "
            f"border: 1px solid {COLORS['border']}; "
            f"border-radius: 8px; padding: 6px;"
        )

    def set_board_pixmap(self, pixmap: QPixmap) -> None:
        self._source_pixmap = pixmap
        self._apply_scaled_pixmap()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_scaled_pixmap()

    def _apply_scaled_pixmap(self) -> None:
        if self._source_pixmap is None or self._source_pixmap.isNull():
            return
        avail = self.contentsRect().size() - QSize(12, 12)
        side = max(120, min(avail.width(), avail.height()))
        scaled = self._source_pixmap.scaled(
            side,
            side,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


class ModelExplorerWindow(QMainWindow):
    """PySide6 Model Explorer / Chess Move Scorer Visualiser."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Model Explorer — Chess Move Scorer Visualiser")
        self.resize(1280, 820)
        self.setMinimumSize(960, 660)

        icon_path = REPO_ROOT / "assets" / "icons" / "model_explorer.png"
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.default_fen = DEFAULT_FEN
        self.weight_types = list(WEIGHT_TYPES)
        self.moods = list(MOODS)

        # Model & analysis state
        self._scorer_cache: Dict[str, MoveScorer] = {}
        self.move_scorer: Optional[MoveScorer] = None
        self.model_selector_clf = None
        self.auto_selected_model: Optional[str] = None
        self.alter_nn_model: Optional[AlterMoveProbNN] = None

        self.current_board: Optional[chess.Board] = None
        self.current_move_probs: Dict[str, float] = {}
        self.selected_highlight_san: Optional[str] = None
        self.alter_log: str = ""

        # Re-entrancy guards
        self.is_analyzing = False
        self.is_navigating = False
        self._updating_controls = False

        # PGN state
        self.pgn_games: List[Tuple[str, chess.pgn.Game]] = []
        self.current_game: Optional[chess.pgn.Game] = None
        self.game_nodes: List[chess.pgn.GameNode] = []
        self.current_node_idx: int = 0

        self._build_ui()
        self._setup_shortcuts()

        # Load default model and initial position
        self.load_model()
        self.update_board(self.default_fen)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(14, 10, 14, 10)
        body_lay.setSpacing(10)

        # Main horizontal splitter: Left (Controls + Board) | Right (Moves + PGN/Log)
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setObjectName("MainSplitter")
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(5)
        self.main_splitter.setStyleSheet(
            f"QSplitter#MainSplitter::handle {{"
            f"  background-color: {COLORS['border']};"
            f"  width: 3px;"
            f"  border-radius: 1px;"
            f"  margin: 24px 1px;"
            f"}}"
            f"QSplitter#MainSplitter::handle:hover {{"
            f"  background-color: {COLORS['accent']};"
            f"}}"
        )

        left_pane = self._build_left_pane()
        right_pane = self._build_right_pane()

        self.main_splitter.addWidget(left_pane)
        self.main_splitter.addWidget(right_pane)
        self.main_splitter.setStretchFactor(0, 11)
        self.main_splitter.setStretchFactor(1, 9)
        self.main_splitter.setSizes([690, 560])

        body_lay.addWidget(self.main_splitter, 1)
        root.addWidget(body, 1)

        # Status bar
        status_bar = QStatusBar()
        status_bar.setSizeGripEnabled(False)
        status_bar.setStyleSheet(
            f"QStatusBar {{"
            f"  background-color: {COLORS['surface']};"
            f"  border-top: 1px solid {COLORS['border']};"
            f"  color: {COLORS['muted']};"
            f"  font-size: 11.5px;"
            f"  padding: 2px 10px;"
            f"}}"
        )
        self.setStatusBar(status_bar)

    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("HeaderBar")
        lay = QHBoxLayout(header)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(10)

        icon_path = REPO_ROOT / "assets" / "icons" / "model_explorer.png"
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
        lbl_title = QLabel("Model Explorer")
        lbl_title.setObjectName("AppTitle")
        lbl_sub = QLabel("Chess Move Scorer Visualiser")
        lbl_sub.setObjectName("AppSubtitle")
        title_col.addWidget(lbl_title)
        title_col.addWidget(lbl_sub)
        lay.addLayout(title_col)

        lay.addStretch(1)

        self.phase_pill = QLabel("Phase: —")
        self.phase_pill.setObjectName("StatusPill")
        set_pill_state(self.phase_pill, "Phase: —", "muted")
        lay.addWidget(self.phase_pill)

        self.model_pill = QLabel("Model: midgame")
        self.model_pill.setObjectName("StatusPill")
        set_pill_state(self.model_pill, "Model: midgame", "accent")
        lay.addWidget(self.model_pill)

        return header

    def _build_left_pane(self) -> QWidget:
        pane = QWidget()
        lay = QVBoxLayout(pane)
        lay.setContentsMargins(0, 0, 4, 0)
        lay.setSpacing(10)

        # Position & Model Controls Card
        controls_card = Card("Position & Model Controls")

        # Row 1: FEN input + Analyse + Reset
        fen_row = QHBoxLayout()
        fen_row.setSpacing(8)
        fen_row.addWidget(_field_label("FEN"))

        self.fen_input = QLineEdit(self.default_fen)
        self.fen_input.setPlaceholderText("Paste a FEN string...")
        self.fen_input.returnPressed.connect(self.on_submit_fen)
        fen_row.addWidget(self.fen_input, 1)

        self.btn_analyse = QPushButton("Analyse")
        self.btn_analyse.setObjectName("AccentButton")
        self.btn_analyse.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_analyse.clicked.connect(self.on_submit_fen)
        fen_row.addWidget(self.btn_analyse)

        self.btn_reset_fen = QPushButton("Reset")
        self.btn_reset_fen.setToolTip("Reset to starting chess position")
        self.btn_reset_fen.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_fen.clicked.connect(self.on_reset_fen)
        fen_row.addWidget(self.btn_reset_fen)

        controls_card.body.addLayout(fen_row)

        # Row 2: Weight Type + Auto badge + Alter Probabilities + Mood
        model_row = QHBoxLayout()
        model_row.setSpacing(10)

        model_row.addWidget(_field_label("Weights"))
        self.weight_combo = QComboBox()
        self.weight_combo.addItems(self.weight_types)
        self.weight_combo.setCurrentText("midgame")
        self.weight_combo.setMinimumWidth(145)
        self.weight_combo.currentTextChanged.connect(self.on_weight_changed)
        model_row.addWidget(self.weight_combo)

        self.auto_model_label = QLabel("")
        self.auto_model_label.setObjectName("MutedLabel")
        self.auto_model_label.setVisible(False)
        model_row.addWidget(self.auto_model_label)

        model_row.addSpacing(8)

        self.alter_check = QCheckBox("Alter Move Probabilities")
        self.alter_check.stateChanged.connect(self.on_alter_changed)
        model_row.addWidget(self.alter_check)

        model_row.addWidget(_field_label("Mood"))
        self.mood_combo = QComboBox()
        self.mood_combo.addItems(self.moods)
        self.mood_combo.setCurrentText("confident")
        self.mood_combo.setMinimumWidth(110)
        self.mood_combo.currentTextChanged.connect(self.on_mood_changed)
        model_row.addWidget(self.mood_combo)

        model_row.addStretch(1)
        controls_card.body.addLayout(model_row)

        lay.addWidget(controls_card)

        # Chess Board Card
        arrow_controls = QWidget()
        arrow_lay = QHBoxLayout(arrow_controls)
        arrow_lay.setContentsMargins(0, 0, 0, 0)
        arrow_lay.setSpacing(8)

        self.arrow_check = QCheckBox("Show arrows")
        self.arrow_check.setChecked(True)
        self.arrow_check.stateChanged.connect(self.redraw_board)
        arrow_lay.addWidget(self.arrow_check)

        arrow_lay.addWidget(_field_label("Top"))
        self.arrow_count_spin = QSpinBox()
        self.arrow_count_spin.setRange(1, 10)
        self.arrow_count_spin.setValue(3)
        self.arrow_count_spin.setFixedWidth(56)
        self.arrow_count_spin.valueChanged.connect(self.redraw_board)
        arrow_lay.addWidget(self.arrow_count_spin)

        self.btn_clear_highlight = QPushButton("Show All")
        self.btn_clear_highlight.setObjectName("SmallButton")
        self.btn_clear_highlight.setToolTip("Clear single-move highlight and show top move arrows")
        self.btn_clear_highlight.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear_highlight.setVisible(False)
        self.btn_clear_highlight.clicked.connect(self.clear_move_highlight)
        arrow_lay.addWidget(self.btn_clear_highlight)

        board_card = Card("Chess Board", right_widget=arrow_controls)

        self.board_view = BoardView()
        board_card.body.addWidget(self.board_view, 1)

        # Position Info Strip (Turn, Phase, King Danger, Material)
        info_strip = QHBoxLayout()
        info_strip.setContentsMargins(0, 2, 0, 0)
        info_strip.setSpacing(8)

        self.kpi_turn = self._make_mini_kpi("Side to Move", "White")
        self.kpi_phase = self._make_mini_kpi("Game Phase", "Opening")
        self.kpi_danger = self._make_mini_kpi("King Danger (W / B)", "0 / 0")
        self.kpi_material = self._make_mini_kpi("Material", "Even")

        for kpi_frame, _ in (self.kpi_turn, self.kpi_phase, self.kpi_danger, self.kpi_material):
            info_strip.addWidget(kpi_frame, 1)

        board_card.body.addLayout(info_strip)
        lay.addWidget(board_card, 1)

        return pane

    def _make_mini_kpi(self, title: str, initial: str) -> Tuple[QFrame, QLabel]:
        frame = QFrame()
        frame.setObjectName("KpiCard")
        flay = QVBoxLayout(frame)
        flay.setContentsMargins(10, 6, 10, 6)
        flay.setSpacing(1)

        lbl_t = QLabel(title)
        lbl_t.setObjectName("KpiTitle")
        lbl_v = QLabel(initial)
        lbl_v.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {COLORS['fg']};")
        flay.addWidget(lbl_t)
        flay.addWidget(lbl_v)
        return frame, lbl_v

    def _build_right_pane(self) -> QWidget:
        pane = QWidget()
        lay = QVBoxLayout(pane)
        lay.setContentsMargins(4, 0, 0, 0)
        lay.setSpacing(0)

        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.setChildrenCollapsible(False)

        # Top: Move Probabilities Card
        self.top_move_badge = QLabel("Top: —")
        self.top_move_badge.setObjectName("StatusPill")
        set_pill_state(self.top_move_badge, "Top: —", "muted")

        moves_card = Card(
            "Human-like Move Probabilities",
            subtitle="Click a row to highlight that move on the board",
            right_widget=self.top_move_badge,
        )

        self.moves_table = QTableWidget(0, 3)
        self.moves_table.setHorizontalHeaderLabels(["#", "Move", "Probability"])
        self.moves_table.setAlternatingRowColors(True)
        self.moves_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.moves_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.moves_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.moves_table.verticalHeader().setVisible(False)
        self.moves_table.setShowGrid(False)

        m_hdr = self.moves_table.horizontalHeader()
        m_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        m_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        m_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.moves_table.setColumnWidth(0, 44)
        self.moves_table.itemSelectionChanged.connect(self.on_move_selected)

        moves_card.body.addWidget(self.moves_table, 1)
        self.right_splitter.addWidget(moves_card)

        # Bottom: Tabbed PGN & Alteration Log
        bottom_card = QFrame()
        bottom_card.setObjectName("Card")
        bottom_lay = QVBoxLayout(bottom_card)
        bottom_lay.setContentsMargins(12, 8, 12, 12)
        bottom_lay.setSpacing(6)

        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(self._build_pgn_tab(), "PGN && Game Moves")
        self.right_tabs.addTab(self._build_log_tab(), "Alteration Log")

        bottom_lay.addWidget(self.right_tabs, 1)
        self.right_splitter.addWidget(bottom_card)

        self.right_splitter.setStretchFactor(0, 11)
        self.right_splitter.setStretchFactor(1, 10)
        self.right_splitter.setSizes([360, 320])

        lay.addWidget(self.right_splitter, 1)
        return pane

    def _build_pgn_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(8)

        # Import + Game Selector
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        self.btn_import_pgn = QPushButton("Import PGN...")
        self.btn_import_pgn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_import_pgn.clicked.connect(self.import_pgn)
        top_row.addWidget(self.btn_import_pgn)

        top_row.addWidget(_field_label("Game"))
        self.game_combo = QComboBox()
        self.game_combo.setPlaceholderText("No PGN loaded")
        self.game_combo.currentIndexChanged.connect(self.on_game_selected)
        top_row.addWidget(self.game_combo, 1)

        lay.addLayout(top_row)

        # Navigation bar
        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)

        self.btn_first = QPushButton("|<")
        self.btn_first.setObjectName("SmallButton")
        self.btn_first.setToolTip("Start of game")
        self.btn_first.setFixedWidth(40)
        self.btn_first.clicked.connect(lambda: self.safe_navigate("first"))

        self.btn_prev = QPushButton("<")
        self.btn_prev.setObjectName("SmallButton")
        self.btn_prev.setToolTip("Previous move (Left Arrow)")
        self.btn_prev.setFixedWidth(40)
        self.btn_prev.clicked.connect(lambda: self.safe_navigate("prev"))

        self.btn_next = QPushButton(">")
        self.btn_next.setObjectName("SmallButton")
        self.btn_next.setToolTip("Next move (Right Arrow)")
        self.btn_next.setFixedWidth(40)
        self.btn_next.clicked.connect(lambda: self.safe_navigate("next"))

        self.btn_last = QPushButton(">|")
        self.btn_last.setObjectName("SmallButton")
        self.btn_last.setToolTip("End of game")
        self.btn_last.setFixedWidth(40)
        self.btn_last.clicked.connect(lambda: self.safe_navigate("last"))

        for btn in (self.btn_first, self.btn_prev, self.btn_next, self.btn_last):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            nav_row.addWidget(btn)

        self.move_counter_label = QLabel("Move: 0 / 0")
        self.move_counter_label.setObjectName("FieldLabel")
        nav_row.addSpacing(6)
        nav_row.addWidget(self.move_counter_label)
        nav_row.addStretch(1)

        hint = QLabel("Keys: ← / →")
        hint.setObjectName("MutedLabel")
        nav_row.addWidget(hint)

        lay.addLayout(nav_row)

        # Game Moves Table
        self.game_moves_table = QTableWidget(0, 3)
        self.game_moves_table.setHorizontalHeaderLabels(["#", "White", "Black"])
        self.game_moves_table.setAlternatingRowColors(True)
        self.game_moves_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.game_moves_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.game_moves_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.game_moves_table.verticalHeader().setVisible(False)
        self.game_moves_table.setShowGrid(False)

        g_hdr = self.game_moves_table.horizontalHeader()
        g_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        g_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        g_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.game_moves_table.setColumnWidth(0, 44)
        self.game_moves_table.cellClicked.connect(self.on_game_move_clicked)

        lay.addWidget(self.game_moves_table, 1)
        self._update_nav_buttons()
        return tab

    def _build_log_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(6)

        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("ConsoleView")
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText(
            "Enable 'Alter Move Probabilities' to inspect mood or AlterMoveProbNN adjustments."
        )
        lay.addWidget(self.log_view, 1)
        return tab

    def _setup_shortcuts(self) -> None:
        self._sc_prev = QShortcut(QKeySequence(Qt.Key.Key_Left), self)
        self._sc_prev.activated.connect(self._on_shortcut_prev)

        self._sc_next = QShortcut(QKeySequence(Qt.Key.Key_Right), self)
        self._sc_next.activated.connect(self._on_shortcut_next)

    def _on_shortcut_prev(self) -> None:
        if isinstance(QApplication.focusWidget(), QLineEdit):
            return
        self.safe_navigate("prev")

    def _on_shortcut_next(self) -> None:
        if isinstance(QApplication.focusWidget(), QLineEdit):
            return
        self.safe_navigate("next")

    def _set_status(self, message: str) -> None:
        self.statusBar().showMessage(message)

    # ------------------------------------------------------------------
    # Model Loading & Automatic Selection
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """Load the MoveScorer with the currently selected weight type."""
        weight_type = self.weight_combo.currentText()
        self.auto_selected_model = None

        if weight_type == "automatic":
            if self.current_board is not None:
                self.auto_selected_model = self.get_game_phase_model(self.current_board)
                weight_type = self.auto_selected_model
                print(f"Automatic mode selected '{weight_type}' model for current position")
            else:
                weight_type = "midgame"
                self.auto_selected_model = weight_type
                print("Automatic mode defaulting to 'midgame' model (no board available)")

        if weight_type in self._scorer_cache:
            self.move_scorer = self._scorer_cache[weight_type]
        else:
            move_from_path = str(
                REPO_ROOT / "models" / "model_weights" / f"piece_selector_{weight_type}_weights.pth"
            )
            move_to_path = str(
                REPO_ROOT / "models" / "model_weights" / f"piece_to_{weight_type}_weights.pth"
            )
            self.move_scorer = MoveScorer(
                move_from_weights_path=move_from_path,
                move_to_weights_path=move_to_path,
            )
            self._scorer_cache[weight_type] = self.move_scorer

        self.load_alter_nn_model()

        if self.auto_selected_model:
            self.auto_model_label.setText(f"(using {self.auto_selected_model})")
            self.auto_model_label.setVisible(True)
            set_pill_state(self.model_pill, f"Auto → {self.auto_selected_model}", "accent")
            self._set_status(f"Automatic mode — using {self.auto_selected_model} weights")
        else:
            self.auto_model_label.setText("")
            self.auto_model_label.setVisible(False)
            set_pill_state(self.model_pill, f"Model: {weight_type}", "accent")
            self._set_status(f"Loaded {weight_type} weights")

    def load_alter_nn_model(self) -> None:
        """Load the AlterMoveProbNN model with its trained weights."""
        if self.alter_nn_model is not None:
            return
        try:
            import torch

            self.alter_nn_model = AlterMoveProbNN()
            weights_dir = REPO_ROOT / "development" / "alter_move_prob_train" / "data"
            weights_path = weights_dir / "alter_move_prob_nn_best.pth"
            weights_dir.mkdir(parents=True, exist_ok=True)

            if weights_path.is_file():
                self.alter_nn_model.load_state_dict(
                    torch.load(str(weights_path), map_location=torch.device("cpu"), weights_only=True)
                )
                print("Loaded AlterMoveProbNN weights from:", weights_path)
            else:
                print("No trained weights found for AlterMoveProbNN. Using default parameters.")

            self.alter_nn_model.eval()
        except Exception as e:
            print(f"Error loading AlterMoveProbNN model: {e}")
            traceback.print_exc()
            self.alter_nn_model = None

    def get_game_phase_model(self, board: chess.Board) -> str:
        """Select model based on game phase, overriding with defensive_tactics under mate threat."""
        game_phase = phase_of_game(board)
        if is_under_mate_threat(board, board.turn):
            return "defensive_tactics"
        return game_phase

    def load_decision_tree_classifier(self) -> None:
        """Load the decision tree classifier for automatic model selection."""
        model_path = REPO_ROOT / "development" / "alter_move_prob_train" / "data" / "model_selector_clf.joblib"
        try:
            if model_path.is_file():
                self.model_selector_clf = joblib.load(str(model_path))
                print(f"Loaded model selector from {model_path}")
            else:
                print(f"Model selector not found at {model_path}.")
                self.model_selector_clf = None
        except Exception as e:
            print(f"Error loading model selector: {e}")
            traceback.print_exc()
            self.model_selector_clf = None

    def predict_best_model(self, board: chess.Board) -> str:
        """Predict the best move scorer model to use for a given board position."""
        if self.model_selector_clf is None:
            return "midgame"

        try:
            game_phase = phase_of_game(board)
            phase_map = {"opening": 0, "midgame": 1, "endgame": 2}
            game_phase_numeric = phase_map[game_phase]

            self_king_danger = king_danger(board, board.turn, game_phase)
            opp_king_danger = king_danger(board, not board.turn, game_phase)

            complexity, win_prob, efficient_mobility, narrowness, piece_activity = get_lucas_analytics(board)

            import pandas as pd

            features = pd.DataFrame(
                [
                    [
                        complexity,
                        win_prob,
                        efficient_mobility,
                        narrowness,
                        piece_activity,
                        game_phase_numeric,
                        self_king_danger,
                        opp_king_danger,
                    ]
                ],
                columns=[
                    "complexity",
                    "win_prob",
                    "efficient_mobility",
                    "narrowness",
                    "piece_activity",
                    "game_phase",
                    "self_king_danger",
                    "opp_king_danger",
                ],
            )
            return str(self.model_selector_clf.predict(features)[0])
        except Exception as e:
            print(f"Error predicting best model: {e}")
            traceback.print_exc()
            return "midgame"

    # ------------------------------------------------------------------
    # Board Rendering & Position Analysis
    # ------------------------------------------------------------------

    def _render_svg_to_view(self, board: chess.Board, arrows: Optional[List[chess.svg.Arrow]] = None) -> None:
        svg_data = chess.svg.board(
            board=board,
            size=640,
            arrows=arrows or [],
            coordinates=True,
        )
        png_bytes = svg2png(bytestring=svg_data.encode("utf-8"))
        pixmap = QPixmap()
        pixmap.loadFromData(png_bytes, "PNG")
        self.board_view.set_board_pixmap(pixmap)

    def render_board(self) -> None:
        if self.current_board is None:
            return
        try:
            arrows: List[chess.svg.Arrow] = []
            if self.selected_highlight_san:
                try:
                    move = self.current_board.parse_san(self.selected_highlight_san)
                    arrows = [chess.svg.Arrow(move.from_square, move.to_square, color="#22c55e")]
                except ValueError:
                    self.selected_highlight_san = None
                    self.btn_clear_highlight.setVisible(False)
            elif self.arrow_check.isChecked() and self.current_move_probs:
                try:
                    arrows = get_move_arrows(
                        self.current_board,
                        self.current_move_probs,
                        self.arrow_count_spin.value(),
                    )
                except Exception:
                    arrows = self._fallback_move_arrows(
                        self.current_board,
                        self.current_move_probs,
                        self.arrow_count_spin.value(),
                    )

            self._render_svg_to_view(self.current_board, arrows)
        except Exception as e:
            traceback.print_exc()
            self._set_status(f"Error rendering board: {e}")

    def _fallback_move_arrows(
        self,
        board: chess.Board,
        move_probs: Dict[str, float],
        max_arrows: int = 5,
    ) -> List[chess.svg.Arrow]:
        """Fallback arrow builder compatible with matplotlib 3.9+ (without cm.get_cmap)."""
        sorted_moves = sorted(move_probs.items(), key=lambda x: x[1], reverse=True)[:max_arrows]
        if not sorted_moves:
            return []

        max_prob = max(sorted_moves[0][1], 0.5)
        try:
            import matplotlib
            import matplotlib.colors as mcolors

            cmap = matplotlib.colormaps["plasma"]
        except Exception:
            cmap = None
            mcolors = None

        palette = ["#f0f921", "#f89540", "#cc4778", "#7e03a8", "#3b82f6"]
        arrows: List[chess.svg.Arrow] = []
        for idx, (move_san, prob) in enumerate(sorted_moves):
            try:
                move = board.parse_san(move_san)
                if cmap is not None and mcolors is not None:
                    norm_prob = (max(prob, 0.0) / max_prob) ** 0.7
                    hex_color = mcolors.rgb2hex(cmap(norm_prob)[:3])
                else:
                    hex_color = palette[idx % len(palette)]
                arrows.append(chess.svg.Arrow(move.from_square, move.to_square, color=hex_color))
            except ValueError:
                continue
        return arrows

    def redraw_board(self) -> None:
        if self.current_board is not None:
            self.render_board()

    def clear_move_highlight(self) -> None:
        self.selected_highlight_san = None
        self.btn_clear_highlight.setVisible(False)
        self.moves_table.clearSelection()
        self.redraw_board()

    def _update_position_info(self, board: chess.Board) -> None:
        phase = phase_of_game(board)
        phase_title = phase.capitalize()

        turn_text = "White" if board.turn == chess.WHITE else "Black"
        if board.is_checkmate():
            turn_text += " (Mate)"
        elif board.is_check():
            turn_text += " (Check)"
        self.kpi_turn[1].setText(turn_text)
        self.kpi_phase[1].setText(phase_title)

        try:
            w_danger = king_danger(board, chess.WHITE, phase)
            b_danger = king_danger(board, chess.BLACK, phase)
            self.kpi_danger[1].setText(f"{w_danger:.0f} / {b_danger:.0f}")
        except Exception:
            self.kpi_danger[1].setText("—")

        mat = _material_balance(board)
        if mat == 0:
            mat_str = "Even"
        elif mat > 0:
            mat_str = f"+{mat} White"
        else:
            mat_str = f"+{abs(mat)} Black"
        self.kpi_material[1].setText(mat_str)

        tone = {"opening": "green", "midgame": "amber", "endgame": "accent"}.get(phase, "muted")
        set_pill_state(self.phase_pill, f"Phase: {phase_title}", tone)

    def update_board(self, fen: str) -> None:
        try:
            board = chess.Board(fen.strip())
            self.current_board = board
            self.selected_highlight_san = None
            self.btn_clear_highlight.setVisible(False)

            if self.fen_input.text().strip() != board.fen():
                self.fen_input.setText(board.fen())

            self._update_position_info(board)
            self.render_board()
            self._set_status(f"Position loaded: {board.fen()}")

            if self.weight_combo.currentText() == "automatic":
                self.load_model()

            if not self.is_analyzing:
                self.analyse_position(board)
        except Exception as e:
            self._set_status(f"Invalid FEN / Error: {e}")
            print(f"Error: {e}")

    def analyse_position(self, board: chess.Board) -> None:
        if self.is_analyzing:
            return
        self.is_analyzing = True

        try:
            self.moves_table.blockSignals(True)
            self.moves_table.setRowCount(0)
            self.moves_table.blockSignals(False)

            self.current_move_probs = {}
            self.selected_highlight_san = None
            self.btn_clear_highlight.setVisible(False)
            self.alter_log = ""
            self.update_log_display("")

            if self.weight_combo.currentText() == "automatic":
                self.load_model()

            if self.move_scorer is None:
                self.load_model()

            original_board = board.copy()
            mirrored = False
            if board.turn == chess.BLACK:
                move_scorer_board = board.mirror()
                mirrored = True
                self._set_status(f"Position loaded: {board.fen()} (mirrored for black to move)")
            else:
                move_scorer_board = board.copy()

            if not any(move_scorer_board.legal_moves):
                set_pill_state(self.top_move_badge, "No legal moves", "muted")
                self.render_board()
                return

            _, move_probs = self.move_scorer.get_move_dic(move_scorer_board, san=True, top=20)

            if mirrored:
                self.current_board = original_board
                original_move_probs: Dict[str, float] = {}
                for move_san, prob in move_probs.items():
                    try:
                        move = move_scorer_board.parse_san(move_san)
                        mirrored_move = chess.Move(
                            chess.square_mirror(move.from_square),
                            chess.square_mirror(move.to_square),
                            move.promotion,
                        )
                        if mirrored_move in original_board.legal_moves:
                            original_move_probs[original_board.san(mirrored_move)] = prob
                    except ValueError:
                        continue
                move_probs = original_move_probs

            if self.alter_check.isChecked():
                uci_probs: Dict[str, float] = {}
                for move_san, prob in move_probs.items():
                    try:
                        move = board.parse_san(move_san)
                        uci_probs[move.uci()] = prob
                    except ValueError:
                        print(f"Error parsing move: {move_san} in position {board.fen()}")
                        continue

                prev_board = None
                prev_prev_board = None
                if self.current_node_idx > 0 and self.game_nodes:
                    curr_node = self.game_nodes[self.current_node_idx]
                    if curr_node.parent:
                        prev_board = curr_node.parent.board()
                    if prev_board and curr_node.parent and curr_node.parent.parent:
                        prev_prev_board = curr_node.parent.parent.board()

                mood = self.mood_combo.currentText()
                if mood == "NN" and self.alter_nn_model is not None:
                    import torch

                    with torch.no_grad():
                        try:
                            altered_probs, self.alter_log = self.alter_nn_model(
                                uci_probs, board, prev_board, prev_prev_board
                            )
                            altered_probs = {
                                k: float(v) if torch.is_tensor(v) else v
                                for k, v in altered_probs.items()
                            }
                        except Exception as e:
                            print(f"Error using AlterMoveProbNN: {e}")
                            traceback.print_exc()
                            altered_probs = uci_probs
                            self.alter_log = f"Error using AlterMoveProbNN: {e}"
                else:
                    altered_probs, self.alter_log = alter_move_probabilties(
                        uci_probs, board, prev_board, prev_prev_board, mood
                    )

                move_probs = {}
                for move_uci, prob in altered_probs.items():
                    try:
                        move = chess.Move.from_uci(move_uci)
                        if move in board.legal_moves:
                            move_probs[board.san(move)] = prob
                    except ValueError:
                        continue

                self.update_log_display(self.alter_log)

            self.current_move_probs = move_probs
            sorted_moves = sorted(move_probs.items(), key=lambda x: x[1], reverse=True)

            self.moves_table.blockSignals(True)
            self.moves_table.setRowCount(len(sorted_moves))
            for row, (move_san, prob) in enumerate(sorted_moves):
                rank_item = QTableWidgetItem(str(row + 1))
                rank_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                rank_item.setForeground(QColor(COLORS["muted"]))

                move_item = QTableWidgetItem(move_san)
                move_item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                if row == 0:
                    font = move_item.font()
                    font.setBold(True)
                    move_item.setFont(font)

                prob_item = QTableWidgetItem(f"{prob * 100:.2f}%")
                prob_item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
                if row == 0:
                    prob_item.setForeground(QColor(COLORS["green"]))

                self.moves_table.setItem(row, 0, rank_item)
                self.moves_table.setItem(row, 1, move_item)
                self.moves_table.setItem(row, 2, prob_item)
            self.moves_table.blockSignals(False)

            if sorted_moves:
                top_san, top_prob = sorted_moves[0]
                set_pill_state(self.top_move_badge, f"Top: {top_san} ({top_prob * 100:.1f}%)", "green")
            else:
                set_pill_state(self.top_move_badge, "Top: —", "muted")

            self.render_board()
        except Exception as e:
            self._set_status(f"Analysis error: {e}")
            print(f"Analysis error: {e}")
            traceback.print_exc()
        finally:
            self.is_analyzing = False

    def update_log_display(self, log_text: str) -> None:
        self.log_view.setPlainText(log_text or "")

    # ------------------------------------------------------------------
    # Control Callbacks
    # ------------------------------------------------------------------

    def on_submit_fen(self) -> None:
        self.update_board(self.fen_input.text())

    def on_reset_fen(self) -> None:
        self.fen_input.setText(self.default_fen)
        self.update_board(self.default_fen)

    def on_weight_changed(self, _text: str) -> None:
        if self._updating_controls:
            return
        try:
            self.load_model()
            if self.current_board is not None:
                self.analyse_position(self.current_board)
        except Exception as e:
            self._set_status(f"Error loading weights: {e}")
            print(f"Error loading weights: {e}")

    def on_mood_changed(self, text: str) -> None:
        if self._updating_controls:
            return
        if text == "NN" and self.alter_nn_model is None:
            self.load_alter_nn_model()
        if self.alter_check.isChecked() and self.current_board is not None:
            self.analyse_position(self.current_board)

    def on_alter_changed(self, _state: int) -> None:
        if self._updating_controls:
            return
        if self.current_board is not None:
            self.analyse_position(self.current_board)

    def on_move_selected(self) -> None:
        rows = self.moves_table.selectionModel().selectedRows()
        if not rows or self.current_board is None:
            return
        row = rows[0].row()
        move_item = self.moves_table.item(row, 1)
        if move_item is None:
            return
        move_san = move_item.text()
        self.selected_highlight_san = move_san
        self.btn_clear_highlight.setVisible(True)
        self.render_board()
        self._set_status(f"Selected move: {move_san}")

    # ------------------------------------------------------------------
    # PGN Import & Navigation
    # ------------------------------------------------------------------

    def import_pgn(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select PGN File",
            "",
            "PGN Files (*.pgn);;All Files (*)",
        )
        if not filepath:
            return

        try:
            self.pgn_games = []
            self.game_nodes = []

            with open(filepath, "r", encoding="utf-8-sig") as pgn_file:
                game = chess.pgn.read_game(pgn_file)
                game_count = 0
                while game is not None:
                    game_count += 1
                    white = game.headers.get("White", "Unknown")
                    black = game.headers.get("Black", "Unknown")
                    date = game.headers.get("Date", "????-??-??")
                    result = game.headers.get("Result", "*")
                    description = f"Game {game_count}: {white} vs {black} ({date}) {result}"
                    self.pgn_games.append((description, game))
                    game = chess.pgn.read_game(pgn_file)

            self.game_combo.blockSignals(True)
            self.game_combo.clear()
            for desc, _ in self.pgn_games:
                self.game_combo.addItem(desc)
            self.game_combo.blockSignals(False)

            if self.pgn_games:
                self.game_combo.setCurrentIndex(0)
                self.on_game_selected(0)
                self._set_status(f"Loaded PGN with {len(self.pgn_games)} game(s)")
            else:
                self._set_status("No games found in the PGN file")
        except Exception as e:
            self._set_status(f"Error loading PGN: {e}")
            print(f"Error loading PGN: {e}")

    def on_game_selected(self, index: int) -> None:
        if not self.pgn_games or index < 0 or index >= len(self.pgn_games):
            return

        self.current_game = self.pgn_games[index][1]
        self.game_nodes = [self.current_game]
        node = self.current_game
        while node.variations:
            node = node.variations[0]
            self.game_nodes.append(node)

        # Populate move pairs table
        move_pairs: List[Tuple[int, str, str]] = []
        current_move_num = 0
        for gnode in self.game_nodes[1:]:
            prev_board = gnode.parent.board()
            if prev_board.turn == chess.WHITE:
                current_move_num += 1
                move_pairs.append((current_move_num, gnode.san(), ""))
            else:
                if not move_pairs:
                    current_move_num = 1
                    move_pairs.append((current_move_num, "...", gnode.san()))
                else:
                    num, w_san, _ = move_pairs[-1]
                    move_pairs[-1] = (num, w_san, gnode.san())

        self.game_moves_table.blockSignals(True)
        self.game_moves_table.setRowCount(len(move_pairs))
        for row, (move_num, w_san, b_san) in enumerate(move_pairs):
            num_item = QTableWidgetItem(str(move_num))
            num_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            num_item.setForeground(QColor(COLORS["muted"]))
            num_item.setFlags(num_item.flags() & ~Qt.ItemFlag.ItemIsSelectable)

            w_item = QTableWidgetItem(w_san)
            b_item = QTableWidgetItem(b_san)

            self.game_moves_table.setItem(row, 0, num_item)
            self.game_moves_table.setItem(row, 1, w_item)
            self.game_moves_table.setItem(row, 2, b_item)
        self.game_moves_table.blockSignals(False)

        self.current_node_idx = -1
        self.safe_navigate("first")

    def _update_nav_buttons(self) -> None:
        total = max(0, len(self.game_nodes) - 1)
        has_game = len(self.game_nodes) > 1
        self.btn_first.setEnabled(has_game and self.current_node_idx > 0)
        self.btn_prev.setEnabled(has_game and self.current_node_idx > 0)
        self.btn_next.setEnabled(has_game and self.current_node_idx < total)
        self.btn_last.setEnabled(has_game and self.current_node_idx < total)
        shown_idx = max(0, self.current_node_idx) if has_game else 0
        self.move_counter_label.setText(f"Move: {shown_idx} / {total}")

    def safe_navigate(self, direction) -> None:
        try:
            self.navigate_game(direction)
        except Exception as e:
            print(f"Error during navigation: {e}")
            traceback.print_exc()

    def navigate_game(self, direction) -> None:
        if not self.game_nodes or self.is_navigating:
            return

        self.is_navigating = True
        try:
            old_idx = self.current_node_idx
            total_nodes = len(self.game_nodes)
            new_idx = old_idx

            if direction == "first":
                new_idx = 0
            elif direction == "prev":
                new_idx = max(0, old_idx - 1)
            elif direction == "next":
                new_idx = min(total_nodes - 1, old_idx + 1)
            elif direction == "last":
                new_idx = total_nodes - 1
            elif isinstance(direction, int):
                new_idx = min(max(0, direction), total_nodes - 1)

            self.current_node_idx = new_idx
            self._update_nav_buttons()

            if old_idx != new_idx:
                node = self.game_nodes[new_idx]
                board = node.board()
                self.update_board(board.fen())
                self._select_current_move_in_table()
        finally:
            self.is_navigating = False

    def _select_current_move_in_table(self) -> None:
        self.game_moves_table.blockSignals(True)
        try:
            self.game_moves_table.clearSelection()
            if self.current_node_idx <= 0:
                return
            node = self.game_nodes[self.current_node_idx]
            ply = node.ply()
            move_number = (ply + 1) // 2
            col = 2 if (ply % 2 == 0) else 1
            row = move_number - 1
            if 0 <= row < self.game_moves_table.rowCount():
                item = self.game_moves_table.item(row, col)
                if item is not None:
                    self.game_moves_table.setCurrentCell(row, col)
                    self.game_moves_table.scrollToItem(item)
        finally:
            self.game_moves_table.blockSignals(False)

    def on_game_move_clicked(self, row: int, col: int) -> None:
        if self.is_navigating or col not in (1, 2):
            return
        num_item = self.game_moves_table.item(row, 0)
        cell_item = self.game_moves_table.item(row, col)
        if num_item is None or cell_item is None or not cell_item.text().strip():
            return

        move_number = int(num_item.text())
        is_black_move = col == 2

        for i, node in enumerate(self.game_nodes):
            if i == 0:
                continue
            ply = node.ply()
            node_move_number = (ply + 1) // 2
            node_is_black = (ply % 2 == 0)
            if node_move_number == move_number and node_is_black == is_black_move:
                self.safe_navigate(i)
                return

    # ------------------------------------------------------------------
    # CLI Initialization Helper
    # ------------------------------------------------------------------

    def apply_cli_args(self, args: argparse.Namespace) -> None:
        self._updating_controls = True
        try:
            if args.weight_type:
                self.weight_combo.setCurrentText(args.weight_type)
            if args.mood:
                self.mood_combo.setCurrentText(args.mood)
            if args.alter:
                self.alter_check.setChecked(True)
            if args.fen:
                self.fen_input.setText(args.fen)
        finally:
            self._updating_controls = False

        if args.weight_type:
            self.load_model()
        if args.mood == "NN" and self.alter_nn_model is None:
            self.load_alter_nn_model()

        if args.fen:
            self.update_board(args.fen)
        elif args.weight_type or args.mood or args.alter:
            if self.current_board is not None:
                self.analyse_position(self.current_board)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chess Move Scorer GUI")
    parser.add_argument("--fen", default=None, help="FEN to open immediately, skipping manual entry")
    parser.add_argument(
        "--weight-type",
        dest="weight_type",
        default=None,
        choices=WEIGHT_TYPES,
        help="Model weights to use (default: midgame)",
    )
    parser.add_argument(
        "--mood",
        default=None,
        choices=MOODS,
        help=(
            "Mood used for probability alteration; NN runs the live production "
            "AlterMoveProbNN model instead of the GUI's separate reference heuristics"
        ),
    )
    parser.add_argument(
        "--alter",
        action="store_true",
        help="Tick 'Alter Move Probabilities' before analysing",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args, qt_args = parser.parse_known_args(argv)

    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "HumanChessPlayer.ModelExplorer"
            )
        except Exception:
            pass

    QGuiApplication.setApplicationName("Model Explorer")
    QGuiApplication.setDesktopFileName("hcp-model-explorer")
    app = QApplication([sys.argv[0], *qt_args])
    app.setStyle("Fusion")

    icon_path = REPO_ROOT / "assets" / "icons" / "model_explorer.png"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))

    app.setStyleSheet(build_stylesheet())

    win = ModelExplorerWindow()
    win.apply_cli_args(args)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
