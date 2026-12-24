"""PySide6 Model Explorer — Human Move Probability Visualiser."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chess
import chess.pgn
import chess.svg
from cairosvg import svg2png
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QPixmap,
    QShortcut,
)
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
    is_under_mate_threat,
    king_danger,
    phase_of_game,
)
from common.constants import ALTER_MOVE_PROB_WEIGHTS_PTH, PROB_MODEL
from engine_components.prob_models import (
    MoveContext,
    PolicyNetProbModel,
    resolve_weights,
)
from gui.config import discover_prob_models
from gui.theme import COLORS, Card, build_stylesheet, set_pill_state
from model_gui.alter_move_prob import alter_move_probabilties
from model_gui.log_loader import (
    LogGameSummary,
    ReconstructedGame,
    discover_logged_sessions,
    list_past_games,
    load_logged_game,
)
from model_gui.visualizer import get_move_arrows
from models.alter_move_prob_nn import AlterMoveProbNN
from models.history import move_dict
from models.models import MoveScorer

DEFAULT_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
LEGACY_SPEC = "legacy"
LEGACY_LABEL = "Legacy (MoveScorer + Alter)"
WEIGHT_TYPES = ["opening", "midgame", "endgame", "defensive_tactics", "automatic"]
MOODS = ["confident", "cocky", "cautious", "tilted", "hurry", "flagging", "NN"]

PIECE_MATERIAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

_MOVE_NUMBER_RE = re.compile(r"^\d+\.+$")
_COMMENT_RE = re.compile(r"\{[^}]*\}")
_RESULT_TOKENS = {"1-0", "0-1", "1/2-1/2", "*"}


def discover_explorer_models(weights_dir: Optional[Path] = None) -> List[Tuple[str, str]]:
    """Return selectable ``(label, spec)`` entries for the Model Explorer.

    Policy-net checkpoints from ``models/model_weights/`` come first (with the
    configured default ``PROB_MODEL`` first if present), followed by the legacy
    ``MoveScorer + Alter`` pipeline.
    """
    checkpoints = (
        discover_prob_models(weights_dir)
        if weights_dir is not None
        else discover_prob_models()
    )
    ordered: List[str] = []
    if PROB_MODEL in checkpoints:
        ordered.append(PROB_MODEL)
    for name in checkpoints:
        if name not in ordered:
            ordered.append(name)

    entries: List[Tuple[str, str]] = []
    for name in ordered:
        label = f"{name} (default)" if name == PROB_MODEL else name
        entries.append((label, name))
    entries.append((LEGACY_LABEL, LEGACY_SPEC))
    return entries


def parse_move_sequence(
    base_board: chess.Board,
    moves_text: str,
) -> Tuple[chess.Board, List[chess.Board], List[chess.Move], List[Dict[str, Any]]]:
    """Play a sequence of SAN or UCI moves starting from ``base_board``.

    Returns ``(final_board, history_boards, history_moves, history_dicts)``
    where history lists are ordered oldest -> newest and represent the moves
    played to reach ``final_board``.
    """
    cleaned = _COMMENT_RE.sub(" ", moves_text or "")
    # Split move numbers glued to SAN like "1.e4" or "12...Nf6"
    cleaned = re.sub(r"(\d+\.+)(?=\S)", r"\1 ", cleaned)
    tokens = [tok.strip() for tok in cleaned.split() if tok.strip()]

    board = base_board.copy()
    history_boards: List[chess.Board] = []
    history_moves: List[chess.Move] = []
    history_dicts: List[Dict[str, Any]] = []

    for tok in tokens:
        if _MOVE_NUMBER_RE.match(tok) or tok in _RESULT_TOKENS:
            continue
        move: Optional[chess.Move] = None
        try:
            move = board.parse_san(tok)
        except ValueError:
            try:
                cand = chess.Move.from_uci(tok)
                if cand in board.legal_moves:
                    move = cand
            except ValueError:
                move = None
        if move is None:
            raise ValueError(f"Illegal or unrecognised move '{tok}' at {board.fen()}")

        history_boards.append(board.copy())
        history_moves.append(move)
        history_dicts.append(move_dict(board, move))
        board.push(move)

    return board, history_boards, history_moves, history_dicts


def build_history_from_fens(
    fens: Sequence[str],
) -> Tuple[chess.Board, List[chess.Board], List[chess.Move], List[Dict[str, Any]]]:
    """Reconstruct a full move-history chain from an ordered list of FENs.

    ``fens`` must be ordered oldest -> newest, ending at the target position.
    Unlike ``position_history_from_fens`` (which caps at 4 moves), this keeps
    every reconstructed move so 8-move history models receive full context.
    """
    cleaned = [line.strip() for line in fens if line and line.strip()]
    if not cleaned:
        raise ValueError("No FEN strings provided.")

    start = chess.Board(cleaned[0])
    history_boards: List[chess.Board] = []
    history_moves: List[chess.Move] = []
    history_dicts: List[Dict[str, Any]] = []

    for idx, nxt_fen in enumerate(cleaned[1:], start=1):
        nxt = chess.Board(nxt_fen)
        found: Optional[chess.Move] = None
        for mv in start.legal_moves:
            b2 = start.copy()
            b2.push(mv)
            if b2.board_fen() == nxt.board_fen():
                found = mv
                break
        if found is None:
            raise ValueError(
                f"Could not find a legal move from FEN #{idx} to FEN #{idx + 1}."
            )
        history_boards.append(start.copy())
        history_moves.append(found)
        history_dicts.append(move_dict(start, found))
        start = nxt

    return start, history_boards, history_moves, history_dicts


def policy_model_metadata(prob_model: PolicyNetProbModel) -> Dict[str, Any]:
    """Inspect a loaded ``PolicyNetProbModel`` for UI metadata display."""
    pm = prob_model.model
    net = pm.net
    body = getattr(net, "body", "cnn")
    if body == "transformer":
        n_planes = int(net.transformer.in_proj.in_channels)
        arch = "Transformer + GAB"
    else:
        n_planes = int(net.stem.in_channels)
        arch = "CNN"

    use_history = bool(getattr(pm, "use_history", False))
    hist_len = int(pm.hist_len) if (use_history and pm.hist_len is not None) else 0
    prev_board_count = int(getattr(pm, "prev_board_count", 0) or 0)
    max_history = max(hist_len, prev_board_count)

    hist_parts: List[str] = []
    if hist_len > 0:
        hist_parts.append(f"{hist_len}-move hist")
    if prev_board_count > 0:
        hist_parts.append(f"{prev_board_count} prev boards")
    hist_desc = " + ".join(hist_parts) if hist_parts else "no history"

    return {
        "arch": arch,
        "body": body,
        "n_planes": n_planes,
        "use_history": use_history,
        "hist_len": hist_len,
        "prev_board_count": prev_board_count,
        "max_history": max_history,
        "summary": f"{arch} · {n_planes} planes · {hist_desc}",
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
    """PySide6 Model Explorer — Human Move Probability Visualiser."""

    def __init__(self, initial_model: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle("Model Explorer — Human Move Probability Visualiser")
        self.resize(1320, 840)
        self.setMinimumSize(980, 680)

        icon_path = REPO_ROOT / "assets" / "icons" / "model_explorer.png"
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.default_fen = DEFAULT_FEN
        self.weight_types = list(WEIGHT_TYPES)
        self.moods = list(MOODS)
        self.available_models = discover_explorer_models()

        # Model caches & active state
        self._policy_cache: Dict[str, PolicyNetProbModel] = {}
        self._scorer_cache: Dict[str, MoveScorer] = {}
        self.active_policy_model: Optional[PolicyNetProbModel] = None
        self.active_policy_meta: Optional[Dict[str, Any]] = None
        self.move_scorer: Optional[MoveScorer] = None
        self.auto_selected_model: Optional[str] = None
        self.alter_nn_model: Optional[AlterMoveProbNN] = None
        self._mate_threat_engine: Any = None

        # Position & multi-ply history state (oldest -> newest before current_board)
        self.current_board: Optional[chess.Board] = None
        self.history_boards: List[chess.Board] = []
        self.history_moves: List[chess.Move] = []
        self.history_dicts: List[Dict[str, Any]] = []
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

        # Past-game log state
        self._logs_dir: Optional[Path] = None
        self._past_games_all: List[LogGameSummary] = []
        self._past_games_filtered: List[LogGameSummary] = []
        self.current_log_game: Optional[ReconstructedGame] = None
        self.current_log_step_idx: int = 0
        self.active_logged_bot_move: str = ""
        self._active_nav_source: str = "pgn"  # "pgn" | "log"

        self._build_ui()
        self._setup_shortcuts()

        if initial_model:
            self.select_model_spec(initial_model)

        self._sync_model_mode_ui()
        self.load_model()
        self.refresh_past_games_sources()
        self.update_board(self.default_fen, preserve_history=False)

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

        # Main horizontal splitter: Left (Controls + Board) | Right (Moves + History/PGN/Log)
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
        self.main_splitter.setSizes([710, 580])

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
        lbl_sub = QLabel("Human Move Probability Visualiser")
        lbl_sub.setObjectName("AppSubtitle")
        title_col.addWidget(lbl_title)
        title_col.addWidget(lbl_sub)
        lay.addLayout(title_col)

        lay.addStretch(1)

        self.btn_copy_context = QPushButton("Copy Context")
        self.btn_copy_context.setObjectName("SmallButton")
        self.btn_copy_context.setToolTip(
            "Copy current position, history, model settings, predictions, and repro command as JSON (Ctrl+Shift+C)"
        )
        self.btn_copy_context.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_context.clicked.connect(self.copy_scenario_context)
        lay.addWidget(self.btn_copy_context)

        self._copy_feedback_timer = QTimer(self)
        self._copy_feedback_timer.setSingleShot(True)
        self._copy_feedback_timer.timeout.connect(
            lambda: self.btn_copy_context.setText("Copy Context")
        )

        self.history_pill = QLabel("History: 0 moves")
        self.history_pill.setObjectName("StatusPill")
        set_pill_state(self.history_pill, "History: 0 moves", "muted")
        lay.addWidget(self.history_pill)

        self.phase_pill = QLabel("Phase: —")
        self.phase_pill.setObjectName("StatusPill")
        set_pill_state(self.phase_pill, "Phase: —", "muted")
        lay.addWidget(self.phase_pill)

        self.model_pill = QLabel("Model: —")
        self.model_pill.setObjectName("StatusPill")
        set_pill_state(self.model_pill, "Model: —", "accent")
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
        self.btn_reset_fen.setToolTip("Reset to starting chess position and clear history")
        self.btn_reset_fen.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_fen.clicked.connect(self.on_reset_fen)
        fen_row.addWidget(self.btn_reset_fen)

        controls_card.body.addLayout(fen_row)

        # Row 2: Model selector + Model Info + Use History toggle
        model_row = QHBoxLayout()
        model_row.setSpacing(10)

        model_row.addWidget(_field_label("Model"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(220)
        for label, spec in self.available_models:
            self.model_combo.addItem(label, userData=spec)
        self.model_combo.currentIndexChanged.connect(self.on_model_changed)
        model_row.addWidget(self.model_combo)

        self.model_info_label = QLabel("")
        self.model_info_label.setObjectName("MutedLabel")
        model_row.addWidget(self.model_info_label, 1)

        self.use_history_check = QCheckBox("Use History")
        self.use_history_check.setChecked(True)
        self.use_history_check.setToolTip(
            "Feed preceding move/board history into history-aware models (uncheck to compare cold-position output)"
        )
        self.use_history_check.stateChanged.connect(self.on_use_history_changed)
        model_row.addWidget(self.use_history_check)

        controls_card.body.addLayout(model_row)

        # Row 3: Legacy-only controls (hidden for policy-net checkpoints)
        self.legacy_controls_widget = QWidget()
        legacy_row = QHBoxLayout(self.legacy_controls_widget)
        legacy_row.setContentsMargins(0, 2, 0, 0)
        legacy_row.setSpacing(10)

        legacy_row.addWidget(_field_label("Phase Weights"))
        self.weight_combo = QComboBox()
        self.weight_combo.addItems(self.weight_types)
        self.weight_combo.setCurrentText("automatic")
        self.weight_combo.setMinimumWidth(145)
        self.weight_combo.currentTextChanged.connect(self.on_weight_changed)
        legacy_row.addWidget(self.weight_combo)

        self.auto_model_label = QLabel("")
        self.auto_model_label.setObjectName("MutedLabel")
        self.auto_model_label.setVisible(False)
        legacy_row.addWidget(self.auto_model_label)

        legacy_row.addSpacing(8)

        self.alter_check = QCheckBox("Alter Move Probabilities")
        self.alter_check.stateChanged.connect(self.on_alter_changed)
        legacy_row.addWidget(self.alter_check)

        legacy_row.addWidget(_field_label("Mood"))
        self.mood_combo = QComboBox()
        self.mood_combo.addItems(self.moods)
        self.mood_combo.setCurrentText("NN")
        self.mood_combo.setMinimumWidth(110)
        self.mood_combo.currentTextChanged.connect(self.on_mood_changed)
        legacy_row.addWidget(self.mood_combo)

        legacy_row.addStretch(1)
        controls_card.body.addWidget(self.legacy_controls_widget)

        lay.addWidget(controls_card)

        # Chess Board Card
        arrow_controls = QWidget()
        arrow_lay = QHBoxLayout(arrow_controls)
        arrow_lay.setContentsMargins(0, 0, 0, 0)
        arrow_lay.setSpacing(8)

        self.btn_board_back = QPushButton("← Step Back")
        self.btn_board_back.setObjectName("SmallButton")
        self.btn_board_back.setToolTip("Undo the last move in the history chain")
        self.btn_board_back.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_board_back.setEnabled(False)
        self.btn_board_back.clicked.connect(self.step_back_history)
        arrow_lay.addWidget(self.btn_board_back)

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
            subtitle="Click a row to highlight · Double-click to play move & extend history",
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
        self.moves_table.cellDoubleClicked.connect(self.on_move_double_clicked)

        moves_card.body.addWidget(self.moves_table, 1)
        self.right_splitter.addWidget(moves_card)

        # Bottom: Tabbed Position History, PGN & Model/Alteration Log
        bottom_card = QFrame()
        bottom_card.setObjectName("Card")
        bottom_lay = QVBoxLayout(bottom_card)
        bottom_lay.setContentsMargins(12, 8, 12, 12)
        bottom_lay.setSpacing(6)

        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(self._build_history_tab(), "History (0)")
        self.right_tabs.addTab(self._build_past_games_tab(), "Past Games")
        self.right_tabs.addTab(self._build_pgn_tab(), "PGN && Game Moves")
        self.right_tabs.addTab(self._build_log_tab(), "Model Info && Log")

        bottom_lay.addWidget(self.right_tabs, 1)
        self.right_splitter.addWidget(bottom_card)

        self.right_splitter.setStretchFactor(0, 11)
        self.right_splitter.setStretchFactor(1, 10)
        self.right_splitter.setSizes([360, 340])

        lay.addWidget(self.right_splitter, 1)
        return pane

    def _build_history_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(8)

        # Play SAN/UCI move sequence row
        move_row = QHBoxLayout()
        move_row.setSpacing(6)
        move_row.addWidget(_field_label("Moves"))

        self.moves_input = QLineEdit()
        self.moves_input.setPlaceholderText("Play SAN/UCI moves: e.g. e4 e5 Nf3 Nc6 Bb5")
        self.moves_input.returnPressed.connect(self.on_play_moves_from_current)
        move_row.addWidget(self.moves_input, 1)

        self.btn_play_moves = QPushButton("Play")
        self.btn_play_moves.setObjectName("SmallButton")
        self.btn_play_moves.setToolTip("Play move(s) from the current position, appending to history")
        self.btn_play_moves.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_play_moves.clicked.connect(self.on_play_moves_from_current)
        move_row.addWidget(self.btn_play_moves)

        self.btn_play_from_start = QPushButton("From Start")
        self.btn_play_from_start.setObjectName("SmallButton")
        self.btn_play_from_start.setToolTip("Play move sequence from the starting chess position")
        self.btn_play_from_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_play_from_start.clicked.connect(self.on_play_moves_from_start)
        move_row.addWidget(self.btn_play_from_start)

        lay.addLayout(move_row)

        # Active history chain controls + table
        chain_hdr = QHBoxLayout()
        chain_hdr.setSpacing(6)
        self.history_summary_label = QLabel("No history positions (cold position)")
        self.history_summary_label.setObjectName("MutedLabel")
        chain_hdr.addWidget(self.history_summary_label, 1)

        self.btn_step_back = QPushButton("Step Back")
        self.btn_step_back.setObjectName("SmallButton")
        self.btn_step_back.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_step_back.setEnabled(False)
        self.btn_step_back.clicked.connect(self.step_back_history)
        chain_hdr.addWidget(self.btn_step_back)

        self.btn_clear_history = QPushButton("Clear History")
        self.btn_clear_history.setObjectName("SmallButton")
        self.btn_clear_history.setToolTip("Keep current board but drop preceding history")
        self.btn_clear_history.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear_history.setEnabled(False)
        self.btn_clear_history.clicked.connect(self.clear_history)
        chain_hdr.addWidget(self.btn_clear_history)

        lay.addLayout(chain_hdr)

        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(["Ply", "Move", "Used", "Position Before Move (FEN)"])
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setShowGrid(False)

        h_hdr = self.history_table.horizontalHeader()
        h_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        h_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        h_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        h_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.history_table.setColumnWidth(0, 42)
        self.history_table.setColumnWidth(1, 72)
        self.history_table.setColumnWidth(2, 48)
        self.history_table.cellDoubleClicked.connect(self.on_history_row_double_clicked)

        lay.addWidget(self.history_table, 2)

        # Multi-FEN input area (oldest -> newest)
        fen_seq_hdr = QHBoxLayout()
        fen_seq_hdr.setSpacing(6)
        fen_seq_hdr.addWidget(_field_label("FEN Sequence (oldest → newest, one per line)"))
        fen_seq_hdr.addStretch(1)

        self.btn_fill_fens = QPushButton("Populate Current")
        self.btn_fill_fens.setObjectName("SmallButton")
        self.btn_fill_fens.setToolTip("Fill the box with the current history + board FENs")
        self.btn_fill_fens.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_fill_fens.clicked.connect(self.populate_fen_sequence_box)
        fen_seq_hdr.addWidget(self.btn_fill_fens)

        self.btn_apply_fens = QPushButton("Load FENs")
        self.btn_apply_fens.setObjectName("AccentButton")
        self.btn_apply_fens.setToolTip("Reconstruct multi-move history from consecutive FENs")
        self.btn_apply_fens.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_apply_fens.clicked.connect(self.on_apply_fen_sequence)
        fen_seq_hdr.addWidget(self.btn_apply_fens)

        lay.addLayout(fen_seq_hdr)

        self.fen_sequence_edit = QPlainTextEdit()
        self.fen_sequence_edit.setObjectName("ConsoleView")
        self.fen_sequence_edit.setMaximumHeight(92)
        self.fen_sequence_edit.setPlaceholderText(
            "Paste consecutive FENs (oldest first, target position last) to feed multi-position history..."
        )
        lay.addWidget(self.fen_sequence_edit, 1)

        return tab

    def _build_past_games_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(8)

        # Row 1: Source (All History / Session) + Refresh + Filter
        src_row = QHBoxLayout()
        src_row.setSpacing(6)
        src_row.addWidget(_field_label("Source"))

        self.log_source_combo = QComboBox()
        self.log_source_combo.setMinimumWidth(165)
        self.log_source_combo.currentIndexChanged.connect(self.on_log_source_changed)
        src_row.addWidget(self.log_source_combo, 1)

        self.log_filter_input = QLineEdit()
        self.log_filter_input.setPlaceholderText("Filter (win, black, lichess...)")
        self.log_filter_input.setMaximumWidth(175)
        self.log_filter_input.textChanged.connect(self._apply_past_games_filter)
        src_row.addWidget(self.log_filter_input)

        self.btn_refresh_logs = QPushButton("Refresh")
        self.btn_refresh_logs.setObjectName("SmallButton")
        self.btn_refresh_logs.setToolTip("Rescan logs/game_history.jsonl and logs/sessions/")
        self.btn_refresh_logs.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_logs.clicked.connect(self.refresh_past_games_sources)
        src_row.addWidget(self.btn_refresh_logs)

        lay.addLayout(src_row)

        # Row 2: Past Game selector + Load button
        game_row = QHBoxLayout()
        game_row.setSpacing(6)
        game_row.addWidget(_field_label("Game"))

        self.log_game_combo = QComboBox()
        self.log_game_combo.setPlaceholderText("No past games found")
        game_row.addWidget(self.log_game_combo, 1)

        self.btn_load_log_game = QPushButton("Load Game")
        self.btn_load_log_game.setObjectName("AccentButton")
        self.btn_load_log_game.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_load_log_game.clicked.connect(self.on_load_selected_log_game)
        game_row.addWidget(self.btn_load_log_game)

        lay.addLayout(game_row)

        # Row 3: Navigation bar + Bot-move jump + Copy Sequence
        nav_row = QHBoxLayout()
        nav_row.setSpacing(4)

        self.btn_log_first = QPushButton("|<")
        self.btn_log_first.setObjectName("SmallButton")
        self.btn_log_first.setFixedWidth(34)
        self.btn_log_first.setToolTip("First position in game")
        self.btn_log_first.clicked.connect(lambda: self.navigate_log_game("first"))

        self.btn_log_prev = QPushButton("<")
        self.btn_log_prev.setObjectName("SmallButton")
        self.btn_log_prev.setFixedWidth(34)
        self.btn_log_prev.setToolTip("Previous position (Left Arrow)")
        self.btn_log_prev.clicked.connect(lambda: self.navigate_log_game("prev"))

        self.btn_log_next = QPushButton(">")
        self.btn_log_next.setObjectName("SmallButton")
        self.btn_log_next.setFixedWidth(34)
        self.btn_log_next.setToolTip("Next position (Right Arrow)")
        self.btn_log_next.clicked.connect(lambda: self.navigate_log_game("next"))

        self.btn_log_last = QPushButton(">|")
        self.btn_log_last.setObjectName("SmallButton")
        self.btn_log_last.setFixedWidth(34)
        self.btn_log_last.setToolTip("Last position in game")
        self.btn_log_last.clicked.connect(lambda: self.navigate_log_game("last"))

        self.btn_log_prev_bot = QPushButton("Bot <")
        self.btn_log_prev_bot.setObjectName("SmallButton")
        self.btn_log_prev_bot.setToolTip("Previous position where the bot moved")
        self.btn_log_prev_bot.clicked.connect(lambda: self.navigate_log_game("prev_bot"))

        self.btn_log_next_bot = QPushButton("Bot >")
        self.btn_log_next_bot.setObjectName("SmallButton")
        self.btn_log_next_bot.setToolTip("Next position where the bot moved")
        self.btn_log_next_bot.clicked.connect(lambda: self.navigate_log_game("next_bot"))

        for btn in (
            self.btn_log_first,
            self.btn_log_prev,
            self.btn_log_next,
            self.btn_log_last,
            self.btn_log_prev_bot,
            self.btn_log_next_bot,
        ):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            nav_row.addWidget(btn)

        self.log_pos_counter_label = QLabel("Pos: 0 / 0")
        self.log_pos_counter_label.setObjectName("FieldLabel")
        nav_row.addSpacing(4)
        nav_row.addWidget(self.log_pos_counter_label)
        nav_row.addStretch(1)

        self.btn_copy_log_seq = QPushButton("To FEN Seq")
        self.btn_copy_log_seq.setObjectName("SmallButton")
        self.btn_copy_log_seq.setToolTip(
            "Copy the current contiguous FEN sequence into the History tab's FEN Sequence editor"
        )
        self.btn_copy_log_seq.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_log_seq.clicked.connect(self.copy_log_sequence_to_history_tab)
        nav_row.addWidget(self.btn_copy_log_seq)

        lay.addLayout(nav_row)

        # Positions table
        self.log_positions_table = QTableWidget(0, 4)
        self.log_positions_table.setHorizontalHeaderLabels(["Ply", "Move", "Bot Played", "FEN"])
        self.log_positions_table.setAlternatingRowColors(True)
        self.log_positions_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.log_positions_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.log_positions_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.log_positions_table.verticalHeader().setVisible(False)
        self.log_positions_table.setShowGrid(False)

        lhdr = self.log_positions_table.horizontalHeader()
        lhdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        lhdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        lhdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        lhdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.log_positions_table.setColumnWidth(0, 42)
        self.log_positions_table.setColumnWidth(1, 68)
        self.log_positions_table.setColumnWidth(2, 82)
        self.log_positions_table.cellClicked.connect(self.on_log_position_clicked)

        lay.addWidget(self.log_positions_table, 1)
        self._update_log_nav_buttons()
        return tab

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
            "Model details, history context fed to the model, or legacy alteration log."
        )
        lay.addWidget(self.log_view, 1)
        return tab

    def _setup_shortcuts(self) -> None:
        self._sc_prev = QShortcut(QKeySequence(Qt.Key.Key_Left), self)
        self._sc_prev.activated.connect(self._on_shortcut_prev)

        self._sc_next = QShortcut(QKeySequence(Qt.Key.Key_Right), self)
        self._sc_next.activated.connect(self._on_shortcut_next)

        self._sc_copy_ctx = QShortcut(QKeySequence("Ctrl+Shift+C"), self)
        self._sc_copy_ctx.activated.connect(self.copy_scenario_context)

    def _on_shortcut_prev(self) -> None:
        if isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit)):
            return
        if self._active_nav_source == "log" and self.current_log_game is not None:
            self.navigate_log_game("prev")
        elif self.game_nodes:
            self.safe_navigate("prev")
        elif self.history_boards:
            self.step_back_history()

    def _on_shortcut_next(self) -> None:
        if isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit)):
            return
        if self._active_nav_source == "log" and self.current_log_game is not None:
            self.navigate_log_game("next")
        else:
            self.safe_navigate("next")

    def _set_status(self, message: str) -> None:
        self.statusBar().showMessage(message)

    # ------------------------------------------------------------------
    # Model Selection & Loading
    # ------------------------------------------------------------------

    def current_model_spec(self) -> str:
        spec = self.model_combo.currentData()
        return str(spec) if spec is not None else LEGACY_SPEC

    def is_legacy_mode(self) -> bool:
        return self.current_model_spec() == LEGACY_SPEC

    def select_model_spec(self, spec: str) -> bool:
        """Select a model by spec (checkpoint name, path, or 'legacy')."""
        target = LEGACY_SPEC if spec in ("legacy", "baseline") else spec
        for idx in range(self.model_combo.count()):
            if self.model_combo.itemData(idx) == target:
                self.model_combo.setCurrentIndex(idx)
                return True
        # Allow selecting an arbitrary .pt path not in models/model_weights/
        resolved = resolve_weights(target)
        if resolved and os.path.isfile(resolved):
            label = os.path.basename(resolved)
            self.model_combo.insertItem(0, label, userData=resolved)
            self.model_combo.setCurrentIndex(0)
            return True
        return False

    def _sync_model_mode_ui(self) -> None:
        legacy = self.is_legacy_mode()
        self.legacy_controls_widget.setVisible(legacy)
        if legacy:
            self.model_info_label.setText("Per-phase MoveScorer + optional AlterMoveProbNN")
            self.use_history_check.setVisible(True)
        else:
            if self.active_policy_meta is not None:
                self.model_info_label.setText(self.active_policy_meta["summary"])
                self.use_history_check.setVisible(self.active_policy_meta["max_history"] > 0)
            else:
                self.model_info_label.setText("")
                self.use_history_check.setVisible(True)

    def load_model(self) -> None:
        """Load the active probability model (policy-net checkpoint or legacy)."""
        spec = self.current_model_spec()
        self.auto_selected_model = None

        if spec != LEGACY_SPEC:
            if spec in self._policy_cache:
                self.active_policy_model = self._policy_cache[spec]
            else:
                resolved = resolve_weights(spec)
                self.active_policy_model = PolicyNetProbModel(resolved, device="cpu")
                self._policy_cache[spec] = self.active_policy_model
            self.active_policy_meta = policy_model_metadata(self.active_policy_model)
            self._sync_model_mode_ui()
            short_name = os.path.basename(spec)
            set_pill_state(self.model_pill, f"Model: {short_name}", "accent")
            self._set_status(
                f"Loaded {short_name} ({self.active_policy_meta['summary']})"
            )
            self._refresh_history_ui()
            return

        # Legacy MoveScorer path
        self.active_policy_model = None
        self.active_policy_meta = None
        self._sync_model_mode_ui()

        weight_type = self.weight_combo.currentText()
        if weight_type == "automatic":
            if self.current_board is not None:
                self.auto_selected_model = self.get_game_phase_model(self.current_board)
                weight_type = self.auto_selected_model
            else:
                weight_type = "midgame"
                self.auto_selected_model = weight_type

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
            set_pill_state(self.model_pill, f"Legacy → {self.auto_selected_model}", "amber")
            self._set_status(f"Legacy automatic mode — using {self.auto_selected_model} weights")
        else:
            self.auto_model_label.setText("")
            self.auto_model_label.setVisible(False)
            set_pill_state(self.model_pill, f"Legacy: {weight_type}", "amber")
            self._set_status(f"Loaded legacy {weight_type} weights")
        self._refresh_history_ui()

    def load_alter_nn_model(self) -> None:
        """Load the legacy AlterMoveProbNN model with its trained weights."""
        if self.alter_nn_model is not None:
            return
        try:
            import torch

            self.alter_nn_model = AlterMoveProbNN()
            candidates = [
                REPO_ROOT / ALTER_MOVE_PROB_WEIGHTS_PTH,
                REPO_ROOT / "development" / "alter_move_prob_train" / "data" / "alter_move_prob_nn_best.pth",
            ]
            loaded_from = None
            for weights_path in candidates:
                if weights_path.is_file():
                    self.alter_nn_model.load_state_dict(
                        torch.load(str(weights_path), map_location=torch.device("cpu"), weights_only=True)
                    )
                    loaded_from = weights_path
                    break

            if loaded_from is not None:
                self.alter_nn_model.eval()
                self.alter_nn_model.load_params_dict()
            else:
                self.alter_nn_model.eval()
        except Exception as e:
            print(f"Error loading AlterMoveProbNN model: {e}")
            traceback.print_exc()
            self.alter_nn_model = None

    def get_game_phase_model(self, board: chess.Board) -> str:
        """Select legacy phase model, overriding with defensive_tactics under mate threat."""
        game_phase = phase_of_game(board)
        try:
            if self._mate_threat_engine is None:
                import chess.engine

                from common.constants import PATH_TO_STOCKFISH

                self._mate_threat_engine = chess.engine.SimpleEngine.popen_uci(PATH_TO_STOCKFISH)
            if is_under_mate_threat(board, board.turn, engine=self._mate_threat_engine):
                return "defensive_tactics"
        except Exception:
            pass
        return game_phase

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._mate_threat_engine is not None:
            try:
                self._mate_threat_engine.quit()
            except Exception:
                pass
            self._mate_threat_engine = None
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # History Management
    # ------------------------------------------------------------------

    def _active_history_window(self) -> int:
        """Number of preceding moves consumed by the currently selected model."""
        if self.is_legacy_mode():
            return 2 if self.alter_check.isChecked() else 0
        if self.active_policy_meta is None:
            return 0
        return int(self.active_policy_meta["max_history"])

    def _effective_history(
        self,
    ) -> Tuple[Optional[chess.Board], Optional[chess.Board], List[Dict[str, Any]]]:
        """Return ``(prev_board, prev_prev_board, hist_dicts)`` for inference."""
        if not self.use_history_check.isChecked() or not self.history_boards:
            return None, None, []
        prev_board = self.history_boards[-1] if len(self.history_boards) >= 1 else None
        prev_prev_board = self.history_boards[-2] if len(self.history_boards) >= 2 else None
        return prev_board, prev_prev_board, list(self.history_dicts)

    def _set_history_chain(
        self,
        history_boards: List[chess.Board],
        history_moves: List[chess.Move],
        history_dicts: List[Dict[str, Any]],
    ) -> None:
        self.history_boards = history_boards
        self.history_moves = history_moves
        self.history_dicts = history_dicts
        self._refresh_history_ui()

    def _refresh_history_ui(self) -> None:
        n_hist = len(self.history_moves)
        window = self._active_history_window()
        use_hist = self.use_history_check.isChecked()

        # Tab label + buttons
        self.right_tabs.setTabText(0, f"History ({n_hist})")
        has_hist = n_hist > 0
        self.btn_step_back.setEnabled(has_hist)
        self.btn_clear_history.setEnabled(has_hist)
        self.btn_board_back.setEnabled(has_hist)

        # Header pill & summary label
        if window == 0:
            set_pill_state(self.history_pill, "History: N/A", "muted")
            self.history_summary_label.setText(
                f"{n_hist} move(s) in chain (current model does not use history)"
                if n_hist
                else "No history positions (current model does not use history)"
            )
        elif not use_hist:
            set_pill_state(self.history_pill, f"History: off ({n_hist} stored)", "muted")
            self.history_summary_label.setText(
                f"History disabled — model sees cold position ({n_hist} move(s) stored)"
            )
        else:
            used = min(n_hist, window)
            if used == 0:
                set_pill_state(self.history_pill, f"History: 0/{window} (cold)", "amber")
                self.history_summary_label.setText(
                    f"Cold position (0 / {window} moves fed to model)"
                )
            else:
                tone = "green" if used >= window else "accent"
                set_pill_state(self.history_pill, f"History: {used}/{window} moves", tone)
                self.history_summary_label.setText(
                    f"Feeding last {used} of {n_hist} move(s) (model window: {window})"
                )

        # Populate history table (oldest -> newest)
        self.history_table.blockSignals(True)
        self.history_table.setRowCount(n_hist)
        first_used_idx = max(0, n_hist - window) if (use_hist and window > 0) else n_hist
        for idx, (b_before, mv) in enumerate(zip(self.history_boards, self.history_moves)):
            try:
                san = b_before.san(mv)
            except Exception:
                san = mv.uci()

            in_window = idx >= first_used_idx
            ply_item = QTableWidgetItem(str(idx + 1))
            ply_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            ply_item.setForeground(QColor(COLORS["muted"]))

            move_item = QTableWidgetItem(san)
            if in_window:
                font = move_item.font()
                font.setBold(True)
                move_item.setFont(font)

            used_item = QTableWidgetItem("Yes" if in_window else "—")
            used_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            used_item.setForeground(
                QColor(COLORS["green"] if in_window else COLORS["muted"])
            )

            fen_item = QTableWidgetItem(b_before.fen())
            fen_item.setForeground(QColor(COLORS["muted"]))

            self.history_table.setItem(idx, 0, ply_item)
            self.history_table.setItem(idx, 1, move_item)
            self.history_table.setItem(idx, 2, used_item)
            self.history_table.setItem(idx, 3, fen_item)

        if n_hist > 0:
            self.history_table.scrollToBottom()
        self.history_table.blockSignals(False)

    def play_move_san_or_uci(self, move_text: str) -> None:
        """Play a single move on the current board, extending the history chain."""
        if self.current_board is None:
            return
        final_board, h_boards, h_moves, h_dicts = parse_move_sequence(
            self.current_board, move_text
        )
        if not h_moves:
            return
        self.active_logged_bot_move = ""
        self._set_history_chain(
            self.history_boards + h_boards,
            self.history_moves + h_moves,
            self.history_dicts + h_dicts,
        )
        self.update_board(final_board.fen(), preserve_history=True)

    def step_back_history(self) -> None:
        """Step back one move in the history chain."""
        if not self.history_boards:
            return
        prev_board = self.history_boards[-1]
        self._set_history_chain(
            self.history_boards[:-1],
            self.history_moves[:-1],
            self.history_dicts[:-1],
        )
        self.update_board(prev_board.fen(), preserve_history=True)
        self._set_status(f"Stepped back — {len(self.history_moves)} move(s) in history")

    def clear_history(self) -> None:
        """Clear preceding history while keeping the current board position."""
        self.active_logged_bot_move = ""
        self._set_history_chain([], [], [])
        if self.current_board is not None:
            self.analyse_position(self.current_board)
        self._set_status("Cleared history (evaluating as cold position)")

    def populate_fen_sequence_box(self) -> None:
        fens = [b.fen() for b in self.history_boards]
        if self.current_board is not None:
            fens.append(self.current_board.fen())
        self.fen_sequence_edit.setPlainText("\n".join(fens))

    # ------------------------------------------------------------------
    # Board Rendering & Position Analysis
    # ------------------------------------------------------------------

    def _render_svg_to_view(
        self, board: chess.Board, arrows: Optional[List[chess.svg.Arrow]] = None
    ) -> None:
        lastmove = self.history_moves[-1] if self.history_moves else None
        svg_data = chess.svg.board(
            board=board,
            size=640,
            arrows=arrows or [],
            lastmove=lastmove,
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
        """Fallback arrow builder compatible with matplotlib 3.9+."""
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

    def update_board(self, fen: str, preserve_history: bool = False) -> None:
        try:
            board = chess.Board(fen.strip())
            if not preserve_history:
                self._set_history_chain([], [], [])
            self.current_board = board
            self.selected_highlight_san = None
            self.btn_clear_highlight.setVisible(False)

            if self.fen_input.text().strip() != board.fen():
                self.fen_input.setText(board.fen())

            self._update_position_info(board)
            self._refresh_history_ui()
            self.render_board()
            self._set_status(f"Position loaded: {board.fen()}")

            if self.is_legacy_mode() and self.weight_combo.currentText() == "automatic":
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

            if not any(board.legal_moves):
                set_pill_state(self.top_move_badge, "No legal moves", "muted")
                self.update_log_display("No legal moves in this position.")
                self.render_board()
                return

            if not self.is_legacy_mode():
                move_probs = self._analyse_policy_model(board)
            else:
                move_probs = self._analyse_legacy_model(board)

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

            if self.active_logged_bot_move:
                bm = self.active_logged_bot_move
                rank = next(
                    (i + 1 for i, (san, _) in enumerate(sorted_moves) if san == bm),
                    None,
                )
                prob = move_probs.get(bm)
                if rank is not None and prob is not None:
                    note = f"Logged bot move: {bm} — current model: {prob * 100:.2f}% (rank #{rank})"
                else:
                    note = f"Logged bot move: {bm}"
                self.alter_log = (self.alter_log + "\n\n" + note).strip()
                self.update_log_display(self.alter_log)
                self._set_status(note)

            self.render_board()
        except Exception as e:
            self._set_status(f"Analysis error: {e}")
            print(f"Analysis error: {e}")
            traceback.print_exc()
        finally:
            self.is_analyzing = False

    def _analyse_policy_model(self, board: chess.Board) -> Dict[str, float]:
        if self.active_policy_model is None:
            self.load_model()
        assert self.active_policy_model is not None

        prev_board, prev_prev_board, hist = self._effective_history()
        ctx = MoveContext(
            board=board,
            prev_board=prev_board,
            prev_prev_board=prev_prev_board,
            hist=hist,
        )
        uci_probs = self.active_policy_model.predict_moves(ctx)

        move_probs: Dict[str, float] = {}
        for move_uci, prob in uci_probs.items():
            try:
                move = chess.Move.from_uci(move_uci)
                if move in board.legal_moves:
                    move_probs[board.san(move)] = float(prob)
            except ValueError:
                continue

        meta = self.active_policy_meta or policy_model_metadata(self.active_policy_model)
        window = meta["max_history"]
        lines = [
            f"Model: {self.active_policy_model.describe()}",
            f"Architecture: {meta['arch']} ({meta['n_planes']} input planes)",
            f"History support: hist_len={meta['hist_len']}, prev_board_count={meta['prev_board_count']}",
            "Pipeline: single forward pass (no phase split, no alteration stage)",
            "",
        ]
        if window == 0:
            lines.append("History fed: N/A (history-less checkpoint)")
        elif not self.use_history_check.isChecked():
            lines.append("History fed: disabled by user (zero history planes)")
        elif not hist:
            lines.append("History fed: none (cold position — zero history planes)")
        else:
            used_pairs = list(zip(self.history_boards, self.history_moves))[-window:]
            san_list = [b.san(m) for b, m in used_pairs]
            lines.append(f"History fed ({len(san_list)}/{window} moves, oldest → newest):")
            lines.append("  " + " ".join(san_list))
        self.alter_log = "\n".join(lines)
        self.update_log_display(self.alter_log)
        return move_probs

    def _analyse_legacy_model(self, board: chess.Board) -> Dict[str, float]:
        if self.weight_combo.currentText() == "automatic" or self.move_scorer is None:
            self.load_model()
        assert self.move_scorer is not None

        original_board = board.copy()
        mirrored = False
        if board.turn == chess.BLACK:
            move_scorer_board = board.mirror()
            mirrored = True
        else:
            move_scorer_board = board.copy()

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
                    continue

            prev_board, prev_prev_board, _ = self._effective_history()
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
        else:
            active_weight = self.auto_selected_model or self.weight_combo.currentText()
            self.alter_log = (
                f"Legacy MoveScorer ({active_weight})\n"
                "Alter Move Probabilities is disabled (raw phase scorer output)."
            )
            self.update_log_display(self.alter_log)

        return move_probs

    def update_log_display(self, log_text: str) -> None:
        self.log_view.setPlainText(log_text or "")

    # ------------------------------------------------------------------
    # Control Callbacks
    # ------------------------------------------------------------------

    def on_submit_fen(self) -> None:
        self.active_logged_bot_move = ""
        self.update_board(self.fen_input.text(), preserve_history=False)

    def on_reset_fen(self) -> None:
        self.active_logged_bot_move = ""
        self.fen_input.setText(self.default_fen)
        self.update_board(self.default_fen, preserve_history=False)

    def on_model_changed(self, _index: int) -> None:
        if self._updating_controls:
            return
        try:
            self.load_model()
            if self.current_board is not None:
                self.analyse_position(self.current_board)
        except Exception as e:
            self._set_status(f"Error loading model: {e}")
            print(f"Error loading model: {e}")
            traceback.print_exc()

    def on_use_history_changed(self, _state: int) -> None:
        if self._updating_controls:
            return
        self._refresh_history_ui()
        if self.current_board is not None:
            self.analyse_position(self.current_board)

    def on_weight_changed(self, _text: str) -> None:
        if self._updating_controls or not self.is_legacy_mode():
            return
        try:
            self.load_model()
            if self.current_board is not None:
                self.analyse_position(self.current_board)
        except Exception as e:
            self._set_status(f"Error loading weights: {e}")
            print(f"Error loading weights: {e}")

    def on_mood_changed(self, text: str) -> None:
        if self._updating_controls or not self.is_legacy_mode():
            return
        if text == "NN" and self.alter_nn_model is None:
            self.load_alter_nn_model()
        if self.alter_check.isChecked() and self.current_board is not None:
            self.analyse_position(self.current_board)

    def on_alter_changed(self, _state: int) -> None:
        if self._updating_controls or not self.is_legacy_mode():
            return
        self._refresh_history_ui()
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
        self._set_status(f"Selected move: {move_san} (double-click to play)")

    def on_move_double_clicked(self, row: int, _col: int) -> None:
        move_item = self.moves_table.item(row, 1)
        if move_item is None or self.current_board is None:
            return
        move_san = move_item.text().strip()
        if not move_san:
            return
        try:
            self.play_move_san_or_uci(move_san)
            self._set_status(f"Played {move_san} — history now {len(self.history_moves)} move(s)")
        except ValueError as e:
            self._set_status(str(e))

    def on_play_moves_from_current(self) -> None:
        text = self.moves_input.text().strip()
        if not text or self.current_board is None:
            return
        try:
            self.play_move_san_or_uci(text)
            self.moves_input.clear()
            self._set_status(f"Played moves — history now {len(self.history_moves)} move(s)")
        except ValueError as e:
            self._set_status(str(e))

    def on_play_moves_from_start(self) -> None:
        text = self.moves_input.text().strip()
        if not text:
            return
        try:
            final_board, h_boards, h_moves, h_dicts = parse_move_sequence(
                chess.Board(self.default_fen), text
            )
            self._set_history_chain(h_boards, h_moves, h_dicts)
            self.update_board(final_board.fen(), preserve_history=True)
            self.moves_input.clear()
            self._set_status(f"Loaded {len(h_moves)} move(s) from starting position")
        except ValueError as e:
            self._set_status(str(e))

    def on_history_row_double_clicked(self, row: int, _col: int) -> None:
        if row < 0 or row >= len(self.history_boards):
            return
        target_board = self.history_boards[row]
        self._set_history_chain(
            self.history_boards[:row],
            self.history_moves[:row],
            self.history_dicts[:row],
        )
        self.update_board(target_board.fen(), preserve_history=True)
        self._set_status(f"Jumped to ply {row} ({len(self.history_moves)} move(s) in history)")

    def on_apply_fen_sequence(self) -> None:
        raw = self.fen_sequence_edit.toPlainText()
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if not lines:
            self._set_status("Paste one or more FENs (oldest -> newest) first.")
            return
        try:
            final_board, h_boards, h_moves, h_dicts = build_history_from_fens(lines)
            self.active_logged_bot_move = ""
            self._set_history_chain(h_boards, h_moves, h_dicts)
            self.update_board(final_board.fen(), preserve_history=True)
            self._set_status(
                f"Loaded FEN sequence: {len(h_moves)} history move(s) -> current position"
            )
        except ValueError as e:
            self._set_status(f"FEN sequence error: {e}")

    # ------------------------------------------------------------------
    # Past Games (History / Session Logs)
    # ------------------------------------------------------------------

    def refresh_past_games_sources(self, logs_dir: Optional[Path] = None) -> None:
        """Populate the Past Games source selector from local history and session logs."""
        if logs_dir is not None:
            self._logs_dir = Path(logs_dir)
        prev_data = self.log_source_combo.currentData()

        self.log_source_combo.blockSignals(True)
        self.log_source_combo.clear()
        self.log_source_combo.addItem("All Game History (game_history.jsonl)", userData=None)
        for sess_dir in discover_logged_sessions(self._logs_dir):
            self.log_source_combo.addItem(f"Session: {sess_dir.name}", userData=str(sess_dir))

        # Restore previous selection if still present
        if prev_data is not None:
            for idx in range(self.log_source_combo.count()):
                if self.log_source_combo.itemData(idx) == prev_data:
                    self.log_source_combo.setCurrentIndex(idx)
                    break
        self.log_source_combo.blockSignals(False)
        self.on_log_source_changed(self.log_source_combo.currentIndex())

    def on_log_source_changed(self, _index: int) -> None:
        raw_dir = self.log_source_combo.currentData()
        sess_dir = Path(raw_dir) if raw_dir else None
        self._past_games_all = list_past_games(logs_dir=self._logs_dir, session_dir=sess_dir)
        self._apply_past_games_filter(self.log_filter_input.text())

    def _apply_past_games_filter(self, query: str) -> None:
        q = (query or "").strip().lower()
        if not q:
            self._past_games_filtered = list(self._past_games_all)
        else:
            tokens = q.split()
            self._past_games_filtered = [
                g
                for g in self._past_games_all
                if all(
                    tok in f"{g.label} {g.session_dir.name} {g.game_id}".lower()
                    for tok in tokens
                )
            ]

        self.log_game_combo.blockSignals(True)
        self.log_game_combo.clear()
        for g in self._past_games_filtered:
            self.log_game_combo.addItem(g.label)
        if self._past_games_filtered:
            self.log_game_combo.setCurrentIndex(0)
        self.log_game_combo.blockSignals(False)
        self.btn_load_log_game.setEnabled(bool(self._past_games_filtered))

    def on_load_selected_log_game(self) -> None:
        idx = self.log_game_combo.currentIndex()
        if idx < 0 or idx >= len(self._past_games_filtered):
            return
        self.load_past_game(self._past_games_filtered[idx])

    def load_past_game(self, summary: LogGameSummary) -> None:
        """Reconstruct a logged game from disk and populate the Past Games table."""
        try:
            reconstructed = load_logged_game(summary)
        except Exception as e:
            self._set_status(f"Failed to load past game: {e}")
            return

        self.current_log_game = reconstructed
        self._active_nav_source = "log"

        self.log_positions_table.blockSignals(True)
        self.log_positions_table.setRowCount(len(reconstructed.steps))
        for row, step in enumerate(reconstructed.steps):
            ply_item = QTableWidgetItem(str(step.index))
            ply_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            ply_item.setForeground(QColor(COLORS["muted"]))

            move_label = step.move_san or ("(start)" if step.index == 0 else "(jump)")
            move_item = QTableWidgetItem(move_label)
            if not step.linked_from_prev and step.index > 0:
                move_item.setForeground(QColor(COLORS["amber"]))

            bot_item = QTableWidgetItem(step.bot_move_san or "—")
            bot_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if step.bot_move_san:
                font = bot_item.font()
                font.setBold(True)
                bot_item.setFont(font)
                bot_item.setForeground(QColor(COLORS["green"]))
            else:
                bot_item.setForeground(QColor(COLORS["muted"]))

            fen_item = QTableWidgetItem(step.fen)
            fen_item.setForeground(QColor(COLORS["muted"]))

            self.log_positions_table.setItem(row, 0, ply_item)
            self.log_positions_table.setItem(row, 1, move_item)
            self.log_positions_table.setItem(row, 2, bot_item)
            self.log_positions_table.setItem(row, 3, fen_item)
        self.log_positions_table.blockSignals(False)

        self.current_log_step_idx = -1
        # Start on the first bot-move position if one exists, else ply 0
        first_bot = next((s.index for s in reconstructed.steps if s.bot_move_san), 0)
        self.navigate_log_game(first_bot)
        self._set_status(
            f"Loaded logged game ({len(reconstructed.steps)} positions): {reconstructed.summary.label}"
        )

    def _update_log_nav_buttons(self) -> None:
        steps = self.current_log_game.steps if self.current_log_game is not None else []
        total = max(0, len(steps) - 1)
        has_game = len(steps) > 0
        idx = max(0, self.current_log_step_idx) if has_game else 0

        self.btn_log_first.setEnabled(has_game and idx > 0)
        self.btn_log_prev.setEnabled(has_game and idx > 0)
        self.btn_log_next.setEnabled(has_game and idx < total)
        self.btn_log_last.setEnabled(has_game and idx < total)
        self.btn_log_prev_bot.setEnabled(
            has_game and any(s.bot_move_san for s in steps[:idx])
        )
        self.btn_log_next_bot.setEnabled(
            has_game and any(s.bot_move_san for s in steps[idx + 1 :])
        )
        self.btn_copy_log_seq.setEnabled(has_game)
        self.log_pos_counter_label.setText(f"Pos: {idx} / {total}")

    def navigate_log_game(self, direction) -> None:
        if self.current_log_game is None or not self.current_log_game.steps or self.is_navigating:
            return
        self.is_navigating = True
        try:
            steps = self.current_log_game.steps
            old_idx = self.current_log_step_idx
            new_idx = old_idx

            if direction == "first":
                new_idx = 0
            elif direction == "prev":
                new_idx = max(0, old_idx - 1)
            elif direction == "next":
                new_idx = min(len(steps) - 1, old_idx + 1)
            elif direction == "last":
                new_idx = len(steps) - 1
            elif direction == "prev_bot":
                prev_bots = [s.index for s in steps[: max(0, old_idx)] if s.bot_move_san]
                if prev_bots:
                    new_idx = prev_bots[-1]
            elif direction == "next_bot":
                next_bots = [s.index for s in steps[max(0, old_idx) + 1 :] if s.bot_move_san]
                if next_bots:
                    new_idx = next_bots[0]
            elif isinstance(direction, int):
                new_idx = min(max(0, direction), len(steps) - 1)

            self.current_log_step_idx = new_idx
            self._active_nav_source = "log"
            self._update_log_nav_buttons()

            if old_idx != new_idx:
                step = steps[new_idx]
                final_board, h_boards, h_moves, h_dicts = (
                    self.current_log_game.history_chain_for_index(new_idx)
                )
                self.active_logged_bot_move = step.bot_move_san
                self._set_history_chain(h_boards, h_moves, h_dicts)
                self.update_board(final_board.fen(), preserve_history=True)

                self.log_positions_table.blockSignals(True)
                self.log_positions_table.selectRow(new_idx)
                item = self.log_positions_table.item(new_idx, 0)
                if item is not None:
                    self.log_positions_table.scrollToItem(item)
                self.log_positions_table.blockSignals(False)
        finally:
            self.is_navigating = False

    def on_log_position_clicked(self, row: int, _col: int) -> None:
        if self.is_navigating:
            return
        self.navigate_log_game(row)

    def copy_log_sequence_to_history_tab(self) -> None:
        if self.current_log_game is None or not self.current_log_game.steps:
            return
        window = max(8, self._active_history_window())
        fens = self.current_log_game.fens_sequence_for_index(
            self.current_log_step_idx, max_history=window
        )
        self.fen_sequence_edit.setPlainText("\n".join(fens))
        self.right_tabs.setCurrentIndex(0)
        self._set_status(f"Copied {len(fens)} FEN(s) from logged game to History tab")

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

    def load_pgn_game(self, game: chess.pgn.Game, description: str = "Game 1") -> None:
        """Load an in-memory ``chess.pgn.Game`` directly into the PGN tab."""
        self.pgn_games = [(description, game)]
        self.game_combo.blockSignals(True)
        self.game_combo.clear()
        self.game_combo.addItem(description)
        self.game_combo.setCurrentIndex(0)
        self.game_combo.blockSignals(False)
        self.on_game_selected(0)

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

    def _history_for_pgn_index(
        self, node_idx: int
    ) -> Tuple[List[chess.Board], List[chess.Move], List[Dict[str, Any]]]:
        """Build full oldest -> newest history up to ``self.game_nodes[node_idx]``."""
        if not self.game_nodes or node_idx <= 0:
            return [], [], []
        board = self.game_nodes[0].board()
        h_boards: List[chess.Board] = []
        h_moves: List[chess.Move] = []
        h_dicts: List[Dict[str, Any]] = []
        for gnode in self.game_nodes[1 : node_idx + 1]:
            mv = gnode.move
            h_boards.append(board.copy())
            h_moves.append(mv)
            h_dicts.append(move_dict(board, mv))
            board.push(mv)
        return h_boards, h_moves, h_dicts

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
                h_boards, h_moves, h_dicts = self._history_for_pgn_index(new_idx)
                self.active_logged_bot_move = ""
                self._active_nav_source = "pgn"
                self._set_history_chain(h_boards, h_moves, h_dicts)
                self.update_board(node.board().fen(), preserve_history=True)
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
    # Scenario Context Export (Clipboard)
    # ------------------------------------------------------------------

    def build_scenario_context(self, top_n: int = 10) -> Dict[str, Any]:
        """Build a self-contained JSON-serializable snapshot of the loaded scenario."""
        board = self.current_board or chess.Board(self.default_fen)
        cur_fen = board.fen()

        history_fens = [b.fen() for b in self.history_boards] + [cur_fen]
        moves_uci: List[str] = []
        moves_san: List[str] = []
        for h_board, h_move in zip(self.history_boards, self.history_moves):
            moves_uci.append(h_move.uci())
            try:
                moves_san.append(h_board.san(h_move))
            except ValueError:
                moves_san.append(h_move.uci())

        model_spec = self.current_model_spec()
        if self.is_legacy_mode():
            model_info: Dict[str, Any] = {
                "spec": model_spec,
                "mode": "legacy",
                "weight_type": self.weight_combo.currentText(),
                "auto_selected_model": self.auto_selected_model,
                "alter_enabled": self.alter_check.isChecked(),
                "mood": self.mood_combo.currentText(),
            }
        else:
            model_info = {
                "spec": model_spec,
                "mode": "policy_net",
                "meta": dict(self.active_policy_meta) if self.active_policy_meta else {},
            }

        top_moves: List[Dict[str, Any]] = []
        for rank, (san, prob) in enumerate(
            sorted(self.current_move_probs.items(), key=lambda kv: kv[1], reverse=True)[:top_n],
            start=1,
        ):
            try:
                uci = board.parse_san(san).uci()
            except ValueError:
                uci = ""
            top_moves.append(
                {
                    "rank": rank,
                    "san": san,
                    "uci": uci,
                    "prob": round(float(prob), 6),
                }
            )

        if self._active_nav_source == "log" and self.current_log_game is not None:
            summary = self.current_log_game.summary
            step = (
                self.current_log_game.steps[self.current_log_step_idx]
                if 0 <= self.current_log_step_idx < len(self.current_log_game.steps)
                else None
            )
            source_info: Dict[str, Any] = {
                "type": "past_game_log",
                "session": summary.session_dir.name,
                "game_number": summary.game_number,
                "site": summary.site,
                "side": summary.side,
                "result": summary.result,
                "time_control": summary.time_control,
                "self_rating": summary.self_rating,
                "opp_rating": summary.opp_rating,
                "game_id": summary.game_id,
                "step_index": self.current_log_step_idx,
                "total_steps": len(self.current_log_game.steps),
                "bot_move_san": step.bot_move_san if step else "",
                "bot_move_uci": step.bot_move_uci if step else "",
            }
        elif self.current_game is not None and self.game_nodes:
            headers = {
                k: v for k, v in self.current_game.headers.items() if v and v != "?"
            }
            source_info = {
                "type": "pgn",
                "ply": self.current_node_idx,
                "total_plies": max(0, len(self.game_nodes) - 1),
                "headers": headers,
            }
        else:
            source_info = {"type": "manual"}

        cmd_parts = ["venv/bin/python", "model_gui/run.py", "--model", model_spec]
        if self.is_legacy_mode():
            cmd_parts += ["--weight-type", self.weight_combo.currentText()]
            if self.alter_check.isChecked():
                cmd_parts += ["--alter", "--mood", self.mood_combo.currentText()]
        if self.history_boards:
            cmd_parts.append("--history-fens")
            cmd_parts.extend(history_fens)
        else:
            cmd_parts += ["--fen", cur_fen]
        repro_cmd = " ".join(shlex.quote(p) for p in cmd_parts)

        return {
            "fen": cur_fen,
            "turn": "white" if board.turn == chess.WHITE else "black",
            "game_phase": phase_of_game(board),
            "history": {
                "use_history": self.use_history_check.isChecked(),
                "count": len(self.history_boards),
                "fens": history_fens,
                "moves_uci": moves_uci,
                "moves_san": moves_san,
                "prev_fen": self.history_boards[-1].fen() if self.history_boards else None,
                "prev_prev_fen": self.history_boards[-2].fen() if len(self.history_boards) >= 2 else None,
            },
            "model": model_info,
            "predictions": {
                "top_moves": top_moves,
            },
            "source": source_info,
            "repro_cmd": repro_cmd,
        }

    def format_scenario_context(self, top_n: int = 10) -> str:
        """Return the scenario context formatted as pretty-printed JSON."""
        return json.dumps(self.build_scenario_context(top_n=top_n), indent=2)

    def copy_scenario_context(self) -> str:
        """Copy the current scenario context JSON to the system clipboard."""
        payload = self.format_scenario_context()
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(payload)
        n_hist = len(self.history_boards)
        self._set_status(
            f"Copied scenario context to clipboard ({n_hist} history move(s), {len(payload)} chars)"
        )
        self.btn_copy_context.setText("Copied!")
        self._copy_feedback_timer.start(1500)
        return payload

    # ------------------------------------------------------------------
    # CLI Initialization Helper
    # ------------------------------------------------------------------

    def apply_cli_args(self, args: argparse.Namespace) -> None:
        legacy_flags = bool(args.weight_type or args.mood or args.alter)
        model_spec = args.model or (LEGACY_SPEC if legacy_flags else None)

        self._updating_controls = True
        try:
            if model_spec:
                self.select_model_spec(model_spec)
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

        if model_spec or legacy_flags:
            self.load_model()

        if args.history_fens:
            fens = [f.strip() for f in args.history_fens if f.strip()]
            final_board, h_boards, h_moves, h_dicts = build_history_from_fens(fens)
            self._set_history_chain(h_boards, h_moves, h_dicts)
            self.update_board(final_board.fen(), preserve_history=True)
        elif args.moves:
            base = chess.Board(args.fen.strip()) if args.fen else chess.Board(self.default_fen)
            final_board, h_boards, h_moves, h_dicts = parse_move_sequence(base, args.moves)
            self._set_history_chain(h_boards, h_moves, h_dicts)
            self.update_board(final_board.fen(), preserve_history=True)
        elif args.fen:
            self.update_board(args.fen, preserve_history=False)
        elif model_spec or legacy_flags:
            if self.current_board is not None:
                self.analyse_position(self.current_board)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HumanChessPlayer Model Explorer GUI")
    parser.add_argument(
        "--model",
        "--prob-model",
        dest="model",
        default=None,
        help="Probability model checkpoint (e.g. policy_tr_mixed_pin_e8.pt) or 'legacy'",
    )
    parser.add_argument("--fen", default=None, help="FEN to open immediately")
    parser.add_argument(
        "--moves",
        default=None,
        help="Space-separated SAN/UCI move sequence to play from --fen (or starting position) to build history",
    )
    parser.add_argument(
        "--history-fens",
        nargs="+",
        default=None,
        help="Consecutive FENs (oldest -> newest) to reconstruct multi-position history",
    )
    parser.add_argument(
        "--weight-type",
        dest="weight_type",
        default=None,
        choices=WEIGHT_TYPES,
        help="Legacy phase weights to use (implies --model legacy)",
    )
    parser.add_argument(
        "--mood",
        default=None,
        choices=MOODS,
        help="Legacy alteration mood (implies --model legacy)",
    )
    parser.add_argument(
        "--alter",
        action="store_true",
        help="Enable legacy 'Alter Move Probabilities' (implies --model legacy)",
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
