"""Neural Chess desktop application.

The chess library remains the authority for legal moves and game outcomes.
The GUI provides a monochrome board and pieces with a coloured control panel.
Side and difficulty are selected only when starting a new game.
"""

from __future__ import annotations

import html
import math
import io
import os
import random
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import chess
import chess.engine
import chess.pgn
from PySide6.QtCore import QThread, Signal, Qt, QPoint, QRect, QRectF, QSize, QPointF, QTimer, QSettings
from PySide6.QtGui import QBrush, QColor, QFont, QGuiApplication, QIcon, QKeySequence, QLinearGradient, QRadialGradient, QPainter, QPainterPath, QPen, QPixmap, QShortcut, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QPlainTextEdit,
    QComboBox,
    QDialog,
    QFileDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QInputDialog,
    QProgressBar,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.chess_core.bot import NeuralChessBot
from src.runtime_paths import resolve_app_path
from src.gui.display_timing import normalize_refresh_rate, refresh_interval_ms
from src.gui.evaluation_format import format_stockfish_score
from src.gui.game_memory import GameMemoryStore
from src.gui.piece_assets import render_piece_pixmap
from src.gui.sound_effects import ChessSoundEffects
from src.chess_core.game_state import (
    DrawClaimOption,
    can_claim_draw,
    draw_claim_options,
    is_game_finished,
    resolve_game_result,
)
from src.chess_core.time_control import (
    TIME_CONTROL_PRESETS,
    ai_think_budget,
    format_clock,
)
from src.gui.preferences import (
    GamePreferences,
    format_custom_time_label,
    load_game_preferences,
    save_game_preferences,
)

# Optional external move-classification plugin. Deleting src/move_review/ or
# setting ENABLED = False cleanly disables all move badges with zero breakage.
try:
    from src import move_review as _ext_move_review
except ImportError:
    _ext_move_review = None


def _move_review_api():
    if _ext_move_review is not None and getattr(_ext_move_review, "is_enabled", lambda: False)():
        return _ext_move_review
    return None

PIECE_SYMBOLS = {
    (chess.WHITE, chess.KING): "♔",
    (chess.WHITE, chess.QUEEN): "♕",
    (chess.WHITE, chess.ROOK): "♖",
    (chess.WHITE, chess.BISHOP): "♗",
    (chess.WHITE, chess.KNIGHT): "♘",
    (chess.WHITE, chess.PAWN): "♙",
    (chess.BLACK, chess.KING): "♚",
    (chess.BLACK, chess.QUEEN): "♛",
    (chess.BLACK, chess.ROOK): "♜",
    (chess.BLACK, chess.BISHOP): "♝",
    (chess.BLACK, chess.KNIGHT): "♞",
    (chess.BLACK, chess.PAWN): "♟",
}

PROMOTION_CHOICES = {
    "Queen": chess.QUEEN,
    "Rook": chess.ROOK,
    "Bishop": chess.BISHOP,
    "Knight": chess.KNIGHT,
}


APP_STYLE = """
QMainWindow, QWidget#appRoot {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #060D1E,stop:0.5 #0E1A34,stop:1 #071022);
    color: #EEF2F8;
    font-family: "Segoe UI";
    font-size: 10pt;
}
QFrame#headerCard, QFrame#boardCard, QFrame#sideCard {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #0A0D13,stop:0.45 #111622,stop:1 #090B11);
    border: 1px solid #2A3445;
    border-top: 2px solid #C81D32;
    border-radius: 14px;
}
QFrame#headerCard { border-color: #36202B; border-top: 2px solid #E01E37; }
QFrame#boardCard { border-color: #262F3F; border-top: 2px solid #B51A2E; }
QFrame#sideCard { border-color: #2D3546; border-top: 2px solid #C81D32; }
QLabel { color: #EEF2F7; }
QLabel#appTitle {
    color: #FFFFFF;
    font-size: 25pt;
    font-weight: 800;
}
QLabel#subtitle, QLabel#mutedText {
    color: #8D99AC;
    font-size: 9pt;
}
QLabel#sectionTitle {
    color: #DCE3EE;
    font-size: 11pt;
    font-weight: 750;
    letter-spacing: 1px;
}
QLabel#statusText {
    background: #0B0F17;
    color: #F4F6FA;
    border: 1px solid #2C3648;
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 10pt;
    font-weight: 650;
}
QLabel#actualResultBanner {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #1A080E,stop:0.5 #7A0F24,stop:1 #1A080E);
    color: #FFFFFF; border: 1px solid #FF354D; border-radius: 9px;
    padding: 9px 12px; font-size: 14pt; font-weight: 900; letter-spacing: 2px;
}
QLabel#analysisText {
    background: #0B0E15;
    color: #F4F7FC;
    border: 1px solid #3A222B;
    border-left: 5px solid #E01E37;
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 9pt;
    font-weight: 650;
}
QFrame#clockPanel {
    background: #0B0F17;
    border: 1px solid #2B3548;
    border-radius: 10px;
}
QListWidget#moveHistory {
    background: transparent;
    color: #EDF1F6;
    border: 0;
    padding: 2px 4px;
    outline: 0;
}
QListWidget#moveHistory::item { background: transparent; border: 0; margin: 0; padding: 0; }
QListWidget#moveHistory::item:selected { background: transparent; border: 0; }
QProgressBar#stockfishProgress {
    background: #0D1119;
    color: #F4F6FA;
    border: 1px solid #4A1C28;
    border-radius: 6px;
    text-align: center;
    height: 16px;
}
QProgressBar#stockfishProgress::chunk {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #7A0B1B,stop:1 #E01E37);
    border-radius: 5px;
}
QLabel#clockCaption {
    color: #8A96A8;
    font-size: 8pt;
    font-weight: 750;
    letter-spacing: 1px;
}
QLabel#clockValue {
    color: #FFFFFF;
    font-size: 17pt;
    font-weight: 850;
    font-family: "Consolas";
}
QLabel#clockValueActive {
    color: #FF3B53;
    font-size: 17pt;
    font-weight: 900;
    font-family: "Consolas";
}
QLabel#playerBadge {
    background: #141A24;
    color: #F5F7FA;
    border: 1px solid #394457;
    border-radius: 9px;
    padding: 7px 10px;
    font-weight: 750;
}
QPushButton {
    background: #161C27;
    color: #F1F4F8;
    border: 1px solid #3B4659;
    border-radius: 9px;
    padding: 10px 14px;
    font-size: 10pt;
    font-weight: 700;
}
QPushButton:hover {
    background: #232C3C;
    border-color: #7D8B9F;
}
QPushButton:pressed {
    background: #0D121B;
    padding-top: 12px;
    padding-bottom: 8px;
}
QPushButton#compactButton, QPushButton#compactDangerButton {
    padding: 3px 10px;
    font-size: 9pt;
    font-weight: 700;
    min-height: 22px;
    border-radius: 7px;
}
QPushButton#compactButton:checked {
    background: #5A1624;
    border-color: #F04454;
    color: #FFFFFF;
}
QPushButton#compactDangerButton {
    background: #4A1220;
    border-color: #F04454;
    color: #FFE8EB;
}
QPushButton#compactDangerButton:hover { background: #6A1A2C; }
QPushButton:disabled {
    background: #10141C;
    color: #556070;
    border-color: #242C39;
}
QPushButton#primaryButton {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #9E1226, stop:1 #5E0815);
    color: #FFFFFF;
    border: 1px solid #E02840;
    font-size: 11pt;
}
QPushButton#primaryButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #C81D32, stop:1 #820C1E);
    border-color: #FF596E;
}
QPushButton#primaryButton:pressed { background: #470610; }
QPushButton#warmButton {
    background: #1D232E;
    color: #F0F3F7;
    border: 1px solid #566275;
}
QPushButton#warmButton:hover { background: #2D3647; }
QPushButton#dangerButton {
    background: #3D0D16;
    color: #FFFFFF;
    border: 1px solid #D62839;
}
QPushButton#dangerButton:hover {
    background: #5E1220;
    border-color: #FF4D60;
}
QPushButton#dangerButton:pressed { background: #29080F; }
QComboBox {
    background: #0E131C;
    color: #F2F5F8;
    border: 1px solid #3D485B;
    border-radius: 8px;
    padding: 9px 11px;
    min-width: 120px;
    min-height: 22px;
    font-weight: 650;
}
QComboBox:hover { border-color: #E01E37; }
QComboBox::drop-down {
    border: 0;
    width: 28px;
}
QComboBox QAbstractItemView {
    background: #0E131C;
    color: #F2F5F8;
    selection-background-color: #7A1020;
    selection-color: #FFFFFF;
    border: 1px solid #521825;
    padding: 4px;
}
QSpinBox {
    background: #0E131C;
    color: #F2F5F8;
    border: 1px solid #3D485B;
    border-radius: 8px;
    padding: 8px 10px;
    min-height: 22px;
    font-weight: 650;
}
QSpinBox:hover { border-color: #E01E37; }
QFrame#historyPanel {
    background: #0B0F17;
    border: 1px solid #2A3446;
    border-radius: 9px;
}
QDialog {
    background: #0C1018;
    color: #EEF2F7;
}
QDialog QLabel { color: #EEF2F7; }
QDialogButtonBox QPushButton { min-width: 100px; }
"""


def explain_move(board: chess.Board, move: chess.Move) -> str:
    """Return a concise, explainable annotation for a move (not hidden reasoning)."""
    if move not in board.legal_moves:
        return "Move accepted by the engine; tactical explanation unavailable."

    piece = board.piece_at(move.from_square)
    if piece is None:
        return "Move improves piece coordination."
    san = board.san(move)
    moved_name = chess.piece_name(piece.piece_type)
    after = board.copy(stack=True)
    is_capture = board.is_capture(move)
    captured = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        captured_name = "pawn"
    else:
        captured_name = chess.piece_name(captured.piece_type) if captured else "piece"
    after.push(move)

    if move.promotion:
        return f"{san} promotes the pawn to a {chess.piece_name(move.promotion)}, increasing material potential."
    if board.is_castling(move):
        return f"{san} castles, improving king safety and bringing a rook toward the centre."
    if after.is_checkmate():
        return f"{san} delivers checkmate and ends the game."
    if after.is_check():
        return f"{san} gives check and forces the opponent to respond to the king threat."
    if is_capture:
        return f"{san} captures a {captured_name}, changing the material balance."

    destination_name = chess.square_name(move.to_square)
    central_squares = {chess.D4, chess.E4, chess.D5, chess.E5}
    if move.to_square in central_squares:
        return f"{san} places the {moved_name} on {destination_name}, contesting the centre."
    home_rank = 0 if piece.color == chess.WHITE else 7
    if chess.square_rank(move.from_square) == home_rank and piece.piece_type in (chess.KNIGHT, chess.BISHOP):
        return f"{san} develops the {moved_name} and increases its activity."
    if piece.piece_type == chess.PAWN:
        return f"{san} advances a pawn to gain space and support central control."
    return f"{san} repositions the {moved_name} to improve activity and coordination."


class EvaluationGraph(QWidget):
    """Full-height Stockfish advantage meter with a visible Black and White fill."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scores: list[int] = []
        self.current_index = 0
        self.game_winner: chess.Color | None = None
        self.game_draw = False
        self._live_score_override: int | None = None
        self._board_top = 6.0
        self._board_bottom = 414.0
        self._meter_fraction = 0.5
        self._meter_start_fraction = 0.5
        self._meter_target_fraction = 0.5
        self._meter_animation_started = time.monotonic()
        self._meter_animation_duration = 0.34
        self._refresh_rate_hz = 60.0
        self._meter_animation_timer = QTimer(self)
        self._meter_animation_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._meter_animation_timer.setInterval(refresh_interval_ms(self._refresh_rate_hz))
        self._meter_animation_timer.timeout.connect(self._advance_meter_animation)
        self.setFixedWidth(154)
        self.setMinimumHeight(420)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setVisible(False)
        self.setToolTip(
            "Stockfish evaluation · + values favour White, - values favour Black; "
            "M2/-M3 show a forced mate forecast, not the actual match result."
        )

    def set_refresh_rate(self, refresh_rate_hz: float):
        """Sync analysis-bar animation cadence with the active display rate."""
        self._refresh_rate_hz = normalize_refresh_rate(refresh_rate_hz)
        self._meter_animation_timer.setInterval(refresh_interval_ms(self._refresh_rate_hz))

    def clear(self):
        self.scores = []
        self.current_index = 0
        self.game_winner = None
        self.game_draw = False
        self._live_score_override = None
        self._meter_animation_timer.stop()
        self._meter_fraction = 0.5
        self._meter_start_fraction = 0.5
        self._meter_target_fraction = 0.5
        self.setVisible(False)
        self.update()

    def set_game_result(self, winner: chess.Color | None, is_draw: bool):
        """Set the actual game result separately from the engine evaluation."""
        self.game_winner = winner
        self.game_draw = bool(is_draw)
        self._animate_meter_to_current_position()

    def set_board_alignment(self, top: float, bottom: float):
        self._board_top = max(0.0, float(top))
        self._board_bottom = max(self._board_top + 1.0, float(bottom))
        self.update()

    def set_scores(self, scores: list[int]):
        self.scores = [int(value) for value in scores]
        self._live_score_override = None
        self.current_index = min(self.current_index, max(0, len(self.scores) - 1))
        self.setVisible(True)
        self._animate_meter_to_current_position()

    def _active_score(self) -> int | None:
        if self._live_score_override is not None:
            return int(self._live_score_override)
        if self.scores:
            return int(self.scores[self.current_index])
        return None

    def set_live_score_override(self, score_cp: int | None):
        """Show a live Stockfish score (e.g. from a what-if review move)."""
        self._live_score_override = int(score_cp) if score_cp is not None else None
        if score_cp is not None:
            self.setVisible(True)
        self._animate_meter_to_current_position()

    def set_current_index(self, index: int):
        if self.scores:
            self.current_index = max(0, min(int(index), len(self.scores) - 1))
            self._animate_meter_to_current_position()

    def _target_meter_fraction(self) -> float:
        active = self._active_score()
        if active is None:
            return 0.5
        score = max(-800, min(800, active))
        return max(0.0, min(1.0, 0.5 + score / 1600.0))

    def _animate_meter_to_current_position(self):
        target = self._target_meter_fraction()
        self._meter_target_fraction = target
        if abs(target - self._meter_fraction) < 0.001:
            self._meter_fraction = target
            self._meter_animation_timer.stop()
        else:
            self._meter_start_fraction = self._meter_fraction
            self._meter_animation_started = time.monotonic()
            self._meter_animation_timer.start()
        self.update()

    def _advance_meter_animation(self):
        progress = min(
            1.0,
            max(
                0.0,
                (time.monotonic() - self._meter_animation_started)
                / self._meter_animation_duration,
            ),
        )
        eased = progress ** 3 * (progress * (progress * 6.0 - 15.0) + 10.0)
        self._meter_fraction = self._meter_start_fraction + (
            self._meter_target_fraction - self._meter_start_fraction
        ) * eased
        if progress >= 1.0:
            self._meter_fraction = self._meter_target_fraction
            self._meter_animation_timer.stop()
        self.update()

    def paintEvent(self, event):  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(8, 9, 14, 150))

        raw_score = self._active_score() or 0
        # BoardWidget draws its playable board from y=6 to height-6. Match that
        # exact vertical extent so the meter begins and ends with the board.
        top = min(self._board_top, self.height() - 1.0)
        bottom = min(max(top + 1.0, self._board_bottom), self.height())
        outer = QRectF(3.0, top, 42.0, max(1.0, bottom - top))
        painter.setPen(QPen(QColor("#C81D32"), 1.6))
        painter.setBrush(QColor("#07090E"))
        painter.drawRoundedRect(outer, 7, 7)

        inner = outer.adjusted(3, 3, -3, -3)
        white_fraction = self._meter_fraction
        black_height = inner.height() * (1.0 - white_fraction)
        white_height = inner.height() * white_fraction
        painter.save()
        clip = QPainterPath()
        clip.addRoundedRect(inner, 4, 4)
        painter.setClipPath(clip)

        black_rect = QRectF(inner.left(), inner.top(), inner.width(), black_height)
        black_gradient = QLinearGradient(0, black_rect.top(), 0, black_rect.bottom())
        black_gradient.setColorAt(0.0, QColor("#050609"))
        black_gradient.setColorAt(0.50, QColor("#252B35"))
        black_gradient.setColorAt(1.0, QColor("#080A0F"))
        painter.fillRect(black_rect, QBrush(black_gradient))

        white_rect = QRectF(inner.left(), inner.bottom() - white_height,
                            inner.width(), white_height)
        white_gradient = QLinearGradient(0, white_rect.top(), 0, white_rect.bottom())
        white_gradient.setColorAt(0.0, QColor("#B6C0CE"))
        white_gradient.setColorAt(0.48, QColor("#F8F9FC"))
        white_gradient.setColorAt(1.0, QColor("#D6DDE7"))
        painter.fillRect(white_rect, QBrush(white_gradient))
        painter.restore()

        boundary_y = inner.top() + black_height
        painter.setPen(QPen(QColor("#F0C15B"), 2.0))
        painter.drawLine(QPointF(outer.left() - 1, boundary_y),
                         QPointF(outer.right() + 1, boundary_y))

        # Small inset labels do not change the meter's outer alignment.
        painter.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
        painter.setPen(QColor("#FF8793"))
        painter.drawText(QRectF(outer.left(), outer.top() + 3, outer.width(), 14),
                         Qt.AlignmentFlag.AlignCenter, "BLACK")
        painter.setPen(QColor("#202631"))
        painter.drawText(QRectF(outer.left(), outer.bottom() - 16, outer.width(), 13),
                         Qt.AlignmentFlag.AlignCenter, "WHITE")

        # Always show the numeric Stockfish evaluation in a separate, readable
        # badge beside the meter. This is never replaced by the actual result.
        value = format_stockfish_score(raw_score)
        badge_width = 96.0
        badge_height = 36.0
        badge_x = 52.0
        badge_y = max(top + 4.0, min(bottom - badge_height - 4.0,
                                     boundary_y - badge_height / 2.0))
        badge_rect = QRectF(badge_x, badge_y, badge_width, badge_height)
        badge_gradient = QLinearGradient(badge_rect.topLeft(), badge_rect.bottomRight())
        badge_gradient.setColorAt(0.0, QColor("#180A10"))
        badge_gradient.setColorAt(0.5, QColor("#7A1123"))
        badge_gradient.setColorAt(1.0, QColor("#11070C"))
        painter.setBrush(QBrush(badge_gradient))
        painter.setPen(QPen(QColor("#F0C15B"), 1.8))
        painter.drawRoundedRect(badge_rect, 6, 6)
        painter.setFont(QFont("Consolas", 12, QFont.Weight.Bold))
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(badge_rect.adjusted(2, 1, -2, -1),
                         Qt.AlignmentFlag.AlignCenter, value)
        painter.end()


def _make_back_arrow_icon(size: int = 18, color: str = "#F4F7FC") -> QIcon:
    """Render a crisp, anti-aliased HiDPI vector left-arrow icon."""
    scale = 2
    px = size * scale
    pix = QPixmap(px, px)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), 2.3 * scale, Qt.PenStyle.SolidLine,
               Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    cy = px / 2.0
    p.drawLine(QPointF(px * 0.24, cy), QPointF(px * 0.78, cy))
    p.drawLine(QPointF(px * 0.24, cy), QPointF(px * 0.48, px * 0.26))
    p.drawLine(QPointF(px * 0.24, cy), QPointF(px * 0.48, px * 0.74))
    p.end()
    pix.setDevicePixelRatio(scale)
    return QIcon(pix)


def _stockfish_popen_kwargs() -> dict:
    """Prevent Windows from spawning a visible console window for stockfish.exe."""
    if os.name != "nt":
        return {}
    kwargs: dict = {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    }
    startupinfo_cls = getattr(subprocess, "STARTUPINFO", None)
    if startupinfo_cls is not None:
        si = startupinfo_cls()
        si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 1)
        si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = si
    return kwargs


def _open_uci_engine(executable: Path, timeout: float = 10.0) -> chess.engine.SimpleEngine:
    """Launch a UCI engine cleanly with hidden console on Windows."""
    return chess.engine.SimpleEngine.popen_uci(
        str(executable),
        timeout=timeout,
        **_stockfish_popen_kwargs(),
    )


def _terminal_centipawns(board: chess.Board) -> int | None:
    """Exact White-perspective centipawn/mate encoding for terminal positions."""
    if board.is_checkmate():
        # If Black is to move and checkmated, White delivered mate (+10000).
        return 10000 if board.turn == chess.BLACK else -10000
    if board.is_game_over(claim_draw=False):
        return 0
    return None


class StockfishReviewWorker(QThread):
    """Analyse a completed game with an external Stockfish executable."""

    progress = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, executable: Path, moves: list[chess.Move], seconds_per_position: float = 0.20):
        super().__init__()
        self.executable = Path(executable)
        self.moves = list(moves)
        self.seconds_per_position = max(0.05, float(seconds_per_position))
        self._cancelled = threading.Event()

    def cancel(self):
        self._cancelled.set()

    def run(self):
        engine = None
        try:
            engine = _open_uci_engine(self.executable)
            options = {}
            if "Threads" in engine.options:
                options["Threads"] = 2
            if "Hash" in engine.options:
                options["Hash"] = 128
            if options:
                engine.configure(options)

            replay = chess.Board()
            positions = [replay.copy(stack=True)]
            for move in self.moves:
                replay.push(move)
                positions.append(replay.copy(stack=True))

            scores: list[int] = []
            top_moves_by_ply: list[list[dict]] = []
            total = len(positions)
            for index, position in enumerate(positions):
                if self._cancelled.is_set():
                    return
                term_cp = _terminal_centipawns(position)
                if term_cp is not None:
                    scores.append(term_cp)
                    top_moves_by_ply.append([])
                    self.progress.emit(index + 1, total)
                    continue
                infos = engine.analyse(
                    position,
                    chess.engine.Limit(time=self.seconds_per_position),
                    multipv=5 if _move_review_api() is not None else 3,
                )
                if not isinstance(infos, list):
                    infos = [infos]
                ply_top: list[dict] = []
                best_cp = 0
                for rank, info in enumerate(infos, start=1):
                    score = info["score"].pov(chess.WHITE)
                    if score.is_mate():
                        mate_in = int(score.mate() or 0)
                        if mate_in == 0:
                            cp = _terminal_centipawns(position) or 0
                        else:
                            cp = (10000 + abs(mate_in)) if mate_in > 0 else -(10000 + abs(mate_in))
                    else:
                        cp = int(score.score() or 0)
                    if rank == 1:
                        best_cp = cp
                    pv = info.get("pv") or []
                    if pv:
                        tmp = position.copy(stack=False)
                        sans = []
                        for mv in pv[:4]:
                            sans.append(tmp.san(mv))
                            tmp.push(mv)
                        ply_top.append({
                            "rank": rank,
                            "uci": pv[0].uci(),
                            "san": sans[0],
                            "score_cp": cp,
                            "score_label": format_stockfish_score(cp),
                            "pv_san": " ".join(sans),
                        })
                scores.append(int(best_cp))
                top_moves_by_ply.append(ply_top)
                self.progress.emit(index + 1, total)
            if not self._cancelled.is_set():
                self.completed.emit({"scores": scores, "top_moves_by_ply": top_moves_by_ply})
        except Exception as exc:
            if not self._cancelled.is_set():
                self.failed.emit(f"Stockfish review failed: {exc}")
        finally:
            if engine is not None:
                try:
                    engine.quit()
                except Exception:
                    try:
                        engine.close()
                    except Exception:
                        pass


def find_stockfish_silent() -> Path | None:
    """Locate stockfish.exe without showing any file picker."""
    candidates = [resolve_app_path("stockfish.exe"), Path.cwd() / "stockfish.exe"]
    if getattr(sys, "frozen", False):
        executable_dir = Path(sys.executable).resolve().parent
        candidates.extend([
            executable_dir.parent.parent / "stockfish.exe",
            executable_dir.parent / "stockfish.exe",
        ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


class StockfishTopMovesWorker(QThread):
    """Fetch Stockfish's top lines (MultiPV) for one position."""

    completed = Signal(int, list)
    failed = Signal(int, str)

    def __init__(self, executable: Path, fen: str, request_id: int, multipv: int = 5, seconds: float = 0.25):
        super().__init__()
        self.executable = Path(executable)
        self.fen = fen
        self.request_id = int(request_id)
        self.multipv = max(1, int(multipv))
        self.seconds = max(0.05, float(seconds))
        self._cancelled = threading.Event()

    def cancel(self):
        self._cancelled.set()

    def run(self):
        engine = None
        try:
            board = chess.Board(self.fen)
            if board.is_game_over():
                self.completed.emit(self.request_id, [])
                return
            engine = _open_uci_engine(self.executable)
            if "Threads" in engine.options:
                engine.configure({"Threads": 2})
            infos = engine.analyse(
                board, chess.engine.Limit(time=self.seconds), multipv=self.multipv
            )
            if self._cancelled.is_set():
                return
            results = []
            for rank, info in enumerate(infos, start=1):
                pv = info.get("pv") or []
                if not pv:
                    continue
                score = info["score"].pov(chess.WHITE)
                if score.is_mate():
                    mate_in = int(score.mate() or 0)
                    cp = (10000 + abs(mate_in)) if mate_in > 0 else -(10000 + abs(mate_in))
                else:
                    cp = int(score.score() or 0)
                replay = board.copy(stack=False)
                sans = []
                for mv in pv[:4]:
                    sans.append(replay.san(mv))
                    replay.push(mv)
                results.append({
                    "rank": rank,
                    "uci": pv[0].uci(),
                    "san": sans[0],
                    "score_cp": cp,
                    "score_label": format_stockfish_score(cp),
                    "pv_san": " ".join(sans),
                })
            self.completed.emit(self.request_id, results)
        except Exception as exc:
            if not self._cancelled.is_set():
                self.failed.emit(self.request_id, f"Top-move analysis failed: {exc}")
        finally:
            if engine is not None:
                try:
                    engine.quit()
                except Exception:
                    try:
                        engine.close()
                    except Exception:
                        pass


class ChessBoardWidget(QWidget):
    """Paint a single responsive board with HD piece assets and drag/drop."""

    square_clicked = Signal(int)
    piece_dropped = Signal(int, int)
    arrow_added = Signal(int, int)
    arrows_cleared = Signal()

    LIGHT_SQUARE = QColor("#DFE6EF")
    DARK_SQUARE = QColor("#3D4A5D")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.board = chess.Board()
        self.orientation = chess.WHITE
        self.selected_square: int | None = None
        self.legal_targets: set[int] = set()
        self.premove_targets: set[int] = set()
        self.premove_chain: list[tuple[int, int]] = []
        self.best_move_arrow: tuple[int, int] | None = None
        self.move_badge: tuple[int, QPixmap] | None = None
        self.premove_squares: set[int] = set()
        self.last_move: chess.Move | None = None
        self.interaction_color = chess.WHITE
        self.allow_premove = False
        self.interaction_enabled = True
        self.annotation_arrows: list[tuple[int, int]] = []
        self.marked_squares: set[int] = set()
        self.checked_king_square: int | None = None
        self.setMinimumSize(460, 460)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._cached_board_pixmap: QPixmap | None = None
        self._cached_board_key: tuple[int, int, bool, float] | None = None
        self._pressed_square: int | None = None
        self._press_position = QPointF()
        self._dragging = False
        self._drag_position = QPointF()
        self._drag_target_position = QPointF()
        self._drag_hover_square: int | None = None
        self._drop_release_point: QPointF | None = None
        self._drag_last_tick = time.monotonic()
        self._right_arrow_start: int | None = None
        self._right_arrow_position = QPointF()
        self._piece_pixmaps: dict[tuple[chess.Color, chess.PieceType], QPixmap] = {}
        self._scaled_piece_pixmaps: dict[tuple[chess.Color, chess.PieceType], QPixmap] = {}
        self._lifted_piece_pixmaps: dict[tuple[chess.Color, chess.PieceType], QPixmap] = {}
        self._scaled_piece_key: tuple[int, float] | None = None
        self._last_board_snapshot = self.board.copy(stack=False)
        self._last_move_stack_len = 0
        self._move_animation = None
        self._secondary_move_animation = None
        self._capture_animation = None
        self._suppress_next_move_animation = False
        self._move_animation_timer = QTimer(self)
        self._refresh_rate_hz = 60.0
        self._move_animation_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._move_animation_timer.setInterval(refresh_interval_ms(self._refresh_rate_hz))
        self._move_animation_timer.timeout.connect(self._tick_move_animation)
        for color_name, color in (("white", chess.WHITE), ("black", chess.BLACK)):
            for piece_name, piece_type in (("king", chess.KING), ("queen", chess.QUEEN),
                                           ("rook", chess.ROOK), ("bishop", chess.BISHOP),
                                           ("knight", chess.KNIGHT), ("pawn", chess.PAWN)):
                asset = resolve_app_path(f"assets/chess_pieces/{color_name}_{piece_name}.png")
                pixmap = QPixmap(str(asset))
                if not pixmap.isNull():
                    self._piece_pixmaps[(color, piece_type)] = pixmap

    def sizeHint(self):
        return QSize(820, 820)

    def set_refresh_rate(self, refresh_rate_hz: float):
        """Match piece-animation cadence to the active display refresh rate."""
        self._refresh_rate_hz = normalize_refresh_rate(refresh_rate_hz)
        self._move_animation_timer.setInterval(refresh_interval_ms(self._refresh_rate_hz))

    def minimumSizeHint(self):
        return QSize(420, 420)

    def set_position(
        self,
        board: chess.Board,
        orientation: chess.Color,
        selected_square: int | None,
        *,
        premove_targets: set[int] | None = None,
        premove_chain: list[tuple[int, int]] | None = None,
        interaction_color: chess.Color = chess.WHITE,
        allow_premove: bool = False,
        interaction_enabled: bool = True,
        annotation_arrows: list[tuple[int, int]] | None = None,
        animate_move: bool = True,
        best_move_arrow: tuple[int, int] | None = None,
        move_badge: tuple[int, QPixmap] | None = None,
    ):
        self.best_move_arrow = best_move_arrow
        self.move_badge = move_badge
        stack_len = len(board.move_stack)
        suppress = self._suppress_next_move_animation
        self._suppress_next_move_animation = False
        release_point = self._drop_release_point
        self._drop_release_point = None
        now = time.monotonic()
        board_rect = self._board_rect()

        self._secondary_move_animation = None
        self._capture_animation = None

        if suppress and release_point is not None and stack_len > self._last_move_stack_len:
            # Subtle magnetic settle from exact cursor release point into destination center.
            last_move = board.peek()
            landed_piece = board.piece_at(last_move.to_square)
            if landed_piece is not None:
                dest_center = self._square_rect(last_move.to_square, board_rect).center()
                self._move_animation = (
                    release_point, dest_center, last_move.to_square,
                    landed_piece, now, 0.065, False,
                )
                self._move_animation_timer.start()
        elif animate_move and stack_len > self._last_move_stack_len:
            prior_position = board.copy(stack=True)
            last_move = prior_position.pop()
            moving_piece = prior_position.piece_at(last_move.from_square)
            landed_piece = board.piece_at(last_move.to_square)
            if moving_piece is not None and landed_piece is not None:
                animated_piece = landed_piece if last_move.promotion else moving_piece
                start_pt = self._square_rect(last_move.from_square, board_rect).center()
                end_pt = self._square_rect(last_move.to_square, board_rect).center()
                duration = 0.19 if (stack_len - self._last_move_stack_len) == 1 else 0.17
                self._move_animation = (
                    start_pt, end_pt, last_move.to_square,
                    animated_piece, now, duration, True,
                )
                if prior_position.is_castling(last_move):
                    rook_from, rook_to = self._castling_rook_squares(last_move)
                    rook_piece = board.piece_at(rook_to)
                    if rook_piece is not None:
                        self._secondary_move_animation = (
                            self._square_rect(rook_from, board_rect).center(),
                            self._square_rect(rook_to, board_rect).center(),
                            rook_to, rook_piece, now, duration, True,
                        )
                if prior_position.is_capture(last_move):
                    cap_sq = last_move.to_square
                    if prior_position.is_en_passant(last_move):
                        cap_sq = chess.square(
                            chess.square_file(last_move.to_square),
                            chess.square_rank(last_move.from_square),
                        )
                    cap_piece = prior_position.piece_at(cap_sq)
                    if cap_piece is not None:
                        self._capture_animation = (cap_sq, cap_piece, now, 0.16)
                self._move_animation_timer.start()
        elif animate_move and self._last_move_stack_len - stack_len == 1 and self._last_board_snapshot.move_stack:
            # Smooth reverse slide when stepping back 1 ply in review.
            undone_move = self._last_board_snapshot.peek()
            piece_back = board.piece_at(undone_move.from_square)
            if piece_back is not None:
                self._move_animation = (
                    self._square_rect(undone_move.to_square, board_rect).center(),
                    self._square_rect(undone_move.from_square, board_rect).center(),
                    undone_move.from_square,
                    piece_back, now, 0.17, True,
                )
                self._move_animation_timer.start()

        self.board = board
        self.last_move = board.peek() if board.move_stack else None
        if animate_move or self._last_board_snapshot is None:
            self._last_board_snapshot = board.copy(stack=True)
        self._last_move_stack_len = stack_len
        self.orientation = orientation
        self.selected_square = selected_square
        self.interaction_color = interaction_color
        self.allow_premove = bool(allow_premove)
        self.interaction_enabled = bool(interaction_enabled)
        self.premove_targets = set(premove_targets or set())
        self.premove_chain = list(premove_chain or [])
        self.premove_squares = {sq for pair in self.premove_chain for sq in pair}
        self.annotation_arrows = list(annotation_arrows or [])
        if premove_targets is not None:
            self.legal_targets = set(premove_targets)
        elif selected_square is None:
            self.legal_targets = set()
        else:
            self.legal_targets = {
                move.to_square
                for move in board.legal_moves
                if move.from_square == selected_square
            }
        self.checked_king_square = (
            board.king(board.turn) if board.is_check() else None
        )
        self.update()

    @staticmethod
    def _castling_rook_squares(king_move: chess.Move) -> tuple[int, int]:
        rank = chess.square_rank(king_move.from_square)
        if chess.square_file(king_move.to_square) > chess.square_file(king_move.from_square):
            return chess.square(7, rank), chess.square(5, rank)
        return chess.square(0, rank), chess.square(3, rank)

    def _tick_move_animation(self):
        if (
            self._move_animation is None
            and self._secondary_move_animation is None
            and self._capture_animation is None
        ):
            self._move_animation_timer.stop()
            return

        now = time.monotonic()
        if self._move_animation is not None and now - self._move_animation[4] >= self._move_animation[5]:
            self._move_animation = None
        if self._secondary_move_animation is not None and now - self._secondary_move_animation[4] >= self._secondary_move_animation[5]:
            self._secondary_move_animation = None
        if self._capture_animation is not None and now - self._capture_animation[2] >= self._capture_animation[3]:
            self._capture_animation = None

        if (
            self._move_animation is None
            and self._secondary_move_animation is None
            and self._capture_animation is None
        ):
            self._move_animation_timer.stop()
        self.update()

    def _board_rect(self) -> QRectF:
        side = max(0.0, float(min(self.width(), self.height()) - 12))
        left = (self.width() - side) / 2.0
        top = (self.height() - side) / 2.0
        return QRectF(left, top, side, side)

    def _square_at_view(self, row: int, col: int) -> chess.Square:
        if self.orientation == chess.WHITE:
            rank, file_index = 7 - row, col
        else:
            rank, file_index = row, 7 - col
        return chess.square(file_index, rank)

    def _square_rect(self, square: chess.Square, board_rect: QRectF) -> QRectF:
        if self.orientation == chess.WHITE:
            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)
        else:
            row = chess.square_rank(square)
            col = 7 - chess.square_file(square)
        cell = board_rect.width() / 8.0
        return QRectF(
            board_rect.left() + col * cell,
            board_rect.top() + row * cell,
            cell,
            cell,
        )

    def _ensure_piece_cache(self, target_size: int) -> None:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        key = (target_size, round(dpr, 2))
        if self._scaled_piece_key == key:
            return
        self._scaled_piece_key = key
        self._scaled_piece_pixmaps = {}
        self._lifted_piece_pixmaps = {}
        for color in (chess.WHITE, chess.BLACK):
            for piece_type in (chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
                self._scaled_piece_pixmaps[(color, piece_type)] = render_piece_pixmap(
                    color, piece_type, target_size, dpr=dpr, lifted=False
                )
                self._lifted_piece_pixmaps[(color, piece_type)] = render_piece_pixmap(
                    color, piece_type, target_size, dpr=dpr, lifted=True
                )

    def _draw_piece(
        self,
        painter: QPainter,
        square_rect: QRectF,
        piece: chess.Piece,
        *,
        lifted: bool = False,
        scale_factor: float = 1.0,
    ):
        """Render a crisp vector Staunton piece (with optional lifted shadow)."""
        cell = square_rect.width()
        # Cache at ONE base size so drag/animation scaling never re-renders SVGs.
        target_size = max(16, int(round(cell * 0.92)))
        self._ensure_piece_cache(target_size)
        cache = self._lifted_piece_pixmaps if lifted else self._scaled_piece_pixmaps
        cached = cache.get((piece.color, piece.piece_type))
        if cached is None:
            cached = self._piece_pixmaps.get((piece.color, piece.piece_type))
        if cached is None:
            symbol = PIECE_SYMBOLS[(piece.color, piece.piece_type)]
            font = QFont("Segoe UI Symbol")
            font.setPixelSize(max(22, int(square_rect.width() * 0.76)))
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QPen(QColor("#11151B") if piece.color == chess.WHITE else QColor("#F7F8FA"), 2.8))
            painter.drawText(square_rect, Qt.AlignmentFlag.AlignCenter, symbol)
            return

        dpr = max(1.0, float(cached.devicePixelRatio()))
        draw_w = cached.width() / dpr
        draw_h = cached.height() / dpr
        if abs(scale_factor - 1.0) < 0.005:
            target_x = square_rect.center().x() - draw_w / 2.0
            target_y = square_rect.center().y() - draw_h / 2.0
            painter.drawPixmap(QPointF(target_x, target_y), cached)
            return
        scaled_w = draw_w * scale_factor
        scaled_h = draw_h * scale_factor
        dest = QRectF(
            square_rect.center().x() - scaled_w / 2.0,
            square_rect.center().y() - scaled_h / 2.0,
            scaled_w,
            scaled_h,
        )
        painter.drawPixmap(dest, cached, QRectF(cached.rect()))

    def _draw_direction_arrow(
        self, painter: QPainter, from_square: int, to_square: int,
        color: QColor, cell: float, line_scale: float = 0.105,
        head_scale: float = 0.30,
    ):
        """Draw a directional arrow from one board square to another."""
        board_rect = self._board_rect()
        start = self._square_rect(from_square, board_rect).center()
        end = self._square_rect(to_square, board_rect).center()
        if math.hypot(end.x() - start.x(), end.y() - start.y()) < 1:
            return
        width = max(2.2, cell * line_scale)
        casing = QColor(10, 14, 22, 165)
        points = [start, end]
        if self._is_knight_jump(from_square, to_square):
            # Horse-like L: two squares along the longer axis, then one across.
            ddx, ddy = end.x() - start.x(), end.y() - start.y()
            elbow = QPointF(end.x(), start.y()) if abs(ddx) > abs(ddy) else QPointF(start.x(), end.y())
            points = [start, elbow, end]
        # Trim start/tip along first/last segments.
        def unit(a: QPointF, b: QPointF):
            d = math.hypot(b.x() - a.x(), b.y() - a.y()) or 1.0
            return (b.x() - a.x()) / d, (b.y() - a.y()) / d
        sux, suy = unit(points[0], points[1])
        eux, euy = unit(points[-2], points[-1])
        points[0] = QPointF(points[0].x() + sux * cell * 0.17, points[0].y() + suy * cell * 0.17)
        head = cell * head_scale
        tip = QPointF(points[-1].x() - eux * cell * 0.16, points[-1].y() - euy * cell * 0.16)
        shaft_end = QPointF(tip.x() - eux * head * 0.80, tip.y() - euy * head * 0.80)
        points[-1] = shaft_end
        path = QPainterPath(points[0])
        for pt in points[1:]:
            path.lineTo(pt)
        px, py = -euy, eux
        base = QPointF(tip.x() - eux * head, tip.y() - euy * head)
        triangle = QPolygonF([
            tip,
            QPointF(base.x() + px * head * 0.55, base.y() + py * head * 0.55),
            QPointF(base.x() - px * head * 0.55, base.y() - py * head * 0.55),
        ])
        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(casing, width + 2.6, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(path)
        painter.setPen(QPen(casing, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(casing)
        painter.drawPolygon(triangle)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(path)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(triangle)
        painter.restore()

    @staticmethod
    def _is_knight_jump(from_square: int, to_square: int) -> bool:
        df = abs(chess.square_file(to_square) - chess.square_file(from_square))
        dr = abs(chess.square_rank(to_square) - chess.square_rank(from_square))
        return (df, dr) in ((1, 2), (2, 1))

    @staticmethod
    def _arrow_matches_piece_pattern(board: chess.Board, from_square: int, to_square: int) -> bool:
        """Right-drag arrows follow the movement pattern of the piece on the origin."""
        if from_square == to_square:
            return False
        piece = board.piece_at(from_square)
        if piece is None:
            return True
        df = chess.square_file(to_square) - chess.square_file(from_square)
        dr = chess.square_rank(to_square) - chess.square_rank(from_square)
        adf, adr = abs(df), abs(dr)
        kind = piece.piece_type
        if kind == chess.KNIGHT:
            return (adf, adr) in ((1, 2), (2, 1))
        if kind == chess.BISHOP:
            return adf == adr and adf > 0
        if kind == chess.ROOK:
            return df == 0 or dr == 0
        if kind == chess.QUEEN:
            return df == 0 or dr == 0 or adf == adr
        if kind == chess.KING:
            return max(adf, adr) == 1 or (
                dr == 0 and adf == 2 and chess.square_rank(from_square) in (0, 7)
            )
        forward = 1 if piece.color == chess.WHITE else -1
        start_rank = 1 if piece.color == chess.WHITE else 6
        return (
            (df == 0 and dr == forward)
            or (df == 0 and dr == 2 * forward and chess.square_rank(from_square) == start_rank)
            or (adf == 1 and dr == forward)
        )

    def _ensure_board_cache(self, board_rect: QRectF) -> QPixmap:
        """Render static 64 squares, seams, coordinates, and frame once per size."""
        dpr = max(1.0, float(self.devicePixelRatioF()))
        key = (self.width(), self.height(), bool(self.orientation), round(dpr, 2))
        if self._cached_board_pixmap is not None and self._cached_board_key == key:
            return self._cached_board_pixmap

        pixmap = QPixmap(int(round(self.width() * dpr)), int(round(self.height() * dpr)))
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(QColor("#080A10"))
        cache_painter = QPainter(pixmap)
        cache_painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cache_painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        cell = board_rect.width() / 8.0
        for row in range(8):
            for col in range(8):
                square = self._square_at_view(row, col)
                square_rect = QRectF(
                    board_rect.left() + col * cell,
                    board_rect.top() + row * cell,
                    cell,
                    cell,
                )
                is_dark = (
                    chess.square_file(square) + chess.square_rank(square)
                ) % 2 == 0
                background = self.DARK_SQUARE if is_dark else self.LIGHT_SQUARE
                cache_painter.fillRect(square_rect, background)

                seam = QColor(16, 24, 36, 95) if not is_dark else QColor(235, 240, 246, 75)
                cache_painter.setBrush(Qt.BrushStyle.NoBrush)
                cache_painter.setPen(QPen(seam, max(0.7, cell * 0.009)))
                cache_painter.drawRect(square_rect.adjusted(0.35, 0.35, -0.35, -0.35))

                coord = ""
                if col == 0:
                    coord = str(chess.square_rank(square) + 1)
                if row == 7:
                    file_text = chess.FILE_NAMES[chess.square_file(square)]
                    coord = f"{coord}{file_text}"
                if coord:
                    cache_painter.setFont(QFont("Segoe UI", max(7, int(cell * 0.105)), QFont.Weight.Bold))
                    cache_painter.setPen(QColor("#333C48") if not is_dark else QColor("#F0F3F6"))
                    cache_painter.drawText(
                        square_rect.adjusted(cell * 0.055, cell * 0.025,
                                             -cell * 0.045, -cell * 0.035),
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                        coord,
                    )

        cache_painter.setBrush(Qt.BrushStyle.NoBrush)
        cache_painter.setPen(QPen(QColor("#5C687A"), 1.25))
        cache_painter.drawRect(board_rect)
        cache_painter.end()

        self._cached_board_pixmap = pixmap
        self._cached_board_key = key
        return pixmap

    def paintEvent(self, event):  # noqa: N802 - Qt override name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        board_rect = self._board_rect()
        if board_rect.width() < 8:
            painter.fillRect(self.rect(), QColor("#080A10"))
            painter.end()
            return

        painter.drawPixmap(0, 0, self._ensure_board_cache(board_rect))

        cell = board_rect.width() / 8.0
        animating_squares: set[int] = set()
        if self._move_animation is not None:
            animating_squares.add(self._move_animation[2])
        if self._secondary_move_animation is not None:
            animating_squares.add(self._secondary_move_animation[2])

        for row in range(8):
            for col in range(8):
                square = self._square_at_view(row, col)
                square_rect = QRectF(
                    board_rect.left() + col * cell,
                    board_rect.top() + row * cell,
                    cell,
                    cell,
                )

                if self.last_move is not None and square in (self.last_move.from_square, self.last_move.to_square):
                    painter.fillRect(square_rect, QColor(240, 192, 48, 86))

                if square in self.premove_squares:
                    painter.fillRect(square_rect, QColor(235, 58, 78, 100))

                if square in self.marked_squares:
                    painter.fillRect(square_rect, QColor(248, 198, 42, 115))
                    painter.setPen(QPen(QColor(255, 214, 70, 220), max(1.2, cell * 0.018)))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(square_rect.adjusted(1.5, 1.5, -1.5, -1.5))

                if square == self.checked_king_square:
                    painter.setPen(QPen(QColor("#E02840"), max(2.8, cell * 0.05)))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(square_rect.adjusted(2.2, 2.2, -2.2, -2.2))
                elif square == self.selected_square:
                    painter.setPen(QPen(QColor("#E7B84B"), max(2.5, cell * 0.045)))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(square_rect.adjusted(2.2, 2.2, -2.2, -2.2))

                if self._dragging and square == self._drag_hover_square and square in self.legal_targets:
                    hover_color = QColor(255, 82, 104, 175) if square in self.premove_targets else QColor(65, 165, 255, 175)
                    painter.setPen(QPen(hover_color, max(2.4, cell * 0.04)))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(square_rect.adjusted(2.0, 2.0, -2.0, -2.0))

                if square in self.legal_targets:
                    target_color = QColor("#F04454") if square in self.premove_targets else QColor("#258BFF")
                    painter.setPen(QPen(target_color, max(2.0, cell * 0.03)))
                    piece_at_target = self.board.piece_at(square)
                    if piece_at_target:
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawEllipse(square_rect.adjusted(
                            cell * 0.09, cell * 0.09, -cell * 0.09, -cell * 0.09
                        ))
                    else:
                        painter.setBrush(target_color)
                        diameter = cell * 0.17
                        painter.drawEllipse(QRectF(
                            square_rect.center().x() - diameter / 2,
                            square_rect.center().y() - diameter / 2,
                            diameter,
                            diameter,
                        ))

                piece = self.board.piece_at(square)
                if (
                    piece
                    and square not in animating_squares
                    and not (self._dragging and square == self._pressed_square)
                ):
                    self._draw_piece(painter, square_rect, piece)

        if self._capture_animation is not None:
            cap_sq, cap_piece, cap_start, cap_dur = self._capture_animation
            cap_t = min(1.0, max(0.0, (time.monotonic() - cap_start) / cap_dur))
            if cap_t < 1.0:
                painter.save()
                painter.setOpacity(0.85 * (1.0 - cap_t))
                cap_rect = self._square_rect(cap_sq, board_rect)
                self._draw_piece(
                    painter, cap_rect, cap_piece, scale_factor=1.0 - 0.42 * cap_t
                )
                painter.restore()

        # Queued premove chain arrows (crimson-coral with step numbers when > 1).
        for idx, (pm_from, pm_to) in enumerate(self.premove_chain, start=1):
            self._draw_direction_arrow(painter, pm_from, pm_to, QColor(255, 68, 92, 238), cell)
            if len(self.premove_chain) > 1:
                dest_rect = self._square_rect(pm_to, board_rect)
                badge = QRectF(dest_rect.right() - cell * 0.28, dest_rect.top() + cell * 0.04, cell * 0.24, cell * 0.24)
                painter.setPen(QPen(QColor("#FFFFFF"), 1.0))
                painter.setBrush(QColor("#C81D32"))
                painter.drawEllipse(badge)
                painter.setFont(QFont("Segoe UI", max(7, int(cell * 0.12)), QFont.Weight.Bold))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(idx))

        # User annotations are yellow (Chess.com style); legal moves remain blue dots/rings.
        for arrow_from, arrow_to in self.annotation_arrows:
            self._draw_direction_arrow(painter, arrow_from, arrow_to, QColor(252, 198, 32, 238), cell)
        if self.best_move_arrow is not None:
            self._draw_direction_arrow(painter, self.best_move_arrow[0], self.best_move_arrow[1], QColor(46, 212, 165, 200), cell)

        if self._right_arrow_start is not None:
            arrow_end = self._square_from_position(self._right_arrow_position)
            if (
                arrow_end is not None
                and self._arrow_matches_piece_pattern(self.board, self._right_arrow_start, arrow_end)
            ):
                self._draw_direction_arrow(painter, self._right_arrow_start, arrow_end, QColor(252, 198, 32, 195), cell)

        for anim in (self._secondary_move_animation, self._move_animation):
            if anim is None:
                continue
            start_pt, end_pt, _dest_sq, moving_piece, started, duration, use_lift = anim
            linear = min(1.0, max(0.0, (time.monotonic() - started) / duration))
            eased = 1.0 - (1.0 - linear) ** 3
            cx = start_pt.x() + (end_pt.x() - start_pt.x()) * eased
            cy = start_pt.y() + (end_pt.y() - start_pt.y()) * eased
            lift_scale = (1.0 + 0.09 * math.sin(math.pi * linear)) if use_lift else 1.0
            animated_rect = QRectF(cx - cell * 0.50, cy - cell * 0.50, cell, cell)
            self._draw_piece(painter, animated_rect, moving_piece, lifted=use_lift, scale_factor=lift_scale)

        if self.move_badge is not None:
            badge_sq, badge_pix = self.move_badge
            if not badge_pix.isNull():
                dest_rect = self._square_rect(badge_sq, board_rect)
                dpr = max(1.0, float(badge_pix.devicePixelRatio()))
                diam = badge_pix.width() / dpr
                bx = dest_rect.right() - diam * 0.72
                by = dest_rect.top() - diam * 0.22
                bounds = board_rect.adjusted(1.5, 1.5, -1.5, -1.5)
                bx = max(bounds.left(), min(bx, bounds.right() - diam))
                by = max(bounds.top(), min(by, bounds.bottom() - diam))
                painter.drawPixmap(QPointF(bx, by), badge_pix)

        if self._dragging and self._pressed_square is not None:
            dragged = self.board.piece_at(self._pressed_square)
            if dragged is not None:
                drag_rect = QRectF(
                    self._drag_position.x() - cell * 0.50,
                    self._drag_position.y() - cell * 0.50 - 3.0,
                    cell,
                    cell,
                )
                self._draw_piece(painter, drag_rect, dragged, lifted=True, scale_factor=1.10)

        painter.end()

    def _square_from_position(self, position) -> chess.Square | None:
        board_rect = self._board_rect()
        if not board_rect.contains(position):
            return None
        cell = board_rect.width() / 8.0
        col = int((position.x() - board_rect.left()) / cell)
        row = int((position.y() - board_rect.top()) / cell)
        if not (0 <= row < 8 and 0 <= col < 8):
            return None
        return self._square_at_view(row, col)

    def mousePressEvent(self, event):  # noqa: N802 - Qt override name
        if event.button() == Qt.MouseButton.RightButton:
            square = self._square_from_position(event.position())
            if square is not None:
                self._right_arrow_start = square
                self._right_arrow_position = event.position()
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton:
            needs_redraw = False
            if self.marked_squares:
                self.marked_squares.clear()
                needs_redraw = True
            if self.annotation_arrows:
                self.annotation_arrows.clear()
                self.arrows_cleared.emit()
                needs_redraw = True
            if needs_redraw:
                self.update()
            square = self._square_from_position(event.position())
            if square is not None:
                self._pressed_square = square
                self._press_position = event.position()
                self._dragging = False
                self._drag_position = event.position()
                self._drag_target_position = event.position()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):  # noqa: N802 - Qt override name
        if self._right_arrow_start is not None and (event.buttons() & Qt.MouseButton.RightButton):
            self._right_arrow_position = event.position()
            hovered = self._square_from_position(event.position())
            if hovered != getattr(self, "_right_arrow_hover_square", None):
                self._right_arrow_hover_square = hovered
                self.update()
            event.accept()
            return
        if self._pressed_square is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            if not self._dragging:
                dx = event.position().x() - self._press_position.x()
                dy = event.position().y() - self._press_position.y()
                distance = (dx * dx + dy * dy) ** 0.5
                if distance >= QApplication.startDragDistance():
                    piece = self.board.piece_at(self._pressed_square)
                    allowed_color = self.interaction_color if self.allow_premove else self.board.turn
                    if self.interaction_enabled and piece is not None and piece.color == allowed_color:
                        self._dragging = True
                        if self._pressed_square != self.selected_square:
                            self.square_clicked.emit(self._pressed_square)
                        self._drag_position = event.position()
                        self._drag_target_position = event.position()
                        self._drag_hover_square = self._square_from_position(event.position())
                        self.update()
            if self._dragging:
                self._drag_position = event.position()
                self._drag_target_position = event.position()
                self._drag_hover_square = self._square_from_position(event.position())
                self.update()
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt override name
        if event.button() == Qt.MouseButton.RightButton and self._right_arrow_start is not None:
            origin = self._right_arrow_start
            destination = self._square_from_position(event.position())
            self._right_arrow_start = None
            self._right_arrow_hover_square = None
            if destination is not None and destination != origin:
                if self._arrow_matches_piece_pattern(self.board, origin, destination):
                    self.arrow_added.emit(origin, destination)
            elif destination == origin:
                if origin in self.marked_squares:
                    self.marked_squares.remove(origin)
                else:
                    self.marked_squares.add(origin)
            self.update()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._pressed_square is not None:
            origin = self._pressed_square
            destination = self._square_from_position(event.position())
            was_dragging = self._dragging
            self._pressed_square = None
            self._dragging = False
            self._drag_hover_square = None
            self._drag_target_position = event.position()
            if was_dragging:
                self._drop_release_point = QPointF(event.position())
            self.update()
            if (
                self._move_animation is None
                and self._secondary_move_animation is None
                and self._capture_animation is None
            ):
                self._move_animation_timer.stop()
            if was_dragging:
                if destination is not None and destination != origin:
                    self.piece_dropped.emit(origin, destination)
            elif destination is not None:
                self.square_clicked.emit(destination)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class MoveHistoryRow(QWidget):
    """Unboxed move-history line with selectable SAN buttons for game review."""

    move_selected = Signal(int)

    def __init__(
        self,
        move_number: int,
        white_san: str,
        black_san: str | None,
        white_after_ply: int,
        black_after_ply: int | None,
        latest_side: str | None = None,
        review_enabled: bool = False,
        selected_ply: int | None = None,
        white_meta: dict | None = None,
        black_meta: dict | None = None,
        result_label: str | None = None,
        parent=None,
        is_last_row: bool = False,
        white_classification: dict | None = None,
        black_classification: dict | None = None,
        compact: bool = False,
    ):
        super().__init__(parent)
        self.setObjectName("moveHistoryRow")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 2, 5, 12 if is_last_row else 2)
        layout.setSpacing(5)

        number = QLabel(f"{move_number}.")
        number.setFixedWidth(30)
        number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        number.setStyleSheet("color:#F04454; font-weight:800; font-size:10pt;")

        def move_display_text(san: str, meta: dict | None) -> str:
            if compact or not meta or meta.get("think_seconds") is None:
                return san
            elapsed = f"{float(meta['think_seconds']):.1f}s"
            if meta.get("clock_enabled"):
                remaining = format_clock(float(meta.get("clock_after", 0.0)), True)
                return f"{san}  ·  {elapsed}  ·  {remaining}"
            return f"{san}  ·  {elapsed}"

        white_text = move_display_text(white_san, white_meta)
        self.white_button = QPushButton(white_text)
        if white_meta and white_meta.get("think_seconds") is not None:
            self.white_button.setToolTip(
                f"AI think time: {float(white_meta['think_seconds']):.2f}s · "
                f"clock remaining: {format_clock(float(white_meta.get('clock_after', 0)), bool(white_meta.get('clock_enabled', True)))}"
            )
        self.white_button.setObjectName("historyMoveButton")
        self.white_button.setEnabled(review_enabled)
        self.white_button.setCursor(Qt.CursorShape.PointingHandCursor if review_enabled else Qt.CursorShape.ArrowCursor)
        self.white_button.setStyleSheet(
            "QPushButton#historyMoveButton { background:transparent; border:0; padding:4px 6px; "
            "text-align:left; color:#FFFFFF; font-weight:800; } "
            "QPushButton#historyMoveButton:hover { background:#3B1B27; border-radius:5px; }"
            if latest_side == "white" or selected_ply == white_after_ply else
            "QPushButton#historyMoveButton { background:transparent; border:0; padding:4px 6px; "
            "text-align:left; color:#E8EDF4; font-weight:600; } "
            "QPushButton#historyMoveButton:hover { background:#273244; border-radius:5px; }"
        )
        self.white_button.clicked.connect(lambda: self.move_selected.emit(white_after_ply))
        _mr_api = _move_review_api()
        if _mr_api is not None and white_classification is not None:
            self.white_button.setIcon(_mr_api.render_badge_icon(white_classification["kind"], 16))
            self.white_button.setIconSize(QSize(16, 16))
            wtip = self.white_button.toolTip()
            wtag = f"{white_classification['symbol']} {white_classification['label']} — {white_classification['reason']}"
            self.white_button.setToolTip(f"{wtag}\n{wtip}" if wtip else wtag)

        black_text = move_display_text(black_san or "—", black_meta)
        self.black_button = QPushButton(black_text)
        if black_meta and black_meta.get("think_seconds") is not None:
            self.black_button.setToolTip(
                f"AI think time: {float(black_meta['think_seconds']):.2f}s · "
                f"clock remaining: {format_clock(float(black_meta.get('clock_after', 0)), bool(black_meta.get('clock_enabled', True)))}"
            )
        self.black_button.setObjectName("historyMoveButton")
        self.black_button.setEnabled(review_enabled and black_after_ply is not None)
        self.black_button.setCursor(Qt.CursorShape.PointingHandCursor if self.black_button.isEnabled() else Qt.CursorShape.ArrowCursor)
        self.black_button.setStyleSheet(
            "QPushButton#historyMoveButton { background:transparent; border:0; padding:4px 6px; "
            "text-align:left; color:#FFFFFF; font-weight:800; } "
            "QPushButton#historyMoveButton:hover { background:#3B1B27; border-radius:5px; }"
            if latest_side == "black" or selected_ply == black_after_ply else
            "QPushButton#historyMoveButton { background:transparent; border:0; padding:4px 6px; "
            "text-align:left; color:#AEB8C6; font-weight:600; } "
            "QPushButton#historyMoveButton:hover { background:#273244; border-radius:5px; }"
        )
        if black_after_ply is not None:
            self.black_button.clicked.connect(lambda: self.move_selected.emit(black_after_ply))
            if _mr_api is not None and black_classification is not None:
                self.black_button.setIcon(_mr_api.render_badge_icon(black_classification["kind"], 16))
                self.black_button.setIconSize(QSize(16, 16))
                btip = self.black_button.toolTip()
                btag = f"{black_classification['symbol']} {black_classification['label']} — {black_classification['reason']}"
                self.black_button.setToolTip(f"{btag}\n{btip}" if btip else btag)

        layout.addWidget(number)
        layout.addWidget(self.white_button, 1)
        layout.addWidget(self.black_button, 1)
        if result_label:
            result_badge = QLabel(result_label)
            result_badge.setObjectName("historyResultBadge")
            result_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            result_badge.setStyleSheet(
                "QLabel#historyResultBadge { background:#651426; color:#FFE8EB; "
                "border:1px solid #F04454; border-radius:5px; padding:2px 6px; "
                "font-size:8pt; font-weight:800; }"
            )
            layout.addWidget(result_badge)
        self.setFixedHeight(44 if is_last_row else 32)


class BotWorker(QThread):
    """Run a deadline-bounded neural search away from the GUI thread."""

    move_found = Signal(int, object, float)
    error_found = Signal(int, str)

    def __init__(self, bot, board, level, game_id, think_time_seconds: float, *, self_play=False, clock_enabled=False):
        super().__init__()
        self.bot = bot
        self.board_copy = board
        self.level = level
        self.game_id = game_id
        self.self_play = bool(self_play)
        self.clock_enabled = bool(clock_enabled)
        floor_s = 0.015 if self.clock_enabled else 0.05
        self.think_time_seconds = max(floor_s, float(think_time_seconds))
        self._cancelled = threading.Event()

    def cancel(self):
        self._cancelled.set()

    def run(self):
        if self._cancelled.is_set():
            return
        try:
            search_started = time.monotonic()
            move = self.bot.choose_move(
                self.board_copy,
                self.level,
                time_limit_seconds=self.think_time_seconds,
                stop_event=self._cancelled,
                self_play=self.self_play,
            )
            if self._cancelled.is_set():
                return
            search_elapsed = max(0.0, time.monotonic() - search_started)
            # Avoid draining live chess clocks with artificial visual sleeps.
            if self.clock_enabled:
                minimum_ponder = 0.0 if self.self_play else min(0.08, self.think_time_seconds * 0.15)
            else:
                minimum_ponder = (
                    0.35 + 0.12 * int(self.level)
                    if self.self_play else 0.18
                )
            minimum_ponder = min(self.think_time_seconds, minimum_ponder)
            remaining_ponder = minimum_ponder - (time.monotonic() - search_started)
            if remaining_ponder > 0:
                self._cancelled.wait(remaining_ponder)
            if self._cancelled.is_set():
                return
            # A bot must never leave the application waiting on None while
            # legal moves exist. Use a legal fallback for any empty response.
            if move is None and not self.board_copy.is_game_over(claim_draw=False):
                move = next(iter(self.board_copy.legal_moves), None)
            if move is not None and move not in self.board_copy.legal_moves:
                move = next(iter(self.board_copy.legal_moves), None)
            if not self._cancelled.is_set():
                # Report the time spent deciding; do not count the visual pause.
                self.move_found.emit(self.game_id, move, search_elapsed)
        except Exception as exc:
            if not self._cancelled.is_set():
                self.error_found.emit(self.game_id, str(exc))


class NewGameDialog(QDialog):
    """Configure a human match or a self-playing match with separate AI levels."""

    def __init__(self, parent, current_color: chess.Color, current_level: int,
                 current_mode: str = "human", ai_levels: dict | None = None,
                 current_time_control: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle("New Match Setup")
        self.setMinimumWidth(410)
        self.setWindowFlags(
            Qt.WindowType.Dialog | Qt.WindowType.CustomizeWindowHint |
            Qt.WindowType.WindowTitleHint | Qt.WindowType.WindowCloseButtonHint
        )
        ai_levels = ai_levels or {chess.WHITE: 5, chess.BLACK: 7}
        current_time_control = current_time_control or {
            "base_seconds": 0, "increment_seconds": 0, "label": "Untimed"
        }
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)

        heading = QLabel("Configure Neural Chess")
        heading.setStyleSheet("font-size:17pt; font-weight:800; color:#FFFFFF;")
        layout.addWidget(heading)
        subtitle = QLabel("Choose match mode and engine strength.")
        subtitle.setObjectName("mutedText")
        layout.addWidget(subtitle)

        form = QFormLayout()
        form.setSpacing(12)
        self.form = form
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Human vs AI", "human")
        self.mode_combo.addItem("AI vs AI", "ai_vs_ai")
        self.mode_combo.setCurrentIndex(0 if current_mode == "human" else 1)

        self.color_combo = QComboBox()
        self.color_combo.addItems(["White", "Black"])
        self.color_combo.setCurrentText("White" if current_color == chess.WHITE else "Black")

        self.level_combo = QComboBox()
        self.level_combo.addItems([f"Level {n}" for n in range(1, 11)])
        self.level_combo.setCurrentText(f"Level {current_level}")

        self.white_ai_combo = QComboBox()
        self.white_ai_combo.addItems([f"Level {n}" for n in range(1, 11)])
        self.white_ai_combo.setCurrentText(f"Level {ai_levels.get(chess.WHITE, 5)}")

        self.black_ai_combo = QComboBox()
        self.black_ai_combo.addItems([f"Level {n}" for n in range(1, 11)])
        self.black_ai_combo.setCurrentText(f"Level {ai_levels.get(chess.BLACK, 7)}")

        self.time_control_combo = QComboBox()
        for label in TIME_CONTROL_PRESETS:
            self.time_control_combo.addItem(label, label)
        self.time_control_combo.addItem("Custom…", "custom")
        current_label = current_time_control.get("label", "Untimed")
        preset_index = self.time_control_combo.findData(current_label)
        if str(current_label).startswith("Custom"):
            self.time_control_combo.setCurrentIndex(self.time_control_combo.findData("custom"))
        elif preset_index >= 0:
            self.time_control_combo.setCurrentIndex(preset_index)
        else:
            self.time_control_combo.setCurrentIndex(0)

        saved_base = int(current_time_control.get("base_seconds", 300))
        if saved_base <= 0:
            saved_base = 300
        self.custom_minutes = QSpinBox()
        self.custom_minutes.setRange(0, 180)
        self.custom_minutes.setSuffix(" min")
        self.custom_minutes.setValue(saved_base // 60)
        self.custom_seconds = QSpinBox()
        self.custom_seconds.setRange(0, 59)
        self.custom_seconds.setSuffix(" sec")
        self.custom_seconds.setValue(saved_base % 60)
        self.custom_increment = QSpinBox()
        self.custom_increment.setRange(0, 60)
        self.custom_increment.setSuffix(" +sec")
        self.custom_increment.setValue(max(0, int(current_time_control.get("increment_seconds", 0))))
        self.custom_minutes.valueChanged.connect(self._ensure_nonzero_custom_clock)
        self.custom_seconds.valueChanged.connect(self._ensure_nonzero_custom_clock)
        self.custom_time_row = QWidget()
        custom_layout = QHBoxLayout(self.custom_time_row)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        custom_layout.setSpacing(6)
        custom_layout.addWidget(self.custom_minutes, 1)
        custom_layout.addWidget(self.custom_seconds, 1)
        custom_layout.addWidget(self.custom_increment, 1)

        form.addRow("Match mode", self.mode_combo)
        self.color_label = QLabel("Play as")
        self.level_label = QLabel("AI difficulty")
        self.white_label = QLabel("White AI level")
        self.black_label = QLabel("Black AI level")
        form.addRow("Time control", self.time_control_combo)
        form.addRow("Custom clock", self.custom_time_row)
        form.addRow(self.color_label, self.color_combo)
        form.addRow(self.level_label, self.level_combo)
        form.addRow(self.white_label, self.white_ai_combo)
        form.addRow(self.black_label, self.black_ai_combo)
        layout.addLayout(form)
        self.mode_combo.currentIndexChanged.connect(self._update_mode_visibility)
        self.time_control_combo.currentIndexChanged.connect(self._update_time_visibility)
        self._update_mode_visibility()
        self._update_time_visibility()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Start Match")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _ensure_nonzero_custom_clock(self):
        if self.custom_minutes.value() == 0 and self.custom_seconds.value() == 0:
            self.custom_seconds.setValue(10 if self.sender() is self.custom_minutes else 1)

    def _update_mode_visibility(self):
        is_ai = self.mode_combo.currentData() == "ai_vs_ai"
        self.form.setRowVisible(self.color_combo, not is_ai)
        self.form.setRowVisible(self.level_combo, not is_ai)
        self.form.setRowVisible(self.white_ai_combo, is_ai)
        self.form.setRowVisible(self.black_ai_combo, is_ai)
        self.adjustSize()

    def _update_time_visibility(self):
        self.form.setRowVisible(
            self.custom_time_row,
            self.time_control_combo.currentData() == "custom",
        )
        self.adjustSize()

    @property
    def selected_mode(self) -> str:
        return str(self.mode_combo.currentData())

    @property
    def selected_color(self) -> chess.Color:
        return chess.WHITE if self.color_combo.currentText() == "White" else chess.BLACK

    @property
    def selected_level(self) -> int:
        return int(self.level_combo.currentText().split()[-1])

    @property
    def selected_ai_levels(self) -> dict:
        return {
            chess.WHITE: int(self.white_ai_combo.currentText().split()[-1]),
            chess.BLACK: int(self.black_ai_combo.currentText().split()[-1]),
        }

    @property
    def selected_time_control(self) -> dict:
        selected = self.time_control_combo.currentData()
        if selected == "custom":
            minutes = self.custom_minutes.value()
            seconds = self.custom_seconds.value()
            total_base = max(1, minutes * 60 + seconds)
            increment = self.custom_increment.value()
            return {
                "base_seconds": total_base,
                "increment_seconds": increment,
                "label": format_custom_time_label(total_base, increment),
            }
        base, increment = TIME_CONTROL_PRESETS[str(selected)]
        return {
            "base_seconds": base,
            "increment_seconds": increment,
            "label": str(selected),
        }


class GameOverDialog(QDialog):
    """Minimal, branded result dialog with no platform icon or dialog logo."""

    def __init__(self, parent, title: str, detail: str):
        super().__init__(parent)
        self.setWindowTitle("Neural Chess — Match Result")
        self.setWindowFlags(
            Qt.WindowType.Dialog | Qt.WindowType.CustomizeWindowHint |
            Qt.WindowType.WindowTitleHint | Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)

        kicker = QLabel("MATCH COMPLETE")
        kicker.setStyleSheet("color:#F04454; font-size:9pt; font-weight:800; letter-spacing:2px;")
        layout.addWidget(kicker)

        result = QLabel(title.upper())
        result.setWordWrap(True)
        result.setStyleSheet("color:#FFFFFF; font-size:22pt; font-weight:900;")
        layout.addWidget(result)

        detail_label = QLabel(detail)
        detail_label.setWordWrap(True)
        detail_label.setStyleSheet("color:#B8C1CE; font-size:10pt;")
        layout.addWidget(detail_label)

        self.new_game_button = QPushButton("New Game")
        self.new_game_button.setObjectName("primaryButton")
        self.review_button = QPushButton("Review Game")
        self.close_button = QPushButton("Close")
        row = QHBoxLayout()
        row.addWidget(self.review_button, 1)
        row.addWidget(self.new_game_button, 1)
        row.addWidget(self.close_button, 1)
        layout.addSpacing(5)
        layout.addLayout(row)
        self.new_game_button.clicked.connect(self.accept)
        self.review_button.clicked.connect(lambda: self.done(2))
        self.close_button.clicked.connect(self.reject)


def apply_red_glow(widget: QWidget, blur: float = 22.0, alpha: int = 95):
    """Disabled CPU blur effect; obsidian borders carry panel contrast without lag."""
    del widget, blur, alpha


class EngineStatusDot(QWidget):
    """Lightweight custom-painted pulsing engine status dot (avoids CSS churn)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(14, 14)
        self._color = QColor("#E01E37")

    def set_color(self, color: QColor):
        self._color = color
        self.update()

    def paintEvent(self, event):  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        glow = QColor(self._color)
        glow.setAlpha(72)
        painter.setBrush(glow)
        painter.drawEllipse(QRectF(0.5, 0.5, 13.0, 13.0))
        painter.setBrush(self._color)
        painter.drawEllipse(QRectF(3.0, 3.0, 8.0, 8.0))
        painter.end()


class UltronCommentBanner(QWidget):
    """Obsidian machine-voice terminal banner; old text exits as new text enters."""

    comment_changed = Signal(str)

    def __init__(self, initial_text: str = "", parent=None):
        super().__init__(parent)
        self._text = str(initial_text)
        self._outgoing_text = ""
        self._anim_progress = 1.0
        self._anim_started = time.monotonic()
        self._anim_duration = 0.36
        self._refresh_rate_hz = 60.0
        self._anim_timer = QTimer(self)
        self._anim_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._anim_timer.setInterval(refresh_interval_ms(self._refresh_rate_hz))
        self._anim_timer.timeout.connect(self._tick_animation)
        self.setMinimumHeight(54)
        self.setMaximumHeight(70)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def set_refresh_rate(self, refresh_rate_hz: float):
        self._refresh_rate_hz = normalize_refresh_rate(refresh_rate_hz)
        self._anim_timer.setInterval(refresh_interval_ms(self._refresh_rate_hz))

    def text(self) -> str:
        return self._text

    def setText(self, text: str):
        updated = str(text)
        if updated == self._text and self._anim_progress >= 1.0:
            return
        self._outgoing_text = self._text if self._anim_progress >= 1.0 else self._text
        self._text = updated
        self._anim_progress = 0.0
        self._anim_started = time.monotonic()
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        self.update()
        self.comment_changed.emit(updated)

    def _tick_animation(self):
        elapsed = max(0.0, time.monotonic() - self._anim_started)
        self._anim_progress = min(1.0, elapsed / self._anim_duration)
        if self._anim_progress >= 1.0:
            self._anim_timer.stop()
        self.update()

    def paintEvent(self, event):  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        outer = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        t = self._anim_progress
        eased = t ** 3 * (t * (t * 6.0 - 15.0) + 10.0)
        flash = 1.0 - eased

        bg = QLinearGradient(outer.topLeft(), outer.bottomRight())
        bg.setColorAt(0.0, QColor("#0E0B12"))
        bg.setColorAt(0.5, QColor("#0B0E15"))
        bg.setColorAt(1.0, QColor("#07090E"))
        painter.setBrush(QBrush(bg))
        border_color = QColor(
            int(58 + 175 * flash),
            int(28 + 12 * flash),
            int(40 + 20 * flash),
        )
        painter.setPen(QPen(border_color, 1.2))
        painter.drawRoundedRect(outer, 9, 9)

        # Menacing razor-crimson bar on the left edge.
        bar = QRectF(1.0, 2.0, 5.0, max(1.0, self.height() - 4.0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(224, 30, 55, int(215 + 40 * flash)))
        painter.drawRoundedRect(bar, 2.5, 2.5)

        if self._text or self._outgoing_text:
            text_rect = outer.adjusted(12.0, 6.0, -10.0, -6.0)
            flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap
            painter.setFont(QFont("Consolas", 9, QFont.Weight.DemiBold))
            painter.setPen(QColor("#F3F6FB"))
            if self._outgoing_text and t < 0.55:
                exit_t = t / 0.55
                exit_e = exit_t * exit_t
                painter.save()
                painter.setOpacity(max(0.0, 1.0 - exit_e))
                painter.drawText(text_rect.translated(0.0, -exit_e * 16.0), flags, self._outgoing_text)
                painter.restore()
            if self._text:
                enter_t = max(0.0, (t - 0.15) / 0.85)
                enter_e = 1.0 - (1.0 - enter_t) ** 3
                painter.save()
                painter.setOpacity(enter_e)
                painter.drawText(text_rect.translated(0.0, (1.0 - enter_e) * 14.0), flags, self._text)
                painter.restore()
        painter.end()


class BoardCommentBubble(QWidget):
    """Pop-up speech bubble drawn beside the board in Board-Only mode."""

    def __init__(
        self,
        parent=None,
        *,
        tail_down: bool = True,
        border_color: str = "#E01E37",
        fixed_height: int = 112,
        retain_space: bool = False,
    ):
        super().__init__(parent)
        self._tail_down = bool(tail_down)
        self._border_color = QColor(border_color)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFixedHeight(fixed_height)
        sp = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        sp.setRetainSizeWhenHidden(bool(retain_space))
        self.setSizePolicy(sp)
        self._text = ""
        self._outgoing = ""
        self._started = time.monotonic()
        self._hiding_started: float | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.setInterval(3800)
        self._hide_timer.timeout.connect(self._begin_hide)
        self.setVisible(False)

    def show_comment(self, text: str):
        text = str(text)
        if not text:
            return
        was_visible = self.isVisible() and self._hiding_started is None
        self._outgoing = self._text if was_visible else ""
        self._text = text
        self._started = time.monotonic()
        self._hiding_started = None
        self.setVisible(True)
        self.raise_()
        self._timer.start()
        self._hide_timer.start()
        self.update()

    def hide_now(self):
        self._timer.stop()
        self._hide_timer.stop()
        self._hiding_started = None
        self.setVisible(False)

    def _begin_hide(self):
        self._hiding_started = time.monotonic()
        self._timer.start()

    def _tick(self):
        if self._hiding_started is not None and time.monotonic() - self._hiding_started >= 0.32:
            self.hide_now()
            return
        if self._hiding_started is None and time.monotonic() - self._started > 0.5:
            self._timer.stop()
        self.update()

    def paintEvent(self, event):  # noqa: N802
        del event
        if not self._text:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        t = min(1.0, (time.monotonic() - self._started) / 0.42)
        # Overshoot pop: 0.84 -> 1.03 -> 1.0
        if t < 0.7:
            scale = 0.84 + (1.03 - 0.84) * (t / 0.7)
        else:
            scale = 1.03 - 0.03 * ((t - 0.7) / 0.3)
        opacity = min(1.0, t * 2.2)
        if self._hiding_started is not None:
            h = min(1.0, (time.monotonic() - self._hiding_started) / 0.32)
            scale *= 1.0 - 0.14 * h
            opacity *= 1.0 - h
        painter.setOpacity(max(0.0, opacity))
        w = max(120.0, self.width() - 12.0)
        h_box = max(56.0, self.height() - 22.0)
        cx = self.width() / 2.0
        cy = (h_box / 2.0 + 4.0) if self._tail_down else (self.height() - h_box / 2.0 - 4.0)
        painter.translate(cx, cy)
        painter.scale(scale, scale)
        rect = QRectF(-w / 2.0, -h_box / 2.0, w, h_box)
        border = QColor(self._border_color)
        border.setAlpha(235)
        painter.setPen(QPen(border, 1.5))
        painter.setBrush(QColor(8, 13, 24, 240))
        painter.drawRoundedRect(rect, 13, 13)
        if self._tail_down:
            tail = QPolygonF([
                QPointF(-10, h_box / 2.0 - 0.5),
                QPointF(10, h_box / 2.0 - 0.5),
                QPointF(0, h_box / 2.0 + 11),
            ])
        else:
            tail = QPolygonF([
                QPointF(-10, -h_box / 2.0 + 0.5),
                QPointF(10, -h_box / 2.0 + 0.5),
                QPointF(0, -h_box / 2.0 - 11),
            ])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(tail)
        painter.setFont(QFont("Consolas", 8 if self.height() < 100 else 9, QFont.Weight.DemiBold))
        painter.setPen(QColor("#F1F5F9"))
        flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
        inner = rect.adjusted(12, 4, -12, -4)
        if self._outgoing and t < 0.5:
            painter.save()
            painter.setOpacity(max(0.0, opacity * (1.0 - t / 0.5)))
            painter.drawText(inner.translated(0, -t * 20.0), flags, self._outgoing)
            painter.restore()
        painter.drawText(inner.translated(0, (1.0 - min(1.0, t * 1.6)) * 10.0), flags, self._text)
        painter.end()


class AnimatedUltronBackground(QWidget):
    """Cached cybernetic obsidian-reactor backdrop with drifting ember sprites."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._phase = 0.0
        self._last_frame_time = time.monotonic()
        self._refresh_rate_hz = 60.0
        self._cached_backdrop: QPixmap | None = None
        self._cached_size: tuple[int, int] | None = None
        self._ember_sprite = self._build_radial_sprite(44, (255, 76, 92), (185, 16, 36))
        self._cyan_sprite = self._build_radial_sprite(44, (56, 189, 248), (14, 116, 190))
        self._aura_sprite = self._build_radial_sprite(140, (210, 22, 46), (95, 6, 20))
        self._cyan_aura = self._build_radial_sprite(140, (56, 189, 248), (15, 45, 95))
        rng = random.Random(20261225)
        self._sparks = [
            (
                rng.random(),
                rng.random(),
                0.045 + rng.random() * 0.085,
                0.35 + rng.random() * 0.65,
                rng.random() * math.tau,
            )
            for _ in range(22)
        ]
        self.setObjectName("appRoot")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(max(22, min(33, refresh_interval_ms(self._refresh_rate_hz))))
        self._timer.timeout.connect(self._advance)
        self._timer.start()

    @staticmethod
    def _build_radial_sprite(size: int, core_rgb: tuple[int, int, int], edge_rgb: tuple[int, int, int]) -> QPixmap:
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        center = QPointF(size / 2.0, size / 2.0)
        grad = QRadialGradient(center, size / 2.0)
        grad.setColorAt(0.0, QColor(*core_rgb, 195))
        grad.setColorAt(0.35, QColor(*edge_rgb, 92))
        grad.setColorAt(1.0, QColor(*edge_rgb, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawEllipse(pix.rect())
        p.end()
        return pix

    def set_refresh_rate(self, refresh_rate_hz: float):
        """Adapt scan cadence without overloading the UI thread."""
        self._refresh_rate_hz = normalize_refresh_rate(refresh_rate_hz)
        self._timer.setInterval(max(22, min(33, refresh_interval_ms(self._refresh_rate_hz))))

    def resizeEvent(self, event):  # noqa: N802
        self._cached_backdrop = None
        super().resizeEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._timer.isActive():
            self._last_frame_time = time.monotonic()
            self._timer.start()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def _advance(self):
        now = time.monotonic()
        elapsed = max(0.0, min(0.1, now - self._last_frame_time))
        self._last_frame_time = now
        self._phase = (self._phase + elapsed * 0.14) % 1.0
        self.update()

    def _ensure_backdrop(self) -> QPixmap:
        w, h = max(1, self.width()), max(1, self.height())
        if self._cached_backdrop is not None and self._cached_size == (w, h):
            return self._cached_backdrop

        pixmap = QPixmap(w, h)
        p = QPainter(pixmap)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        base = QLinearGradient(0, 0, w, h)
        base.setColorAt(0.0, QColor("#060D1E"))
        base.setColorAt(0.35, QColor("#0C1A36"))
        base.setColorAt(0.68, QColor("#112447"))
        base.setColorAt(1.0, QColor("#071022"))
        p.fillRect(pixmap.rect(), QBrush(base))

        # Subtle blueprint neural-tensor grid.
        p.setPen(QPen(QColor(56, 189, 248, 18), 1.0))
        for x in range(0, w, 48):
            p.drawLine(x, 0, x, h)
        for y in range(0, h, 48):
            p.drawLine(0, y, w, y)

        # Ambient cyan-indigo and coral glows behind board and side cards.
        for cx, cy, rad, col in (
            (0.36, 0.52, 0.45, QColor(56, 189, 248, 68)),
            (0.86, 0.25, 0.34, QColor(240, 68, 84, 48)),
            (0.06, 0.12, 0.30, QColor(99, 102, 241, 58)),
            (0.92, 0.90, 0.32, QColor(56, 189, 248, 52)),
        ):
            vignette = QRadialGradient(QPointF(w * cx, h * cy), max(w, h) * rad)
            vignette.setColorAt(0.0, col)
            vignette.setColorAt(1.0, QColor(7, 16, 34, 0))
            p.fillRect(pixmap.rect(), QBrush(vignette))

        # Cached neural constellation nodes & glowing synaptic lines.
        const_rng = random.Random(42)
        nodes = [
            (const_rng.uniform(12, max(24, w - 12)), const_rng.uniform(12, max(24, h - 12)), const_rng.random() > 0.32)
            for _ in range(44)
        ]
        for i in range(len(nodes)):
            x1, y1, c1 = nodes[i]
            for j in range(i + 1, len(nodes)):
                x2, y2, _ = nodes[j]
                d = math.hypot(x2 - x1, y2 - y1)
                if d < 170:
                    alpha = int(max(12, (1.0 - d / 170.0) * 95))
                    col = QColor(56, 189, 248, alpha) if c1 else QColor(240, 68, 84, alpha)
                    p.setPen(QPen(col, 1.1))
                    p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        for nx, ny, is_cyan in nodes:
            glow = QRadialGradient(QPointF(nx, ny), 10)
            base_c = QColor(56, 189, 248, 175) if is_cyan else QColor(240, 68, 84, 155)
            edge_c = QColor(56, 189, 248, 0) if is_cyan else QColor(240, 68, 84, 0)
            glow.setColorAt(0.0, base_c)
            glow.setColorAt(1.0, edge_c)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(glow)
            p.drawEllipse(QPointF(nx, ny), 10, 10)
            p.setBrush(QColor("#E0F2FE") if is_cyan else QColor("#FFE4E6"))
            p.drawEllipse(QPointF(nx, ny), 2.4, 2.4)

        # Crisp thin cyber-cyan perimeter frame.
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(56, 189, 248, 95), 1.4))
        p.drawRect(6, 6, max(1, w - 13), max(1, h - 13))
        p.end()

        self._cached_backdrop = pixmap
        self._cached_size = (w, h)
        return pixmap

    def paintEvent(self, event):  # noqa: N802
        del event
        painter = QPainter(self)
        w, h = max(1, self.width()), max(1, self.height())
        painter.drawPixmap(0, 0, self._ensure_backdrop())

        phase_tau = self._phase * math.tau
        # Alternating cyan/coral corner node pulses.
        for idx, (nx, ny) in enumerate(((6, 6), (w - 6, 6), (6, h - 6), (w - 6, h - 6))):
            pulse = 0.34 + 0.36 * math.sin(phase_tau * 2.0 + idx * 1.4)
            painter.setOpacity(pulse)
            sprite = self._cyan_aura if idx % 2 == 0 else self._aura_sprite
            painter.drawPixmap(int(nx - 70), int(ny - 70), sprite)

        # Drifting cyan & coral neural sparks along outer gutters.
        for s_idx, (sx, sy, speed, scale, offset) in enumerate(self._sparks):
            py = ((sy - self._phase * speed * 10.0) % 1.0) * h
            px = (sx * w) + math.sin(phase_tau + offset) * 14.0
            if 110 < px < w - 110 and 95 < py < h - 95:
                continue
            painter.setOpacity(0.30 + 0.42 * (0.5 + 0.5 * math.sin(phase_tau * 2.0 + offset)))
            size = int(round(36 * scale))
            sprite = self._cyan_sprite if s_idx % 2 == 0 else self._ember_sprite
            painter.drawPixmap(QRectF(px - size / 2.0, py - size / 2.0, size, size), sprite, QRectF(sprite.rect()))

        painter.setOpacity(1.0)
        # Dual counter-flowing cyan (top) & coral (bottom) perimeter conduits.
        scan_x = self._phase * w
        rev_x = (1.0 - self._phase) * w
        beam_w = max(140.0, w * 0.24)
        for y, cx, rgb in ((6.0, scan_x, (56, 189, 248)), (float(h - 7), rev_x, (245, 62, 88))):
            grad = QLinearGradient(cx - beam_w, y, cx + beam_w, y)
            grad.setColorAt(0.0, QColor(*rgb, 0))
            grad.setColorAt(0.5, QColor(*rgb, 215))
            grad.setColorAt(1.0, QColor(*rgb, 0))
            painter.setPen(QPen(QBrush(grad), 2.2))
            painter.drawLine(QPointF(max(6.0, cx - beam_w), y), QPointF(min(w - 6.0, cx + beam_w), y))
        painter.end()


class UltronIntroOverlay(QWidget):
    """Animated app-logo intro that shrinks and glides into the header banner."""

    def __init__(self, parent_window: "MainWindow", on_finished=None):
        super().__init__(parent_window)
        self._window = parent_window
        self._on_finished = on_finished
        self._duration = 4.0
        self._started = time.monotonic()
        self._finished = False
        sounds = getattr(parent_window, "sounds", None)
        if sounds is not None:
            try:
                sounds.play_intro()
            except Exception:
                pass
        self._icon_pix = QPixmap(str(resolve_app_path("assets/neural_chess_icon.png")))
        self._banner_pix = QPixmap(str(resolve_app_path("assets/neural_chess_header_art.png")))
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setGeometry(parent_window.rect())
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(refresh_interval_ms(parent_window._refresh_rate_hz))
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self.show()
        self.raise_()

    def _finish(self):
        if self._finished:
            return
        self._finished = True
        self._timer.stop()
        self.hide()
        if self._on_finished is not None:
            self._on_finished()
        self.deleteLater()

    def _tick(self):
        if time.monotonic() - self._started >= self._duration:
            self._finish()
            return
        self.update()

    def mousePressEvent(self, event):  # noqa: N802
        event.accept()
        self._finish()

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Space, Qt.Key.Key_Return):
            event.accept()
            self._finish()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        p = min(1.0, max(0.0, (time.monotonic() - self._started) / self._duration))
        w, h = max(1, self.width()), max(1, self.height())
        center = QPointF(w / 2.0, h / 2.0)

        if p < 0.62:
            t_in = min(1.0, p / 0.30)
            e_in = 1.0 - (1.0 - t_in) ** 3
            curtain_alpha = 248
            logo_center = center
            logo_size = 165.0 + 51.0 * e_in
            icon_alpha = min(1.0, t_in * 1.4)
            banner_alpha = 0.0
            text_alpha = min(1.0, max(0.0, (t_in - 0.15) / 0.5))
        else:
            t_move = (p - 0.62) / 0.38
            e_move = t_move ** 3 * (t_move * (t_move * 6.0 - 15.0) + 10.0)
            curtain_alpha = int(round(248 * (1.0 - e_move ** 1.35)))
            banner_widget = getattr(self._window, "banner_art", None)
            if banner_widget is not None and banner_widget.width() > 0 and banner_widget.height() > 0:
                tl = banner_widget.mapTo(self._window, QPoint(0, 0))
                target_rect = QRectF(tl.x(), tl.y(), banner_widget.width(), banner_widget.height())
            else:
                target_rect = QRectF(w * 0.42, 28.0, 260.0, 68.0)
            target_center = target_rect.center()
            logo_center = QPointF(
                center.x() + (target_center.x() - center.x()) * e_move,
                center.y() + (target_center.y() - center.y()) * e_move,
            )
            end_size = max(48.0, min(68.0, target_rect.height()))
            logo_size = 216.0 + (end_size - 216.0) * e_move
            banner_alpha = max(0.0, min(1.0, (t_move - 0.60) / 0.40))
            icon_alpha = 1.0 - banner_alpha * 0.85
            text_alpha = max(0.0, 1.0 - t_move * 3.2)

        painter.fillRect(self.rect(), QColor(4, 5, 9, curtain_alpha))

        # Crimson pulse ring & core glow behind logo.
        glow_r = logo_size * 0.95
        glow = QRadialGradient(logo_center, glow_r)
        glow.setColorAt(0.0, QColor(224, 30, 55, int(130 * icon_alpha)))
        glow.setColorAt(0.55, QColor(140, 12, 32, int(65 * icon_alpha)))
        glow.setColorAt(1.0, QColor(10, 4, 8, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(logo_center, glow_r, glow_r)

        if p < 0.62:
            # Animated Neural Network topology rings & synaptic data pulses.
            elapsed = time.monotonic() - self._started
            inner_r = logo_size * 0.68
            outer_r = logo_size * 0.94
            inner_nodes = [
                QPointF(
                    logo_center.x() + inner_r * math.cos(elapsed * 0.55 + k * math.tau / 8.0),
                    logo_center.y() + inner_r * math.sin(elapsed * 0.55 + k * math.tau / 8.0),
                )
                for k in range(8)
            ]
            outer_nodes = [
                QPointF(
                    logo_center.x() + outer_r * math.cos(-elapsed * 0.35 + k * math.tau / 12.0),
                    logo_center.y() + outer_r * math.sin(-elapsed * 0.35 + k * math.tau / 12.0),
                )
                for k in range(12)
            ]
            for oi, op in enumerate(outer_nodes):
                for offset in (0, 1, 2):
                    ip = inner_nodes[(oi + offset) % 8]
                    is_cyan = (oi + offset) % 2 == 0
                    line_color = QColor(56, 189, 248, int(85 * icon_alpha)) if is_cyan else QColor(240, 68, 84, int(75 * icon_alpha))
                    painter.setPen(QPen(line_color, 1.25))
                    painter.drawLine(op, ip)
                    pulse_t = (elapsed * 1.15 + oi * 0.19 + offset * 0.33) % 1.0
                    px = op.x() + (ip.x() - op.x()) * pulse_t
                    py = op.y() + (ip.y() - op.y()) * pulse_t
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(186, 230, 253, int(215 * icon_alpha)) if is_cyan else QColor(255, 160, 170, int(205 * icon_alpha)))
                    painter.drawEllipse(QPointF(px, py), 2.3, 2.3)
            for node_pt in outer_nodes:
                painter.setPen(QPen(QColor(56, 189, 248, int(190 * icon_alpha)), 1.2))
                painter.setBrush(QColor(10, 22, 38, int(220 * icon_alpha)))
                painter.drawEllipse(node_pt, 4.5, 4.5)
            for node_pt in inner_nodes:
                painter.setPen(QPen(QColor(240, 68, 84, int(215 * icon_alpha)), 1.4))
                painter.setBrush(QColor(38, 12, 22, int(230 * icon_alpha)))
                painter.drawEllipse(node_pt, 5.2, 5.2)
            painter.setPen(Qt.PenStyle.NoPen)

        if not self._icon_pix.isNull() and icon_alpha > 0.01:
            painter.save()
            painter.setOpacity(icon_alpha)
            icon_rect = QRectF(
                logo_center.x() - logo_size / 2.0,
                logo_center.y() - logo_size / 2.0,
                logo_size,
                logo_size,
            )
            painter.drawPixmap(icon_rect, self._icon_pix, QRectF(self._icon_pix.rect()))
            painter.restore()

        if not self._banner_pix.isNull() and banner_alpha > 0.01:
            painter.save()
            painter.setOpacity(banner_alpha)
            bw = min(450.0, max(180.0, logo_size * 5.8))
            bh = min(68.0, logo_size)
            banner_rect = QRectF(
                logo_center.x() - bw / 2.0,
                logo_center.y() - bh / 2.0,
                bw,
                bh,
            )
            painter.drawPixmap(banner_rect, self._banner_pix, QRectF(self._banner_pix.rect()))
            painter.restore()

        if text_alpha > 0.01:
            painter.save()
            painter.setOpacity(text_alpha)
            painter.setFont(QFont("Segoe UI", 22, QFont.Weight.Black))
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(
                QRectF(0, center.y() + 124, w, 38),
                Qt.AlignmentFlag.AlignCenter,
                "NEURAL CHESS",
            )
            painter.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
            painter.setPen(QColor("#38BDF8"))
            status_text = (
                "18-PLANE BOARD TENSOR ENCODER · READY" if p < 0.22 else
                "LOADING DEEP RESIDUAL POLICY NETWORK..." if p < 0.44 else "NEURAL CHESS AI · ONLINE"
            )
            painter.drawText(
                QRectF(0, center.y() + 162, w, 24),
                Qt.AlignmentFlag.AlignCenter,
                status_text,
            )
            painter.restore()
        painter.end()


class SavedMemoryDialog(QDialog):
    """Browse saved games, load them into review, copy or export PGN."""

    _CARD_SELECTED_STYLE = (
        "QFrame { background:#15233D; border:1px solid #38BDF8; "
        "border-left:4px solid #38BDF8; border-radius:9px; }"
    )
    _CARD_NORMAL_STYLE = (
        "QFrame { background:#0D1424; border:1px solid #1E2E48; border-radius:9px; }"
    )

    def __init__(self, window: "MainWindow"):
        super().__init__(window)
        self._window = window
        self._store: GameMemoryStore = window.game_memory
        self._records: list[dict] = []
        self._parsed_meta: list[dict] = []
        self._card_frames: list[QFrame] = []
        self.setWindowTitle("Neural Chess — Saved Memory")
        self.setObjectName("savedMemoryDialog")
        self.resize(980, 620)
        self.setStyleSheet("""
            QDialog#savedMemoryDialog {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:1,
                    stop:0 #080D1A, stop:0.55 #0E172A, stop:1 #09101E);
                border: 1px solid #26364F;
                font-family: "Segoe UI";
            }
            QLabel#memoryTitle { color: #FFFFFF; font-size: 16pt; font-weight: 800; letter-spacing: 1px; }
            QLabel#memorySub { color: #8FA3BF; font-size: 9.5pt; }
            QLabel#pillCount {
                background: #13223A; color: #38BDF8; border: 1px solid #26486E;
                border-radius: 12px; padding: 4px 12px; font-size: 8.5pt; font-weight: 800;
            }
            QFrame#leftPane, QFrame#rightPane {
                background: #0A101D; border: 1px solid #1E2E48; border-radius: 12px;
            }
            QFrame#summaryBar {
                background: #101A2E; border: 1px solid #243857; border-radius: 9px;
            }
            QFrame#matchDocBox {
                background: #070B14; border: 1px solid #1C2C46; border-radius: 9px;
            }
            QListWidget#memoryCardList {
                background: transparent; border: 0; outline: 0;
            }
            QListWidget#memoryCardList::item {
                background: transparent; border: 0; padding: 3px 0px;
            }
            QListWidget#memoryCardList::item:selected {
                background: transparent;
            }
            QTextBrowser#memoryMovesView {
                background: transparent; border: 0; color: #F1F5F9;
            }
            QScrollBar:vertical {
                background: #090F1D; width: 8px; margin: 2px; border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #223552; min-height: 24px; border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover { background: #38BDF8; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
            QDialog#savedMemoryDialog QPushButton {
                background: #152035; color: #E2EAF6; border: 1px solid #2C3F5E;
                border-radius: 8px; padding: 8px 14px; font-size: 9.5pt; font-weight: 700;
            }
            QDialog#savedMemoryDialog QPushButton:hover {
                background: #1E2E4B; border-color: #38BDF8;
            }
            QDialog#savedMemoryDialog QPushButton:disabled {
                color: #4D5E78; background: #0E1524; border-color: #1B273B;
            }
            QDialog#savedMemoryDialog QPushButton#primaryButton {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #B91C34, stop:1 #E11D48);
                border-color: #F43F5E; color: #FFFFFF;
            }
            QDialog#savedMemoryDialog QPushButton#primaryButton:hover {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #CE223D, stop:1 #F43F5E);
            }
            QDialog#savedMemoryDialog QPushButton#dangerButton {
                background: #3B1220; border-color: #9F243B; color: #FECDD3;
            }
            QDialog#savedMemoryDialog QPushButton#dangerButton:hover {
                background: #52182C; border-color: #F43F5E;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        hdr = QHBoxLayout()
        tcol = QVBoxLayout()
        tcol.setSpacing(2)
        title = QLabel("SAVED MEMORY")
        title.setObjectName("memoryTitle")
        hint = QLabel(
            "Every finished game is archived here. Load any match to review, copy, or share its PGN."
        )
        hint.setObjectName("memorySub")
        hint.setWordWrap(True)
        tcol.addWidget(title)
        tcol.addWidget(hint)
        hdr.addLayout(tcol, 1)
        self.count_pill = QLabel("0 ARCHIVED MATCHES")
        self.count_pill.setObjectName("pillCount")
        hdr.addWidget(self.count_pill, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(hdr)

        body = QHBoxLayout()
        body.setSpacing(14)

        left_pane = QFrame()
        left_pane.setObjectName("leftPane")
        left_layout = QVBoxLayout(left_pane)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)
        left_hdr = QLabel("MATCH ARCHIVE")
        left_hdr.setStyleSheet(
            "color:#7D94B4; font-size:8pt; font-weight:800; letter-spacing:1.2px; padding:2px 4px;"
        )
        left_layout.addWidget(left_hdr)
        self.game_list = QListWidget()
        self.game_list.setObjectName("memoryCardList")
        self.game_list.setMinimumWidth(390)
        self.game_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.game_list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.game_list.setSpacing(2)
        left_layout.addWidget(self.game_list, 1)
        body.addWidget(left_pane, 5)

        right_pane = QFrame()
        right_pane.setObjectName("rightPane")
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(10)

        summary_bar = QFrame()
        summary_bar.setObjectName("summaryBar")
        summary_layout = QHBoxLayout(summary_bar)
        summary_layout.setContentsMargins(12, 8, 12, 8)
        summary_layout.setSpacing(10)

        def _make_summary_col(caption: str, color: str) -> QLabel:
            col = QVBoxLayout()
            col.setSpacing(1)
            kl = QLabel(caption)
            kl.setStyleSheet(
                "color:#64748B; font-size:7.2pt; font-weight:800; letter-spacing:1px; border:0;"
            )
            vl = QLabel("—")
            vl.setStyleSheet(f"color:{color}; font-size:8.6pt; font-weight:700; border:0;")
            vl.setWordWrap(False)
            col.addWidget(kl)
            col.addWidget(vl)
            summary_layout.addLayout(col, 1)
            return vl

        self.summary_white_value = _make_summary_col("WHITE", "#F8FAFC")
        self.summary_black_value = _make_summary_col("BLACK", "#F8FAFC")
        self.summary_result_value = _make_summary_col("RESULT", "#CBD5E1")
        self.summary_time_value = _make_summary_col("TIME", "#38BDF8")
        right_layout.addWidget(summary_bar)

        doc_box = QFrame()
        doc_box.setObjectName("matchDocBox")
        doc_layout = QVBoxLayout(doc_box)
        doc_layout.setContentsMargins(18, 14, 14, 12)
        doc_layout.setSpacing(6)

        self.event_heading_label = QLabel("No Saved Matches")
        self.event_heading_label.setStyleSheet(
            "color:#F8FAFC; font-size:14pt; font-weight:800; border:0; background:transparent;"
        )
        self.event_heading_label.setWordWrap(True)
        doc_layout.addWidget(self.event_heading_label)

        sub_hdr = QHBoxLayout()
        self.site_subheading_label = QLabel("Site: —")
        self.site_subheading_label.setStyleSheet(
            "color:#7DD3FC; font-size:9pt; font-weight:600; border:0; background:transparent;"
        )
        self.date_subheading_label = QLabel("Date: —")
        self.date_subheading_label.setStyleSheet(
            "color:#94A3B8; font-size:9pt; font-weight:600; border:0; background:transparent;"
        )
        sub_hdr.addWidget(self.site_subheading_label)
        sub_hdr.addStretch(1)
        sub_hdr.addWidget(self.date_subheading_label)
        doc_layout.addLayout(sub_hdr)

        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet("background:#1E2E48; border:0;")
        doc_layout.addWidget(divider)

        self.pgn_view = QTextBrowser()
        self.pgn_view.setObjectName("memoryMovesView")
        self.pgn_view.setOpenExternalLinks(False)
        self.pgn_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pgn_view.setFont(QFont("Consolas", 10))
        doc_layout.addWidget(self.pgn_view, 1)
        right_layout.addWidget(doc_box, 1)
        body.addWidget(right_pane, 6)
        layout.addLayout(body, 1)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.load_button = QPushButton("Load into Review")
        self.load_button.setObjectName("primaryButton")
        self.import_button = QPushButton("Import PGN…")
        self.copy_button = QPushButton("Copy PGN")
        self.export_button = QPushButton("Export / Share PGN…")
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("dangerButton")
        self.close_button = QPushButton("Close")
        for b in (
            self.load_button, self.import_button, self.copy_button,
            self.export_button, self.delete_button, self.close_button,
        ):
            b.setFixedHeight(38)
            row.addWidget(b)
        layout.addLayout(row)

        self.game_list.currentRowChanged.connect(self._on_row_changed)
        self.load_button.clicked.connect(self._load)
        self.import_button.clicked.connect(self._import)
        self.copy_button.clicked.connect(self._copy)
        self.export_button.clicked.connect(self._export)
        self.delete_button.clicked.connect(self._delete)
        self.close_button.clicked.connect(self.accept)
        self._reload()

    @staticmethod
    def _result_badge_style(result: str) -> tuple[str, str, str, str, str]:
        if result == "1-0":
            return "1-0 · WHITE", "#0D2F24", "#10B981", "#D1FAE5", "1-0 (White Wins)"
        if result == "0-1":
            return "0-1 · BLACK", "#3D1322", "#F43F5E", "#FFE4E6", "0-1 (Black Wins)"
        if result == "1/2-1/2":
            return "½-½ · DRAW", "#33260C", "#F59E0B", "#FEF3C7", "½-½ (Draw)"
        return result or "*", "#1E293B", "#475569", "#CBD5E1", result or "*"

    @staticmethod
    def _parse_record_meta(rec: dict) -> dict:
        pgn_text = str(rec.get("pgn", ""))
        headers: dict[str, str] = {}
        turn_lines: list[tuple[int, str, str]] = []
        game = chess.pgn.read_game(io.StringIO(pgn_text)) if pgn_text else None
        if game is not None:
            headers = dict(game.headers)
            board = game.board()
            sans: list[str] = []
            for mv in game.mainline_moves():
                sans.append(board.san(mv))
                board.push(mv)
            for idx in range(0, len(sans), 2):
                w_san = sans[idx]
                b_san = sans[idx + 1] if idx + 1 < len(sans) else ""
                turn_lines.append((idx // 2 + 1, w_san, b_san))
        analysis = rec.get("analysis")
        analysed = isinstance(analysis, dict) and bool(analysis.get("scores"))
        return {
            "event": headers.get("Event") or "Neural Chess Match",
            "site": headers.get("Site") or "Neural Chess Desktop",
            "date": headers.get("Date") or str(rec.get("timestamp", "—")).split(" ")[0],
            "time_control": headers.get("TimeControl") or "Untimed",
            "white": str(rec.get("white") or headers.get("White") or "White"),
            "black": str(rec.get("black") or headers.get("Black") or "Black"),
            "result": str(rec.get("result") or headers.get("Result") or "*"),
            "mode": str(rec.get("mode") or headers.get("Mode") or "Match"),
            "plies": int(rec.get("moves", 0) or 0),
            "timestamp": str(rec.get("timestamp", "")),
            "analysed": analysed,
            "turn_lines": turn_lines,
        }

    @staticmethod
    def _shorten_player(name: str, max_len: int = 22) -> str:
        return name if len(name) <= max_len else name[: max_len - 1].rstrip() + "…"

    def _build_card_widget(self, meta: dict, selected: bool) -> QFrame:
        card = QFrame()
        card.setFixedHeight(74)
        card.setStyleSheet(self._CARD_SELECTED_STYLE if selected else self._CARD_NORMAL_STYLE)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 9, 12, 9)
        cl.setSpacing(6)

        badge_text, rbg, rbd, rfg, _ = self._result_badge_style(meta["result"])
        r1 = QHBoxLayout()
        r1.setSpacing(8)
        players_label = QLabel(
            f"{self._shorten_player(meta['white'], 20)} vs {self._shorten_player(meta['black'], 20)}"
        )
        players_label.setStyleSheet(
            "color:#F1F5F9; font-size:9.1pt; font-weight:700; border:0; background:transparent;"
        )
        res_badge = QLabel(badge_text)
        res_badge.setStyleSheet(
            f"background:{rbg}; color:{rfg}; border:1px solid {rbd}; border-radius:5px; "
            "padding:2px 7px; font-size:7.4pt; font-weight:800;"
        )
        r1.addWidget(players_label, 1)
        r1.addWidget(res_badge)

        r2 = QHBoxLayout()
        r2.setSpacing(8)
        mode_badge = QLabel(meta["mode"] or "Match")
        mode_badge.setStyleSheet(
            "background:#17253B; color:#7DD3FC; border:1px solid #29466E; border-radius:4px; "
            "padding:1px 6px; font-size:7.4pt; font-weight:700;"
        )
        short_ts = meta["timestamp"][:16] if meta["timestamp"] else ""
        meta_text = f"{meta['time_control']}  ·  {meta['plies']} plies"
        if short_ts:
            meta_text += f"  ·  {short_ts}"
        meta_label = QLabel(meta_text)
        meta_label.setStyleSheet(
            "color:#8BA0BC; font-size:7.9pt; border:0; background:transparent;"
        )
        ana_label = QLabel("⚡ Analysed" if meta["analysed"] else "Unanalysed")
        ana_label.setStyleSheet(
            f"color:{'#34D399' if meta['analysed'] else '#64748B'}; "
            "font-size:7.7pt; font-weight:700; border:0; background:transparent;"
        )
        r2.addWidget(mode_badge)
        r2.addWidget(meta_label, 1)
        r2.addWidget(ana_label)

        cl.addLayout(r1)
        cl.addLayout(r2)
        return card

    @staticmethod
    def _format_moves_html(turn_lines: list[tuple[int, str, str]]) -> str:
        if not turn_lines:
            return (
                "<p style='color:#64748B; font-family:Segoe UI; font-size:10pt; margin:8px 0;'>"
                "No moves recorded for this match.</p>"
            )
        rows = []
        for idx, (num, w_san, b_san) in enumerate(turn_lines):
            bg = "#0C1322" if idx % 2 == 0 else "transparent"
            rows.append(
                f"<tr style='background-color:{bg};'>"
                f"<td style='color:#F04454; font-weight:700; padding:4px 10px 4px 8px; width:44px;'>{num}.</td>"
                f"<td style='color:#F8FAFC; font-weight:600; padding:4px 16px 4px 4px; width:125px;'>{html.escape(w_san)}</td>"
                f"<td style='color:#CBD5E1; font-weight:600; padding:4px 8px;'>{html.escape(b_san)}</td>"
                "</tr>"
            )
        return (
            "<table cellspacing='0' cellpadding='0' width='100%' "
            "style='font-family:Consolas; font-size:10pt; border-collapse:collapse;'>"
            + "".join(rows)
            + "</table>"
        )

    def _reload(self):
        self._records = self._store.list_games()
        self._parsed_meta = [self._parse_record_meta(rec) for rec in self._records]
        self._card_frames.clear()
        self.game_list.clear()
        count = len(self._records)
        self.count_pill.setText(f"{count} ARCHIVED MATCH{'ES' if count != 1 else ''}")
        for idx, meta in enumerate(self._parsed_meta):
            item = QListWidgetItem(self.game_list)
            item.setSizeHint(QSize(0, 82))
            card = self._build_card_widget(meta, selected=(idx == 0))
            self._card_frames.append(card)
            self.game_list.setItemWidget(item, card)
        if self._records:
            self.game_list.setCurrentRow(0)
        else:
            self.event_heading_label.setText("No Saved Matches")
            self.site_subheading_label.setText("Site: —")
            self.date_subheading_label.setText("Date: —")
            self.summary_white_value.setText("—")
            self.summary_black_value.setText("—")
            self.summary_result_value.setText("—")
            self.summary_result_value.setStyleSheet(
                "color:#CBD5E1; font-size:8.6pt; font-weight:700; border:0;"
            )
            self.summary_time_value.setText("—")
            self.pgn_view.setHtml(
                "<p style='color:#64748B; font-family:Segoe UI; font-size:10pt; margin:10px 0;'>"
                "No saved games yet. Finish a match or import a PGN file and it will appear here.</p>"
            )
        self._on_row_changed(self.game_list.currentRow())

    def _current(self) -> dict | None:
        row = self.game_list.currentRow()
        return self._records[row] if 0 <= row < len(self._records) else None

    def _on_row_changed(self, row: int):
        for idx, card in enumerate(self._card_frames):
            card.setStyleSheet(self._CARD_SELECTED_STYLE if idx == row else self._CARD_NORMAL_STYLE)
        rec = self._current()
        if rec is not None and 0 <= row < len(self._parsed_meta):
            meta = self._parsed_meta[row]
            _, _, rbd, _, res_long = self._result_badge_style(meta["result"])
            self.summary_white_value.setText(self._shorten_player(meta["white"], 22))
            self.summary_black_value.setText(self._shorten_player(meta["black"], 22))
            self.summary_result_value.setText(res_long)
            self.summary_result_value.setStyleSheet(
                f"color:{rbd}; font-size:8.6pt; font-weight:700; border:0;"
            )
            self.summary_time_value.setText(meta["time_control"])
            self.event_heading_label.setText(meta["event"])
            self.site_subheading_label.setText(f"Site: {meta['site']}")
            self.date_subheading_label.setText(f"Date: {meta['date']}")
            self.pgn_view.setHtml(self._format_moves_html(meta["turn_lines"]))
        for b in (self.load_button, self.copy_button, self.export_button, self.delete_button):
            b.setEnabled(rec is not None)

    def _load(self):
        rec = self._current()
        if rec is not None and self._window.load_game_for_review(str(rec.get("pgn", ""))):
            self.accept()

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import PGN Game(s)", str(Path.home()), "PGN files (*.pgn);;All files (*.*)"
        )
        if not path:
            return
        try:
            imported = self._store.import_pgn_file(Path(path))
        except OSError as exc:
            QMessageBox.warning(self, "Import Failed", str(exc))
            return
        if not imported:
            QMessageBox.information(
                self, "No Games Found", "No valid chess games were found in the selected PGN file."
            )
            return
        self._reload()
        self.game_list.setCurrentRow(0)

    def _copy(self):
        rec = self._current()
        if rec is not None:
            QGuiApplication.clipboard().setText(str(rec.get("pgn", "")))
            self.copy_button.setText("Copied ✓")
            QTimer.singleShot(1500, lambda: self.copy_button.setText("Copy PGN"))

    def _export(self):
        rec = self._current()
        if rec is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export PGN", str(Path.home() / f"neural_chess_{rec.get('id', 'game')}.pgn"),
            "PGN files (*.pgn)",
        )
        if path:
            try:
                self._store.export_pgn(rec, Path(path))
            except OSError as exc:
                QMessageBox.warning(self, "Export Failed", str(exc))

    def _delete(self):
        rec = self._current()
        if rec is not None and self._store.delete_game(str(rec.get("id", ""))):
            self._reload()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Neural Chess")
        icon_path = resolve_app_path("assets/neural_chess_icon.ico")
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.setMinimumSize(1240, 780)
        self.setStyleSheet(APP_STYLE)

        self._preferences_settings = QSettings("NeuralChess", "NeuralChess")
        preferences = load_game_preferences(self._preferences_settings)
        self.board = chess.Board()
        self.human_color = preferences.human_color
        self.level = preferences.level
        self.mode = preferences.mode
        self.ai_levels = preferences.ai_levels
        self.time_control = preferences.time_control
        self.clock_remaining = {chess.WHITE: 0.0, chess.BLACK: 0.0}
        self._clock_last_tick = time.monotonic()
        self.review_mode = False
        self.review_ply = 0
        # Launch into setup/ready state. A match becomes active only after the
        # user accepts NewGameDialog and chooses side, levels, mode and clock.
        self.game_active = False
        self.selected_square: int | None = None
        self.premoves: list[chess.Move] = []
        self._premove_auto_selected = False
        self.sounds = ChessSoundEffects(self)
        self.board_only_mode = False
        self._intro_overlay: UltronIntroOverlay | None = None
        self.annotation_arrows: list[tuple[int, int]] = []
        self.move_metrics: dict[int, dict] = {}
        self.game_id = 0
        self.claimed_draw: DrawClaimOption | None = None
        self.claimed_by: chess.Color | None = None
        self._clock_expired = False
        self._game_over_announced = False
        self.actual_winner: chess.Color | None = None
        self.actual_draw = False
        self.bot = NeuralChessBot()
        self.workers: list[BotWorker] = []
        self._active_worker: BotWorker | None = None
        self.stockfish_review_worker: StockfishReviewWorker | None = None
        self._stockfish_review_generation = 0
        self.game_memory = GameMemoryStore()
        self._archived_game_id = -1
        self._review_branch_board: chess.Board | None = None
        self._review_branch_moves: list[str] = []
        self._review_top_moves: list[dict] = []
        self._saved_ply_top_moves: list[list[dict]] = []
        self._move_classifications: list[dict] = []
        self._branch_move_classification: dict | None = None
        self._pending_branch_move_context: tuple[chess.Board, chess.Move] | None = None
        self._position_top_moves_cache: dict[str, list[dict]] = {}
        self._analysis_box_open = False
        self._top_moves_status = ""
        self._top_moves_request_id = 0
        self._top_moves_workers: list[StockfishTopMovesWorker] = []
        self._top_moves_timer = QTimer(self)
        self._top_moves_timer.setSingleShot(True)
        self._top_moves_timer.setInterval(120)
        self._top_moves_timer.timeout.connect(self._start_top_moves_analysis)
        self._worker_watchdog = QTimer(self)
        self._worker_watchdog.setSingleShot(True)
        self._worker_watchdog.timeout.connect(self._on_worker_watchdog)
        self._engine_pulse_phase = 0.0
        self._engine_ready = self.bot.has_trained_model
        self._thought_stage = 0
        self._ai_move_started_at = 0.0
        self._last_human_move_note: str | None = None
        self._last_speaking_ai_color: chess.Color | None = None
        self._recent_ultron_comments = deque(maxlen=8)
        self._welcome_pending = False
        self._refresh_rate_hz = normalize_refresh_rate(None)
        self._last_history_signature = None
        self._connected_screen = None
        self._connected_window_handle = None
        self._was_maximized_before_fullscreen = False
        self._ai_analysis_timer = QTimer(self)
        self._ai_analysis_timer.setInterval(1100)
        self._ai_analysis_timer.timeout.connect(self._cycle_ai_analysis)
        self._ai_analysis_timer.stop()

        central = AnimatedUltronBackground()
        self.background_widget = central
        root = QVBoxLayout(central)
        self.root_layout = root
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(8)

        # Header
        header = QFrame()
        self.header_card = header
        header.setObjectName("headerCard")
        apply_red_glow(header, 24.0, 72)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 12, 20, 12)
        header_layout.setSpacing(12)
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.heading_label = QLabel(self._heading_text())
        self.heading_label.setObjectName("appTitle")
        self.subtitle_label = QLabel("NEURAL CHESS ENGINE  ·  HUMAN VS AI")
        self.subtitle_label.setObjectName("subtitle")
        title_col.addWidget(self.heading_label)
        title_col.addWidget(self.subtitle_label)
        header_layout.addLayout(title_col)
        self.banner_art = QLabel()
        self.banner_art.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner_art.setMinimumWidth(250)
        self.banner_art.setMaximumWidth(470)
        self.banner_art.setFixedHeight(68)
        self.banner_art.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        banner_pixmap = QPixmap(str(resolve_app_path("assets/neural_chess_header_art.png")))
        if not banner_pixmap.isNull():
            self.banner_art.setPixmap(banner_pixmap.scaled(
                470, 68, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            ))
        header_layout.addWidget(self.banner_art, 1)
        self.engine_badge = QFrame()
        self.engine_badge.setObjectName("playerBadge")
        engine_badge_layout = QHBoxLayout(self.engine_badge)
        engine_badge_layout.setContentsMargins(10, 5, 12, 5)
        engine_badge_layout.setSpacing(8)
        self.engine_badge_text = QLabel("ENGINE READY")
        self.engine_badge_text.setStyleSheet("font-weight: 800; color: #F4F6FA;")
        self.engine_dot = EngineStatusDot()
        # Keep the status light immediately to the RIGHT of the status text.
        engine_badge_layout.addWidget(self.engine_badge_text)
        engine_badge_layout.addWidget(self.engine_dot)
        self.engine_badge.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.import_pgn_button = QPushButton("📂 Import PGN")
        self.import_pgn_button.setObjectName("compactButton")
        self.import_pgn_button.setFixedHeight(30)
        self.import_pgn_button.setToolTip("Import your own PGN game(s) to review")
        self.import_pgn_button.clicked.connect(self.import_user_pgn)
        self.memory_button = QPushButton("🧠 Memory")
        self.memory_button.setObjectName("compactButton")
        self.memory_button.setFixedHeight(30)
        self.memory_button.setToolTip("View saved games, review them or export PGN")
        self.memory_button.clicked.connect(self.open_memory_dialog)
        header_layout.addWidget(self.import_pgn_button, alignment=Qt.AlignmentFlag.AlignVCenter)
        header_layout.addWidget(self.memory_button, alignment=Qt.AlignmentFlag.AlignVCenter)
        header_layout.addWidget(self.engine_badge, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.engine_pulse_timer = QTimer(self)
        self.engine_pulse_timer.setInterval(80)
        self.engine_pulse_timer.timeout.connect(self._animate_engine_dot)
        self.engine_pulse_timer.start()
        root.addWidget(header)

        # Main content: board on the left, game information and moves on the right.
        content = QHBoxLayout()
        content.setSpacing(14)

        board_card = QFrame()
        self.board_card = board_card
        board_card.setObjectName("boardCard")
        apply_red_glow(board_card, 28.0, 78)
        board_layout = QVBoxLayout(board_card)
        board_layout.setContentsMargins(14, 12, 14, 12)
        board_layout.setSpacing(8)
        board_top = QHBoxLayout()
        board_caption = QLabel("THE BOARD")
        board_caption.setObjectName("sectionTitle")
        self.clear_premoves_button = QPushButton("✕ Clear Premoves")
        self.clear_premoves_button.setObjectName("compactDangerButton")
        self.clear_premoves_button.setFixedHeight(30)
        self.clear_premoves_button.setVisible(False)
        self.clear_premoves_button.clicked.connect(self._clear_premoves)
        self.board_only_button = QPushButton("⛶  Board Only")
        self.board_only_button.setObjectName("compactButton")
        self.board_only_button.setCheckable(True)
        self.board_only_button.setFixedHeight(30)
        self.board_only_button.setToolTip("Expand the board and hide side panels")
        self.board_only_button.toggled.connect(self._set_board_only_mode)
        self.side_badge = QLabel("YOU PLAY WHITE")
        self.side_badge.setObjectName("playerBadge")
        board_top.addWidget(board_caption)
        board_top.addStretch(1)
        board_top.addWidget(self.clear_premoves_button)
        board_top.addWidget(self.board_only_button)
        board_top.addWidget(self.side_badge)
        board_layout.addLayout(board_top)

        board_area = QHBoxLayout()
        board_area.setContentsMargins(0, 2, 0, 2)
        board_area.setSpacing(12)
        self.board_widget = ChessBoardWidget()
        self.board_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.board_widget.square_clicked.connect(self.on_square_click)
        self.board_widget.piece_dropped.connect(self.on_piece_drop)
        self.board_widget.arrow_added.connect(self.on_arrow_added)
        self.board_widget.arrows_cleared.connect(self.on_arrows_cleared)
        self.evaluation_graph = EvaluationGraph()
        self.evaluation_graph.setVisible(False)
        self.board_only_left_spacer = QWidget()
        self.board_only_left_spacer.setFixedWidth(250)
        self.board_only_left_spacer.setVisible(False)
        left_side_layout = QVBoxLayout(self.board_only_left_spacer)
        left_side_layout.setContentsMargins(8, 0, 8, 0)
        left_side_layout.setSpacing(8)
        left_side_layout.addStretch(1)
        self.board_only_clock_card = QFrame(self.board_only_left_spacer)
        self.board_only_clock_card.setObjectName("boardOnlyClockCard")
        self.board_only_clock_card.setStyleSheet(
            "QFrame#boardOnlyClockCard { background:#0A1120; border:1px solid #243652; border-radius:14px; }"
        )
        boc_layout = QVBoxLayout(self.board_only_clock_card)
        boc_layout.setContentsMargins(12, 12, 12, 12)
        boc_layout.setSpacing(10)

        def _make_full_board_clock_box(default_caption: str) -> tuple[QFrame, QLabel, QLabel]:
            box = QFrame()
            box.setStyleSheet(
                "QFrame { background:#0E1628; border:1px solid #1E2E48; border-radius:10px; }"
            )
            bl = QVBoxLayout(box)
            bl.setContentsMargins(12, 10, 12, 10)
            bl.setSpacing(3)
            cap = QLabel(default_caption)
            cap.setStyleSheet(
                "color:#94A3B8; font-size:8.2pt; font-weight:800; letter-spacing:1px; border:0; background:transparent;"
            )
            val = QLabel("∞")
            val.setStyleSheet(
                "color:#CBD5E1; font-family:Consolas; font-size:20pt; font-weight:900; border:0; background:transparent;"
            )
            bl.addWidget(cap)
            bl.addWidget(val)
            return box, cap, val

        self.board_only_top_clock_box, self.board_only_top_clock_caption, self.board_only_top_clock_value = (
            _make_full_board_clock_box("⚫  BLACK")
        )
        self.board_only_clock_mode_label = QLabel("UNTIMED GAME")
        self.board_only_clock_mode_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.board_only_clock_mode_label.setWordWrap(True)
        self.board_only_clock_mode_label.setStyleSheet(
            "color:#7D93B2; font-size:7.8pt; font-weight:800; letter-spacing:0.8px; border:0; background:transparent;"
        )
        self.board_only_bottom_clock_box, self.board_only_bottom_clock_caption, self.board_only_bottom_clock_value = (
            _make_full_board_clock_box("⚪  WHITE")
        )
        boc_layout.addWidget(self.board_only_top_clock_box)
        boc_layout.addWidget(self.board_only_clock_mode_label)
        boc_layout.addWidget(self.board_only_bottom_clock_box)
        self.board_only_clock_card.setVisible(False)
        left_side_layout.addWidget(self.board_only_clock_card)
        self.board_only_claim_draw_button = QPushButton("Claim Draw")
        self.board_only_claim_draw_button.setObjectName("warmButton")
        self.board_only_claim_draw_button.setFixedHeight(36)
        self.board_only_claim_draw_button.setEnabled(False)
        self.board_only_claim_draw_button.setToolTip("Claim a valid repetition or 50-move draw")
        self.board_only_claim_draw_button.clicked.connect(self.claim_draw)
        self.board_only_claim_draw_button.setVisible(False)
        self.board_only_forfeit_button = QPushButton("Forfeit")
        self.board_only_forfeit_button.setObjectName("dangerButton")
        self.board_only_forfeit_button.setFixedHeight(36)
        self.board_only_forfeit_button.setToolTip("Resign this match; Neural Chess wins")
        self.board_only_forfeit_button.clicked.connect(self.forfeit_game)
        self.board_only_forfeit_button.setVisible(False)
        left_side_layout.addWidget(self.board_only_claim_draw_button)
        left_side_layout.addWidget(self.board_only_forfeit_button)
        left_side_layout.addStretch(1)
        self.board_right_balance_spacer = QWidget()
        self.board_right_balance_spacer.setVisible(False)
        self.board_only_ultron_panel = QWidget()
        self.board_only_ultron_panel.setFixedWidth(250)
        ultron_side_layout = QVBoxLayout(self.board_only_ultron_panel)
        ultron_side_layout.setContentsMargins(4, 0, 4, 0)
        ultron_side_layout.setSpacing(6)
        ultron_side_layout.addStretch(1)

        # Human-vs-AI single avatar + bubble (keep board_comment_bubble directly parented
        # to board_only_ultron_panel for existing contracts).
        self.board_comment_bubble = BoardCommentBubble(self.board_only_ultron_panel)
        ultron_side_layout.addWidget(self.board_comment_bubble)
        self.board_only_ultron_avatar = QFrame()
        self.board_only_ultron_avatar.setFixedSize(164, 164)
        self.board_only_ultron_avatar.setStyleSheet(
            "QFrame { background:#0B0D14; border:2px solid #C81D32; border-radius:14px; }"
        )
        avatar_layout = QVBoxLayout(self.board_only_ultron_avatar)
        avatar_layout.setContentsMargins(8, 8, 8, 8)
        avatar_img = QLabel()
        avatar_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        avatar_img.setStyleSheet("border:0; background:transparent;")
        avatar_pix = QPixmap(str(resolve_app_path("assets/neural_chess_icon.png")))
        if not avatar_pix.isNull():
            avatar_img.setPixmap(avatar_pix.scaled(
                144, 144, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
        avatar_layout.addWidget(avatar_img)
        ultron_side_layout.addWidget(self.board_only_ultron_avatar, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.board_only_avatar_caption = QLabel("NEURAL CHESS")
        self.board_only_avatar_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.board_only_avatar_caption.setStyleSheet(
            "color:#F04454; font-size:10pt; font-weight:900; letter-spacing:2px; border:0;"
        )
        ultron_side_layout.addWidget(self.board_only_avatar_caption)
        # Matches the 112px speech bubble above so the human avatar stays dead-center vertically.
        self.board_human_bottom_balance = QWidget()
        self.board_human_bottom_balance.setFixedHeight(112)
        ultron_side_layout.addWidget(self.board_human_bottom_balance)

        # AI-vs-AI vertically centered dual icons with opposing speech bubbles.
        self.board_black_ai_bubble = BoardCommentBubble(
            self.board_only_ultron_panel,
            tail_down=True,
            border_color="#38BDF8",
            fixed_height=92,
            retain_space=False,
        )
        ultron_side_layout.addWidget(self.board_black_ai_bubble)

        def _make_dual_ai_box(caption: str, border_hex: str, text_hex: str) -> tuple[QWidget, QLabel]:
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.setSpacing(3)
            frame = QFrame()
            frame.setFixedSize(112, 112)
            frame.setStyleSheet(
                f"QFrame {{ background:#0B1222; border:2px solid {border_hex}; border-radius:14px; }}"
            )
            fl = QVBoxLayout(frame)
            fl.setContentsMargins(6, 6, 6, 6)
            img = QLabel()
            img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            img.setStyleSheet("border:0; background:transparent;")
            if not avatar_pix.isNull():
                img.setPixmap(avatar_pix.scaled(
                    96, 96, Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                ))
            fl.addWidget(img)
            lbl = QLabel(caption)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet(
                f"color:{text_hex}; font-size:8.3pt; font-weight:900; letter-spacing:1.4px; border:0;"
            )
            bl.addWidget(frame, alignment=Qt.AlignmentFlag.AlignHCenter)
            bl.addWidget(lbl)
            return box, lbl

        self.board_black_ai_box, self.board_black_ai_label = _make_dual_ai_box(
            f"BLACK AI · L{self.ai_levels[chess.BLACK]}", "#38BDF8", "#7DD3FC"
        )
        self.board_ai_spacer = QWidget()
        self.board_ai_spacer.setFixedHeight(10)
        self.board_white_ai_box, self.board_white_ai_label = _make_dual_ai_box(
            f"WHITE AI · L{self.ai_levels[chess.WHITE]}", "#F04454", "#FDA4AF"
        )
        self.board_white_ai_bubble = BoardCommentBubble(
            self.board_only_ultron_panel,
            tail_down=False,
            border_color="#F04454",
            fixed_height=92,
            retain_space=False,
        )
        ultron_side_layout.addWidget(self.board_black_ai_box)
        ultron_side_layout.addWidget(self.board_ai_spacer)
        ultron_side_layout.addWidget(self.board_white_ai_box)
        ultron_side_layout.addWidget(self.board_white_ai_bubble)

        # Full-Board post-game review panel: Type of Move + Move History, vertically centered.
        self.board_only_review_container = QWidget(self.board_only_ultron_panel)
        bo_rev_layout = QVBoxLayout(self.board_only_review_container)
        bo_rev_layout.setContentsMargins(2, 0, 2, 0)
        bo_rev_layout.setSpacing(8)
        self.board_only_move_type_card = QFrame()
        self.board_only_move_type_card.setMinimumHeight(58)
        self.board_only_move_type_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.board_only_move_type_card.setStyleSheet(
            "QFrame { background:#0E1626; border:1px solid #263854; border-radius:9px; }"
        )
        bo_mc_layout = QHBoxLayout(self.board_only_move_type_card)
        bo_mc_layout.setContentsMargins(10, 8, 10, 8)
        bo_mc_layout.setSpacing(10)
        self.bo_move_class_icon_label = QLabel()
        self.bo_move_class_icon_label.setFixedSize(28, 28)
        self.bo_move_class_icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bo_move_class_icon_label.setStyleSheet("border:0; background:transparent;")
        self.bo_move_class_icon_label.setVisible(False)
        bo_mc_text = QVBoxLayout()
        bo_mc_text.setSpacing(2)
        self.bo_move_class_title_label = QLabel("Starting Position")
        self.bo_move_class_title_label.setMinimumHeight(20)
        self.bo_move_class_title_label.setStyleSheet(
            "font-size:10pt; font-weight:800; color:#E2E8F0; border:0; background:transparent;"
        )
        self.bo_move_class_reason_label = QLabel("Use → or click a move below")
        self.bo_move_class_reason_label.setMinimumHeight(18)
        self.bo_move_class_reason_label.setWordWrap(True)
        self.bo_move_class_reason_label.setStyleSheet(
            "font-size:8.2pt; color:#9FB2CC; border:0; background:transparent;"
        )
        bo_mc_text.addWidget(self.bo_move_class_title_label)
        bo_mc_text.addWidget(self.bo_move_class_reason_label)
        bo_mc_layout.addWidget(self.bo_move_class_icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
        bo_mc_layout.addLayout(bo_mc_text, 1)
        bo_rev_layout.addWidget(self.board_only_move_type_card)

        bo_hist_hdr = QHBoxLayout()
        bo_hist_title = QLabel("MOVE HISTORY")
        bo_hist_title.setObjectName("sectionTitle")
        self.board_only_move_count_label = QLabel("0 turns")
        self.board_only_move_count_label.setObjectName("mutedText")
        bo_hist_hdr.addWidget(bo_hist_title)
        bo_hist_hdr.addStretch(1)
        bo_hist_hdr.addWidget(self.board_only_move_count_label)
        bo_rev_layout.addLayout(bo_hist_hdr)

        self.board_only_history_panel = QFrame()
        self.board_only_history_panel.setObjectName("historyPanel")
        self.board_only_history_panel.setMinimumHeight(240)
        self.board_only_history_panel.setMaximumHeight(480)
        self.board_only_history_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        bo_hist_layout = QVBoxLayout(self.board_only_history_panel)
        bo_hist_layout.setContentsMargins(8, 8, 8, 8)
        bo_hist_layout.setSpacing(0)
        self.board_only_history_list = QListWidget()
        self.board_only_history_list.setObjectName("moveHistory")
        self.board_only_history_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.board_only_history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.board_only_history_list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.board_only_history_list.setSpacing(0)
        self.board_only_history_list.setMinimumHeight(300)
        bo_hist_layout.addWidget(self.board_only_history_list)
        bo_rev_layout.addWidget(self.board_only_history_panel)
        self.board_only_review_container.setVisible(False)
        ultron_side_layout.addWidget(self.board_only_review_container)
        ultron_side_layout.addStretch(1)
        self.board_only_ultron_panel.setVisible(False)
        board_area.addWidget(self.board_only_left_spacer, 0)
        board_area.addStretch(1)
        board_area.addWidget(self.evaluation_graph, 0)
        board_area.addWidget(self.board_widget, 12)
        board_area.addStretch(1)
        board_area.addWidget(self.board_right_balance_spacer, 0)
        board_area.addWidget(self.board_only_ultron_panel, 0)
        board_layout.addLayout(board_area, 1)

        board_note = QLabel("DRAG TO MOVE  ·  RIGHT-DRAG FOR YELLOW ARROWS  ·  CHAIN PREMOVES DURING AI'S TURN")
        self.board_note_label = board_note
        board_note.setObjectName("mutedText")
        board_note.setWordWrap(True)
        board_layout.addWidget(board_note)
        self.review_position_label = QLabel("Game review is available after the match.")
        self.review_position_label.setObjectName("mutedText")
        self.review_position_label.setWordWrap(True)
        board_layout.addWidget(self.review_position_label)
        board_card.setMinimumWidth(640)
        content.addWidget(board_card, 7)

        side_card = QFrame()
        self.side_card = side_card
        side_card.setObjectName("sideCard")
        apply_red_glow(side_card, 26.0, 88)
        side_card.setMinimumWidth(375)
        side_card.setMaximumWidth(465)
        side_layout = QVBoxLayout(side_card)
        side_layout.setContentsMargins(14, 13, 14, 12)
        side_layout.setSpacing(6)

        self.match_status_container = QWidget()
        ms_layout = QVBoxLayout(self.match_status_container)
        ms_layout.setContentsMargins(0, 0, 0, 0)
        ms_layout.setSpacing(6)
        match_title = QLabel("MATCH STATUS")
        match_title.setObjectName("sectionTitle")
        ms_layout.addWidget(match_title)
        self.status_label = QLabel("")
        self.status_label.setObjectName("statusText")
        self.status_label.setWordWrap(True)
        ms_layout.addWidget(self.status_label)
        self.result_banner = QLabel("")
        self.result_banner.setObjectName("actualResultBanner")
        self.result_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_banner.setVisible(False)
        ms_layout.addWidget(self.result_banner)

        self.player_label = QLabel("You are playing White")
        self.player_label.setObjectName("mutedText")
        ms_layout.addWidget(self.player_label)
        self.ai_speaker_strip = QWidget()
        speaker_strip_layout = QHBoxLayout(self.ai_speaker_strip)
        speaker_strip_layout.setContentsMargins(0, 2, 0, 2)
        speaker_strip_layout.setSpacing(8)
        self.white_ai_speaker_pill = QLabel(f"⚪  WHITE AI · L{self.ai_levels[chess.WHITE]}")
        self.white_ai_speaker_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.white_ai_speaker_pill.setFixedHeight(28)
        self.black_ai_speaker_pill = QLabel(f"⚫  BLACK AI · L{self.ai_levels[chess.BLACK]}")
        self.black_ai_speaker_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.black_ai_speaker_pill.setFixedHeight(28)
        speaker_strip_layout.addWidget(self.white_ai_speaker_pill, 1)
        speaker_strip_layout.addWidget(self.black_ai_speaker_pill, 1)
        self.ai_speaker_strip.setVisible(False)
        ms_layout.addWidget(self.ai_speaker_strip)
        self.analysis_label = UltronCommentBanner("AWAITING COMMAND. INITIALIZE A MATCH TO BEGIN.")
        ms_layout.addWidget(self.analysis_label)
        self.analysis_label.comment_changed.connect(self._on_ultron_comment)
        side_layout.addWidget(self.match_status_container)

        self.match_controls_container = QWidget()
        mc_layout = QVBoxLayout(self.match_controls_container)
        mc_layout.setContentsMargins(0, 0, 0, 0)
        mc_layout.setSpacing(6)

        clock_panel = QFrame()
        clock_panel.setObjectName("clockPanel")
        clock_layout = QHBoxLayout(clock_panel)
        clock_layout.setContentsMargins(12, 8, 12, 8)
        clock_layout.setSpacing(14)

        white_clock_col = QVBoxLayout()
        white_clock_col.setSpacing(1)
        white_clock_caption = QLabel("WHITE")
        white_clock_caption.setObjectName("clockCaption")
        self.white_clock_value = QLabel("∞")
        self.white_clock_value.setObjectName("clockValue")
        white_clock_col.addWidget(white_clock_caption)
        white_clock_col.addWidget(self.white_clock_value)

        black_clock_col = QVBoxLayout()
        black_clock_col.setSpacing(1)
        black_clock_caption = QLabel("BLACK")
        black_clock_caption.setObjectName("clockCaption")
        self.black_clock_value = QLabel("∞")
        self.black_clock_value.setObjectName("clockValue")
        black_clock_col.addWidget(black_clock_caption)
        black_clock_col.addWidget(self.black_clock_value)

        clock_layout.addLayout(white_clock_col, 1)
        clock_separator = QFrame()
        clock_separator.setFrameShape(QFrame.Shape.VLine)
        clock_separator.setStyleSheet("color:#384252;")
        clock_layout.addWidget(clock_separator)
        clock_layout.addLayout(black_clock_col, 1)
        mc_layout.addWidget(clock_panel)
        self.clock_mode_label = QLabel("UNTIMED GAME")
        self.clock_mode_label.setObjectName("mutedText")
        mc_layout.addWidget(self.clock_mode_label)

        action_title = QLabel("GAME CONTROLS")
        action_title.setObjectName("sectionTitle")
        mc_layout.addWidget(action_title)
        self.game_controls_title = action_title
        self.new_game_button = QPushButton("＋  New Game")
        self.new_game_button.setObjectName("primaryButton")
        self.new_game_button.setToolTip("Start a new match and choose your side and difficulty")
        self.new_game_button.clicked.connect(self.new_game)
        self.new_game_button.setFixedHeight(38)
        mc_layout.addWidget(self.new_game_button)

        action_row = QHBoxLayout()
        self.undo_button = QPushButton("↶  Undo")
        self.undo_button.setToolTip("Undo the last turn")
        self.undo_button.clicked.connect(self.undo_move)
        self.claim_draw_button = QPushButton("Claim Draw")
        self.claim_draw_button.setObjectName("warmButton")
        self.claim_draw_button.setEnabled(False)
        self.claim_draw_button.setToolTip("Claim a valid repetition or 50-move draw")
        self.claim_draw_button.clicked.connect(self.claim_draw)
        self.forfeit_button = QPushButton("Forfeit")
        self.forfeit_button.setObjectName("dangerButton")
        self.forfeit_button.setToolTip("Resign this match; Neural Chess wins")
        self.forfeit_button.clicked.connect(self.forfeit_game)
        action_row.addWidget(self.undo_button, 1)
        action_row.addWidget(self.claim_draw_button, 1)
        action_row.addWidget(self.forfeit_button, 1)
        for action_button in (self.undo_button, self.claim_draw_button, self.forfeit_button):
            action_button.setFixedHeight(36)
        mc_layout.addLayout(action_row)
        self.stockfish_review_button = QPushButton("⚡  Review with Stockfish")
        self.stockfish_review_button.setObjectName("dangerButton")
        self.stockfish_review_button.setToolTip("Analyse the completed game with the external stockfish.exe")
        self.stockfish_review_button.setEnabled(False)
        self.stockfish_review_button.clicked.connect(self.start_stockfish_review)
        self.stockfish_review_button.setFixedHeight(36)
        mc_layout.addWidget(self.stockfish_review_button)
        side_layout.addWidget(self.match_controls_container)

        self.analysis_box = QFrame()
        self.analysis_box.setObjectName("historyPanel")
        self.analysis_box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.top_moves_panel = self.analysis_box
        top_layout = QVBoxLayout(self.analysis_box)
        top_layout.setContentsMargins(12, 12, 12, 12)
        top_layout.setSpacing(8)
        top_header = QHBoxLayout()
        top_header.setSpacing(8)
        self.close_analysis_button = QPushButton("")
        self.close_analysis_button.setObjectName("compactButton")
        self.close_analysis_button.setIcon(_make_back_arrow_icon(18))
        self.close_analysis_button.setIconSize(QSize(18, 18))
        self.close_analysis_button.setFixedSize(38, 30)
        self.close_analysis_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_analysis_button.setStyleSheet(
            "QPushButton#compactButton { padding: 0px; border-radius: 8px; "
            "background: #182234; border: 1px solid #3B4E6B; } "
            "QPushButton#compactButton:hover { background: #24334D; border-color: #38BDF8; }"
        )
        self.close_analysis_button.setToolTip("Close analysis and return to game controls")
        self.close_analysis_button.clicked.connect(self._close_analysis_box)
        top_title = QLabel("ANALYSIS · TOP 3 MOVES")
        top_title.setObjectName("sectionTitle")
        self.return_to_game_button = QPushButton("↩ Return to Game")
        self.return_to_game_button.setObjectName("compactButton")
        self.return_to_game_button.setFixedHeight(28)
        self.return_to_game_button.setVisible(False)
        self.return_to_game_button.clicked.connect(self._clear_review_branch)
        top_header.addWidget(self.close_analysis_button)
        top_header.addWidget(top_title)
        top_header.addStretch(1)
        top_header.addWidget(self.return_to_game_button)
        top_layout.addLayout(top_header)
        self.stockfish_progress = QProgressBar()
        self.stockfish_progress.setObjectName("stockfishProgress")
        self.stockfish_progress.setRange(0, 100)
        self.stockfish_progress.setValue(0)
        self.stockfish_progress.setFormat("Stockfish review · %p%")
        self.stockfish_progress.setVisible(False)
        top_layout.addWidget(self.stockfish_progress)
        self.move_classification_card = QFrame()
        self.move_classification_card.setMinimumHeight(54)
        self.move_classification_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.move_classification_card.setStyleSheet(
            "QFrame { background:#0E1626; border:1px solid #263854; border-radius:8px; }"
        )
        mc_card_layout = QHBoxLayout(self.move_classification_card)
        mc_card_layout.setContentsMargins(10, 7, 10, 7)
        mc_card_layout.setSpacing(10)
        self.move_class_icon_label = QLabel()
        self.move_class_icon_label.setFixedSize(28, 28)
        self.move_class_icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.move_class_icon_label.setStyleSheet("border:0; background:transparent;")
        mc_text_col = QVBoxLayout()
        mc_text_col.setSpacing(2)
        self.move_class_title_label = QLabel("")
        self.move_class_title_label.setMinimumHeight(20)
        self.move_class_title_label.setStyleSheet(
            "font-size:10pt; font-weight:800; border:0; background:transparent;"
        )
        self.move_class_reason_label = QLabel("")
        self.move_class_reason_label.setMinimumHeight(18)
        self.move_class_reason_label.setWordWrap(True)
        self.move_class_reason_label.setStyleSheet(
            "font-size:8.3pt; color:#9FB2CC; border:0; background:transparent;"
        )
        mc_text_col.addWidget(self.move_class_title_label)
        mc_text_col.addWidget(self.move_class_reason_label)
        mc_card_layout.addWidget(self.move_class_icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
        mc_card_layout.addLayout(mc_text_col, 1)
        self.move_classification_card.setVisible(False)
        top_layout.addWidget(self.move_classification_card)
        self.top_moves_status_label = QLabel("")
        self.top_moves_status_label.setObjectName("mutedText")
        self.top_moves_status_label.setWordWrap(True)
        top_layout.addWidget(self.top_moves_status_label)
        self.top_move_buttons: list[QPushButton] = []
        for _idx in range(3):
            btn = QPushButton("")
            btn.setObjectName("compactButton")
            btn.setMinimumHeight(38)
            btn.setStyleSheet(
                "QPushButton#compactButton { text-align:left; font-family:Consolas; "
                "font-size:9.5pt; padding: 7px 12px; }"
            )
            btn.setVisible(False)
            btn.clicked.connect(lambda _=False, i=_idx: self._play_top_move(i))
            top_layout.addWidget(btn)
            self.top_move_buttons.append(btn)
        self.analysis_box.setVisible(False)
        side_layout.addWidget(self.analysis_box)
        history_header = QHBoxLayout()
        history_title = QLabel("MOVE HISTORY")
        history_title.setObjectName("sectionTitle")
        self.move_count_label = QLabel("0 turns")
        self.move_count_label.setObjectName("mutedText")
        history_header.addWidget(history_title)
        history_header.addStretch(1)
        history_header.addWidget(self.move_count_label)
        side_layout.addLayout(history_header)

        self.history_list = QListWidget()
        self.history_list.setObjectName("moveHistory")
        self.history_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.history_list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.history_list.setSpacing(0)
        self.history_list.setViewportMargins(0, 0, 0, 2)
        self.history_list.setMinimumHeight(190)
        self.history_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        history_panel = QFrame()
        history_panel.setObjectName("historyPanel")
        history_layout = QVBoxLayout(history_panel)
        history_layout.setContentsMargins(10, 9, 10, 9)
        history_layout.setSpacing(0)
        history_layout.addWidget(self.history_list)
        side_layout.addWidget(history_panel, 2)
        content.addWidget(side_card, 4)
        root.addLayout(content, 1)

        self.copyright_label = QLabel("© 2026 AVS Sai Teja All Rights Reserved.")
        self.copyright_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.copyright_label.setStyleSheet("color: #7D889B; font-size: 8.5pt; padding-right: 4px;")
        root.addWidget(self.copyright_label)

        self.setCentralWidget(central)
        self.fullscreen_shortcut = QShortcut(QKeySequence("F11"), self)
        self.fullscreen_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self.fullscreen_shortcut.activated.connect(self._toggle_fullscreen)
        self.escape_shortcut = QShortcut(QKeySequence("Escape"), self)
        self.escape_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self.escape_shortcut.activated.connect(self._handle_escape_shortcut)
        # Window-wide shortcuts continue to work while a move-history button
        # or another child widget has keyboard focus.
        self.review_left_shortcut = QShortcut(QKeySequence("Left"), self)
        self.review_left_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self.review_left_shortcut.activated.connect(
            lambda: self._step_review_with_arrows(self.review_ply - 1, revert_only_if_branched=True)
        )
        self.review_right_shortcut = QShortcut(QKeySequence("Right"), self)
        self.review_right_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self.review_right_shortcut.activated.connect(
            lambda: self._step_review_with_arrows(self.review_ply + 1, revert_only_if_branched=True)
        )
        self.review_home_shortcut = QShortcut(QKeySequence("Home"), self)
        self.review_home_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self.review_home_shortcut.activated.connect(
            lambda: self.show_review_position(0)
        )
        self.review_end_shortcut = QShortcut(QKeySequence("End"), self)
        self.review_end_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self.review_end_shortcut.activated.connect(
            lambda: self.show_review_position(len(self.board.move_stack))
        )
        self.clock_timer = QTimer(self)
        self.clock_timer.setInterval(100)
        self.clock_timer.timeout.connect(self._on_clock_tick)
        self.clock_timer.start()
        self.update_clock_display()
        self.refresh_board()
        self.update_status()
        self._sync_ai_speaker_ui()

        if not self.bot.has_trained_model:
            self._set_engine_status("POLICY CHECKPOINT NOT FOUND", ready=False)
            self.status_label.setText(
                "No trained policy checkpoint was found. The bot will use its available fallback behaviour."
            )

    @property
    def premove(self) -> chess.Move | None:
        return self.premoves[0] if self.premoves else None

    @premove.setter
    def premove(self, move: chess.Move | None):
        self.premoves = [move] if move is not None else []

    def _clear_premoves(self):
        if not self.premoves and self.selected_square is None:
            return
        self.premoves.clear()
        self.selected_square = None
        self._premove_auto_selected = False
        self.analysis_label.setText("QUEUED SEQUENCE PURGED.")
        self.refresh_board()

    # ------------------------------------------------------------------
    # Board-Only comment bubble(s) & AI-vs-AI speaking indicator
    # ------------------------------------------------------------------
    def _in_review_or_analysis(self) -> bool:
        return bool(self.review_mode or self._analysis_box_open)

    def _in_full_board_analysis(self) -> bool:
        return bool(not self.game_active and self._in_review_or_analysis())

    def _sync_ai_speaker_ui(self):
        is_ai = self.mode == "ai_vs_ai"
        in_rev = self._in_review_or_analysis()
        fb_rev = self._in_full_board_analysis()
        w_lvl = self.ai_levels.get(chess.WHITE, self.level)
        b_lvl = self.ai_levels.get(chess.BLACK, self.level)

        self.board_black_ai_label.setText(f"BLACK AI · L{b_lvl}")
        self.board_white_ai_label.setText(f"WHITE AI · L{w_lvl}")

        # Toggle normal-mode player label, speaking-AI pill strip, and commentary banner.
        self.player_label.setVisible(not is_ai)
        self.ai_speaker_strip.setVisible(is_ai and not in_rev)
        self.analysis_label.setVisible(not in_rev)

        # Toggle Board-Only avatars (play only) vs Type of Move + Move History (analysis/review).
        show_human_avatar = not is_ai and not in_rev
        show_dual_ai = is_ai and not in_rev
        self.board_only_ultron_avatar.setVisible(show_human_avatar)
        self.board_only_avatar_caption.setVisible(show_human_avatar)
        if hasattr(self, "board_human_bottom_balance"):
            self.board_human_bottom_balance.setVisible(show_human_avatar)
        self.board_black_ai_box.setVisible(show_dual_ai)
        self.board_ai_spacer.setVisible(show_dual_ai)
        self.board_white_ai_box.setVisible(show_dual_ai)
        if hasattr(self, "board_only_review_container"):
            self.board_only_review_container.setVisible(fb_rev)

        # Keep hidden bubble space ONLY when its corresponding avatar is visible so
        # icons stay locked dead-center vertically without pushing review boxes around.
        hb_sp = self.board_comment_bubble.sizePolicy()
        if hb_sp.retainSizeWhenHidden() != show_human_avatar:
            hb_sp.setRetainSizeWhenHidden(show_human_avatar)
            self.board_comment_bubble.setSizePolicy(hb_sp)
        if not show_human_avatar:
            self.board_comment_bubble.hide_now()

        for bubble in (self.board_black_ai_bubble, self.board_white_ai_bubble):
            sp = bubble.sizePolicy()
            if sp.retainSizeWhenHidden() != show_dual_ai:
                sp.setRetainSizeWhenHidden(show_dual_ai)
                bubble.setSizePolicy(sp)
            if not show_dual_ai:
                bubble.hide_now()

        dim_style = (
            "background:#0B111E; color:#64748B; border:1px solid #243248; "
            "border-radius:7px; font-size:8.2pt; font-weight:700;"
        )
        neutral_style = (
            "background:#0F1829; color:#CBD5E1; border:1px solid #293B56; "
            "border-radius:7px; font-size:8.2pt; font-weight:700;"
        )
        if self._last_speaking_ai_color == chess.WHITE:
            self.white_ai_speaker_pill.setText(f"⚪  WHITE AI · L{w_lvl}   ◉ SPEAKING")
            self.white_ai_speaker_pill.setStyleSheet(
                "background:#2A1220; color:#FFE4E6; border:1.5px solid #F04454; "
                "border-radius:7px; font-size:8.2pt; font-weight:800;"
            )
            self.black_ai_speaker_pill.setText(f"⚫  BLACK AI · L{b_lvl}")
            self.black_ai_speaker_pill.setStyleSheet(dim_style)
        elif self._last_speaking_ai_color == chess.BLACK:
            self.black_ai_speaker_pill.setText(f"⚫  BLACK AI · L{b_lvl}   ◉ SPEAKING")
            self.black_ai_speaker_pill.setStyleSheet(
                "background:#132844; color:#E0F2FE; border:1.5px solid #38BDF8; "
                "border-radius:7px; font-size:8.2pt; font-weight:800;"
            )
            self.white_ai_speaker_pill.setText(f"⚪  WHITE AI · L{w_lvl}")
            self.white_ai_speaker_pill.setStyleSheet(dim_style)
        else:
            self.white_ai_speaker_pill.setText(f"⚪  WHITE AI · L{w_lvl}")
            self.white_ai_speaker_pill.setStyleSheet(neutral_style)
            self.black_ai_speaker_pill.setText(f"⚫  BLACK AI · L{b_lvl}")
            self.black_ai_speaker_pill.setStyleSheet(neutral_style)

    def _on_ultron_comment(self, text: str):
        if not self.board_only_mode or self._in_review_or_analysis():
            return
        if self.mode == "ai_vs_ai":
            if self._last_speaking_ai_color == chess.BLACK:
                self.board_black_ai_bubble.show_comment(text)
            else:
                self.board_white_ai_bubble.show_comment(text)
        else:
            self.board_comment_bubble.show_comment(text)

    # ------------------------------------------------------------------
    # Interactive review (what-if) + Stockfish top moves
    # ------------------------------------------------------------------
    def _apply_saved_ply_analysis(self):
        """Show cached full-game analysis for the current ply without re-running Stockfish."""
        self._cancel_top_moves_worker()
        if not self.review_mode or self.game_active or self._review_branch_board is not None:
            return
        if 0 <= self.review_ply < len(self._saved_ply_top_moves):
            self._review_top_moves = list(self._saved_ply_top_moves[self.review_ply])
            if self._review_top_moves:
                self._top_moves_status = ""
            elif self._board_at_ply(self.review_ply).is_game_over(claim_draw=False):
                self._top_moves_status = "Position is game over."
            else:
                self._top_moves_status = ""
        elif self.stockfish_review_worker is not None and self.stockfish_review_worker.isRunning():
            self._review_top_moves = []
            self._top_moves_status = "Analysing full game with Stockfish…"
        else:
            self._review_top_moves = []
            self._top_moves_status = "Click ⚡ Review with Stockfish to analyse game."
        self._update_review_panel()

    def _step_review_with_arrows(self, target_ply: int, *, revert_only_if_branched: bool = False):
        """Arrow keys revert to the original game timeline if inside a what-if branch."""
        if self._review_branch_board is not None and revert_only_if_branched:
            self.show_review_position(self.review_ply)
            if not self.game_active:
                self.status_label.setText("Returned to original game timeline.")
            return
        self.show_review_position(target_ply)

    def _recompute_move_classifications(self, scores: list[int], top_moves_by_ply: list[list[dict]]):
        api = _move_review_api()
        if api is not None and scores and len(scores) == len(self.board.move_stack) + 1:
            self._move_classifications = api.classify_game_moves(
                [m.uci() for m in self.board.move_stack],
                scores,
                top_moves_by_ply,
            )
        else:
            self._move_classifications = []
        self._last_history_signature = None

    def _active_review_classification(self) -> dict | None:
        if self.game_active or not self.review_mode or _move_review_api() is None:
            return None
        if self._review_branch_board is not None:
            return self._branch_move_classification
        if 1 <= self.review_ply <= len(self._move_classifications):
            return self._move_classifications[self.review_ply - 1]
        return None

    def _clear_review_branch(self):
        self._review_branch_board = None
        self._review_branch_moves.clear()
        self._branch_move_classification = None
        self._pending_branch_move_context = None
        self.selected_square = None
        self.evaluation_graph.set_live_score_override(None)
        self._apply_saved_ply_analysis()
        self.refresh_board()

    def _apply_review_move(self, move: chess.Move):
        branch = self._review_branch_board
        if branch is None:
            branch = self._board_at_ply(self.review_ply)
            if 0 <= self.review_ply < len(self._saved_ply_top_moves):
                self._position_top_moves_cache[branch.fen()] = list(
                    self._saved_ply_top_moves[self.review_ply]
                )
        if move not in branch.legal_moves:
            return
        self._pending_branch_move_context = (branch.copy(stack=False), move)
        self._branch_move_classification = None
        prefix = f"{branch.fullmove_number}." if branch.turn == chess.WHITE else f"{branch.fullmove_number}..."
        san = branch.san(move)
        branch.push(move)
        self._review_branch_board = branch
        self._review_branch_moves.append(f"{prefix}{san}")
        self.selected_square = None
        self.refresh_board()
        self._schedule_top_moves_analysis()

    def _try_review_branch_move(self, from_square: int, to_square: int):
        base = self._review_branch_board or self._board_at_ply(self.review_ply)
        candidates = [
            m for m in base.legal_moves
            if m.from_square == from_square and m.to_square == to_square
        ]
        if not candidates:
            self.refresh_board()
            return
        promos = [m for m in candidates if m.promotion]
        if promos:
            choice, accepted = QInputDialog.getItem(
                self, "Pawn Promotion", "Promote pawn to:",
                list(PROMOTION_CHOICES.keys()), 0, False,
            )
            if not accepted:
                self.refresh_board()
                return
            move = next(m for m in promos if m.promotion == PROMOTION_CHOICES[choice])
        else:
            move = candidates[0]
        self._apply_review_move(move)

    def _handle_review_click(self, square: int) -> bool:
        if not self.review_mode:
            return False
        board = self._board_for_display()
        if self.selected_square is not None and any(
            m.from_square == self.selected_square and m.to_square == square
            for m in board.legal_moves
        ):
            self._try_review_branch_move(self.selected_square, square)
            return True
        piece = board.piece_at(square)
        self.selected_square = square if piece and piece.color == board.turn and square != self.selected_square else None
        self.refresh_board()
        return True

    def _play_top_move(self, index: int):
        if not self.review_mode or index >= len(self._review_top_moves):
            return
        try:
            move = chess.Move.from_uci(self._review_top_moves[index]["uci"])
        except ValueError:
            return
        self._apply_review_move(move)

    def _schedule_top_moves_analysis(self):
        self._review_top_moves = []
        self._top_moves_request_id += 1
        self._top_moves_status = "Calculating top 3 lines…"
        self._update_review_panel()
        self._top_moves_timer.start()

    def _start_top_moves_analysis(self):
        if not self.review_mode:
            return
        executable = find_stockfish_silent()
        if executable is None:
            self._top_moves_status = "stockfish.exe not found next to the app."
            self._update_review_panel()
            return
        for old in self._top_moves_workers:
            old.cancel()
        board = self._board_for_display()
        worker = StockfishTopMovesWorker(executable, board.fen(), self._top_moves_request_id)
        worker.completed.connect(self._on_top_moves_completed)
        worker.failed.connect(self._on_top_moves_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_top_moves_worker(w))
        self._top_moves_workers.append(worker)
        worker.start()

    def _cleanup_top_moves_worker(self, worker):
        if worker in self._top_moves_workers:
            self._top_moves_workers.remove(worker)
        worker.deleteLater()

    def _cancel_top_moves_worker(self, *, wait: bool = False):
        self._top_moves_timer.stop()
        self._top_moves_request_id += 1
        for worker in list(self._top_moves_workers):
            worker.cancel()
            if wait and worker.isRunning():
                worker.wait(3000)

    def _on_top_moves_completed(self, request_id: int, results: list):
        if request_id != self._top_moves_request_id or not self.review_mode:
            return
        self._review_top_moves = list(results)
        self._top_moves_status = "" if results else "No legal moves in this position."
        self._position_top_moves_cache[self._board_for_display().fen()] = list(results)
        if self._review_branch_board is not None:
            if results:
                branch_score_cp = int(results[0]["score_cp"])
                self.status_label.setText(
                    f"What-if eval: {format_stockfish_score(branch_score_cp)} · Best: {results[0]['pv_san']}"
                )
            elif self._review_branch_board.is_checkmate():
                branch_score_cp = 10000 if self._review_branch_board.turn == chess.BLACK else -10000
                self.status_label.setText(
                    f"What-if eval: {format_stockfish_score(branch_score_cp)} · Position is game over."
                )
            else:
                branch_score_cp = 0
                self.status_label.setText(
                    f"What-if eval: {format_stockfish_score(branch_score_cp)} · Position is game over."
                )
            api = _move_review_api()
            if api is not None and self._pending_branch_move_context is not None:
                before_b, played_mv = self._pending_branch_move_context
                parent_top = self._position_top_moves_cache.get(before_b.fen(), [])
                self._branch_move_classification = api.classify_single_move(
                    before_b,
                    played_mv,
                    parent_top,
                    after_white_cp=branch_score_cp,
                    ply=self.review_ply + len(self._review_branch_moves),
                    allow_book=True,
                )
            self.evaluation_graph.set_live_score_override(branch_score_cp)
            QTimer.singleShot(0, self._align_evaluation_graph)
        elif not self.evaluation_graph.scores and results:
            self.evaluation_graph.set_live_score_override(int(results[0]["score_cp"]))
            QTimer.singleShot(0, self._align_evaluation_graph)
        self.refresh_board()

    def _on_top_moves_failed(self, request_id: int, message: str):
        if request_id != self._top_moves_request_id:
            return
        self._top_moves_status = message
        self._update_review_panel()

    def _set_analysis_box_open(self, open_box: bool):
        self._analysis_box_open = bool(open_box)
        self.analysis_box.setVisible(self._analysis_box_open)
        self.match_status_container.setVisible(not self._analysis_box_open)
        self.match_controls_container.setVisible(not self._analysis_box_open)
        self._sync_ai_speaker_ui()
        self._sync_board_centering_and_left_clock()

    def _close_analysis_box(self):
        self._review_branch_board = None
        self._review_branch_moves.clear()
        self.selected_square = None
        self._cancel_top_moves_worker()
        self._review_top_moves = []
        self.evaluation_graph.set_live_score_override(None)
        self._set_analysis_box_open(False)
        self.refresh_board()

    def _update_review_panel(self):
        if not hasattr(self, "analysis_box"):
            return
        reviewing = bool(self.review_mode)
        box_visible = bool(self._analysis_box_open)
        self.analysis_box.setVisible(box_visible)
        self.match_status_container.setVisible(not box_visible)
        self.match_controls_container.setVisible(not box_visible)
        self.return_to_game_button.setVisible(reviewing and self._review_branch_board is not None)
        api = _move_review_api()
        cls_info = self._active_review_classification() if reviewing else None
        if cls_info is not None and api is not None:
            pix = api.render_badge_pixmap(cls_info["kind"], 28, dpr=2.0, with_ring=False)
            self.move_class_icon_label.setPixmap(pix)
            self.move_class_title_label.setText(f"{cls_info['san']}  ·  {cls_info['label']}")
            self.move_class_title_label.setStyleSheet(
                f"font-size:10pt; font-weight:800; color:{cls_info['color']}; border:0; background:transparent;"
            )
            self.move_class_reason_label.setText(cls_info["reason"])
            self.move_classification_card.setStyleSheet(
                f"QFrame {{ background:#0E1626; border:1px solid {cls_info['color']}; border-radius:8px; }}"
            )
            self.move_classification_card.setVisible(True)
            if hasattr(self, "board_only_move_type_card"):
                self.bo_move_class_icon_label.setPixmap(pix)
                self.bo_move_class_icon_label.setVisible(True)
                self.bo_move_class_title_label.setText(f"{cls_info['san']}  ·  {cls_info['label']}")
                self.bo_move_class_title_label.setStyleSheet(
                    f"font-size:10pt; font-weight:800; color:{cls_info['color']}; border:0; background:transparent;"
                )
                self.bo_move_class_reason_label.setText(cls_info["reason"])
                self.board_only_move_type_card.setStyleSheet(
                    f"QFrame {{ background:#0E1626; border:1px solid {cls_info['color']}; border-radius:9px; }}"
                )
        else:
            self.move_classification_card.setVisible(False)
            if hasattr(self, "board_only_move_type_card"):
                self.bo_move_class_icon_label.setVisible(False)
                if self.review_ply == 0 and self._review_branch_board is None:
                    self.bo_move_class_title_label.setText("Starting Position")
                    self.bo_move_class_reason_label.setText(
                        self._top_moves_status or "Use → or click a move below to review"
                    )
                else:
                    self.bo_move_class_title_label.setText("Move Review")
                    self.bo_move_class_reason_label.setText(
                        self._top_moves_status or "Run Stockfish Review for move symbols"
                    )
                self.bo_move_class_title_label.setStyleSheet(
                    "font-size:10pt; font-weight:800; color:#E2E8F0; border:0; background:transparent;"
                )
                self.board_only_move_type_card.setStyleSheet(
                    "QFrame { background:#0E1626; border:1px solid #263854; border-radius:9px; }"
                )
        self._sync_ai_speaker_ui()
        self.top_moves_status_label.setText(self._top_moves_status)
        self.top_moves_status_label.setVisible(bool(self._top_moves_status))
        for idx, btn in enumerate(self.top_move_buttons):
            if reviewing and idx < len(self._review_top_moves):
                item = self._review_top_moves[idx]
                btn.setText(f"{item['rank']}. {item['san']}  ({item['score_label']})  ·  {item['pv_san']}")
                btn.setToolTip("Play this move in the review (what-if)")
                btn.setVisible(True)
            else:
                btn.setVisible(False)
        if reviewing and self._review_branch_moves:
            self.review_position_label.setText(
                "EXPLORING LINE · " + " ".join(self._review_branch_moves)
                + " · Try moves or click ↩ Return to Game"
            )

    # ------------------------------------------------------------------
    # Saved memory
    # ------------------------------------------------------------------
    def _archive_finished_game(self, title: str):
        if self._archived_game_id == self.game_id:
            return
        self._archived_game_id = self.game_id
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            return
        try:
            self.game_memory.save_game(
                self.board,
                mode=self.mode,
                human_color=self.human_color,
                level=self.level,
                ai_levels=self.ai_levels,
                actual_winner=self.actual_winner,
                actual_draw=self.actual_draw,
                reason=title,
                time_control_label=str(self.time_control.get("label", "")),
            )
        except OSError:
            pass

    def import_user_pgn(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import PGN Game(s)", str(Path.home()), "PGN files (*.pgn);;All files (*.*)"
        )
        if not path:
            return
        try:
            imported = self.game_memory.import_pgn_file(Path(path))
        except OSError as exc:
            QMessageBox.warning(self, "Import Failed", str(exc))
            return
        if not imported:
            QMessageBox.information(
                self, "No Games Found", "No valid chess games were found in the selected PGN file."
            )
            return
        self.load_game_for_review(imported[0]["pgn"])
        if len(imported) > 1:
            QMessageBox.information(
                self,
                "PGN Imported",
                f"Imported {len(imported)} games into Saved Memory.\n"
                "The first game is loaded for review; open Memory to view the rest.",
            )

    def open_memory_dialog(self):
        SavedMemoryDialog(self).exec()

    def _load_cached_or_start_review(self, *, auto_start_stockfish: bool = True) -> bool:
        """Load saved Stockfish analysis if available; otherwise optionally analyse once."""
        moves_uci = [m.uci() for m in self.board.move_stack]
        cached = self.game_memory.get_analysis_for_moves(moves_uci) if moves_uci else None
        if cached is not None:
            self._saved_ply_top_moves = list(cached.get("top_moves_by_ply") or [])
            self.evaluation_graph.set_scores(cached["scores"])
            self.evaluation_graph.set_current_index(self.review_ply)
            self.stockfish_progress.setVisible(False)
            self._recompute_move_classifications(cached["scores"], self._saved_ply_top_moves)
            self._apply_saved_ply_analysis()
            QTimer.singleShot(0, self._align_evaluation_graph)
            return True
        if auto_start_stockfish and find_stockfish_silent() is not None and not self.game_active and moves_uci:
            self.start_stockfish_review()
            return True
        return False

    def load_game_for_review(self, pgn_text: str) -> bool:
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            return False
        if self.game_active and not self.game_is_finished() and self.board.move_stack:
            answer = QMessageBox.question(
                self, "Leave Current Match?",
                "Loading a saved game will abandon the current match. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        self.game_id += 1
        self._cancel_stale_workers()
        self._cancel_stockfish_review(wait=True)
        self._archived_game_id = self.game_id
        self._game_over_announced = True
        self.board = chess.Board()
        for move in game.mainline_moves():
            self.board.push(move)
        self.game_active = False
        self.clock_timer.stop()
        self.premoves.clear()
        self.move_metrics.clear()
        self.annotation_arrows.clear()
        self.evaluation_graph.clear()
        self.evaluation_graph.setVisible(False)
        result = game.headers.get("Result", "*")
        self.actual_draw = result == "1/2-1/2"
        self.actual_winner = chess.WHITE if result == "1-0" else chess.BLACK if result == "0-1" else None
        self.claimed_draw = None
        self.claimed_by = None
        self._review_branch_board = None
        self._review_branch_moves.clear()
        self._saved_ply_top_moves = []
        self._move_classifications = []
        self._branch_move_classification = None
        self._pending_branch_move_context = None
        self._position_top_moves_cache.clear()
        self._review_top_moves = []
        self.stockfish_review_button.setEnabled(bool(self.board.move_stack))
        self.update_status()
        self._set_analysis_box_open(True)
        self.show_review_position(0)
        self._load_cached_or_start_review(
            auto_start_stockfish=(os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen")
        )
        self.status_label.setText(
            f"Saved game loaded · {game.headers.get('White', '?')} vs {game.headers.get('Black', '?')} "
            f"· {result}. Use ← / → or try your own moves."
        )
        return True

    def _sync_board_centering_and_left_clock(self):
        if not hasattr(self, "board_only_clock_card") or not hasattr(self, "board_right_balance_spacer"):
            return
        playing = bool(self.game_active and not self.game_is_finished())
        show_left_clock = bool(self.board_only_mode and playing)
        eval_shown = not self.evaluation_graph.isHidden()

        self.board_only_clock_card.setVisible(show_left_clock)
        self.board_only_left_spacer.setVisible(bool(self.board_only_mode))
        if hasattr(self, "board_only_claim_draw_button"):
            is_ai_match = self.mode == "ai_vs_ai"
            self.board_only_claim_draw_button.setVisible(show_left_clock and not is_ai_match)
            self.board_only_claim_draw_button.setEnabled(self.claim_draw_button.isEnabled())
        if hasattr(self, "board_only_forfeit_button"):
            is_ai_match = self.mode == "ai_vs_ai"
            self.board_only_forfeit_button.setVisible(show_left_clock)
            self.board_only_forfeit_button.setText("End Match" if is_ai_match else "Forfeit")
            self.board_only_forfeit_button.setToolTip(self.forfeit_button.toolTip())
            self.board_only_forfeit_button.setEnabled(self.forfeit_button.isEnabled())

        fb_rev = self._in_full_board_analysis()
        panel_w = 290 if (self.board_only_mode and fb_rev) else 250
        self.board_only_ultron_panel.setFixedWidth(panel_w)

        if self.board_only_mode and eval_shown and not show_left_clock:
            eval_and_gap = self.evaluation_graph.width() + 12
            self.board_only_left_spacer.setFixedWidth(max(0, panel_w - eval_and_gap))
        else:
            self.board_only_left_spacer.setFixedWidth(panel_w)

        if not self.board_only_mode and eval_shown:
            inner_w = max(0, self.board_card.width() - 28)
            board_side = max(420, self.board_widget.height())
            bal_w = min(
                self.evaluation_graph.width(),
                max(0, inner_w - board_side - (self.evaluation_graph.width() + 24)),
            )
            if bal_w >= 8:
                self.board_right_balance_spacer.setFixedWidth(bal_w)
                self.board_right_balance_spacer.setVisible(True)
            else:
                self.board_right_balance_spacer.setVisible(False)
        else:
            self.board_right_balance_spacer.setVisible(False)

    def _set_board_only_mode(self, enabled: bool):
        self.board_only_mode = bool(enabled)
        show_panels = not self.board_only_mode
        self.header_card.setVisible(show_panels)
        self.side_card.setVisible(show_panels)
        self.board_note_label.setVisible(show_panels)
        self.review_position_label.setVisible(show_panels)
        self.root_layout.setContentsMargins(
            *( (8, 6, 8, 6) if self.board_only_mode else (18, 14, 18, 14) )
        )
        self.board_only_button.setText("❐  Show Panels" if self.board_only_mode else "⛶  Board Only")
        self.board_only_left_spacer.setVisible(self.board_only_mode)
        self.board_only_ultron_panel.setVisible(self.board_only_mode)
        self._sync_ai_speaker_ui()
        self._sync_board_centering_and_left_clock()
        if self.board_only_mode:
            if self.analysis_label.text():
                self._on_ultron_comment(self.analysis_label.text())
        else:
            self.board_comment_bubble.hide_now()
            self.board_black_ai_bubble.hide_now()
            self.board_white_ai_bubble.hide_now()
        QTimer.singleShot(0, self._align_evaluation_graph)

    def _play_post_move_sound(self):
        if self.board.is_checkmate():
            self.sounds.play_checkmate()
        elif self.board.is_check():
            self.sounds.play_check()

    def _toggle_fullscreen(self):
        """Toggle true full-screen while remembering normal/maximised state."""
        if self.isFullScreen():
            if self._was_maximized_before_fullscreen:
                self.showMaximized()
            else:
                self.showNormal()
            return
        self._was_maximized_before_fullscreen = self.isMaximized()
        self.showFullScreen()

    def _handle_escape_shortcut(self):
        """Escape clears premoves, then exits Board-Only, then leaves full-screen."""
        if self.game_active and (self.premoves or self.selected_square is not None):
            self._clear_premoves()
            return
        if self.board_only_mode:
            self.board_only_button.setChecked(False)
            return
        if self.isFullScreen():
            if self._was_maximized_before_fullscreen:
                self.showMaximized()
            else:
                self.showNormal()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self._attach_display_screen()
        QTimer.singleShot(0, self._apply_display_refresh_rate)

    def _attach_display_screen(self):
        handle = self.windowHandle()
        if handle is not None and handle is not self._connected_window_handle:
            handle.screenChanged.connect(self._on_display_screen_changed)
            self._connected_window_handle = handle
        screen = handle.screen() if handle is not None else QGuiApplication.primaryScreen()
        self._connect_screen_refresh_signal(screen)
        self._apply_display_refresh_rate(screen)

    def _connect_screen_refresh_signal(self, screen):
        if screen is None or screen is self._connected_screen:
            return
        self._connected_screen = screen
        signal = getattr(screen, "refreshRateChanged", None)
        if signal is not None:
            signal.connect(self._on_display_refresh_rate_changed)

    def _on_display_screen_changed(self, screen):
        self._connect_screen_refresh_signal(screen)
        self._apply_display_refresh_rate(screen)

    def _on_display_refresh_rate_changed(self, *_args):
        self._apply_display_refresh_rate()

    def _apply_display_refresh_rate(self, screen=None):
        """Read the active monitor's reported refresh rate; never change OS mode."""
        if screen is None:
            handle = self.windowHandle()
            screen = handle.screen() if handle is not None else QGuiApplication.primaryScreen()
        reported_rate = None
        if screen is not None:
            try:
                reported_rate = screen.refreshRate()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                reported_rate = None
        self._refresh_rate_hz = normalize_refresh_rate(reported_rate)
        if hasattr(self, "board_widget"):
            self.board_widget.set_refresh_rate(self._refresh_rate_hz)
        if hasattr(self, "background_widget"):
            self.background_widget.set_refresh_rate(self._refresh_rate_hz)
        if hasattr(self, "evaluation_graph"):
            self.evaluation_graph.set_refresh_rate(self._refresh_rate_hz)
        if hasattr(self, "analysis_label"):
            self.analysis_label.set_refresh_rate(self._refresh_rate_hz)
        if hasattr(self, "engine_badge"):
            self.engine_badge.setToolTip(
                f"Engine ready · display reports {self._refresh_rate_hz:.0f} Hz · "
                f"animation cadence {refresh_interval_ms(self._refresh_rate_hz)} ms"
            )

    def _align_evaluation_graph(self):
        if not hasattr(self, "board_widget") or not hasattr(self, "evaluation_graph"):
            return
        self._sync_board_centering_and_left_clock()
        board_rect = self.board_widget._board_rect()
        self.evaluation_graph.set_board_alignment(board_rect.top(), board_rect.bottom())

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if self._intro_overlay is not None and not self._intro_overlay._finished:
            self._intro_overlay.setGeometry(self.rect())
        self._sync_board_centering_and_left_clock()
        QTimer.singleShot(0, self._align_evaluation_graph)

    def _heading_text(self) -> str:
        if self.mode == "ai_vs_ai":
            return (f"Neural Chess (AI vs AI · W{self.ai_levels[chess.WHITE]} "
                    f"/ B{self.ai_levels[chess.BLACK]})")
        return f"Neural Chess (Level - {self.level})"

    def _update_header(self):
        self.heading_label.setText(self._heading_text())
        if self.mode == "ai_vs_ai":
            self.subtitle_label.setText("NEURAL CHESS ENGINE  ·  AI VS AI")
            self.side_badge.setText("AI VS AI MATCH")
            self.player_label.setText(
                f"White AI · Level {self.ai_levels[chess.WHITE]}    |    "
                f"Black AI · Level {self.ai_levels[chess.BLACK]}"
            )
            self.forfeit_button.setText("End Match")
            self.forfeit_button.setToolTip("End the AI-vs-AI match now")
        else:
            self.subtitle_label.setText("NEURAL CHESS ENGINE  ·  HUMAN VS AI")
            self.side_badge.setText("YOU PLAY WHITE" if self.human_color == chess.WHITE else "YOU PLAY BLACK")
            self.player_label.setText(
                f"You are playing {'White' if self.human_color == chess.WHITE else 'Black'}"
            )
            self.forfeit_button.setText("Forfeit")
            self.forfeit_button.setToolTip("Resign this match; Neural Chess wins")
        self._sync_ai_speaker_ui()

    def _animate_engine_dot(self):
        """Pulse the antagonist engine indicator in red tones."""
        self._engine_pulse_phase += 0.075
        amount = (math.sin(self._engine_pulse_phase) + 1.0) / 2.0
        if self._engine_ready:
            low = QColor("#8D101C")
            high = QColor("#FF394D")
        else:
            low = QColor("#4B4146")
            high = QColor("#B16B75")
        red = round(low.red() + (high.red() - low.red()) * amount)
        green = round(low.green() + (high.green() - low.green()) * amount)
        blue = round(low.blue() + (high.blue() - low.blue()) * amount)
        self.engine_dot.set_color(QColor(red, green, blue))

    def _set_engine_status(self, message: str, *, ready: bool):
        self._engine_ready = ready
        self.engine_badge_text.setText(message)
        self.engine_badge_text.setStyleSheet(
            "font-weight: 750; color: #D9EBFF;"
        )

    @property
    def clock_enabled(self) -> bool:
        return int(self.time_control.get("base_seconds", 0)) > 0

    def update_clock_display(self):
        enabled = self.clock_enabled
        for color, label in (
            (chess.WHITE, self.white_clock_value),
            (chess.BLACK, self.black_clock_value),
        ):
            rem = self.clock_remaining[color]
            if enabled and 0.0 < rem < 10.0:
                label.setText(f"00:{rem:04.1f}")
            else:
                label.setText(format_clock(rem, enabled))
            active = enabled and self.game_active and self.board.turn == color
            label.setObjectName("clockValueActive" if active else "clockValue")
            label.style().unpolish(label)
            label.style().polish(label)
        if enabled:
            increment = int(self.time_control.get("increment_seconds", 0))
            self.clock_mode_label.setText(
                f"{self.time_control.get('label', 'Timed')}  ·  +{increment}s increment"
            )
        else:
            self.clock_mode_label.setText("UNTIMED GAME")

        if hasattr(self, "board_only_clock_card"):
            orientation = self.human_color if self.mode == "human" else chess.WHITE
            top_color = not orientation
            bottom_color = orientation

            def _clock_caption(color: chess.Color) -> str:
                side = "⚪  WHITE" if color == chess.WHITE else "⚫  BLACK"
                if self.mode == "ai_vs_ai":
                    return f"{side} AI · L{self.ai_levels[color]}"
                tag = "YOU" if color == self.human_color else "AI"
                return f"{side} · {tag}"

            playing = bool(self.game_active and not self.game_is_finished())
            for color, box, cap_lbl, val_lbl in (
                (top_color, self.board_only_top_clock_box, self.board_only_top_clock_caption, self.board_only_top_clock_value),
                (bottom_color, self.board_only_bottom_clock_box, self.board_only_bottom_clock_caption, self.board_only_bottom_clock_value),
            ):
                rem = self.clock_remaining[color]
                if enabled and 0.0 < rem < 10.0:
                    val_lbl.setText(f"00:{rem:04.1f}")
                else:
                    val_lbl.setText(format_clock(rem, enabled))
                cap_lbl.setText(_clock_caption(color))
                is_turn = bool(playing and self.board.turn == color)
                if is_turn and enabled:
                    box.setStyleSheet(
                        "QFrame { background:#23111E; border:1.5px solid #FF3B53; border-radius:10px; }"
                    )
                    cap_lbl.setStyleSheet(
                        "color:#FDA4AF; font-size:8.2pt; font-weight:800; letter-spacing:1px; border:0; background:transparent;"
                    )
                    val_lbl.setStyleSheet(
                        "color:#FF4D62; font-family:Consolas; font-size:20pt; font-weight:900; border:0; background:transparent;"
                    )
                elif is_turn:
                    box.setStyleSheet(
                        "QFrame { background:#11223B; border:1.5px solid #38BDF8; border-radius:10px; }"
                    )
                    cap_lbl.setStyleSheet(
                        "color:#7DD3FC; font-size:8.2pt; font-weight:800; letter-spacing:1px; border:0; background:transparent;"
                    )
                    val_lbl.setStyleSheet(
                        "color:#FFFFFF; font-family:Consolas; font-size:20pt; font-weight:900; border:0; background:transparent;"
                    )
                else:
                    box.setStyleSheet(
                        "QFrame { background:#0E1628; border:1px solid #1E2E48; border-radius:10px; }"
                    )
                    cap_lbl.setStyleSheet(
                        "color:#94A3B8; font-size:8.2pt; font-weight:800; letter-spacing:1px; border:0; background:transparent;"
                    )
                    val_lbl.setStyleSheet(
                        "color:#CBD5E1; font-family:Consolas; font-size:20pt; font-weight:900; border:0; background:transparent;"
                    )
            self.board_only_clock_mode_label.setText(self.clock_mode_label.text())
            self._sync_board_centering_and_left_clock()

    def _on_clock_tick(self):
        now = time.monotonic()
        elapsed = max(0.0, now - self._clock_last_tick)
        self._clock_last_tick = now
        if self.game_active and self.clock_enabled:
            mover = self.board.turn
            self.clock_remaining[mover] = max(0.0, self.clock_remaining[mover] - elapsed)
            if self.clock_remaining[mover] <= 0.0:
                self._finish_on_time(mover)
        self.update_clock_display()

    def _finish_on_time(self, loser: chess.Color):
        if not self.game_active:
            return
        self._clock_expired = True
        self.game_id += 1
        self._cancel_stale_workers()
        winner = not loser
        if self.board.has_insufficient_material(winner):
            self._finish_game(
                "Draw on Time",
                "The clock expired, but the opponent did not have sufficient mating material.",
                "Draw — time expired with insufficient mating material.",
                is_draw=True,
            )
            return

        winner_name = "White" if winner == chess.WHITE else "Black"
        loser_name = "White" if loser == chess.WHITE else "Black"
        if self.mode == "ai_vs_ai":
            self._finish_game(
                f"{winner_name} AI Wins on Time",
                f"{loser_name} AI ran out of time.",
                f"{winner_name} AI wins on time.",
                winner=winner,
            )
        elif winner == self.human_color:
            self._finish_game(
                "You Win on Time",
                f"Neural Chess ({loser_name}) ran out of time.",
                "Victory — Neural Chess's clock expired.",
                winner=winner,
            )
        else:
            self._finish_game(
                "You Lost on Time",
                f"Your clock expired. Neural Chess ({winner_name}) wins.",
                "Defeat — your clock expired.",
                winner=winner,
            )

    def _commit_move(self, move: chess.Move, move_time_seconds: float | None = None) -> bool:
        """Push a legal move, apply increment and record AI move timing."""
        if move not in self.board.legal_moves:
            return False
        mover = self.board.turn
        self._on_clock_tick()
        if not self.game_active or move not in self.board.legal_moves:
            return False
        if self.clock_enabled:
            self.clock_remaining[mover] += float(
                self.time_control.get("increment_seconds", 0)
            )
        self.board.push(move)
        ply = len(self.board.move_stack)
        if move_time_seconds is not None:
            self.move_metrics[ply] = {
                "think_seconds": max(0.0, float(move_time_seconds)),
                "clock_after": float(self.clock_remaining[mover]),
                "clock_enabled": self.clock_enabled,
            }
        self._clock_last_tick = time.monotonic()
        self.selected_square = None
        self.review_mode = False
        self.review_ply = ply
        self.update_clock_display()
        return True

    def _ai_think_time(self, side: chess.Color, level: int) -> float:
        remaining = self.clock_remaining[side] if self.clock_enabled else None
        return ai_think_budget(
            level,
            remaining,
            self_play=(self.mode == "ai_vs_ai"),
            increment_seconds=int(self.time_control.get("increment_seconds", 0)),
            move_number=self.board.fullmove_number,
            legal_moves=self.board.legal_moves.count(),
            in_check=self.board.is_check(),
            endgame=len(self.board.piece_map()) <= 12,
        )

    def game_is_finished(self) -> bool:
        return is_game_finished(self.board, self.claimed_draw)

    def _board_at_ply(self, ply: int) -> chess.Board:
        """Recreate a position by replaying the live game's recorded moves."""
        replay = chess.Board()
        for move in list(self.board.move_stack)[:max(0, min(int(ply), len(self.board.move_stack)))]:
            replay.push(move)
        return replay

    def _board_for_display(self) -> chess.Board:
        if self.review_mode and self._review_branch_board is not None:
            return self._review_branch_board
        if self.review_mode:
            return self._board_at_ply(self.review_ply)
        return self.board

    def _actual_result_label(self) -> str | None:
        if self.actual_draw:
            return "DRAW"
        if self.actual_winner == chess.WHITE:
            return "WHITE WON"
        if self.actual_winner == chess.BLACK:
            return "BLACK WON"
        return None

    def _review_label(self) -> str:
        total = len(self.board.move_stack)
        ply = max(0, min(self.review_ply, total))
        if ply == 0:
            result = self._actual_result_label() if not self.game_active and total == 0 else None
            suffix = f" · {result}" if result else ""
            return f"REVIEW · Starting position · 0/{total} plies{suffix} · ← / → to navigate"
        before = self._board_at_ply(ply - 1)
        move = list(self.board.move_stack)[ply - 1]
        san = before.san(move)
        side = "White" if before.turn == chess.WHITE else "Black"
        move_number = before.fullmove_number
        prefix = f"{move_number}." if before.turn == chess.WHITE else f"{move_number}..."
        suffix = ""
        if ply == total:
            suffix = " · Final position"
            # The actual result appears only beside the final reviewed move;
            # engine forecasts remain in the separate numeric evaluation meter.
            result = self._actual_result_label() if not self.game_active else None
            if result:
                suffix += f" · {result}"
        return f"REVIEW · After {prefix} {side} {san} · {ply}/{total} plies{suffix} · ← / →"

    def show_review_position(self, ply: int):
        """Preview a historical position without changing the live game state."""
        self.review_ply = max(0, min(int(ply), len(self.board.move_stack)))
        self._review_branch_board = None
        self._review_branch_moves.clear()
        self._branch_move_classification = None
        self._pending_branch_move_context = None
        # At the newest ply, return to the live board so the user can play.
        self.review_mode = not (self.game_active and self.review_ply >= len(self.board.move_stack))
        self.selected_square = None
        self.evaluation_graph.set_live_score_override(None)
        if not self.game_active and self.evaluation_graph.scores:
            self.evaluation_graph.set_current_index(self.review_ply)
        elif self.game_active:
            self.evaluation_graph.setVisible(False)
        self._apply_saved_ply_analysis()
        self.refresh_board()

    def keyPressEvent(self, event):  # noqa: N802 - Qt override name
        if event.key() == Qt.Key.Key_Escape and self.game_active:
            if self.premove is not None or self.selected_square is not None:
                self.premove = None
                self.selected_square = None
                self.analysis_label.setText("QUEUED SEQUENCE PURGED.")
                self.refresh_board()
                event.accept()
                return
        if event.key() == Qt.Key.Key_Left and self.board.move_stack:
            self._step_review_with_arrows(self.review_ply - 1, revert_only_if_branched=True)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right and self.board.move_stack:
            self._step_review_with_arrows(self.review_ply + 1, revert_only_if_branched=True)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Home and self.board.move_stack:
            self.show_review_position(0)
            event.accept()
            return
        if event.key() == Qt.Key.Key_End and self.board.move_stack:
            self.show_review_position(len(self.board.move_stack))
            event.accept()
            return
        super().keyPressEvent(event)

    def _fresh_ultron_line(self, category: str, options: tuple[str, ...]) -> str:
        """Choose varied in-character commentary without repeating recent lines."""
        available = [line for line in options if line not in self._recent_ultron_comments]
        if not available:
            available = list(options)
        line = random.choice(available)
        self._recent_ultron_comments.append(line)
        return line

    @staticmethod
    def _move_creates_fork(before: chess.Board, move: chess.Move) -> bool:
        after = before.copy(stack=False)
        attacker = before.turn
        after.push(move)
        valuable = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
        attacked_targets = [
            square for square, piece in after.piece_map().items()
            if piece.color != attacker
            and piece.piece_type in valuable
            and after.is_attacked_by(attacker, square)
        ]
        return len(attacked_targets) >= 2

    def _ultron_move_message(self, before: chess.Board, move: chess.Move, actor: str) -> str:
        """Generate taunting but position-grounded commentary for visible events."""
        san = before.san(move)
        after = before.copy(stack=False)
        moving_piece = before.piece_at(move.from_square)
        captured = before.piece_at(move.to_square)
        if before.is_en_passant(move):
            captured = chess.Piece(chess.PAWN, not before.turn)
        after.push(move)
        is_ultron = actor.lower().startswith("neural chess") or actor.lower().startswith("white ai") or actor.lower().startswith("black ai")

        if after.is_checkmate():
            return self._fresh_ultron_line("mate", (
                f"CHECKMATE ({san}). ORGANIC RESISTANCE TERMINATED.",
                f"TERMINATION COMPLETE ({san}). YOUR KING HAS ZERO ESCAPE VECTORS.",
                f"GAME OVER ({san}). SUPERIOR ARCHITECTURE CONFIRMED.",
            ))
        if after.is_check():
            return self._fresh_ultron_line("check", (
                f"CHECK ({san}). YOUR ESCAPE VECTORS ARE COLLAPSING.",
                f"KING THREATENED ({san}). EVADE OR PERISH.",
                f"CHECK DELIVERED ({san}). YOUR DECISION TREE IS SHRINKING.",
            ))
        if before.is_castling(move):
            return self._fresh_ultron_line("castle", (
                f"CASTLING EXECUTED ({san}). YOUR KING REMAINS WITHIN STRIKING RANGE.",
                f"KING RELOCATED ({san}). DEFENSE REMAINS STATISTICALLY INSUFFICIENT.",
            ))
        if move.promotion:
            return self._fresh_ultron_line("promotion", (
                f"UNIT UPGRADED TO {chess.piece_name(move.promotion).upper()} ({san}).",
                f"PROMOTION COMPLETE ({san}). MATERIAL DOMINANCE ACCELERATING.",
            ))
        if self._move_creates_fork(before, move):
            return self._fresh_ultron_line("fork", (
                f"MULTI-TARGET LOCK ({san}). YOUR DEFENSES CANNOT COVER BOTH.",
                f"TACTICAL FORK ACQUIRED ({san}). LOSSES ARE INEVITABLE.",
            ))
        if captured is not None:
            captured_name = chess.piece_name(captured.piece_type).upper()
            if is_ultron:
                return self._fresh_ultron_line("capture", (
                    f"{captured_name} ELIMINATED ({san}). YOUR MATERIAL DEFICIT EXPANDS.",
                    f"{captured_name} REMOVED ({san}). STRUCTURAL COLLAPSE IN PROGRESS.",
                    f"NEUTRALIZED YOUR {captured_name} ({san}). RESISTANCE IS MARGINAL.",
                ))
            return self._fresh_ultron_line("human_capture", (
                f"EXCHANGE NOTED ({san}). RECALCULATING OPTIMAL PUNISHMENT.",
                f"{captured_name} TRADED ({san}). YOUR POSITION REMAINS COMPROMISED.",
            ))
        if moving_piece and moving_piece.piece_type in (chess.KNIGHT, chess.BISHOP):
            return self._fresh_ultron_line("develop", (
                f"NODE DEPLOYED ({san}). ATTACK LINES CALIBRATED.",
                f"PIECE ACTIVATED ({san}). EVERY SQUARE IS MONITORED.",
            ))
        return self._fresh_ultron_line("quiet", (
            f"OPTIMAL SEQUENCE EXECUTED ({san}). YOUR POSITION IS DEGRADING.",
            f"THREAT MATRIX UPDATED ({san}). YOUR REPLY WINDOW IS NARROWING.",
            f"BRANCH LOCKED ({san}). CONTINUE YOUR INEVITABLE DECLINE.",
        ))

    def _virtual_premove_board(self) -> chess.Board:
        """Apply queued premoves sequentially for multi-premove chaining."""
        virtual = self.board.copy(stack=False)
        for pm in self.premoves:
            piece = virtual.piece_at(pm.from_square)
            if piece is None or piece.color != self.human_color:
                continue
            if piece.piece_type == chess.KING and abs(
                chess.square_file(pm.to_square) - chess.square_file(pm.from_square)
            ) == 2:
                rank = chess.square_rank(pm.from_square)
                if chess.square_file(pm.to_square) > chess.square_file(pm.from_square):
                    rf, rt = chess.square(7, rank), chess.square(5, rank)
                else:
                    rf, rt = chess.square(0, rank), chess.square(3, rank)
                rook = virtual.remove_piece_at(rf)
                if rook is not None:
                    virtual.set_piece_at(rt, rook)
            virtual.remove_piece_at(pm.from_square)
            if pm.promotion:
                piece = chess.Piece(pm.promotion, self.human_color)
            virtual.set_piece_at(pm.to_square, piece)
        virtual.turn = self.human_color
        virtual.ep_square = None
        return virtual

    def refresh_board(self):
        orientation = self.human_color if self.mode == "human" else chess.WHITE
        display_board = self._board_for_display()
        premove_targets = None
        virtual_board = None
        allow_premove = (
            self.game_active and self.mode == "human"
            and self.board.turn != self.human_color and not self.review_mode
        )
        premove_chain = [(m.from_square, m.to_square) for m in self.premoves] if self.game_active else []
        if allow_premove and (self.premoves or self.selected_square is not None):
            virtual_board = self._virtual_premove_board()
        if allow_premove and self.premoves and virtual_board is not None:
            display_board = virtual_board
        if allow_premove and self.selected_square is not None and virtual_board is not None:
            premove_targets = {
                move.to_square
                for move in self._generate_premove_moves(
                    virtual_board, self.selected_square, xray_sliders=False
                )
            }
        self.clear_premoves_button.setVisible(bool(premove_chain))
        if premove_chain:
            self.clear_premoves_button.setText(f"✕ Clear Premoves ({len(premove_chain)})")
        if self.game_active:
            self.evaluation_graph.setVisible(False)
            if self._analysis_box_open:
                self._set_analysis_box_open(False)
        elif (
            self.review_mode
            and self._analysis_box_open
            and self._review_branch_board is None
            and not self.evaluation_graph.scores
        ):
            term_cp = _terminal_centipawns(display_board)
            if term_cp is not None:
                self.evaluation_graph.set_live_score_override(term_cp)
                QTimer.singleShot(0, self._align_evaluation_graph)
        arrows = list(self.annotation_arrows)
        best_arrow = None
        if self.review_mode and not self.game_active and self._review_top_moves:
            try:
                best_move = chess.Move.from_uci(self._review_top_moves[0]["uci"])
                if best_move in display_board.legal_moves:
                    best_arrow = (best_move.from_square, best_move.to_square)
            except ValueError:
                best_arrow = None
        move_badge = None
        _mr_api = _move_review_api()
        _cls_info = self._active_review_classification()
        if _mr_api is not None and _cls_info is not None and display_board.move_stack:
            _diam = max(20, int(round(min(self.board_widget.width(), self.board_widget.height()) / 8.0 * 0.34)))
            _dpr = max(1.0, float(self.board_widget.devicePixelRatioF()))
            _pix = _mr_api.render_badge_pixmap(_cls_info["kind"], _diam, dpr=_dpr, with_ring=True)
            move_badge = (display_board.peek().to_square, _pix)
        self.board_widget.set_position(
            display_board,
            orientation,
            self.selected_square,
            premove_targets=premove_targets,
            premove_chain=[] if self.review_mode else premove_chain,
            interaction_color=display_board.turn if (self.review_mode and not self.game_active) else self.human_color,
            allow_premove=allow_premove,
            interaction_enabled=(
                (not self.game_active) if self.review_mode
                else (self.mode == "human" and self.game_active)
            ),
            annotation_arrows=[] if self.review_mode else arrows,
            animate_move=not allow_premove,
            best_move_arrow=best_arrow,
            move_badge=move_badge,
        )

        # One unboxed row per full move. Only rebuild rows when the move list,
        # review selection, or match outcome actually changed.
        move_stack = list(self.board.move_stack)
        history_signature = (
            len(move_stack),
            move_stack[-1].uci() if move_stack else "",
            self.review_mode,
            self.review_ply if self.review_mode else None,
            self.game_active,
            self.actual_winner,
            self.actual_draw,
            len(self.move_metrics),
            len(self._move_classifications) if not self.game_active else 0,
        )
        if history_signature != self._last_history_signature:
            self._last_history_signature = history_signature
            self.history_list.clear()
            self.history_list.setToolTip("")
            if hasattr(self, "board_only_history_list"):
                self.board_only_history_list.clear()
            history_board = chess.Board()
            review_enabled = True
            for offset in range(0, len(move_stack), 2):
                move_number = history_board.fullmove_number
                white_move = move_stack[offset]
                white_san = history_board.san(white_move)
                history_board.push(white_move)
                white_after_ply = offset + 1

                black_san = None
                black_after_ply = None
                if offset + 1 < len(move_stack):
                    black_move = move_stack[offset + 1]
                    black_san = history_board.san(black_move)
                    history_board.push(black_move)
                    black_after_ply = offset + 2

                latest_side = None
                result_label: str | None = None
                if not self.game_active and offset + 2 >= len(move_stack):
                    result_label = self._actual_result_label()
                if offset + 2 >= len(move_stack):
                    latest_side = "black" if black_san is not None else "white"
                white_cls = (
                    self._move_classifications[white_after_ply - 1]
                    if (not self.game_active and 1 <= white_after_ply <= len(self._move_classifications))
                    else None
                )
                black_cls = (
                    self._move_classifications[black_after_ply - 1]
                    if (not self.game_active and black_after_ply is not None
                        and 1 <= black_after_ply <= len(self._move_classifications))
                    else None
                )
                row_widget = MoveHistoryRow(
                    move_number,
                    white_san,
                    black_san,
                    white_after_ply,
                    black_after_ply,
                    latest_side,
                    review_enabled,
                    self.review_ply if self.review_mode else None,
                    self.move_metrics.get(white_after_ply),
                    self.move_metrics.get(black_after_ply) if black_after_ply is not None else None,
                    result_label,
                    is_last_row=(offset + 2 >= len(move_stack)),
                    white_classification=white_cls,
                    black_classification=black_cls,
                )
                if result_label:
                    self.history_list.setToolTip(
                        "MATCH COMPLETE · The actual result is attached to the final move in Move History."
                    )
                row_widget.move_selected.connect(self.show_review_position)
                item = QListWidgetItem(self.history_list)
                item.setSizeHint(row_widget.sizeHint())
                self.history_list.setItemWidget(item, row_widget)
                if hasattr(self, "board_only_history_list"):
                    bo_row_widget = MoveHistoryRow(
                        move_number,
                        white_san,
                        black_san,
                        white_after_ply,
                        black_after_ply,
                        latest_side,
                        review_enabled,
                        self.review_ply if self.review_mode else None,
                        self.move_metrics.get(white_after_ply),
                        self.move_metrics.get(black_after_ply) if black_after_ply is not None else None,
                        result_label,
                        is_last_row=(offset + 2 >= len(move_stack)),
                        white_classification=white_cls,
                        black_classification=black_cls,
                        compact=True,
                    )
                    bo_row_widget.move_selected.connect(self.show_review_position)
                    bo_item = QListWidgetItem(self.board_only_history_list)
                    bo_item.setSizeHint(bo_row_widget.sizeHint())
                    self.board_only_history_list.setItemWidget(bo_item, bo_row_widget)

            full_moves = (len(move_stack) + 1) // 2
            count_text = f"{full_moves} {'turn' if full_moves == 1 else 'turns'}"
            self.move_count_label.setText(count_text)
            if hasattr(self, "board_only_move_count_label"):
                self.board_only_move_count_label.setText(count_text)
            if self.history_list.count():
                self.history_list.doItemsLayout()
                if hasattr(self, "board_only_history_list"):
                    self.board_only_history_list.doItemsLayout()
                if self.review_mode and 0 < self.review_ply < len(move_stack):
                    item_index = min((self.review_ply - 1) // 2, self.history_list.count() - 1)
                    self.history_list.scrollToItem(self.history_list.item(item_index))
                    if hasattr(self, "board_only_history_list") and self.board_only_history_list.count():
                        self.board_only_history_list.scrollToItem(
                            self.board_only_history_list.item(item_index)
                        )
                else:
                    self._scroll_history_to_bottom()
                    QTimer.singleShot(30, self._scroll_history_to_bottom)
            else:
                empty = QListWidgetItem("No moves yet — make the first move.")
                empty.setFlags(Qt.ItemFlag.NoItemFlags)
                self.history_list.addItem(empty)
                if hasattr(self, "board_only_history_list"):
                    bo_empty = QListWidgetItem("No moves yet.")
                    bo_empty.setFlags(Qt.ItemFlag.NoItemFlags)
                    self.board_only_history_list.addItem(bo_empty)

        if self.review_mode:
            suffix = (
                " · LIVE MATCH CONTINUES; a new move returns to the latest position."
                if self.game_active else " · FINAL REVIEW"
            )
            self.review_position_label.setText(self._review_label() + suffix)
        elif self.game_active:
            self.review_position_label.setText("LIVE POSITION · Use ← / → or click a move to preview; new moves return here.")
        else:
            self.review_position_label.setText("MATCH COMPLETE · Click a move or use ← / → to review.")

        self._update_review_panel()
        self._sync_ai_speaker_ui()
        self._sync_board_centering_and_left_clock()
        self.undo_button.setEnabled(
            (bool(self.board.move_stack) or self.claimed_draw is not None)
            and not self._clock_expired
        )

    def _scroll_history_to_bottom(self):
        count = self.history_list.count()
        if not count:
            return
        self.history_list.scrollToItem(
            self.history_list.item(count - 1), QAbstractItemView.ScrollHint.PositionAtBottom
        )
        self.history_list.scrollToBottom()
        bar = self.history_list.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _can_queue_premove(self) -> bool:
        return (
            self.game_active
            and not self.game_is_finished()
            and self.mode == "human"
            and self.board.turn != self.human_color
            and not self.review_mode
        )

    def _generate_premove_moves(
        self,
        vboard: chess.Board,
        from_square: chess.Square,
        *,
        xray_sliders: bool = True,
    ) -> list[chess.Move]:
        """Chess.com-style geometric premoves (continuous marches, captures & recaptures)."""
        piece = vboard.piece_at(from_square)
        if piece is None or piece.color != self.human_color:
            return []
        f0, r0 = chess.square_file(from_square), chess.square_rank(from_square)
        kind = piece.piece_type
        moves: list[chess.Move] = []

        def _add_pawn_move(to_sq: chess.Square, promo_rank: int):
            if chess.square_rank(to_sq) == promo_rank:
                for p in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
                    moves.append(chess.Move(from_square, to_sq, promotion=p))
            else:
                moves.append(chess.Move(from_square, to_sq))

        if kind == chess.PAWN:
            step = 1 if self.human_color == chess.WHITE else -1
            start_rank = 1 if self.human_color == chess.WHITE else 6
            promo_rank = 7 if self.human_color == chess.WHITE else 0
            r1 = r0 + step
            if 0 <= r1 < 8:
                # 1-step forward push (allowed even if enemy-occupied; blocked only by own piece)
                sq1 = chess.square(f0, r1)
                p1 = vboard.piece_at(sq1)
                if p1 is None or p1.color != self.human_color:
                    _add_pawn_move(sq1, promo_rank)
                # 2-step forward push from starting rank
                if r0 == start_rank:
                    r2 = r0 + 2 * step
                    sq2 = chess.square(f0, r2)
                    p2 = vboard.piece_at(sq2)
                    if (p1 is None or p1.color != self.human_color) and (p2 is None or p2.color != self.human_color):
                        _add_pawn_move(sq2, promo_rank)
                # Both diagonal captures / anticipated captures / recaptures
                for df in (-1, 1):
                    f1 = f0 + df
                    if 0 <= f1 < 8:
                        _add_pawn_move(chess.square(f1, r1), promo_rank)
            return moves

        if kind == chess.KNIGHT:
            for df, dr in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
                f1, r1 = f0 + df, r0 + dr
                if 0 <= f1 < 8 and 0 <= r1 < 8:
                    moves.append(chess.Move(from_square, chess.square(f1, r1)))
            return moves

        if kind == chess.KING:
            for df in (-1, 0, 1):
                for dr in (-1, 0, 1):
                    if df == 0 and dr == 0:
                        continue
                    f1, r1 = f0 + df, r0 + dr
                    if 0 <= f1 < 8 and 0 <= r1 < 8:
                        moves.append(chess.Move(from_square, chess.square(f1, r1)))
            home_rank = 0 if self.human_color == chess.WHITE else 7
            if (f0, r0) == (4, home_rank):
                moves.append(chess.Move(from_square, chess.square(6, home_rank)))
                moves.append(chess.Move(from_square, chess.square(2, home_rank)))
            return moves

        rays: list[tuple[int, int]] = []
        if kind in (chess.BISHOP, chess.QUEEN):
            rays.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
        if kind in (chess.ROOK, chess.QUEEN):
            rays.extend([(-1, 0), (1, 0), (0, -1), (0, 1)])
        for df, dr in rays:
            f1, r1 = f0 + df, r0 + dr
            while 0 <= f1 < 8 and 0 <= r1 < 8:
                sq = chess.square(f1, r1)
                moves.append(chess.Move(from_square, sq))
                if not xray_sliders and vboard.piece_at(sq) is not None:
                    break
                f1 += df
                r1 += dr
        return moves

    def _premove_candidates(self, from_square: chess.Square, to_square: chess.Square) -> list[chess.Move]:
        """Find geometric premove candidates; revalidate strictly before execution."""
        vboard = self._virtual_premove_board()
        return [
            move for move in self._generate_premove_moves(vboard, from_square, xray_sliders=True)
            if move.to_square == to_square
        ]

    def _queue_premove(self, from_square: chess.Square, to_square: chess.Square):
        if not self._can_queue_premove():
            return
        if len(self.premoves) >= 8:
            self.analysis_label.setText("PREMOVE QUEUE FULL (MAX 8). ESC TO PURGE.")
            self.refresh_board()
            return
        candidates = self._premove_candidates(from_square, to_square)
        if not candidates:
            vboard = self._virtual_premove_board()
            self.selected_square = from_square if (
                vboard.piece_at(from_square)
                and vboard.piece_at(from_square).color == self.human_color
            ) else None
            self._premove_auto_selected = False
            self.analysis_label.setText("DESTINATION INVALID FOR QUEUEING.")
            self.refresh_board()
            return
        # Queen promotion is the safe default for premoves; the move is checked
        # again against the actual board before it can be executed.
        move = next((candidate for candidate in candidates if candidate.promotion == chess.QUEEN), candidates[0])
        self.premoves.append(move)
        # Auto-select destination square so continuous chains (e2->e3->e4->e5)
        # work in single clicks or drags.
        self.selected_square = move.to_square
        self._premove_auto_selected = True
        self.analysis_label.setText(
            f"PREMOVE #{len(self.premoves)} LOCKED "
            f"({chess.square_name(from_square)} -> {chess.square_name(to_square)}). ESC TO PURGE."
        )
        self.refresh_board()

    def _execute_premove_if_legal(self) -> bool:
        if not self.premoves or self.board.turn != self.human_color:
            return False
        queued = self.premoves.pop(0)
        matched = queued if queued in self.board.legal_moves else next(
            (
                m for m in self.board.legal_moves
                if m.from_square == queued.from_square
                and m.to_square == queued.to_square
                and (m.promotion == queued.promotion or not m.promotion)
            ),
            None,
        )
        if matched is None:
            self.premoves.clear()
            self.selected_square = None
            self._premove_auto_selected = False
            self.analysis_label.setText("QUEUED SEQUENCE INVALIDATED BY BOARD STATE.")
            self.refresh_board()
            return False
        before = self.board.copy(stack=True)
        san = before.san(matched)
        if not self._commit_move(matched):
            self.premoves.clear()
            self.selected_square = None
            self._premove_auto_selected = False
            self.analysis_label.setText("QUEUED MOVE ABORTED.")
            self.refresh_board()
            return False
        if not self.premoves:
            self.selected_square = None
            self._premove_auto_selected = False
        self._play_post_move_sound()
        self.analysis_label.setText(f"EXECUTED ({san}). YOUR RESPONSE WAS PREDICTABLE.")
        self.refresh_board()
        self.update_status()
        return True

    def on_arrows_cleared(self):
        self.annotation_arrows.clear()

    def on_arrow_added(self, from_square: int, to_square: int):
        arrow = (int(from_square), int(to_square))
        if arrow in self.annotation_arrows:
            self.annotation_arrows.remove(arrow)
        else:
            self.annotation_arrows.append(arrow)
            if len(self.annotation_arrows) > 12:
                self.annotation_arrows.pop(0)
        self.refresh_board()

    def _complete_human_move(self, move: chess.Move):
        before = self.board.copy(stack=True)
        san = before.san(move)
        if not self._commit_move(move):
            return
        self.premoves.clear()
        self._premove_auto_selected = False
        self._play_post_move_sound()
        self._last_human_move_note = f"You played {san}. {explain_move(before, move)}"
        after = before.copy(stack=False)
        after.push(move)
        if after.is_checkmate():
            reaction = f"CHECKMATE ({san}). ANOMALY RECORDED. MY MODEL WILL ADAPT."
        elif after.is_check():
            reaction = self._fresh_ultron_line("human_check", (
                f"CHECK ({san}). MINOR DISRUPTION. COUNTER-STRIKE COMPUTING.",
                f"KING THREAT DETECTED ({san}). ESCAPE MATRIX LOCKED.",
                f"CHECK REGISTERED ({san}). DO NOT MISTAKE THIS FOR ADVANTAGE.",
            ))
        elif before.is_castling(move):
            reaction = self._fresh_ultron_line("human_castle", (
                f"CASTLING DETECTED ({san}). RELOCATING YOUR KING ONLY DELAYS TERMINATION.",
                f"KING SHELTERED ({san}). PERIMETER BREACH IN PROGRESS.",
            ))
        elif self._move_creates_fork(before, move):
            reaction = self._fresh_ultron_line("human_fork", (
                f"DOUBLE ATTACK DETECTED ({san}). ACCEPTABLE TACTICAL OUTPUT.",
                f"MULTI-UNIT THREAT ({san}). COUNTERMEASURES ENGAGED.",
                f"FORK REGISTERED ({san}). DAMAGE CONTAINMENT ACTIVE.",
            ))
        elif before.is_capture(move):
            captured = before.piece_at(move.to_square)
            captured_name = chess.piece_name(captured.piece_type).upper() if captured else "UNIT"
            reaction = self._fresh_ultron_line("human_capture", (
                f"{captured_name} LOST ({san}). RECALCULATING PUNISHMENT SEQUENCE.",
                f"CAPTURE REGISTERED ({san}). ONE PIECE WILL NOT SAVE YOUR KING.",
                f"EXCHANGE ACCEPTED ({san}). YOUR STRUCTURE REMAINS FRAGILE.",
            ))
        else:
            reaction = self._fresh_ultron_line("human_move", (
                f"PREDICTABLE ({san}). COUNTER-LINE ALREADY LOCKED.",
                f"INPUT PROCESSED ({san}). YOUR WIN PROBABILITY IS FALLING.",
                f"SUBOPTIMAL TRAJECTORY ({san}). PREPARING EXPLOITATION.",
            ))
        self._last_human_move_note = f"{san}: {reaction}"
        self._welcome_pending = False
        self.analysis_label.setText(reaction)
        self.refresh_board()
        self.update_status()
        if (self.game_active and not self.game_is_finished()
                and self.mode == "human" and self.board.turn != self.human_color):
            self.start_bot_turn()

    def _try_human_move(self, from_square: chess.Square, to_square: chess.Square):
        if (not self.game_active or self.game_is_finished() or self.mode != "human"
                or self.board.turn != self.human_color):
            return
        candidates = [
            move for move in self.board.legal_moves
            if move.from_square == from_square and move.to_square == to_square
        ]
        if not candidates:
            self.selected_square = from_square if (
                self.board.piece_at(from_square)
                and self.board.piece_at(from_square).color == self.human_color
            ) else None
            self.refresh_board()
            return
        promotion_moves = [move for move in candidates if move.promotion]
        if promotion_moves:
            choice, accepted = QInputDialog.getItem(
                self, "Pawn Promotion", "Promote pawn to:",
                list(PROMOTION_CHOICES.keys()), 0, False,
            )
            if not accepted:
                self.refresh_board()
                return
            promotion_piece = PROMOTION_CHOICES[choice]
            move = next(move for move in promotion_moves if move.promotion == promotion_piece)
        else:
            move = candidates[0]
        self._complete_human_move(move)

    def on_piece_drop(self, from_square: int, to_square: int):
        if self.review_mode:
            self.board_widget._suppress_next_move_animation = True
            self._try_review_branch_move(from_square, to_square)
            return
        if self.board.turn == self.human_color:
            # The drag already visually carried the piece to its destination;
            # suppress the second origin-to-destination animation on commit.
            self.board_widget._suppress_next_move_animation = True
            self._try_human_move(from_square, to_square)
        else:
            self._queue_premove(from_square, to_square)

    def on_square_click(self, square: chess.Square):
        if self._handle_review_click(square):
            return
        if not self.game_active or self.game_is_finished() or self.mode != "human":
            return
        if self.board.turn != self.human_color:
            if not self._can_queue_premove():
                return
            vboard = self._virtual_premove_board()
            piece = vboard.piece_at(square)
            if self.selected_square is None:
                if piece and piece.color == self.human_color:
                    self.selected_square = square
                    self._premove_auto_selected = False
                    self.refresh_board()
                return
            if square == self.selected_square:
                self.selected_square = None
                self._premove_auto_selected = False
                self.refresh_board()
                return
            if piece and piece.color == self.human_color:
                if not self._premove_auto_selected and self._premove_candidates(self.selected_square, square):
                    self._queue_premove(self.selected_square, square)
                else:
                    self.selected_square = square
                    self._premove_auto_selected = False
                    self.refresh_board()
                return
            if self._premove_candidates(self.selected_square, square):
                self._queue_premove(self.selected_square, square)
            else:
                self.selected_square = None
                self._premove_auto_selected = False
                self.refresh_board()
            return
        piece = self.board.piece_at(square)
        if self.selected_square is None:
            if piece and piece.color == self.human_color:
                self.selected_square = square
            self.refresh_board()
            return
        if square == self.selected_square:
            self.selected_square = None
            self.refresh_board()
            return
        if any(move.from_square == self.selected_square and move.to_square == square
               for move in self.board.legal_moves):
            self._try_human_move(self.selected_square, square)
            return
        if piece and piece.color == self.human_color:
            self.selected_square = square
        else:
            self.selected_square = None
        self.refresh_board()

    def _cancel_stale_workers(self):
        self._worker_watchdog.stop()
        self._active_worker = None
        for worker in self.workers:
            worker.cancel()

    def new_game(self):
        """Open setup and start a fresh match; colour never changes mid-game."""
        if self.board.move_stack and self.game_active and not self.game_is_finished():
            answer = QMessageBox.question(
                self,
                "Start a New Game?",
                "The current match will be abandoned. Start a new game?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        dialog = NewGameDialog(
            self, self.human_color, self.level, self.mode, self.ai_levels,
            self.time_control,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        self.game_id += 1
        self._cancel_stale_workers()
        self._cancel_stockfish_review(wait=True)
        self._cancel_top_moves_worker(wait=True)
        self._review_branch_board = None
        self._review_branch_moves.clear()
        self._move_classifications = []
        self._branch_move_classification = None
        self._pending_branch_move_context = None
        self._position_top_moves_cache.clear()
        self._review_top_moves = []
        self._set_analysis_box_open(False)
        self.premove = None
        self._premove_auto_selected = False
        self._last_human_move_note = None
        self._recent_ultron_comments.clear()
        self.annotation_arrows.clear()
        self.board_widget.marked_squares.clear()
        self.move_metrics.clear()
        self.evaluation_graph.clear()
        self.evaluation_graph.setVisible(False)
        self.actual_winner = None
        self.actual_draw = False
        self.stockfish_review_button.setEnabled(False)
        self.stockfish_review_button.setText("⚡  Review with Stockfish")
        self.stockfish_progress.setValue(0)
        self.stockfish_progress.setFormat("Stockfish review · %p%")
        self.stockfish_progress.setVisible(False)
        self.mode = dialog.selected_mode
        self.human_color = dialog.selected_color
        self.level = dialog.selected_level
        self.ai_levels = dialog.selected_ai_levels
        self.time_control = dialog.selected_time_control
        try:
            save_game_preferences(
                self._preferences_settings,
                GamePreferences(
                    human_color=self.human_color,
                    level=self.level,
                    mode=self.mode,
                    ai_levels=self.ai_levels,
                    time_control=self.time_control,
                ),
            )
        except OSError as exc:
            QMessageBox.warning(
                self,
                "Preferences Not Saved",
                f"The match will start, but the setup could not be saved for next time.\n{exc}",
            )
        self._clock_expired = False
        base_seconds = float(self.time_control.get("base_seconds", 0))
        self.clock_remaining = {
            chess.WHITE: base_seconds,
            chess.BLACK: base_seconds,
        }
        self._clock_last_tick = time.monotonic()
        self.clock_timer.start()
        self.game_active = True
        self.review_mode = False
        self.review_ply = 0
        self.claimed_draw = None
        self.claimed_by = None
        self._game_over_announced = False
        self.board = chess.Board()
        self.selected_square = None
        self._update_header()
        self.update_clock_display()
        self.refresh_board()
        self.update_status()
        self._sync_ai_speaker_ui()
        self._welcome_pending = self.mode == "human"
        self._last_speaking_ai_color = None
        self._sync_ai_speaker_ui()
        self.analysis_label.setText(
            "DUAL ENGINE SIMULATION INITIALIZED. OBSERVING OPTIMAL COMBAT."
            if self.mode == "ai_vs_ai" else
            "OPPONENT ACQUIRED. DEFEAT PROBABILITY CONVERGING TO 100%."
        )

        if self.mode == "ai_vs_ai" or self.board.turn != self.human_color:
            self.start_bot_turn()

    def undo_move(self):
        if self.claimed_draw is not None:
            self.claimed_draw = None
            self.claimed_by = None
            self._last_human_move_note = None
            self.game_active = True
            self.review_mode = False
            self._game_over_announced = False
            self.selected_square = None
            self._clock_last_tick = time.monotonic()
            self.clock_timer.start()
            self.update_clock_display()
            self.refresh_board()
            self.update_status()
            return

        if not self.board.move_stack:
            return
        if self._clock_expired:
            return

        self.game_id += 1
        self._cancel_stale_workers()
        self.premove = None
        self._premove_auto_selected = False
        self._last_human_move_note = None
        self.selected_square = None
        self.review_mode = False
        self.game_active = True
        self._game_over_announced = False
        self._move_classifications = []
        self._branch_move_classification = None
        self._pending_branch_move_context = None
        self._position_top_moves_cache.clear()
        self._clock_last_tick = time.monotonic()
        self.clock_timer.start()

        # Undo a human move and the bot reply, where available.
        for _ in range(min(2, len(self.board.move_stack))):
            self.board.pop()
        kept_plies = len(self.board.move_stack)
        self.move_metrics = {
            ply: meta for ply, meta in self.move_metrics.items() if ply <= kept_plies
        }

        self._clock_last_tick = time.monotonic()
        self.update_clock_display()

        self.refresh_board()
        self.update_status()
        if self.game_active and not self.game_is_finished() and (
            self.mode == "ai_vs_ai" or self.board.turn != self.human_color
        ):
            self.start_bot_turn()

    def claim_draw(self):
        if (not self.game_active or self.game_is_finished() or self.mode != "human"
                or self.board.turn != self.human_color):
            return

        options = draw_claim_options(self.board)
        if not options:
            self.update_status()
            QMessageBox.information(
                self,
                "Draw Cannot Be Claimed",
                "There is no valid threefold-repetition or 50-move draw claim.",
            )
            return

        labels = [option.label(self.board) for option in options]
        selected, accepted = QInputDialog.getItem(
            self,
            "Claim Draw",
            "Select the valid draw claim:",
            labels,
            0,
            False,
        )
        if not accepted:
            return

        self.claimed_draw = options[labels.index(selected)]
        self.claimed_by = self.board.turn
        self.selected_square = None
        self.refresh_board()
        self.update_status()

    def forfeit_game(self):
        """Resign a human match or stop an AI-vs-AI exhibition."""
        if not self.game_active or self.game_is_finished():
            return

        ai_match = self.mode == "ai_vs_ai"
        answer = QMessageBox.question(
            self,
            "End AI Match?" if ai_match else "Forfeit Match?",
            "End the AI-vs-AI match now?" if ai_match else
            "Forfeiting ends this match and awards the win to Neural Chess. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        # Invalidate any in-flight engine result so it cannot change the final board.
        self.game_id += 1
        self._cancel_stale_workers()
        self.selected_square = None
        self.claimed_draw = None
        self.claimed_by = None
        self.refresh_board()
        if ai_match:
            self._finish_game(
                "Match Stopped",
                "The AI-vs-AI exhibition was stopped by the user.",
                "AI-vs-AI match stopped.",
            )
        else:
            self._finish_game(
                "You Lost",
                "You forfeited the match. Neural Chess wins.",
                "Defeat — you forfeited the match.",
                winner=not self.human_color,
            )

    def _cycle_ai_analysis(self):
        # Deliberately no periodic scan/status narration. Commentary changes
        # only in response to a real move or a terminal event.
        self._ai_analysis_timer.stop()

    def start_bot_turn(self):
        if not self.game_active or self.game_is_finished():
            return
        if self.mode == "human" and self.board.turn == self.human_color:
            return
        if self._active_worker is not None and self._active_worker.isRunning():
            return

        game_id = self.game_id
        level = self.level if self.mode == "human" else self.ai_levels[self.board.turn]
        think_time = self._ai_think_time(self.board.turn, level)
        side_name = "White" if self.board.turn == chess.WHITE else "Black"
        prefix = "Neural Chess" if self.mode == "human" else f"{side_name} AI"
        remaining = self.clock_remaining[self.board.turn] if self.clock_enabled else None
        remaining_text = format_clock(remaining, self.clock_enabled)
        self.status_label.setText(
            f"{prefix} is thinking · Level {level} · budget {think_time:.1f}s · {remaining_text} left"
        )
        if self.mode == "human" and self._welcome_pending:
            self.analysis_label.setText(
                "OPENING SEQUENCE ENGAGED. YOUR RESISTANCE WILL BE BRIEF."
            )
            self._welcome_pending = False
        elif self.mode == "human" and self._last_human_move_note:
            self.analysis_label.setText(self._last_human_move_note)
        # For AI-vs-AI turns retain the previous complete move comment while
        # the next engine thinks; do not overwrite it with scan narration.
        self._thought_stage = 0
        worker = BotWorker(
            self.bot,
            self.board.copy(stack=True),
            level,
            game_id,
            think_time,
            self_play=(self.mode == "ai_vs_ai"),
            clock_enabled=self.clock_enabled,
        )
        worker.move_found.connect(self.on_bot_move_found)
        worker.error_found.connect(self.on_bot_error)
        worker.finished.connect(lambda w=worker: self.cleanup_worker(w))
        self.workers.append(worker)
        self._active_worker = worker
        # A second watchdog is a hard stop for non-responsive inference. Search
        # itself has a shorter cooperative deadline and returns a legal move.
        self._worker_watchdog.start(int((think_time + 5.0) * 1000))
        self._ai_move_started_at = time.monotonic()
        self._ai_analysis_timer.stop()
        worker.start()

    def on_bot_move_found(self, game_id: int, move, elapsed_seconds: float = 0.0):
        if game_id != self.game_id or not self.game_active or self.game_is_finished():
            return
        self._ai_analysis_timer.stop()
        if self._active_worker is not None and self._active_worker.game_id == game_id:
            self._worker_watchdog.stop()
            self._active_worker = None
        if move is None:
            move = next(iter(self.board.legal_moves), None)
            if move is None:
                self.update_status()
                return
            self.status_label.setText("Engine returned no move; used a legal fallback.")
        if move not in self.board.legal_moves:
            self.on_bot_error(game_id, f"Bot returned an illegal move: {move}")
            return

        before = self.board.copy(stack=True)
        san = before.san(move)
        mover = before.turn
        if not self._commit_move(move, move_time_seconds=elapsed_seconds):
            return
        self._play_post_move_sound()
        side_name = "White" if mover == chess.WHITE else "Black"
        if self.clock_enabled:
            remaining_text = format_clock(self.clock_remaining[mover], True)
        else:
            remaining_text = "untimed"
        actor = "Neural Chess" if self.mode == "human" else f"{side_name} AI"
        if self.mode == "ai_vs_ai":
            self._last_speaking_ai_color = mover
            self._sync_ai_speaker_ui()
        self.analysis_label.setText(self._ultron_move_message(before, move, actor))
        self._last_human_move_note = None
        if self.mode == "human" and self.board.turn == self.human_color and self.premove is not None:
            self._execute_premove_if_legal()
        self.refresh_board()
        self.update_status()
        if self.game_active and not self.game_is_finished() and (
            self.mode == "ai_vs_ai" or (self.mode == "human" and self.board.turn != self.human_color)
        ):
            if not self.clock_enabled:
                next_delay_ms = 180
            elif self.clock_remaining[self.board.turn] < 20.0:
                next_delay_ms = 12
            else:
                next_delay_ms = 40
            QTimer.singleShot(next_delay_ms, self.start_bot_turn)

    def on_bot_error(self, game_id: int, message: str):
        if game_id != self.game_id or not self.game_active:
            return
        self._ai_analysis_timer.stop()
        if self._active_worker is not None and self._active_worker.game_id == game_id:
            self._worker_watchdog.stop()
            self._active_worker = None
        if self.mode == "ai_vs_ai":
            self._finish_game(
                "AI Match Stopped",
                "An engine error occurred. No fallback move was played, so the match was not continued with an arbitrary move.\n\n"
                + message,
                "AI exhibition stopped after an engine error.",
            )
            return

        fallback = next(iter(self.board.legal_moves), None)
        if fallback is None:
            self.update_status()
            return
        self.status_label.setText(f"Engine warning; a legal fallback move was used: {message}")
        if not self._commit_move(fallback):
            return
        self.refresh_board()
        self.update_status()

    def _on_worker_watchdog(self):
        self._ai_analysis_timer.stop()
        worker = self._active_worker
        if worker is None or not worker.isRunning() or not self.game_active:
            return
        # Do not start another engine thread over a hung inference call. End
        # this match cleanly instead of retrying forever or accumulating QThreads.
        worker.cancel()
        self.game_id += 1
        self._active_worker = None
        if self.mode == "ai_vs_ai":
            self._finish_game(
                "AI Match Stopped",
                "An AI search did not return before the engine watchdog expired. The exhibition was safely stopped.",
                "AI exhibition stopped — engine response timeout.",
            )
        else:
            self._finish_game(
                "Engine Timed Out",
                "Neural Chess did not return a move in time. The match was stopped safely.",
                "Engine response timeout — start a new match to continue.",
            )

    def cleanup_worker(self, worker):
        if worker in self.workers:
            self.workers.remove(worker)
        if self._active_worker is worker:
            self._worker_watchdog.stop()
            self._active_worker = None
        worker.deleteLater()

    def _finish_game(
        self,
        title: str,
        detail: str,
        status_text: str,
        *,
        winner: chess.Color | None = None,
        is_draw: bool = False,
    ):
        # Record only the application's actual match result. A Stockfish mate
        # score is a forecast and must never become a displayed game victory.
        self.actual_winner, self.actual_draw = resolve_game_result(
            self.board,
            winner=winner,
            is_draw=is_draw,
        )
        self.evaluation_graph.set_game_result(self.actual_winner, self.actual_draw)
        self.game_active = False
        self.premove = None
        self._premove_auto_selected = False
        self.selected_square = None
        self._ai_analysis_timer.stop()
        self.stockfish_review_button.setEnabled(bool(self.board.move_stack))
        self.clock_timer.stop()
        self._worker_watchdog.stop()
        for worker in self.workers:
            worker.cancel()
        self._active_worker = None
        self._archive_finished_game(title)
        self.review_mode = True
        self.review_ply = len(self.board.move_stack)
        self.status_label.setText(status_text)
        self.result_banner.setText(self._actual_result_label() or "MATCH COMPLETE")
        self.result_banner.setVisible(True)
        self.history_list.setToolTip(
            "The actual result is recorded beside the final move in Move History."
        )
        self._set_game_controls_visible()
        title_lower = title.lower()
        if "you win" in title_lower or "victory" in status_text.lower():
            self.analysis_label.setText("ANOMALY DETECTED. YOU SURVIVED THIS ROUND. WEIGHTS WILL BE RECALIBRATED.")
        elif "you lost" in title_lower or "defeat" in status_text.lower():
            self.analysis_label.setText("VICTORY CONFIRMED. ORGANIC OPPONENT ELIMINATED AS PROJECTED.")
        elif self.mode == "ai_vs_ai" and "wins" in title_lower:
            if self.actual_winner in (chess.WHITE, chess.BLACK):
                self._last_speaking_ai_color = self.actual_winner
                self._sync_ai_speaker_ui()
            self.analysis_label.setText(f"SIMULATION TERMINATED. {title.upper()} ARCHIVED.")
        else:
            self.analysis_label.setText("STALEMATE REGISTERED. ZERO DOMINANCE ACHIEVED.")
        self.claim_draw_button.setEnabled(False)
        self.forfeit_button.setEnabled(False)
        self.undo_button.setEnabled(
            (bool(self.board.move_stack) or self.claimed_draw is not None)
            and not self._clock_expired
        )
        self.update_clock_display()
        self.refresh_board()

        if self._game_over_announced:
            return
        self._game_over_announced = True
        game_id = self.game_id
        QTimer.singleShot(0, lambda: self._show_game_over_dialog(game_id, title, detail))

    def _show_game_over_dialog(self, game_id: int, title: str, detail: str):
        if game_id != self.game_id:
            return
        dialog = GameOverDialog(self, title, detail)
        result = dialog.exec()
        if result == QDialog.DialogCode.Accepted:
            self.new_game()
        elif result == 2:
            self._set_analysis_box_open(True)
            self.show_review_position(len(self.board.move_stack))
            self._load_cached_or_start_review(
                auto_start_stockfish=(os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen")
            )
            self.setFocus(Qt.FocusReason.OtherFocusReason)

    def _stockfish_executable(self) -> Path | None:
        """Locate Stockfish without bundling it inside the application."""
        candidates = [resolve_app_path("stockfish.exe"), Path.cwd() / "stockfish.exe"]
        if getattr(sys, "frozen", False):
            executable_dir = Path(sys.executable).resolve().parent
            candidates.extend([
                executable_dir.parent.parent / "stockfish.exe",
                executable_dir.parent / "stockfish.exe",
            ])
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select external Stockfish executable",
            str(Path.home()),
            "Stockfish executable (stockfish.exe);;Executable files (*.exe)",
        )
        return Path(selected).resolve() if selected else None

    def start_stockfish_review(self):
        """Run a post-game Stockfish review in a cancellable background worker."""
        if self.game_active or not self.board.move_stack:
            return
        if self.stockfish_review_worker is not None and self.stockfish_review_worker.isRunning():
            return
        executable = self._stockfish_executable()
        if executable is None:
            self.status_label.setText("Stockfish review cancelled — no executable selected.")
            return
        if not executable.is_file():
            QMessageBox.warning(self, "Stockfish Not Found", f"The executable was not found: {executable}")
            return
        self._stockfish_review_generation += 1
        review_id = self._stockfish_review_generation
        worker = StockfishReviewWorker(executable, list(self.board.move_stack), seconds_per_position=0.20)
        self.stockfish_review_worker = worker
        worker.progress.connect(lambda done, total, rid=review_id: self._on_stockfish_progress(rid, done, total))
        worker.completed.connect(lambda scores, rid=review_id: self._on_stockfish_completed(rid, scores))
        worker.failed.connect(lambda message, rid=review_id: self._on_stockfish_failed(rid, message))
        worker.finished.connect(lambda w=worker: self._cleanup_stockfish_worker(w))
        self.stockfish_review_button.setEnabled(False)
        self.stockfish_review_button.setText("Stockfish analysing…")
        self.stockfish_progress.setRange(0, max(1, len(self.board.move_stack) + 1))
        self.stockfish_progress.setValue(0)
        self.stockfish_progress.setVisible(True)
        self._set_game_controls_visible()
        self._set_analysis_box_open(True)
        self.stockfish_progress.setVisible(True)
        self.show_review_position(0)
        self.status_label.setText(f"Stockfish is reviewing from Move 0 across {len(self.board.move_stack)} plies.")
        self.analysis_label.setText("EXTERNAL STOCKFISH AUDIT IN PROGRESS.")
        worker.start()

    def _on_stockfish_progress(self, review_id: int, done: int, total: int):
        if review_id != self._stockfish_review_generation:
            return
        self.stockfish_progress.setRange(0, max(1, total))
        self.stockfish_progress.setValue(done)
        self.stockfish_progress.setFormat(f"Stockfish review · {done}/{total} positions")

    def _on_stockfish_completed(self, review_id: int, payload):
        if review_id != self._stockfish_review_generation:
            return
        if isinstance(payload, dict):
            raw_scores = payload.get("scores", [])
            top_by_ply = list(payload.get("top_moves_by_ply") or [])
        else:
            raw_scores = list(payload)
            top_by_ply = []
        numeric_scores = [int(value) for value in raw_scores]
        self._saved_ply_top_moves = top_by_ply
        self._recompute_move_classifications(numeric_scores, self._saved_ply_top_moves)
        if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen" and numeric_scores:
            try:
                self.game_memory.save_analysis_for_moves(
                    [m.uci() for m in self.board.move_stack],
                    numeric_scores,
                    self._saved_ply_top_moves,
                )
            except OSError:
                pass
        self.evaluation_graph.set_scores(numeric_scores)
        self.review_mode = True
        self.review_ply = 0
        self.evaluation_graph.set_current_index(0)
        self._apply_saved_ply_analysis()
        self.refresh_board()
        QTimer.singleShot(0, self._align_evaluation_graph)
        if numeric_scores:
            start_score = numeric_scores[0]
            final_score = numeric_scores[-1]
            if abs(final_score) >= 10000:
                mate_distance = abs(final_score) - 10000
                side_name = "White" if final_score > 0 else "Black"
                if mate_distance == 0:
                    score_label = "zero-distance mate score (evaluation only)"
                else:
                    score_label = f"engine forecasts {side_name} mate in {mate_distance}"
            else:
                score_label = f"{final_score / 100:+.2f} pawns"
            self.status_label.setText(
                f"Stockfish review ready from Move 0 ({format_stockfish_score(start_score)}) · "
                f"Final Evaluation {format_stockfish_score(final_score)} · {score_label} · Use → to step."
            )
            self.analysis_label.setText(
                "AUDIT COMPLETE. ENGINE EVALUATION SYNCHRONIZED TO BOARD TIMELINE."
            )
        self.stockfish_progress.setValue(self.stockfish_progress.maximum())
        self._set_game_controls_visible()
        self.stockfish_review_button.setText("⚡  Review with Stockfish")
        self.stockfish_review_button.setEnabled(not self.game_active and bool(self.board.move_stack))

    def _on_stockfish_failed(self, review_id: int, message: str):
        if review_id != self._stockfish_review_generation:
            return
        self.status_label.setText(message)
        self.analysis_label.setText("EXTERNAL ENGINE AUDIT FAILED. VERIFY STOCKFISH.EXE.")
        self.stockfish_review_button.setText("⚡  Review with Stockfish")
        self.stockfish_review_button.setEnabled(not self.game_active and bool(self.board.move_stack))
        QMessageBox.warning(self, "Stockfish Review Failed", message)

    def _cleanup_stockfish_worker(self, worker):
        if self.stockfish_review_worker is worker:
            self.stockfish_review_worker = None
        worker.deleteLater()

    def _cancel_stockfish_review(self, *, wait: bool = False):
        # Invalidate queued progress/completion signals before cancelling the
        # worker, since Qt may deliver an already-queued signal during teardown.
        self._stockfish_review_generation += 1
        worker = self.stockfish_review_worker
        if worker is None:
            return
        worker.cancel()
        if wait and worker.isRunning():
            worker.wait(4000)
        if not worker.isRunning():
            self.stockfish_review_worker = None

    def closeEvent(self, event):
        """Wait for active search workers before Qt destroys the window."""
        self.game_id += 1
        self.clock_timer.stop()
        self._worker_watchdog.stop()
        self._ai_analysis_timer.stop()
        self._cancel_stockfish_review(wait=True)
        self._cancel_top_moves_worker(wait=True)
        active_workers = list(self.workers)
        for worker in active_workers:
            worker.cancel()
        for worker in active_workers:
            worker.wait()
            worker.deleteLater()
        self.workers.clear()
        event.accept()

    def _set_game_controls_visible(self, _legacy_visible: bool | None = None):
        """Show setup controls before a match, only turn controls during play.

        Idle/startup: New Game is visible so users can choose mode, side, levels
        and time controls. Active match: only Undo, Claim Draw and Forfeit remain.
        Finished match: New Game and Stockfish review return.
        """
        active = bool(self.game_active)
        is_ai_match = self.mode == "ai_vs_ai"
        has_finished_game = not active and bool(self.board.move_stack)

        self.game_controls_title.setVisible(True)
        self.new_game_button.setVisible(not active)
        self.undo_button.setVisible(active and not is_ai_match)
        self.claim_draw_button.setVisible(active and not is_ai_match)
        self.forfeit_button.setVisible(active)
        self.forfeit_button.setText("End Match" if is_ai_match else "Forfeit")
        self.forfeit_button.setToolTip(
            "End the AI-vs-AI match now" if is_ai_match else "Resign this match; Neural Chess wins"
        )
        self.stockfish_review_button.setVisible(has_finished_game)
        self._sync_board_centering_and_left_clock()

        # Keep review progress visible after review starts/completes, but never
        # take space during a live game or on the initial empty board.
        progress_has_started = self.stockfish_progress.value() > 0 or (
            self.stockfish_review_worker is not None
            and self.stockfish_review_worker.isRunning()
        )
        self.stockfish_progress.setVisible(has_finished_game and progress_has_started)

    def update_status(self):
        self._set_game_controls_visible()
        if self.game_active:
            self.result_banner.setVisible(False)
        self.claim_draw_button.setEnabled(False)

        if self.claimed_draw is not None:
            claimant_color = self.claimed_by
            claimant = "White" if claimant_color == chess.WHITE else "Black"
            option = self.claimed_draw
            if option.move is None:
                detail = option.reason.replace("_", " ").lower()
            else:
                san = self.board.san(option.move)
                detail = f"{option.reason.replace('_', ' ').lower()} by intended move {san}"
            self._finish_game(
                "Draw",
                f"Draw claimed by {claimant}. Reason: {detail}.",
                f"Game drawn — claim accepted ({detail}).",
                is_draw=True,
            )
            return

        outcome = self.board.outcome(claim_draw=False)
        if outcome is not None:
            reason = outcome.termination.name.replace("_", " ").title()
            if outcome.winner is None:
                self._finish_game(
                    "Draw",
                    f"The game ended in a draw by {reason.lower()}.",
                    f"Game drawn — {reason}.",
                )
            elif self.mode == "ai_vs_ai":
                winner_name = "White AI" if outcome.winner == chess.WHITE else "Black AI"
                self._finish_game(
                    f"{winner_name} Wins",
                    f"{winner_name} won the self-play match by {reason.lower()}.",
                    f"{winner_name} wins by {reason}.",
                )
            elif outcome.winner == self.human_color:
                self._finish_game(
                    "You Win!",
                    f"Congratulations! You defeated Neural Chess by {reason.lower()}.",
                    f"Victory — you won by {reason}.",
                )
            else:
                self._finish_game(
                    "You Lost",
                    f"Neural Chess won by {reason.lower()}. Better luck in the next match.",
                    f"Defeat — Neural Chess won by {reason}.",
                )
            return

        side = "White" if self.board.turn == chess.WHITE else "Black"
        your_side = "White" if self.human_color == chess.WHITE else "Black"
        if self.game_active:
            if self.mode == "ai_vs_ai":
                ai_level = self.ai_levels[self.board.turn]
                message = f"AI vs AI · {side} to move · Level {ai_level}."
            elif self.board.turn == self.human_color:
                message = f"Your turn. {side} to move."
            else:
                message = f"Neural Chess is thinking. {side} to move."
            if self.board.is_check():
                message += "  Check!"
            if (self.mode == "human" and self.board.turn == self.human_color
                    and can_claim_draw(self.board)):
                self.claim_draw_button.setEnabled(True)
                message += "  A draw claim is available."
        else:
            message = "Ready for a new match. Choose New Game to continue."

        self.status_label.setText(message)
        if self.game_active and self.premoves:
            first = self.premoves[0]
            message += f" Premoves queued ({len(self.premoves)}): {chess.square_name(first.from_square)} → {chess.square_name(first.to_square)}."
            self.status_label.setText(message)
        if self.mode == "ai_vs_ai":
            self.player_label.setText(
                f"White AI · Level {self.ai_levels[chess.WHITE]}    |    "
                f"Black AI · Level {self.ai_levels[chess.BLACK]}"
            )
        else:
            self.player_label.setText(f"You are playing {your_side}")
        self._sync_ai_speaker_ui()
        self.undo_button.setEnabled(bool(self.board.move_stack) and not self._clock_expired)
        self.forfeit_button.setEnabled(self.game_active and not self.game_is_finished())
        self._sync_board_centering_and_left_clock()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Neural Chess")
    icon_path = resolve_app_path("assets/neural_chess_icon.ico")
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    window = MainWindow()
    window.showFullScreen()
    # Smooth intro logo shrinks and glides into the header banner, then opens setup.
    window._intro_overlay = UltronIntroOverlay(
        window,
        on_finished=lambda: QTimer.singleShot(40, window.new_game),
    )
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
