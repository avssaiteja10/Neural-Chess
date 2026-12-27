"""Vector-rendered HD chess piece pixmaps with optional lift shadow."""

from __future__ import annotations

from pathlib import Path

import chess
import chess.svg
from PySide6.QtCore import QByteArray, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap, QRadialGradient
from PySide6.QtSvg import QSvgRenderer

PIECE_NAMES = {
    chess.KING: "king",
    chess.QUEEN: "queen",
    chess.ROOK: "rook",
    chess.BISHOP: "bishop",
    chess.KNIGHT: "knight",
    chess.PAWN: "pawn",
}


def render_piece_pixmap(
    color: chess.Color,
    piece_type: chess.PieceType,
    pixel_size: int,
    dpr: float = 1.0,
    *,
    lifted: bool = False,
) -> QPixmap:
    """Render a crisp Staunton vector piece onto a HiDPI transparent QPixmap."""
    logical = max(16, int(pixel_size))
    scale = max(1.0, float(dpr))
    physical = max(16, int(round(logical * scale)))

    pixmap = QPixmap(physical, physical)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    # Soft contact or lifted shadow beneath the piece base.
    if lifted:
        shadow_rect = QRectF(
            logical * 0.14, logical * 0.77, logical * 0.76, logical * 0.21
        )
        gradient = QRadialGradient(shadow_rect.center(), shadow_rect.width() * 0.52)
        gradient.setColorAt(0.0, QColor(0, 0, 0, 128))
        gradient.setColorAt(0.6, QColor(0, 0, 0, 56))
        gradient.setColorAt(1.0, QColor(0, 0, 0, 0))
    else:
        shadow_rect = QRectF(
            logical * 0.16, logical * 0.80, logical * 0.68, logical * 0.15
        )
        gradient = QRadialGradient(shadow_rect.center(), shadow_rect.width() * 0.5)
        gradient.setColorAt(0.0, QColor(0, 0, 0, 74))
        gradient.setColorAt(0.7, QColor(0, 0, 0, 24))
        gradient.setColorAt(1.0, QColor(0, 0, 0, 0))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(gradient)
    painter.drawEllipse(shadow_rect)

    svg_markup = chess.svg.piece(chess.Piece(piece_type, color), size=physical)
    renderer = QSvgRenderer(QByteArray(svg_markup.encode("utf-8")))
    margin = logical * 0.04
    y_offset = -logical * 0.02 if lifted else 0.0
    target = QRectF(
        margin,
        margin + y_offset,
        logical - 2.0 * margin,
        logical - 2.0 * margin,
    )
    renderer.render(painter, target)
    painter.end()
    return pixmap


def export_hd_piece_pngs(output_dir: Path, size: int = 512) -> list[Path]:
    """Write clean 512x512 vector-rendered PNGs for all 12 standard pieces."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for color, color_name in ((chess.WHITE, "white"), (chess.BLACK, "black")):
        for piece_type, piece_name in PIECE_NAMES.items():
            path = output_dir / f"{color_name}_{piece_name}.png"
            pixmap = render_piece_pixmap(color, piece_type, size, dpr=1.0, lifted=False)
            pixmap.save(str(path), "PNG")
            written.append(path)
    return written
