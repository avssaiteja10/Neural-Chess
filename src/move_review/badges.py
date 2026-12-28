"""Vector badge renderer for the 10 Stockfish move-classification symbols."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)

CLASSIFICATION_SPECS: dict[str, dict[str, str]] = {
    "brilliant": {"label": "Brilliant", "symbol": "!!", "color": "#1BACA6"},
    "great": {"label": "Great Move", "symbol": "!", "color": "#5093BD"},
    "best": {"label": "Best Move", "symbol": "★", "color": "#8CC030"},
    "excellent": {"label": "Excellent", "symbol": "👍", "color": "#88BE32"},
    "good": {"label": "Good", "symbol": "✓", "color": "#97B38B"},
    "book": {"label": "Book", "symbol": "📖", "color": "#AF885D"},
    "inaccuracy": {"label": "Inaccuracy", "symbol": "?!", "color": "#FBBE49"},
    "mistake": {"label": "Mistake", "symbol": "?", "color": "#FB8C09"},
    "miss": {"label": "Miss", "symbol": "✖", "color": "#FF5F4B"},
    "blunder": {"label": "Blunder", "symbol": "??", "color": "#E41E2D"},
}

_BADGE_CACHE: dict[tuple[str, int, float, bool], QPixmap] = {}


def _draw_star(painter: QPainter, cx: float, cy: float, outer_r: float) -> None:
    import math

    inner_r = outer_r * 0.44
    pts = []
    for i in range(10):
        angle = -math.pi / 2.0 + i * (math.pi / 5.0)
        r = outer_r if i % 2 == 0 else inner_r
        pts.append(QPointF(cx + math.cos(angle) * r, cy + math.sin(angle) * r))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#FFFFFF"))
    painter.drawPolygon(QPolygonF(pts))


def _draw_check(painter: QPainter, cx: float, cy: float, r: float) -> None:
    path = QPainterPath()
    path.moveTo(cx - r * 0.44, cy + r * 0.02)
    path.lineTo(cx - r * 0.12, cy + r * 0.34)
    path.lineTo(cx + r * 0.46, cy - r * 0.32)
    pen = QPen(QColor("#FFFFFF"), max(1.8, r * 0.24), Qt.PenStyle.SolidLine,
               Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(path)


def _draw_cross(painter: QPainter, cx: float, cy: float, r: float) -> None:
    d = r * 0.36
    pen = QPen(QColor("#FFFFFF"), max(1.8, r * 0.24), Qt.PenStyle.SolidLine,
               Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.drawLine(QPointF(cx - d, cy - d), QPointF(cx + d, cy + d))
    painter.drawLine(QPointF(cx + d, cy - d), QPointF(cx - d, cy + d))


def _draw_open_book(painter: QPainter, cx: float, cy: float, r: float) -> None:
    w = r * 0.56
    h = r * 0.42
    top_y = cy - h * 0.65
    bot_y = cy + h * 0.72
    dip = h * 0.24

    # Left page
    left_page = QPainterPath()
    left_page.moveTo(cx - r * 0.04, top_y + dip)
    left_page.quadTo(cx - w * 0.55, top_y - dip * 0.6, cx - w, top_y + dip * 0.4)
    left_page.lineTo(cx - w, bot_y)
    left_page.quadTo(cx - w * 0.55, bot_y - dip * 0.85, cx - r * 0.04, bot_y + dip * 0.25)
    left_page.closeSubpath()

    # Right page
    right_page = QPainterPath()
    right_page.moveTo(cx + r * 0.04, top_y + dip)
    right_page.quadTo(cx + w * 0.55, top_y - dip * 0.6, cx + w, top_y + dip * 0.4)
    right_page.lineTo(cx + w, bot_y)
    right_page.quadTo(cx + w * 0.55, bot_y - dip * 0.85, cx + r * 0.04, bot_y + dip * 0.25)
    right_page.closeSubpath()

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#FFFFFF"))
    painter.drawPath(left_page)
    painter.drawPath(right_page)


def _draw_thumbs_up(painter: QPainter, cx: float, cy: float, r: float) -> None:
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#FFFFFF"))
    # Cuff on left
    cuff = QRectF(cx - r * 0.48, cy - r * 0.08, r * 0.22, r * 0.54)
    painter.drawRoundedRect(cuff, max(1.0, r * 0.06), max(1.0, r * 0.06))
    # Hand + raised thumb
    hand = QPainterPath()
    hand.moveTo(cx - r * 0.20, cy - r * 0.05)
    hand.lineTo(cx - r * 0.02, cy - r * 0.46)
    hand.quadTo(cx + r * 0.14, cy - r * 0.52, cx + r * 0.16, cy - r * 0.34)
    hand.lineTo(cx + r * 0.10, cy - r * 0.10)
    hand.lineTo(cx + r * 0.40, cy - r * 0.10)
    hand.quadTo(cx + r * 0.50, cy - r * 0.08, cx + r * 0.48, cy + r * 0.06)
    hand.lineTo(cx + r * 0.42, cy + r * 0.36)
    hand.quadTo(cx + r * 0.38, cy + r * 0.46, cx + r * 0.26, cy + r * 0.46)
    hand.lineTo(cx - r * 0.20, cy + r * 0.46)
    hand.closeSubpath()
    painter.drawPath(hand)


def _draw_glyph_text(painter: QPainter, rect: QRectF, text: str, r: float, *, subtle_outline: bool = False) -> None:
    px_size = max(8, int(round(r * (0.96 if len(text) == 2 else 1.24))))
    font = QFont("Segoe UI")
    font.setPixelSize(px_size)
    font.setWeight(QFont.Weight.Black)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, -0.6 if len(text) == 2 else 0.0)
    painter.setFont(font)
    if subtle_outline:
        painter.setPen(QColor(80, 52, 0, 95))
        for dx, dy in ((-0.7, 0.0), (0.7, 0.0), (0.0, -0.7), (0.0, 0.7)):
            painter.drawText(rect.translated(dx, dy), Qt.AlignmentFlag.AlignCenter, text)
    painter.setPen(QColor("#FFFFFF"))
    painter.drawText(rect.translated(0.0, -r * 0.03), Qt.AlignmentFlag.AlignCenter, text)


def render_badge_pixmap(
    kind: str,
    size: int = 24,
    dpr: float = 1.0,
    *,
    with_ring: bool = False,
) -> QPixmap:
    """Render a crisp HiDPI circular badge pixmap for a move classification."""
    spec = CLASSIFICATION_SPECS.get(kind)
    if spec is None:
        return QPixmap()
    dpr_val = max(1.0, round(float(dpr), 2))
    size_px = max(12, int(size))
    key = (kind, size_px, dpr_val, bool(with_ring))
    cached = _BADGE_CACHE.get(key)
    if cached is not None:
        return cached

    pix = QPixmap(int(round(size_px * dpr_val)), int(round(size_px * dpr_val)))
    pix.setDevicePixelRatio(dpr_val)
    pix.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    cx = cy = size_px / 2.0
    pad = 1.5 if with_ring else 0.6
    r = (size_px / 2.0) - pad
    circle_rect = QRectF(cx - r, cy - r, r * 2.0, r * 2.0)

    if with_ring:
        painter.setPen(QPen(QColor("#0B101B"), 1.6))
    else:
        painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(spec["color"]))
    painter.drawEllipse(circle_rect)

    if kind == "best":
        _draw_star(painter, cx, cy + r * 0.02, r * 0.62)
    elif kind == "excellent":
        _draw_thumbs_up(painter, cx, cy, r)
    elif kind == "good":
        _draw_check(painter, cx, cy, r)
    elif kind == "book":
        _draw_open_book(painter, cx, cy, r)
    elif kind == "miss":
        _draw_cross(painter, cx, cy, r)
    elif kind == "inaccuracy":
        _draw_glyph_text(painter, circle_rect, "?!", r, subtle_outline=True)
    else:
        _draw_glyph_text(painter, circle_rect, spec["symbol"], r)

    painter.end()
    _BADGE_CACHE[key] = pix
    return pix


def render_badge_icon(kind: str, size: int = 18) -> QIcon:
    """Return a QIcon containing 1x and 2x HiDPI badge pixmaps."""
    icon = QIcon()
    for dpr in (1.0, 2.0):
        pix = render_badge_pixmap(kind, size=size, dpr=dpr, with_ring=False)
        if not pix.isNull():
            icon.addPixmap(pix)
    return icon
