"""External, removable Stockfish move-classification plugin for Neural Chess.

Delete this folder (or set ENABLED = False) to revert all move badges cleanly.
"""

from __future__ import annotations

ENABLED = True

from src.move_review.badges import (  # noqa: E402
    CLASSIFICATION_SPECS,
    render_badge_icon,
    render_badge_pixmap,
)
from src.move_review.classifier import (  # noqa: E402
    classify_game_moves,
    classify_single_move,
    detect_sacrifice_and_hang,
    expected_points,
    legal_see,
)
from src.move_review.opening_book import lookup_book_position  # noqa: E402


def is_enabled() -> bool:
    return bool(ENABLED)


__all__ = [
    "CLASSIFICATION_SPECS",
    "ENABLED",
    "classify_game_moves",
    "classify_single_move",
    "detect_sacrifice_and_hang",
    "expected_points",
    "is_enabled",
    "legal_see",
    "lookup_book_position",
    "render_badge_icon",
    "render_badge_pixmap",
]
