"""ECO A00-E99 opening book lookup (transposition-safe via 4-field EPD)."""

from __future__ import annotations

import chess

from src.move_review.eco_book_data import ECO_BOOK_EPDS


def lookup_book_position(board: chess.Board) -> tuple[str, str, bool] | None:
    """Return (eco_code, opening_name, is_exact) if board is in the ECO book."""
    if not board.move_stack:
        return None
    return ECO_BOOK_EPDS.get(board.epd())
