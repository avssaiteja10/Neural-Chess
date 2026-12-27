import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
from PySide6.QtWidgets import QApplication

from src.gui.main import ChessBoardWidget

M = ChessBoardWidget._arrow_matches_piece_pattern
S = chess.parse_square


class ArrowPatternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_knight_only_l_shape(self):
        b = chess.Board()
        self.assertTrue(M(b, S("g1"), S("f3")))
        self.assertFalse(M(b, S("g1"), S("g3")))

    def test_bishop_rook_queen(self):
        b = chess.Board("8/8/8/3B4/8/8/8/R2Q4 w - - 0 1")
        self.assertTrue(M(b, S("d5"), S("g8")))
        self.assertFalse(M(b, S("d5"), S("d8")))
        self.assertTrue(M(b, S("a1"), S("a8")))
        self.assertFalse(M(b, S("a1"), S("c3")))
        self.assertTrue(M(b, S("d1"), S("a4")))
        self.assertTrue(M(b, S("d1"), S("d8")))
        self.assertFalse(M(b, S("d1"), S("e3")))

    def test_pawn_vs_promoted_piece(self):
        pawn = chess.Board("8/4P3/8/8/8/8/8/8 w - - 0 1")
        self.assertTrue(M(pawn, S("e7"), S("e8")))
        self.assertTrue(M(pawn, S("e7"), S("d8")))
        self.assertFalse(M(pawn, S("e7"), S("a3")))
        self.assertFalse(M(pawn, S("e7"), S("e5")))
        queen = chess.Board("4Q3/8/8/8/8/8/8/8 w - - 0 1")
        self.assertTrue(M(queen, S("e8"), S("a4")))
        self.assertTrue(M(queen, S("e8"), S("e1")))

    def test_empty_origin_free(self):
        self.assertTrue(M(chess.Board(), S("e4"), S("a1")))

    def test_piece_cache_not_thrashed_by_scale(self):
        w = ChessBoardWidget()
        w.resize(480, 480)
        from PySide6.QtGui import QPixmap, QPainter
        from PySide6.QtCore import QRectF
        pix = QPixmap(480, 480)
        p = QPainter(pix)
        rect = QRectF(0, 0, 60, 60)
        piece = chess.Piece(chess.KNIGHT, chess.WHITE)
        w._draw_piece(p, rect, piece)
        key = w._scaled_piece_key
        cache = w._scaled_piece_pixmaps
        for scale in (1.10, 0.65, 1.0):
            w._draw_piece(p, rect, piece, scale_factor=scale)
            self.assertEqual(w._scaled_piece_key, key)
            self.assertIs(w._scaled_piece_pixmaps, cache)
        p.end()


if __name__ == "__main__":
    unittest.main()
