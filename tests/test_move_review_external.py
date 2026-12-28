import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
from PySide6.QtWidgets import QApplication

from src import move_review
from src.gui.main import MainWindow, MoveHistoryRow


def _top(rank: int, uci: str, san: str, score_cp: int) -> dict:
    return {
        "rank": rank,
        "uci": uci,
        "san": san,
        "score_cp": score_cp,
        "score_label": f"{score_cp / 100:+.1f}",
        "pv_san": san,
    }


class MoveReviewExternalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _window(self) -> MainWindow:
        bot = Mock()
        bot.has_trained_model = False
        with patch("src.gui.main.NeuralChessBot", return_value=bot):
            w = MainWindow()
        w.time_control = {**w.time_control, "base_seconds": 0}
        return w

    def _cleanup(self, w: MainWindow):
        w._top_moves_timer.stop()
        w._cancel_top_moves_worker(wait=True)
        w.clock_timer.stop()
        w.engine_pulse_timer.stop()
        w.background_widget._timer.stop()
        w.board_widget._move_animation_timer.stop()
        w.evaluation_graph._meter_animation_timer.stop()
        w.close()

    def test_all_ten_badge_colors_and_pixmaps(self):
        expected_colors = {
            "brilliant": "#1BACA6",
            "great": "#5093BD",
            "best": "#8CC030",
            "excellent": "#88BE32",
            "good": "#97B38B",
            "book": "#AF885D",
            "inaccuracy": "#FBBE49",
            "mistake": "#FB8C09",
            "miss": "#FF5F4B",
            "blunder": "#E41E2D",
        }
        self.assertEqual(set(move_review.CLASSIFICATION_SPECS.keys()), set(expected_colors.keys()))
        for kind, hex_color in expected_colors.items():
            self.assertEqual(move_review.CLASSIFICATION_SPECS[kind]["color"], hex_color)
            pix = move_review.render_badge_pixmap(kind, size=24, dpr=2.0, with_ring=True)
            self.assertFalse(pix.isNull(), f"Badge pixmap failed for {kind}")
            icon = move_review.render_badge_icon(kind, size=18)
            self.assertFalse(icon.isNull(), f"Badge icon failed for {kind}")

    def test_eco_opening_book_lookup_and_transposition(self):
        # Ruy Lopez C60
        b1 = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6", "Bb5"):
            b1.push_san(san)
        hit = move_review.lookup_book_position(b1)
        self.assertIsNotNone(hit)
        self.assertIn("Ruy Lopez", hit[1])

        # Queen's Gambit reached via transposition (1. d4 d5 2. c4 == 1. c4 d5 2. d4)
        b2 = chess.Board()
        for san in ("c4", "d5", "d4"):
            b2.push_san(san)
        hit2 = move_review.lookup_book_position(b2)
        self.assertIsNotNone(hit2)
        self.assertIn("Queen's Gambit", hit2[1])

    def test_book_and_blunder_in_fools_mate(self):
        board = chess.Board()
        moves = [board.push_san(s) for s in ("f3", "e5", "g4", "Qh4#")]
        top_by_ply = [
            [_top(1, "e2e4", "e4", 30)],
            [_top(1, "e7e5", "e5", -20)],
            [_top(1, "d2d4", "d4", 20), _top(2, "e2e4", "e4", 15)],
            [_top(1, "d8h4", "Qh4#", -10000)],
        ]
        # After f3: slight drop; after e5: book; after g4: mate in 1 allowed (-10000); after Qh4#: mate
        scores = [30, -30, 10, -10001, -10000]
        res = move_review.classify_game_moves([m.uci() for m in moves], scores, top_by_ply)
        self.assertEqual(len(res), 4)
        self.assertEqual(res[2]["kind"], "blunder")
        self.assertIn("checkmate", res[2]["reason"].lower())

    def test_brilliant_sacrifice(self):
        # White bishop sacrifices itself on h7? Better: exact tactical position where Nxe5 leaves Q en prise
        # Legal's Mate: 1. e4 e5 2. Nf3 d6 3. Bc4 Bg4 4. Nc3 g6 5. Nxe5 (gives up Queen on d1!)
        board = chess.Board()
        for san in ("e4", "e5", "Nf3", "d6", "Bc4", "Bg4", "Nc3", "g6"):
            board.push_san(san)
        mv = board.parse_san("Nxe5")
        top = [_top(1, mv.uci(), "Nxe5", 500), _top(2, "h2h3", "h3", 120)]
        entry = move_review.classify_single_move(
            board, mv, top, after_white_cp=500, ply=9, allow_book=False
        )
        self.assertEqual(entry["kind"], "brilliant")
        self.assertEqual(entry["symbol"], "!!")

    def test_great_best_excellent_good_inaccuracy_mistake_miss_blunder(self):
        board = chess.Board("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1")
        mv = board.parse_san("Qe4")
        mv2 = board.parse_san("Qd2")
        mv3 = board.parse_san("Qc2")
        mv4 = board.parse_san("Qb2")
        mv5 = board.parse_san("Qa2")
        mv_other = board.parse_san("Kf2")

        # Great: only #1 move with big gap over #2
        great = move_review.classify_single_move(
            board, mv, [_top(1, mv.uci(), "Qe4", 220), _top(2, mv2.uci(), "Qd2", -60)],
            after_white_cp=220, ply=20, allow_book=False,
        )
        self.assertEqual(great["kind"], "great")

        # Best: #1 move with close #2
        best = move_review.classify_single_move(
            board, mv, [_top(1, mv.uci(), "Qe4", 40), _top(2, mv2.uci(), "Qd2", 35)],
            after_white_cp=40, ply=20, allow_book=False,
        )
        self.assertEqual(best["kind"], "best")

        # Excellent: small WP loss below Best (0.005 < loss <= 0.025)
        exc = move_review.classify_single_move(
            board, mv2, [_top(1, mv.uci(), "Qe4", 40), _top(2, mv2.uci(), "Qd2", 26)],
            after_white_cp=26, ply=20, allow_book=False,
        )
        self.assertEqual(exc["kind"], "excellent")

        # Good: Top-5 move with WP loss in (0.025, 0.055]
        good = move_review.classify_single_move(
            board, mv4,
            [
                _top(1, mv.uci(), "Qe4", 40),
                _top(2, mv2.uci(), "Qd2", 30),
                _top(3, mv3.uci(), "Qc2", 20),
                _top(4, mv4.uci(), "Qb2", 8),
                _top(5, mv5.uci(), "Qa2", 0),
            ],
            after_white_cp=8, ply=20, allow_book=False,
        )
        self.assertEqual(good["kind"], "good")

        # Inaccuracy: outside Top-5 with mild drop (~0.04 loss) or ~0.07 loss
        inacc = move_review.classify_single_move(
            board, mv_other, [_top(1, mv.uci(), "Qe4", 60), _top(2, mv2.uci(), "Qd2", 50)],
            after_white_cp=10, ply=20, allow_book=False,
        )
        self.assertEqual(inacc["kind"], "inaccuracy")

        # Mistake: WP loss in [0.10, 0.20)
        mist = move_review.classify_single_move(
            board, mv_other, [_top(1, mv.uci(), "Qe4", 80), _top(2, mv2.uci(), "Qd2", 70)],
            after_white_cp=-20, ply=20, allow_book=False,
        )
        self.assertEqual(mist["kind"], "mistake")

        # Miss: missed forced checkmate while still not losing
        miss_mate = move_review.classify_single_move(
            board, mv2, [_top(1, mv.uci(), "Qe4", 10002), _top(2, mv2.uci(), "Qd2", 120)],
            after_white_cp=120, ply=20, allow_book=False,
        )
        self.assertEqual(miss_mate["kind"], "miss")

        # Blunder: severe WP loss >= 0.20
        blund = move_review.classify_single_move(
            board, mv_other, [_top(1, mv.uci(), "Qe4", 60), _top(2, mv2.uci(), "Qd2", 50)],
            after_white_cp=-260, ply=20, allow_book=False,
        )
        self.assertEqual(blund["kind"], "blunder")

    def test_gui_integration_and_external_removability(self):
        w = self._window()
        try:
            for san in ("e4", "e5"):
                w.board.push_san(san)
            w.game_active = False
            w.review_mode = True
            w._set_analysis_box_open(True)
            payload = {
                "scores": [25, 20, 25],
                "top_moves_by_ply": [
                    [_top(1, "e2e4", "e4", 25)],
                    [_top(1, "e7e5", "e5", 20)],
                    [],
                ],
            }
            w._on_stockfish_completed(w._stockfish_review_generation, payload)
            self.assertEqual(len(w._move_classifications), 2)
            w.show_review_position(1)
            self.assertIsNotNone(w.board_widget.move_badge)
            self.assertFalse(w.move_classification_card.isHidden())
            self.assertIn("Book", w.move_class_title_label.text())

            # Check MoveHistoryRow carries badge icon
            row = MoveHistoryRow(
                1, "e4", "e5", 1, 2,
                white_classification=w._move_classifications[0],
                black_classification=w._move_classifications[1],
            )
            self.assertFalse(row.white_button.icon().isNull())
            self.assertFalse(row.black_button.icon().isNull())
        finally:
            self._cleanup(w)

        # Removability check: disabling external module cleanly hides badges with zero errors.
        with patch("src.gui.main._ext_move_review", None):
            w2 = self._window()
            try:
                for san in ("e4", "e5"):
                    w2.board.push_san(san)
                w2.game_active = False
                w2.review_mode = True
                w2._set_analysis_box_open(True)
                w2._on_stockfish_completed(
                    w2._stockfish_review_generation,
                    {"scores": [25, 20, 25], "top_moves_by_ply": [[], [], []]},
                )
                w2.show_review_position(1)
                self.assertEqual(w2._move_classifications, [])
                self.assertIsNone(w2.board_widget.move_badge)
                self.assertTrue(w2.move_classification_card.isHidden())
            finally:
                self._cleanup(w2)


if __name__ == "__main__":
    unittest.main()
