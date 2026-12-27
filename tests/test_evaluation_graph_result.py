import os
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from src.gui.main import EvaluationGraph


class EvaluationGraphResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def render_graph(self, winner, current_index=1, is_draw=False):
        graph = EvaluationGraph()
        graph.resize(154, 420)
        graph.set_board_alignment(6, 414)
        graph.set_scores([-800, 0])
        graph.set_current_index(current_index)
        graph.set_game_result(winner, is_draw)
        graph._meter_animation_started = (
            time.monotonic() - graph._meter_animation_duration
        )
        graph._advance_meter_animation()

        image = QImage(154, 420, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        graph.render(image)
        graph.deleteLater()
        return image

    def test_white_winner_keeps_stockfish_evaluation(self):
        image = self.render_graph(chess.WHITE)
        # Score at index 1 is 0 (even) — White winning does NOT override bar fill.
        self.assertLess(image.pixelColor(20, 40).lightness(), 40)
        self.assertGreater(image.pixelColor(20, 380).lightness(), 180)

    def test_black_winner_keeps_stockfish_evaluation(self):
        image = self.render_graph(chess.BLACK)
        self.assertLess(image.pixelColor(20, 40).lightness(), 40)
        self.assertGreater(image.pixelColor(20, 380).lightness(), 180)

    def test_historical_positions_keep_stockfish_evaluation(self):
        image = self.render_graph(chess.WHITE, current_index=0)
        self.assertLess(image.pixelColor(20, 40).lightness(), 40)

    def test_draw_result_keeps_stockfish_evaluation(self):
        image = self.render_graph(None, is_draw=True)
        self.assertLess(image.pixelColor(20, 40).lightness(), 40)
        self.assertGreater(image.pixelColor(20, 380).lightness(), 180)

    def test_live_score_override_updates_meter_and_clears(self):
        graph = EvaluationGraph()
        graph.set_scores([0, 0])
        graph.set_live_score_override(600)
        self.assertGreater(graph._target_meter_fraction(), 0.8)
        graph.set_live_score_override(-600)
        self.assertLess(graph._target_meter_fraction(), 0.2)
        graph.set_live_score_override(None)
        self.assertAlmostEqual(graph._target_meter_fraction(), 0.5)
        graph._meter_animation_timer.stop()
        graph.deleteLater()

    def test_score_changes_ease_the_meter_in_both_directions(self):
        graph = EvaluationGraph()
        graph.set_scores([800, -800])
        graph._meter_animation_started = (
            time.monotonic() - graph._meter_animation_duration
        )
        graph._advance_meter_animation()
        self.assertAlmostEqual(graph._meter_fraction, 1.0)

        graph.set_current_index(1)
        self.assertAlmostEqual(graph._meter_fraction, 1.0)
        graph._meter_animation_started = (
            time.monotonic() - graph._meter_animation_duration / 2
        )
        graph._advance_meter_animation()
        self.assertGreater(graph._meter_fraction, 0.0)
        self.assertLess(graph._meter_fraction, 1.0)
        graph._meter_animation_timer.stop()
        graph.deleteLater()


if __name__ == "__main__":
    unittest.main()

