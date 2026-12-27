import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
from PySide6.QtWidgets import QApplication, QLabel

from src.gui.main import MainWindow


class HistoryResultDisplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_actual_result_is_attached_only_to_final_history_row(self):
        bot = Mock()
        bot.has_trained_model = False
        with patch("src.gui.main.NeuralChessBot", return_value=bot):
            window = MainWindow()
        try:
            for san in ("e4", "e5", "Nf3", "Nc6"):
                window.board.push_san(san)
            window.game_active = False
            window.review_mode = True
            window.review_ply = len(window.board.move_stack)
            window.actual_winner = chess.BLACK
            window.actual_draw = False
            window.refresh_board()

            self.assertEqual(window.history_list.count(), 2)
            first_row = window.history_list.itemWidget(window.history_list.item(0))
            final_row = window.history_list.itemWidget(window.history_list.item(1))
            self.assertEqual(
                first_row.findChildren(QLabel, "historyResultBadge"),
                [],
            )
            badges = final_row.findChildren(QLabel, "historyResultBadge")
            self.assertEqual(len(badges), 1)
            self.assertEqual(badges[0].text(), "BLACK WON")
        finally:
            window.clock_timer.stop()
            window.engine_pulse_timer.stop()
            window.background_widget._timer.stop()
            window.close()


if __name__ == "__main__":
    unittest.main()
