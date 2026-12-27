import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
from PySide6.QtWidgets import QApplication

from src.gui.main import MainWindow
from src.gui.sound_effects import ensure_sound_files


class GuiFeaturesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _make_window(self) -> MainWindow:
        bot = Mock()
        bot.has_trained_model = False
        with patch("src.gui.main.NeuralChessBot", return_value=bot):
            window = MainWindow()
        # Saved user preferences may enable a clock; tests must be deterministic.
        window.time_control = {**window.time_control, 'base_seconds': 0}
        return window

    @staticmethod
    def _cleanup_window(window: MainWindow) -> None:
        window.clock_timer.stop()
        window.engine_pulse_timer.stop()
        window.background_widget._timer.stop()
        window.board_widget._move_animation_timer.stop()
        window.evaluation_graph._meter_animation_timer.stop()
        window.close()

    def test_multiple_chained_premoves_queue_and_execute(self):
        window = self._make_window()
        try:
            window.game_active = True
            window.mode = "human"
            window.human_color = chess.WHITE
            window.board.push_san("e4")  # now Black's turn
            fake_worker = Mock()
            fake_worker.isRunning.return_value = True
            window._active_worker = fake_worker

            window._queue_premove(chess.G1, chess.F3)
            window._queue_premove(chess.F3, chess.E5)
            self.assertEqual(len(window.premoves), 2)

            # Black plays a non-interfering move (a6).
            window.board.push_san("a6")
            self.assertTrue(window._execute_premove_if_legal())
            self.assertEqual(window.board.peek(), chess.Move.from_uci("g1f3"))
            self.assertEqual(len(window.premoves), 1)

            # Black plays h6; second chained premove executes.
            window.board.push_san("h6")
            self.assertTrue(window._execute_premove_if_legal())
            self.assertEqual(window.board.peek(), chess.Move.from_uci("f3e5"))
            self.assertEqual(len(window.premoves), 0)
        finally:
            self._cleanup_window(window)

    def test_board_only_mode_toggles_panels(self):
        window = self._make_window()
        try:
            window.show()
            self.app.processEvents()
            self.assertTrue(window.header_card.isVisible())
            self.assertTrue(window.side_card.isVisible())

            window.board_only_button.setChecked(True)
            self.app.processEvents()
            self.assertTrue(window.board_only_mode)
            self.assertFalse(window.header_card.isVisible())
            self.assertFalse(window.side_card.isVisible())

            window.board_only_button.setChecked(False)
            self.app.processEvents()
            self.assertFalse(window.board_only_mode)
            self.assertTrue(window.header_card.isVisible())
            self.assertTrue(window.side_card.isVisible())
        finally:
            self._cleanup_window(window)

    def test_stockfish_review_starts_from_zeroth_move(self):
        window = self._make_window()
        try:
            for san in ("e4", "e5", "Nf3", "Nc6"):
                window.board.push_san(san)
            window.game_active = False
            window.review_mode = True
            window.review_ply = 4
            window._stockfish_review_generation = 1

            window._on_stockfish_completed(1, [20, 35, 15, 40, 25])
            self.assertEqual(window.review_ply, 0)
            self.assertEqual(window.evaluation_graph.current_index, 0)
            self.assertIn("Move 0", window.status_label.text())
        finally:
            self._cleanup_window(window)

    def test_sound_wav_files_generated(self):
        with tempfile.TemporaryDirectory() as tmp:
            chk, mate = ensure_sound_files(Path(tmp))
            self.assertTrue(chk.is_file() and chk.read_bytes()[:4] == b"RIFF")
            self.assertTrue(mate.is_file() and mate.read_bytes()[:4] == b"RIFF")


if __name__ == "__main__":
    unittest.main()

