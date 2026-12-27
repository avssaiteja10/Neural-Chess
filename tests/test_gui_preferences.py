import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from src.gui.main import MainWindow, NewGameDialog
from src.gui.preferences import (
    GamePreferences,
    load_game_preferences,
    save_game_preferences,
)


class GamePreferencesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.settings = QSettings(
            str(Path(self.temp_dir.name) / "settings.ini"),
            QSettings.Format.IniFormat,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_preferences_round_trip_custom_clock_and_self_play_levels(self):
        expected = GamePreferences(
            human_color=chess.BLACK,
            level=8,
            mode="ai_vs_ai",
            ai_levels={chess.WHITE: 4, chess.BLACK: 9},
            time_control={
                "base_seconds": 420,
                "increment_seconds": 2,
                "label": "Custom · 7+2",
            },
        )
        save_game_preferences(self.settings, expected)

        actual = load_game_preferences(self.settings)
        self.assertEqual(actual, expected)

    def test_invalid_stored_values_fall_back_to_supported_preferences(self):
        self.settings.setValue("game/human_color", "not-a-color")
        self.settings.setValue("game/mode", "unsupported")
        self.settings.setValue("game/level", "invalid")
        self.settings.setValue("game/white_ai_level", 99)
        self.settings.setValue("game/time_control/label", "Custom · invalid")
        self.settings.setValue("game/time_control/base_seconds", "invalid")
        self.settings.setValue("game/time_control/increment_seconds", 900)

        preferences = load_game_preferences(self.settings)
        self.assertEqual(preferences.human_color, chess.WHITE)
        self.assertEqual(preferences.mode, "human")
        self.assertEqual(preferences.level, 5)
        self.assertEqual(preferences.ai_levels[chess.WHITE], 10)
        self.assertEqual(preferences.time_control["base_seconds"], 300)
        self.assertEqual(preferences.time_control["increment_seconds"], 60)

    def test_setup_dialog_uses_saved_preferences(self):
        save_game_preferences(
            self.settings,
            GamePreferences(
                human_color=chess.BLACK,
                level=8,
                mode="ai_vs_ai",
                ai_levels={chess.WHITE: 4, chess.BLACK: 9},
                time_control={
                    "base_seconds": 420,
                    "increment_seconds": 2,
                    "label": "Custom · 7+2",
                },
            ),
        )
        preferences = load_game_preferences(self.settings)
        dialog = NewGameDialog(
            None,
            preferences.human_color,
            preferences.level,
            preferences.mode,
            preferences.ai_levels,
            preferences.time_control,
        )
        try:
            self.assertEqual(dialog.selected_mode, "ai_vs_ai")
            self.assertEqual(dialog.selected_ai_levels[chess.WHITE], 4)
            self.assertEqual(dialog.selected_ai_levels[chess.BLACK], 9)
            self.assertEqual(dialog.time_control_combo.currentData(), "custom")
            self.assertEqual(dialog.custom_minutes.value(), 7)
            self.assertEqual(dialog.custom_seconds.value(), 0)
            self.assertEqual(dialog.custom_increment.value(), 2)
        finally:
            dialog.deleteLater()

    def test_zero_minute_and_seconds_custom_clock_round_trip(self):
        expected = GamePreferences(
            human_color=chess.WHITE,
            level=5,
            mode="human",
            ai_levels={chess.WHITE: 5, chess.BLACK: 7},
            time_control={
                "base_seconds": 15,
                "increment_seconds": 2,
                "label": "Custom · 15s+2",
            },
        )
        save_game_preferences(self.settings, expected)
        actual = load_game_preferences(self.settings)
        self.assertEqual(actual, expected)

        dialog = NewGameDialog(
            None,
            actual.human_color,
            actual.level,
            actual.mode,
            actual.ai_levels,
            actual.time_control,
        )
        try:
            self.assertEqual(dialog.custom_minutes.value(), 0)
            self.assertEqual(dialog.custom_seconds.value(), 15)
            self.assertEqual(dialog.selected_time_control["base_seconds"], 15)
            self.assertEqual(dialog.selected_time_control["label"], "Custom · 15s+2")
            # Switching modes keeps layout clean without error.
            dialog.mode_combo.setCurrentIndex(1)
            dialog.mode_combo.setCurrentIndex(0)
        finally:
            dialog.deleteLater()

    def test_main_window_initializes_from_saved_preferences(self):
        save_game_preferences(
            self.settings,
            GamePreferences(
                human_color=chess.BLACK,
                level=8,
                mode="ai_vs_ai",
                ai_levels={chess.WHITE: 4, chess.BLACK: 9},
                time_control={
                    "base_seconds": 420,
                    "increment_seconds": 2,
                    "label": "Custom · 7+2",
                },
            ),
        )
        bot = Mock()
        bot.has_trained_model = False
        with patch("src.gui.main.QSettings", return_value=self.settings):
            with patch("src.gui.main.NeuralChessBot", return_value=bot):
                window = MainWindow()
        try:
            self.assertEqual(window.human_color, chess.BLACK)
            self.assertEqual(window.level, 8)
            self.assertEqual(window.mode, "ai_vs_ai")
            self.assertEqual(window.ai_levels[chess.WHITE], 4)
            self.assertEqual(window.ai_levels[chess.BLACK], 9)
            self.assertEqual(window.time_control["base_seconds"], 420)
        finally:
            window.clock_timer.stop()
            window.engine_pulse_timer.stop()
            window.background_widget._timer.stop()
            window.close()


if __name__ == "__main__":
    unittest.main()
