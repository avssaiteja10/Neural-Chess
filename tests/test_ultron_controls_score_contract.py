"""Source-contract tests for startup controls and Stockfish score visibility."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "src" / "gui" / "main.py").read_text(encoding="utf-8")


class TestUltronControlsAndScoreContract(unittest.TestCase):
    def test_application_starts_in_setup_state(self):
        self.assertIn("self.game_active = False", SOURCE)
        self.assertIn("Ready for a new match. Choose New Game to continue.", SOURCE)

    def test_new_game_visible_before_match(self):
        self.assertIn("self.new_game_button.setVisible(not active)", SOURCE)
        self.assertIn("dialog = NewGameDialog(", SOURCE)

    def test_setup_dialog_opens_on_application_launch(self):
        self.assertIn("UltronIntroOverlay(", SOURCE)
        self.assertIn("window.new_game", SOURCE)

    def test_only_turn_controls_visible_during_match(self):
        self.assertIn("self.undo_button.setVisible(active and not is_ai_match)", SOURCE)
        self.assertIn("self.claim_draw_button.setVisible(active and not is_ai_match)", SOURCE)
        self.assertIn("self.forfeit_button.setVisible(active)", SOURCE)
        self.assertIn('self.forfeit_button.setText("End Match" if is_ai_match else "Forfeit")', SOURCE)
        self.assertIn("self.new_game_button.setVisible(not active)", SOURCE)
        self.assertIn("self.stockfish_review_button.setVisible(has_finished_game)", SOURCE)

    def test_stockfish_review_returns_after_finished_game(self):
        self.assertIn("has_finished_game = not active and bool(self.board.move_stack)", SOURCE)
        self.assertIn("self._set_game_controls_visible()", SOURCE)

    def test_evaluation_meter_has_room_for_numeric_badge(self):
        self.assertIn("self.setFixedWidth(154)", SOURCE)
        self.assertIn("badge_width = 96.0", SOURCE)
        self.assertIn("value = format_stockfish_score(raw_score)", SOURCE)

    def test_new_match_resets_old_review_progress(self):
        self.assertIn('self.stockfish_progress.setValue(0)', SOURCE)
        self.assertIn('self.stockfish_progress.setVisible(False)', SOURCE)

    def test_score_badge_is_drawn_next_to_meter(self):
        self.assertIn("badge_x = 52.0", SOURCE)
        self.assertIn("painter.drawRoundedRect(badge_rect, 6, 6)", SOURCE)
        self.assertIn("Qt.AlignmentFlag.AlignCenter, value", SOURCE)


if __name__ == "__main__":
    unittest.main()
