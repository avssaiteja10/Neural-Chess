"""Source-contract tests for antagonist obsidian backdrop and startup controls."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "src" / "gui" / "main.py").read_text(encoding="utf-8")


class UltronAntagonistThemeContractTests(unittest.TestCase):
    def test_startup_opens_setup_dialog(self):
        self.assertIn("UltronIntroOverlay(", SOURCE)
        self.assertIn("window.new_game", SOURCE)
        self.assertIn("dialog = NewGameDialog(", SOURCE)

    def test_ai_vs_ai_hides_undo_and_draw_and_shows_end_match(self):
        self.assertIn("self.undo_button.setVisible(active and not is_ai_match)", SOURCE)
        self.assertIn("self.claim_draw_button.setVisible(active and not is_ai_match)", SOURCE)
        self.assertIn("self.forfeit_button.setVisible(active)", SOURCE)
        self.assertIn('self.forfeit_button.setText("End Match" if is_ai_match else "Forfeit")', SOURCE)
        self.assertIn("self.new_game_button.setVisible(not active)", SOURCE)
        self.assertIn("self.stockfish_review_button.setVisible(has_finished_game)", SOURCE)

    def test_background_uses_cached_obsidian_backdrop_without_blur_lag(self):
        self.assertIn("def _ensure_backdrop(self) -> QPixmap:", SOURCE)
        self.assertIn('QColor("#040509")', SOURCE)
        self.assertIn("self._cached_backdrop = None", SOURCE)
        self.assertNotIn("QGraphicsDropShadowEffect(widget)", SOURCE)

    def test_border_gutters_allow_the_effect_to_show(self):
        self.assertIn("root.setContentsMargins(18, 14, 18, 14)", SOURCE)

    def test_score_badge_is_wider_and_bolder(self):
        self.assertIn("self.setFixedWidth(154)", SOURCE)
        self.assertIn("badge_width = 96.0", SOURCE)
        self.assertIn("badge_x = 52.0", SOURCE)
        self.assertIn("format_stockfish_score(raw_score)", SOURCE)

    def test_numeric_score_is_also_in_review_status(self):
        self.assertIn('Evaluation {format_stockfish_score(final_score)}', SOURCE)


if __name__ == "__main__":
    unittest.main()
