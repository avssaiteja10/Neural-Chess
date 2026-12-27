from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "src" / "gui" / "main.py").read_text(encoding="utf-8")


class TestUltronLatestUISourceAcceptance(unittest.TestCase):
    def test_actual_result_banner(self):
        self.assertIn('self.result_banner.setText(self._actual_result_label() or "MATCH COMPLETE")', SOURCE)
        self.assertIn('self.result_banner.setVisible(True)', SOURCE)

    def test_right_drag_yellow_arrows_and_square_mark(self):
        self.assertIn('self._right_arrow_start = square', SOURCE)
        self.assertIn('self.arrow_added.emit(origin, destination)', SOURCE)
        self.assertIn('QColor(252, 198, 32, 238)', SOURCE)
        self.assertIn('QColor(248, 198, 42, 115)', SOURCE)

    def test_left_click_clears_arrows_and_marks(self):
        self.assertIn('self.marked_squares.clear()', SOURCE)
        self.assertIn('self.annotation_arrows.clear()', SOURCE)
        self.assertIn('self.arrows_cleared.emit()', SOURCE)

    def test_game_controls_hidden_during_play(self):
        self.assertIn('self.new_game_button.setVisible(not active)', SOURCE)
        self.assertIn('self.undo_button.setVisible(active and not is_ai_match)', SOURCE)
        self.assertIn('self.claim_draw_button.setVisible(active and not is_ai_match)', SOURCE)
        self.assertIn('self.forfeit_button.setVisible(active)', SOURCE)

    def test_piece_animation_and_board_caching(self):
        self.assertIn('def _ensure_board_cache(self, board_rect: QRectF) -> QPixmap:', SOURCE)
        self.assertIn('1.0 - (1.0 - linear) ** 3', SOURCE)
        self.assertIn('duration = 0.19', SOURCE)
        self.assertIn('self._drag_position = event.position()', SOURCE)
        self.assertIn('render_piece_pixmap(', SOURCE)

    def test_ultron_comment_banner_popup_and_no_scan_prefixes(self):
        self.assertIn('class UltronCommentBanner(QWidget):', SOURCE)
        self.assertIn('self.analysis_label = UltronCommentBanner(', SOURCE)
        self.assertNotIn('ULTRON SCAN', SOURCE)
        self.assertNotIn('ULTRON RESPONSE', SOURCE)
        self.assertNotIn('"ULTRON: ', SOURCE)

    def test_move_history_has_bottom_padding_and_scroll_to_bottom(self):
        self.assertIn('layout.setContentsMargins(5, 2, 5, 12 if is_last_row else 2)', SOURCE)
        self.assertIn('self.history_list.scrollToBottom()', SOURCE)
        self.assertIn('is_last_row=(offset + 2 >= len(move_stack))', SOURCE)

    def test_antagonist_backdrop_and_efficiency(self):
        self.assertIn('#060D1E', SOURCE)
        self.assertIn('def hideEvent(self, event):\n        self._timer.stop()', SOURCE)

    def test_multi_premove_board_only_intro_and_sounds(self):
        self.assertIn('self.premoves: list[chess.Move] = []', SOURCE)
        self.assertIn('def _virtual_premove_board(self) -> chess.Board:', SOURCE)
        self.assertIn('def _set_board_only_mode(self, enabled: bool):', SOURCE)
        self.assertIn('class UltronIntroOverlay(QWidget):', SOURCE)
        self.assertIn('self.sounds = ChessSoundEffects(self)', SOURCE)
        self.assertIn('self.review_ply = 0', SOURCE)


if __name__ == "__main__":
    unittest.main()
