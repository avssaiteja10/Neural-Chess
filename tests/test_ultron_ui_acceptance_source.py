"""Source-level acceptance tests for the ordered Chess Ultron UI revision.

These tests intentionally use only the Python standard library. They can run in
an environment without PySide6 or python-chess and verify that the expected
integration points remain present in the desktop source.
"""
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MAIN = (ROOT / "src" / "gui" / "main.py").read_text(encoding="utf-8")


class UltronUiAcceptanceSourceTests(unittest.TestCase):
    def test_evaluation_bar_precedes_board_and_is_initially_hidden(self):
        init = MAIN.index("self.evaluation_graph = EvaluationGraph()")
        hide = MAIN.index("self.evaluation_graph.setVisible(False)", init)
        add_meter = MAIN.index("board_area.addWidget(self.evaluation_graph", init)
        add_board = MAIN.index("board_area.addWidget(self.board_widget", init)
        self.assertLess(init, hide)
        self.assertLess(hide, add_meter)
        self.assertLess(add_meter, add_board)

    def test_numeric_score_badge_formats_pawns_and_mate_scores(self):
        self.assertIn("value = format_stockfish_score(raw_score)", MAIN)
        self.assertIn("painter.drawRoundedRect(badge_rect", MAIN)
        self.assertIn("Qt.AlignmentFlag.AlignCenter, value", MAIN)

    def test_piece_animation_uses_precise_refresh_timer_and_smooth_easing(self):
        self.assertIn("Qt.TimerType.PreciseTimer", MAIN)
        self.assertIn("duration = 0.19", MAIN)
        self.assertIn("1.0 - (1.0 - linear) ** 3", MAIN)
        self.assertIn("self._drag_position = event.position()", MAIN)

    def test_history_has_dedicated_container_and_compact_paired_rows(self):
        self.assertIn('history_panel.setObjectName("historyPanel")', MAIN)
        self.assertIn("history_layout.setContentsMargins(10, 9, 10, 9)", MAIN)
        self.assertIn("self.setFixedHeight(44 if is_last_row else 32)", MAIN)
        self.assertIn("self.history_list.setSpacing(0)", MAIN)
        self.assertIn("black_after_ply", MAIN)
        self.assertNotIn("class MoveHistoryDialog", MAIN)

    def test_actual_result_is_attached_only_to_final_history_row(self):
        self.assertIn("result_label: str | None = None", MAIN)
        self.assertIn("if result_label:", MAIN)
        self.assertIn("if not self.game_active and offset + 2 >= len(move_stack)", MAIN)
        self.assertIn('"MATCH COMPLETE · The actual result is attached to the final move in Move History."', MAIN)
        self.assertIn("The actual result is recorded beside the final move in Move History.", MAIN)

    def test_background_uses_cached_obsidian_backdrop_without_edge_waves(self):
        self.assertIn("def _ensure_backdrop(self) -> QPixmap:", MAIN)
        self.assertIn("painter.drawPixmap(0, 0, self._ensure_backdrop())", MAIN)
        self.assertIn('QColor("#060D1E")', MAIN)
        self.assertNotIn("def _edge_wave(", MAIN)

    def test_fullscreen_shortcuts_are_application_wide(self):
        self.assertIn('QShortcut(QKeySequence("F11"), self)', MAIN)
        self.assertIn('QShortcut(QKeySequence("Escape"), self)', MAIN)
        self.assertGreaterEqual(MAIN.count("setContext(Qt.ShortcutContext.ApplicationShortcut)"), 2)
        self.assertIn("def _toggle_fullscreen(self):", MAIN)

    def test_active_display_rate_updates_both_animated_widgets(self):
        self.assertIn("screen.refreshRate()", MAIN)
        self.assertIn("self.board_widget.set_refresh_rate(self._refresh_rate_hz)", MAIN)
        self.assertIn("self.background_widget.set_refresh_rate(self._refresh_rate_hz)", MAIN)
        self.assertIn("self.evaluation_graph.set_refresh_rate(self._refresh_rate_hz)", MAIN)
        self.assertIn("self.analysis_label.set_refresh_rate(self._refresh_rate_hz)", MAIN)

    def test_evaluation_graph_is_activated_by_stockfish_review(self):
        self.assertIn("self.evaluation_graph.set_scores(numeric_scores)", MAIN)
        self.assertIn("self.evaluation_graph.clear()", MAIN)
        self.assertIn("def start_stockfish_review(self):", MAIN)


if __name__ == "__main__":
    unittest.main()
