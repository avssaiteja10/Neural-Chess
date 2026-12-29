import io
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
import chess.pgn
from PySide6.QtWidgets import QApplication

from src.gui.game_memory import GameMemoryStore
from src.gui.main import BoardCommentBubble, MainWindow, UltronCommentBanner, UltronIntroOverlay
from src.gui.sound_effects import ensure_intro_sound_file


class UiAndMemoryTests(unittest.TestCase):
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

    def _cleanup(self, w):
        w._top_moves_timer.stop()
        w._cancel_top_moves_worker(wait=True)
        w.clock_timer.stop()
        w.engine_pulse_timer.stop()
        w.background_widget._timer.stop()
        w.board_widget._move_animation_timer.stop()
        w.evaluation_graph._meter_animation_timer.stop()
        w.close()

    def test_intro_sound_valid_and_long(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = ensure_intro_sound_file(Path(tmp))
            with wave.open(str(path), "rb") as h:
                seconds = h.getnframes() / h.getframerate()
            self.assertGreater(seconds, 3.5)

    def test_intro_duration(self):
        w = self._window()
        try:
            overlay = UltronIntroOverlay(w)
            self.assertGreaterEqual(overlay._duration, 3.5)
            overlay._timer.stop()
            overlay.hide()
        finally:
            self._cleanup(w)

    def test_banner_outgoing_and_signal(self):
        banner = UltronCommentBanner("ONE")
        seen = []
        banner.comment_changed.connect(seen.append)
        banner.setText("TWO")
        self.assertEqual(banner._outgoing_text, "ONE")
        self.assertEqual(seen, ["TWO"])
        banner._anim_timer.stop()

    def test_bubble_shows(self):
        bubble = BoardCommentBubble()
        bubble.resize(400, 80)
        bubble.show_comment("HELLO")
        self.assertTrue(bubble.isVisible())
        bubble.hide_now()
        self.assertFalse(bubble.isVisible())

    def test_memory_store_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = GameMemoryStore(Path(tmp) / "mem.json")
            board = chess.Board()
            for san in ("e4", "e5", "Nf3"):
                board.push_san(san)
            first = store.save_game(
                board, mode="human", human_color=chess.WHITE, level=3,
                ai_levels={chess.WHITE: 3, chess.BLACK: 3}, actual_winner=chess.WHITE,
                actual_draw=False, reason="test", time_control_label="Untimed",
            )
            second = store.save_game(
                board, mode="ai_vs_ai", human_color=chess.WHITE, level=3,
                ai_levels={chess.WHITE: 2, chess.BLACK: 4}, actual_winner=None,
                actual_draw=True, reason="test", time_control_label="Untimed",
            )
            self.assertIsNone(store.save_game(
                chess.Board(), mode="human", human_color=chess.WHITE, level=1,
                ai_levels={}, actual_winner=None, actual_draw=False, reason="", time_control_label="",
            ))
            games = store.list_games()
            self.assertEqual([g["id"] for g in games], [second["id"], first["id"]])
            self.assertFalse((Path(tmp) / "raw" / "app_played_games.pgn").exists())
            parsed = chess.pgn.read_game(io.StringIO(first["pgn"]))
            self.assertIsNotNone(parsed)
            self.assertEqual(len(list(parsed.mainline_moves())), 3)
            out = Path(tmp) / "x.pgn"
            store.export_pgn(first, out)
            self.assertIn("1. e4 e5 2. Nf3", out.read_text(encoding="utf-8"))
            self.assertTrue(store.delete_game(first["id"]))
            self.assertEqual(len(store.list_games()), 1)

    def test_analysis_box_replaces_match_controls_and_closes(self):
        w = self._window()
        try:
            self.assertFalse(w._analysis_box_open)
            self.assertTrue(w.analysis_box.isHidden())
            self.assertFalse(w.match_status_container.isHidden())
            self.assertFalse(w.match_controls_container.isHidden())
            w._set_analysis_box_open(True)
            self.assertFalse(w.analysis_box.isHidden())
            self.assertTrue(w.match_status_container.isHidden())
            self.assertTrue(w.match_controls_container.isHidden())
            w.close_analysis_button.click()
            self.assertFalse(w._analysis_box_open)
            self.assertTrue(w.analysis_box.isHidden())
            self.assertFalse(w.match_status_container.isHidden())
            self.assertFalse(w.match_controls_container.isHidden())
        finally:
            self._cleanup(w)

    def test_review_branch_does_not_touch_game(self):
        w = self._window()
        try:
            for san in ("e4", "e5"):
                w.board.push_san(san)
            w.review_mode = True
            w.review_ply = 1
            w._top_moves_timer.stop()
            w._try_review_branch_move(chess.E7, chess.E5)
            self.assertIsNotNone(w._review_branch_board)
            self.assertEqual(len(w.board.move_stack), 2)
            self.assertEqual(len(w._review_branch_board.move_stack), 2)
            w._try_review_branch_move(chess.G1, chess.F3)
            self.assertEqual(len(w._review_branch_board.move_stack), 3)
            w._on_top_moves_completed(
                w._top_moves_request_id,
                [{"rank": 1, "uci": "b8c6", "san": "Nc6", "score_cp": 250, "score_label": "+2.5", "pv_san": "Nc6"}],
            )
            self.assertEqual(w.evaluation_graph._live_score_override, 250)
            w._clear_review_branch()
            self.assertIsNone(w._review_branch_board)
            self.assertIsNone(w.evaluation_graph._live_score_override)
            self.assertEqual(len(w.board.move_stack), 2)
        finally:
            self._cleanup(w)

    def test_import_pgn_file_single_and_multi(self):
        pgn_text = (
            '[Event "G1"]\n[White "Alice"]\n[Black "Bob"]\n[Result "1-0"]\n\n'
            '1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0\n\n'
            '[Event "G2"]\n[White "Carol"]\n[Black "Dave"]\n[Result "1/2-1/2"]\n\n'
            '1. d4 d5 2. c4 1/2-1/2\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            pgn_path = Path(tmp) / "my_games.pgn"
            pgn_path.write_text(pgn_text, encoding="utf-8")
            store = GameMemoryStore(Path(tmp) / "mem.json")
            imported = store.import_pgn_file(pgn_path)
            self.assertEqual(len(imported), 2)
            self.assertEqual(imported[0]["mode"], "Imported PGN")
            self.assertEqual(imported[0]["moves"], 7)
            self.assertEqual(imported[1]["moves"], 3)
            self.assertEqual(len(store.list_games()), 2)

    def test_board_only_shows_centered_spacer_and_ultron_panel(self):
        w = self._window()
        try:
            self.assertIs(w.board_comment_bubble.parent(), w.board_only_ultron_panel)
            self.assertEqual(
                w.board_only_left_spacer.width(),
                w.board_only_ultron_panel.width(),
            )
            w._set_board_only_mode(True)
            self.assertFalse(w.board_only_left_spacer.isHidden())
            self.assertFalse(w.board_only_ultron_panel.isHidden())
            w._set_board_only_mode(False)
            self.assertTrue(w.board_only_left_spacer.isHidden())
            self.assertTrue(w.board_only_ultron_panel.isHidden())
        finally:
            self._cleanup(w)

    def test_terminal_centipawns_white_and_black_mate(self):
        from src.gui.main import _terminal_centipawns
        # Fool's mate: Black checkmates White -> -10000
        black_mates = chess.Board()
        for san in ("f3", "e5", "g4", "Qh4#"):
            black_mates.push_san(san)
        self.assertEqual(_terminal_centipawns(black_mates), -10000)
        # Scholar's mate: White checkmates Black -> +10000
        white_mates = chess.Board()
        for san in ("e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6", "Qxf7#"):
            white_mates.push_san(san)
        self.assertEqual(_terminal_centipawns(white_mates), 10000)
        # Non-terminal -> None
        self.assertIsNone(_terminal_centipawns(chess.Board()))

    def test_active_game_history_peek_hides_analysis_bar(self):
        w = self._window()
        try:
            w.board.push_san("e4")
            w.board.push_san("e5")
            w.game_active = True
            w.mode = "ai_vs_ai"
            w.show_review_position(1)
            self.assertTrue(w.evaluation_graph.isHidden())
            self.assertFalse(w._analysis_box_open)
            self.assertFalse(w._top_moves_timer.isActive())
        finally:
            self._cleanup(w)

    def test_saved_analysis_roundtrip_and_arrow_revert(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = GameMemoryStore(Path(tmp) / "mem.json")
            board = chess.Board()
            for san in ("e4", "e5"):
                board.push_san(san)
            store.save_game(
                board, mode="human", human_color=chess.WHITE, level=5,
                ai_levels={chess.WHITE: 5, chess.BLACK: 5},
                actual_winner=None, actual_draw=True, reason="test",
                time_control_label="Untimed",
            )
            moves_uci = [m.uci() for m in board.move_stack]
            top_by_ply = [
                [{"rank": 1, "uci": "e2e4", "san": "e4", "score_cp": 25, "score_label": "+0.2", "pv_san": "e4"}],
                [{"rank": 1, "uci": "e7e5", "san": "e5", "score_cp": 20, "score_label": "+0.2", "pv_san": "e5"}],
                [{"rank": 1, "uci": "g1f3", "san": "Nf3", "score_cp": 30, "score_label": "+0.3", "pv_san": "Nf3"}],
            ]
            self.assertTrue(store.save_analysis_for_moves(moves_uci, [25, 20, 30], top_by_ply))
            cached = store.get_analysis_for_moves(moves_uci)
            self.assertIsNotNone(cached)
            self.assertEqual(cached["scores"], [25, 20, 30])
            self.assertEqual(cached["top_moves_by_ply"][2][0]["san"], "Nf3")

            w = self._window()
            try:
                w.game_memory = store
                w.board = board.copy(stack=True)
                w.game_active = False
                w.review_mode = True
                w._load_cached_or_start_review(auto_start_stockfish=False)
                self.assertEqual(w._review_top_moves[0]["san"], "e4")
                # Enter a what-if branch, then arrow-key reverts to original game ply.
                w.show_review_position(1)
                self.assertEqual(w._review_top_moves[0]["san"], "e5")
                w._try_review_branch_move(chess.C7, chess.C5)
                self.assertIsNotNone(w._review_branch_board)
                w._step_review_with_arrows(2, revert_only_if_branched=True)
                self.assertIsNone(w._review_branch_board)
                self.assertEqual(w.review_ply, 1)
                self.assertEqual(w._review_top_moves[0]["san"], "e5")
            finally:
                self._cleanup(w)

    def test_copyright_footer_and_onefile_meipass_resolution(self):
        import sys
        from unittest.mock import patch as _patch
        from src.runtime_paths import resolve_app_path
        w = self._window()
        try:
            self.assertEqual(w.copyright_label.text(), "© 2026 AVS Sai Teja All Rights Reserved.")
        finally:
            self._cleanup(w)
        with tempfile.TemporaryDirectory() as tmp:
            sentinel = Path(tmp) / "assets" / "hello.txt"
            sentinel.parent.mkdir(parents=True, exist_ok=True)
            sentinel.write_text("ok", encoding="utf-8")
            with _patch.object(sys, "frozen", True, create=True), _patch.object(sys, "_MEIPASS", tmp, create=True):
                self.assertEqual(resolve_app_path("assets/hello.txt"), sentinel.resolve())

    def test_stockfish_popen_hides_console_window_on_windows(self):
        import subprocess
        from src.gui.main import _stockfish_popen_kwargs
        kwargs = _stockfish_popen_kwargs()
        if os.name == "nt":
            self.assertEqual(
                kwargs.get("creationflags"),
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
            self.assertIn("startupinfo", kwargs)
            self.assertEqual(kwargs["startupinfo"].wShowWindow, getattr(subprocess, "SW_HIDE", 0))
        else:
            self.assertEqual(kwargs, {})

    def test_saved_memory_dialog_v2_headings_and_turn_lines(self):
        from src.gui.main import SavedMemoryDialog
        with tempfile.TemporaryDirectory() as tmp:
            store = GameMemoryStore(Path(tmp) / "mem.json")
            w = self._window()
            try:
                w.game_memory = store
                # Empty store should render cleanly without crashing.
                empty_dlg = SavedMemoryDialog(w)
                self.assertEqual(empty_dlg.count_pill.text(), "0 ARCHIVED MATCHES")
                self.assertEqual(empty_dlg.event_heading_label.text(), "No Saved Matches")
                empty_dlg.close()

                board = chess.Board()
                for san in ("e4", "e5", "Nf3", "Nc6"):
                    board.push_san(san)
                store.save_game(
                    board, mode="human", human_color=chess.WHITE, level=5,
                    ai_levels={chess.WHITE: 5, chess.BLACK: 5},
                    actual_winner=chess.WHITE, actual_draw=False, reason="test",
                    time_control_label="5m + 0",
                )
                dlg = SavedMemoryDialog(w)
                self.assertEqual(dlg.count_pill.text(), "1 ARCHIVED MATCH")
                self.assertEqual(dlg.event_heading_label.text(), "Neural Chess Match")
                self.assertIn("Site:", dlg.site_subheading_label.text())
                self.assertIn("Date:", dlg.date_subheading_label.text())
                rendered = dlg.pgn_view.toPlainText()
                self.assertIn("1.", rendered)
                self.assertIn("2.", rendered)
                self.assertIn("e4", rendered)
                self.assertIn("Nf3", rendered)
                # Ensure turn 1 and turn 2 are on separate lines.
                lines = [ln.strip() for ln in rendered.splitlines() if ln.strip()]
                turn1_idx = next(i for i, ln in enumerate(lines) if "1." in ln or "e4" in ln)
                turn2_idx = next(i for i, ln in enumerate(lines) if "2." in ln or "Nf3" in ln)
                self.assertLess(turn1_idx, turn2_idx)
                dlg.close()
            finally:
                self._cleanup(w)

    def test_board_only_ai_vs_ai_dual_icons_and_opposing_bubbles(self):
        w = self._window()
        try:
            w.mode = "ai_vs_ai"
            w.ai_levels = {chess.WHITE: 8, chess.BLACK: 10}
            w._set_board_only_mode(True)
            self.assertFalse(w.board_black_ai_box.isHidden())
            self.assertFalse(w.board_white_ai_box.isHidden())
            self.assertTrue(w.board_only_ultron_avatar.isHidden())
            self.assertTrue(w.board_black_ai_bubble._tail_down)
            self.assertFalse(w.board_white_ai_bubble._tail_down)

            w.board_black_ai_bubble.hide_now()
            w.board_white_ai_bubble.hide_now()
            w._last_speaking_ai_color = chess.BLACK
            w._on_ultron_comment("BLACK SPEAKS")
            self.assertFalse(w.board_black_ai_bubble.isHidden())
            self.assertTrue(w.board_white_ai_bubble.isHidden())

            w._last_speaking_ai_color = chess.WHITE
            w._on_ultron_comment("WHITE SPEAKS")
            self.assertFalse(w.board_white_ai_bubble.isHidden())

            w.board_black_ai_bubble.hide_now()
            w.board_white_ai_bubble.hide_now()
            w._set_board_only_mode(False)
        finally:
            self._cleanup(w)

    def test_normal_mode_ai_vs_ai_highlights_speaking_ai(self):
        w = self._window()
        try:
            w.mode = "human"
            w._sync_ai_speaker_ui()
            self.assertTrue(w.ai_speaker_strip.isHidden())
            self.assertFalse(w.player_label.isHidden())

            w.mode = "ai_vs_ai"
            w.ai_levels = {chess.WHITE: 7, chess.BLACK: 9}
            w._last_speaking_ai_color = chess.BLACK
            w._sync_ai_speaker_ui()
            self.assertFalse(w.ai_speaker_strip.isHidden())
            self.assertTrue(w.player_label.isHidden())
            self.assertIn("SPEAKING", w.black_ai_speaker_pill.text())
            self.assertNotIn("SPEAKING", w.white_ai_speaker_pill.text())

            w._last_speaking_ai_color = chess.WHITE
            w._sync_ai_speaker_ui()
            self.assertIn("SPEAKING", w.white_ai_speaker_pill.text())
            self.assertNotIn("SPEAKING", w.black_ai_speaker_pill.text())
        finally:
            self._cleanup(w)

    def test_board_only_left_clock_visible_only_while_playing_and_board_centered(self):
        w = self._window()
        try:
            w.resize(1920, 1080)
            w.show()
            w._set_board_only_mode(True)
            w.game_active = False
            w.update_clock_display()
            w.refresh_board()
            self.app.processEvents()
            self.assertTrue(w.board_only_clock_card.isHidden())
            self.assertEqual(w.board_only_left_spacer.width(), w.board_only_ultron_panel.width())

            # Playing timed game -> clock card visible on left & board centered
            w.time_control = {"base_seconds": 300, "increment_seconds": 2, "label": "5m+2"}
            w.clock_remaining = {chess.WHITE: 300.0, chess.BLACK: 295.0}
            w.game_active = True
            w.review_mode = False
            w.update_clock_display()
            w.refresh_board()
            self.app.processEvents()
            self.assertFalse(w.board_only_clock_card.isHidden())
            self.assertEqual(w.board_only_top_clock_value.text(), "04:55")
            self.assertEqual(w.board_only_bottom_clock_value.text(), "05:00")
            card_cx = w.board_card.width() / 2.0
            brect = w.board_widget._board_rect().translated(w.board_widget.geometry().topLeft())
            self.assertLessEqual(abs(brect.center().x() - card_cx), 1.5)

            # Review mode with eval graph -> clock card hidden & board still centered
            w.game_active = False
            w.review_mode = True
            w.evaluation_graph.setVisible(True)
            w.refresh_board()
            self.app.processEvents()
            self.assertTrue(w.board_only_clock_card.isHidden())
            brect_rev = w.board_widget._board_rect().translated(w.board_widget.geometry().topLeft())
            self.assertLessEqual(abs(brect_rev.center().x() - card_cx), 1.5)
        finally:
            self._cleanup(w)

    def test_start_button_removed_and_full_board_draw_forfeit_buttons(self):
        w = self._window()
        try:
            self.assertFalse(hasattr(w, "start_pos_button"))
            w._set_board_only_mode(True)
            w.mode = "human"
            w.game_active = True
            w.update_status()
            self.assertFalse(w.board_only_clock_card.isHidden())
            self.assertFalse(w.board_only_claim_draw_button.isHidden())
            self.assertFalse(w.board_only_forfeit_button.isHidden())
            self.assertEqual(w.board_only_forfeit_button.text(), "Forfeit")

            w.mode = "ai_vs_ai"
            w.update_status()
            self.assertTrue(w.board_only_claim_draw_button.isHidden())
            self.assertFalse(w.board_only_forfeit_button.isHidden())
            self.assertEqual(w.board_only_forfeit_button.text(), "End Match")

            w.game_active = False
            w.update_status()
            self.assertTrue(w.board_only_claim_draw_button.isHidden())
            self.assertTrue(w.board_only_forfeit_button.isHidden())
        finally:
            self._cleanup(w)

    def test_continuous_pawn_premoves_and_capture_premoves(self):
        w = self._window()
        try:
            # Make it Black (AI)'s turn with NO running worker (tests dead-zone fix too)
            w.mode = "human"
            w.human_color = chess.WHITE
            w.game_active = True
            w.review_mode = False
            w.board.push_san("a3")
            w._active_worker = None
            self.assertTrue(w._can_queue_premove())

            # 4 clicks: e2 -> e3 -> e4 -> e5
            w.on_square_click(chess.E2)
            w.on_square_click(chess.E3)
            w.on_square_click(chess.E4)
            w.on_square_click(chess.E5)
            self.assertEqual([m.uci() for m in w.premoves], ["e2e3", "e3e4", "e4e5"])

            # Clear and test anticipated diagonal capture premove onto empty square (d2 -> c3? no, e2 -> d3)
            w._clear_premoves()
            w.on_square_click(chess.E2)
            w.on_square_click(chess.D3)
            self.assertEqual([m.uci() for m in w.premoves], ["e2d3"])

            # Test direct capture premove onto an enemy piece & recapture onto friendly piece
            w._clear_premoves()
            w.board = chess.Board("4k3/8/8/3p4/4P3/3N4/8/4K3 b - - 0 1")
            w.on_square_click(chess.E4)
            w.on_square_click(chess.D5)
            self.assertEqual([m.uci() for m in w.premoves], ["e4d5"])

            # Recapture premove: knight f3 -> friendly pawn on d4
            w._clear_premoves()
            w.board = chess.Board("4k3/8/8/8/3P4/5N2/8/4K3 b - - 0 1")
            w.on_square_click(chess.F3)
            w.on_square_click(chess.D4)
            self.assertEqual([m.uci() for m in w.premoves], ["f3d4"])
        finally:
            self._cleanup(w)

    def test_commentary_hidden_during_review_and_full_board_analysis_shows_move_type_and_history(self):
        w = self._window()
        try:
            # Active non-review state: commentary banner is visible.
            w.game_active = True
            w.review_mode = False
            w._set_analysis_box_open(False)
            self.assertFalse(w.analysis_label.isHidden())

            # Opening analysis or review hides commentary banner and speaker strip.
            w._set_analysis_box_open(True)
            self.assertTrue(w.analysis_label.isHidden())
            self.assertTrue(w.ai_speaker_strip.isHidden())

            # Finished 2-ply game in Full-Board review mode.
            for san in ("e4", "e5"):
                w.board.push_san(san)
            w.game_active = False
            w.review_mode = True
            w.resize(1920, 1080)
            w.show()
            w._on_stockfish_completed(
                w._stockfish_review_generation,
                {
                    "scores": [25, 20, 25],
                    "top_moves_by_ply": [
                        [{"rank": 1, "uci": "e2e4", "san": "e4", "score_cp": 25, "score_label": "+0.2", "pv_san": "e4"}],
                        [{"rank": 1, "uci": "e7e5", "san": "e5", "score_cp": 20, "score_label": "+0.2", "pv_san": "e5"}],
                        [],
                    ],
                },
            )
            w._set_board_only_mode(True)
            w.show_review_position(1)
            self.app.processEvents()

            self.assertTrue(w.board_only_ultron_avatar.isHidden())
            self.assertTrue(w.board_black_ai_box.isHidden())
            self.assertTrue(w.board_comment_bubble.isHidden())
            self.assertFalse(w.board_only_review_container.isHidden())
            self.assertIn("e4", w.bo_move_class_title_label.text())
            self.assertEqual(w.board_only_history_list.count(), 1)

            # New commentary messages must NOT pop up bubbles during review.
            w._on_ultron_comment("SHOULD NOT POP UP")
            self.assertTrue(w.board_comment_bubble.isHidden())
            self.assertTrue(w.board_black_ai_bubble.isHidden())
            self.assertTrue(w.board_white_ai_bubble.isHidden())

            card_cx = w.board_card.width() / 2.0
            brect = w.board_widget._board_rect().translated(w.board_widget.geometry().topLeft())
            self.assertLessEqual(abs(brect.center().x() - card_cx), 1.5)
        finally:
            self._cleanup(w)

    def test_bot_worker_no_ponder_sleep_in_timed_self_play(self):
        import time
        from src.gui.main import BotWorker

        bot = Mock()
        bot.choose_move.return_value = chess.Move.from_uci("e2e4")
        worker = BotWorker(
            bot, chess.Board(), level=10, game_id=1,
            think_time_seconds=0.5, self_play=True, clock_enabled=True,
        )
        t0 = time.monotonic()
        worker.run()
        self.assertLess(time.monotonic() - t0, 0.25)

    def test_threefold_repetition_automatically_finishes_gui_game_as_draw(self):
        w = self._window()
        try:
            w.game_active = True
            for san in ("Nf3", "Nf6", "Ng1", "Ng8") * 2:
                w.board.push_san(san)
            w.update_status()
            self.assertFalse(w.game_active)
            self.assertTrue(w.actual_draw)
            self.assertIsNone(w.actual_winner)
            self.assertIn("threefold repetition", w.status_label.text().lower())
        finally:
            self._cleanup(w)


if __name__ == "__main__":
    unittest.main()
