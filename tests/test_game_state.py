"""Tests for explicit, correctly scoped draw claims in the GUI layer."""

import unittest

import chess

from src.chess_core.game_state import (
    DrawClaimOption,
    automatic_outcome,
    can_claim_draw,
    draw_claim_options,
    is_game_finished,
    resolve_game_result,
)


class DrawClaimOptionTests(unittest.TestCase):
    def test_checkmate_result_overrides_external_result_hints(self):
        board = chess.Board()
        for san in ("f3", "e5", "g4", "Qh4#"):
            board.push_san(san)

        self.assertEqual(
            resolve_game_result(board, winner=chess.WHITE, is_draw=True),
            (chess.BLACK, False),
        )

    def test_timeout_or_forfeit_winner_is_preserved(self):
        board = chess.Board()
        for winner in (chess.WHITE, chess.BLACK):
            with self.subTest(winner=winner):
                self.assertEqual(
                    resolve_game_result(board, winner=winner),
                    (winner, False),
                )

    def test_claimed_threefold_repetition_is_an_explicit_draw(self):
        board = chess.Board()
        for san in ("Nf3", "Nf6", "Ng1", "Ng8") * 2:
            board.push_san(san)

        self.assertTrue(board.can_claim_threefold_repetition())
        self.assertIsNone(automatic_outcome(board))
        self.assertEqual(resolve_game_result(board, is_draw=True), (None, True))

    def test_current_threefold_claim_is_offered(self):
        board = chess.Board()
        cycle = ("Nf3", "Nf6", "Ng1", "Ng8")
        for _ in range(2):
            for san in cycle:
                board.push_san(san)

        options = draw_claim_options(board)
        self.assertIn(
            DrawClaimOption("threefold repetition"),
            options,
        )
        self.assertFalse(is_game_finished(board))

    def test_intended_move_threefold_claim_is_offered(self):
        board = chess.Board()
        for san in ("Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"):
            board.push_san(san)

        before_fen = board.fen()
        before_stack = len(board.move_stack)
        intended = chess.Move.from_uci("f6g8")

        options = draw_claim_options(board)
        self.assertIn(
            DrawClaimOption("threefold repetition", intended),
            options,
        )
        self.assertEqual(board.fen(), before_fen)
        self.assertEqual(len(board.move_stack), before_stack)

    def test_current_fifty_move_claim_is_offered(self):
        board = chess.Board(
            "7k/8/8/8/8/8/6p1/K5R1 w - - 100 51"
        )
        options = draw_claim_options(board)
        self.assertIn(DrawClaimOption("50-move rule"), options)

    def test_claimable_fifty_move_position_is_not_automatically_finished(self):
        board = chess.Board(
            "7k/8/8/8/8/8/6p1/K5R1 w - - 100 51"
        )
        self.assertTrue(board.can_claim_fifty_moves())
        self.assertTrue(can_claim_draw(board))
        self.assertFalse(is_game_finished(board))

    def test_intended_move_fifty_move_claim_is_offered(self):
        board = chess.Board(
            "7k/8/8/8/8/8/6p1/K5R1 w - - 99 50"
        )
        options = draw_claim_options(board)
        self.assertTrue(
            any(
                option.reason == "50-move rule"
                and option.move is not None
                for option in options
            )
        )

    def test_automatic_game_end_has_no_claim_options(self):
        board = chess.Board(
            "7k/8/8/8/8/8/8/K7 w - - 0 1"
        )
        self.assertIsNotNone(automatic_outcome(board))
        self.assertEqual(draw_claim_options(board), [])
        self.assertTrue(is_game_finished(board))

    def test_claimed_draw_marks_application_game_finished(self):
        board = chess.Board()
        claim = DrawClaimOption("threefold repetition")
        self.assertFalse(is_game_finished(board))
        self.assertTrue(is_game_finished(board, claim))

    def test_option_label_contains_intended_san(self):
        board = chess.Board()
        for san in ("Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"):
            board.push_san(san)

        option = DrawClaimOption(
            "threefold repetition",
            chess.Move.from_uci("f6g8"),
        )
        self.assertIn("Ng8", option.label(board))
        self.assertIn("threefold repetition", option.label(board))


if __name__ == "__main__":
    unittest.main()
