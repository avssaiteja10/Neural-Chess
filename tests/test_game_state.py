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

    def test_twofold_repetition_is_not_yet_finished(self):
        board = chess.Board()
        for san in ("Nf3", "Nf6", "Ng1", "Ng8"):
            board.push_san(san)

        self.assertIsNone(automatic_outcome(board))
        self.assertFalse(is_game_finished(board))
        self.assertFalse(can_claim_draw(board))
        self.assertEqual(draw_claim_options(board), [])

        for san in ("Nf3", "Nf6", "Ng1"):
            board.push_san(san)

        self.assertIsNone(automatic_outcome(board))
        self.assertFalse(is_game_finished(board))
        self.assertFalse(can_claim_draw(board))
        self.assertEqual(draw_claim_options(board), [])

    def test_threefold_repetition_is_an_automatic_draw(self):
        board = chess.Board()
        for san in ("Nf3", "Nf6", "Ng1", "Ng8") * 2:
            board.push_san(san)

        outcome = automatic_outcome(board)
        self.assertIsNotNone(outcome)
        self.assertEqual(outcome.termination, chess.Termination.THREEFOLD_REPETITION)
        self.assertIsNone(outcome.winner)
        self.assertTrue(is_game_finished(board))
        self.assertEqual(resolve_game_result(board), (None, True))
        self.assertFalse(can_claim_draw(board))
        self.assertEqual(draw_claim_options(board), [])

    def test_checkmate_on_repeated_board_still_wins_instead_of_draw(self):
        board = chess.Board()
        for san in ("f3", "e5", "g4", "Qh4#"):
            board.push_san(san)

        outcome = automatic_outcome(board)
        self.assertIsNotNone(outcome)
        self.assertEqual(outcome.termination, chess.Termination.CHECKMATE)
        self.assertEqual(outcome.winner, chess.BLACK)
        self.assertEqual(resolve_game_result(board), (chess.BLACK, False))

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
        claim = DrawClaimOption("50-move rule")
        self.assertFalse(is_game_finished(board))
        self.assertTrue(is_game_finished(board, claim))

    def test_option_label_contains_intended_san(self):
        board = chess.Board(
            "7k/8/8/8/8/8/6p1/K5R1 w - - 99 50"
        )
        options = draw_claim_options(board)
        intended_option = next(opt for opt in options if opt.move is not None)
        san = board.san(intended_option.move)
        self.assertIn(san, intended_option.label(board))
        self.assertIn("50-move rule", intended_option.label(board))


if __name__ == "__main__":
    unittest.main()
