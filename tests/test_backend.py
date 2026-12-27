import unittest

import chess

from src.device import resolve_device
from src.chess_core.bot import NeuralChessBot
from src.chess_core.search import choose_search_move


class DeviceTests(unittest.TestCase):
    def test_cpu_can_be_selected_explicitly(self):
        self.assertEqual(
            resolve_device("cpu"),
            __import__("torch").device("cpu"),
        )


class SearchTests(unittest.TestCase):
    def test_search_returns_legal_move_with_value_function(self):
        board = chess.Board()
        move = choose_search_move(
            board,
            depth=1,
            beam_width=3,
            value_evaluator=lambda position: 0.0,
        )
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)

    def test_mate_position_has_no_legal_move(self):
        board = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        self.assertTrue(board.is_checkmate())
        bot = NeuralChessBot(
            checkpoint_path="checkpoints/missing_policy.pt",
            device="cpu",
        )
        self.assertIsNone(bot.choose_move(board, level=5))

    def test_untrained_fallback_returns_legal_move(self):
        board = chess.Board()
        bot = NeuralChessBot(
            checkpoint_path="checkpoints/missing_policy.pt",
            device="cpu",
        )
        move = bot.choose_move(board, level=5)
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)


if __name__ == "__main__":
    unittest.main()
