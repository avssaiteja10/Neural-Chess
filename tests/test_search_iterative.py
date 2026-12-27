import time
import unittest

import chess

from src.chess_core.search import choose_search_move


class IterativeSearchTests(unittest.TestCase):
    def test_search_returns_a_legal_move_and_preserves_board_state(self):
        board = chess.Board()
        original_fen = board.fen()
        move = choose_search_move(board, depth=3, beam_width=8)
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), original_fen)

    def test_expired_deadline_still_returns_a_legal_fallback(self):
        board = chess.Board()
        original_fen = board.fen()
        move = choose_search_move(
            board,
            depth=8,
            beam_width=12,
            deadline=time.monotonic() - 1.0,
        )
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), original_fen)

    def test_pre_cancelled_search_returns_a_legal_fallback(self):
        import threading

        board = chess.Board()
        stop_event = threading.Event()
        stop_event.set()
        move = choose_search_move(
            board,
            depth=6,
            beam_width=10,
            stop_event=stop_event,
        )
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(len(board.move_stack), 0)


if __name__ == "__main__":
    unittest.main()
