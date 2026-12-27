"""Regression tests for policy-ranked, deadline-bounded AI move selection."""

import threading
import time
import unittest
from unittest.mock import patch

import chess

from src.chess_core.bot import NeuralChessBot, SELF_PLAY_SEARCH_SETTINGS


class BotSearchPriorityTests(unittest.TestCase):
    def make_bot(self):
        # Avoid loading a checkpoint; the move scorer and search function are
        # replaced below so these tests validate controller routing only.
        bot = NeuralChessBot.__new__(NeuralChessBot)
        bot._value_cache = {}
        bot.value_model = None
        bot.strategic_model = None
        return bot

    def test_low_human_levels_search_policy_ranked_legal_candidates(self):
        board = chess.Board()
        best_legal = next(iter(board.legal_moves))
        bot = self.make_bot()
        expected_scores = {move: float(index) for index, move in enumerate(board.legal_moves)}
        bot._policy_scores = lambda current_board: expected_scores

        expected_settings = {2: (1, 3), 3: (1, 5), 4: (2, 7)}
        for level, (depth, width) in expected_settings.items():
            with self.subTest(level=level):
                with patch(
                    "src.chess_core.bot.choose_search_move",
                    return_value=best_legal,
                ) as search:
                    result = bot._choose_move_locked(board, level)
                self.assertEqual(result, best_legal)
                self.assertEqual(search.call_args.kwargs["depth"], depth)
                self.assertEqual(search.call_args.kwargs["beam_width"], width)
                self.assertEqual(
                    search.call_args.kwargs["root_policy_scores"],
                    expected_scores,
                )
                self.assertNotIn("deadline", search.call_args.kwargs)
                self.assertNotIn("stop_event", search.call_args.kwargs)


    def test_timed_search_forwards_deadline_and_stop_event(self):
        board = chess.Board()
        best_legal = next(iter(board.legal_moves))
        bot = self.make_bot()
        bot._policy_scores = lambda current_board: {move: 1.0 for move in current_board.legal_moves}
        deadline = time.monotonic() + 2.0
        stop_event = threading.Event()

        with patch(
            "src.chess_core.bot.choose_search_move",
            return_value=best_legal,
        ) as search:
            result = bot._choose_move_locked(
                board, 2, deadline=deadline, stop_event=stop_event
            )

        self.assertEqual(result, best_legal)
        self.assertEqual(search.call_args.kwargs["deadline"], deadline)
        self.assertIs(search.call_args.kwargs["stop_event"], stop_event)

    def test_self_play_levels_all_use_search_with_level_specific_settings(self):
        board = chess.Board()
        best_legal = next(iter(board.legal_moves))
        bot = self.make_bot()
        expected_scores = {move: 1.0 for move in board.legal_moves}
        bot._policy_scores = lambda current_board: expected_scores

        for level, (depth, width) in SELF_PLAY_SEARCH_SETTINGS.items():
            with self.subTest(level=level):
                with patch(
                    "src.chess_core.bot.choose_search_move",
                    return_value=best_legal,
                ) as search:
                    result = bot._choose_move_locked(board, level, self_play=True)
                self.assertEqual(result, best_legal)
                self.assertEqual(search.call_args.kwargs["depth"], depth)
                self.assertEqual(search.call_args.kwargs["beam_width"], width)
                self.assertEqual(
                    search.call_args.kwargs["root_policy_scores"],
                    expected_scores,
                )
                self.assertIsNone(search.call_args.kwargs["value_evaluator"])


if __name__ == "__main__":
    unittest.main()
