"""Phase 1 acceptance tests for standard chess rules and board encoding."""

from __future__ import annotations

import io
import unittest

import chess
import chess.pgn
import numpy as np

from src.chess_core.encoding import (
    INPUT_PLANES,
    NUM_MOVE_CLASSES,
    encode_board,
    move_to_index,
)
from src.chess_core.evaluation import evaluate_position
from src.chess_core.search import choose_search_move


class PieceMovementTests(unittest.TestCase):
    def test_initial_position_has_twenty_legal_moves(self):
        board = chess.Board()
        self.assertEqual(board.legal_moves.count(), 20)

    def test_pawn_single_double_and_directional_rules(self):
        board = chess.Board()
        self.assertIn(chess.Move.from_uci("e2e3"), board.legal_moves)
        self.assertIn(chess.Move.from_uci("e2e4"), board.legal_moves)
        self.assertNotIn(chess.Move.from_uci("e2e5"), board.legal_moves)
        self.assertNotIn(chess.Move.from_uci("e2e1"), board.legal_moves)

    def test_pawn_captures_diagonally_but_not_forward_or_sideways(self):
        board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
        self.assertIn(chess.Move.from_uci("e4d5"), board.legal_moves)
        self.assertIn(chess.Move.from_uci("e4e5"), board.legal_moves)
        self.assertNotIn(chess.Move.from_uci("e4f5"), board.legal_moves)
        self.assertNotIn(chess.Move.from_uci("e4d4"), board.legal_moves)

    def test_knight_can_jump_but_cannot_land_on_own_piece(self):
        board = chess.Board()
        self.assertIn(chess.Move.from_uci("g1f3"), board.legal_moves)
        self.assertIn(chess.Move.from_uci("g1h3"), board.legal_moves)
        self.assertNotIn(chess.Move.from_uci("g1e2"), board.legal_moves)

    def test_sliding_pieces_are_blocked_in_starting_position(self):
        board = chess.Board()
        self.assertFalse(
            any(move.from_square == chess.F1 for move in board.legal_moves)
        )
        self.assertFalse(
            any(move.from_square == chess.A1 for move in board.legal_moves)
        )
        self.assertFalse(
            any(move.from_square == chess.D1 for move in board.legal_moves)
        )

    def test_rook_moves_along_ranks_and_files_only(self):
        board = chess.Board("4k3/8/8/8/3R4/8/8/4K3 w - - 0 1")
        self.assertIn(chess.Move.from_uci("d4d8"), board.legal_moves)
        self.assertIn(chess.Move.from_uci("d4h4"), board.legal_moves)
        self.assertNotIn(chess.Move.from_uci("d4h8"), board.legal_moves)

    def test_bishop_moves_diagonally_only(self):
        board = chess.Board("4k3/8/8/8/3B4/8/8/4K3 w - - 0 1")
        self.assertIn(chess.Move.from_uci("d4h8"), board.legal_moves)
        self.assertNotIn(chess.Move.from_uci("d4d8"), board.legal_moves)
        self.assertNotIn(chess.Move.from_uci("d4h4"), board.legal_moves)

    def test_queen_combines_rook_and_bishop_movement(self):
        board = chess.Board("4k3/8/8/8/3Q4/8/8/4K3 w - - 0 1")
        self.assertIn(chess.Move.from_uci("d4d8"), board.legal_moves)
        self.assertIn(chess.Move.from_uci("d4h4"), board.legal_moves)
        self.assertIn(chess.Move.from_uci("d4h8"), board.legal_moves)

    def test_sliding_piece_cannot_jump_over_blocker(self):
        board = chess.Board("4k3/8/8/4P3/3Q4/8/8/4K3 w - - 0 1")
        self.assertNotIn(chess.Move.from_uci("d4f6"), board.legal_moves)
        self.assertNotIn(chess.Move.from_uci("d4e5"), board.legal_moves)

    def test_pinned_piece_cannot_expose_its_king(self):
        board = chess.Board(
            "4r2k/8/8/8/8/8/4R3/4K3 w - - 0 1"
        )
        self.assertNotIn(chess.Move.from_uci("e2d2"), board.legal_moves)
        self.assertIn(chess.Move.from_uci("e2e3"), board.legal_moves)

    def test_king_cannot_move_into_check(self):
        board = chess.Board(
            "4r2k/8/8/8/8/8/8/4K3 w - - 0 1"
        )
        self.assertTrue(board.is_check())
        self.assertNotIn(chess.Move.from_uci("e1e2"), board.legal_moves)

    def test_every_generated_move_is_legal(self):
        board = chess.Board()
        for move in list(board.legal_moves):
            self.assertTrue(board.is_legal(move))


class CastlingTests(unittest.TestCase):
    def test_both_castling_sides_are_legal_when_clear(self):
        board = chess.Board(
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        )
        self.assertIn(chess.Move.from_uci("e1g1"), board.legal_moves)
        self.assertIn(chess.Move.from_uci("e1c1"), board.legal_moves)

    def test_castling_is_illegal_through_attacked_square(self):
        board = chess.Board(
            "4kr2/8/8/8/8/8/8/4K2R w K - 0 1"
        )
        self.assertNotIn(chess.Move.from_uci("e1g1"), board.legal_moves)

    def test_castling_is_illegal_when_destination_square_is_attacked(self):
        board = chess.Board(
            "4k1r1/8/8/8/8/8/8/4K2R w K - 0 1"
        )
        self.assertNotIn(chess.Move.from_uci("e1g1"), board.legal_moves)

    def test_castling_is_illegal_while_king_is_in_check(self):
        board = chess.Board(
            "k3r3/8/8/8/8/8/8/4K2R w K - 0 1"
        )
        self.assertTrue(board.is_check())
        self.assertNotIn(chess.Move.from_uci("e1g1"), board.legal_moves)

    def test_castling_requires_the_rook_and_clear_path(self):
        missing_rook = chess.Board(
            "4k3/8/8/8/8/8/8/4K3 w K - 0 1"
        )
        self.assertNotIn(
            chess.Move.from_uci("e1g1"), missing_rook.legal_moves
        )

        blocked = chess.Board()
        self.assertNotIn(chess.Move.from_uci("e1g1"), blocked.legal_moves)

    def test_king_move_removes_both_castling_rights(self):
        board = chess.Board(
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        )
        board.push_uci("e1f1")
        self.assertFalse(board.has_kingside_castling_rights(chess.WHITE))
        self.assertFalse(board.has_queenside_castling_rights(chess.WHITE))

    def test_rook_move_removes_corresponding_castling_right(self):
        board = chess.Board(
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        )
        board.push_uci("h1h2")
        self.assertFalse(board.has_kingside_castling_rights(chess.WHITE))
        self.assertTrue(board.has_queenside_castling_rights(chess.WHITE))

    def test_capturing_rook_on_home_square_removes_its_castling_right(self):
        board = chess.Board(
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        )
        board.push_uci("h1h8")
        self.assertFalse(board.has_kingside_castling_rights(chess.BLACK))
        self.assertTrue(board.has_queenside_castling_rights(chess.BLACK))

    def test_black_can_castle_both_sides_when_clear(self):
        board = chess.Board(
            "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1"
        )
        self.assertIn(chess.Move.from_uci("e8g8"), board.legal_moves)
        self.assertIn(chess.Move.from_uci("e8c8"), board.legal_moves)


class PromotionTests(unittest.TestCase):
    def test_all_four_promotion_choices_are_legal(self):
        board = chess.Board(
            "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
        )
        for suffix in ("q", "r", "b", "n"):
            move = chess.Move.from_uci(f"a7a8{suffix}")
            self.assertIn(move, board.legal_moves)
            self.assertLess(move_to_index(move), NUM_MOVE_CLASSES)

    def test_promotion_move_places_selected_piece(self):
        board = chess.Board(
            "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
        )
        board.push_uci("a7a8n")
        self.assertEqual(
            board.piece_at(chess.A8),
            chess.Piece(chess.KNIGHT, chess.WHITE),
        )


class EnPassantTests(unittest.TestCase):
    def test_en_passant_is_legal_immediately_after_double_pawn_push(self):
        board = chess.Board()
        for san in ("e4", "a6", "e5", "d5"):
            board.push_san(san)

        move = chess.Move.from_uci("e5d6")
        self.assertTrue(board.has_legal_en_passant())
        self.assertIn(move, board.legal_moves)
        self.assertTrue(board.is_en_passant(move))

        board.push(move)
        self.assertIsNone(board.piece_at(chess.D5))
        self.assertEqual(
            board.piece_at(chess.D6),
            chess.Piece(chess.PAWN, chess.WHITE),
        )

    def test_en_passant_right_expires_after_one_reply(self):
        board = chess.Board()
        for san in ("e4", "a6", "e5", "d5", "Nf3"):
            board.push_san(san)

        self.assertIsNone(board.ep_square)
        self.assertNotIn(
            chess.Move.from_uci("e5d6"), board.legal_moves
        )

    def test_en_passant_cannot_expose_own_king_to_check(self):
        board = chess.Board(
            "4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1"
        )
        ep_move = chess.Move.from_uci("e5d6")
        self.assertTrue(board.is_pseudo_legal(ep_move))
        self.assertNotIn(ep_move, board.legal_moves)


class CheckAndGameEndTests(unittest.TestCase):
    def test_fools_mate_is_checkmate(self):
        board = chess.Board()
        for san in ("f3", "e5", "g4", "Qh4#"):
            board.push_san(san)
        self.assertTrue(board.is_check())
        self.assertTrue(board.is_checkmate())
        self.assertTrue(board.is_game_over())
        self.assertEqual(board.result(), "0-1")

    def test_stalemate_is_automatic_draw(self):
        board = chess.Board(
            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
        )
        self.assertFalse(board.is_check())
        self.assertTrue(board.is_stalemate())
        self.assertEqual(board.result(), "1/2-1/2")

    def test_insufficient_material_is_automatic_draw(self):
        positions = (
            "7k/8/8/8/8/8/8/K7 w - - 0 1",
            "7k/8/8/8/8/8/8/KB6 w - - 0 1",
            "7k/8/8/8/8/8/8/KN6 w - - 0 1",
        )
        for fen in positions:
            with self.subTest(fen=fen):
                board = chess.Board(fen)
                self.assertTrue(board.is_insufficient_material())
                self.assertTrue(board.is_game_over())

    def test_fifty_move_rule_is_claimable_not_automatic(self):
        board = chess.Board(
            "7k/8/8/8/8/8/6p1/K5R1 w - - 100 51"
        )
        self.assertTrue(board.is_fifty_moves())
        self.assertTrue(board.can_claim_fifty_moves())
        self.assertFalse(board.is_game_over(claim_draw=False))
        self.assertTrue(board.is_game_over(claim_draw=True))

    def test_seventyfive_move_rule_is_automatic(self):
        board = chess.Board(
            "7k/8/8/8/8/8/6p1/K5R1 w - - 150 76"
        )
        self.assertTrue(board.is_seventyfive_moves())
        self.assertTrue(board.is_game_over(claim_draw=False))

    def test_checkmate_takes_precedence_over_seventyfive_move_rule(self):
        board = chess.Board(
            "7k/6Q1/6K1/8/8/8/8/8 b - - 150 76"
        )
        self.assertTrue(board.is_checkmate())
        outcome = board.outcome(claim_draw=False)
        self.assertEqual(outcome.termination, chess.Termination.CHECKMATE)

    def test_threefold_repetition_is_claimable(self):
        board = chess.Board()
        cycle = ("Nf3", "Nf6", "Ng1", "Ng8")
        for _ in range(2):
            for san in cycle:
                board.push_san(san)

        self.assertTrue(board.is_repetition(3))
        self.assertTrue(board.can_claim_threefold_repetition())
        self.assertFalse(board.is_game_over(claim_draw=False))
        self.assertTrue(board.is_game_over(claim_draw=True))

    def test_fivefold_repetition_is_automatic(self):
        board = chess.Board()
        cycle = ("Nf3", "Nf6", "Ng1", "Ng8")
        for _ in range(4):
            for san in cycle:
                board.push_san(san)

        self.assertTrue(board.is_fivefold_repetition())
        self.assertTrue(board.is_game_over(claim_draw=False))

    def test_fen_does_not_preserve_repetition_history(self):
        board = chess.Board()
        for san in ("Nf3", "Nf6", "Ng1", "Ng8") * 2:
            board.push_san(san)

        fen_only = chess.Board(board.fen())
        history_copy = board.copy(stack=True)

        self.assertTrue(board.is_repetition(3))
        self.assertFalse(fen_only.is_repetition(3))
        self.assertTrue(history_copy.is_repetition(3))


class SearchRulesTests(unittest.TestCase):
    def test_search_returns_no_move_after_automatic_draw(self):
        board = chess.Board("7k/8/8/8/8/8/8/K7 w - - 0 1")
        self.assertTrue(board.is_insufficient_material())
        self.assertGreater(board.legal_moves.count(), 0)
        self.assertIsNone(choose_search_move(board))

    def test_search_does_not_mutate_game_history(self):
        board = chess.Board()
        original_fen = board.fen()
        original_stack = list(board.move_stack)

        move = choose_search_move(board, depth=1, beam_width=3)

        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(board.fen(), original_fen)
        self.assertEqual(board.move_stack, original_stack)

    def test_claimable_threefold_position_is_not_automatically_over(self):
        board = chess.Board()
        cycle = ("Nf3", "Nf6", "Ng1", "Ng8")
        for _ in range(2):
            for san in cycle:
                board.push_san(san)

        self.assertTrue(board.can_claim_threefold_repetition())
        self.assertFalse(board.is_game_over(claim_draw=False))
        move = choose_search_move(board, depth=1, beam_width=3)
        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)


class PgnAndEncodingTests(unittest.TestCase):
    def test_pgn_round_trip_preserves_mainline(self):
        board = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6", "Bb5"):
            board.push_san(san)

        game = chess.pgn.Game.from_board(board)
        exporter = chess.pgn.StringExporter(
            headers=True,
            variations=False,
            comments=False,
        )
        pgn_text = game.accept(exporter)
        restored = chess.pgn.read_game(io.StringIO(pgn_text))

        replay = restored.board()
        for move in restored.mainline_moves():
            self.assertIn(move, replay.legal_moves)
            replay.push(move)

        self.assertEqual(replay.fen(), board.fen())

    def test_starting_position_encoding_shape_and_piece_count(self):
        board = chess.Board()
        encoded = encode_board(board)
        self.assertEqual(encoded.shape, (INPUT_PLANES, 8, 8))
        self.assertEqual(encoded.dtype, np.float32)
        self.assertEqual(int(encoded[:12].sum()), 32)
        self.assertTrue(np.all(encoded[12] == 1.0))

    def test_castling_rights_are_encoded_for_each_side(self):
        board = chess.Board(
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
        )
        encoded = encode_board(board)
        self.assertTrue(np.all(encoded[13] == 1.0))
        self.assertTrue(np.all(encoded[14] == 1.0))
        self.assertTrue(np.all(encoded[15] == 1.0))
        self.assertTrue(np.all(encoded[16] == 1.0))

    def test_en_passant_square_is_encoded(self):
        board = chess.Board()
        for san in ("e4", "a6", "e5", "d5"):
            board.push_san(san)
        encoded = encode_board(board)
        self.assertEqual(
            encoded[17, chess.square_rank(board.ep_square),
                   chess.square_file(board.ep_square)],
            1.0,
        )

    def test_move_indices_are_in_range_for_all_legal_moves(self):
        board = chess.Board()
        for move in board.legal_moves:
            index = move_to_index(move)
            self.assertGreaterEqual(index, 0)
            self.assertLess(index, NUM_MOVE_CLASSES)

    def test_initial_evaluation_is_near_balanced(self):
        self.assertAlmostEqual(
            evaluate_position(chess.Board()),
            0.0,
            delta=1.0,
        )


if __name__ == "__main__":
    unittest.main()
