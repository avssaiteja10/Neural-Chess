"""Tests for color-symmetric evaluation, quiescence, policy prior, and tactics."""

import unittest

import chess

from src.chess_core.evaluation import evaluate_position
from src.chess_core.search import choose_search_move


class EngineStrengthAndSymmetryTests(unittest.TestCase):
    def test_evaluation_is_strictly_color_symmetric(self):
        fens = [
            chess.STARTING_FEN,
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
            "r2q1rk1/pp2bppp/2n1pn2/3p4/3P1B2/2NBPN2/PPQ2PPP/R4RK1 w - - 2 10",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1",
        ]
        for fen in fens:
            board = chess.Board(fen)
            mirrored = board.mirror()
            self.assertAlmostEqual(
                evaluate_position(board),
                -evaluate_position(mirrored),
                places=6,
                msg=f"Asymmetric eval for {fen}",
            )

    def test_quiescence_avoids_poisoned_queen_capture(self):
        # Black to move: Queen on d7 can take a "free" pawn on d4, but white Knight on f3
        # recaptures immediately (1... Qxd4 2. Nxd4). Quiescence at depth=1 must refuse it.
        board = chess.Board("4k3/3q4/8/8/3P4/5N2/8/4K3 b - - 0 1")
        move = choose_search_move(board, depth=1, beam_width=10)
        self.assertIsNotNone(move)
        self.assertNotEqual(move.uci(), "d7d4")

    def test_tactical_mate_overrides_policy_prior(self):
        # White has Qh5-f7# mate-in-1; even if policy strongly prefers a3, search must mate.
        board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
        fake_policy = {m: 0.0 for m in board.legal_moves}
        fake_policy[chess.Move.from_uci("a2a3")] = 10.0
        fake_policy[chess.Move.from_uci("h5f7")] = -5.0
        move = choose_search_move(board, depth=2, beam_width=12, root_policy_scores=fake_policy)
        self.assertEqual(move, chess.Move.from_uci("h5f7"))

    def test_policy_prior_guides_quiet_opening_over_flank_pawn(self):
        board = chess.Board()
        fake_policy = {m: -6.0 for m in board.legal_moves}
        fake_policy[chess.Move.from_uci("e2e4")] = 2.0
        fake_policy[chess.Move.from_uci("d2d4")] = 1.5
        move = choose_search_move(board, depth=2, beam_width=8, root_policy_scores=fake_policy)
        self.assertIn(move, (chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4")))

    def test_winning_side_avoids_twofold_repetition(self):
        # White is up a queen and has already reached the position once;
        # avoid repeating Rc1-c2-c1 when winning alternatives exist.
        board = chess.Board("6k1/8/8/8/8/8/5Q2/R5K1 w - - 0 1")
        for uci in ("a1a2", "g8h8", "a2a1", "h8g8"):
            board.push_uci(uci)
        move = choose_search_move(board, depth=2, beam_width=8)
        self.assertIsNotNone(move)
        board.push(move)
        self.assertFalse(board.is_repetition(2))


if __name__ == "__main__":
    unittest.main()
