"""Tests for constructing per-position legal move masks."""

import unittest

import chess
import numpy as np
import torch

from src.chess_core.encoding import encode_board, move_to_index
from src.training.train_policy import build_legal_move_mask


class LegalMoveMaskTests(unittest.TestCase):
    def test_start_position_mask_contains_exactly_twenty_moves(self):
        board = chess.Board()
        features = torch.from_numpy(encode_board(board).astype(np.float32)).unsqueeze(0)
        label = torch.tensor([move_to_index(chess.Move.from_uci("e2e4"))])
        mask = build_legal_move_mask(features, label, device=torch.device("cpu"))
        self.assertEqual(tuple(mask.shape), (1, 20480))
        self.assertEqual(int(mask.sum().item()), 20)
        self.assertTrue(bool(mask[0, label.item()].item()))

    def test_illegal_target_is_rejected(self):
        board = chess.Board()
        features = torch.from_numpy(encode_board(board).astype(np.float32)).unsqueeze(0)
        illegal_label = torch.tensor([move_to_index(chess.Move.from_uci("e2e5"))])
        with self.assertRaises(ValueError):
            build_legal_move_mask(features, illegal_label)

    def test_empty_batch_is_rejected(self):
        features = torch.empty((0, 18, 8, 8), dtype=torch.float32)
        with self.assertRaises(ValueError):
            build_legal_move_mask(features)


if __name__ == "__main__":
    unittest.main()
