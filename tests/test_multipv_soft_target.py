"""Tests for score-derived MultiPV soft-target cross-entropy."""

import unittest

import torch

from src.training.policy_distillation import multipv_soft_target_loss


class MultiPVSoftTargetTests(unittest.TestCase):
    def test_soft_targets_use_only_legal_moves(self):
        logits = torch.tensor([[2.0, 1.0, 100.0, -2.0]], requires_grad=True)
        legal = torch.tensor([[True, True, False, True]])
        moves = torch.tensor([[0, 1, -1]])
        probs = torch.tensor([[0.75, 0.25, 0.0]])

        loss = multipv_soft_target_loss(logits, moves, probs, legal)
        expected_log_probs = torch.log_softmax(torch.tensor([[2.0, 1.0, -2.0]]), dim=1)
        expected = -(0.75 * expected_log_probs[0, 0] + 0.25 * expected_log_probs[0, 1])
        self.assertAlmostEqual(float(loss.item()), float(expected.item()), places=6)

        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        self.assertEqual(float(logits.grad[0, 2].item()), 0.0)

    def test_rejects_illegal_candidates(self):
        logits = torch.zeros((1, 4))
        legal = torch.tensor([[True, False, True, True]])
        moves = torch.tensor([[0, 1]])
        probs = torch.tensor([[0.5, 0.5]])
        with self.assertRaises(ValueError):
            multipv_soft_target_loss(logits, moves, probs, legal)

    def test_rejects_probabilities_that_do_not_sum_to_one(self):
        logits = torch.zeros((1, 4))
        legal = torch.ones((1, 4), dtype=torch.bool)
        moves = torch.tensor([[0, 1]])
        probs = torch.tensor([[0.4, 0.4]])
        with self.assertRaises(ValueError):
            multipv_soft_target_loss(logits, moves, probs, legal)

    def test_rejects_duplicate_candidates(self):
        logits = torch.zeros((1, 4))
        legal = torch.ones((1, 4), dtype=torch.bool)
        moves = torch.tensor([[0, 0]])
        probs = torch.tensor([[0.5, 0.5]])
        with self.assertRaises(ValueError):
            multipv_soft_target_loss(logits, moves, probs, legal)


if __name__ == "__main__":
    unittest.main()
