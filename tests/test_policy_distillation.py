"""Unit tests for policy distillation, including legal-action masking."""

import unittest

import torch

from src.training.policy_distillation import policy_distillation_kl


class PolicyDistillationTests(unittest.TestCase):
    def test_identical_logits_have_zero_kl(self):
        logits = torch.randn(4, 128, dtype=torch.float32)
        loss = policy_distillation_kl(logits, logits.clone(), temperature=2.0)
        self.assertAlmostEqual(float(loss.item()), 0.0, places=6)

    def test_distillation_loss_is_non_negative(self):
        student = torch.randn(3, 64)
        teacher = torch.randn(3, 64)
        loss = policy_distillation_kl(student, teacher, temperature=2.0)
        self.assertGreaterEqual(float(loss.item()), -1e-7)

    def test_gradient_flows_to_student_only(self):
        student = torch.randn(2, 32, requires_grad=True)
        teacher = torch.randn(2, 32, requires_grad=True)
        loss = policy_distillation_kl(student, teacher, temperature=2.0)
        loss.backward()
        self.assertIsNotNone(student.grad)
        self.assertTrue(torch.isfinite(student.grad).all().item())
        self.assertIsNone(teacher.grad)

    def test_temperature_changes_softening_but_returns_finite_loss(self):
        student = torch.randn(2, 80)
        teacher = torch.randn(2, 80)
        for temperature in (0.5, 1.0, 2.0, 4.0):
            loss = policy_distillation_kl(student, teacher, temperature)
            self.assertTrue(torch.isfinite(loss).item())

    def test_invalid_shapes_and_temperature_are_rejected(self):
        with self.assertRaises(ValueError):
            policy_distillation_kl(torch.randn(2, 4), torch.randn(2, 5))
        with self.assertRaises(ValueError):
            policy_distillation_kl(torch.randn(2, 4), torch.randn(2, 4), 0.0)
        with self.assertRaises(ValueError):
            policy_distillation_kl(torch.randn(4), torch.randn(4))

    def test_legal_mask_ignores_illegal_class_logits(self):
        student = torch.tensor([[1.0, 0.0, -5.0, -6.0]])
        teacher = torch.tensor([[0.5, 0.5, 8.0, 9.0]])
        mask = torch.tensor([[True, True, False, False]])
        first = policy_distillation_kl(student, teacher, legal_mask=mask)

        student_changed = torch.tensor([[1.0, 0.0, 1000.0, -1000.0]])
        teacher_changed = torch.tensor([[0.5, 0.5, -1000.0, 1000.0]])
        second = policy_distillation_kl(
            student_changed, teacher_changed, legal_mask=mask
        )
        torch.testing.assert_close(first, second, atol=1e-7, rtol=1e-7)

    def test_legal_mask_identical_logits_have_zero_kl(self):
        logits = torch.randn(3, 16)
        mask = torch.rand(3, 16) > 0.5
        mask[:, 0] = True
        loss = policy_distillation_kl(logits, logits.clone(), legal_mask=mask)
        self.assertAlmostEqual(float(loss.item()), 0.0, places=6)

    def test_legal_mask_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            policy_distillation_kl(
                torch.randn(2, 8), torch.randn(2, 8), legal_mask=torch.ones(2, 7, dtype=torch.bool)
            )

    def test_legal_mask_rejects_non_boolean_dtype(self):
        with self.assertRaises(ValueError):
            policy_distillation_kl(
                torch.randn(2, 8), torch.randn(2, 8), legal_mask=torch.ones(2, 8)
            )

    def test_legal_mask_rejects_row_without_legal_moves(self):
        mask = torch.tensor([[True, False, False], [False, False, False]])
        with self.assertRaises(ValueError):
            policy_distillation_kl(torch.randn(2, 3), torch.randn(2, 3), legal_mask=mask)

    def test_single_legal_move_has_zero_kl(self):
        student = torch.randn(2, 5)
        teacher = torch.randn(2, 5)
        mask = torch.zeros(2, 5, dtype=torch.bool)
        mask[:, 2] = True
        loss = policy_distillation_kl(student, teacher, legal_mask=mask)
        self.assertAlmostEqual(float(loss.item()), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
