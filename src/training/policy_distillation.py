"""Numerically stable policy-logit distillation helpers."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def policy_distillation_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    legal_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return temperature-scaled KL(teacher || student).

    If ``legal_mask`` is supplied, the teacher and student distributions are
    normalized over legal moves only for each position. This is the preferred
    mode for chess because illegal action classes are never candidates at play.
    Without a mask, the helper retains full-output-space behavior for backwards
    compatibility with existing experiments and tests.
    """
    if student_logits.ndim != 2 or teacher_logits.ndim != 2:
        raise ValueError("Student and teacher logits must both be rank-2 tensors.")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("Student and teacher logits must have identical shapes.")
    if student_logits.shape[0] == 0 or student_logits.shape[1] == 0:
        raise ValueError("Logit tensors must have non-empty batch and class dimensions.")
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("Distillation temperature must be a finite positive number.")

    t = float(temperature)
    student_scaled = student_logits.float() / t
    teacher_scaled = teacher_logits.detach().float() / t

    if legal_mask is not None:
        if legal_mask.shape != student_logits.shape:
            raise ValueError("legal_mask must have the same shape as policy logits.")
        if legal_mask.dtype != torch.bool:
            raise ValueError("legal_mask must have boolean dtype.")
        legal_mask = legal_mask.to(device=student_logits.device)
        if not bool(legal_mask.any(dim=1).all().item()):
            raise ValueError("Every position must have at least one legal move.")
        # Use the most negative finite float rather than -inf. This keeps KL
        # numerically stable for entries whose teacher probability underflows to 0.
        fill_value = torch.finfo(torch.float32).min
        student_scaled = student_scaled.masked_fill(~legal_mask, fill_value)
        teacher_scaled = teacher_scaled.masked_fill(~legal_mask, fill_value)

    student_log_probs = F.log_softmax(student_scaled, dim=-1)
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_scaled, dim=-1)

    return F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="batchmean",
    ) * (t * t)


def multipv_soft_target_loss(
    policy_logits: torch.Tensor,
    candidate_move_indices: torch.Tensor,
    candidate_probabilities: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy against Stockfish's score-derived top-K move distribution.

    Candidate probabilities are relative preferences over the K returned
    MultiPV moves. The model's log-softmax is normalized over all legal moves,
    so legal actions omitted from MultiPV still receive zero target mass.
    """
    if policy_logits.ndim != 2:
        raise ValueError("policy_logits must be rank-2.")
    if candidate_move_indices.ndim != 2 or candidate_probabilities.ndim != 2:
        raise ValueError("Candidate moves and probabilities must be rank-2.")
    if candidate_move_indices.shape != candidate_probabilities.shape:
        raise ValueError("Candidate move and probability tensors must have identical shapes.")
    if candidate_move_indices.shape[0] != policy_logits.shape[0]:
        raise ValueError("Candidate target batch size must match policy logits.")
    if candidate_move_indices.shape[1] < 1:
        raise ValueError("At least one MultiPV candidate is required.")
    if legal_mask.shape != policy_logits.shape or legal_mask.dtype != torch.bool:
        raise ValueError("legal_mask must be boolean and have the same shape as policy_logits.")

    moves = candidate_move_indices.to(device=policy_logits.device, dtype=torch.long)
    probs = candidate_probabilities.to(device=policy_logits.device, dtype=torch.float32)
    mask = legal_mask.to(device=policy_logits.device)
    if not bool(mask.any(dim=1).all().item()):
        raise ValueError("Every position must contain at least one legal move.")

    if not bool(torch.isfinite(probs).all().item()) or bool((probs < 0).any().item()):
        raise ValueError("Candidate probabilities must be finite and non-negative.")
    valid = moves >= 0
    if bool((moves[~valid] != -1).any().item()):
        raise ValueError("Padded candidate move indices must use -1.")
    if bool((probs[~valid] != 0).any().item()):
        raise ValueError("Padded candidate entries must have zero probability.")
    if bool((moves[valid] >= policy_logits.shape[1]).any().item()):
        raise ValueError("Candidate move index exceeds policy output dimension.")
    if not bool(valid.any(dim=1).all().item()):
        raise ValueError("Every position must contain at least one candidate move.")

    row_sums = probs.sum(dim=1)
    if not bool(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4, rtol=0.0)):
        raise ValueError("Candidate probabilities must sum to one for each position.")

    safe_moves = moves.clamp_min(0)
    legal_candidates = torch.gather(mask, dim=1, index=safe_moves)
    if not bool(legal_candidates[valid].all().item()):
        raise ValueError("A MultiPV candidate move is illegal in its reconstructed position.")

    # Reject repeated candidate moves within a row; repeated probability mass
    # would otherwise silently distort the intended target distribution.
    for row in range(moves.shape[0]):
        row_moves = moves[row][valid[row]]
        if row_moves.numel() != torch.unique(row_moves).numel():
            raise ValueError(f"Duplicate MultiPV candidates in batch row {row}.")

    masked_logits = policy_logits.float().masked_fill(
        ~mask, torch.finfo(torch.float32).min
    )
    log_probabilities = F.log_softmax(masked_logits, dim=1)
    candidate_log_probabilities = torch.gather(
        log_probabilities, dim=1, index=safe_moves
    )
    per_position_loss = -(probs * candidate_log_probabilities).sum(dim=1)
    return per_position_loss.mean()
