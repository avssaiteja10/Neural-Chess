"""Train or fine-tune the chess policy network from labelled move examples.

Run from the project root:
    python -m src.training.train_policy --data-dir data/processed_phase2

The same trainer accepts historical PGN labels or Stockfish best-move labels.
Validation reports legal top-k accuracy and can normalize cross-entropy over legal moves.
When initialized from a checkpoint, the initial model is evaluated first and
retained as the best checkpoint unless fine-tuning demonstrably improves it.
"""

from __future__ import annotations

import argparse
import copy
from bisect import bisect_right
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from src.chess_core.encoding import (
    ENCODING_VERSION,
    INPUT_PLANES,
    NUM_MOVE_CLASSES,
    decode_board,
    move_to_index,
)
from src.device import resolve_device, print_device_report
from src.model.network import ChessPolicyNet
from src.training.eta import batch_eta_text, format_duration, format_progress_eta
from src.training.policy_distillation import (
    multipv_soft_target_loss,
    policy_distillation_kl,
)


class ShardedChessDataset(Dataset):
    """Memory-map X/y shards and optional aligned MultiPV M/P targets."""

    MAX_LEGAL_MOVES = 256

    def __init__(self, split_dir: str | Path, *, include_legal_moves: bool = False):
        self.split_dir = Path(split_dir)
        self.include_legal_moves = bool(include_legal_moves)
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"Dataset split directory not found: {self.split_dir}")

        x_paths = sorted(self.split_dir.glob("X_*.npy"))
        y_paths = sorted(self.split_dir.glob("y_*.npy"))
        m_paths = sorted(self.split_dir.glob("M_*.npy"))
        p_paths = sorted(self.split_dir.glob("P_*.npy"))
        x_tags = {p.stem.split("_", 1)[1] for p in x_paths}
        y_tags = {p.stem.split("_", 1)[1] for p in y_paths}
        m_tags = {p.stem.split("_", 1)[1] for p in m_paths}
        p_tags = {p.stem.split("_", 1)[1] for p in p_paths}
        if x_tags != y_tags:
            raise ValueError(
                f"X/y shard mismatch in {self.split_dir}: "
                f"missing labels={sorted(x_tags - y_tags)}, "
                f"orphan labels={sorted(y_tags - x_tags)}"
            )
        if bool(m_paths) != bool(p_paths) or (m_paths and m_tags != p_tags):
            raise ValueError(
                f"MultiPV M/P shard mismatch in {self.split_dir}: "
                f"M tags={sorted(m_tags)}, P tags={sorted(p_tags)}"
            )
        if m_paths and m_tags != x_tags:
            raise ValueError(
                f"MultiPV/X shard mismatch in {self.split_dir}: "
                f"X tags={sorted(x_tags)}, M tags={sorted(m_tags)}"
            )
        self.has_multi_pv_targets = bool(m_paths)
        self.candidate_count = 0
        self.m_shards: list[np.ndarray] = []
        self.p_shards: list[np.ndarray] = []
        if not x_paths:
            raise FileNotFoundError(
                f"No X_*.npy shards in {self.split_dir}. Run prepare_dataset.py first."
            )

        self.x_paths: list[Path] = []
        self.y_paths: list[Path] = []
        self.m_paths: list[Path] = []
        self.p_paths: list[Path] = []
        self.x_shards: list[np.ndarray] = []
        self.y_shards: list[np.ndarray] = []
        self.cumulative_ends: list[int] = []
        count = 0

        for x_path in x_paths:
            tag = x_path.stem.split("_", maxsplit=1)[1]
            y_path = self.split_dir / f"y_{tag}.npy"
            if not y_path.is_file():
                raise FileNotFoundError(f"Missing move-label shard: {y_path}")

            x = np.load(x_path, mmap_mode="r", allow_pickle=False)
            y = np.load(y_path, mmap_mode="r", allow_pickle=False)
            m = p = None
            m_path = self.split_dir / f"M_{tag}.npy"
            p_path = self.split_dir / f"P_{tag}.npy"
            if self.has_multi_pv_targets:
                m = np.load(m_path, mmap_mode="r", allow_pickle=False)
                p = np.load(p_path, mmap_mode="r", allow_pickle=False)

            if x.ndim != 4 or tuple(x.shape[1:]) != (INPUT_PLANES, 8, 8):
                raise ValueError(
                    f"Unexpected input shape {x.shape} in {x_path}; expected (N, {INPUT_PLANES}, 8, 8)."
                )
            if y.ndim != 1 or len(x) != len(y):
                raise ValueError(
                    f"Mismatched or invalid rows in {x_path.name} and {y_path.name}."
                )
            if len(y) and (int(y.min()) < 0 or int(y.max()) >= NUM_MOVE_CLASSES):
                raise ValueError(f"Move label outside [0, {NUM_MOVE_CLASSES - 1}] in {y_path}")

            if self.has_multi_pv_targets:
                assert m is not None and p is not None
                if (
                    m.ndim != 2 or p.ndim != 2 or
                    m.shape != p.shape or len(m) != len(y) or m.shape[1] < 1
                ):
                    raise ValueError(
                        f"Invalid MultiPV target shapes in shard {tag}: "
                        f"M={m.shape}, P={p.shape}, labels={y.shape}"
                    )
                if self.candidate_count == 0:
                    self.candidate_count = int(m.shape[1])
                elif int(m.shape[1]) != self.candidate_count:
                    raise ValueError("MultiPV candidate width differs across shards.")
                if not np.isfinite(p).all() or (p < 0).any():
                    raise ValueError(f"Invalid MultiPV probabilities in {self.split_dir}/P_{tag}.npy")
                valid = m >= 0
                if np.any(m[~valid] != -1) or np.any(p[~valid] != 0):
                    raise ValueError(f"MultiPV padding must use move=-1 and probability=0 in shard {tag}.")
                if np.any(m[valid] >= NUM_MOVE_CLASSES):
                    raise ValueError(f"MultiPV move index outside class range in shard {tag}.")
                if len(m) and not np.array_equal(m[:, 0], y.astype(np.int64)):
                    raise ValueError(f"First MultiPV candidate must equal hard y label in shard {tag}.")
                for row_index, row in enumerate(m):
                    row_moves = row[row >= 0]
                    if len(row_moves) != len(np.unique(row_moves)):
                        raise ValueError(
                            f"Duplicate MultiPV candidate move in shard {tag}, row {row_index}."
                        )
                if len(p) and not np.allclose(p.sum(axis=1), 1.0, atol=1e-4, rtol=0.0):
                    raise ValueError(f"MultiPV probabilities must sum to one in shard {tag}.")

            self.x_paths.append(x_path)
            self.y_paths.append(y_path)
            self.x_shards.append(x)
            self.y_shards.append(y)
            if self.has_multi_pv_targets:
                assert m is not None and p is not None
                self.m_paths.append(m_path)
                self.p_paths.append(p_path)
                self.m_shards.append(m)
                self.p_shards.append(p)
            count += len(x)
            self.cumulative_ends.append(count)

        self.total = count
        if self.total == 0:
            raise ValueError(f"Dataset split is empty: {self.split_dir}")

    def __len__(self) -> int:
        return self.total

    def __getstate__(self) -> dict[str, Any]:
        # Avoid pickling open numpy memmaps across Windows spawn workers.
        state = self.__dict__.copy()
        state["x_shards"] = []
        state["y_shards"] = []
        state["m_shards"] = []
        state["p_shards"] = []
        return state

    def _ensure_shards_open(self) -> None:
        if self.x_shards:
            return
        self.x_shards = [
            np.load(path, mmap_mode="r", allow_pickle=False) for path in self.x_paths
        ]
        self.y_shards = [
            np.load(path, mmap_mode="r", allow_pickle=False) for path in self.y_paths
        ]
        if self.has_multi_pv_targets:
            self.m_shards = [
                np.load(path, mmap_mode="r", allow_pickle=False) for path in self.m_paths
            ]
            self.p_shards = [
                np.load(path, mmap_mode="r", allow_pickle=False) for path in self.p_paths
            ]

    def close(self) -> None:
        """Release memory-mapped shard files (important on Windows)."""
        for shard_group in (self.x_shards, self.y_shards, self.m_shards, self.p_shards):
            for array in shard_group:
                mmap = getattr(array, "_mmap", None)
                if mmap is not None and not mmap.closed:
                    mmap.close()
            shard_group.clear()

    def __getitem__(self, index: int):
        if index < 0:
            index += self.total
        if not 0 <= index < self.total:
            raise IndexError(index)

        self._ensure_shards_open()
        shard_index = bisect_right(self.cumulative_ends, index)
        start = 0 if shard_index == 0 else self.cumulative_ends[shard_index - 1]
        local_index = index - start

        features = np.array(
            self.x_shards[shard_index][local_index],
            dtype=np.float32,
            copy=True,
        )
        label = int(self.y_shards[shard_index][local_index])
        if self.has_multi_pv_targets:
            candidate_moves = np.array(
                self.m_shards[shard_index][local_index], dtype=np.int64, copy=True
            )
            candidate_probs = np.array(
                self.p_shards[shard_index][local_index], dtype=np.float32, copy=True
            )
        else:
            candidate_moves = np.empty((0,), dtype=np.int64)
            candidate_probs = np.empty((0,), dtype=np.float32)

        if self.include_legal_moves:
            board = decode_board(features)
            legal_list = [move_to_index(move) for move in board.legal_moves]
            if not legal_list or label not in legal_list:
                raise ValueError(
                    f"Training label {label} is not legal in reconstructed position."
                )
            padded = np.full((self.MAX_LEGAL_MOVES,), -1, dtype=np.int32)
            padded[:len(legal_list)] = legal_list
            return (
                torch.from_numpy(features),
                torch.tensor(label, dtype=torch.long),
                torch.from_numpy(candidate_moves),
                torch.from_numpy(candidate_probs),
                torch.from_numpy(padded),
            )

        return (
            torch.from_numpy(features),
            torch.tensor(label, dtype=torch.long),
            torch.from_numpy(candidate_moves),
            torch.from_numpy(candidate_probs),
        )


def legal_mask_from_indices(
    legal_indices: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Build a (batch, NUM_MOVE_CLASSES) bool mask on ``device`` from padded indices."""
    idx = legal_indices.to(device=device, dtype=torch.long, non_blocking=True)
    valid = idx >= 0
    mask = torch.zeros((idx.size(0), NUM_MOVE_CLASSES), dtype=torch.bool, device=device)
    safe_idx = idx.clamp(min=0)
    mask.scatter_(1, safe_idx, valid)
    return mask


def build_legal_move_mask(
    cpu_features: torch.Tensor,
    labels: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a (batch, NUM_MOVE_CLASSES) boolean mask of legal move classes.

    Positions are decoded on CPU using python-chess. If labels are supplied,
    every target is checked against the reconstructed position's legal moves.
    The returned mask is moved to ``device`` when requested.
    """
    if cpu_features.ndim != 4 or tuple(cpu_features.shape[1:]) != (INPUT_PLANES, 8, 8):
        raise ValueError("Unexpected feature batch shape for legal-move masking.")
    if len(cpu_features) == 0:
        raise ValueError("Cannot build a legal-move mask for an empty batch.")
    if labels is not None and (labels.ndim != 1 or len(labels) != len(cpu_features)):
        raise ValueError("Labels must be a rank-1 tensor matching the feature batch.")

    feature_array = cpu_features.detach().cpu().numpy()
    labels_cpu = labels.detach().cpu().tolist() if labels is not None else None
    mask = torch.zeros((len(feature_array), NUM_MOVE_CLASSES), dtype=torch.bool)

    for row_index, feature in enumerate(feature_array):
        board = decode_board(feature)
        legal_indices = [move_to_index(move) for move in board.legal_moves]
        if not legal_indices:
            raise ValueError(f"Position {row_index} has no legal moves.")

        mask[row_index, torch.tensor(legal_indices, dtype=torch.long)] = True

        if labels_cpu is not None:
            target = int(labels_cpu[row_index])
            if target < 0 or target >= NUM_MOVE_CLASSES or target not in legal_indices:
                raise ValueError(
                    f"Training label {target} is not legal in reconstructed position {row_index}."
                )

    if device is not None:
        mask = mask.to(device=device, non_blocking=True)
    return mask


def legal_policy_accuracy(
    logits: torch.Tensor,
    cpu_features: torch.Tensor,
    labels: torch.Tensor,
    top_k: int = 5,
    legal_mask: torch.Tensor | None = None,
) -> tuple[int, int, int]:
    """Count top-1/top-k hits among legal moves only.

    A precomputed legal mask can be passed to avoid decoding each board twice.
    Returns (top1_correct, topk_correct, examples).
    """
    if logits.ndim != 2 or logits.shape[1] != NUM_MOVE_CLASSES:
        raise ValueError("Unexpected policy-logit shape.")
    if cpu_features.ndim != 4 or cpu_features.shape[1:] != (INPUT_PLANES, 8, 8):
        raise ValueError("Unexpected feature batch shape.")
    if len(logits) != len(cpu_features) or len(logits) != len(labels):
        raise ValueError("Logits, features and labels must have matching batch sizes.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    if legal_mask is None:
        legal_mask = build_legal_move_mask(cpu_features, labels, logits.device)
    else:
        if legal_mask.shape != logits.shape or legal_mask.dtype != torch.bool:
            raise ValueError("legal_mask must be boolean and have the same shape as logits.")
        legal_mask = legal_mask.to(device=logits.device)

    labels_device = labels.detach().to(device=logits.device, dtype=torch.long)
    if not bool(legal_mask.any(dim=1).all().item()):
        raise ValueError("A position has no legal moves in legal_mask.")
    out_of_range = (labels_device < 0) | (labels_device >= NUM_MOVE_CLASSES)
    if bool(out_of_range.any().item()):
        raise ValueError(
            "Training label is outside the move-class range in validation position."
        )
    row_indices = torch.arange(len(labels_device), device=logits.device)
    if not bool(legal_mask[row_indices, labels_device].all().item()):
        raise ValueError(
            "Training label is not legal in reconstructed validation position."
        )

    masked_logits = logits.float().masked_fill(~legal_mask, float("-inf"))
    k = min(top_k, NUM_MOVE_CLASSES)
    topk_indices = torch.topk(masked_logits, k=k, dim=1).indices
    top1_correct = int((topk_indices[:, 0] == labels_device).sum().item())
    # Positions with fewer than k legal moves pad with -inf entries; those
    # padded indices are illegal and can never equal a (legal) target.
    topk_correct = int(
        (topk_indices == labels_device.unsqueeze(1)).any(dim=1).sum().item()
    )
    return top1_correct, topk_correct, len(labels_device)

def _autocast(device: torch.device, enabled: bool):
    if enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    legal_move_loss: bool = False,
) -> tuple[float, float, float]:
    """Return selected validation CE and legal top-1/top-5 accuracy.

    When ``legal_move_loss`` is true, cross-entropy is normalized over legal
    actions only. This matches the action space used by chess move selection.
    """
    model.eval()
    loss_sum = 0.0
    total_examples = 0
    top1_correct = 0
    top5_correct = 0

    with torch.inference_mode():
        for batch in loader:
            if len(batch) == 5:
                cpu_features, cpu_labels, _, _, cpu_legal_indices = batch
                legal_mask = legal_mask_from_indices(cpu_legal_indices, device)
            else:
                cpu_features, cpu_labels, _, _ = batch
                legal_mask = build_legal_move_mask(cpu_features, cpu_labels, device)
            features = cpu_features.to(device, non_blocking=True)
            labels = cpu_labels.to(device, non_blocking=True)

            with _autocast(device, use_amp):
                logits = model(features)
                if legal_move_loss:
                    loss_logits = logits.float().masked_fill(
                        ~legal_mask, torch.finfo(torch.float32).min
                    )
                else:
                    loss_logits = logits
                loss = criterion(loss_logits, labels)

            batch_size = labels.size(0)
            loss_sum += float(loss.item()) * batch_size
            total_examples += batch_size

            correct1, correct5, count = legal_policy_accuracy(
                logits.float(), cpu_features, cpu_labels, top_k=5, legal_mask=legal_mask
            )
            top1_correct += correct1
            top5_correct += correct5
            if count != batch_size:
                raise RuntimeError("Legal accuracy count did not match batch size.")

    if total_examples == 0:
        raise ValueError("Validation dataset is empty.")

    return (
        loss_sum / total_examples,
        top1_correct / total_examples,
        top5_correct / total_examples,
    )

def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train or fine-tune a chess policy network, optionally with teacher distillation."
    )
    parser.add_argument("--data-dir", default="data/processed_phase2")
    parser.add_argument("--checkpoint-dir", default="checkpoints/phase2_policy")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.0001)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help="Optional compatible policy checkpoint. Omit to train from scratch.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "cuda:0"],
        default="auto",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA mixed-precision training.",
    )
    parser.add_argument(
        "--distill-weight",
        type=float,
        default=0.0,
        help="Weight for KL distillation from the frozen initial policy (0 disables it).",
    )
    parser.add_argument(
        "--distill-temperature",
        type=float,
        default=2.0,
        help="Softmax temperature for policy distillation.",
    )
    parser.add_argument(
        "--legal-move-loss",
        action="store_true",
        help="Normalize policy CE over legal moves only (recommended for engine fine-tuning).",
    )
    parser.add_argument(
        "--multi-pv-weight",
        type=float,
        default=0.0,
        help=(
            "Blend weight for score-derived MultiPV soft-target CE (0 disables; "
            "requires M/P shards and --legal-move-loss)."
        ),
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise SystemExit("--epochs, --batch-size and --patience must be positive.")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise SystemExit("Learning rate must be positive and weight decay non-negative.")
    if args.num_workers < 0 or args.max_grad_norm <= 0 or args.min_delta < 0:
        raise SystemExit("Invalid worker, gradient clipping or min-delta setting.")
    if args.distill_weight < 0 or args.distill_temperature <= 0:
        raise SystemExit("Distillation weight must be non-negative and temperature positive.")
    if not 0.0 <= args.multi_pv_weight <= 1.0:
        raise SystemExit("--multi-pv-weight must be between 0 and 1.")
    if args.multi_pv_weight > 0 and not args.legal_move_loss:
        raise SystemExit("--multi-pv-weight requires --legal-move-loss.")
    if args.distill_weight > 0 and not args.init_checkpoint:
        raise SystemExit("--distill-weight requires --init-checkpoint for the frozen teacher.")
    if args.distill_weight > 0 and not args.legal_move_loss:
        raise SystemExit(
            "Teacher distillation requires --legal-move-loss so teacher and student "
            "are compared only over legal chess moves."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    need_legal_mask = bool(
        args.legal_move_loss or args.distill_weight > 0 or args.multi_pv_weight > 0
    )
    data_dir = Path(args.data_dir)
    use_worker_legal = need_legal_mask and args.num_workers > 0
    train_data = ShardedChessDataset(
        data_dir / "train", include_legal_moves=use_worker_legal
    )
    val_data = ShardedChessDataset(
        data_dir / "val", include_legal_moves=use_worker_legal
    )
    if args.multi_pv_weight > 0:
        if not train_data.has_multi_pv_targets or not val_data.has_multi_pv_targets:
            raise SystemExit(
                "--multi-pv-weight requires aligned M_*.npy and P_*.npy files "
                "in both train/ and val/."
            )
        if train_data.candidate_count != val_data.candidate_count:
            raise SystemExit("Train and validation MultiPV candidate widths differ.")

    device = resolve_device(args.device)
    print_device_report(device, "Chess policy training")
    use_amp = device.type == "cuda" and not args.no_amp
    if use_amp:
        print("CUDA mixed precision: enabled (FP16)")
    else:
        print("CUDA mixed precision: disabled")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )

    model = ChessPolicyNet().to(device)
    initial_checkpoint_path = ""
    if args.init_checkpoint:
        checkpoint_path = Path(args.init_checkpoint)
        if not checkpoint_path.is_file():
            raise SystemExit(f"Initial checkpoint not found: {checkpoint_path}")

        saved = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
        if isinstance(saved, dict):
            saved_planes = saved.get("input_planes")
            saved_classes = saved.get("num_move_classes")
            saved_encoding = saved.get("encoding_version")
            if saved_planes is not None and saved_planes != INPUT_PLANES:
                raise SystemExit(
                    f"Checkpoint input_planes={saved_planes}, expected {INPUT_PLANES}."
                )
            if saved_classes is not None and saved_classes != NUM_MOVE_CLASSES:
                raise SystemExit(
                    f"Checkpoint num_move_classes={saved_classes}, expected {NUM_MOVE_CLASSES}."
                )
            if saved_encoding is not None and saved_encoding != ENCODING_VERSION:
                raise SystemExit(
                    f"Checkpoint encoding_version={saved_encoding}, expected {ENCODING_VERSION}."
                )
        state_dict = saved.get("model_state_dict", saved)
        model.load_state_dict(state_dict, strict=True)
        initial_checkpoint_path = str(checkpoint_path)
        print(f"Initial policy weights loaded from: {checkpoint_path}")
    else:
        print("Training policy network from random initialization.")

    teacher: ChessPolicyNet | None = None
    if args.distill_weight > 0:
        # The teacher is an immutable copy of the starting policy.
        # It regularizes the student toward the pre-fine-tuning behaviour.
        teacher = copy.deepcopy(model).to(device)
        teacher.eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        print(
            "Frozen policy teacher enabled: "
            f"distill_weight={args.distill_weight:g}, "
            f"temperature={args.distill_temperature:g}"
        )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    from_scratch = not args.init_checkpoint

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training positions: {len(train_data):,}")
    print(f"Validation positions: {len(val_data):,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Training batches per epoch: {len(train_loader):,}")

    # Measure the inherited policy on the engine-labelled validation set
    # before changing any weights. This is the fine-tuning baseline.
    initial_val_loss, initial_top1, initial_top5 = evaluate(
        model, val_loader, criterion, device, use_amp,
        legal_move_loss=args.legal_move_loss,
    )
    baseline = {
        "validation_loss": initial_val_loss,
        "legal_top1_accuracy": initial_top1,
        "legal_top5_accuracy": initial_top5,
        "initial_checkpoint": initial_checkpoint_path,
        "data_dir": str(data_dir),
        "distillation_enabled": teacher is not None,
        "distillation_weight": args.distill_weight,
        "distillation_temperature": args.distill_temperature,
        "multi_pv_weight": args.multi_pv_weight,
        "multi_pv_candidate_count": train_data.candidate_count if train_data.has_multi_pv_targets else 0,
        "validation_loss_type": (
            "legal_move_cross_entropy" if args.legal_move_loss
            else "full_action_cross_entropy"
        ),
    }
    (checkpoint_dir / "baseline_validation.json").write_text(
        json.dumps(baseline, indent=2),
        encoding="utf-8",
    )
    print(
        "Initial validation | "
        f"loss={initial_val_loss:.4f} | "
        f"legal_top1={initial_top1:.2%} | "
        f"legal_top5={initial_top5:.2%}"
    )

    # Preserve the starting checkpoint as the best model unless a training
    # epoch beats its validation loss by min_delta. This prevents a short or
    # overfitting fine-tune from replacing a better Phase 2 policy.
    # The original Phase 2 model remains the deployment fallback.
    baseline_val_loss = initial_val_loss
    best_deployment_val_loss = initial_val_loss

    # Track improvements within Phase 4 independently.
    best_candidate_val_loss = float("inf")
    epochs_without_candidate_improvement = 0

    history: list[dict[str, float]] = []

    initial_payload = {
        "model_state_dict": model.state_dict(),
        "epoch": 0,
        "val_loss": initial_val_loss,
        "legal_top1_accuracy": initial_top1,
        "legal_top5_accuracy": initial_top5,
        "input_planes": INPUT_PLANES,
        "num_move_classes": NUM_MOVE_CLASSES,
        "encoding_version": ENCODING_VERSION,
        "seed": args.seed,
        "data_dir": str(data_dir),
        "initialized_from": initial_checkpoint_path,
        "selection_metric": "validation_cross_entropy",
        "is_initial_fallback": True,
        "distillation_weight": args.distill_weight,
        "distillation_temperature": args.distill_temperature,
        "multi_pv_weight": args.multi_pv_weight,
        "multi_pv_candidate_count": train_data.candidate_count if train_data.has_multi_pv_targets else 0,
        "validation_loss_type": (
            "legal_move_cross_entropy" if args.legal_move_loss
            else "full_action_cross_entropy"
        ),
    }
    _atomic_torch_save(initial_payload, checkpoint_dir / "best_policy.pt")

    train_start = time.monotonic()
    epoch_seconds: list[float] = []
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.monotonic()
        model.train()
        loss_sum = 0.0
        policy_loss_sum = 0.0
        multi_pv_loss_sum = 0.0
        distill_loss_sum = 0.0
        examples_seen = 0

        for batch_no, batch in enumerate(train_loader, start=1):
            if len(batch) == 5:
                cpu_features, cpu_labels, cpu_candidate_moves, cpu_candidate_probs, cpu_legal_indices = batch
                legal_mask = (
                    legal_mask_from_indices(cpu_legal_indices, device)
                    if (args.legal_move_loss or teacher is not None or args.multi_pv_weight > 0)
                    else None
                )
            else:
                cpu_features, cpu_labels, cpu_candidate_moves, cpu_candidate_probs = batch
                legal_mask = None
                if args.legal_move_loss or teacher is not None or args.multi_pv_weight > 0:
                    legal_mask = build_legal_move_mask(
                        cpu_features, cpu_labels, device=device
                    )

            features = cpu_features.to(device, non_blocking=True)
            labels = cpu_labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, use_amp):
                logits = model(features)
                if args.legal_move_loss:
                    assert legal_mask is not None
                    policy_logits = logits.float().masked_fill(
                        ~legal_mask, torch.finfo(torch.float32).min
                    )
                else:
                    policy_logits = logits
                hard_policy_loss = criterion(policy_logits, labels)

                if args.multi_pv_weight > 0:
                    assert legal_mask is not None
                    candidate_moves = cpu_candidate_moves.to(device, non_blocking=True)
                    candidate_probs = cpu_candidate_probs.to(device, non_blocking=True)
                    multi_pv_loss = multipv_soft_target_loss(
                        logits,
                        candidate_moves,
                        candidate_probs,
                        legal_mask,
                    )
                    policy_loss = (
                        (1.0 - args.multi_pv_weight) * hard_policy_loss
                        + args.multi_pv_weight * multi_pv_loss
                    )
                else:
                    multi_pv_loss = hard_policy_loss.new_zeros(())
                    policy_loss = hard_policy_loss

                if teacher is not None:
                    assert legal_mask is not None
                    with torch.no_grad():
                        teacher_logits = teacher(features)
                    distill_loss = policy_distillation_kl(
                        logits,
                        teacher_logits,
                        temperature=args.distill_temperature,
                        legal_mask=legal_mask,
                    )
                    loss = policy_loss + args.distill_weight * distill_loss
                else:
                    distill_loss = policy_loss.new_zeros(())
                    loss = policy_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.size(0)
            loss_sum += float(loss.item()) * batch_size
            policy_loss_sum += float(policy_loss.item()) * batch_size
            multi_pv_loss_sum += float(multi_pv_loss.item()) * batch_size
            distill_loss_sum += float(distill_loss.item()) * batch_size
            examples_seen += batch_size

            if batch_no % 200 == 0:
                print(
                    f"Epoch {epoch}/{args.epochs} | batch {batch_no}/{len(train_loader)} | "
                    f"train_loss={loss_sum / max(examples_seen, 1):.4f} | "
                    f"policy={policy_loss_sum / max(examples_seen, 1):.4f} | "
                    f"multi_pv={multi_pv_loss_sum / max(examples_seen, 1):.4f} | "
                    f"distill={distill_loss_sum / max(examples_seen, 1):.4f} | "
                    + batch_eta_text(
                        epoch_start, time.monotonic(), batch_no, len(train_loader),
                        epoch, args.epochs, epoch_seconds,
                    ),
                    flush=True,
                )

        train_loss = loss_sum / max(examples_seen, 1)
        train_policy_loss = policy_loss_sum / max(examples_seen, 1)
        train_multi_pv_loss = multi_pv_loss_sum / max(examples_seen, 1)
        train_distill_loss = distill_loss_sum / max(examples_seen, 1)
        val_loss, legal_top1, legal_top5 = evaluate(
            model, val_loader, criterion, device, use_amp,
            legal_move_loss=args.legal_move_loss,
        )
        current_lr = float(optimizer.param_groups[0]["lr"])

        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_policy_loss": train_policy_loss,
            "train_multi_pv_loss": train_multi_pv_loss,
            "train_distillation_kl": train_distill_loss,
            "val_loss": val_loss,
            "legal_top1_accuracy": legal_top1,
            "legal_top5_accuracy": legal_top5,
            "learning_rate": current_lr,
        }
        history.append(row)
        history_tmp = checkpoint_dir / "training_history.json.tmp"
        history_tmp.write_text(json.dumps(history, indent=2), encoding="utf-8")
        os.replace(history_tmp, checkpoint_dir / "training_history.json")

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"policy={train_policy_loss:.4f} | "
            f"multi_pv={train_multi_pv_loss:.4f} | "
            f"distill={train_distill_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"legal_top1={legal_top1:.2%} | "
            f"legal_top5={legal_top5:.2%}",
            flush=True,
        )
        epoch_seconds.append(time.monotonic() - epoch_start)
        print(
            f"Epoch {epoch}/{args.epochs} timing | epoch_time={format_duration(epoch_seconds[-1])} | "
            + format_progress_eta(time.monotonic() - train_start, epoch, args.epochs),
            flush=True,
        )
        scheduler.step(val_loss)

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "legal_top1_accuracy": legal_top1,
            "legal_top5_accuracy": legal_top5,
            "input_planes": INPUT_PLANES,
            "num_move_classes": NUM_MOVE_CLASSES,
            "encoding_version": ENCODING_VERSION,
            "seed": args.seed,
            "data_dir": str(data_dir),
            "initialized_from": initial_checkpoint_path,
            "selection_metric": "validation_cross_entropy",
            "is_initial_fallback": False,
            "distillation_weight": args.distill_weight,
            "distillation_temperature": args.distill_temperature,
            "multi_pv_weight": args.multi_pv_weight,
            "multi_pv_candidate_count": train_data.candidate_count if train_data.has_multi_pv_targets else 0,
            "validation_loss_type": (
                "legal_move_cross_entropy" if args.legal_move_loss
                else "full_action_cross_entropy"
            ),
        }
        _atomic_torch_save(checkpoint, checkpoint_dir / "last_policy.pt")

        # Tracker 1: Best Phase 4 fine-tuning candidate.
        # This tracker controls early stopping.
        if val_loss < best_candidate_val_loss - args.min_delta:

            best_candidate_val_loss = val_loss
            epochs_without_candidate_improvement = 0

            _atomic_torch_save(
                checkpoint,
                checkpoint_dir / "best_finetune_candidate.pt",
            )

            print(
                "Saved best fine-tuning candidate: "
                f"{best_candidate_val_loss:.4f}"
            )

        else:
            epochs_without_candidate_improvement += 1

            print(
                "No fine-tuning improvement: "
                f"{epochs_without_candidate_improvement}/{args.patience}"
            )


        # Tracker 2: Best deployment model.
        # Replace the Phase 2 fallback only when Phase 4 beats its baseline.
        if val_loss < best_deployment_val_loss - args.min_delta:

            best_deployment_val_loss = val_loss

            _atomic_torch_save(
                checkpoint,
                checkpoint_dir / "best_policy.pt",
            )

            print(
                (
                    f"Saved best policy checkpoint (val_loss={val_loss:.4f})."
                    if from_scratch else
                    "Phase 2 baseline beaten. Saved improved deployment checkpoint."
                ),
                flush=True,
            )


        # Early stopping depends on Phase 4's own improvement trajectory.
        if epochs_without_candidate_improvement >= args.patience:
            print("Early stopping: fine-tuning validation loss has stopped improving.")
            break

    history_path = checkpoint_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
    f"Best fine-tuning candidate loss: "
    f"{best_candidate_val_loss:.4f}"
)

    print(
        f"Best deployment validation loss: "
        f"{best_deployment_val_loss:.4f}"
    )

    if from_scratch:
        print("Result: policy network trained from random initialization.")
    elif best_deployment_val_loss < baseline_val_loss - args.min_delta:
        print("Result: Phase 4 improved upon the Phase 2 baseline.")
    else:
        print("Result: Phase 2 remains the best deployment checkpoint.")
    print(f"Best checkpoint: {checkpoint_dir / 'best_policy.pt'}")
    print(f"Initial baseline: {checkpoint_dir / 'baseline_validation.json'}")
    print(f"Training history: {history_path}")
    print(
        "Validation loss metric: "
        + ("legal-move cross-entropy" if args.legal_move_loss else "full-action cross-entropy")
    )
    print(
        "MultiPV targets: "
        + (
            f"enabled (weight={args.multi_pv_weight:g}, candidates={train_data.candidate_count})"
            if args.multi_pv_weight > 0 else "disabled"
        )
    )
    print(
        "Distillation: "
        + (f"legal-move-only (weight={args.distill_weight:g}, temperature={args.distill_temperature:g})"
           if teacher is not None else "disabled")
    )
    train_data.close()
    val_data.close()


if __name__ == "__main__":
    main()
