"""Train a chess value network using PGN game outcomes.

Run from the project root:

    python -m src.training.train_value --epochs 10 --batch-size 64
"""

import argparse
from bisect import bisect_right
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from src.device import resolve_device, print_device_report
from src.chess_core.encoding import INPUT_PLANES
from src.model.network import ChessValueNet
from src.training.eta import batch_eta_text, format_duration, format_progress_eta


def _atomic_torch_save(payload, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_json_save(payload, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class ShardedValueDataset(Dataset):
    """Read encoded positions and value targets from NumPy shards."""

    def __init__(self, split_dir: str | Path):
        self.split_dir = Path(split_dir)

        x_paths = sorted(self.split_dir.glob("X_*.npy"))

        if not x_paths:
            raise FileNotFoundError(
                f"No X_*.npy files found in {self.split_dir}. "
                "Run prepare_dataset.py first."
            )

        self.x_shards = []
        self.z_shards = []
        self.cumulative_ends = []
        self.total = 0

        for x_path in x_paths:
            tag = x_path.stem.split("_", maxsplit=1)[1]
            z_path = self.split_dir / f"z_{tag}.npy"

            if not z_path.exists():
                raise FileNotFoundError(
                    f"Missing value-target shard: {z_path}"
                )

            x = np.load(x_path, mmap_mode="r")
            z = np.load(z_path, mmap_mode="r")

            if len(x) != len(z):
                raise ValueError(
                    f"Mismatched row counts in {x_path} and {z_path}"
                )

            if x.ndim != 4 or tuple(x.shape[1:]) != (
                INPUT_PLANES, 8, 8
            ):
                raise ValueError(
                    f"Unexpected feature shape: {x.shape}"
                )

            self.x_shards.append(x)
            self.z_shards.append(z)

            self.total += len(x)
            self.cumulative_ends.append(self.total)

        if self.total == 0:
            raise ValueError(
                f"No training examples found in {self.split_dir}"
            )

    def __len__(self):
        return self.total

    def close(self) -> None:
        """Release memory-mapped shard files (important on Windows)."""
        for shard_group in (self.x_shards, self.z_shards):
            for array in shard_group:
                mmap = getattr(array, "_mmap", None)
                if mmap is not None and not mmap.closed:
                    mmap.close()
            shard_group.clear()

    def __getitem__(self, index):
        if index < 0:
            index += self.total

        if not 0 <= index < self.total:
            raise IndexError(index)

        shard_index = bisect_right(
            self.cumulative_ends, index
        )

        previous_end = (
            0 if shard_index == 0
            else self.cumulative_ends[shard_index - 1]
        )

        local_index = index - previous_end

        features = np.array(
            self.x_shards[shard_index][local_index],
            dtype=np.float32,
            copy=True,
        )

        target = float(
            self.z_shards[shard_index][local_index]
        )

        return (
            torch.from_numpy(features),
            torch.tensor(target, dtype=torch.float32),
        )


def evaluate(model, loader, criterion, device):
    """Return average Huber loss, MAE and RMSE."""

    model.eval()

    total_examples = 0
    loss_sum = 0.0
    absolute_error_sum = 0.0
    squared_error_sum = 0.0

    with torch.inference_mode():
        for features, targets in loader:
            features = features.to(
                device, non_blocking=True
            )
            targets = targets.to(
                device, non_blocking=True
            )

            predictions = model(features).float()
            loss = criterion(predictions, targets)

            errors = predictions - targets
            batch_size = targets.size(0)

            total_examples += batch_size
            loss_sum += loss.item() * batch_size
            absolute_error_sum += (
                errors.abs().sum().item()
            )
            squared_error_sum += (
                errors.square().sum().item()
            )

    if total_examples == 0:
        raise ValueError("Validation dataset is empty.")

    return (
        loss_sum / total_examples,
        absolute_error_sum / total_examples,
        (squared_error_sum / total_examples) ** 0.5,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train the chess value network."
    )
    parser.add_argument(
        "--data-dir", default="data/processed_phase2"
    )
    parser.add_argument(
        "--checkpoint-dir", default="checkpoints"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--learning-rate", type=float, default=0.0003
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.0001
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "cuda:0"],
        default="auto",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA FP16 mixed precision.",
    )
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help="Optional pretrained value checkpoint to fine-tune.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=4,
        help="Stop after this many consecutive epochs without validation improvement.",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise SystemExit(
            "--epochs, --batch-size and --patience must be positive."
        )
    if args.num_workers < 0 or args.max_grad_norm <= 0:
        raise SystemExit("Invalid worker or gradient clipping setting.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)
    print_device_report(device, "Value training")
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"CUDA mixed precision: {'enabled (FP16)' if use_amp else 'disabled'}")

    data_dir = Path(args.data_dir)

    train_data = ShardedValueDataset(data_dir / "train")
    val_data = ShardedValueDataset(data_dir / "val")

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

    model = ChessValueNet().to(device)
    if args.init_checkpoint:
        checkpoint_path = Path(args.init_checkpoint)
        if not checkpoint_path.is_file():
            raise SystemExit(
                f"Initial checkpoint not found: {checkpoint_path}"
            )

        saved = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
        state_dict = saved.get("model_state_dict", saved)
        model.load_state_dict(state_dict, strict=True)
        print(f"Fine-tuning from: {checkpoint_path}")
    else:
        print("Training value network from random initialization.")

    # Huber loss is useful for noisy game-outcome targets.
    criterion = nn.SmoothL1Loss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_path = checkpoint_dir / "training_history.json"
    history = []

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    print(f"Training positions: {len(train_data):,}")
    print(f"Validation positions: {len(val_data):,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Training batches per epoch: {len(train_loader):,}", flush=True)

    train_start = time.monotonic()
    epoch_seconds = []
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.monotonic()
        model.train()

        total_examples = 0
        total_loss = 0.0

        for batch_no, (features, targets) in enumerate(train_loader, start=1):
            features = features.to(
                device, non_blocking=True
            )
            targets = targets.to(
                device, non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                predictions = model(features)
            loss = criterion(predictions.float(), targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.max_grad_norm
            )
            scaler.step(optimizer)
            scaler.update()

            batch_size = targets.size(0)
            total_examples += batch_size
            total_loss += loss.item() * batch_size

            if batch_no % 200 == 0:
                print(
                    f"Epoch {epoch}/{args.epochs} | "
                    f"batch {batch_no}/{len(train_loader)} | "
                    f"train_loss={total_loss / total_examples:.4f} | "
                    + batch_eta_text(
                        epoch_start, time.monotonic(), batch_no, len(train_loader),
                        epoch, args.epochs, epoch_seconds,
                    ),
                    flush=True,
                )

        train_loss = total_loss / max(total_examples, 1)

        val_loss, val_mae, val_rmse = evaluate(
            model, val_loader, criterion, device
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_MAE={val_mae:.4f} | "
            f"val_RMSE={val_rmse:.4f}",
            flush=True,
        )
        epoch_seconds.append(time.monotonic() - epoch_start)
        print(
            f"Epoch {epoch}/{args.epochs} timing | epoch_time={format_duration(epoch_seconds[-1])} | "
            + format_progress_eta(time.monotonic() - train_start, epoch, args.epochs),
            flush=True,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
            }
        )
        _atomic_json_save(history, history_path)

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "val_loss": val_loss,
            "input_planes": INPUT_PLANES,
            "target_perspective": "side_to_move",
        }

        _atomic_torch_save(checkpoint, checkpoint_dir / "last_value.pt")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            _atomic_torch_save(
                checkpoint,
                checkpoint_dir / "best_value.pt",
            )

            print("Saved best value model.", flush=True)
        else:
            epochs_without_improvement += 1
            print(
                f"No validation improvement: "
                f"{epochs_without_improvement}/{args.patience}",
                flush=True,
            )

        if epochs_without_improvement >= args.patience:
            print("Early stopping: validation loss has stopped improving.")
            break

    train_data.close()
    val_data.close()
    print("Value-network training complete.")


if __name__ == "__main__":
    main()
