"""Compare the legacy value checkpoint and Phase 3 value head on one validation split.

Run from the project root:
    python -m src.training.compare_value_checkpoints

Defaults are tailored to the project's Phase 2 diverse validation dataset.
This script performs inference only; it does not modify datasets or checkpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.device import print_device_report, resolve_device
from src.model.network import ChessStrategicNet, ChessValueNet


def load_state(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload: Any = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {path}")
    return state


def metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    error = predictions - targets
    abs_error = np.abs(error)
    squared_error = error * error
    # PyTorch SmoothL1Loss default beta=1.0.
    huber = np.where(abs_error < 1.0, 0.5 * squared_error, abs_error - 0.5)
    target_std = float(np.std(targets))
    prediction_std = float(np.std(predictions))
    corr = (
        float(np.corrcoef(targets, predictions)[0, 1])
        if target_std > 0.0 and prediction_std > 0.0
        else float("nan")
    )
    return {
        "MAE": float(np.mean(abs_error)),
        "RMSE": float(np.sqrt(np.mean(squared_error))),
        "Huber": float(np.mean(huber)),
        "prediction_mean": float(np.mean(predictions)),
        "prediction_std": prediction_std,
        "bias": float(np.mean(error)),
        "correlation": corr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare value checkpoints on the same historical-outcome validation positions."
    )
    parser.add_argument("--data-dir", default="data/processed_phase2_diverse")
    parser.add_argument("--legacy-checkpoint", default="checkpoints/best_value.pt")
    parser.add_argument(
        "--phase3-checkpoint",
        default="checkpoints/phase3_strategic/best_strategic.pt",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "cuda:0"], default="auto")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive.")

    validation_dir = Path(args.data_dir) / "val"
    x_paths = sorted(validation_dir.glob("X_*.npy"))
    if not x_paths:
        raise FileNotFoundError(f"No X_*.npy validation shards found in {validation_dir}")

    device = resolve_device(args.device)
    print_device_report(device, "Value checkpoint comparison")

    legacy = ChessValueNet().to(device)
    legacy.load_state_dict(load_state(Path(args.legacy_checkpoint), device), strict=True)
    legacy.eval()

    phase3 = ChessStrategicNet().to(device)
    phase3.load_state_dict(load_state(Path(args.phase3_checkpoint), device), strict=True)
    phase3.eval()

    target_parts: list[np.ndarray] = []
    legacy_parts: list[np.ndarray] = []
    phase3_parts: list[np.ndarray] = []

    with torch.inference_mode():
        for x_path in x_paths:
            tag = x_path.stem.split("_", maxsplit=1)[1]
            z_path = validation_dir / f"z_{tag}.npy"
            if not z_path.is_file():
                raise FileNotFoundError(f"Missing outcome shard: {z_path}")

            x_map = np.load(x_path, mmap_mode="r", allow_pickle=False)
            z_map = np.load(z_path, mmap_mode="r", allow_pickle=False)
            try:
                if len(x_map) != len(z_map):
                    raise ValueError(f"X/z row mismatch for shard {tag}")
                if x_map.ndim != 4 or tuple(x_map.shape[1:]) != (18, 8, 8):
                    raise ValueError(f"Unexpected feature shape in {x_path}: {x_map.shape}")

                target_parts.append(np.asarray(z_map, dtype=np.float32).copy())
                for start in range(0, len(x_map), args.batch_size):
                    end = min(start + args.batch_size, len(x_map))
                    batch_np = np.asarray(x_map[start:end], dtype=np.float32).copy()
                    batch = torch.from_numpy(batch_np).to(device)

                    legacy_prediction = legacy(batch).float().cpu().numpy()
                    phase3_output = phase3(batch)
                    phase3_prediction = phase3_output["value"].float().cpu().numpy()

                    legacy_parts.append(legacy_prediction)
                    phase3_parts.append(phase3_prediction)

                print(f"Evaluated validation shard {tag}: {len(x_map):,} positions")
            finally:
                for array in (x_map, z_map):
                    mmap = getattr(array, "_mmap", None)
                    if mmap is not None and not mmap.closed:
                        mmap.close()

    targets = np.concatenate(target_parts)
    legacy_predictions = np.concatenate(legacy_parts)
    phase3_predictions = np.concatenate(phase3_parts)

    unique = set(np.unique(targets).tolist())
    if not unique.issubset({-1.0, 0.0, 1.0}):
        raise ValueError(f"Expected historical outcome labels -1/0/+1; found {sorted(unique)}")

    baseline_predictions = np.zeros_like(targets)
    results = {
        "Zero baseline": metrics(targets, baseline_predictions),
        "Legacy best_value.pt": metrics(targets, legacy_predictions),
        "Phase 3 best_strategic.pt": metrics(targets, phase3_predictions),
    }

    print(f"\nValidation positions: {len(targets):,}")
    print("Outcome distribution:")
    for label in (-1.0, 0.0, 1.0):
        count = int(np.count_nonzero(targets == label))
        print(f"  {label:+.0f}: {count:,} ({count / len(targets) * 100:.2f}%)")

    print("\nMetrics (lower is better except correlation):")
    for name, result in results.items():
        print(f"\n{name}")
        for metric_name, value in result.items():
            print(f"  {metric_name:16s}: {value:.6f}")

    print("\nMAE comparison versus zero baseline:")
    baseline_mae = results["Zero baseline"]["MAE"]
    for name in ("Legacy best_value.pt", "Phase 3 best_strategic.pt"):
        delta = results[name]["MAE"] - baseline_mae
        print(f"  {name}: {delta:+.6f} (negative means improvement)")


if __name__ == "__main__":
    main()
