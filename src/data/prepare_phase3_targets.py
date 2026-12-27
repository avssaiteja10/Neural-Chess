"""Generate rule-derived Phase 3 target shards from an existing Phase 2 dataset.

This leaves the original Phase 2 X/y/z shards untouched and writes aligned
S_*.npy (strategic) and T_*.npy (tactical) files to a separate directory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.chess_core.encoding import decode_board
from src.training.eta import format_duration, format_progress_eta
from src.chess_core.strategic_targets import (
    STRATEGY_TARGET_NAMES,
    TACTIC_TARGET_NAMES,
    generate_strategic_targets,
)


def _atomic_save(array: np.ndarray, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    temporary.replace(path)


def _compute_shard_targets(
    x_path_str: str,
    z_path_str: str,
    strategic_path_str: str,
    tactical_path_str: str,
) -> tuple[str, int]:
    """Compute and atomically save S/T shards for a single X/z shard."""
    x_path = Path(x_path_str)
    z_path = Path(z_path_str)
    strategic_path = Path(strategic_path_str)
    tactical_path = Path(tactical_path_str)
    tag = x_path.stem.split("_", maxsplit=1)[1]

    features = np.load(x_path, mmap_mode="r", allow_pickle=False)
    outcomes = np.load(z_path, mmap_mode="r", allow_pickle=False)
    if len(features) != len(outcomes):
        raise ValueError(f"Mismatched X/z row counts for shard {tag}")
    if features.ndim != 4 or tuple(features.shape[1:]) != (18, 8, 8):
        raise ValueError(f"Unexpected feature shape in {x_path}: {features.shape}")

    expected_strategy_shape = (len(features), len(STRATEGY_TARGET_NAMES))
    expected_tactical_shape = (len(features), len(TACTIC_TARGET_NAMES))
    strategic = np.empty(expected_strategy_shape, dtype=np.float32)
    tactical = np.empty(expected_tactical_shape, dtype=np.float32)

    for index in range(len(features)):
        board = decode_board(features[index])
        s_target, t_target = generate_strategic_targets(board)
        strategic[index] = s_target
        tactical[index] = t_target

    _atomic_save(strategic, strategic_path)
    _atomic_save(tactical, tactical_path)
    return tag, len(features)


def _process_split(
    source_split: Path,
    output_split: Path,
    split_name: str,
    workers: int = 1,
) -> int:
    x_paths = sorted(source_split.glob("X_*.npy"))
    if not x_paths:
        raise FileNotFoundError(f"No X_*.npy shards found in {source_split}")

    output_split.mkdir(parents=True, exist_ok=True)
    total = 0
    split_total = sum(
        len(np.load(path, mmap_mode="r", allow_pickle=False)) for path in x_paths
    )
    split_start = time.monotonic()
    computed = 0
    pending: list[tuple[str, str, str, str, str, int]] = []

    for x_path in x_paths:
        tag = x_path.stem.split("_", maxsplit=1)[1]
        z_path = source_split / f"z_{tag}.npy"
        strategic_path = output_split / f"S_{tag}.npy"
        tactical_path = output_split / f"T_{tag}.npy"
        if not z_path.is_file():
            raise FileNotFoundError(f"Missing outcome target shard: {z_path}")

        features = np.load(x_path, mmap_mode="r", allow_pickle=False)
        outcomes = np.load(z_path, mmap_mode="r", allow_pickle=False)
        if len(features) != len(outcomes):
            raise ValueError(f"Mismatched X/z row counts for shard {tag}")
        if features.ndim != 4 or tuple(features.shape[1:]) != (18, 8, 8):
            raise ValueError(f"Unexpected feature shape in {x_path}: {features.shape}")

        expected_strategy_shape = (len(features), len(STRATEGY_TARGET_NAMES))
        expected_tactical_shape = (len(features), len(TACTIC_TARGET_NAMES))
        if strategic_path.exists() and tactical_path.exists():
            try:
                existing_s = np.load(strategic_path, mmap_mode="r", allow_pickle=False)
                existing_t = np.load(tactical_path, mmap_mode="r", allow_pickle=False)
                if existing_s.shape == expected_strategy_shape and existing_t.shape == expected_tactical_shape:
                    print(f"[{split_name}] Reusing completed shard {tag} ({len(features):,} positions).")
                    total += len(features)
                    computed += len(features)
                    continue
            except (OSError, ValueError):
                pass
            strategic_path.unlink(missing_ok=True)
            tactical_path.unlink(missing_ok=True)
        elif strategic_path.exists():
            strategic_path.unlink()
        elif tactical_path.exists():
            tactical_path.unlink()

        pending.append((
            tag,
            str(x_path),
            str(z_path),
            str(strategic_path),
            str(tactical_path),
            len(features),
        ))

    if workers > 1 and len(pending) >= 4:
        print(f"[{split_name}] Computing {len(pending)} shards across {workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_compute_shard_targets, x_s, z_s, s_s, t_s)
                for _tag, x_s, z_s, s_s, t_s, _n in pending
            ]
            for future in as_completed(futures):
                tag, n = future.result()
                total += n
                computed += n
                print(
                    f"[{split_name}] Saved shard {tag} ({n:,} positions) | "
                    + format_progress_eta(time.monotonic() - split_start, computed, split_total),
                    flush=True,
                )
    else:
        for tag, x_s, z_s, s_s, t_s, _n in pending:
            _, n = _compute_shard_targets(x_s, z_s, s_s, t_s)
            total += n
            computed += n
            print(
                f"[{split_name}] Saved targets for shard {tag} ({n:,} positions) | "
                + format_progress_eta(time.monotonic() - split_start, computed, split_total),
                flush=True,
            )

    return total


def prepare_phase3_targets(
    data_dir: str | Path = "data/processed_phase2",
    target_dir: str | Path = "data/phase3_targets",
    overwrite: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    data_root = Path(data_dir).resolve()
    output_root = Path(target_dir).resolve()
    try:
        output_root.relative_to(data_root)
        output_is_inside_data = True
    except ValueError:
        output_is_inside_data = False
    try:
        data_root.relative_to(output_root)
        data_is_inside_output = True
    except ValueError:
        data_is_inside_output = False
    if output_is_inside_data or data_is_inside_output or output_root == data_root:
        raise ValueError(
            "Phase 3 target directory must be separate from and outside the Phase 2 dataset directory."
        )

    if not (data_root / "train").is_dir() or not (data_root / "val").is_dir():
        raise FileNotFoundError(
            f"Expected train and val folders under {data_root}. "
            "Point --data-dir to the completed Phase 2 dataset."
        )

    source_manifest_path = data_root / "manifest.json"
    source_manifest = None
    if source_manifest_path.is_file():
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))

    if output_root.exists() and any(output_root.iterdir()) and overwrite:
        shutil.rmtree(output_root)
    elif (output_root / "manifest.json").is_file():
        existing_manifest = json.loads(
            (output_root / "manifest.json").read_text(encoding="utf-8")
        )
        schema_matches = (
            existing_manifest.get("target_schema_version") == 1
            and existing_manifest.get("strategic_target_names") == list(STRATEGY_TARGET_NAMES)
            and existing_manifest.get("tactical_target_names") == list(TACTIC_TARGET_NAMES)
        )
        if existing_manifest.get("source_dataset_manifest") != source_manifest or not schema_matches:
            raise ValueError(
                "The existing Phase 3 targets use a different Phase 2 manifest or target schema. "
                "Use --overwrite to rebuild them for the selected dataset."
            )
    output_root.mkdir(parents=True, exist_ok=True)

    train_count = _process_split(data_root / "train", output_root / "train", "train", workers=workers)
    val_count = _process_split(data_root / "val", output_root / "val", "val", workers=workers)

    manifest = {
        "phase": 3,
        "target_schema_version": 1,
        "source_data_dir": str(data_root.resolve()),
        "train_positions": train_count,
        "validation_positions": val_count,
        "strategic_target_names": list(STRATEGY_TARGET_NAMES),
        "tactical_target_names": list(TACTIC_TARGET_NAMES),
        "target_perspective": "side_to_move for all continuous strategic targets",
        "value_target": "existing z_*.npy final game result from side-to-move perspective",
        "strategic_target_method": "transparent rule-derived position features; not engine evaluations",
        "tactical_target_method": "rule-derived pattern indicators; not exhaustive tactic detection",
        "source_dataset_manifest": source_manifest,
    }
    temporary_manifest = output_root / "manifest.json.tmp"
    temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_manifest.replace(output_root / "manifest.json")

    print("\nPhase 3 target preparation complete")
    print(f"Training positions: {train_count:,}")
    print(f"Validation positions: {val_count:,}")
    print(f"Targets: {output_root.resolve()}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate transparent Phase 3 strategic/tactical targets from Phase 2 positions."
    )
    parser.add_argument("--data-dir", default="data/processed_phase2")
    parser.add_argument("--target-dir", default="data/phase3_targets")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete and rebuild the separate target directory.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(6, max(1, (os.cpu_count() or 1) // 2)),
        help="Worker processes for parallel shard computation.",
    )
    args = parser.parse_args()
    try:
        prepare_phase3_targets(args.data_dir, args.target_dir, args.overwrite, workers=max(1, args.workers))
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
