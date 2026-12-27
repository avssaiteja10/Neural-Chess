"""Independent integrity audit for a Stockfish Phase 4 dataset.

Run from the project root:
    python -u scripts/verify_phase4_dataset.py --data-dir data/phase4_engine_20k_multipv4_balanced_sides

Checks manifest provenance, game-split integrity, all aligned NumPy shards,
side-to-move balance, target integrity, and legality of every stored target.
This script is read-only and never modifies dataset files.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# Make direct execution from scripts/ work by explicitly adding project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import chess
    from src.chess_core.encoding import (
        ENCODING_VERSION,
        INPUT_PLANES,
        NUM_MOVE_CLASSES,
        decode_board,
        move_to_index,
    )
except Exception as exc:  # pragma: no cover - environment-specific diagnostic
    raise SystemExit(
        "Could not import project chess dependencies. Run this script from the "
        "project root using .venv\\Scripts\\python.exe.\n"
        f"Import error: {exc}"
    ) from exc

PREFIXES = ("X", "y", "z", "M", "C", "P")


class AuditError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def load_manifest(data_dir: Path) -> dict[str, Any]:
    path = data_dir / "manifest.json"
    require(path.is_file(), f"Missing manifest: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise AuditError(f"Could not parse {path}: {exc}") from exc
    require(manifest.get("complete") is True, "Manifest complete must be true.")
    require(manifest.get("encoding_version") == ENCODING_VERSION,
            f"Encoding version mismatch: manifest={manifest.get('encoding_version')}, code={ENCODING_VERSION}")
    require(manifest.get("input_planes") == INPUT_PLANES,
            f"Input-plane count mismatch: {manifest.get('input_planes')} != {INPUT_PLANES}")
    require(manifest.get("num_move_classes") == NUM_MOVE_CLASSES,
            f"Move-class count mismatch: {manifest.get('num_move_classes')} != {NUM_MOVE_CLASSES}")
    require(manifest.get("sample_every_plies", 0) % 2 == 1,
            "Manifest sampling interval is not odd; side parity may be biased.")
    require(manifest.get("game_split_method") == "exact Phase 2 game_id split mapping reused",
            f"Unexpected game split method: {manifest.get('game_split_method')!r}")
    require(manifest.get("positions_analysed") == manifest.get("positions_planned_for_analysis"),
            "Analysed positions differ from planned positions.")
    require(manifest.get("positions_accepted") == manifest.get("positions_analysed"),
            "Accepted positions differ from analysed positions; inspect filtering/failures.")
    require(manifest.get("engine_failures_or_invalid_pv") == 0,
            "Manifest reports Stockfish failures or invalid PVs.")
    require(manifest.get("positions_filtered_by_gap") == 0,
            "Manifest reports gap-filtered positions; reconcile the expected row count.")
    require(manifest.get("multipv", 0) >= 1, "Invalid MultiPV width in manifest.")
    return manifest


def check_game_manifest(manifest: dict[str, Any], split_manifest_override: str | None = None) -> None:
    games = manifest.get("games")
    require(isinstance(games, list) and len(games) > 0,
            "Manifest games[] is missing or empty.")
    ids: set[str] = set()
    split_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    for index, record in enumerate(games):
        require(isinstance(record, dict), f"games[{index}] is not an object.")
        game_id = record.get("game_id")
        split = record.get("split")
        require(isinstance(game_id, str) and game_id,
                f"games[{index}] has an invalid game_id.")
        require(game_id not in ids, f"Duplicate selected game_id: {game_id}")
        ids.add(game_id)
        require(split in ("train", "val"),
                f"games[{index}] has invalid split {split!r}.")
        split_counts[split] += 1
        source_counts[str(record.get("source", "<missing>"))] += 1

    require(len(games) == int(manifest.get("selected_games", -1)),
            "games[] count does not match selected_games.")
    split_meta = manifest.get("splits", {})
    for split in ("train", "val"):
        require(split in split_meta, f"Manifest missing splits.{split}.")
        require(split_counts[split] == split_meta[split].get("games"),
                f"Selected game count mismatch for {split}.")
    require(split_counts["train"] > 0 and split_counts["val"] > 0,
            "Both train and validation must contain selected games.")

    # Re-check every selected game against the original, recovered Phase 2 split map.
    source_path_text = split_manifest_override or manifest.get("split_manifest_path")
    require(isinstance(source_path_text, str) and source_path_text.strip(),
            "Original Phase 2 split-manifest path is missing.")
    source_path = Path(source_path_text)
    require(source_path.is_file(), f"Original Phase 2 split manifest not found: {source_path}")
    try:
        source_payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise AuditError(f"Could not parse original Phase 2 split manifest {source_path}: {exc}") from exc
    source_games = source_payload.get("games")
    require(isinstance(source_games, list) and source_games,
            "Original Phase 2 split manifest does not contain games[].")
    source_map: dict[str, str] = {}
    for index, record in enumerate(source_games):
        if not isinstance(record, dict):
            continue
        game_id, split = record.get("game_id"), record.get("split")
        if isinstance(game_id, str) and split in ("train", "val"):
            previous = source_map.get(game_id)
            require(previous is None or previous == split,
                    f"Original Phase 2 manifest assigns conflicting splits to {game_id}.")
            source_map[game_id] = split
    require(source_map, "No valid game_id -> split assignments in original Phase 2 manifest.")
    for record in games:
        game_id = record["game_id"]
        require(source_map.get(game_id) == record["split"],
                f"Selected game {game_id} has split {record['split']!r}, but original Phase 2 manifest says {source_map.get(game_id)!r}.")

    print("Game-split manifest: PASS")
    print(f"  Original Phase 2 assignments checked: {len(games):,}/{len(games):,}")
    print(f"  Selected games: {len(games):,} (train {split_counts['train']:,}, val {split_counts['val']:,})")
    print("  Selected games by source:")
    for source, count in sorted(source_counts.items()):
        print(f"    {source}: {count:,}")


def shard_paths(split_dir: Path) -> dict[str, dict[str, Path]]:
    require(split_dir.is_dir(), f"Missing split directory: {split_dir}")
    by_prefix: dict[str, dict[str, Path]] = {p: {} for p in PREFIXES}
    for prefix in PREFIXES:
        for path in sorted(split_dir.glob(f"{prefix}_*.npy")):
            tag = path.stem[len(prefix) + 1:]
            require(tag not in by_prefix[prefix], f"Duplicate {prefix} shard tag {tag}")
            by_prefix[prefix][tag] = path
    tags = set(by_prefix["X"])
    require(tags, f"No X_*.npy shards found in {split_dir}")
    for prefix in PREFIXES:
        require(set(by_prefix[prefix]) == tags,
                f"{split_dir}: {prefix} shard tags do not match X shard tags; "
                f"missing={sorted(tags-set(by_prefix[prefix]))}, "
                f"extra={sorted(set(by_prefix[prefix])-tags)}")
    return by_prefix


def audit_split(data_dir: Path, split: str, manifest: dict[str, Any],
                min_side_fraction: float, check_legality: bool) -> dict[str, Any]:
    paths = shard_paths(data_dir / split)
    expected_k = int(manifest["multipv"])
    total = white = black = 0
    shard_count = 0
    for tag in sorted(paths["X"]):
        shard_count += 1
        arrays = {
            prefix: np.load(path, mmap_mode="r", allow_pickle=False)
            for prefix, path in ((p, paths[p][tag]) for p in PREFIXES)
        }
        x, y, z, moves, scores, probs = (arrays[p] for p in PREFIXES)
        n = len(x)
        require(x.ndim == 4 and x.shape[1:] == (INPUT_PLANES, 8, 8),
                f"{split}/{tag}: invalid X shape {x.shape}")
        require(y.shape == (n,), f"{split}/{tag}: invalid y shape {y.shape}")
        require(z.shape == (n,), f"{split}/{tag}: invalid z shape {z.shape}")
        require(moves.shape == (n, expected_k),
                f"{split}/{tag}: invalid M shape {moves.shape}; expected (N,{expected_k})")
        require(scores.shape == moves.shape and probs.shape == moves.shape,
                f"{split}/{tag}: M/C/P shapes do not match")
        require(x.dtype == np.uint8, f"{split}/{tag}: X dtype is {x.dtype}, expected uint8")
        require(np.issubdtype(y.dtype, np.integer), f"{split}/{tag}: y must be integer")
        require(np.issubdtype(moves.dtype, np.integer) and np.issubdtype(scores.dtype, np.integer),
                f"{split}/{tag}: M/C must be integer")
        require(np.issubdtype(z.dtype, np.floating) and np.issubdtype(probs.dtype, np.floating),
                f"{split}/{tag}: z/P must be floating point")
        require(np.isfinite(z).all() and (z >= -1.000001).all() and (z <= 1.000001).all(),
                f"{split}/{tag}: z contains invalid values")
        require((y >= 0).all() and (y < NUM_MOVE_CLASSES).all(),
                f"{split}/{tag}: y contains out-of-range move classes")
        require(np.isfinite(probs).all() and (probs >= 0).all(),
                f"{split}/{tag}: P contains non-finite or negative weights")

        side_plane = x[:, 12, :, :]
        side = side_plane[:, 0, 0]
        require(np.isin(side, (0, 1)).all(), f"{split}/{tag}: side-to-move plane is not binary")
        require((side_plane == side[:, None, None]).all(),
                f"{split}/{tag}: side-to-move plane is not constant across all 64 squares")
        white += int((side == 1).sum())
        black += int((side == 0).sum())

        valid = moves >= 0
        require(valid[:, 0].all(), f"{split}/{tag}: row has no first MultiPV candidate")
        require(not ((~valid[:, :-1]) & valid[:, 1:]).any(),
                f"{split}/{tag}: MultiPV padding is not a contiguous suffix")
        require((moves[~valid] == -1).all(), f"{split}/{tag}: invalid M padding")
        require((probs[~valid] == 0).all(), f"{split}/{tag}: invalid P padding")
        require((scores[~valid] == -1_000_000).all(), f"{split}/{tag}: invalid C padding")
        require((moves[valid] < NUM_MOVE_CLASSES).all(), f"{split}/{tag}: M has out-of-range move class")
        require((moves[:, 0] == y).all(), f"{split}/{tag}: M[:,0] does not match hard label y")
        require(np.allclose(probs.sum(axis=1), 1.0, atol=1e-4, rtol=0.0),
                f"{split}/{tag}: P rows do not sum to one")
        for row_idx, row in enumerate(moves):
            real = row[row >= 0]
            real_scores = scores[row_idx][row >= 0]
            require(len(real) == len(np.unique(real)),
                    f"{split}/{tag} row {row_idx}: duplicate MultiPV candidates")
            require((np.diff(real_scores) <= 0).all(),
                    f"{split}/{tag} row {row_idx}: MultiPV candidate scores are not descending")

        if check_legality:
            for row_idx in range(n):
                board = decode_board(np.asarray(x[row_idx]))
                legal_indices = {move_to_index(move) for move in board.legal_moves}
                require(int(y[row_idx]) in legal_indices,
                        f"{split}/{tag} row {row_idx}: hard label is illegal in reconstructed position")
                for candidate in moves[row_idx]:
                    ci = int(candidate)
                    if ci < 0:
                        break
                    require(ci in legal_indices,
                            f"{split}/{tag} row {row_idx}: MultiPV candidate {ci} is illegal")
        total += n
        print(f"  {split}/{tag}: {n:,} rows PASS")

    require(total == int(manifest["train_positions"] if split == "train" else manifest["validation_positions"]),
            f"{split}: shard total {total:,} differs from manifest")
    require(total > 0 and white > 0 and black > 0,
            f"{split}: must contain positions for both sides")
    white_fraction = white / total
    black_fraction = black / total
    require(min(white_fraction, black_fraction) >= min_side_fraction,
            f"{split}: side distribution below minimum {min_side_fraction:.0%}; "
            f"white={white_fraction:.2%}, black={black_fraction:.2%}")

    recorded = manifest.get("side_to_move_counts", {}).get(split)
    require(isinstance(recorded, dict), f"Manifest missing side_to_move_counts.{split}")
    require(int(recorded.get("white", -1)) == white and int(recorded.get("black", -1)) == black,
            f"{split}: manifest side-to-move counts disagree with saved X shards")
    print(f"{split.upper()} SHARDS: PASS")
    print(f"  Positions: {total:,} across {shard_count} shards")
    print(f"  White to move: {white:,} ({white_fraction:.2%})")
    print(f"  Black to move: {black:,} ({black_fraction:.2%})")
    print(f"  All target arrays, padding, probabilities and{' legality' if check_legality else ''}: PASS")
    return {"positions": total, "white": white, "black": black, "shards": shard_count}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/phase4_engine_20k_multipv4_balanced_sides")
    parser.add_argument("--min-side-fraction", type=float, default=0.25,
                        help="Minimum fraction required for each side in each split (default: 0.25).")
    parser.add_argument("--split-manifest", default="",
                        help="Override the original Phase 2 split manifest path; defaults to manifest.json provenance.")
    parser.add_argument("--skip-legality", action="store_true",
                        help="Skip python-chess legality reconstruction; not recommended for final acceptance.")
    args = parser.parse_args()
    if not 0.0 < args.min_side_fraction < 0.5:
        parser.error("--min-side-fraction must be between 0 and 0.5")

    data_dir = Path(args.data_dir)
    try:
        manifest = load_manifest(data_dir)
        check_game_manifest(manifest, args.split_manifest or None)
        train = audit_split(data_dir, "train", manifest, args.min_side_fraction, not args.skip_legality)
        val = audit_split(data_dir, "val", manifest, args.min_side_fraction, not args.skip_legality)
        grand_total = train["positions"] + val["positions"]
        require(grand_total == int(manifest["positions_accepted"]),
                "Combined train/val shard total differs from manifest positions_accepted")
        require(not (train["white"] + train["black"] != train["positions"]),
                "Train side counts do not sum to train positions")
        require(not (val["white"] + val["black"] != val["positions"]),
                "Validation side counts do not sum to validation positions")
    except (AuditError, OSError, ValueError, KeyError) as exc:
        print(f"\nFAIL: {exc}", file=sys.stderr)
        return 1

    print("\n<VERIFIED>")
    print(f"Dataset: {data_dir.resolve()}")
    print(f"Total positions: {grand_total:,}")
    print("Train and validation game splits: valid and disjoint")
    print("Both sides represented in both splits")
    print("All shards aligned; targets, padding and probabilities valid")
    print("All hard and MultiPV moves legal" if not args.skip_legality else "Legality check SKIPPED")
    print("No dataset or checkpoint files modified")
    print("</VERIFIED>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
