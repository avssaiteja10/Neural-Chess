"""Reconstruct the Phase 2 game split map and verify it against stored X/y shards.

Run from the project root with the project's Python environment:
    python scripts/rebuild_phase2_game_manifest.py

This is a read-only audit of PGNs and existing Phase 2 shards. It writes only a
small manifest to a new output directory after every provenance check passes.
It never modifies PGNs, datasets, checkpoints, or existing manifests.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

import chess
import chess.pgn
import numpy as np

# Ensure `src` resolves when this script is launched by file path on Windows.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chess_core.encoding import ENCODING_VERSION, INPUT_PLANES, NUM_MOVE_CLASSES, encode_board, move_to_index  # noqa: E402


def discover_pgn_files(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"PGN input directory not found: {input_dir}")
    return sorted(
        (p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pgn"),
        key=lambda p: str(p).lower(),
    )


def validate_game(game: chess.pgn.Game) -> tuple[str | None, list[chess.Move], str | None]:
    if game.errors:
        return None, [], "parser_errors"
    variant = game.headers.get("Variant", "Standard").strip().lower()
    if variant not in ("standard", "chess"):
        return None, [], "unsupported_variant"
    result = game.headers.get("Result", "*").strip()
    if result not in ("1-0", "0-1", "1/2-1/2"):
        return None, [], "unknown_result"
    moves = list(game.mainline_moves())
    if not moves:
        return None, [], "empty_game"
    board = game.board()
    if board.chess960:
        return None, [], "unsupported_variant"
    for move in moves:
        if move not in board.legal_moves:
            return None, [], "illegal_mainline"
        board.push(move)
    return result, moves, None


def game_signature(game: chess.pgn.Game, moves: list[chess.Move]) -> str:
    board = game.board()
    digest = hashlib.blake2b(digest_size=16)
    digest.update(board.fen().encode("ascii", errors="ignore"))
    digest.update(b"\0")
    for move in moves:
        digest.update(move.uci().encode("ascii"))
        digest.update(b" ")
    return digest.hexdigest()


class SplitShardVerifier:
    """Compare reconstructed positions in order against an existing split."""

    def __init__(self, split_dir: Path, split: str):
        self.split = split
        x_paths = sorted(split_dir.glob("X_*.npy"))
        y_paths = sorted(split_dir.glob("y_*.npy"))
        x_tags = {p.stem.split("_", 1)[1] for p in x_paths}
        y_tags = {p.stem.split("_", 1)[1] for p in y_paths}
        if not x_paths or x_tags != y_tags:
            raise ValueError(
                f"{split_dir}: X/y shards missing or misaligned; "
                f"X tags={sorted(x_tags)}, y tags={sorted(y_tags)}"
            )
        self.shards: list[tuple[np.ndarray, np.ndarray]] = []
        for xp in x_paths:
            tag = xp.stem.split("_", 1)[1]
            yp = split_dir / f"y_{tag}.npy"
            x = np.load(xp, mmap_mode="r", allow_pickle=False)
            y = np.load(yp, mmap_mode="r", allow_pickle=False)
            if x.ndim != 4 or tuple(x.shape[1:]) != (INPUT_PLANES, 8, 8):
                raise ValueError(f"Unexpected X shape in {xp}: {x.shape}")
            if y.ndim != 1 or len(x) != len(y):
                raise ValueError(f"X/y length mismatch in shard {tag} for {split}")
            self.shards.append((x, y))
        self.shard_index = 0
        self.offset = 0
        self.rows_verified = 0

    def compare(self, xs: np.ndarray, ys: np.ndarray, contexts: list[str]) -> None:
        pos = 0
        while pos < len(xs):
            if self.shard_index >= len(self.shards):
                raise ValueError(
                    f"{self.split}: reconstructed dataset has extra rows; "
                    f"first extra row {self.rows_verified} ({contexts[pos]})"
                )
            actual_x, actual_y = self.shards[self.shard_index]
            available = len(actual_x) - self.offset
            take = min(available, len(xs) - pos)
            expected_x = xs[pos:pos + take]
            expected_y = ys[pos:pos + take]
            stored_x = actual_x[self.offset:self.offset + take]
            stored_y = actual_y[self.offset:self.offset + take]

            if not np.array_equal(expected_x, stored_x):
                mismatch = np.flatnonzero(np.any(expected_x != stored_x, axis=(1, 2, 3)))
                local = int(mismatch[0])
                raise ValueError(
                    f"{self.split}: encoded board differs at dataset row "
                    f"{self.rows_verified + local}; {contexts[pos + local]}"
                )
            if not np.array_equal(expected_y, stored_y):
                mismatch = np.flatnonzero(expected_y != stored_y)
                local = int(mismatch[0])
                raise ValueError(
                    f"{self.split}: move label differs at dataset row "
                    f"{self.rows_verified + local}; {contexts[pos + local]}; "
                    f"reconstructed={int(expected_y[local])}, stored={int(stored_y[local])}"
                )

            pos += take
            self.offset += take
            self.rows_verified += take
            if self.offset == len(actual_x):
                self.shard_index += 1
                self.offset = 0

    def finish(self) -> None:
        if self.shard_index < len(self.shards):
            x, _ = self.shards[self.shard_index]
            remaining = len(x) - self.offset
            for later_x, _ in self.shards[self.shard_index + 1:]:
                remaining += len(later_x)
            if remaining:
                raise ValueError(
                    f"{self.split}: stored dataset has {remaining:,} rows not reproduced; "
                    f"verified {self.rows_verified:,}"
                )


def compare_baseline(rebuilt: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    keys = (
        "parsed_games", "accepted_games", "duplicate_games_skipped",
        "train_games", "validation_games", "train_positions", "validation_positions",
        "seed", "max_games", "deduplicate_exact_games",
    )
    for key in keys:
        if key in baseline and rebuilt.get(key) != baseline.get(key):
            errors.append(f"{key}: rebuilt={rebuilt.get(key)!r}, Phase2 manifest={baseline.get(key)!r}")
    if "input_files" in baseline and rebuilt.get("input_files") != baseline.get("input_files"):
        errors.append(
            f"input_files differ: rebuilt={rebuilt.get('input_files')!r}, "
            f"Phase2 manifest={baseline.get('input_files')!r}"
        )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/processed_phase2_diverse"))
    parser.add_argument("--baseline-manifest", type=Path, default=Path("data/processed_phase2_diverse/manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed_phase2_game_manifest_rebuilt"))
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    dataset_dir = args.dataset_dir.resolve()
    baseline_path = args.baseline_manifest.resolve()
    output_dir = args.output_dir.resolve()

    if not baseline_path.is_file():
        raise SystemExit(f"Phase 2 summary manifest not found: {baseline_path}")
    if output_dir.exists():
        raise SystemExit(
            f"Output already exists: {output_dir}\nChoose a new --output-dir. Nothing was modified."
        )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8-sig"))
    required = ("seed", "validation_fraction_requested", "shard_size", "input_files")
    missing = [key for key in required if key not in baseline]
    if missing:
        raise SystemExit(f"Phase 2 baseline manifest lacks required fields: {missing}")
    if baseline.get("deduplicate_exact_games") is not True:
        raise SystemExit("Expected deduplicate_exact_games=true; cannot safely recreate split mapping.")
    if int(baseline.get("max_games", -1)) != 0:
        raise SystemExit("This recovery script requires the original full-game pass (max_games=0).")

    pgn_paths = discover_pgn_files(input_dir)
    relative_files = [p.relative_to(input_dir).as_posix() for p in pgn_paths]
    if relative_files != baseline["input_files"]:
        raise SystemExit(
            "PGN file list/order differs from the Phase 2 baseline.\n"
            f"Baseline: {baseline['input_files']}\nCurrent:  {relative_files}\n"
            "Do not regenerate the split map from changed inputs."
        )

    shard_size = int(baseline["shard_size"])
    if shard_size < 1:
        raise SystemExit(f"Invalid Phase 2 shard_size: {shard_size}")

    verifiers = {
        split: SplitShardVerifier(dataset_dir / split, split)
        for split in ("train", "val")
    }
    rng = random.Random(int(baseline["seed"]))
    validation_fraction = float(baseline["validation_fraction_requested"])
    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    per_file: dict[str, dict[str, int]] = {}
    skips: Counter[str] = Counter()
    phase_counts: Counter[str] = Counter()
    counts = {
        "parsed_games": 0, "accepted_games": 0, "duplicate_games_skipped": 0,
        "train_games": 0, "validation_games": 0,
        "train_positions": 0, "validation_positions": 0,
    }
    buffers: dict[str, dict[str, list[Any]]] = {
        split: {"x": [], "y": [], "context": []}
        for split in ("train", "val")
    }

    def flush(split: str) -> None:
        buf = buffers[split]
        if not buf["x"]:
            return
        verifiers[split].compare(
            np.stack(buf["x"]).astype(np.uint8, copy=False),
            np.asarray(buf["y"], dtype=np.uint16),
            buf["context"],
        )
        buf["x"].clear()
        buf["y"].clear()
        buf["context"].clear()

    print("Phase 2 provenance reconstruction started (CPU-only, read-only audit)...")
    for pgn_path in pgn_paths:
        relative_name = pgn_path.relative_to(input_dir).as_posix()
        stats = {"parsed_games": 0, "accepted_games": 0, "positions": 0}
        with pgn_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            while True:
                game = chess.pgn.read_game(handle)
                if game is None:
                    break
                counts["parsed_games"] += 1
                stats["parsed_games"] += 1
                result, moves, reason = validate_game(game)
                if reason:
                    skips[reason] += 1
                    continue
                game_id = game_signature(game, moves)
                if game_id in seen:
                    counts["duplicate_games_skipped"] += 1
                    continue
                seen.add(game_id)

                if counts["accepted_games"] == 0:
                    split = "train"
                elif counts["accepted_games"] == 1:
                    split = "val"
                else:
                    split = "val" if rng.random() < validation_fraction else "train"

                game_index = stats["parsed_games"]
                records.append({
                    "game_id": game_id,
                    "source": relative_name,
                    "game_index_in_source": game_index,
                    "split": split,
                    "positions": len(moves),
                    "result": result,
                    "event": game.headers.get("Event", ""),
                    "date": game.headers.get("Date", ""),
                    "white": game.headers.get("White", ""),
                    "black": game.headers.get("Black", ""),
                })

                counts["accepted_games"] += 1
                counts["train_games" if split == "train" else "validation_games"] += 1
                board = game.board()
                for ply, move in enumerate(moves):
                    buf = buffers[split]
                    buf["x"].append(encode_board(board).astype(np.uint8, copy=False))
                    buf["y"].append(move_to_index(move))
                    buf["context"].append(
                        f"{relative_name}, game {game_index}, id={game_id}, ply={ply}"
                    )
                    counts["train_positions" if split == "train" else "validation_positions"] += 1
                    stats["positions"] += 1
                    phase = "opening" if ply < 20 else "middlegame" if ply < 60 else "late_game"
                    phase_counts[phase] += 1
                    board.push(move)
                    if len(buf["x"]) >= shard_size:
                        flush(split)

        per_file[relative_name] = stats
        print(
            f"Processed {relative_name}: parsed={stats['parsed_games']:,}, "
            f"accepted={stats['accepted_games']:,}, positions={stats['positions']:,}"
        )

    flush("train")
    flush("val")
    verifiers["train"].finish()
    verifiers["val"].finish()

    rebuilt = {
        **counts,
        "seed": int(baseline["seed"]),
        "max_games": 0,
        "deduplicate_exact_games": True,
        "input_files": relative_files,
    }
    errors = compare_baseline(rebuilt, baseline)
    if errors:
        print("\nREJECTED: reconstructed split does not match Phase 2 manifest:")
        for error in errors:
            print(f"  - {error}")
        return 3

    if len({r["game_id"] for r in records}) != len(records):
        raise RuntimeError("Duplicate game IDs remain after deduplication.")

    manifest = {
        "dataset_name": "phase2_game_split_manifest_reconstructed_and_verified",
        "schema_version": 1,
        "manifest_only": True,
        "reconstructed_from": str(input_dir),
        "verified_against_dataset": str(dataset_dir),
        "verified_against_summary_manifest": str(baseline_path),
        "game_identity": "blake2b-128 of initial FEN and space-separated UCI mainline moves",
        "seed": int(baseline["seed"]),
        "validation_fraction_requested": validation_fraction,
        "max_games": 0,
        "deduplicate_exact_games": True,
        "parsed_games": counts["parsed_games"],
        "accepted_games": counts["accepted_games"],
        "duplicate_games_skipped": counts["duplicate_games_skipped"],
        "skipped_games_by_reason": dict(skips),
        "train_games": counts["train_games"],
        "validation_games": counts["validation_games"],
        "train_positions": counts["train_positions"],
        "validation_positions": counts["validation_positions"],
        "positions_by_game_stage": dict(phase_counts),
        "per_file": per_file,
        "input_files": relative_files,
        "games": records,
        "verification": {
            "baseline_counts_match": True,
            "train_rows_verified_exactly": verifiers["train"].rows_verified,
            "validation_rows_verified_exactly": verifiers["val"].rows_verified,
            "features_and_move_labels_match_existing_phase2_shards": True,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    temp = output_dir / "manifest.json.tmp"
    final = output_dir / "manifest.json"
    temp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(final)

    print("\n<VERIFIED>")
    print(f"Parsed games: {counts['parsed_games']:,}")
    print(f"Accepted unique games: {counts['accepted_games']:,}")
    print(f"Train games/positions: {counts['train_games']:,} / {counts['train_positions']:,}")
    print(f"Validation games/positions: {counts['validation_games']:,} / {counts['validation_positions']:,}")
    print(f"Exact train rows matched: {verifiers['train'].rows_verified:,}")
    print(f"Exact validation rows matched: {verifiers['val'].rows_verified:,}")
    print(f"Verified split manifest: {final}")
    print("Use this file as --split-manifest for the next annotation run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
