"""Build a reproducible, game-split PGN dataset for policy learning.

Default output is data/processed_phase2 so existing datasets are preserved.
Run from the project root:

    python -m src.data.prepare_dataset --input-dir data/raw

Every legal mainline move in every accepted completed standard game becomes
one supervised policy example. Complete games are assigned wholly to train or
validation. X/y are used by policy training; z is retained for later value work.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np

from src.chess_core.encoding import (
    ENCODING_VERSION,
    INPUT_PLANES,
    NUM_MOVE_CLASSES,
    encode_board,
    move_to_index,
)

from src.training.eta import format_duration, format_progress_eta


def value_target(result: str, side_to_move: bool) -> float:
    """Final game result from the perspective of the player to move."""
    if result == "1/2-1/2":
        return 0.0
    if result not in ("1-0", "0-1"):
        raise ValueError(f"Unsupported game result: {result!r}")
    white_won = result == "1-0"
    return 1.0 if white_won == (side_to_move == chess.WHITE) else -1.0


def discover_pgn_files(input_dir: str | Path) -> list[Path]:
    """Find .pgn files recursively, case-insensitively and deterministically."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"PGN input directory does not exist: {root.resolve()}")
    return sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".pgn"),
        key=lambda path: str(path).lower(),
    )


def validate_game(game: chess.pgn.Game) -> tuple[str | None, list[chess.Move], str | None]:
    """Return (result, mainline moves, skip reason) for a valid standard game."""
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


class ShardWriter:
    """Write aligned X/y/z NumPy shards with bounded memory usage."""

    def __init__(self, output_dir: Path, shard_size: int):
        self.output_dir = output_dir
        self.shard_size = shard_size
        self.x_buffer: list[np.ndarray] = []
        self.y_buffer: list[int] = []
        self.z_buffer: list[float] = []
        self.shard_number = 0
        self.total = 0
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def add(self, features: np.ndarray, move_index: int, value: float) -> None:
        if not 0 <= int(move_index) < NUM_MOVE_CLASSES:
            raise ValueError(f"Move label outside policy class range: {move_index}")
        self.x_buffer.append(np.asarray(features, dtype=np.uint8))
        self.y_buffer.append(int(move_index))
        self.z_buffer.append(float(value))
        self.total += 1
        if len(self.x_buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.x_buffer:
            return
        tag = f"{self.shard_number:05d}"
        np.save(
            self.output_dir / f"X_{tag}.npy",
            np.stack(self.x_buffer).astype(np.uint8, copy=False),
            allow_pickle=False,
        )
        np.save(
            self.output_dir / f"y_{tag}.npy",
            np.asarray(self.y_buffer, dtype=np.uint16),
            allow_pickle=False,
        )
        np.save(
            self.output_dir / f"z_{tag}.npy",
            np.asarray(self.z_buffer, dtype=np.float32),
            allow_pickle=False,
        )
        self.shard_number += 1
        self.x_buffer.clear()
        self.y_buffer.clear()
        self.z_buffer.clear()

    def close(self) -> None:
        self.flush()


def game_signature(game: chess.pgn.Game, moves: list[chess.Move]) -> str:
    """Hash start position plus UCI mainline, independent of player headers."""
    board = game.board()
    digest = hashlib.blake2b(digest_size=16)
    digest.update(board.fen().encode("ascii", errors="ignore"))
    digest.update(b"\0")
    for move in moves:
        digest.update(move.uci().encode("ascii"))
        digest.update(b" ")
    return digest.hexdigest()


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _promote_staging(staging_dir: Path, output_dir: Path) -> None:
    """Replace output only after the complete new dataset has been written."""
    backup_dir = output_dir.with_name(output_dir.name + ".previous")
    if backup_dir.exists():
        shutil.rmtree(backup_dir)

    moved_old = False
    try:
        if output_dir.exists():
            output_dir.rename(backup_dir)
            moved_old = True
        staging_dir.rename(output_dir)
    except Exception:
        if moved_old and backup_dir.exists() and not output_dir.exists():
            backup_dir.rename(output_dir)
        raise
    else:
        if backup_dir.exists():
            shutil.rmtree(backup_dir)


def prepare_dataset(
    input_dir: str | Path = "data/raw",
    output_dir: str | Path = "data/processed_phase2",
    validation_fraction: float = 0.10,
    shard_size: int = 5000,
    max_games: int = 0,
    seed: int = 42,
    overwrite: bool = False,
    deduplicate: bool = True,
    manifest_only: bool = False,
) -> dict[str, Any]:
    """Prepare dataset and return manifest statistics."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if shard_size < 1:
        raise ValueError("shard_size must be at least 1")
    if max_games < 0:
        raise ValueError("max_games cannot be negative")

    input_root = Path(input_dir).resolve()
    output_path = Path(output_dir).resolve()
    # Prevent an output path from replacing or being created inside the source PGN tree.
    try:
        output_path.relative_to(input_root)
        output_inside_input = True
    except ValueError:
        output_inside_input = False
    try:
        input_root.relative_to(output_path)
        output_is_parent_of_input = True
    except ValueError:
        output_is_parent_of_input = False
    if output_inside_input or output_is_parent_of_input or output_path == input_root:
        raise ValueError("Output directory must be separate from the PGN input directory.")

    pgn_paths = discover_pgn_files(input_root)
    if not pgn_paths:
        raise FileNotFoundError(f"No PGN files found under {input_root}")

    if output_path.exists() and any(output_path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_path}. "
            "Choose another --output-dir or pass --overwrite to replace it."
        )

    staging_dir = output_path.with_name(output_path.name + ".building")
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    writers = None if manifest_only else {
        "train": ShardWriter(staging_dir / "train", shard_size),
        "val": ShardWriter(staging_dir / "val", shard_size),
    }
    position_counts = {"train": 0, "val": 0}

    rng = random.Random(seed)
    seen_games: set[str] = set()
    parsed_games = 0
    accepted_games = 0
    duplicate_games = 0
    train_games = 0
    val_games = 0
    skip_reasons: Counter[str] = Counter()
    per_file: dict[str, dict[str, int]] = {}
    phase_counts: Counter[str] = Counter()
    game_records: list[dict[str, Any]] = []

    try:
        start_time = time.monotonic()
        total_bytes = max(1, sum(path.stat().st_size for path in pgn_paths))
        bytes_before_file = 0
        for pgn_path in pgn_paths:
            relative_name = str(pgn_path.relative_to(input_root))
            file_stats = {"parsed_games": 0, "accepted_games": 0, "positions": 0}
            print(f"Reading {relative_name} ...")

            with pgn_path.open("r", encoding="utf-8-sig", errors="replace") as pgn_file:
                while True:
                    if max_games and parsed_games >= max_games:
                        break
                    game = chess.pgn.read_game(pgn_file)
                    if game is None:
                        break

                    parsed_games += 1
                    file_stats["parsed_games"] += 1
                    if parsed_games % 500 == 0:
                        try:
                            position = pgn_file.buffer.tell()
                        except (AttributeError, OSError, ValueError):
                            position = 0
                        print(
                            f"Parsed {parsed_games:,} games | "
                            + format_progress_eta(
                                time.monotonic() - start_time,
                                bytes_before_file + position,
                                total_bytes,
                            ),
                            flush=True,
                        )

                    result, moves, skip_reason = validate_game(game)
                    if skip_reason:
                        skip_reasons[skip_reason] += 1
                        continue

                    signature = game_signature(game, moves)
                    if deduplicate and signature in seen_games:
                        duplicate_games += 1
                        continue
                    if deduplicate:
                        seen_games.add(signature)

                    # Guarantee both splits receive at least one complete game.
                    if accepted_games == 0:
                        split = "train"
                    elif accepted_games == 1:
                        split = "val"
                    else:
                        split = "val" if rng.random() < validation_fraction else "train"

                    game_records.append(
                        {
                            "game_id": signature,
                            "source": relative_name,
                            "game_index_in_source": file_stats["parsed_games"],
                            "split": split,
                            "positions": len(moves),
                            "result": result,
                            "event": game.headers.get("Event", ""),
                            "date": game.headers.get("Date", ""),
                            "white": game.headers.get("White", ""),
                            "black": game.headers.get("Black", ""),
                        }
                    )

                    writer = writers[split] if writers is not None else None
                    board = game.board()
                    for ply, move in enumerate(moves):
                        if writer is not None:
                            writer.add(
                                encode_board(board),
                                move_to_index(move),
                                value_target(result, board.turn),
                            )
                        position_counts[split] += 1
                        phase = "opening" if ply < 20 else "middlegame" if ply < 60 else "late_game"
                        phase_counts[phase] += 1
                        board.push(move)

                    accepted_games += 1
                    file_stats["accepted_games"] += 1
                    file_stats["positions"] += len(moves)
                    if split == "train":
                        train_games += 1
                    else:
                        val_games += 1

                if max_games and parsed_games >= max_games:
                    per_file[relative_name] = file_stats
                    break

            per_file[relative_name] = file_stats
            bytes_before_file += pgn_path.stat().st_size

        if writers is not None:
            for writer in writers.values():
                writer.close()

        if position_counts["train"] == 0 or position_counts["val"] == 0:
            raise RuntimeError(
                "Dataset generation produced an empty train or validation split. "
                "Add more valid completed games."
            )

        manifest: dict[str, Any] = {
            "dataset_name": "chess_policy_historical_pgn",
            "schema_version": 3,
            "game_identity": (
                "blake2b-128 of initial FEN and space-separated UCI mainline moves"
            ),
            "encoding_version": ENCODING_VERSION,
            "input_planes": INPUT_PLANES,
            "num_move_classes": NUM_MOVE_CLASSES,
            "input_root": str(input_root),
            "input_files": [str(path.relative_to(input_root)) for path in pgn_paths],
            "validation_fraction_requested": validation_fraction,
            "seed": seed,
            "shard_size": shard_size,
            "max_games": max_games,
            "deduplicate_exact_games": deduplicate,
            "parsed_games": parsed_games,
            "accepted_games": accepted_games,
            "duplicate_games_skipped": duplicate_games,
            "skipped_games_by_reason": dict(skip_reasons),
            "train_games": train_games,
            "validation_games": val_games,
            "train_positions": position_counts["train"],
            "validation_positions": position_counts["val"],
            "manifest_only": manifest_only,
            "positions_by_game_stage": dict(phase_counts),
            "per_file": per_file,
            "games": game_records,
            "game_split_manifest": (
                "Each accepted unique game's stable game_id and assigned train/val split "
                "are recorded in games[]. This mapping can be reused by Phase 4 annotation."
            ),
            "policy_target": "recorded mainline move",
            "value_target": "final game result from side-to-move perspective; retained for later phase",
        }
        _write_manifest(staging_dir / "manifest.json", manifest)
        _promote_staging(staging_dir, output_path)

    except Exception:
        # Preserve the staging directory for inspection if generation fails.
        raise

    print("\nHistorical dataset preparation complete")
    print(f"Elapsed: {format_duration(time.monotonic() - start_time)}")
    print(f"PGN files: {len(pgn_paths)}")
    print(f"Parsed games: {parsed_games:,}")
    print(f"Accepted games: {accepted_games:,}")
    print(f"Duplicate games skipped: {duplicate_games:,}")
    print(f"Skipped reasons: {dict(skip_reasons)}")
    print(f"Training games: {train_games:,}")
    print(f"Validation games: {val_games:,}")
    print(f"Training positions: {position_counts['train']:,}")
    print(f"Validation positions: {position_counts['val']:,}")
    if manifest_only:
        print("Manifest-only mode: no X/y/z dataset shards were written.")
    print(f"Saved manifest: {output_path / 'manifest.json'}")
    print(f"Output: {output_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare all moves from historical standard-chess PGN games."
    )
    parser.add_argument("--input-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed_phase2")
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--max-games", type=int, default=0, help="0 means all parsed games")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Replace the selected output directory after a successful build")
    parser.add_argument("--no-deduplicate", action="store_true", help="Keep exact duplicate games")
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Record game IDs and their deterministic splits without writing X/y/z position shards.",
    )
    args = parser.parse_args()

    if args.max_games < 0:
        raise SystemExit("--max-games cannot be negative")

    try:
        prepare_dataset(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            validation_fraction=args.validation_fraction,
            shard_size=args.shard_size,
            max_games=args.max_games,
            seed=args.seed,
            overwrite=args.overwrite,
            deduplicate=not args.no_deduplicate,
            manifest_only=args.manifest_only,
        )
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
