"""Create a source-balanced, game-split Stockfish best-move dataset.

The input PGNs are indexed in a round-robin pass so that a global pilot limit
cannot be consumed by the first alphabetically sorted file. Complete games are
assigned deterministically to train or validation within each source. Position
budgets are then allocated across every non-empty source/split bucket, and
selected games are analysed in a second pass.

Output:
    <output>/train/{X,y,z,M,C,P}_NNNNN.npy
    <output>/val/{X,y,z,M,C,P}_NNNNN.npy
    <output>/manifest.json

X is the encoded board, y is Stockfish's top-ranked legal move class, and z is
tanh(best-line centipawns / value_scale) from the side-to-move perspective.
M/C/P store top-K legal candidate move classes, root centipawn scores, and
score-derived soft target weights. P is a relative ranking target, not a
calibrated move probability.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import zlib
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
import numpy as np

from src.chess_core.encoding import (
    ENCODING_VERSION,
    INPUT_PLANES,
    NUM_MOVE_CLASSES,
    encode_board,
    move_to_index,
)


def _atomic_numpy_save(path: Path, array: np.ndarray) -> None:
    """Write a NumPy array atomically so interrupted writes do not look complete."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as file_handle:
            np.save(file_handle, array, allow_pickle=False)
            file_handle.flush()
            os.fsync(file_handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json_save(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8-sig",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


class ShardWriter:
    """Write aligned X/y/z shards without silently deleting prior data."""

    def __init__(self, output_dir: str | Path, shard_size: int, candidate_count: int):
        if shard_size < 1:
            raise ValueError("shard_size must be positive")
        if candidate_count < 1:
            raise ValueError("candidate_count must be positive")

        self.output_dir = Path(output_dir)
        self.shard_size = int(shard_size)
        self.candidate_count = int(candidate_count)
        self.x_buffer: list[np.ndarray] = []
        self.y_buffer: list[int] = []
        self.z_buffer: list[float] = []
        self.m_buffer: list[np.ndarray] = []
        self.c_buffer: list[np.ndarray] = []
        self.p_buffer: list[np.ndarray] = []
        self.shard_number = 0
        self.total = 0
        self.shard_counts: list[int] = []
        self.side_to_move_counts = {"white": 0, "black": 0}

        self.output_dir.mkdir(parents=True, exist_ok=True)
        existing = [
            path
            for pattern in ("X_*.npy", "y_*.npy", "z_*.npy", "M_*.npy", "C_*.npy", "P_*.npy")
            for path in self.output_dir.glob(pattern)
        ]
        if existing:
            raise FileExistsError(
                f"Generated shards already exist in {self.output_dir}. "
                "Choose a new output directory or rerun with --overwrite."
            )

    def add(
        self,
        features: np.ndarray,
        move_index: int,
        value: float,
        candidate_moves: list[int],
        candidate_scores_cp: list[int],
        candidate_probabilities: list[float],
    ) -> None:
        features = np.asarray(features)
        if features.shape != (INPUT_PLANES, 8, 8):
            raise ValueError(
                f"Expected feature shape {(INPUT_PLANES, 8, 8)}, got {features.shape}."
            )
        if not 0 <= int(move_index) < NUM_MOVE_CLASSES:
            raise ValueError(f"Move index outside [0, {NUM_MOVE_CLASSES - 1}].")
        if not math.isfinite(float(value)) or not -1.000001 <= float(value) <= 1.000001:
            raise ValueError("Scaled engine value must be finite and in [-1, 1].")
        if not (
            len(candidate_moves) == len(candidate_scores_cp) == len(candidate_probabilities)
            and 1 <= len(candidate_moves) <= self.candidate_count
        ):
            raise ValueError("Candidate moves, scores and probabilities must align and be non-empty.")
        if int(candidate_moves[0]) != int(move_index):
            raise ValueError("The first MultiPV candidate must match the hard top-move label.")
        if len(set(int(item) for item in candidate_moves)) != len(candidate_moves):
            raise ValueError("MultiPV candidate moves must be unique.")
        if any(not 0 <= int(item) < NUM_MOVE_CLASSES for item in candidate_moves):
            raise ValueError("A MultiPV candidate move is outside the policy class range.")
        probs = np.asarray(candidate_probabilities, dtype=np.float64)
        if not np.isfinite(probs).all() or (probs < 0).any() or not np.isclose(probs.sum(), 1.0, atol=1e-5):
            raise ValueError("Candidate target probabilities must be finite, non-negative and sum to one.")

        padded_moves = np.full(self.candidate_count, -1, dtype=np.int32)
        padded_scores = np.full(self.candidate_count, -1_000_000, dtype=np.int32)
        padded_probs = np.zeros(self.candidate_count, dtype=np.float32)
        count = len(candidate_moves)
        padded_moves[:count] = np.asarray(candidate_moves, dtype=np.int32)
        padded_scores[:count] = np.asarray(candidate_scores_cp, dtype=np.int32)
        padded_probs[:count] = probs.astype(np.float32)

        side_plane = np.asarray(features[12])
        if not np.isfinite(side_plane).all() or not np.allclose(
            side_plane, side_plane[0, 0]
        ):
            raise ValueError("Side-to-move plane must be finite and constant across the board.")
        side_value = float(side_plane[0, 0])
        if side_value not in (0.0, 1.0):
            raise ValueError("Side-to-move plane must encode Black=0 or White=1.")

        self.x_buffer.append(features.astype(np.uint8, copy=True))
        self.y_buffer.append(int(move_index))
        self.z_buffer.append(float(value))
        self.m_buffer.append(padded_moves)
        self.c_buffer.append(padded_scores)
        self.p_buffer.append(padded_probs)
        side_to_move = "white" if side_value == 1.0 else "black"
        self.side_to_move_counts[side_to_move] += 1
        self.total += 1

        if len(self.x_buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.x_buffer:
            return

        tag = f"{self.shard_number:05d}"
        x = np.stack(self.x_buffer).astype(np.uint8, copy=False)
        y = np.asarray(self.y_buffer, dtype=np.uint16)
        z = np.asarray(self.z_buffer, dtype=np.float32)
        m = np.stack(self.m_buffer).astype(np.int32, copy=False)
        c = np.stack(self.c_buffer).astype(np.int32, copy=False)
        p = np.stack(self.p_buffer).astype(np.float32, copy=False)

        if not (len(x) == len(y) == len(z) == len(m) == len(c) == len(p)):
            raise RuntimeError("Internal X/y/z/M/C/P shard alignment failure.")

        _atomic_numpy_save(self.output_dir / f"X_{tag}.npy", x)
        _atomic_numpy_save(self.output_dir / f"y_{tag}.npy", y)
        _atomic_numpy_save(self.output_dir / f"z_{tag}.npy", z)
        _atomic_numpy_save(self.output_dir / f"M_{tag}.npy", m)
        _atomic_numpy_save(self.output_dir / f"C_{tag}.npy", c)
        _atomic_numpy_save(self.output_dir / f"P_{tag}.npy", p)

        self.shard_counts.append(len(x))
        self.shard_number += 1
        self.x_buffer.clear()
        self.y_buffer.clear()
        self.z_buffer.clear()
        self.m_buffer.clear()
        self.c_buffer.clear()
        self.p_buffer.clear()

    def close(self) -> None:
        self.flush()


def engine_score_cp(info: dict[str, Any], perspective: chess.Color) -> int:
    """Return a centipawn score from ``perspective``; mate is capped at 10,000."""
    score_object = info.get("score")
    if score_object is None:
        raise ValueError("Stockfish info did not contain a score.")
    score = score_object.pov(perspective).score(mate_score=10000)
    return int(score if score is not None else 0)


def configure_engine(engine: chess.engine.SimpleEngine, threads: int, hash_mb: int) -> None:
    """Set resource options only when the selected engine supports them."""
    settings: dict[str, int] = {}
    if "Threads" in engine.options:
        settings["Threads"] = threads
    if "Hash" in engine.options:
        settings["Hash"] = hash_mb
    if settings:
        engine.configure(settings)


def prepare_output_directory(output_dir: Path, overwrite: bool) -> None:
    """Protect existing annotation data; overwrite only on explicit request."""
    generated_paths = [
        output_dir / "train",
        output_dir / "val",
        output_dir / "manifest.json",
    ]
    has_generated_data = any(path.exists() for path in generated_paths)

    if has_generated_data and not overwrite:
        raise FileExistsError(
            f"Phase 4 output already exists: {output_dir}. "
            "Use a new output directory or pass --overwrite to replace its "
            "train/val folders and manifest."
        )

    if overwrite:
        for path in generated_paths:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()

    output_dir.mkdir(parents=True, exist_ok=True)


def _validated_mainline(game: chess.pgn.Game) -> list[chess.Move] | None:
    """Apply the same acceptance rules as Phase 2 dataset preparation."""
    if game.errors:
        return None

    variant = game.headers.get("Variant", "Standard").strip().lower()
    if variant not in ("standard", "chess"):
        return None

    result = game.headers.get("Result", "*").strip()
    if result not in ("1-0", "0-1", "1/2-1/2"):
        return None

    moves = list(game.mainline_moves())
    if not moves:
        return None

    board = game.board()
    if board.chess960:
        return None

    for move in moves:
        if move not in board.legal_moves:
            return None
        board.push(move)

    return moves


def game_signature(game: chess.pgn.Game, moves: list[chess.Move]) -> str:
    """Stable identity shared with prepare_dataset.py."""
    board = game.board()
    import hashlib

    digest = hashlib.blake2b(digest_size=16)
    digest.update(board.fen().encode("ascii", errors="ignore"))
    digest.update(b"\0") 
    for move in moves:
        digest.update(move.uci().encode("ascii"))
        digest.update(b" ")
    return digest.hexdigest()


def load_game_split_manifest(path: str | Path) -> dict[str, str]:
    """Load stable game_id -> train/val assignments from Phase 2 manifest.json."""
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    games = payload.get("games")
    if not isinstance(games, list):
        raise ValueError(
            f"{manifest_path} does not contain games[]. Rebuild Phase 2 metadata "
            "with the Phase 4C v4 prepare_dataset.py before reusing its splits."
        )

    mapping: dict[str, str] = {}
    for record in games:
        if not isinstance(record, dict):
            continue
        game_id = record.get("game_id")
        split = record.get("split")
        if not isinstance(game_id, str) or split not in ("train", "val"):
            raise ValueError(f"Invalid game split record in {manifest_path}: {record!r}")
        previous = mapping.get(game_id)
        if previous is not None and previous != split:
            raise ValueError(f"Conflicting split assignments for game_id={game_id}.")
        mapping[game_id] = split

    if not mapping:
        raise ValueError(f"No game split records found in {manifest_path}.")
    return mapping


def candidate_target_probabilities(
    scores_cp: list[int],
    temperature_cp: float,
) -> list[float]:
    """Convert relative MultiPV root scores into a normalized ranking target.

    These are relative preferences among the returned candidate moves, not
    calibrated move probabilities or win probabilities.
    """
    if not scores_cp:
        raise ValueError("At least one MultiPV score is required.")
    if not math.isfinite(float(temperature_cp)) or temperature_cp <= 0:
        raise ValueError("MultiPV target temperature must be finite and positive.")
    scores = np.asarray(scores_cp, dtype=np.float64)
    logits = (scores - scores.max()) / float(temperature_cp)
    weights = np.exp(logits)
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Could not normalize MultiPV candidate scores.")
    return (weights / total).astype(np.float64).tolist()


def _count_sample_positions(
    game: chess.pgn.Game,
    moves: list[chess.Move],
    sample_every_plies: int,
) -> int:
    """Count positions that the annotation pass can sample from this game."""
    board = game.board()
    count = 0
    for ply, move in enumerate(moves):
        if ply % sample_every_plies == 0 and not board.is_game_over(claim_draw=False):
            count += 1
        board.push(move)
    return count


@dataclass
class GameRecord:
    """Small index record; PGN game trees are not retained in memory."""

    source: str
    game_index: int
    game_id: str
    sample_positions: int
    split: str = ""


def _source_seed(seed: int, source: str, suffix: str = "") -> int:
    payload = f"{source}|{suffix}".encode("utf-8")
    return (int(seed) + zlib.crc32(payload)) & 0xFFFFFFFF


def _index_pgn_collection(
    pgn_paths: list[Path],
    input_dir: Path,
    max_games: int,
    sample_every_plies: int,
    game_splits: dict[str, str] | None = None,
) -> tuple[dict[str, list[GameRecord]], dict[str, dict[str, int]], int, int, int]:
    """Index valid games in round-robin source order.

    ``max_games`` remains a global parsed-game limit, but it is consumed in a
    round-robin manner across files instead of exhausting the first file.
    Only compact metadata is retained; each PGN is reopened for annotation.
    """
    records_by_source: dict[str, list[GameRecord]] = {}
    per_file: dict[str, dict[str, int]] = {}
    parsed_games = 0
    valid_games = 0
    skipped_games = 0
    seen_game_ids: set[str] = set()

    relative_paths = [path.relative_to(input_dir).as_posix() for path in pgn_paths]
    for source in relative_paths:
        records_by_source[source] = []
        per_file[source] = {
            "parsed_games": 0,
            "valid_games": 0,
            "skipped_games": 0,
            "available_sampled_positions": 0,
            "duplicate_games_skipped": 0,
            "not_in_split_manifest": 0,
        }

    active = [True] * len(pgn_paths)
    game_indices = [0] * len(pgn_paths)

    with ExitStack() as stack:
        handles = [
            stack.enter_context(path.open("r", encoding="utf-8-sig", errors="replace"))
            for path in pgn_paths
        ]

        while any(active):
            progressed = False
            for file_index, handle in enumerate(handles):
                if not active[file_index]:
                    continue
                if max_games and parsed_games >= max_games:
                    break

                game = chess.pgn.read_game(handle)
                if game is None:
                    active[file_index] = False
                    continue

                progressed = True
                parsed_games += 1
                game_indices[file_index] += 1
                source = relative_paths[file_index]
                per_file[source]["parsed_games"] += 1

                moves = _validated_mainline(game)
                if moves is None:
                    skipped_games += 1
                    per_file[source]["skipped_games"] += 1
                    continue

                valid_games += 1
                per_file[source]["valid_games"] += 1
                game_id = game_signature(game, moves)
                if game_id in seen_game_ids:
                    per_file[source]["duplicate_games_skipped"] += 1
                    continue
                seen_game_ids.add(game_id)

                if game_splits is not None:
                    assigned_split = game_splits.get(game_id)
                    if assigned_split not in ("train", "val"):
                        per_file[source]["not_in_split_manifest"] += 1
                        continue
                else:
                    assigned_split = ""

                sample_count = _count_sample_positions(game, moves, sample_every_plies)
                if sample_count > 0:
                    records_by_source[source].append(
                        GameRecord(
                            source=source,
                            game_index=game_indices[file_index],
                            game_id=game_id,
                            sample_positions=sample_count,
                            split=assigned_split,
                        )
                    )
                    per_file[source]["available_sampled_positions"] += sample_count

            if max_games and parsed_games >= max_games:
                break
            if not progressed and not any(active):
                break

    return records_by_source, per_file, parsed_games, valid_games, skipped_games


def _assign_game_splits(
    records_by_source: dict[str, list[GameRecord]],
    validation_fraction: float,
    seed: int,
) -> None:
    """Assign complete games deterministically, stratified within each PGN source."""
    for source in sorted(records_by_source):
        records = list(records_by_source[source])
        local_rng = random.Random(_source_seed(seed, source, "split"))
        local_rng.shuffle(records)

        if len(records) >= 2:
            validation_games = int(math.floor(len(records) * validation_fraction + 0.5))
            validation_games = max(1, min(len(records) - 1, validation_games))
        else:
            validation_games = 0

        validation_ids = {record.game_index for record in records[:validation_games]}
        for record in records_by_source[source]:
            record.split = "val" if record.game_index in validation_ids else "train"

    all_records = [record for values in records_by_source.values() for record in values]
    if len(all_records) >= 2 and not any(record.split == "val" for record in all_records):
        # If every source has only one usable game, reserve one whole game for val.
        max(all_records, key=lambda record: (record.sample_positions, record.source)).split = "val"
    if len(all_records) >= 2 and not any(record.split == "train" for record in all_records):
        min(all_records, key=lambda record: (record.sample_positions, record.source)).split = "train"


def _allocate_position_quotas(
    capacities: dict[tuple[str, str], int],
    max_positions: int,
) -> dict[tuple[str, str], int]:
    """Allocate a global analysis budget proportionally across source/split buckets.

    If the budget is large enough, every non-empty source/split bucket receives
    at least one position. The remaining budget is distributed proportionally
    to each bucket's remaining available positions using largest remainders.
    """
    positive = {key: int(value) for key, value in capacities.items() if int(value) > 0}
    if not positive:
        return {}

    available = sum(positive.values())
    target = available if max_positions == 0 else min(int(max_positions), available)
    quotas = {key: 0 for key in positive}
    if target == available:
        return dict(positive)

    ordered_keys = sorted(positive)
    if target >= len(ordered_keys):
        for key in ordered_keys:
            quotas[key] = 1
        remaining = target - len(ordered_keys)
    else:
        # A very small budget cannot cover every bucket; prioritize source
        # diversity by selecting the largest available buckets first.
        chosen = sorted(ordered_keys, key=lambda key: (-positive[key], key))[:target]
        for key in chosen:
            quotas[key] = 1
        return quotas

    remaining_capacity = {key: positive[key] - quotas[key] for key in ordered_keys}
    denominator = sum(remaining_capacity.values())
    if remaining <= 0 or denominator <= 0:
        return quotas

    exact_shares = {
        key: remaining * remaining_capacity[key] / denominator
        for key in ordered_keys
    }
    for key in ordered_keys:
        add = min(remaining_capacity[key], int(math.floor(exact_shares[key])))
        quotas[key] += add

    unassigned = target - sum(quotas.values())
    remainder_order = sorted(
        ordered_keys,
        key=lambda key: (-(exact_shares[key] - math.floor(exact_shares[key])), key),
    )
    for key in remainder_order:
        if unassigned <= 0:
            break
        if quotas[key] < positive[key]:
            quotas[key] += 1
            unassigned -= 1

    if unassigned:
        # Defensive capacity-aware fallback; should only be needed for unusual
        # integer/capacity combinations.
        for key in ordered_keys:
            while unassigned and quotas[key] < positive[key]:
                quotas[key] += 1
                unassigned -= 1

    if sum(quotas.values()) != target:
        raise RuntimeError("Could not allocate the requested Stockfish position budget.")
    return quotas


def _select_game_position_quotas(
    records_by_source: dict[str, list[GameRecord]],
    position_quotas: dict[tuple[str, str], int],
    seed: int,
) -> dict[str, dict[int, tuple[str, int, str]]]:
    """Choose complete games and a bounded number of sampled positions per game."""
    selected: dict[str, dict[int, tuple[str, int, str]]] = {
        source: {} for source in records_by_source
    }

    for (source, split), quota in sorted(position_quotas.items()):
        remaining = int(quota)
        candidates = [
            record
            for record in records_by_source[source]
            if record.split == split and record.sample_positions > 0
        ]
        local_rng = random.Random(_source_seed(seed, source, f"select-{split}"))
        local_rng.shuffle(candidates)

        for record in candidates:
            if remaining <= 0:
                break
            take = min(record.sample_positions, remaining)
            if take > 0:
                selected[source][record.game_index] = (split, take, record.game_id)
                remaining -= take

        if remaining:
            raise RuntimeError(
                f"Could not fulfil {split} quota for {source}: "
                f"{remaining} positions remain unallocated."
            )

    return selected


def _engine_identity(engine: chess.engine.SimpleEngine) -> dict[str, str]:
    raw_identity = getattr(engine, "id", {}) or {}
    if not isinstance(raw_identity, dict):
        return {"name": str(raw_identity)}
    return {str(key): str(value) for key, value in raw_identity.items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Annotate balanced, sampled PGN positions with Stockfish best moves."
    )
    parser.add_argument("--input-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/phase4_engine_pilot")
    parser.add_argument(
        "--engine-path",
        default=os.environ.get("STOCKFISH_PATH", "stockfish"),
        help="Stockfish executable path, or set the STOCKFISH_PATH environment variable.",
    )
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--hash-mb", type=int, default=256)
    parser.add_argument("--multipv", type=int, default=4)
    parser.add_argument(
        "--candidate-temperature-cp",
        type=float,
        default=100.0,
        help="Soft-target temperature in centipawns for relative MultiPV score preferences.",
    )
    parser.add_argument(
        "--split-manifest",
        default="",
        help=(
            "Optional Phase 2 manifest.json containing games[]. Reuses its exact "
            "train/val game assignments instead of creating independent splits."
        ),
    )
    parser.add_argument(
        "--sample-every-plies",
        type=int,
        default=5,
        help="Odd ply interval alternates sampled positions between White and Black to move.",
    )
    parser.add_argument("--max-games", type=int, default=0)
    parser.add_argument(
        "--max-positions",
        type=int,
        default=500,
        help="Maximum positions sent to Stockfish across all sources; 0 means unlimited.",
    )
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument(
        "--min-gap-cp",
        type=int,
        default=0,
        help="Discard positions where MultiPV best-vs-second gap is smaller. 0 keeps all valid best moves.",
    )
    parser.add_argument(
        "--value-scale",
        type=float,
        default=600.0,
        help="Map side-to-move Stockfish cp to z target with tanh(cp / scale).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.depth < 1 or args.threads < 1 or args.hash_mb < 1 or args.multipv < 1:
        raise SystemExit("Depth, threads, hash size and MultiPV must be positive.")
    if args.sample_every_plies < 1 or args.shard_size < 1:
        raise SystemExit("Sampling interval and shard size must be positive.")
    if args.sample_every_plies % 2 == 0:
        raise SystemExit(
            "--sample-every-plies must be odd. Even intervals preserve the same "
            "side-to-move parity and can exclude every Black-to-move position."
        )
    if args.max_positions < 0 or args.max_games < 0 or args.min_gap_cp < 0:
        raise SystemExit("Maximum counts and score gap cannot be negative.")
    if args.value_scale <= 0:
        raise SystemExit("--value-scale must be positive.")
    if args.candidate_temperature_cp <= 0:
        raise SystemExit("--candidate-temperature-cp must be positive.")
    if not 0 < args.validation_fraction < 1:
        raise SystemExit("Validation fraction must be between 0 and 1.")

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_dir.resolve()}")
    pgn_paths = sorted(input_dir.rglob("*.pgn"))
    if not pgn_paths:
        raise SystemExit(f"No PGN files found under {input_dir.resolve()}.")

    game_splits = load_game_split_manifest(args.split_manifest) if args.split_manifest else None

    print("Indexing PGN games in round-robin source order...")
    (
        records_by_source,
        per_file,
        parsed_games,
        valid_games,
        skipped_games,
    ) = _index_pgn_collection(
        pgn_paths,
        input_dir,
        args.max_games,
        args.sample_every_plies,
        game_splits=game_splits,
    )

    total_available = sum(
        record.sample_positions
        for records in records_by_source.values()
        for record in records
    )
    if total_available == 0:
        raise SystemExit("No valid, sampleable standard-chess positions were found.")

    if game_splits is None:
        _assign_game_splits(records_by_source, args.validation_fraction, args.seed)

    capacities: dict[tuple[str, str], int] = {}
    for source, records in records_by_source.items():
        for split in ("train", "val"):
            capacities[(source, split)] = sum(
                record.sample_positions
                for record in records
                if record.split == split
            )

    position_quotas = _allocate_position_quotas(capacities, args.max_positions)
    selected_games = _select_game_position_quotas(
        records_by_source,
        position_quotas,
        args.seed,
    )
    planned_positions = sum(position_quotas.values())
    if not any(split == "train" for buckets in selected_games.values() for split, _, _ in buckets.values()):
        raise SystemExit("The selected annotation budget contains no training positions.")
    if not any(split == "val" for buckets in selected_games.values() for split, _, _ in buckets.values()):
        raise SystemExit(
            "The selected annotation budget contains no validation positions. "
            "Increase --max-positions or provide more games."
        )

    print(f"PGN games indexed: {parsed_games:,} | valid standard games: {valid_games:,}")
    print(f"Available sampled positions: {total_available:,}")
    print(f"Planned Stockfish analyses: {planned_positions:,}")
    print("Source/split allocation:")
    for source in sorted(records_by_source):
        train_quota = position_quotas.get((source, "train"), 0)
        val_quota = position_quotas.get((source, "val"), 0)
        train_selected = sum(
            1 for split, _, _ in selected_games[source].values() if split == "train"
        )
        val_selected = sum(
            1 for split, _, _ in selected_games[source].values() if split == "val"
        )
        per_file[source]["train_games_available"] = sum(
            1 for record in records_by_source[source] if record.split == "train"
        )
        per_file[source]["validation_games_available"] = sum(
            1 for record in records_by_source[source] if record.split == "val"
        )
        per_file[source]["train_positions_available"] = capacities.get((source, "train"), 0)
        per_file[source]["validation_positions_available"] = capacities.get((source, "val"), 0)
        per_file[source]["train_games_selected"] = train_selected
        per_file[source]["validation_games_selected"] = val_selected
        per_file[source]["train_positions_planned"] = train_quota
        per_file[source]["validation_positions_planned"] = val_quota
        print(
            f"  {source}: train {train_quota:,} positions/{train_selected} games; "
            f"validation {val_quota:,} positions/{val_selected} games"
        )

    output_dir = Path(args.output_dir)
    try:
        prepare_output_directory(output_dir, args.overwrite)
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc

    try:
        engine = chess.engine.SimpleEngine.popen_uci(
            args.engine_path,
            timeout=120.0,
        )
    except (FileNotFoundError, OSError, chess.engine.EngineError) as exc:
        raise SystemExit(
            f"Could not launch Stockfish at {args.engine_path!r}.\n"
            "Check the executable path or set STOCKFISH_PATH.\n"
            f"Details: {exc}"
        ) from exc

    writers: dict[str, ShardWriter] = {}
    stats: dict[str, dict[str, int]] = {
        "train": {"games": 0, "positions": 0, "positions_analysed": 0},
        "val": {"games": 0, "positions": 0, "positions_analysed": 0},
    }
    source_analysis: dict[str, dict[str, int]] = {
        source: {
            "train_games": 0,
            "validation_games": 0,
            "train_positions_analysed": 0,
            "validation_positions_analysed": 0,
            "train_positions_accepted": 0,
            "validation_positions_accepted": 0,
            "filtered_by_gap": 0,
            "engine_failures_or_invalid_pv": 0,
        }
        for source in records_by_source
    }
    analysed = 0
    accepted = 0
    filtered_by_gap = 0
    engine_failures = 0
    engine_identity: dict[str, str] = {}
    completed_selected_games: set[tuple[str, int]] = set()

    try:
        configure_engine(engine, args.threads, args.hash_mb)
        engine_identity = _engine_identity(engine)
        writers = {
            "train": ShardWriter(output_dir / "train", args.shard_size, args.multipv),
            "val": ShardWriter(output_dir / "val", args.shard_size, args.multipv),
        }

        for pgn_path in pgn_paths:
            source = pgn_path.relative_to(input_dir).as_posix()
            source_selection = selected_games.get(source, {})
            if not source_selection:
                continue

            print(f"Annotating {source} ...")
            with pgn_path.open("r", encoding="utf-8-sig", errors="replace") as pgn_file:
                game_index = 0
                while len(completed_selected_games) < sum(
                    len(value) for value in selected_games.values()
                ):
                    game = chess.pgn.read_game(pgn_file)
                    if game is None:
                        break
                    game_index += 1
                    selection = source_selection.get(game_index)
                    if selection is None:
                        continue

                    split, game_position_limit, expected_game_id = selection
                    moves = _validated_mainline(game)
                    if moves is None:
                        raise RuntimeError(
                            f"Game changed between indexing and annotation: {source} game {game_index}"
                        )
                    actual_game_id = game_signature(game, moves)
                    if actual_game_id != expected_game_id:
                        raise RuntimeError(
                            f"Game identity changed between indexing and annotation: "
                            f"{source} game {game_index}"
                        )

                    stats[split]["games"] += 1
                    source_analysis[source][
                        "train_games" if split == "train" else "validation_games"
                    ] += 1
                    board = game.board()
                    analysed_for_game = 0

                    for ply, played_move in enumerate(moves):
                        if analysed_for_game >= game_position_limit:
                            break

                        should_analyse = (
                            ply % args.sample_every_plies == 0
                            and not board.is_game_over(claim_draw=False)
                        )
                        if should_analyse:
                            analysed += 1
                            analysed_for_game += 1
                            stats[split]["positions_analysed"] += 1
                            source_analysis[source][
                                "train_positions_analysed"
                                if split == "train"
                                else "validation_positions_analysed"
                            ] += 1
                            try:
                                raw_infos = engine.analyse(
                                    board,
                                    chess.engine.Limit(depth=args.depth),
                                    multipv=args.multipv,
                                )
                            except (chess.engine.EngineError, TimeoutError) as exc:
                                engine_failures += 1
                                source_analysis[source]["engine_failures_or_invalid_pv"] += 1
                                print(
                                    f"Warning: Stockfish analysis failed "
                                    f"({source}, game {game_index}, ply {ply}): {exc}"
                                )
                                board.push(played_move)
                                continue

                            infos = raw_infos if isinstance(raw_infos, list) else [raw_infos]
                            scored_candidates: list[tuple[int, chess.Move, int]] = []
                            for info in infos:
                                if not info.get("pv") or info.get("score") is None:
                                    continue
                                candidate_move = info["pv"][0]
                                if candidate_move not in board.legal_moves:
                                    continue
                                candidate_cp = engine_score_cp(info, board.turn)
                                candidate_index = move_to_index(candidate_move)
                                if any(item[0] == candidate_index for item in scored_candidates):
                                    continue
                                scored_candidates.append(
                                    (candidate_index, candidate_move, candidate_cp)
                                )

                            scored_candidates.sort(key=lambda item: item[2], reverse=True)

                            if scored_candidates:
                                candidate_indices = [item[0] for item in scored_candidates]
                                candidate_scores = [item[2] for item in scored_candidates]
                                best_move_index = candidate_indices[0]
                                best_cp = candidate_scores[0]
                                score_gap = (
                                    best_cp - candidate_scores[1]
                                    if len(candidate_scores) >= 2
                                    else 0
                                )

                                if score_gap < args.min_gap_cp:
                                    filtered_by_gap += 1
                                    source_analysis[source]["filtered_by_gap"] += 1
                                else:
                                    target_value = math.tanh(best_cp / args.value_scale)
                                    candidate_probs = candidate_target_probabilities(
                                        candidate_scores,
                                        args.candidate_temperature_cp,
                                    )
                                    writers[split].add(
                                        encode_board(board),
                                        best_move_index,
                                        target_value,
                                        candidate_indices,
                                        candidate_scores,
                                        candidate_probs,
                                    )
                                    accepted += 1
                                    stats[split]["positions"] += 1
                                    source_analysis[source][
                                        "train_positions_accepted"
                                        if split == "train"
                                        else "validation_positions_accepted"
                                    ] += 1
                            else:
                                engine_failures += 1
                                source_analysis[source]["engine_failures_or_invalid_pv"] += 1

                            if analysed % 50 == 0:
                                print(
                                    f"Analysed {analysed:,}/{planned_positions:,} | "
                                    f"kept {accepted:,} | filtered by gap {filtered_by_gap:,} | "
                                    f"engine failures {engine_failures:,}"
                                )

                        board.push(played_move)

                    if analysed_for_game != game_position_limit:
                        raise RuntimeError(
                            f"Indexed/annotated sample count mismatch for {source} game {game_index}: "
                            f"planned {game_position_limit}, processed {analysed_for_game}."
                        )
                    completed_selected_games.add((source, game_index))

                    if len(completed_selected_games) == sum(
                        len(value) for value in selected_games.values()
                    ):
                        break

        expected_selected_games = sum(len(value) for value in selected_games.values())
        if len(completed_selected_games) != expected_selected_games:
            missing = expected_selected_games - len(completed_selected_games)
            raise RuntimeError(f"Annotation pass did not revisit {missing} selected PGN games.")

    finally:
        try:
            engine.quit()
        finally:
            for writer in writers.values():
                writer.close()

    train_count = writers["train"].total
    val_count = writers["val"].total
    side_to_move_counts = {
        split: dict(writers[split].side_to_move_counts)
        for split in ("train", "val")
    }

    for split, counts in side_to_move_counts.items():
        if counts["white"] == 0 or counts["black"] == 0:
            raise SystemExit(
                f"{split} split is missing a side-to-move class: {counts}. "
                "Do not train on this dataset; inspect the PGN sampling and encoding."
            )

    print("\n===== STOCKFISH ANNOTATION COMPLETE =====")
    for split, counts in side_to_move_counts.items():
        total = counts["white"] + counts["black"]
        print(
            f"{split.title()} side-to-move: White {counts['white']:,} "
            f"({counts['white'] / total:.1%}), Black {counts['black']:,} "
            f"({counts['black'] / total:.1%})"
        )
    print(f"PGN games parsed during indexing: {parsed_games:,}")
    print(f"Valid standard games: {valid_games:,}")
    print(f"Skipped games: {skipped_games:,}")
    print(f"Positions analysed: {analysed:,}/{planned_positions:,}")
    print(f"Training examples generated: {accepted:,}")
    print(f"Filtered by score gap: {filtered_by_gap:,}")
    print(f"Engine failures/invalid PVs: {engine_failures:,}")
    print(f"Train samples: {train_count:,}")
    print(f"Validation samples: {val_count:,}")
    print(f"Output: {output_dir.resolve()}")

    if train_count == 0 or val_count == 0:
        raise SystemExit(
            "Annotation did not produce non-empty train and validation splits. "
            "Increase --max-positions, provide more PGN games, or lower --min-gap-cp. "
            "The partial output is preserved; use --overwrite to regenerate."
        )

    selected_game_count = sum(len(value) for value in selected_games.values())
    validation_game_count = stats["val"]["games"]
    total_selected_positions = stats["train"]["positions_analysed"] + stats["val"]["positions_analysed"]
    validation_position_fraction = (
        stats["val"]["positions_analysed"] / total_selected_positions
        if total_selected_positions
        else 0.0
    )
    validation_game_fraction = (
        validation_game_count / selected_game_count if selected_game_count else 0.0
    )

    manifest = {
        "schema_version": 2,
        "dataset_name": "stockfish_best_move_policy",
        "complete": True,
        "input_root": str(input_dir.resolve()),
        "input_files": [str(path.relative_to(input_dir).as_posix()) for path in pgn_paths],
        "parsed_games": parsed_games,
        "valid_standard_games": valid_games,
        "skipped_games": skipped_games,
        "selected_games": selected_game_count,
        "game_identity": "blake2b-128 of initial FEN and space-separated UCI mainline moves",
        "games": [
            {
                "game_id": game_id,
                "source": source,
                "game_index_in_source": game_index,
                "split": split,
                "sampled_positions_selected": selected_count,
            }
            for source in sorted(selected_games)
            for game_index, (split, selected_count, game_id) in sorted(selected_games[source].items())
        ],
        "split_manifest_path": str(Path(args.split_manifest).resolve()) if args.split_manifest else None,
        "split_source": (
            "reused exact Phase 2 game assignments from --split-manifest"
            if args.split_manifest
            else "independently shuffled within each PGN source"
        ),
        "positions_available_before_budget": total_available,
        "positions_planned_for_analysis": planned_positions,
        "positions_analysed": analysed,
        "positions_accepted": accepted,
        "positions_filtered_by_gap": filtered_by_gap,
        "engine_failures_or_invalid_pv": engine_failures,
        "splits": stats,
        "train_positions": train_count,
        "validation_positions": val_count,
        "side_to_move_counts": side_to_move_counts,
        "validation_game_fraction_actual": validation_game_fraction,
        "validation_position_fraction_analysed": validation_position_fraction,
        "validation_fraction_requested": args.validation_fraction,
        "game_split_method": (
            "exact Phase 2 game_id split mapping reused"
            if args.split_manifest
            else "deterministic shuffle within each source; whole games kept in one split"
        ),
        "position_budget_method": "proportional allocation over source/split available sampled-position counts, with one-position minimum per non-empty bucket when budget permits",
        "position_budget_requested": args.max_positions,
        "position_budget_allocated": planned_positions,
        "per_file": {
            source: {**per_file[source], **source_analysis[source]}
            for source in sorted(per_file)
        },
        "encoding_version": ENCODING_VERSION,
        "input_planes": INPUT_PLANES,
        "num_move_classes": NUM_MOVE_CLASSES,
        "policy_target": "Stockfish top-ranked legal move at sampled position",
        "multi_pv_target": (
            "Relative softmax preference distribution over legal root moves returned "
            "by Stockfish MultiPV; not calibrated probabilities"
        ),
        "candidate_temperature_cp": args.candidate_temperature_cp,
        "value_target": "tanh(Stockfish best-line centipawns / value_scale), side-to-move perspective; not a calibrated win probability",
        "engine": engine_identity,
        "engine_path": args.engine_path,
        "depth": args.depth,
        "threads": args.threads,
        "hash_mb": args.hash_mb,
        "multipv": args.multipv,
        "sample_every_plies": args.sample_every_plies,
        "min_gap_cp": args.min_gap_cp,
        "value_scale": args.value_scale,
        "shard_size": args.shard_size,
        "seed": args.seed,
        "max_games_global_round_robin": args.max_games,
        "storage": {
            "features": "X_*.npy uint8 (N,18,8,8)",
            "move_labels": "y_*.npy uint16 (N,)",
            "engine_values": "z_*.npy float32 (N,)",
            "candidate_move_indices": "M_*.npy int32 (N,K), -1 padded",
            "candidate_scores_cp": "C_*.npy int32 (N,K), -1000000 padded",
            "candidate_target_probabilities": "P_*.npy float32 (N,K), zero padded, rows sum to 1",
            "candidate_count": args.multipv,
        },
    }
    _atomic_json_save(output_dir / "manifest.json", manifest)
    print(f"Saved manifest: {(output_dir / 'manifest.json').resolve()}")
    print(f"Actual validation game fraction: {validation_game_fraction:.2%}")
    print(f"Actual validation analysed-position fraction: {validation_position_fraction:.2%}")


if __name__ == "__main__":
    main()
