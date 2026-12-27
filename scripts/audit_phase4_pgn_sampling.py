"""Preflight Phase 4 PGN sampling by side to move; does not launch Stockfish."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Make the project root importable when this file is run directly as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chess
import chess.pgn

from src.data.annotate_positions import (
    _validated_mainline,
    game_signature,
    load_game_split_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/raw")
    parser.add_argument(
        "--split-manifest",
        default="data/processed_phase2_diverse/manifest.json",
    )
    parser.add_argument("--sample-every-plies", type=int, default=5)
    args = parser.parse_args()

    if args.sample_every_plies < 1 or args.sample_every_plies % 2 == 0:
        raise SystemExit("--sample-every-plies must be a positive odd integer.")

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        raise SystemExit(f"PGN input directory not found: {input_dir.resolve()}")
    pgn_paths = sorted(input_dir.rglob("*.pgn"))
    if not pgn_paths:
        raise SystemExit(f"No PGN files found under {input_dir.resolve()}")

    split_map = load_game_split_manifest(args.split_manifest)
    counts = {
        split: {"white": 0, "black": 0, "games": 0}
        for split in ("train", "val")
    }
    seen_ids: set[str] = set()
    parsed = valid = matched = duplicates = 0

    for pgn_path in pgn_paths:
        with pgn_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            while True:
                game = chess.pgn.read_game(handle)
                if game is None:
                    break
                parsed += 1
                moves = _validated_mainline(game)
                if moves is None:
                    continue
                valid += 1
                game_id = game_signature(game, moves)
                if game_id in seen_ids:
                    duplicates += 1
                    continue
                seen_ids.add(game_id)

                split = split_map.get(game_id)
                if split not in ("train", "val"):
                    continue
                matched += 1
                counts[split]["games"] += 1

                board = game.board()
                for ply, move in enumerate(moves):
                    if (
                        ply % args.sample_every_plies == 0
                        and not board.is_game_over(claim_draw=False)
                    ):
                        side = "white" if board.turn == chess.WHITE else "black"
                        counts[split][side] += 1
                    board.push(move)

    print(f"PGN files: {len(pgn_paths):,}")
    print(f"Parsed games: {parsed:,}; valid standard games: {valid:,}")
    print(f"Unique valid games matching Phase 2 manifest: {matched:,}")
    print(f"Duplicate games skipped: {duplicates:,}")
    print(f"Sampling interval: {args.sample_every_plies} plies")
    failed = False
    for split in ("train", "val"):
        row = counts[split]
        total = row["white"] + row["black"]
        print(f"\n{split.upper()}: {row['games']:,} matched games; {total:,} sampleable positions")
        if total:
            print(f"White to move: {row['white']:,} ({row['white'] / total:.2%})")
            print(f"Black to move: {row['black']:,} ({row['black'] / total:.2%})")
        if row["white"] == 0 or row["black"] == 0:
            failed = True

    if failed:
        raise SystemExit("FAIL: at least one split has no positions for one side.")
    print("\nPASS: both sides are represented in both game splits before Stockfish analysis.")


if __name__ == "__main__":
    main()
