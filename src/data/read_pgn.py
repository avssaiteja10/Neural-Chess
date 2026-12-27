"""Inspect standard PGN collections and optionally print sample positions.

Examples:
    python -m src.data.read_pgn --input-dir data/raw --show-positions 5
    python -m src.data.read_pgn --input-dir data/raw --max-games 1000 --show-positions 0
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import chess
import chess.pgn

from src.data.prepare_dataset import discover_pgn_files, validate_game


def inspect_pgn_collection(
    input_dir: str | Path,
    max_games: int = 0,
    show_positions: int = 20,
) -> dict[str, int]:
    paths = discover_pgn_files(input_dir)
    if not paths:
        raise FileNotFoundError(f"No PGN files found under {Path(input_dir).resolve()}")

    counts: Counter[str] = Counter()
    shown = 0

    for path in paths:
        parsed_in_file = 0
        print(f"\nReading: {path}")
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            while True:
                if max_games and counts["parsed_games"] >= max_games:
                    break
                game = chess.pgn.read_game(handle)
                if game is None:
                    break
                parsed_in_file += 1
                counts["parsed_games"] += 1

                result, moves, reason = validate_game(game)
                if reason:
                    counts[f"skipped_{reason}"] += 1
                    continue

                counts["valid_standard_games"] += 1
                counts["legal_mainline_moves"] += len(moves)
                counts[f"result_{result}"] += 1

                if shown < show_positions:
                    board = game.board()
                    for move in moves:
                        if shown >= show_positions:
                            break
                        print(f"FEN: {board.fen()}")
                        print(f"Recorded move: {board.san(move)} | result: {result}")
                        print("-" * 50)
                        board.push(move)
                        shown += 1

            print(f"Games parsed in this file: {parsed_in_file}")

        if max_games and counts["parsed_games"] >= max_games:
            break

    print("\n===== PGN COLLECTION INVENTORY =====")
    print(f"PGN files: {len(paths)}")
    for key in sorted(counts):
        print(f"{key}: {counts[key]:,}")
    print(f"Sample positions displayed: {shown}")
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect PGN files before dataset preparation.")
    parser.add_argument("--input-dir", default="data/raw")
    parser.add_argument("--max-games", type=int, default=0)
    parser.add_argument("--show-positions", type=int, default=20)
    args = parser.parse_args()

    if args.max_games < 0 or args.show_positions < 0:
        raise SystemExit("--max-games and --show-positions cannot be negative.")

    try:
        inspect_pgn_collection(args.input_dir, args.max_games, args.show_positions)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
