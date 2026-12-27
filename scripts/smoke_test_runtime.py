"""Smoke-test the production policy checkpoint and legal-move path."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# When this file is launched as ``python scripts\smoke_test_runtime.py``,
# Python puts the scripts directory (not the project root) at sys.path[0].
# Add the project root before importing the application package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_text = str(PROJECT_ROOT)
if project_root_text not in sys.path:
    sys.path.insert(0, project_root_text)

import chess

from src.chess_core.bot import NeuralChessBot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=5,
        choices=range(1, 11),
        help="Difficulty used for the smoke-test move (default: 5).",
    )
    args = parser.parse_args()

    bot = NeuralChessBot(device=args.device)
    print(f"Policy checkpoint: {bot.checkpoint_path}")
    print(f"Policy loaded: {bot.has_trained_model}")
    print(f"Value model loaded: {bot.has_value_model}")

    if not bot.has_trained_model:
        print(
            "ERROR: no accepted Phase 2 policy checkpoint was loaded. "
            "Expected checkpoints/phase2_policy_diverse/best_policy.pt.",
            file=sys.stderr,
        )
        return 2

    board = chess.Board()
    move = bot.choose_move(board, level=args.level)
    if move is None or move not in board.legal_moves:
        print(f"ERROR: invalid move returned: {move}", file=sys.stderr)
        return 3

    print(f"Smoke-test move (level {args.level}): {board.san(move)} ({move.uci()})")
    print("PASS: Phase 2 checkpoint loaded and produced a legal move.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
