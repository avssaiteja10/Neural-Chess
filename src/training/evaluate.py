"""Inspect the policy model's highest-ranked legal moves for a FEN position.

Example:
    python -m src.training.evaluate
    python -m src.training.evaluate --fen "<FEN string>"
"""

import argparse
import chess

from src.chess_core.bot import NeuralChessBot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    parser.add_argument("--checkpoint", default="checkpoints/best_policy.pt")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
    "--device",
    choices=["auto", "cpu", "cuda", "cuda:0"],
    default="auto",
)
    args = parser.parse_args()

    try:
        board = chess.Board(args.fen)
    except ValueError as exc:
        raise SystemExit(f"Invalid FEN: {exc}")

    bot = NeuralChessBot(
    checkpoint_path=args.checkpoint,
    device=args.device,
)
    if not bot.has_trained_model:
        raise SystemExit(
            f"No trained model found at {args.checkpoint}. "
            "Prepare data and run train_policy.py first."
        )

    scores = bot._policy_scores(board)
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    print(board)
    print(f"\nTop {min(args.top_k, len(ranked))} legal moves:")
    for move, score in ranked[:max(1, args.top_k)]:
        print(f"{board.san(move):8s} UCI={move.uci():6s} logit={score:.4f}")


if __name__ == "__main__":
    main()
