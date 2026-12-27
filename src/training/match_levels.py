"""Play automated matches between two difficulty levels.

Example:
    python -m src.training.match_levels --level-a 3 --level-b 5 --games 4
"""

import argparse

import chess

from src.chess_core.bot import NeuralChessBot


def play_game(bot, white_level, black_level, max_plies):
    """Play one game and return the final outcome, if available."""

    board = chess.Board()

    for _ in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break

        level = (
            white_level
            if board.turn == chess.WHITE
            else black_level
        )

        move = bot.choose_move(board, level)

        if move is None:
            break

        if move not in board.legal_moves:
            raise RuntimeError(
                f"Bot returned an illegal move: {move}"
            )

        board.push(move)

    return board.outcome(claim_draw=True)


def main():
    parser = argparse.ArgumentParser(
        description="Compare two chess-bot difficulty levels."
    )

    parser.add_argument("--level-a", type=int, default=3)
    parser.add_argument("--level-b", type=int, default=5)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "cuda:0"],
        default="auto",
    )

    args = parser.parse_args()

    if not 1 <= args.level_a <= 10:
        raise SystemExit("--level-a must be between 1 and 10")

    if not 1 <= args.level_b <= 10:
        raise SystemExit("--level-b must be between 1 and 10")

    if args.games < 1 or args.max_plies < 1:
        raise SystemExit(
            "--games and --max-plies must be positive"
        )

    bot = NeuralChessBot(device=args.device)

    wins = 0
    draws = 0
    losses = 0

    for game_number in range(args.games):
        # Alternate which level plays White.
        a_plays_white = game_number % 2 == 0

        if a_plays_white:
            white_level = args.level_a
            black_level = args.level_b
            a_color = chess.WHITE
        else:
            white_level = args.level_b
            black_level = args.level_a
            a_color = chess.BLACK

        outcome = play_game(
            bot,
            white_level,
            black_level,
            args.max_plies,
        )

        if outcome is None or outcome.winner is None:
            draws += 1
            result_text = "Draw"
        elif outcome.winner == a_color:
            wins += 1
            result_text = "Level A wins"
        else:
            losses += 1
            result_text = "Level B wins"

        print(
            f"Game {game_number + 1}/{args.games}: "
            f"{result_text}"
        )

    points = wins + 0.5 * draws
    score_percentage = 100.0 * points / args.games

    print("\nMatch summary")
    print(f"Level A: {args.level_a}")
    print(f"Level B: {args.level_b}")
    print(f"Wins / Draws / Losses: {wins} / {draws} / {losses}")
    print(f"Level A score: {points:.1f}/{args.games}")
    print(f"Level A score percentage: {score_percentage:.1f}%")


if __name__ == "__main__":
    main()