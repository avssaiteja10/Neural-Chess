
"""Compare the chess bot against Stockfish on critical positions."""

import argparse
import os
from pathlib import Path
from statistics import mean, median

import chess
import chess.engine
import chess.pgn

from src.chess_core.bot import NeuralChessBot


# Used only to order ordinary and mate scores together.
# Mate evaluations are excluded from centipawn-loss statistics.
MATE_SCORE = 100_000


def pov_score(info, perspective):
    """Return Stockfish's evaluation from the requested player's perspective."""
    return info["score"].pov(perspective)


def ordering_score(score):
    """Convert an evaluation to a sortable number, including mate scores."""
    value = score.score(mate_score=MATE_SCORE)
    return float(value) if value is not None else 0.0


def configure_engine(engine, threads, hash_mb):
    """Configure Stockfish where supported."""
    settings = {}

    if "Threads" in engine.options:
        settings["Threads"] = threads

    if "Hash" in engine.options:
        settings["Hash"] = hash_mb

    if settings:
        engine.configure(settings)


def iter_positions(input_dir, sample_every_plies, max_games):
    """Yield positions from valid standard-chess PGN mainlines."""

    games_seen = 0

    for pgn_path in sorted(input_dir.rglob("*.pgn")):
        with pgn_path.open(
            "r", encoding="utf-8", errors="replace"
        ) as pgn_file:

            while True:
                if max_games and games_seen >= max_games:
                    return

                game = chess.pgn.read_game(pgn_file)

                if game is None:
                    break

                games_seen += 1

                if (
                    game.errors
                    or game.headers.get("Variant", "Standard")
                    != "Standard"
                ):
                    continue

                moves = list(game.mainline_moves())

                if not moves:
                    continue

                # Validate the complete game before sampling it.
                check_board = game.board()
                valid = True

                for move in moves:
                    if not check_board.is_legal(move):
                        valid = False
                        break
                    check_board.push(move)

                if not valid:
                    continue

                board = game.board()

                for ply, move in enumerate(moves):
                    if (
                        ply % sample_every_plies == 0
                        and not board.is_game_over()
                    ):
                        yield board.copy(stack=True)

                    board.push(move)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark neural chess move selection against Stockfish."
    )

    parser.add_argument("--input-dir", default="data/raw")
    parser.add_argument(
        "--engine-path",
        default=os.environ.get("STOCKFISH_PATH", "stockfish"),
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_policy.pt",
    )
    parser.add_argument(
        "--value-checkpoint",
        default="checkpoints/best_value.pt",
    )
    parser.add_argument(
        "--mode",
        choices=["policy", "bot"],
        default="policy",
        help="'policy' tests the network's top move; 'bot' tests the full bot.",
    )
    parser.add_argument("--level", type=int, default=5)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--min-gap-cp", type=int, default=80)
    parser.add_argument("--sample-every-plies", type=int, default=6)
    parser.add_argument("--max-positions", type=int, default=200)
    parser.add_argument("--max-games", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--hash-mb", type=int, default=256)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "cuda:0"],
        default="auto",
    )

    args = parser.parse_args()

    if (
        args.depth < 1
        or args.sample_every_plies < 1
        or args.max_positions < 1
        or args.threads < 1
        or args.hash_mb < 1
        or args.min_gap_cp < 0
        or args.max_games < 0
    ):
        raise SystemExit(
            "Depth, sampling, engine settings and score gap must be valid."
        )

    if not 1 <= args.level <= 10:
        raise SystemExit("--level must be between 1 and 10.")

    input_dir = Path(args.input_dir)

    if not input_dir.is_dir() or not any(
        input_dir.rglob("*.pgn")
    ):
        raise SystemExit(
            f"No PGN files found under {input_dir.resolve()}."
        )

    if not Path(args.checkpoint).is_file():
        raise SystemExit(
            f"Policy checkpoint not found: {args.checkpoint}"
        )

    bot = NeuralChessBot(
        checkpoint_path=args.checkpoint,
        value_checkpoint_path=args.value_checkpoint,
        device=args.device,
    )

    if not bot.has_trained_model:
        raise SystemExit("The policy checkpoint did not load.")

    try:
        engine = chess.engine.SimpleEngine.popen_uci(
            args.engine_path,
            timeout=120.0,
        )
    except (
        FileNotFoundError,
        OSError,
        chess.engine.EngineError,
    ) as exc:
        raise SystemExit(
            f"Could not start Stockfish at {args.engine_path!r}.\n"
            f"Check the executable path. Details: {exc}"
        )

    analysed = 0
    tested = 0
    exact_matches = 0

    cp_losses = []
    cp_blunders = 0

    mate_positions = 0
    mate_blunders = 0

    try:
        configure_engine(engine, args.threads, args.hash_mb)

        for board in iter_positions(
            input_dir,
            args.sample_every_plies,
            args.max_games,
        ):
            if analysed >= args.max_positions:
                break

            analysed += 1

            try:
                raw_infos = engine.analyse(
                    board,
                    chess.engine.Limit(depth=args.depth),
                    multipv=2,
                )
            except (
                chess.engine.EngineError,
                TimeoutError,
            ) as exc:
                print(f"Warning: Stockfish analysis failed: {exc}")
                continue

            infos = (
                raw_infos
                if isinstance(raw_infos, list)
                else [raw_infos]
            )

            infos = [
                info for info in infos
                if info.get("pv") and info.get("score")
            ]

            # Sort from the perspective of the player whose turn it is.
            infos.sort(
                key=lambda info: ordering_score(
                    pov_score(info, board.turn)
                ),
                reverse=True,
            )

            if not infos:
                continue

            best_info = infos[0]
            best_move = best_info["pv"][0]
            best_eval = pov_score(best_info, board.turn)

            # Filter for decisive positions. A mate evaluation is considered
            # critical separately instead of treating it as ordinary cp.
            if len(infos) >= 2:
                second_eval = pov_score(infos[1], board.turn)

                if best_eval.is_mate() or second_eval.is_mate():
                    passes_filter = True
                else:
                    score_gap = (
                        best_eval.score() - second_eval.score()
                    )
                    passes_filter = score_gap >= args.min_gap_cp
            else:
                passes_filter = args.min_gap_cp == 0

            if not passes_filter:
                continue

            if args.mode == "policy":
                policy_scores = bot._policy_scores(board)

                if not policy_scores:
                    raise SystemExit(
                        "No policy scores returned. Check the checkpoint."
                    )

                chosen_move = max(
                    policy_scores,
                    key=policy_scores.get,
                )
            else:
                chosen_move = bot.choose_move(
                    board,
                    level=args.level,
                )

            if (
                chosen_move is None
                or chosen_move not in board.legal_moves
            ):
                raise RuntimeError(
                    f"Bot returned an illegal move for FEN {board.fen()}"
                )

            if chosen_move == best_move:
                chosen_eval = best_eval
                exact_matches += 1
            else:
                # Evaluate the selected move at the same depth.
                try:
                    chosen_info = engine.analyse(
                        board,
                        chess.engine.Limit(depth=args.depth),
                        root_moves=[chosen_move],
                    )
                    chosen_eval = pov_score(
                        chosen_info, board.turn
                    )

                except (
                    chess.engine.EngineError,
                    TimeoutError,
                    KeyError,
                ) as exc:
                    print(
                        f"Warning: selected-move evaluation failed: {exc}"
                    )
                    continue

            tested += 1

            if best_eval.is_mate() or chosen_eval.is_mate():
                # Keep mate-involved positions separate from ordinary cp loss.
                mate_positions += 1

                approximate_loss = max(
                    0.0,
                    ordering_score(best_eval)
                    - ordering_score(chosen_eval),
                )

                if approximate_loss >= 200:
                    mate_blunders += 1

            else:
                best_cp = best_eval.score()
                chosen_cp = chosen_eval.score()

                cp_loss = max(0, best_cp - chosen_cp)
                cp_losses.append(float(cp_loss))

                if cp_loss >= 200:
                    cp_blunders += 1

            if tested % 10 == 0:
                print(
                    f"Tested: {tested} | "
                    f"Best-move agreement: "
                    f"{exact_matches / tested:.1%}"
                )

    finally:
        engine.quit()

    print("\n===== STOCKFISH BENCHMARK =====")
    print(f"Mode: {args.mode}")

    if args.mode == "bot":
        print(f"Difficulty level: {args.level}")

    print(f"Positions examined: {analysed}")
    print(f"Critical positions tested: {tested}")

    if tested == 0:
        print(
            "No positions passed the score-gap filter. Try more PGN games, "
            "increase --max-positions, or lower --min-gap-cp."
        )
        return

    print(
        f"Exact best-move agreement: "
        f"{exact_matches / tested:.1%}"
    )
    print(f"Positions involving a mate evaluation: {mate_positions}")

    if cp_losses:
        print(f"Non-mate positions scored: {len(cp_losses)}")
        print(f"Mean centipawn loss: {mean(cp_losses):.1f}")
        print(f"Median centipawn loss: {median(cp_losses):.1f}")
        print(
            f"Centipawn blunders (loss >= 200 cp): "
            f"{cp_blunders}/{len(cp_losses)} "
            f"({cp_blunders / len(cp_losses):.1%})"
        )
    else:
        print("No non-mate positions available for cp-loss statistics.")

    if mate_positions:
        print(
            f"Mate-scale blunders: {mate_blunders}/{mate_positions}"
        )

    print(
        "These are depth-limited comparisons, not an Elo rating. "
        "Mate-scale scores are not included in ordinary centipawn statistics."
    )


if __name__ == "__main__":
    main()
