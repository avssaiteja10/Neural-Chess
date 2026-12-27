"""Inspect Phase 3 outcome, strategy and tactical predictions for a FEN."""

from __future__ import annotations

import argparse
from pathlib import Path

import chess
import torch

from src.chess_core.encoding import encode_board
from src.chess_core.strategic_targets import STRATEGY_TARGET_NAMES, TACTIC_TARGET_NAMES
from src.device import print_device_report, resolve_device
from src.model.network import ChessStrategicNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a trained Phase 3 strategic checkpoint.")
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    parser.add_argument("--checkpoint", default="checkpoints/phase3_strategic/best_strategic.pt")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "cuda:0"], default="auto")
    args = parser.parse_args()

    try:
        board = chess.Board(args.fen)
    except ValueError as exc:
        raise SystemExit(f"Invalid FEN: {exc}") from exc
    if not board.is_valid():
        raise SystemExit("FEN describes an invalid chess position.")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Strategic checkpoint not found: {checkpoint_path}")

    device = resolve_device(args.device)
    print_device_report(device, "Phase 3 strategic inference")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = ChessStrategicNet().to(device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    model.eval()

    features = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
    with torch.inference_mode():
        outputs = model(features)
        value = float(outputs["value"].item())
        strategy = outputs["strategy"][0].float().cpu().numpy()
        tactical_probability = torch.sigmoid(outputs["tactics"][0].float()).cpu().numpy()

    print("\nPosition:")
    print(board)
    pov = "White" if board.turn == chess.WHITE else "Black"
    print(f"\nPredicted outcome value: {value:+.4f} (side-to-move: {pov})")
    print("Strategic estimates (relative signals, not centipawn scores):")
    for name, prediction in zip(STRATEGY_TARGET_NAMES, strategy):
        print(f"  {name:24s} {float(prediction):+.4f}")
    print("Tactical-pattern probabilities (heuristic-label detectors):")
    for name, probability in zip(TACTIC_TARGET_NAMES, tactical_probability):
        print(f"  {name:30s} {float(probability):.4f}")
    print("\nNote: these are model predictions, not guaranteed facts or engine analysis.")


if __name__ == "__main__":
    main()
