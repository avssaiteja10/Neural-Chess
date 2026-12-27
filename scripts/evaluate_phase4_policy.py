"""Compare Phase 2 and Phase 4C-v4 policies on the same Stockfish validation set.

Run from the chess project root. This script is read-only: it does not modify
checkpoints or dataset files.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import chess
import numpy as np
import torch

from src.chess_core.encoding import NUM_MOVE_CLASSES, PROMOTION_TO_ID
from src.model.network import ChessPolicyNet
from src.device import resolve_device, print_device_report

ID_TO_PROMOTION = {
    0: None,
    1: chess.QUEEN,
    2: chess.ROOK,
    3: chess.BISHOP,
    4: chess.KNIGHT,
}


def decode_move(index: int) -> chess.Move:
    if not 0 <= int(index) < NUM_MOVE_CLASSES:
        raise ValueError(f"Move class out of range: {index}")
    index = int(index)
    from_square = index // 320
    remainder = index % 320
    to_square = remainder // 5
    promotion = ID_TO_PROMOTION[remainder % 5]
    return chess.Move(from_square, to_square, promotion=promotion)


def decode_position(features: np.ndarray) -> chess.Board:
    """Rebuild all information represented by the project's 18 input planes."""
    if tuple(features.shape) != (18, 8, 8):
        raise ValueError(f"Expected (18,8,8) features, got {features.shape}")
    board = chess.Board(None)
    for plane in range(12):
        piece_type = (plane % 6) + 1
        color = chess.WHITE if plane < 6 else chess.BLACK
        ranks, files = np.where(features[plane] > 0.5)
        for rank, file in zip(ranks.tolist(), files.tolist()):
            board.set_piece_at(chess.square(file, rank), chess.Piece(piece_type, color))

    board.turn = bool(features[12, 0, 0] > 0.5)
    rights = 0
    if features[13, 0, 0] > 0.5:
        rights |= chess.BB_H1
    if features[14, 0, 0] > 0.5:
        rights |= chess.BB_A1
    if features[15, 0, 0] > 0.5:
        rights |= chess.BB_H8
    if features[16, 0, 0] > 0.5:
        rights |= chess.BB_A8
    board.castling_rights = rights

    ep_squares = np.argwhere(features[17] > 0.5)
    if len(ep_squares) > 1:
        raise ValueError("More than one en-passant square encoded")
    board.ep_square = (
        chess.square(int(ep_squares[0][1]), int(ep_squares[0][0]))
        if len(ep_squares) else None
    )
    board.clear_stack()
    if not board.is_valid():
        raise ValueError(f"Invalid reconstructed position: {board.fen()}")
    return board


def load_shards(split_dir: Path):
    x_paths = sorted(split_dir.glob("X_*.npy"))
    if not x_paths:
        raise FileNotFoundError(f"No X_*.npy shards in {split_dir}")
    shards = []
    total = 0
    for xp in x_paths:
        tag = xp.stem.split("_", 1)[1]
        yp, mp, cp, pp = (split_dir / f"{prefix}_{tag}.npy" for prefix in ("y", "M", "C", "P"))
        missing = [p.name for p in (yp, mp, cp, pp) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing aligned files for shard {tag}: {missing}")
        x = np.load(xp, mmap_mode="r", allow_pickle=False)
        y = np.load(yp, mmap_mode="r", allow_pickle=False)
        m = np.load(mp, mmap_mode="r", allow_pickle=False)
        c = np.load(cp, mmap_mode="r", allow_pickle=False)
        p = np.load(pp, mmap_mode="r", allow_pickle=False)
        if len({len(x), len(y), len(m), len(c), len(p)}) != 1:
            raise ValueError(f"Unaligned shard lengths: {tag}")
        if m.shape != c.shape or m.shape != p.shape or m.ndim != 2:
            raise ValueError(f"Invalid MultiPV array shapes in shard {tag}")
        shards.append((tag, x, y, m, c, p, total))
        total += len(x)
    return shards, total


def load_model(path: Path, device: torch.device, name: str) -> ChessPolicyNet:
    if not path.is_file():
        raise FileNotFoundError(f"{name} checkpoint not found: {path}")
    saved = torch.load(path, map_location=device, weights_only=True)
    state = saved.get("model_state_dict", saved)
    model = ChessPolicyNet().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Loaded {name}: {path}")
    return model


def ranks_for_model(model, rows, device, batch_size):
    """Infer batches; rank only legal moves and return per-row class rankings."""
    rankings = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        x_np = np.stack([r["x"] for r in batch_rows]).astype(np.float32, copy=False)
        x_tensor = torch.from_numpy(x_np).to(device)
        with torch.inference_mode():
            logits = model(x_tensor).float().cpu().numpy()
        for local, row in enumerate(batch_rows):
            board = row["board"]
            legal = [
                ((move.from_square * 64 + move.to_square) * 5 + PROMOTION_TO_ID[move.promotion])
                for move in board.legal_moves
            ]
            if not legal:
                raise ValueError(f"Validation row {row['global_index']} has no legal moves")
            legal_scores = logits[local, legal]
            order = np.argsort(-legal_scores, kind="stable")
            rankings.append([legal[int(i)] for i in order])
    return rankings


def rank_of(ranking: list[int], move_index: int) -> int | None:
    try:
        return ranking.index(int(move_index)) + 1
    except ValueError:
        return None


def summarize(records: list[dict], model_key: str) -> dict:
    n = len(records)
    def mean(key):
        values = [r[key] for r in records if r[key] is not None]
        return float(sum(values) / len(values)) if values else None
    return {
        "positions": n,
        "legal_top1_accuracy": mean(f"{model_key}_hard_top1"),
        "legal_top5_accuracy": mean(f"{model_key}_hard_top5"),
        "multipv_best_move_top1": mean(f"{model_key}_multipv_top1"),
        "multipv_best_move_top2": mean(f"{model_key}_multipv_top2"),
        "multipv_best_move_top4": mean(f"{model_key}_multipv_top4"),
        "mean_stockfish_best_move_rank": mean(f"{model_key}_best_move_rank"),
        "mean_weighted_multipv_ndcg": mean(f"{model_key}_weighted_ndcg"),
        "mean_candidate_score_regret_cp": mean(f"{model_key}_candidate_regret_cp"),
        "candidate_score_regret_coverage": mean(f"{model_key}_candidate_regret_available"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/phase4_engine_20k_multipv4")
    parser.add_argument("--phase2-checkpoint", default="checkpoints/phase2_policy_diverse/best_policy.pt")
    parser.add_argument("--phase4-checkpoint", default="checkpoints/phase4_engine_policy_v4_multipv/best_policy.pt")
    parser.add_argument("--output-dir", default="reports/phase4c_v4_policy_comparison")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "cuda:0"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-positions", type=int, default=0, help="0 evaluates every validation position")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_positions < 0:
        raise SystemExit("--batch-size must be positive; --max-positions cannot be negative")

    device = resolve_device(args.device)
    print_device_report(device, "Policy comparison")
    phase2 = load_model(Path(args.phase2_checkpoint), device, "Phase 2 policy")
    phase4 = load_model(Path(args.phase4_checkpoint), device, "Phase 4C-v4 policy")
    shards, total = load_shards(Path(args.data_dir) / "val")

    all_rows = []
    global_index = 0
    for tag, x, y, m, c, p, shard_start in shards:
        for i in range(len(x)):
            all_rows.append({
                "tag": tag, "local_index": i, "global_index": global_index,
                "x": np.array(x[i], copy=True), "y": int(y[i]),
                "moves": np.array(m[i], copy=True),
                "scores": np.array(c[i], copy=True),
                "probs": np.array(p[i], copy=True),
            })
            global_index += 1
    if args.max_positions and len(all_rows) > args.max_positions:
        rng = random.Random(args.seed)
        all_rows = sorted(rng.sample(all_rows, args.max_positions), key=lambda r: r["global_index"])

    print(f"Validation positions selected: {len(all_rows):,} / {total:,}")
    for row in all_rows:
        row["board"] = decode_position(row["x"])
        legal_indices = {
            (mv.from_square * 64 + mv.to_square) * 5 + PROMOTION_TO_ID[mv.promotion]
            for mv in row["board"].legal_moves
        }
        if row["y"] not in legal_indices:
            raise ValueError(f"Hard target is illegal at row {row['global_index']}")
        valid_candidates = [int(v) for v in row["moves"] if int(v) >= 0]
        if not valid_candidates:
            raise ValueError(f"No MultiPV candidates at row {row['global_index']}")
        if any(v not in legal_indices for v in valid_candidates):
            raise ValueError(f"Illegal MultiPV candidate at row {row['global_index']}")
        if valid_candidates[0] != row["y"]:
            raise ValueError(f"First MultiPV candidate differs from y at row {row['global_index']}")
        row["valid_candidates"] = valid_candidates

    rankings2 = ranks_for_model(phase2, all_rows, device, args.batch_size)
    rankings4 = ranks_for_model(phase4, all_rows, device, args.batch_size)
    records = []
    for row, r2, r4 in zip(all_rows, rankings2, rankings4):
        valid = row["valid_candidates"]
        scores = row["scores"][:len(valid)].astype(np.int64).tolist()
        probs = row["probs"][:len(valid)].astype(np.float64).tolist()
        best_candidate = valid[0]
        best_cp = scores[0]
        record = {
            "row": row["global_index"], "shard": row["tag"],
            "shard_row": row["local_index"], "fen": row["board"].fen(),
            "stockfish_best_move": decode_move(best_candidate).uci(),
            "hard_label": decode_move(row["y"]).uci(),
            "multipv_moves": " ".join(decode_move(v).uci() for v in valid),
            "multipv_scores_cp_stm": " ".join(str(v) for v in scores),
        }
        for key, ranking in (("phase2", r2), ("phase4", r4)):
            hard_rank = rank_of(ranking, row["y"])
            candidate_ranks = [rank_of(ranking, move) for move in valid]
            # NDCG over the engine's relative MultiPV target weights.
            dcg = sum(prob / math.log2(rank + 1) for prob, rank in zip(probs, candidate_ranks) if rank is not None)
            ideal = sum(prob / math.log2(i + 2) for i, prob in enumerate(sorted(probs, reverse=True)))
            ndcg = dcg / ideal if ideal > 0 else 0.0
            best_rank = candidate_ranks[0]
            selected_candidate_position = min(range(len(valid)), key=lambda i: candidate_ranks[i] if candidate_ranks[i] is not None else 10**9)
            selected_candidate_rank = candidate_ranks[selected_candidate_position]
            regret = (best_cp - scores[selected_candidate_position]) if selected_candidate_rank is not None else None
            record.update({
                f"{key}_top1_move": decode_move(ranking[0]).uci(),
                f"{key}_hard_top1": int(hard_rank == 1),
                f"{key}_hard_top5": int(hard_rank is not None and hard_rank <= 5),
                f"{key}_multipv_top1": int(best_rank == 1),
                f"{key}_multipv_top2": int(best_rank is not None and best_rank <= 2),
                f"{key}_multipv_top4": int(best_rank is not None and best_rank <= 4),
                f"{key}_best_move_rank": best_rank,
                f"{key}_weighted_ndcg": ndcg,
                f"{key}_candidate_regret_cp": regret,
                f"{key}_candidate_regret_available": int(regret is not None),
            })
        records.append(record)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "position_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "data_dir": str(Path(args.data_dir)),
        "validation_positions_total": total,
        "validation_positions_evaluated": len(records),
        "phase2_checkpoint": str(Path(args.phase2_checkpoint)),
        "phase4_checkpoint": str(Path(args.phase4_checkpoint)),
        "device": str(device),
        "metrics_definition": {
            "legal_top1_top5": "Stockfish hard best move y, ranked over all legal moves",
            "multipv_topk": "Whether MultiPV candidate 1 appears in model's top-k legal moves",
            "mean_stockfish_best_move_rank": "Rank of MultiPV candidate 1 among all legal moves",
            "weighted_multipv_ndcg": "NDCG using P as relative candidate relevance weights; P is not calibrated probability",
            "mean_candidate_score_regret_cp": "Best MultiPV score minus score of the highest-ranked candidate among the stored MultiPV set; not regret for a model move outside that set",
            "candidate_score_regret_coverage": "Fraction of positions where a stored candidate is ranked; normally 1.0",
            "score_perspective": "C scores are side-to-move perspective centipawns, as written by the annotator",
        },
        "phase2": summarize(records, "phase2"),
        "phase4": summarize(records, "phase4"),
        "delta_phase4_minus_phase2": {},
    }
    for metric, v4 in summary["phase4"].items():
        v2 = summary["phase2"].get(metric)
        if isinstance(v4, (int, float)) and isinstance(v2, (int, float)):
            summary["delta_phase4_minus_phase2"][metric] = v4 - v2
    json_path = output_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== PHASE 2 ===")
    print(json.dumps(summary["phase2"], indent=2))
    print("\n=== PHASE 4C v4 ===")
    print(json.dumps(summary["phase4"], indent=2))
    print("\n=== DELTA (Phase 4 - Phase 2) ===")
    print(json.dumps(summary["delta_phase4_minus_phase2"], indent=2))
    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
