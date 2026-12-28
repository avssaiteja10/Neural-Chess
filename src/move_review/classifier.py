"""Pure-Python Stockfish MultiPV-5 move classification engine.

Implements the 10-category move rating cascade using Expected Points
(win-probability loss) plus legal Static Exchange Evaluation (SEE) for
piece sacrifices and hanging pieces.
"""

from __future__ import annotations

import chess

from src.move_review.badges import CLASSIFICATION_SPECS
from src.move_review.opening_book import lookup_book_position

_PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 310,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}
_MINOR_OR_MAJOR = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
_BOOK_MAX_PLY = 36


def to_mover_cp(white_cp: int, mover: chess.Color) -> int:
    """Convert a White-perspective centipawn/mate score to the mover's POV."""
    return int(white_cp) if mover == chess.WHITE else -int(white_cp)


def expected_points(mover_cp: int) -> float:
    """Map centipawn/mate evaluation from mover POV to win probability [0, 1]."""
    if mover_cp >= 10000:
        return 1.0
    if mover_cp <= -10000:
        return 0.0
    clamped = max(-4000.0, min(4000.0, float(mover_cp)))
    return 1.0 / (1.0 + 10.0 ** (-clamped / 400.0))


def _piece_val(piece: chess.Piece | None) -> int:
    return _PIECE_VALUES[piece.piece_type] if piece is not None else 0


def _move_gain(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        gain = _PIECE_VALUES[chess.PAWN]
    else:
        gain = _piece_val(board.piece_at(move.to_square))
    if move.promotion:
        gain += _PIECE_VALUES[move.promotion] - _PIECE_VALUES[chess.PAWN]
    return gain


def legal_see(board: chess.Board, target_sq: int, depth: int = 0) -> int:
    """Return best net material gain (cp) for side-to-move capturing on target_sq."""
    if depth >= 6:
        return 0
    best_move: chess.Move | None = None
    best_attacker_val = 10**9
    for mv in board.legal_moves:
        if mv.to_square != target_sq:
            continue
        attacker = board.piece_at(mv.from_square)
        val = _piece_val(attacker)
        if val < best_attacker_val:
            best_attacker_val = val
            best_move = mv
    if best_move is None:
        return 0
    gain = _move_gain(board, best_move)
    board.push(best_move)
    try:
        reply = legal_see(board, target_sq, depth + 1)
    finally:
        board.pop()
    return max(0, gain - reply)


def detect_sacrifice_and_hang(
    before: chess.Board,
    move: chess.Move,
    after: chess.Board,
) -> tuple[bool, int, str]:
    """Detect whether a move sacrifices a piece or leaves one hanging.

    Returns ``(is_sacrifice, net_hang_cp, piece_name)``.
    """
    mover = before.turn
    captured_val = _move_gain(before, move)
    best_loss = 0
    best_piece_name = "piece"
    is_sacrifice = False

    # 1. Check destination square (moving a piece directly onto an attacked square).
    moved_piece = after.piece_at(move.to_square)
    if moved_piece is not None and moved_piece.color == mover and moved_piece.piece_type in _MINOR_OR_MAJOR:
        dest_see = legal_see(after.copy(stack=False), move.to_square)
        net_dest_loss = dest_see - captured_val
        if net_dest_loss >= 180:
            is_sacrifice = True
            if net_dest_loss > best_loss:
                best_loss = net_dest_loss
                best_piece_name = chess.piece_name(moved_piece.piece_type)

    # 2. Check other N/B/R/Q pieces of the mover that are now en prise.
    for sq, piece in after.piece_map().items():
        if sq == move.to_square or piece.color != mover or piece.piece_type not in _MINOR_OR_MAJOR:
            continue
        if not after.is_attacked_by(not mover, sq):
            continue
        see_loss = legal_see(after.copy(stack=False), sq)
        net_loss = see_loss - captured_val
        if net_loss >= 180:
            # Count as sacrifice / hang when newly exposed or clearly left en prise.
            is_sacrifice = True
            if net_loss > best_loss:
                best_loss = net_loss
                best_piece_name = chess.piece_name(piece.piece_type)

    return is_sacrifice, best_loss, best_piece_name


def _build_entry(
    *,
    ply: int,
    san: str,
    uci: str,
    kind: str,
    reason: str,
    best_san: str,
    wp_loss: float,
    opening: str = "",
) -> dict:
    spec = CLASSIFICATION_SPECS[kind]
    return {
        "ply": int(ply),
        "san": san,
        "uci": uci,
        "kind": kind,
        "label": spec["label"],
        "symbol": spec["symbol"],
        "color": spec["color"],
        "reason": reason,
        "best_san": best_san,
        "wp_loss": round(max(0.0, float(wp_loss)), 4),
        "opening": opening,
    }


def classify_single_move(
    before: chess.Board,
    move: chess.Move,
    ply_top_moves: list[dict],
    *,
    after_white_cp: int,
    ply: int = 1,
    prev_opp_wp_loss: float = 0.0,
    prev_capture_sq: int | None = None,
    out_of_book_streak: int = 0,
    allow_book: bool = True,
) -> dict:
    """Classify one move given Stockfish MultiPV lines before and score after."""
    mover = before.turn
    san = before.san(move)
    uci = move.uci()
    after = before.copy(stack=False)
    after.push(move)

    legal_count = before.legal_moves.count()
    sorted_top = sorted(
        list(ply_top_moves or []),
        key=lambda item: int(item.get("rank", 99)),
    )
    best_item = sorted_top[0] if sorted_top else None
    second_item = sorted_top[1] if len(sorted_top) >= 2 else None

    best_uci = str(best_item.get("uci", "")) if best_item else ""
    best_san = str(best_item.get("san", san)) if best_item else san

    played_rank: int | None = None
    for item in sorted_top:
        if str(item.get("uci", "")) == uci:
            played_rank = int(item.get("rank", 0)) or None
            break

    v_played = to_mover_cp(after_white_cp, mover)
    if best_item is not None and "score_cp" in best_item:
        v_best = to_mover_cp(int(best_item["score_cp"]), mover)
    else:
        v_best = v_played

    # If the played move is strictly rank #1, never penalise it for horizon drift.
    if best_uci and uci == best_uci:
        v_best = max(v_best, v_played)
        wp_best = expected_points(v_best)
        wp_played = wp_best
        wp_loss = 0.0
        cp_loss = 0
    else:
        wp_best = expected_points(v_best)
        wp_played = expected_points(v_played)
        wp_loss = max(0.0, wp_best - wp_played)
        cp_loss = max(0, v_best - v_played)

    wp_second = (
        expected_points(to_mover_cp(int(second_item["score_cp"]), mover))
        if second_item is not None and "score_cp" in second_item
        else 0.0
    )
    v_second = (
        to_mover_cp(int(second_item["score_cp"]), mover)
        if second_item is not None and "score_cp" in second_item
        else -100000
    )

    is_sacrifice, hang_cp, piece_name = detect_sacrifice_and_hang(before, move, after)

    # 1. Book Move (ECO A00-E99 theoretical opening lines)
    if allow_book and ply <= _BOOK_MAX_PLY and out_of_book_streak <= 1:
        book_hit = lookup_book_position(after)
        if book_hit is not None and wp_loss <= 0.08 and wp_played >= 0.36:
            eco, opening_name, _is_exact = book_hit
            opening_str = f"{eco} · {opening_name}"
            return _build_entry(
                ply=ply, san=san, uci=uci, kind="book",
                reason=opening_str, best_san=best_san, wp_loss=wp_loss,
                opening=opening_str,
            )

    # 2. Brilliant (sound piece sacrifice increasing/unlocking advantage)
    if (
        is_sacrifice
        and (wp_loss <= 0.025 or cp_loss <= 25)
        and (wp_played >= 0.52 or v_played >= 10000)
        and (wp_best < 0.95 or v_played >= 10000)
    ):
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="brilliant",
            reason=f"Sound {piece_name} sacrifice increases advantage",
            best_san=best_san, wp_loss=wp_loss,
        )

    # 3. Great Move (single best move with decisive gap over #2)
    is_routine_recapture = (
        prev_capture_sq is not None
        and move.to_square == prev_capture_sq
        and before.is_capture(move)
    )
    is_unique_gap = (
        second_item is not None
        and ((wp_best - wp_second >= 0.12) or (v_best >= 10000 and v_second < 10000))
    )
    if (
        (best_uci == uci or wp_loss <= 0.005)
        and legal_count >= 2
        and is_unique_gap
        and wp_played >= 0.48
        and not is_routine_recapture
    ):
        reason = (
            "Only move that forces checkmate"
            if v_played >= 10000
            else "Only move that secures the advantage"
        )
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="great",
            reason=reason, best_san=best_san, wp_loss=wp_loss,
        )

    # 4. Best Move (Stockfish #1 or tied top move)
    if (best_uci and uci == best_uci) or wp_loss <= 0.005 or cp_loss <= 10:
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="best",
            reason="Stockfish's top choice", best_san=best_san, wp_loss=wp_loss,
        )

    # 5. Excellent (very small drop below best)
    if wp_loss <= 0.025:
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="excellent",
            reason=f"Strong move (best was {best_san})",
            best_san=best_san, wp_loss=wp_loss,
        )

    # 6. Good (Stockfish Top-5 move below excellent)
    if wp_loss <= 0.055 and played_rank in (1, 2, 3, 4, 5):
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="good",
            reason=f"Solid Top-5 Stockfish move (best was {best_san})",
            best_san=best_san, wp_loss=wp_loss,
        )

    # 7. Miss (missed forced mate or missed tactical punishment)
    if v_best >= 10000 and v_played < 10000 and wp_played >= 0.40:
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="miss",
            reason=f"Missed forced checkmate ({best_san})",
            best_san=best_san, wp_loss=wp_loss,
        )
    if prev_opp_wp_loss >= 0.14 and wp_best >= 0.70 and wp_loss >= 0.12 and wp_played >= 0.40:
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="miss",
            reason=f"Missed tactical opportunity ({best_san})",
            best_san=best_san, wp_loss=wp_loss,
        )

    # 8. Blunder (severe drop, hung piece, or allows forced mate)
    if v_best > -10000 and v_played <= -10000:
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="blunder",
            reason=f"Allows forced checkmate (best was {best_san})",
            best_san=best_san, wp_loss=wp_loss,
        )
    if hang_cp >= 250 and wp_loss >= 0.15:
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="blunder",
            reason=f"Leaves {piece_name} vulnerable to capture (best was {best_san})",
            best_san=best_san, wp_loss=wp_loss,
        )
    if wp_loss >= 0.20:
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="blunder",
            reason=f"Severe drop in position (best was {best_san})",
            best_san=best_san, wp_loss=wp_loss,
        )

    # 9. Mistake
    if wp_loss >= 0.10:
        return _build_entry(
            ply=ply, san=san, uci=uci, kind="mistake",
            reason=f"Worsens position (best was {best_san})",
            best_san=best_san, wp_loss=wp_loss,
        )

    # 10. Inaccuracy
    return _build_entry(
        ply=ply, san=san, uci=uci, kind="inaccuracy",
        reason=f"Decreases advantage (best was {best_san})",
        best_san=best_san, wp_loss=wp_loss,
    )


def classify_game_moves(
    moves_uci: list[str],
    scores: list[int],
    top_moves_by_ply: list[list[dict]],
) -> list[dict]:
    """Classify every move in a completed game from Stockfish review outputs."""
    if not moves_uci or len(scores) < len(moves_uci) + 1:
        return []
    board = chess.Board()
    results: list[dict] = []
    out_of_book_streak = 0
    prev_opp_wp_loss = 0.0
    prev_capture_sq: int | None = None

    for idx, uci in enumerate(moves_uci):
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            break
        ply_top = top_moves_by_ply[idx] if idx < len(top_moves_by_ply) else []
        was_capture = board.is_capture(move)
        entry = classify_single_move(
            board,
            move,
            ply_top,
            after_white_cp=int(scores[idx + 1]),
            ply=idx + 1,
            prev_opp_wp_loss=prev_opp_wp_loss,
            prev_capture_sq=prev_capture_sq,
            out_of_book_streak=out_of_book_streak,
            allow_book=True,
        )
        results.append(entry)
        if entry["kind"] == "book":
            out_of_book_streak = 0
        else:
            out_of_book_streak += 1
        prev_opp_wp_loss = float(entry["wp_loss"])
        prev_capture_sq = move.to_square if was_capture else None
        board.push(move)

    return results
