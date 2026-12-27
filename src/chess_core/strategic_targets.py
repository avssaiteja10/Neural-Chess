"""Transparent rule-derived strategic and tactical targets for Phase 3.

All five continuous strategic targets are from the side-to-move perspective
and lie in [-1, 1]. Four binary tactical indicators are position labels, not
engine evaluations or claims that every tactical motif is detected.
"""

from __future__ import annotations

import math

import chess
import numpy as np

STRATEGY_TARGET_NAMES = (
    "material_balance",
    "center_control",
    "mobility_balance",
    "king_safety_balance",
    "pawn_structure_balance",
)
TACTIC_TARGET_NAMES = (
    "side_to_move_in_check",
    "fork_available",
    "opponent_piece_pinned",
    "hanging_opponent_piece",
)

_MATERIAL_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.2,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
}
_CENTER_SQUARES = (chess.D4, chess.E4, chess.D5, chess.E5)


def _relative(white_score: float, black_score: float, turn: chess.Color) -> float:
    difference = white_score - black_score
    if turn == chess.BLACK:
        difference = -difference
    return difference


def _material_score(board: chess.Board, color: chess.Color) -> float:
    return sum(
        _MATERIAL_VALUES.get(piece.piece_type, 0.0)
        for piece in board.piece_map().values()
        if piece.color == color
    )


def _center_score(board: chess.Board, color: chess.Color) -> float:
    score = 0.0
    for square in _CENTER_SQUARES:
        piece = board.piece_at(square)
        if piece is not None and piece.color == color:
            score += 1.0
        if board.is_attacked_by(color, square):
            score += 0.5
    return score


def _mobility_score(board: chess.Board, color: chess.Color) -> float:
    position = board.copy(stack=False)
    position.turn = color
    if color != board.turn:
        # En-passant is only available to the side that just made the double push.
        position.ep_square = None
    return float(position.legal_moves.count())


def _king_safety_score(board: chess.Board, color: chess.Color) -> float:
    king_square = board.king(color)
    if king_square is None:
        return -5.0

    king_file = chess.square_file(king_square)
    king_rank = chess.square_rank(king_square)
    attacked_zone_squares = 0
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            file_index = king_file + df
            rank_index = king_rank + dr
            if 0 <= file_index < 8 and 0 <= rank_index < 8:
                square = chess.square(file_index, rank_index)
                if board.is_attacked_by(not color, square):
                    attacked_zone_squares += 1

    forward = 1 if color == chess.WHITE else -1
    shield_pawns = 0
    shield_rank = king_rank + forward
    if 0 <= shield_rank < 8:
        for file_index in (king_file - 1, king_file, king_file + 1):
            if 0 <= file_index < 8:
                piece = board.piece_at(chess.square(file_index, shield_rank))
                if piece == chess.Piece(chess.PAWN, color):
                    shield_pawns += 1

    castling_options = int(board.has_kingside_castling_rights(color)) + int(
        board.has_queenside_castling_rights(color)
    )
    is_checked = board.is_attacked_by(not color, king_square)

    return (
        0.65 * shield_pawns
        + 0.35 * castling_options
        - 0.40 * attacked_zone_squares
        - (1.5 if is_checked else 0.0)
    )


def _pawn_structure_score(board: chess.Board, color: chess.Color) -> float:
    pawns = {
        square
        for square, piece in board.piece_map().items()
        if piece.piece_type == chess.PAWN and piece.color == color
    }
    enemy_pawns = {
        square
        for square, piece in board.piece_map().items()
        if piece.piece_type == chess.PAWN and piece.color != color
    }

    by_file = [0] * 8
    for square in pawns:
        by_file[chess.square_file(square)] += 1

    score = -0.50 * sum(max(0, count - 1) for count in by_file)

    for square in pawns:
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)

        has_neighboring_file_pawn = any(
            by_file[adjacent_file] > 0
            for adjacent_file in (file_index - 1, file_index + 1)
            if 0 <= adjacent_file < 8
        )
        if not has_neighboring_file_pawn:
            score -= 0.35

        passed = True
        for enemy_square in enemy_pawns:
            enemy_file = chess.square_file(enemy_square)
            enemy_rank = chess.square_rank(enemy_square)
            if abs(enemy_file - file_index) > 1:
                continue
            if color == chess.WHITE and enemy_rank > rank_index:
                passed = False
                break
            if color == chess.BLACK and enemy_rank < rank_index:
                passed = False
                break

        if passed:
            progress = rank_index if color == chess.WHITE else 7 - rank_index
            score += 0.15 * max(0, progress - 1)

    return score


def _tactical_indicators(board: chess.Board) -> np.ndarray:
    mover = board.turn
    opponent = not mover
    fork_available = False
    pinned_opponent_piece = False
    hanging_opponent_piece = False

    for square, piece in board.piece_map().items():
        if piece.color == mover:
            valuable_targets = 0
            for target_square in board.attacks(square):
                target = board.piece_at(target_square)
                if (
                    target is not None
                    and target.color == opponent
                    and target.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
                ):
                    valuable_targets += 1
            if valuable_targets >= 2:
                fork_available = True

        elif piece.color == opponent and piece.piece_type != chess.KING:
            if board.is_pinned(opponent, square):
                pinned_opponent_piece = True

            if piece.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                attacked = board.is_attacked_by(mover, square)
                defended = board.is_attacked_by(opponent, square)
                if attacked and not defended:
                    hanging_opponent_piece = True

    return np.asarray(
        [
            float(board.is_check()),
            float(fork_available),
            float(pinned_opponent_piece),
            float(hanging_opponent_piece),
        ],
        dtype=np.float32,
    )


def generate_strategic_targets(board: chess.Board) -> tuple[np.ndarray, np.ndarray]:
    """Return (five continuous strategic targets, four tactical indicators).

    Continuous features are bounded, normalized relative signals from the
    player-to-move's point of view. These are transparent heuristic labels,
    not Stockfish centipawn evaluations.
    """
    if board.chess960:
        raise ValueError("Phase 3 target generation supports standard chess only.")
    if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
        raise ValueError("Position must contain both kings.")

    white_material = _material_score(board, chess.WHITE)
    black_material = _material_score(board, chess.BLACK)
    material = math.tanh(_relative(white_material, black_material, board.turn) / 10.0)

    white_center = _center_score(board, chess.WHITE)
    black_center = _center_score(board, chess.BLACK)
    center = math.tanh(_relative(white_center, black_center, board.turn) / 4.0)

    white_mobility = _mobility_score(board, chess.WHITE)
    black_mobility = _mobility_score(board, chess.BLACK)
    mobility = math.tanh(_relative(white_mobility, black_mobility, board.turn) / 16.0)

    white_king_safety = _king_safety_score(board, chess.WHITE)
    black_king_safety = _king_safety_score(board, chess.BLACK)
    king_safety = math.tanh(
        _relative(white_king_safety, black_king_safety, board.turn) / 4.0
    )

    white_pawns = _pawn_structure_score(board, chess.WHITE)
    black_pawns = _pawn_structure_score(board, chess.BLACK)
    pawn_structure = math.tanh(
        _relative(white_pawns, black_pawns, board.turn) / 3.0
    )

    strategic = np.asarray(
        [material, center, mobility, king_safety, pawn_structure],
        dtype=np.float32,
    )
    tactics = _tactical_indicators(board)
    return strategic, tactics
