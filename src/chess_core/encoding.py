"""Encode standard chess positions and moves for the policy network."""

from __future__ import annotations

import numpy as np
import chess

INPUT_PLANES = 18
NUM_MOVE_CLASSES = 64 * 64 * 5  # 20,480 classes
ENCODING_VERSION = 1

PROMOTION_TO_ID = {
    None: 0,
    chess.QUEEN: 1,
    chess.ROOK: 2,
    chess.BISHOP: 3,
    chess.KNIGHT: 4,
}
ID_TO_PROMOTION = {value: key for key, value in PROMOTION_TO_ID.items()}


# Plane layout is part of the saved-checkpoint contract:
# 0-5: White P/N/B/R/Q/K; 6-11: Black P/N/B/R/Q/K.
# 12: side to move; 13-16: white K/Q and black K/Q castling rights.
# 17: en-passant target square.
def encode_board(board: chess.Board) -> np.ndarray:
    """Return a float32 array of shape (18, 8, 8)."""
    if board.chess960:
        raise ValueError("Chess960 positions are not supported by this encoder.")

    x = np.zeros((INPUT_PLANES, 8, 8), dtype=np.float32)

    for square, piece in board.piece_map().items():
        plane = piece.piece_type - 1
        if piece.color == chess.BLACK:
            plane += 6
        x[plane, chess.square_rank(square), chess.square_file(square)] = 1.0

    x[12, :, :] = float(board.turn == chess.WHITE)
    x[13, :, :] = float(board.has_kingside_castling_rights(chess.WHITE))
    x[14, :, :] = float(board.has_queenside_castling_rights(chess.WHITE))
    x[15, :, :] = float(board.has_kingside_castling_rights(chess.BLACK))
    x[16, :, :] = float(board.has_queenside_castling_rights(chess.BLACK))

    if board.ep_square is not None:
        x[17, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1.0

    return x


def decode_board(encoded: np.ndarray) -> chess.Board:
    """Reconstruct the legal-move-relevant part of a board from 18 planes.

    Move history, halfmove clock and repetition history cannot be recovered
    from this tensor. They are intentionally not used for policy move legality.
    """
    x = np.asarray(encoded)
    if x.shape != (INPUT_PLANES, 8, 8):
        raise ValueError(
            f"Expected encoded board shape {(INPUT_PLANES, 8, 8)}, got {x.shape}."
        )

    board = chess.Board(None)

    # Piece planes must be binary one-hot occupancy maps. Build bitboards
    # directly (square index = rank * 8 + file) instead of per-square calls.
    piece_mask = x[:12] > 0.5
    overlap = piece_mask.sum(axis=0) > 1
    if overlap.any():
        row, col = np.argwhere(overlap)[0]
        raise ValueError(f"Multiple pieces encoded on square ({row}, {col}).")
    bbs = [
        int(value)
        for value in np.packbits(
            piece_mask.reshape(12, 64), axis=1, bitorder="little"
        ).view("<u8").ravel()
    ]
    board.pawns = bbs[0] | bbs[6]
    board.knights = bbs[1] | bbs[7]
    board.bishops = bbs[2] | bbs[8]
    board.rooks = bbs[3] | bbs[9]
    board.queens = bbs[4] | bbs[10]
    board.kings = bbs[5] | bbs[11]
    white_bb = bbs[0] | bbs[1] | bbs[2] | bbs[3] | bbs[4] | bbs[5]
    black_bb = bbs[6] | bbs[7] | bbs[8] | bbs[9] | bbs[10] | bbs[11]
    board.occupied_co[chess.WHITE] = white_bb
    board.occupied_co[chess.BLACK] = black_bb
    board.occupied = white_bb | black_bb
    board.promoted = 0

    def _is_constant(plane_values: np.ndarray) -> bool:
        first = plane_values[0, 0]
        return bool(np.all(plane_values == first) or np.allclose(plane_values, first))

    side_plane = x[12]
    if not _is_constant(side_plane):
        raise ValueError("Side-to-move plane must be constant across the board.")
    board.turn = chess.WHITE if float(side_plane[0, 0]) >= 0.5 else chess.BLACK

    rights = chess.BB_EMPTY
    rights_planes = (
        (13, chess.BB_H1),
        (14, chess.BB_A1),
        (15, chess.BB_H8),
        (16, chess.BB_A8),
    )
    for plane, square_bit in rights_planes:
        values = x[plane]
        if not _is_constant(values):
            raise ValueError(f"Castling-right plane {plane} must be constant.")
        if float(values[0, 0]) >= 0.5:
            rights |= square_bit
    board.castling_rights = rights

    ep_mask = x[17] > 0.5
    if ep_mask.any():
        ep_squares = np.argwhere(ep_mask)
        if len(ep_squares) > 1:
            raise ValueError("En-passant plane contains more than one target square.")
        row, col = ep_squares[0]
        board.ep_square = chess.square(int(col), int(row))
    else:
        board.ep_square = None

    board.halfmove_clock = 0
    board.fullmove_number = 1
    board.clear_stack()
    return board


def move_to_index(move: chess.Move) -> int:
    """Map a from-square/to-square/promotion combination to [0, 20479]."""
    if move.promotion not in PROMOTION_TO_ID:
        raise ValueError(f"Unsupported promotion type: {move.promotion}")
    promotion_id = PROMOTION_TO_ID[move.promotion]
    index = (move.from_square * 64 + move.to_square) * 5 + promotion_id
    if not 0 <= index < NUM_MOVE_CLASSES:
        raise ValueError(f"Move index out of range: {index}")
    return index


def index_to_move(index: int) -> chess.Move:
    """Decode a policy class into a UCI move (legality is checked separately)."""
    index = int(index)
    if not 0 <= index < NUM_MOVE_CLASSES:
        raise ValueError(f"Move index must be in [0, {NUM_MOVE_CLASSES - 1}].")

    from_to, promotion_id = divmod(index, 5)
    from_square, to_square = divmod(from_to, 64)
    promotion = ID_TO_PROMOTION[promotion_id]
    return chess.Move(from_square, to_square, promotion=promotion)
