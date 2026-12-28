"""Fast, strictly color-symmetric tapered evaluation (score from White's view)."""

from __future__ import annotations

import chess

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

_PHASE_WEIGHTS = {
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
}


def _from_top_down(table: tuple[int, ...]) -> tuple[int, ...]:
    """Convert a rank-8-to-rank-1 tuple into python-chess square index order."""
    out = [0] * 64
    for r in range(8):
        for f in range(8):
            out[(7 - r) * 8 + f] = table[r * 8 + f]
    return tuple(out)


# Simplified Evaluation Function (Michniewski) centipawn tables, rank 8 -> rank 1.
PAWN_PST = _from_top_down((
     0,   0,   0,   0,   0,   0,   0,   0,
    80,  80,  80,  80,  80,  80,  80,  80,
    45,  45,  50,  60,  60,  50,  45,  45,
    18,  20,  26,  35,  35,  26,  20,  18,
     5,   5,  14,  28,  28,  10,   5,   5,
     4,  -2,  -6,   4,   4,  -4,  -2,   4,
     5,  10,  10, -20, -20,  10,  10,   5,
     0,   0,   0,   0,   0,   0,   0,   0,
))

KNIGHT_PST = _from_top_down((
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -30,   0,  12,  16,  16,  12,   0, -30,
    -30,   5,  16,  22,  22,  16,   5, -30,
    -30,   0,  16,  22,  22,  16,   0, -30,
    -30,   5,  12,  16,  16,  12,   5, -30,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
))

BISHOP_PST = _from_top_down((
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   6,  10,  10,   6,   0, -10,
    -10,   6,   6,  12,  12,   6,   6, -10,
    -10,   0,  10,  12,  12,  10,   0, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   8,   0,   0,   0,   0,   8, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
))

ROOK_PST = _from_top_down((
     0,   0,   0,   0,   0,   0,   0,   0,
    12,  18,  18,  18,  18,  18,  18,  12,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
     0,   0,   0,   6,   6,   0,   0,   0,
))

QUEEN_PST = _from_top_down((
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,   5,   5,   5,   0, -10,
     -5,   0,   5,   5,   5,   5,   0,  -5,
      0,   0,   5,   5,   5,   5,   0,  -5,
    -10,   5,   5,   5,   5,   5,   0, -10,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20,
))

KING_MG_PST = _from_top_down((
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
     16,  16,   0,   0,   0,   0,  16,  16,
     20,  30,  12,   0,   0,  10,  30,  20,
))

KING_EG_PST = _from_top_down((
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
))

_PSTS = {
    chess.PAWN: PAWN_PST,
    chess.KNIGHT: KNIGHT_PST,
    chess.BISHOP: BISHOP_PST,
    chess.ROOK: ROOK_PST,
    chess.QUEEN: QUEEN_PST,
}

_PASSED_BONUS = (0, 8, 15, 28, 50, 85, 135, 0)
_W_HOME_MINORS = chess.BB_B1 | chess.BB_G1 | chess.BB_C1 | chess.BB_F1
_B_HOME_MINORS = chess.BB_B8 | chess.BB_G8 | chess.BB_C8 | chess.BB_F8
_W_QUEEN_HOME_RANKS = chess.BB_RANK_1 | chess.BB_RANK_2
_B_QUEEN_HOME_RANKS = chess.BB_RANK_8 | chess.BB_RANK_7

# Precompute passed-pawn masks per color & square.
_ADJ_FILE_MASKS = tuple(
    (chess.BB_FILES[f - 1] if f > 0 else 0) | (chess.BB_FILES[f + 1] if f < 7 else 0)
    for f in range(8)
)
_PASSED_MASKS = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
for _sq in range(64):
    _f = chess.square_file(_sq)
    _r = chess.square_rank(_sq)
    _files_mask = chess.BB_FILES[_f] | _ADJ_FILE_MASKS[_f]
    _w_ahead = 0
    for _rr in range(_r + 1, 8):
        _w_ahead |= chess.BB_RANKS[_rr]
    _b_ahead = 0
    for _rr in range(0, _r):
        _b_ahead |= chess.BB_RANKS[_rr]
    _PASSED_MASKS[chess.WHITE][_sq] = _files_mask & _w_ahead
    _PASSED_MASKS[chess.BLACK][_sq] = _files_mask & _b_ahead


def center_bonus(file_index: int, rank_index: int) -> float:
    """Small bonus for proximity to the centre; max at d4/e4/d5/e5."""
    distance = abs(file_index - 3.5) + abs(rank_index - 3.5)
    return max(0.0, 7.0 - 2.0 * distance)


def piece_square_bonus(
    piece_type: int,
    color: chess.Color,
    square: int,
    endgame_weight: float = 0.0,
) -> float:
    """O(1) color-symmetric piece-square bonus for evaluation & move ordering."""
    idx = square if color == chess.WHITE else (square ^ 56)
    if piece_type == chess.KING:
        return (1.0 - endgame_weight) * KING_MG_PST[idx] + endgame_weight * KING_EG_PST[idx]
    table = _PSTS.get(piece_type)
    return float(table[idx]) if table is not None else 0.0


def evaluate_position(board: chess.Board) -> float:
    """Return a strictly color-symmetric centipawn score (positive = White)."""
    score = 0.0
    phase = 0

    for piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        pval = PIECE_VALUES[piece_type]
        pst = _PSTS[piece_type]
        pw = _PHASE_WEIGHTS.get(piece_type, 0)

        w_mask = board.pieces_mask(piece_type, chess.WHITE)
        for sq in chess.scan_forward(w_mask):
            score += pval + pst[sq]
            phase += pw

        b_mask = board.pieces_mask(piece_type, chess.BLACK)
        for sq in chess.scan_forward(b_mask):
            score -= pval + pst[sq ^ 56]
            phase += pw

    eg_weight = 1.0 - min(24, phase) / 24.0
    mg_weight = 1.0 - eg_weight

    # Kings (tapered middlegame/endgame PST)
    w_king = board.king(chess.WHITE)
    b_king = board.king(chess.BLACK)
    if w_king is not None:
        score += mg_weight * KING_MG_PST[w_king] + eg_weight * KING_EG_PST[w_king]
    if b_king is not None:
        bk_idx = b_king ^ 56
        score -= mg_weight * KING_MG_PST[bk_idx] + eg_weight * KING_EG_PST[bk_idx]

    # Bishop pair
    if chess.popcount(board.pieces_mask(chess.BISHOP, chess.WHITE)) >= 2:
        score += 32.0
    if chess.popcount(board.pieces_mask(chess.BISHOP, chess.BLACK)) >= 2:
        score -= 32.0

    # Pawn structure (doubled, isolated, passed) & rook open/semi-open files
    w_pawns = board.pieces_mask(chess.PAWN, chess.WHITE)
    b_pawns = board.pieces_mask(chess.PAWN, chess.BLACK)

    # Connected pawn chains & pawn attacks threatening minor/major pieces (O(1) bitboards)
    w_pawn_attacks = ((w_pawns & ~chess.BB_FILE_A) << 7) | ((w_pawns & ~chess.BB_FILE_H) << 9)
    b_pawn_attacks = ((b_pawns & ~chess.BB_FILE_A) >> 9) | ((b_pawns & ~chess.BB_FILE_H) >> 7)
    score += 6.0 * (chess.popcount(w_pawns & w_pawn_attacks) - chess.popcount(b_pawns & b_pawn_attacks))
    w_non_kp = board.occupied_co[chess.WHITE] & ~w_pawns & ~(chess.BB_SQUARES[w_king] if w_king is not None else 0)
    b_non_kp = board.occupied_co[chess.BLACK] & ~b_pawns & ~(chess.BB_SQUARES[b_king] if b_king is not None else 0)
    score -= 26.0 * chess.popcount(w_non_kp & b_pawn_attacks)
    score += 26.0 * chess.popcount(b_non_kp & w_pawn_attacks)

    # Opening development & premature queen exposure discipline
    if mg_weight > 0.20:
        w_minors = board.pieces_mask(chess.KNIGHT, chess.WHITE) | board.pieces_mask(chess.BISHOP, chess.WHITE)
        b_minors = board.pieces_mask(chess.KNIGHT, chess.BLACK) | board.pieces_mask(chess.BISHOP, chess.BLACK)
        w_undev = chess.popcount(w_minors & _W_HOME_MINORS)
        b_undev = chess.popcount(b_minors & _B_HOME_MINORS)
        score -= 9.0 * mg_weight * w_undev
        score += 9.0 * mg_weight * b_undev
        if w_undev >= 2 and (board.pieces_mask(chess.QUEEN, chess.WHITE) & ~_W_QUEEN_HOME_RANKS):
            score -= 16.0 * mg_weight
        if b_undev >= 2 and (board.pieces_mask(chess.QUEEN, chess.BLACK) & ~_B_QUEEN_HOME_RANKS):
            score += 16.0 * mg_weight

    for f in range(8):
        f_mask = chess.BB_FILES[f]
        adj_mask = _ADJ_FILE_MASKS[f]
        wc = chess.popcount(w_pawns & f_mask)
        bc = chess.popcount(b_pawns & f_mask)
        if wc > 1:
            score -= 12.0 * (wc - 1)
        if bc > 1:
            score += 12.0 * (bc - 1)
        if wc and not (w_pawns & adj_mask):
            score -= 12.0 * wc
        if bc and not (b_pawns & adj_mask):
            score += 12.0 * bc

    for sq in chess.scan_forward(w_pawns):
        if not (b_pawns & _PASSED_MASKS[chess.WHITE][sq]):
            score += _PASSED_BONUS[chess.square_rank(sq)]
    for sq in chess.scan_forward(b_pawns):
        if not (w_pawns & _PASSED_MASKS[chess.BLACK][sq]):
            score -= _PASSED_BONUS[7 - chess.square_rank(sq)]

    for sq in chess.scan_forward(board.pieces_mask(chess.ROOK, chess.WHITE)):
        f_mask = chess.BB_FILES[chess.square_file(sq)]
        if not (w_pawns & f_mask):
            score += 18.0 if not (b_pawns & f_mask) else 10.0
    for sq in chess.scan_forward(board.pieces_mask(chess.ROOK, chess.BLACK)):
        f_mask = chess.BB_FILES[chess.square_file(sq)]
        if not (b_pawns & f_mask):
            score -= 18.0 if not (w_pawns & f_mask) else 10.0

    # Castled king pawn shield (scaled down in the endgame)
    if mg_weight > 0.01:
        shield_bonus = 10.0 * mg_weight
        if w_king is not None and chess.square_rank(w_king) == 0:
            wf = chess.square_file(w_king)
            if wf >= 5:
                for sf in (5, 6, 7):
                    if w_pawns & (chess.BB_FILES[sf] & (chess.BB_RANKS[1] | chess.BB_RANKS[2])):
                        score += shield_bonus
            elif wf <= 2:
                for sf in (0, 1, 2):
                    if w_pawns & (chess.BB_FILES[sf] & (chess.BB_RANKS[1] | chess.BB_RANKS[2])):
                        score += shield_bonus
        if b_king is not None and chess.square_rank(b_king) == 7:
            bf = chess.square_file(b_king)
            if bf >= 5:
                for sf in (5, 6, 7):
                    if b_pawns & (chess.BB_FILES[sf] & (chess.BB_RANKS[6] | chess.BB_RANKS[5])):
                        score -= shield_bonus
            elif bf <= 2:
                for sf in (0, 1, 2):
                    if b_pawns & (chess.BB_FILES[sf] & (chess.BB_RANKS[6] | chess.BB_RANKS[5])):
                        score -= shield_bonus

    return score
