"""Alpha-beta search with symmetric ordering, quiescence, TT, and GM policy prior."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from threading import Event

import chess

from src.chess_core.evaluation import PIECE_VALUES, evaluate_position, piece_square_bonus
from src.chess_core.game_state import automatic_outcome, can_claim_draw

MATE_SCORE = 1_000_000.0
INF = math.inf

_TT_EXACT = 0
_TT_LOWER = 1
_TT_UPPER = 2
_MAX_TT_ENTRIES = 131_072
_MAX_Q_DEPTH = 4


class SearchInterrupted(Exception):
    """Internal signal used to return the best legal move before a deadline."""


def _check_search_stop(
    deadline: float | None,
    stop_event: Event | None,
) -> None:
    if stop_event is not None and stop_event.is_set():
        raise SearchInterrupted
    if deadline is not None and time.monotonic() >= deadline:
        raise SearchInterrupted


def _terminal_score(board: chess.Board, ply: int) -> float | None:
    """Return a White-perspective terminal score, or None if play continues."""
    outcome = automatic_outcome(board)
    if outcome is None:
        return None
    if outcome.termination == chess.Termination.CHECKMATE:
        return (MATE_SCORE - ply) if outcome.winner == chess.WHITE else (-MATE_SCORE + ply)
    return 0.0


def _capture_victim_value(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        return PIECE_VALUES[chess.PAWN]
    victim = board.piece_at(move.to_square)
    return PIECE_VALUES[victim.piece_type] if victim else 0


def _move_order_score(
    board: chess.Board,
    move: chess.Move,
    *,
    tt_move: chess.Move | None = None,
    killers: tuple[chess.Move, ...] = (),
    history: dict[tuple[bool, int, int], int] | None = None,
) -> float:
    """Strictly color-symmetric move ordering (TT, MVV-LVA, promos, killers, PST)."""
    if tt_move is not None and move == tt_move:
        return 100_000.0

    attacker = board.piece_at(move.from_square)
    attacker_type = attacker.piece_type if attacker else chess.PAWN
    attacker_value = PIECE_VALUES[attacker_type]
    victim_value = _capture_victim_value(board, move)

    if victim_value:
        return 20_000.0 + 10.0 * victim_value - attacker_value
    if move.promotion:
        return 18_000.0 + PIECE_VALUES[move.promotion]
    if killers and move in killers:
        return 9_000.0
    if board.is_castling(move):
        return 450.0

    pst_gain = piece_square_bonus(attacker_type, board.turn, move.to_square) - piece_square_bonus(
        attacker_type, board.turn, move.from_square
    )
    hist_bonus = history.get((board.turn, move.from_square, move.to_square), 0) if history else 0
    # Color-symmetric center tie-breaker eliminates a1..h8 flank bias.
    center_tie = 3.5 - abs(chess.square_file(move.to_square) - 3.5)
    return 10.0 * pst_gain + min(300.0, hist_bonus * 0.5) + center_tie


def _ordered_moves(
    board: chess.Board,
    limit: int | None = None,
    *,
    tt_move: chess.Move | None = None,
    killers: tuple[chess.Move, ...] = (),
    history: dict[tuple[bool, int, int], int] | None = None,
    ply: int = 0,
) -> list[chess.Move]:
    moves = list(board.legal_moves)
    moves.sort(
        key=lambda move: _move_order_score(
            board, move, tt_move=tt_move, killers=killers, history=history
        ),
        reverse=True,
    )
    if limit is None or board.is_check():
        return moves
    # Give high-level search extra quiet-move visibility near the root.
    effective_limit = (limit + 6) if (limit >= 10 and ply <= 2) else limit
    # Always keep captures, promotions, and TT move even if beam_width is small.
    kept: list[chess.Move] = []
    quiet_count = 0
    for move in moves:
        is_tactical = (
            (tt_move is not None and move == tt_move)
            or board.is_capture(move)
            or move.promotion is not None
        )
        if is_tactical:
            kept.append(move)
        elif quiet_count < effective_limit:
            kept.append(move)
            quiet_count += 1
    return kept


def _quiesce(
    board: chess.Board,
    alpha: float,
    beta: float,
    ply: int,
    q_depth: int,
    deadline: float | None = None,
    stop_event: Event | None = None,
) -> float:
    """Bounded capture/promotion/check-evasion search to eliminate horizon blunders."""
    _check_search_stop(deadline, stop_event)
    terminal = _terminal_score(board, ply)
    if terminal is not None:
        return terminal

    in_check = board.is_check()
    stand_pat = evaluate_position(board) if not in_check else (
        -INF if board.turn == chess.WHITE else INF
    )

    if not in_check:
        if board.turn == chess.WHITE:
            if stand_pat >= beta:
                return stand_pat
            if stand_pat > alpha:
                alpha = stand_pat
        else:
            if stand_pat <= alpha:
                return stand_pat
            if stand_pat < beta:
                beta = stand_pat
        if q_depth <= 0:
            return stand_pat
        candidates = [
            m for m in board.legal_moves if board.is_capture(m) or m.promotion is not None
        ]
    else:
        if q_depth <= 0:
            return evaluate_position(board)
        candidates = list(board.legal_moves)

    candidates.sort(
        key=lambda m: _move_order_score(board, m),
        reverse=True,
    )

    best = stand_pat
    for move in candidates:
        if not in_check and move.promotion is None:
            gain = _capture_victim_value(board, move) + 200.0
            if board.turn == chess.WHITE and stand_pat + gain < alpha:
                continue
            if board.turn == chess.BLACK and stand_pat - gain > beta:
                continue

        _check_search_stop(deadline, stop_event)
        board.push(move)
        try:
            score = _quiesce(board, alpha, beta, ply + 1, q_depth - 1, deadline, stop_event)
        finally:
            board.pop()

        if board.turn == chess.WHITE:
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        else:
            if score < best:
                best = score
            if best < beta:
                beta = best
            if alpha >= beta:
                break

    return best


def _minimax(
    board: chess.Board,
    depth: int,
    alpha: float,
    beta: float,
    ply: int,
    beam_width: int | None,
    value_evaluator: Callable[[chess.Board], float] | None = None,
    deadline: float | None = None,
    stop_event: Event | None = None,
    *,
    tt: dict | None = None,
    killer_moves: dict[int, list[chess.Move]] | None = None,
    history: dict[tuple[bool, int, int], int] | None = None,
    max_q_depth: int = _MAX_Q_DEPTH,
) -> float:
    """Return a position score from White's perspective."""
    _check_search_stop(deadline, stop_event)
    terminal = _terminal_score(board, ply)
    if terminal is not None:
        return terminal

    # Detect 2-fold repetition or 50-move draw inside the search tree so winning
    # positions avoid shuffling into draws and losing positions seek repetition.
    if ply > 0 and (board.is_repetition(2) or board.can_claim_fifty_moves()):
        return 0.0

    orig_alpha, orig_beta = alpha, beta
    tt_move: chess.Move | None = None
    key = None
    claimable = can_claim_draw(board)
    if tt is not None and not claimable:
        key = board._transposition_key()
        entry = tt.get(key)
        if entry is not None:
            e_depth, e_flag, e_score, e_move = entry
            tt_move = e_move
            if e_depth >= depth:
                if e_flag == _TT_EXACT:
                    return e_score
                if e_flag == _TT_LOWER and e_score > alpha:
                    alpha = e_score
                elif e_flag == _TT_UPPER and e_score < beta:
                    beta = e_score
                if alpha >= beta:
                    return e_score

    if depth <= 0:
        if value_evaluator is None:
            score = _quiesce(board, alpha, beta, ply, max_q_depth, deadline, stop_event)
        else:
            heuristic_score = evaluate_position(board)
            neural_value = max(-1.0, min(1.0, float(value_evaluator(board))))
            neural_score = neural_value * 1000.0
            heuristic_score = max(-1500.0, min(1500.0, heuristic_score))
            score = 0.70 * neural_score + 0.30 * heuristic_score

        if claimable:
            score = max(score, 0.0) if board.turn == chess.WHITE else min(score, 0.0)
        return score

    killers = tuple(killer_moves.get(ply, ())) if killer_moves is not None else ()
    in_check = board.is_check()
    moves = _ordered_moves(
        board,
        beam_width,
        tt_move=tt_move,
        killers=killers,
        history=history,
        ply=ply,
    )
    if not moves:
        return 0.0

    best_move: chess.Move | None = None
    if board.turn == chess.WHITE:
        best = 0.0 if claimable else -INF
        alpha = max(alpha, best)
        if alpha >= beta:
            return best
        for move_idx, move in enumerate(moves):
            _check_search_stop(deadline, stop_event)
            is_quiet = not board.is_capture(move) and move.promotion is None
            board.push(move)
            try:
                if depth >= 3 and move_idx >= 4 and is_quiet and not in_check and not board.is_check():
                    score = _minimax(
                        board, depth - 2, alpha, beta, ply + 1, beam_width,
                        value_evaluator, deadline, stop_event,
                        tt=tt, killer_moves=killer_moves, history=history,
                        max_q_depth=max_q_depth,
                    )
                    if score > alpha:
                        score = _minimax(
                            board, depth - 1, alpha, beta, ply + 1, beam_width,
                            value_evaluator, deadline, stop_event,
                            tt=tt, killer_moves=killer_moves, history=history,
                            max_q_depth=max_q_depth,
                        )
                else:
                    score = _minimax(
                        board, depth - 1, alpha, beta, ply + 1, beam_width,
                        value_evaluator, deadline, stop_event,
                        tt=tt, killer_moves=killer_moves, history=history,
                        max_q_depth=max_q_depth,
                    )
            finally:
                board.pop()

            if score > best:
                best = score
                best_move = move
            if best > alpha:
                alpha = best
            if alpha >= beta:
                if is_quiet:
                    if killer_moves is not None:
                        slot = killer_moves.setdefault(ply, [])
                        if move not in slot:
                            slot.insert(0, move)
                            del slot[2:]
                    if history is not None:
                        hk = (chess.WHITE, move.from_square, move.to_square)
                        history[hk] = history.get(hk, 0) + depth * depth
                break
    else:
        best = 0.0 if claimable else INF
        beta = min(beta, best)
        if alpha >= beta:
            return best
        for move_idx, move in enumerate(moves):
            _check_search_stop(deadline, stop_event)
            is_quiet = not board.is_capture(move) and move.promotion is None
            board.push(move)
            try:
                if depth >= 3 and move_idx >= 4 and is_quiet and not in_check and not board.is_check():
                    score = _minimax(
                        board, depth - 2, alpha, beta, ply + 1, beam_width,
                        value_evaluator, deadline, stop_event,
                        tt=tt, killer_moves=killer_moves, history=history,
                        max_q_depth=max_q_depth,
                    )
                    if score < beta:
                        score = _minimax(
                            board, depth - 1, alpha, beta, ply + 1, beam_width,
                            value_evaluator, deadline, stop_event,
                            tt=tt, killer_moves=killer_moves, history=history,
                            max_q_depth=max_q_depth,
                        )
                else:
                    score = _minimax(
                        board, depth - 1, alpha, beta, ply + 1, beam_width,
                        value_evaluator, deadline, stop_event,
                        tt=tt, killer_moves=killer_moves, history=history,
                        max_q_depth=max_q_depth,
                    )
            finally:
                board.pop()

            if score < best:
                best = score
                best_move = move
            if best < beta:
                beta = best
            if alpha >= beta:
                if is_quiet:
                    if killer_moves is not None:
                        slot = killer_moves.setdefault(ply, [])
                        if move not in slot:
                            slot.insert(0, move)
                            del slot[2:]
                    if history is not None:
                        hk = (chess.BLACK, move.from_square, move.to_square)
                        history[hk] = history.get(hk, 0) + depth * depth
                break

    if tt is not None and key is not None and abs(best) < MATE_SCORE - 500:
        if len(tt) >= _MAX_TT_ENTRIES:
            tt.clear()
        if best <= orig_alpha:
            flag = _TT_UPPER
        elif best >= orig_beta:
            flag = _TT_LOWER
        else:
            flag = _TT_EXACT
        tt[key] = (depth, flag, best, best_move)

    return best


def _compute_root_policy_priors(
    legal_moves: list[chess.Move],
    root_policy_scores: dict[chess.Move, float] | None,
) -> dict[chess.Move, float]:
    """Convert raw neural policy logits into bounded centipawn priors.

    Total swing is capped near ~1 pawn so GM intuition guides equal/quiet
    positions while tactical captures/blunders/mates always override it.
    """
    if not root_policy_scores:
        return {}
    logits = [float(root_policy_scores.get(m, -20.0)) for m in legal_moves]
    max_logit = max(logits)
    exps = [math.exp(max(-40.0, v - max_logit)) for v in logits]
    total = sum(exps) or 1.0
    log_total = math.log(total)
    priors: dict[chess.Move, float] = {}
    for move, logit, exp_v in zip(legal_moves, logits, exps):
        prob = exp_v / total
        log_p = max(-4.0, (logit - max_logit) - log_total)
        priors[move] = 32.0 * prob + 8.0 * log_p
    return priors


def choose_search_move(
    board: chess.Board,
    depth: int = 2,
    beam_width: int | None = 8,
    root_policy_scores: dict[chess.Move, float] | None = None,
    value_evaluator: Callable[[chess.Board], float] | None = None,
    deadline: float | None = None,
    stop_event: Event | None = None,
) -> chess.Move | None:
    """Choose a legal move with iterative-deepening alpha-beta + GM policy prior."""
    if automatic_outcome(board) is not None:
        return None

    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return None
    if depth < 1:
        raise ValueError("depth must be at least 1")
    if beam_width is not None and beam_width < 1:
        raise ValueError("beam_width must be at least 1 or None")

    priors = _compute_root_policy_priors(legal_moves, root_policy_scores)
    root_turn = board.turn

    if root_policy_scores:
        legal_moves.sort(
            key=lambda move: (
                root_policy_scores.get(move, -1e9),
                _move_order_score(board, move),
            ),
            reverse=True,
        )
    else:
        legal_moves.sort(
            key=lambda move: _move_order_score(board, move),
            reverse=True,
        )

    if beam_width is not None and not board.is_check():
        kept: list[chess.Move] = []
        for idx, move in enumerate(legal_moves):
            if idx < beam_width or board.is_capture(move) or move.promotion is not None:
                kept.append(move)
        legal_moves = kept

    best_move = legal_moves[0]
    completed_depth = 0
    q_depth = min(_MAX_Q_DEPTH, max(1, int(depth)))
    tt: dict = {}
    killer_moves: dict[int, list[chess.Move]] = {}
    history: dict[tuple[bool, int, int], int] = {}

    for current_depth in range(1, depth + 1):
        prior_scale = 1.0 / (1.0 + 0.30 * max(0, current_depth - 2))
        prior_slack = (
            ((max(priors.values()) - min(priors.values())) * prior_scale + 2.0)
            if priors else 0.0
        )
        iteration_moves = [best_move] + [m for m in legal_moves if m != best_move]
        iteration_best_move = best_move
        iteration_best_combined = -INF if root_turn == chess.WHITE else INF
        alpha, beta = -INF, INF
        searched_any = False
        first_move_done = False
        partial_best_move = best_move
        scored_moves: list[tuple[float, chess.Move]] = []

        try:
            _check_search_stop(deadline, stop_event)
            for idx, move in enumerate(iteration_moves):
                _check_search_stop(deadline, stop_event)
                board.push(move)
                try:
                    raw_score = _minimax(
                        board, current_depth - 1, alpha, beta, 1, beam_width,
                        value_evaluator, deadline, stop_event,
                        tt=tt, killer_moves=killer_moves, history=history,
                        max_q_depth=q_depth,
                    )
                finally:
                    board.pop()

                if idx == 0:
                    first_move_done = True

                # Do not distort forced mate scores with policy priors; decay
                # prior influence at deeper iterations so tactics dominate.
                if priors and abs(raw_score) < MATE_SCORE - 1000.0:
                    prior_cp = priors.get(move, 0.0) * prior_scale
                    combined = raw_score + (prior_cp if root_turn == chess.WHITE else -prior_cp)
                else:
                    combined = raw_score

                searched_any = True
                scored_moves.append((combined, move))
                if root_turn == chess.WHITE:
                    if combined > iteration_best_combined:
                        iteration_best_combined = combined
                        iteration_best_move = move
                    # Tight alpha bound derived from exact decayed prior span.
                    alpha = max(alpha, raw_score - prior_slack)
                else:
                    if combined < iteration_best_combined:
                        iteration_best_combined = combined
                        iteration_best_move = move
                    beta = min(beta, raw_score + prior_slack)
                partial_best_move = iteration_best_move

        except SearchInterrupted:
            if (completed_depth == 0 and searched_any) or (
                first_move_done and partial_best_move != best_move
            ):
                best_move = partial_best_move
            break

        best_move = iteration_best_move
        completed_depth = current_depth
        # Stop immediately once a forced checkmate is proven.
        if (root_turn == chess.WHITE and iteration_best_combined >= MATE_SCORE - 200) or (
            root_turn == chess.BLACK and iteration_best_combined <= -MATE_SCORE + 200
        ):
            break
        scored_moves.sort(key=lambda item: item[0], reverse=(root_turn == chess.WHITE))
        legal_moves = [move for _score, move in scored_moves]

    return best_move
