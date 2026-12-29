"""Standard-chess game-state helpers and correctly scoped draw claims.

python-chess is the authoritative rules implementation. This module only
adds explicit handling for claimable draws in the application UI.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class DrawClaimOption:
    """A draw claim available now or by announcing a legal intended move."""

    reason: str
    move: chess.Move | None = None

    def label(self, board: chess.Board) -> str:
        reason_label = self.reason
        if self.move is None:
            return f"Current position — {reason_label}"
        return f"Intend {board.san(self.move)} — {reason_label}"


def automatic_outcome(board: chess.Board) -> chess.Outcome | None:
    """Return an automatic game outcome, excluding claimable 50-move draws.

    Includes checkmate, stalemate, insufficient material, the 75-move rule,
    threefold repetition, and any python-chess variant termination. Checking
    Board.outcome(claim_draw=False) first ensures checkmate and other board
    terminations take precedence over threefold repetition on the final move.
    """

    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        return outcome
    if len(board.move_stack) >= 8 and board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    return None


def resolve_game_result(
    board: chess.Board,
    *,
    winner: chess.Color | None = None,
    is_draw: bool = False,
) -> tuple[chess.Color | None, bool]:
    """Resolve an automatic board result or an explicit application ending.

    Checkmate and automatic draws from the board take precedence. Explicit
    winner/draw values cover endings such as timeout, resignation, and a
    successfully claimed draw, which do not alter the chess position.
    """
    outcome = automatic_outcome(board)
    if outcome is not None:
        return outcome.winner, outcome.winner is None
    if is_draw:
        return None, True
    return winner, False




def can_claim_draw(board: chess.Board) -> bool:
    """Fast check for a current or announced-move 50-move draw claim.

    Threefold repetition is an automatic draw in this application, so manual
    draw claims apply only to the 50-move rule while the game is still active.
    """

    if automatic_outcome(board) is not None or board.halfmove_clock < 99:
        return False
    return bool(draw_claim_options(board))


def is_game_finished(
    board: chess.Board,
    claimed_draw: DrawClaimOption | None = None,
) -> bool:
    """Whether the application game has ended automatically or by claim."""

    return claimed_draw is not None or automatic_outcome(board) is not None


def draw_claim_options(board: chess.Board) -> list[DrawClaimOption]:
    """List valid 50-move draw claims, including announced-move claims.

    Threefold repetition ends the game automatically and is therefore not
    offered as a manual claim. For the 50-move rule, a player may claim when
    the current position already qualifies or before making a specific legal
    move that reaches 50 moves without ending the game automatically.
    """

    if automatic_outcome(board) is not None:
        return []

    options: list[DrawClaimOption] = []

    # Claim based on the current position. If the 50-move rule already permits
    # an immediate claim, do not clutter the dialog with intended moves.
    if board.is_fifty_moves():
        options.append(DrawClaimOption("50-move rule"))
        return options

    # Claims based on a declared legal move. Keep the move stack intact even
    # if a rule check raises unexpectedly.
    for move in list(board.legal_moves):
        board.push(move)
        try:
            # If this intended move itself ends the game automatically (for
            # example, checkmate, threefold repetition, or a 75-move draw), it
            # is not a claimable draw.
            if automatic_outcome(board) is not None:
                continue

            if board.is_fifty_moves():
                options.append(DrawClaimOption("50-move rule", move))
        finally:
            board.pop()

    # Labels are normally unique, but avoid duplicate options defensively.
    unique: list[DrawClaimOption] = []
    seen: set[tuple[str, chess.Move | None]] = set()
    for option in options:
        key = (option.reason, option.move)
        if key not in seen:
            seen.add(key)
            unique.append(option)

    return unique
