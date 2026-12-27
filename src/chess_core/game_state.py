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
    """Return an automatic game outcome, excluding claimable draws.

    Includes checkmate, stalemate, insufficient material, the 75-move rule,
    fivefold repetition, and any python-chess variant termination. The
    application uses standard chess, but delegating to Board keeps one source
    of truth for the rules.
    """

    return board.outcome(claim_draw=False)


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
    """Fast check for a current or announced-move 3-fold/50-move claim.

    Threefold repetition cannot be claimable before at least seven plies have
    been played: the next legal move could then create the third occurrence.
    This avoids asking python-chess to replay an obviously too-short history.
    """

    if board.can_claim_fifty_moves():
        return True
    return (
        len(board.move_stack) >= 7
        and board.can_claim_threefold_repetition()
    )


def is_game_finished(
    board: chess.Board,
    claimed_draw: DrawClaimOption | None = None,
) -> bool:
    """Whether the application game has ended automatically or by claim."""

    return claimed_draw is not None or automatic_outcome(board) is not None


def draw_claim_options(board: chess.Board) -> list[DrawClaimOption]:
    """List valid 3-fold/50-move claims, including announced-move claims.

    A player may claim when the current position already meets the relevant
    condition, or before making a specific legal move that would meet it.
    The intended move is not pushed permanently: a successful claim ends the
    game before that move is played.
    """

    if automatic_outcome(board) is not None:
        return []

    options: list[DrawClaimOption] = []

    # Claims based on the current position. If a rule already permits an
    # immediate claim, do not clutter the dialog with intended moves for that
    # same rule. We still inspect the other draw rule independently.
    current_threefold = (
        len(board.move_stack) >= 8 and board.is_repetition(3)
    )
    current_fifty_moves = board.is_fifty_moves()

    if current_threefold:
        options.append(DrawClaimOption("threefold repetition"))

    if current_fifty_moves:
        options.append(DrawClaimOption("50-move rule"))

    if current_threefold and current_fifty_moves:
        return options

    # Claims based on a declared legal move. Keep the move stack intact even
    # if a rule check raises unexpectedly.
    for move in list(board.legal_moves):
        board.push(move)
        try:
            # If this intended move itself ends the game automatically (for
            # example, checkmate or a 75-move draw), it is not a claimable draw.
            if automatic_outcome(board) is not None:
                continue

            if (
                not current_threefold
                and len(board.move_stack) >= 8
                and board.is_repetition(3)
            ):
                options.append(
                    DrawClaimOption("threefold repetition", move)
                )

            if not current_fifty_moves and board.is_fifty_moves():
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
