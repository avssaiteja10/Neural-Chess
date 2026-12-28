"""Time-control presets and position-aware AI think-budget allocation."""

from __future__ import annotations

import math


TIME_CONTROL_PRESETS: dict[str, tuple[int, int]] = {
    "Untimed": (0, 0),
    "Bullet · 1+0": (60, 0),
    "Bullet · 2+1": (120, 1),
    "Blitz · 3+0": (180, 0),
    "Blitz · 5+3": (300, 3),
    "Rapid · 10+0": (600, 0),
    "Rapid · 15+10": (900, 10),
    "Classical · 30+0": (1800, 0),
}

_LEVEL_THINK_CAPS = {
    1: 0.30, 2: 0.45, 3: 0.70, 4: 1.05, 5: 1.60,
    6: 2.50, 7: 3.80, 8: 5.50, 9: 7.50, 10: 10.00,
}

_SELF_PLAY_THINK_CAPS = {
    1: 0.40, 2: 0.60, 3: 0.90, 4: 1.35, 5: 2.00,
    6: 3.10, 7: 4.60, 8: 6.60, 9: 9.00, 10: 14.00,
}


def format_clock(seconds: float, enabled: bool = True) -> str:
    """Format remaining time as MM:SS or H:MM:SS; show infinity when untimed."""
    if not enabled:
        return "∞"
    remaining = max(0, int(math.ceil(float(seconds))))
    hours, remainder = divmod(remaining, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _position_complexity(
    legal_moves: int,
    in_check: bool,
    endgame: bool,
) -> float:
    """Bound search allocation by branching and tactical/phase complexity."""
    branching = max(0, min(legal_moves, 40))
    factor = 0.82 + branching * 0.006
    if in_check:
        factor += 0.13
    if endgame:
        factor += 0.04
    return max(0.80, min(1.24, factor))


def _moves_to_go(move_number: int, endgame: bool) -> int:
    """Estimate moves remaining for clock allocation, not for chess evaluation."""
    move_number = max(1, int(move_number))
    if endgame:
        return max(9, 17 - max(0, move_number - 28) // 2)
    if move_number <= 12:
        return 30
    if move_number <= 25:
        return 23
    if move_number <= 40:
        return 17
    return 12


def ai_think_budget(
    level: int,
    remaining_seconds: float | None = None,
    *,
    self_play: bool = False,
    increment_seconds: float = 0.0,
    move_number: int = 1,
    legal_moves: int = 20,
    in_check: bool = False,
    endgame: bool = False,
) -> float:
    """Allocate a bounded search budget around best-move quality per second.

    Untimed play uses per-level caps. Timed play allocates from the current
    clock's estimated moves-to-go, credits part of the increment, and preserves
    a reserve for future moves. Complex/check positions receive a modest boost;
    this never overrides the level cap or the clock reserve.
    """
    level = int(level)
    if not 1 <= level <= 10:
        raise ValueError("level must be between 1 and 10")

    caps = _SELF_PLAY_THINK_CAPS if self_play else _LEVEL_THINK_CAPS
    complexity = _position_complexity(
        int(legal_moves), bool(in_check), bool(endgame)
    )
    cap = caps[level] * complexity

    if remaining_seconds is None:
        return cap

    remaining = max(0.0, float(remaining_seconds))
    if remaining <= 0.02:
        return max(0.001, remaining)

    moves_to_go = _moves_to_go(move_number, endgame) + (
        8 if float(increment_seconds) <= 0.0 else 0
    )
    increment_credit = min(20.0, max(0.0, float(increment_seconds))) * 0.60
    average_allocation = remaining / moves_to_go + increment_credit

    # Self-play is deliberately more thoughtful than a casual human-vs-AI game,
    # but both modes use the same clock-aware allocation discipline.
    mode_share = 0.70 if self_play else 0.56
    level_factor = 0.36 + 0.07 * (level - 1)  # 0.36 at L1, 0.64 at L5, 0.99 at L10
    target = average_allocation * mode_share * level_factor * complexity

    reserve_fraction = 0.24 if (float(increment_seconds) <= 0.0 and remaining < 15.0) else (
        0.16 if self_play else 0.21
    )
    reserve = max(0.20, remaining * reserve_fraction)
    spendable = max(0.01, remaining - reserve)
    budget = min(cap, target, spendable)

    # A clock below one second must not create a zero-duration search loop.
    return max(0.001, min(budget, remaining))
