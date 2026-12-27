"""Persistent, validated preferences for starting a Neural Chess match."""

from __future__ import annotations

from dataclasses import dataclass

import chess
from PySide6.QtCore import QSettings

from src.chess_core.time_control import TIME_CONTROL_PRESETS


@dataclass(frozen=True)
class GamePreferences:
    human_color: chess.Color
    level: int
    mode: str
    ai_levels: dict[chess.Color, int]
    time_control: dict[str, int | str]


def _bounded_int(value, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def format_custom_time_label(base_seconds: int, increment_seconds: int) -> str:
    """Format custom clock label while preserving minute-only labels."""
    total = max(1, int(base_seconds))
    inc = max(0, int(increment_seconds))
    mins, secs = divmod(total, 60)
    if secs == 0:
        return f"Custom · {mins}+{inc}"
    if mins == 0:
        return f"Custom · {secs}s+{inc}"
    return f"Custom · {mins}m {secs}s+{inc}"


def load_game_preferences(settings: QSettings) -> GamePreferences:
    """Load supported values and recover safely from stale or malformed data."""
    color = str(settings.value("game/human_color", "white")).lower()
    mode = str(settings.value("game/mode", "human"))
    if mode not in {"human", "ai_vs_ai"}:
        mode = "human"

    label = str(settings.value("game/time_control/label", "Untimed"))
    if label in TIME_CONTROL_PRESETS:
        base_seconds, increment_seconds = TIME_CONTROL_PRESETS[label]
    elif label.startswith("Custom"):
        base_seconds = _bounded_int(
            settings.value("game/time_control/base_seconds", 300),
            300,
            1,
            10800,
        )
        increment_seconds = _bounded_int(
            settings.value("game/time_control/increment_seconds", 0),
            0,
            0,
            60,
        )
        label = format_custom_time_label(base_seconds, increment_seconds)
    else:
        base_seconds, increment_seconds = TIME_CONTROL_PRESETS["Untimed"]
        label = "Untimed"

    return GamePreferences(
        human_color=chess.BLACK if color == "black" else chess.WHITE,
        level=_bounded_int(settings.value("game/level", 5), 5, 1, 10),
        mode=mode,
        ai_levels={
            chess.WHITE: _bounded_int(
                settings.value("game/white_ai_level", 5), 5, 1, 10
            ),
            chess.BLACK: _bounded_int(
                settings.value("game/black_ai_level", 7), 7, 1, 10
            ),
        },
        time_control={
            "base_seconds": base_seconds,
            "increment_seconds": increment_seconds,
            "label": label,
        },
    )


def save_game_preferences(settings: QSettings, preferences: GamePreferences) -> None:
    """Store the last accepted setup so the next match starts with it."""
    settings.setValue(
        "game/human_color",
        "white" if preferences.human_color == chess.WHITE else "black",
    )
    settings.setValue("game/level", preferences.level)
    settings.setValue("game/mode", preferences.mode)
    settings.setValue("game/white_ai_level", preferences.ai_levels[chess.WHITE])
    settings.setValue("game/black_ai_level", preferences.ai_levels[chess.BLACK])
    settings.setValue("game/time_control/label", preferences.time_control["label"])
    settings.setValue(
        "game/time_control/base_seconds",
        preferences.time_control["base_seconds"],
    )
    settings.setValue(
        "game/time_control/increment_seconds",
        preferences.time_control["increment_seconds"],
    )
    settings.sync()
    if settings.status() != QSettings.Status.NoError:
        raise OSError("The match preferences could not be saved.")
