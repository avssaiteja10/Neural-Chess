"""Display-refresh helpers shared by the Neural Chess animation widgets.

This module is stdlib-only so refresh-rate policy can be unit-tested without
loading Qt or the neural runtime.
"""

from __future__ import annotations

import math

DEFAULT_REFRESH_RATE_HZ = 60.0
MIN_REFRESH_RATE_HZ = 20.0
MAX_REFRESH_RATE_HZ = 500.0


def normalize_refresh_rate(refresh_rate_hz: float | int | None) -> float:
    """Return a safe refresh rate, falling back to 60 Hz for invalid reports."""
    try:
        value = float(refresh_rate_hz)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_REFRESH_RATE_HZ
    if not math.isfinite(value) or value < MIN_REFRESH_RATE_HZ or value > MAX_REFRESH_RATE_HZ:
        return DEFAULT_REFRESH_RATE_HZ
    return value


def refresh_interval_ms(refresh_rate_hz: float | int | None) -> int:
    """Return the nearest millisecond timer cadence for a supported display."""
    rate = normalize_refresh_rate(refresh_rate_hz)
    return max(1, int(round(1000.0 / rate)))
