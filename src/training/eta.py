"""Small helpers for elapsed-time and completion-time estimates in logs."""

from __future__ import annotations

from datetime import datetime, timedelta


def format_duration(seconds: float) -> str:
    """Format seconds as `42s`, `3m 05s` or `1h 04m 12s` (negatives clamp to 0)."""
    total = int(round(max(0.0, float(seconds))))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def estimated_finish_clock(remaining_seconds: float) -> str:
    """Wall-clock completion time (HH:MM:SS) for the given remaining seconds."""
    finish = datetime.now() + timedelta(seconds=max(0.0, float(remaining_seconds)))
    return finish.strftime("%H:%M:%S")


def format_progress_eta(
    elapsed_seconds: float, completed_units: float, total_units: float
) -> str:
    """Return `elapsed=... | ETA=... (est. done HH:MM:SS)` from linear progress."""
    if completed_units <= 0 or total_units <= 0:
        return f"elapsed={format_duration(elapsed_seconds)} | ETA=estimating..."
    remaining = max(
        0.0, elapsed_seconds * (total_units - completed_units) / completed_units
    )
    return (
        f"elapsed={format_duration(elapsed_seconds)} | "
        f"ETA={format_duration(remaining)} "
        f"(est. done {estimated_finish_clock(remaining)})"
    )


def batch_eta_text(
    epoch_start: float,
    now: float,
    batch_no: int,
    total_batches: int,
    epoch: int,
    total_epochs: int,
    completed_epoch_seconds: list[float],
) -> str:
    """Epoch and whole-stage ETA text for use inside a training batch loop."""
    elapsed = max(0.0, now - epoch_start)
    epoch_rem = elapsed * (total_batches - batch_no) / max(batch_no, 1)
    if completed_epoch_seconds:
        avg_epoch = sum(completed_epoch_seconds) / len(completed_epoch_seconds)
    else:
        # The first epoch has no history yet; add a margin for validation.
        avg_epoch = elapsed * total_batches / max(batch_no, 1) * 1.12
    stage_rem = epoch_rem + (total_epochs - epoch) * avg_epoch
    return (
        f"epoch_ETA={format_duration(epoch_rem)} | "
        f"stage_ETA={format_duration(stage_rem)} "
        f"(est. done {estimated_finish_clock(stage_rem)})"
    )
