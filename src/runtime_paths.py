"""Resolve runtime assets consistently in source, onedir, and onefile builds."""

from __future__ import annotations

import sys
from pathlib import Path


def app_root() -> Path:
    """Return the project root in development or executable folder when frozen."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def resolve_app_path(path: str | Path) -> Path:
    """Resolve relative model/config paths against app_root, falling back to _MEIPASS."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    external = (app_root() / candidate).resolve()
    if external.exists():
        return external
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bundled = (Path(meipass) / candidate).resolve()
            if bundled.exists():
                return bundled
    return external
