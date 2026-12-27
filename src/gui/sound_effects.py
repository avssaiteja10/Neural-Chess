"""Synthesized check, checkmate, and neural-network intro audio for Neural Chess."""

from __future__ import annotations

import math
import os
import struct
import wave
from pathlib import Path

from PySide6.QtCore import QObject, QUrl
from PySide6.QtMultimedia import QSoundEffect

from src.runtime_paths import resolve_app_path

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows
    winsound = None  # type: ignore[assignment]


def _write_wav(path: Path, samples: list[float], sample_rate: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    for sample in samples:
        clamped = max(-1.0, min(1.0, float(sample)))
        frames.extend(struct.pack("<h", int(round(clamped * 32767.0))))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(frames))


def ensure_sound_files(sounds_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate clean check.wav and checkmate.wav files if missing."""
    target_dir = sounds_dir or resolve_app_path("assets/sounds")
    check_path = target_dir / "check.wav"
    checkmate_path = target_dir / "checkmate.wav"

    sample_rate = 44100
    if not check_path.is_file() or check_path.stat().st_size == 0:
        # Crisp dual-pulse metallic tactical alert (880 Hz -> 1174.66 Hz).
        duration = 0.28
        total = int(sample_rate * duration)
        samples: list[float] = []
        for idx in range(total):
            t = idx / sample_rate
            if t < 0.11:
                env = min(1.0, t / 0.005) * math.exp(-t * 24.0)
                val = 0.65 * (
                    0.75 * math.sin(2.0 * math.pi * 880.0 * t)
                    + 0.25 * math.sin(2.0 * math.pi * 1760.0 * t)
                ) * env
            else:
                dt = t - 0.11
                env = min(1.0, dt / 0.005) * math.exp(-dt * 18.0)
                val = 0.65 * (
                    0.75 * math.sin(2.0 * math.pi * 1174.66 * dt)
                    + 0.25 * math.sin(2.0 * math.pi * 2349.32 * dt)
                ) * env
            samples.append(val)
        _write_wav(check_path, samples, sample_rate)

    if not checkmate_path.is_file() or checkmate_path.stat().st_size == 0:
        # Authoritative cybernetic finale chord (110 + 220 + 329.63 + 440 Hz).
        duration = 0.78
        total = int(sample_rate * duration)
        samples = []
        for idx in range(total):
            t = idx / sample_rate
            attack = min(1.0, t / 0.010)
            decay = math.exp(-t * 4.4)
            chord = (
                0.38 * math.sin(2.0 * math.pi * 110.0 * t)
                + 0.28 * math.sin(2.0 * math.pi * 220.0 * t)
                + 0.20 * math.sin(2.0 * math.pi * 329.63 * t)
                + 0.14 * math.sin(2.0 * math.pi * 440.0 * t)
            )
            samples.append(0.75 * attack * decay * chord)
        _write_wav(checkmate_path, samples, sample_rate)

    return check_path, checkmate_path


def ensure_intro_sound_file(sounds_dir: Path | None = None) -> Path:
    """Synthesize a ~3.9 s futuristic Neural Network AI activation intro sound."""
    target_dir = sounds_dir or resolve_app_path("assets/sounds")
    path = target_dir / "intro.wav"
    stamp = target_dir / "intro_v3.stamp"
    if path.is_file() and path.stat().st_size > 0 and stamp.is_file():
        return path
    sample_rate = 22050
    duration = 3.9
    total = int(sample_rate * duration)
    tau = 2.0 * math.pi
    # Ascending A-major/pentatonic crystalline pings (forward propagation across layers).
    pulse_notes = [
        (0.28, 220.00),
        (0.49, 277.18),
        (0.70, 329.63),
        (0.91, 440.00),
        (1.12, 554.37),
        (1.33, 659.25),
        (1.54, 493.88),
        (1.75, 659.25),
        (1.96, 880.00),
        (2.17, 1108.73),
    ]
    samples: list[float] = []
    for idx in range(total):
        t = idx / sample_rate
        # Warm deep AI synth pad foundation (A2 + E3 + A3 smooth swell).
        pad_env = min(1.0, t / 0.55) * min(1.0, (duration - t) / 0.70)
        pad = pad_env * (
            0.22 * math.sin(tau * 110.0 * t)
            + 0.14 * math.sin(tau * 164.81 * t)
            + 0.10 * math.sin(tau * 220.0 * t)
            + 0.04 * math.sin(tau * 110.6 * t)
        )
        # Crystalline neural-layer activation pulses.
        pulses = 0.0
        for p_start, freq in pulse_notes:
            if p_start <= t < p_start + 0.55:
                dt = t - p_start
                p_env = min(1.0, dt / 0.008) * math.exp(-dt * 8.5)
                pulses += p_env * (
                    0.11 * math.sin(tau * freq * dt)
                    + 0.05 * math.sin(tau * freq * 2.0 * dt)
                )
        # Shimmering AI lock-in chord (Asus2 / add9) at 2.40s.
        chord = 0.0
        if t >= 2.40:
            ct = t - 2.40
            c_env = min(1.0, ct / 0.08) * math.exp(-ct * 1.45)
            chord = c_env * 0.13 * (
                math.sin(tau * 220.00 * t)
                + 0.85 * math.sin(tau * 329.63 * t)
                + 0.75 * math.sin(tau * 440.00 * t)
                + 0.60 * math.sin(tau * 493.88 * t)
                + 0.50 * math.sin(tau * 659.25 * t)
            )
        fade = min(1.0, (duration - t) / 0.40)
        samples.append(max(-1.0, min(1.0, (pad + pulses + chord) * fade)))
    _write_wav(path, samples, sample_rate)
    try:
        stamp.write_text("v3", encoding="utf-8")
    except OSError:
        pass
    return path


class ChessSoundEffects(QObject):
    """Non-blocking check and checkmate audio alerts."""

    def __init__(self, parent: QObject | None = None, sounds_dir: Path | None = None):
        super().__init__(parent)
        self._offscreen = os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
        self.check_path, self.checkmate_path = ensure_sound_files(sounds_dir)
        self._check_effect: QSoundEffect | None = None
        self._checkmate_effect: QSoundEffect | None = None
        self._intro_effect: QSoundEffect | None = None
        try:
            self.intro_path = ensure_intro_sound_file(sounds_dir)
        except OSError:
            self.intro_path = (sounds_dir or resolve_app_path("assets/sounds")) / "intro.wav"

        if not self._offscreen:
            try:
                self._intro_effect = QSoundEffect(self)
                self._intro_effect.setSource(QUrl.fromLocalFile(str(self.intro_path)))
                self._intro_effect.setVolume(0.78)
            except Exception:
                self._intro_effect = None
            try:
                self._check_effect = QSoundEffect(self)
                self._check_effect.setSource(QUrl.fromLocalFile(str(self.check_path)))
                self._check_effect.setVolume(0.75)

                self._checkmate_effect = QSoundEffect(self)
                self._checkmate_effect.setSource(QUrl.fromLocalFile(str(self.checkmate_path)))
                self._checkmate_effect.setVolume(0.85)
            except Exception:
                self._check_effect = None
                self._checkmate_effect = None

    def _play(self, effect: QSoundEffect | None, path: Path) -> None:
        if self._offscreen:
            return
        if effect is not None and effect.status() == QSoundEffect.Status.Ready:
            effect.play()
            return
        if winsound is not None and path.is_file():
            try:
                winsound.PlaySound(
                    str(path),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                )
            except RuntimeError:
                pass

    def play_intro(self) -> None:
        self._play(self._intro_effect, self.intro_path)

    def play_check(self) -> None:
        self._play(self._check_effect, self.check_path)

    def play_checkmate(self) -> None:
        self._play(self._checkmate_effect, self.checkmate_path)
