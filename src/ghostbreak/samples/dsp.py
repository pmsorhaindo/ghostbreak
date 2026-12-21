"""DSP ops for sample-processing recipes (F5-D of #105).

Every function is pure: it takes float audio shaped ``(frames,)`` or
``(frames, channels)`` (mono or stereo) and returns a result holding the new
``(frames, channels)`` array plus what was measured or applied. ``Recipe``
calls them; nothing here knows about recipes or the importer.

Filters are zero-phase (forward-backward ``sosfiltfilt``), so a hit keeps its
transient in place. Gains are linear and exact; nothing here clips.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ghostbreak.samples.process import as_framed
from ghostbreak.samples.resample import TARGET_RATE
from ghostbreak.timbre import measure_hit_loudness


@dataclass(frozen=True)
class Filtered:
    """Result of a zero-phase filter."""

    samples: np.ndarray


@dataclass(frozen=True)
class PeakGain:
    """Result of peak normalisation."""

    samples: np.ndarray
    gain_db: float


@dataclass(frozen=True)
class HitLoudnessGain:
    """Result of hit-loudness normalisation.

    ``limited`` is true when full scale capped the gain, so
    ``loudness_after_db`` is below the target.
    """

    samples: np.ndarray
    gain_db: float
    loudness_before_db: float
    loudness_after_db: float
    limited: bool


@dataclass(frozen=True)
class TailGate:
    """Result of a tail gate. ``gate_frame`` is ``None`` when it never closed."""

    samples: np.ndarray
    gate_frame: int | None
    fade_length_frames: int | None


@dataclass(frozen=True)
class LeadingPad:
    """Result of prepending silence."""

    samples: np.ndarray
    frames: int


def ms_to_frames(ms: float, sample_rate: int = TARGET_RATE) -> int:
    """Round a duration in milliseconds to whole frames."""

    return int(round(ms * sample_rate / 1000.0))


def highpass(
    samples: np.ndarray,
    cutoff_hz: float,
    order: int,
    sample_rate: int = TARGET_RATE,
) -> Filtered:
    """Zero-phase Butterworth high-pass.

    ``order`` is the per-pass order. The forward-backward run squares the
    magnitude, so the net response is −6.02 dB at ``cutoff_hz`` and falls at
    ``12 * order`` dB per octave below it.
    """

    return Filtered(_zero_phase(samples, "highpass", cutoff_hz, order, sample_rate))


def lowpass(
    samples: np.ndarray,
    cutoff_hz: float,
    order: int,
    sample_rate: int = TARGET_RATE,
) -> Filtered:
    """Zero-phase Butterworth low-pass; same response convention as ``highpass``."""

    return Filtered(_zero_phase(samples, "lowpass", cutoff_hz, order, sample_rate))


def gain_to_peak(samples: np.ndarray, target_db: float) -> PeakGain:
    """Scale so the largest absolute sample over all channels is ``target_db`` dBFS."""

    audio = as_framed(samples)
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.0:
        raise ValueError("cannot gain_peak a silent file")
    if target_db > 0.0:
        raise ValueError("gain_peak target must not exceed 0 dBFS")
    target = 10.0 ** (target_db / 20.0)
    gain = target / peak
    return PeakGain(samples=audio * gain, gain_db=20.0 * math.log10(gain))


def gain_to_hit_loudness(
    samples: np.ndarray,
    target_db: float,
    sample_rate: int = TARGET_RATE,
) -> HitLoudnessGain:
    """Scale so ``hit_loudness_db`` (loudest 50 ms K-weighted block) is ``target_db``.

    K-weighting is linear, so one gain hits the target exactly. If that gain
    would push the peak past full scale it is reduced to put the peak at
    0 dBFS and ``limited`` is set; the audio never clips.
    """

    audio = as_framed(samples)
    before = measure_hit_loudness(audio, sample_rate)
    if before is None:
        raise ValueError("cannot gain_hit_loudness a silent file")
    gain_db = target_db - before
    gain = 10.0 ** (gain_db / 20.0)
    peak = float(np.max(np.abs(audio)))
    limited = False
    if peak * gain > 1.0:
        gain = 1.0 / peak
        gain_db = 20.0 * math.log10(gain)
        limited = True
    scaled = audio * gain
    return HitLoudnessGain(
        samples=scaled,
        gain_db=gain_db,
        loudness_before_db=before,
        loudness_after_db=before + gain_db,
        limited=limited,
    )


def gate_tail(
    samples: np.ndarray,
    threshold_db: float,
    hold_ms: float,
    release_ms: float,
    sample_rate: int = TARGET_RATE,
) -> TailGate:
    """Silence the tail once nothing louder than the threshold follows.

    ``threshold_db`` is relative to the peak over all channels. The gate
    closes ``hold_ms`` after the last frame above the threshold, then fades
    to silence with a raised-cosine over ``release_ms`` (shortened to fit the
    file). Audio before the gate is untouched and the length never changes.
    If the file is still above the threshold at its end, nothing is gated.
    """

    audio = as_framed(samples)
    level = np.max(np.abs(audio), axis=1)
    peak = float(np.max(level))
    if peak <= 0.0:
        raise ValueError("cannot gate_tail a silent file")
    threshold = peak * 10.0 ** (threshold_db / 20.0)
    last_loud = int(np.flatnonzero(level > threshold)[-1])
    close = last_loud + 1 + ms_to_frames(hold_ms, sample_rate)
    frames = audio.shape[0]
    if close >= frames:
        return TailGate(audio.copy(), None, None)

    fade = min(max(1, ms_to_frames(release_ms, sample_rate)), frames - close)
    output = audio.copy()
    ramp = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade) / fade))
    output[close : close + fade] *= ramp[:, None]
    output[close + fade :] = 0.0
    return TailGate(output, close, fade)


def pad_leading(samples: np.ndarray, frames: int) -> LeadingPad:
    """Prepend ``frames`` frames of digital silence."""

    audio = as_framed(samples)
    if frames < 0:
        raise ValueError("pad_leading frames must not be negative")
    silence = np.zeros((frames, audio.shape[1]), dtype=audio.dtype)
    return LeadingPad(np.concatenate((silence, audio), axis=0), frames)


def _zero_phase(
    samples: np.ndarray,
    kind: str,
    cutoff_hz: float,
    order: int,
    sample_rate: int,
) -> np.ndarray:
    audio = as_framed(samples)
    if not 0.0 < cutoff_hz < sample_rate / 2.0:
        raise ValueError(f"cutoff must be between 0 and {sample_rate / 2.0:g} Hz")
    sos = butter(order, cutoff_hz, btype=kind, fs=sample_rate, output="sos")
    # Edge padding as long as sosfiltfilt's default, kept within short files.
    padlen = min(3 * (2 * sos.shape[0] + 1), audio.shape[0] - 1)
    return sosfiltfilt(sos, audio, axis=0, padlen=padlen)
