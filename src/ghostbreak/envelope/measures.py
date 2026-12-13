"""One-shot descriptors. See docs/research/decay-envelope-measures.md."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import hilbert


@dataclass(frozen=True)
class EnvelopeMeasures:
    """Times in seconds. Missing estimates are None. Check valid before use.

    Peak and centroid are file-relative. Crossings and tail start at the
    RMS peak. T20 and T30 are both extrapolated 60 dB decay times.
    """

    flags: tuple[str, ...] = ()
    attack_s: float | None = None
    log_attack_time: float | None = None
    temporal_centroid_s: float | None = None
    effective_duration_s: float | None = None
    peak_s: float | None = None
    t20_s: float | None = None
    t30_s: float | None = None
    decay_20db_s: float | None = None
    decay_40db_s: float | None = None
    noise_floor_db: float | None = None
    tail_to_floor_s: float | None = None

    @property
    def valid(self) -> bool:
        return not self.flags

    @property
    def decay(self) -> tuple[str, float] | None:
        """Preferred available measure, keeping the threshold label on fallbacks."""
        if self.valid:
            for name in ("t30_s", "t20_s", "decay_40db_s", "decay_20db_s"):
                value = getattr(self, name)
                if value is not None:
                    return name, value
        return None


def _attack(envelope: np.ndarray, rate: int) -> float | None:
    """Peeters et al. (2011), weakest-effort attack on a unit-peak envelope."""
    crossings = np.searchsorted(np.maximum.accumulate(envelope), np.arange(1, 11) / 10)
    efforts = np.diff(crossings)
    weak = np.flatnonzero(efforts < 3 * efforts.mean())
    if not weak.size:
        return None
    a, b = crossings[weak[0] : weak[0] + 2]
    c, d = crossings[weak[-1] : weak[-1] + 2]
    start = int(a + np.argmin(envelope[a : b + 1]))
    end = int(c + np.argmax(envelope[c : d + 1]))
    if start == 0 or end <= start:
        return None
    return (end - start) / rate


def _timbre(mono: np.ndarray, rate: int) -> tuple[float | None, float, float]:
    # Peeters et al. (2011), temporal energy envelope. Apply the order-3
    # Butterworth magnitude at zero phase. Pad to separate the two edges.
    n = next_fast_len(len(mono) + rate)
    amplitude = np.abs(hilbert(mono, N=n)[: len(mono)])
    response = 1 / np.sqrt(1 + (rfftfreq(n, 1 / rate) / 5) ** 6)
    envelope = irfft(rfft(amplitude, n) * response, n)[: len(mono)]
    envelope /= envelope.max()
    active = np.flatnonzero(envelope > 0.15)
    centroid = np.average(active, weights=envelope[active]) / rate
    duration = int(np.count_nonzero(envelope > 0.40)) / rate
    return _attack(envelope, rate), float(centroid), duration


def _remove_dc(audio: np.ndarray) -> bool:
    """Subtract a stable offset per channel on the analysis copy."""
    edge = len(audio) // 20
    tail = audio[-2 * edge :]
    offset = np.median(tail, axis=0)
    drift = np.median(tail[:edge], axis=0) - np.median(tail[edge:], axis=0)
    # A fading signal can have a nonzero median, as can a short noise bed.
    stable = np.abs(drift) <= 0.2 * np.abs(offset)
    significant = np.abs(offset) > np.maximum(1e-4, 0.5 * tail.std(axis=0))
    audio -= np.where(stable & significant, offset, 0.0)
    return bool(np.any(stable & significant))


def _fit_t60(db: np.ndarray, step_s: float, end_db: int, floor_db: float) -> float | None:
    """Least squares over the full requested band of the Schroeder curve."""
    if floor_db > end_db - 10 or db[-1] > end_db:
        return None
    y = db[(db <= -5) & (db >= end_db)]
    if len(y) < 5 or np.ptp(y) < 0.9 * (-5 - end_db):
        return None
    t = np.arange(len(y)) * step_s
    slope, intercept = np.polyfit(t, y, 1)
    residual = np.sum((y - (slope * t + intercept)) ** 2)
    if slope >= 0 or residual > 0.02 * np.sum((y - y.mean()) ** 2):
        return None
    return float(-60 / slope)


def _crossing(db: np.ndarray, step_s: float, target: int, floor_db: float) -> float | None:
    below = np.flatnonzero(db <= target)
    if not below.size or floor_db > target - 6:
        return None
    return int(below[0]) * step_s


def measure_envelope(
    samples: np.ndarray, sample_rate: int, *, is_loop: bool = False
) -> EnvelopeMeasures:
    """Measure decoded full-scale floats, shape (frames,) or (frames, 1 or 2).

    Pass is_loop=True for known loops. No file access or resampling.
    Flagged results are for diagnosis only.
    """
    if is_loop:
        return EnvelopeMeasures(flags=("loop",))
    if sample_rate < 1000:
        raise ValueError("sample rate must be at least 1000 Hz")
    audio = np.array(samples, dtype=np.float64, copy=True)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise ValueError("expected mono or stereo audio")
    if not np.isfinite(audio).all():
        raise ValueError("non-finite sample")
    if len(audio) < round(0.02 * sample_rate):
        return EnvelopeMeasures(flags=("too_short",))

    flags = []
    # Check each channel before mixing. A downmix can hide clipping.
    level = np.abs(audio)
    peaks = level.max(axis=0)
    rail = (level == peaks) & (np.ptp(audio, axis=0) > 0)
    if np.any(peaks > 1) or np.any(rail[:-2] & rail[1:-1] & rail[2:]):
        flags.append("clipping")

    if _remove_dc(audio):
        flags.append("dc_offset")
    mono = audio.mean(axis=1)
    window = round(0.005 * sample_rate)
    hop = round(0.001 * sample_rate)
    step_s = hop / sample_rate
    power = mono**2
    frames = np.lib.stride_tricks.sliding_window_view(power, window)[::hop]
    energy = frames.mean(axis=1)
    peak = int(energy.argmax())
    if energy[peak] == 0:
        reason = "unfinished_tail" if np.any(mono) else "silent"
        return EnvelopeMeasures(flags=(*flags, reason))

    attack, centroid, duration = _timbre(mono, sample_rate)
    db = 10 * np.log10(np.maximum(energy[peak:] / energy[peak], 1e-12))
    edge = max(3, len(db) // 20)
    end = db[-2 * edge :]
    floor_db = max(-90.0, float(np.median(end)))
    if floor_db > -45:
        flags.append("high_floor")

    decay20 = _crossing(db, step_s, -20, floor_db)
    decay40 = _crossing(db, step_s, -40, floor_db)
    if decay20 is None:
        flags.append("no_decay")

    # Wait for the last excursion, so a dip before a reflection cannot gate it.
    loud = np.flatnonzero(db > floor_db + 6)
    stop = int(loud[-1]) + 1 if loud.size else 0
    tail = None
    t20 = t30 = None
    if not stop or len(db) - stop < 5:
        flags.append("unfinished_tail")
    else:
        # A declining end can bound the noise without ever reaching it.
        drift = abs(np.median(end[:edge]) - np.median(end[edge:]))
        if floor_db == -90 or drift <= 2:
            tail = stop * step_s
        if decay20 is not None and stop * step_s > max(0.1, 6 * decay20):
            flags.append("long_tail")
        # Schroeder (1965), backward sum of squared samples up to the gate.
        start = peak * hop
        segment = power[start : start + stop * hop]
        remaining = np.cumsum(segment[::-1])[::-1][::hop]
        curve = 10 * np.log10(np.maximum(remaining / remaining[0], 1e-12))
        t20 = _fit_t60(curve, step_s, -25, floor_db)
        t30 = _fit_t60(curve, step_s, -35, floor_db)

    return EnvelopeMeasures(
        flags=tuple(flags),
        attack_s=attack,
        log_attack_time=math.log10(attack) if attack is not None else None,
        temporal_centroid_s=centroid,
        effective_duration_s=duration,
        peak_s=(peak * hop + window // 2) / sample_rate,
        t20_s=t20,
        t30_s=t30,
        decay_20db_s=decay20,
        decay_40db_s=decay40,
        noise_floor_db=floor_db,
        tail_to_floor_s=tail,
    )
