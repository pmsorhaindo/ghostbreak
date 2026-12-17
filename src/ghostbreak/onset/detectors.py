"""Experimental first-onset estimates for isolated 44.1 kHz mono hits."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from ghostbreak.samples.resample import TARGET_RATE

METHODS = ("flux", "superflux", "refined", "frame512")
_WINDOW = 512
_HOP = 64


@dataclass(frozen=True)
class Onset:
    """Times from clip start, or None for a miss. Confidence is contrast."""

    first_transient_s: float | None
    leading_silence_s: float | None
    method: str
    confidence: float


def _filterbank() -> np.ndarray:
    """Quarter-tone triangles, merging centres that map to the same FFT bin."""

    steps = int(24 * np.log2(16_000 / 27.5))
    hz = 27.5 * 2 ** (np.arange(steps + 1) / 24)
    edges = np.unique(np.rint(hz * _WINDOW / TARGET_RATE))
    left, centre, right = edges[:-2], edges[1:-1], edges[2:]
    bins = np.arange(_WINDOW // 2 + 1)[:, None]
    rise = (bins - left) / (centre - left)
    fall = (right - bins) / (right - centre)
    return np.maximum(0, np.minimum(rise, fall))


_BANDS = _filterbank()


def _superflux(magnitude: np.ndarray) -> np.ndarray:
    """Böck & Widmer (DAFx-13), eqs. 4–6, with a shorter Hann window."""

    bands = np.log10(1 + magnitude @ _BANDS)
    reference = maximum_filter1d(bands, size=3, axis=1)
    # Half-height of this Hann is two hops from its centre (eq. 2).
    change = bands[2:] - reference[:-2]
    return np.pad(np.maximum(change, 0).sum(axis=1), (2, 0))


def _candidates(samples: np.ndarray, method: str) -> Iterator[float]:
    control = method == "frame512"
    window, hop = (1024, 512) if control else (_WINDOW, _HOP)
    # Frame zero lies wholly before the clip. This also covers a hit at 0.
    padded = np.pad(samples, (window, window + hop))
    frames = np.lib.stride_tricks.sliding_window_view(padded, window)[::hop]
    magnitude = np.abs(np.fft.rfft(frames * np.hanning(window)))
    if method == "superflux":
        score = _superflux(magnitude)
    else:
        # Rectified spectral difference, Bello et al. (2005), eq. 5.
        rise = np.maximum(0, np.diff(magnitude, axis=0))
        score = np.pad((rise**2).sum(axis=1), (1, 0))

    # Ghostbreak uses its own 25% peak cutoff and power check in detect() for all methods.
    peaks, _ = find_peaks(score, height=0.25 * score.max())
    for peak in peaks:
        offset = 0.0
        if not control:
            left, top, right = score[peak - 1 : peak + 2]
            curvature = left - 2 * top + right
            if curvature < 0:
                offset = 0.5 * (left - right) / curvature
        position = float((peak + offset) * hop - window // 2)
        if position < samples.size:
            yield max(0.0, position)


def _accepted_onsets(
    samples: np.ndarray, method: str
) -> list[tuple[float, float]]:
    """Return ``(time_s, confidence)`` for every peak that passes the gate."""

    if method not in METHODS:
        raise ValueError(f"choose a method from {METHODS}")
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected a non-empty, finite mono signal")
    # Trailing power has no look-ahead. For hits near the left edge, use
    # the tail as a fallback estimate of the background.
    power = np.convolve(x**2, np.ones(16) / 16)[: x.size]
    radius = 512 if method == "frame512" else _WINDOW // 2
    accepted: list[tuple[float, float]] = []
    for coarse in _candidates(x, method):
        start = max(0, round(coarse) - radius)
        stop = min(x.size, round(coarse) + radius + 1)
        background = power[max(0, start - 512) : start] if start >= 32 else power[-512:]
        floor = np.median(background)
        anchor = start + int(np.argmax(power[start:stop]))
        peak = power[anchor]
        if peak <= 8 * floor:
            continue

        position = coarse
        if method == "refined":
            # Ghostbreak design suggestion (#22). Walk back from a local
            # energy maximum because the flux peak may precede the attack.
            threshold = max(8 * floor, 0.001 * peak)
            position = anchor
            while position > start and power[position - 1] > threshold:
                position -= 1

        seconds = position / TARGET_RATE
        accepted.append((seconds, float(1 - 8 * floor / peak)))
    return accepted


def detect(samples: np.ndarray, method: str = "refined") -> Onset:
    """Pick the first prominent attack in a mono one-shot at TARGET_RATE."""

    accepted = _accepted_onsets(samples, method)
    if not accepted:
        return Onset(None, None, method, 0.0)
    seconds, confidence = accepted[0]
    return Onset(seconds, seconds, method, confidence)


def list_onsets(samples: np.ndarray, method: str = "refined") -> list[float]:
    """Return every accepted onset time (seconds) for a mono hit at TARGET_RATE."""

    return [time for time, _ in _accepted_onsets(samples, method)]
