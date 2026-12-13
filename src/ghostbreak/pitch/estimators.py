"""Single-hit pitch proposals for #25. See docs/research/pitch-estimation.md."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.fft import next_fast_len, rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, find_peaks
from scipy.special import betaincc

# Allow a little measurement error at the nominal 40–800 Hz boundaries.
_MIN_HZ = 38
_MAX_HZ = 810


@dataclass(frozen=True)
class PitchEstimate:
    """Body pitch and optional kick sweep. Window duration and score refer to the body."""

    f0_hz: float | None
    f0_start_hz: float | None
    f0_end_hz: float | None
    voiced_prob: float
    window_s: float
    method: str
    midi_note: int | None
    cents: float | None


def _vertex(values: np.ndarray, index: int) -> float:
    """Sub-bin position of the parabola through an extremum and its neighbours."""

    left, centre, right = values[index - 1 : index + 2]
    if left == centre == right:
        return float(index)
    return float(index + 0.5 * (left - right) / (left - 2 * centre + right))


def _yin(x: np.ndarray, rate: int, probabilistic: bool) -> tuple[float | None, float]:
    """YIN steps 2–5 (de Cheveigné & Kawahara, 2002), with optional threshold prior."""

    # Suppress small, noise-induced dips before testing the threshold.
    x = gaussian_filter1d(x, 0.00005 * rate)
    # Keep the comparison length fixed across lags. Expand the squared
    # differences into two sums of squares and a sliding inner product.
    limit = min(len(x) // 2, math.ceil(rate / _MIN_HZ) + 1)
    width = len(x) - limit
    energy = np.r_[0.0, np.cumsum(x * x)]
    product = correlate(x, x[:width], mode="valid", method="fft")
    diff = np.maximum(0, energy[width] + energy[width:] - energy[:-width] - 2 * product)
    cumulative = np.cumsum(diff[1:])
    cmnd = np.ones_like(diff)
    np.divide(
        diff[1:] * np.arange(1, limit + 1), cumulative,
        out=cmnd[1:], where=cumulative > 0,
    )

    dips = find_peaks(-cmnd)[0]
    if dips.size == 0:
        return None, 0.0
    depths = cmnd[dips]
    if probabilistic:
        # Mauch & Dixon (2014), stage 1, continuous Beta(2, 12), no
        # above-threshold fallback. Each threshold votes for its first dip.
        mass = betaincc(2, 12, np.minimum(depths, 1.0))
        voiced = np.maximum.accumulate(mass)
        score = float(voiced[-1])
        if score < 0.5:
            return None, score
        choice = np.argmax(np.diff(voiced, prepend=0.0))
    else:
        below = np.flatnonzero(depths < 0.15)
        if below.size == 0:
            return None, 0.0
        choice = below[0]
        score = float(1 - depths[choice])

    hz = rate / _vertex(cmnd, dips[choice])
    if not _MIN_HZ <= hz <= _MAX_HZ:
        return None, 0.0
    return hz, score


def _spectrum(x: np.ndarray, rate: int) -> tuple[float | None, float]:
    """Interpolated FFT peak (Abe & Smith, 2004) with a periodicity check."""

    size = next_fast_len(8 * len(x))
    magnitude = np.abs(rfft(x * np.hanning(len(x)), size))
    peak = int(np.argmax(magnitude))
    if peak == 0 or peak == len(magnitude) - 1:
        return None, 0.0

    # Only move to a subharmonic when there is a separate, strong peak.
    peaks = find_peaks(magnitude, height=0.35 * magnitude[peak])[0]
    for index in peaks:
        ratio = peak / index
        if abs(ratio - 2) < 0.06 or abs(ratio - 3) < 0.09:
            peak = index
            break
    hz = rate * _vertex(magnitude, peak) / size
    if not _MIN_HZ <= hz <= _MAX_HZ or len(x) * hz < 1.5 * rate:
        return None, 0.0

    # Removing the mean before the FFT biases very short, low notes.
    x = x - x.mean()
    lag = round(rate / hz)
    a, b = x[:-lag], x[lag:]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    score = float(np.clip((a @ b) / norm, 0, 1)) if norm else 0.0
    return (hz if score >= 0.65 else None), score


def _frame(x: np.ndarray, rate: int, method: str) -> tuple[float | None, float]:
    if len(x) < 0.02 * rate or np.ptp(x) == 0:
        return None, 0.0
    if method == "spectrum":
        return _spectrum(x, rate)
    return _yin(x, rate, method == "pyin")


def estimate_pitch(
    samples: np.ndarray, sample_rate: int, *, instrument: str, method: str = "spectrum"
) -> PitchEstimate:
    """Estimate a mono one-shot aligned to the onset, without changing the input.

    Choose 'kick', 'tom', 'snare', 'hat', 'cymbal' or 'clap'. The last three
    always abstain. Choose 'spectrum' (default), 'yin' (fixed threshold)
    or 'pyin' (probabilistic threshold, single frames only).
    """

    if instrument not in ("kick", "tom", "snare", "hat", "cymbal", "clap"):
        raise ValueError("expected a drum instrument")
    if method not in ("yin", "pyin", "spectrum"):
        raise ValueError("unknown pitch method")
    if not isinstance(sample_rate, int) or sample_rate <= 2 * _MAX_HZ:
        raise ValueError(f"sample rate must be an integer above {2 * _MAX_HZ} Hz")
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("expected finite mono samples")

    if instrument in ("hat", "cymbal", "clap"):
        return PitchEstimate(None, None, None, 0.0, 0.0, "unvoiced", None, None)

    kick = instrument == "kick"
    start = round(0.005 * sample_rate)
    stop = round((0.165 if kick else 0.085) * sample_rate)
    hit = x[start:stop]
    body = hit[-round(0.080 * sample_rate) :]
    window = len(body) / sample_rate
    hz, score = _frame(body, sample_rate, method)
    if hz is None:
        return PitchEstimate(None, None, None, score, window, method, None, None)

    first = last = None
    span = round(0.055 * sample_rate)
    if kick and len(hit) >= 2 * span:
        first, _ = _frame(hit[:span], sample_rate, method)
        last, _ = _frame(hit[-span:], sample_rate, method)
    note = 69 + 12 * math.log2(hz / 440)
    midi = round(note)
    return PitchEstimate(hz, first, last, score, window, method, midi, 100 * (note - midi))
