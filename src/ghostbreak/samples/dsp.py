"""DSP ops for sample-processing recipes (F5-D, F5-E and F5-F of #105).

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
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, lfilter, sosfiltfilt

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


SHAPE_RANGE_DB = 12.0
_SHAPE_HOLD_MS = 10.0
_SHAPE_SMOOTH_MS = 1.0
# A fast/slow envelope gap of this many dB gives the full attack or sustain gain.
_SHAPE_FULL_DIFF_DB = 6.0
# −120 dBFS: keeps the dB ratio defined and equal to 0 dB through digital silence.
_SHAPE_FLOOR = 1e-6


@dataclass(frozen=True)
class TransientShaped:
    """Result of the transient shaper.

    ``max_gain_db`` and ``min_gain_db`` are the largest and smallest gain
    applied to any frame (both 0 when the shaper was the identity).
    """

    samples: np.ndarray
    max_gain_db: float
    min_gain_db: float


PITCH_RANGE_SEMITONES = 24.0
_PITCH_ZEROS = 48
_PITCH_BETA = 10.0
# Fraction of the Nyquist band (input or output, whichever is lower) that is kept.
_PITCH_BAND = 0.95
_PITCH_CHUNK_WEIGHTS = 1 << 20


@dataclass(frozen=True)
class PitchResampled:
    """Result of a pitch resample.

    ``ratio`` is the frequency (and speed) factor ``2 ** (semitones / 12)``;
    the output is ``frames_out`` long, about ``frames_in / ratio``.
    """

    samples: np.ndarray
    ratio: float
    frames_in: int
    frames_out: int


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


def transient_shape(
    samples: np.ndarray,
    attack_db: float,
    sustain_db: float,
    fast_ms: float = 5.0,
    slow_ms: float = 50.0,
    sample_rate: int = TARGET_RATE,
) -> TransientShaped:
    """Dual-envelope transient shaper: re-balance a hit's onset against its tail.

    The detector is the per-frame peak over all channels, so one gain curve
    drives every channel and the stereo image does not move. It is held for
    10 ms (looking back only) to flatten the rectified waveform, then followed
    by a fast and a slow one-pole envelope, both starting from silence so a
    hit that begins on frame 0 still counts as an onset. When the fast
    envelope is above the slow one the signal is rising (attack); when it is
    below, the signal is decaying (sustain). The gap in dB, saturating at
    6 dB, weights ``attack_db`` and ``sustain_db`` respectively, and the gain
    curve is smoothed over about 1 ms before it is applied.

    Steady signals have equal envelopes and are left alone. ``attack_db == 0``
    and ``sustain_db == 0`` returns an exact copy. Gains reach at most
    ±12 dB, so the output is finite; nothing limits it, so a boost can pass
    full scale (follow it with ``gain_to_peak`` if that matters). The length
    never changes, and any length from one frame up is accepted.
    """

    audio = as_framed(samples)
    attack_db = _shape_param("attack_db", attack_db, -SHAPE_RANGE_DB, SHAPE_RANGE_DB)
    sustain_db = _shape_param("sustain_db", sustain_db, -SHAPE_RANGE_DB, SHAPE_RANGE_DB)
    fast_ms = _shape_param("fast_ms", fast_ms, 0.0, 1000.0, exclusive_low=True)
    slow_ms = _shape_param("slow_ms", slow_ms, 0.0, 1000.0, exclusive_low=True)
    if fast_ms >= slow_ms:
        raise ValueError("transient_shape fast_ms must be below slow_ms")
    if attack_db == 0.0 and sustain_db == 0.0:
        return TransientShaped(audio.copy(), 0.0, 0.0)

    level = np.max(np.abs(audio), axis=1)
    hold = max(1, ms_to_frames(_SHAPE_HOLD_MS, sample_rate))
    held = maximum_filter1d(
        level, size=hold, origin=(hold - 1) // 2, mode="constant", cval=0.0
    )
    fast = _one_pole(held, fast_ms, sample_rate)
    slow = _one_pole(held, slow_ms, sample_rate)
    diff_db = 20.0 * np.log10((fast + _SHAPE_FLOOR) / (slow + _SHAPE_FLOOR))
    rising = np.clip(diff_db / _SHAPE_FULL_DIFF_DB, 0.0, 1.0)
    falling = np.clip(-diff_db / _SHAPE_FULL_DIFF_DB, 0.0, 1.0)
    gain_db = attack_db * rising + sustain_db * falling
    smooth = max(1, ms_to_frames(_SHAPE_SMOOTH_MS, sample_rate))
    gain_db = uniform_filter1d(gain_db, size=smooth, mode="nearest")
    shaped = audio * (10.0 ** (gain_db / 20.0))[:, None]
    return TransientShaped(shaped, float(np.max(gain_db)), float(np.min(gain_db)))


def pad_leading(samples: np.ndarray, frames: int) -> LeadingPad:
    """Prepend ``frames`` frames of digital silence."""

    audio = as_framed(samples)
    if frames < 0:
        raise ValueError("pad_leading frames must not be negative")
    silence = np.zeros((frames, audio.shape[1]), dtype=audio.dtype)
    return LeadingPad(np.concatenate((silence, audio), axis=0), frames)


def pitch_resample(
    samples: np.ndarray,
    semitones: float,
) -> PitchResampled:
    """Re-pitch by ``semitones`` the way a sampler does: play it faster or slower.

    The output keeps the sample rate, so every frequency is multiplied by
    ``ratio = 2 ** (semitones / 12)`` and the duration is divided by it
    (+12 st doubles the pitch and halves the length). Output frame ``m`` is
    the band-limited reconstruction of the input at ``m * ratio`` frames, so
    the shift is exact for any real ``semitones``, not a rational
    approximation.

    The reconstruction kernel is a Kaiser-windowed sinc (``beta`` 10, about
    100 dB of stopband, 48 zero crossings per side). When pitching up it is
    stretched to cut at 0.95 of the *output* Nyquist, so content that would
    fold back above it is removed instead of aliasing; when pitching down it
    cuts at 0.95 of the input Nyquist to reject spectral images. Each output
    frame's weights are normalised to sum to one, so DC gain is exactly
    unity. Audio beyond either end counts as silence.

    ``semitones == 0`` returns an exact copy. Silence stays silent and any
    length from one frame up works (the output has at least one frame).
    Channels are filtered independently, so a stereo file keeps its image.
    The kernel can overshoot a full-scale input slightly; nothing limits the
    output (follow with ``gain_to_peak`` if that matters).
    """

    audio = as_framed(samples)
    semitones = _pitch_param(semitones)
    frames_in = audio.shape[0]
    if semitones == 0.0:
        return PitchResampled(audio.copy(), 1.0, frames_in, frames_in)

    ratio = 2.0 ** (semitones / 12.0)
    frames_out = max(1, int(round(frames_in / ratio)))
    cutoff = 0.5 * _PITCH_BAND * min(1.0, 1.0 / ratio)
    half_width = _PITCH_ZEROS / (2.0 * cutoff)
    reach = int(math.ceil(half_width))
    taps = np.arange(-reach + 1, reach + 1)
    channels = audio.shape[1]
    # padded[j] holds input frame j - reach.
    padded = np.concatenate(
        (np.zeros((reach, channels)), audio, np.zeros((reach + 1, channels)))
    )
    output = np.empty((frames_out, channels))
    chunk = max(1, _PITCH_CHUNK_WEIGHTS // taps.size)
    for start in range(0, frames_out, chunk):
        stop = min(frames_out, start + chunk)
        position = np.arange(start, stop, dtype=np.float64) * ratio
        base = np.floor(position).astype(np.int64)
        distance = position[:, None] - (base[:, None] + taps[None, :])
        weights = _pitch_kernel(distance, cutoff, half_width)
        weights /= weights.sum(axis=1, keepdims=True)
        index = base[:, None] + taps[None, :] + reach
        output[start:stop] = np.einsum("mt,mtc->mc", weights, padded[index])
    return PitchResampled(output, ratio, frames_in, frames_out)


def _pitch_kernel(distance: np.ndarray, cutoff: float, half_width: float) -> np.ndarray:
    inside = np.abs(distance) < half_width
    unit = np.where(inside, distance / half_width, 1.0)
    window = np.i0(_PITCH_BETA * np.sqrt(1.0 - unit * unit)) / np.i0(_PITCH_BETA)
    return np.where(inside, 2.0 * cutoff * np.sinc(2.0 * cutoff * distance) * window, 0.0)


def _pitch_param(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"pitch_resample semitones must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or abs(number) > PITCH_RANGE_SEMITONES:
        raise ValueError(
            f"pitch_resample semitones must be between "
            f"{-PITCH_RANGE_SEMITONES:g} and {PITCH_RANGE_SEMITONES:g}, got {value!r}"
        )
    return number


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


def _shape_param(
    name: str,
    value: float,
    low: float,
    high: float,
    *,
    exclusive_low: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"transient_shape {name} must be a number, got {value!r}")
    number = float(value)
    below = number <= low if exclusive_low else number < low
    if not math.isfinite(number) or below or number > high:
        raise ValueError(
            f"transient_shape {name} must be between {low:g} and {high:g}, got {value!r}"
        )
    return number


def _one_pole(values: np.ndarray, time_constant_ms: float, sample_rate: int) -> np.ndarray:
    """Exponential smoother, starting from silence."""

    pole = math.exp(-1000.0 / (time_constant_ms * sample_rate))
    return lfilter([1.0 - pole], [1.0, -pole], values)
