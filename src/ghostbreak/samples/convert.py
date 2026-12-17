"""Convert decoded audio to 44.1 kHz integer PCM for the Octatrack.

Byte-identical copies of files that are already legal never reach this
module. Everything else is handled in this order:

1. Remove a stuck DC baseline, and only then, when both ends of a channel
   rest on the same offset. A one-shot that starts and ends in silence is
   left alone: its mean is part of the hit, not a converter offset.
2. Resample to 44.1 kHz when the rate is not already 44.1 kHz.
3. If the 4× oversampled peak is above −0.1 dBTP, apply one gain to every
   channel so the estimated true peak sits on that ceiling. Quieter files
   are not brought up. This is clip protection, not normalisation.
4. Quantise. TPDF dither (2 LSB peak-to-peak) is added only when the bit
   depth drops, including any float source. Keeping 16- or 24-bit does not
   dither, even though resampling passed through float64.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from ghostbreak.samples.audio import AudioData
from ghostbreak.samples.resample import TARGET_RATE, resample_to_44100

# −0.1 dBTP. Small enough that a hot one-shot stays hot, and far enough
# below 0 dBTP that 1 LSB of dither cannot reach the integer rails.
TRUE_PEAK_CEILING_DBTP = -0.1
TRUE_PEAK_CEILING = 10 ** (TRUE_PEAK_CEILING_DBTP / 20.0)

# Both ends must agree, and the offset must be large enough to matter.
# 1e-4 is about −80 dBFS. A tone's two ends do not share a median.
DC_EDGE_SAMPLES = 64
DC_EDGE_AGREEMENT = 1e-4
DC_OFFSET_THRESHOLD = 1e-4


@dataclass(frozen=True)
class ConvertedAudio:
    """Integer PCM ready to write. ``pcm`` has shape ``(frames, channels)``."""

    pcm: np.ndarray
    sample_rate: int
    bit_depth: int
    frames: int
    channels: int
    dither_applied: bool
    gain: float
    dc_baseline_removed: tuple[float, ...]


@dataclass(frozen=True)
class PreparedAudio:
    """44.1 kHz float audio after DC removal, resample and peak safety."""

    samples: np.ndarray
    bit_depth: int
    dither: bool
    gain: float
    dc_baseline_removed: tuple[float, ...]


def prepare_audio(data: AudioData, *, bit_depth: int | None) -> PreparedAudio:
    """Return float samples ready for opt-in processing and quantisation."""

    samples = np.asarray(data.samples, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] not in (1, 2):
        channels = 0 if samples.ndim != 2 else samples.shape[1]
        raise ValueError(
            f"{channels} channels; the Octatrack takes mono or stereo"
        )
    if samples.shape[0] == 0:
        raise ValueError("audio has no frames")

    samples, removed = _remove_resting_baseline(samples)
    if data.info.sample_rate != TARGET_RATE:
        samples = resample_to_44100(samples, data.info.sample_rate)

    peak = _safety_peak(samples)
    gain = 1.0
    if peak > TRUE_PEAK_CEILING:
        gain = TRUE_PEAK_CEILING / peak
        samples = samples * gain

    target = choose_bit_depth(data, bit_depth)
    return PreparedAudio(
        samples=samples,
        bit_depth=target,
        dither=depth_drops(data, target),
        gain=gain,
        dc_baseline_removed=removed,
    )


def convert_audio(
    data: AudioData,
    *,
    bit_depth: int | None,
    rng: np.random.Generator,
) -> ConvertedAudio:
    """Return 44.1 kHz PCM at ``bit_depth`` (or the kept source depth)."""

    prepared = prepare_audio(data, bit_depth=bit_depth)
    pcm = quantize_pcm(
        prepared.samples, prepared.bit_depth, dither=prepared.dither, rng=rng
    )
    return ConvertedAudio(
        pcm=pcm,
        sample_rate=TARGET_RATE,
        bit_depth=prepared.bit_depth,
        frames=int(pcm.shape[0]),
        channels=int(pcm.shape[1]),
        dither_applied=prepared.dither,
        gain=prepared.gain,
        dc_baseline_removed=prepared.dc_baseline_removed,
    )


def choose_bit_depth(data: AudioData, requested: int | None) -> int:
    """16 or 24. The default keeps an integer source and writes float as 24."""

    if requested is not None:
        if requested not in (16, 24):
            raise ValueError("bit depth must be 16 or 24")
        return requested
    if data.info.sample_format == "float" or data.info.bits > 24:
        return 24
    if data.info.bits == 16:
        return 16
    if data.info.bits >= 24:
        return 24
    return 16


def depth_drops(data: AudioData, target_bits: int) -> bool:
    """True when quantising throws away source precision.

    Float and integer wider than the target count as a drop. Expanding
    16-bit to 24-bit, or requantising 24-bit back to 24-bit after a
    resample, does not.
    """

    if data.info.sample_format == "float":
        return True
    return data.info.bits > target_bits


def quantize_pcm(
    samples: np.ndarray,
    bits: int,
    *,
    dither: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Round float audio to signed integer PCM.

    With ``dither``, add non-subtractive triangular-PDF noise of 2 LSB
    peak-to-peak before rounding: the difference of two independent
    uniform ``[0, 1)`` draws, which is triangular on ``(-1, 1)`` LSB.
    That is the Lipshitz, Wannamaker and Vanderkooy (1992) TPDF. Rounding
    is half away from zero. Results are clipped to the integer rails.
    """

    if bits not in (16, 24):
        raise ValueError("bit depth must be 16 or 24")
    scale = float(2 ** (bits - 1))
    scaled = np.asarray(samples, dtype=np.float64) * scale
    if dither:
        scaled = scaled + (rng.random(scaled.shape) - rng.random(scaled.shape))
    quantized = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
    np.clip(quantized, -scale, scale - 1.0, out=quantized)
    if bits == 16:
        return quantized.astype(np.int16)
    return quantized.astype(np.int32)


def true_peak(samples: np.ndarray) -> float:
    """Estimate the intersample peak with 4× ``resample_poly``.

    The 4× stage uses SciPy's default Kaiser window. It is only a meter.
    The anti-alias filter for the actual 44.1 kHz conversion is separate.
    """

    values = np.asarray(samples, dtype=np.float64)
    if values.size == 0:
        return 0.0
    oversampled = resample_poly(values, 4, 1, axis=0, padtype="constant", cval=0.0)
    return float(np.max(np.abs(oversampled)))


def _safety_peak(samples: np.ndarray) -> float:
    sample_peak = float(np.max(np.abs(samples)))
    return max(sample_peak, true_peak(samples))


def _remove_resting_baseline(samples: np.ndarray) -> tuple[np.ndarray, tuple[float, ...]]:
    frames = samples.shape[0]
    edge = min(DC_EDGE_SAMPLES, max(1, frames // 10))
    # A one-frame file would use the same sample as both edges and wipe it.
    if edge * 2 > frames:
        return samples, tuple(0.0 for _ in range(samples.shape[1]))
    output = samples.copy()
    removed: list[float] = []
    for channel in range(samples.shape[1]):
        column = samples[:, channel]
        head = float(np.median(column[:edge]))
        tail = float(np.median(column[-edge:]))
        baseline = 0.5 * (head + tail)
        if abs(head - tail) <= DC_EDGE_AGREEMENT and abs(baseline) > DC_OFFSET_THRESHOLD:
            output[:, channel] = column - baseline
            removed.append(baseline)
        else:
            removed.append(0.0)
    return output, tuple(removed)
