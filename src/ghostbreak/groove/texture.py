"""Texture and room feel of a loop: air, transients, tails and width."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

from ghostbreak.groove.analyzer import LoopAnalysisError, _band, detect_onsets, prepare
from ghostbreak.samples.resample import TARGET_RATE
from ghostbreak.timbre import measure_timbre

_FRAME_S = 0.010
_FLOOR_DB = -96.0


@dataclass(frozen=True)
class LoopTexture:
    """One loop's descriptors. Every field is level-independent. ``None`` is unmeasurable."""

    air_db: float | None
    """Energy in 8-18 kHz over energy in 0.3-18 kHz."""

    shelf_db: float | None
    """Energy in 8-18 kHz over energy in 1-8 kHz. High-shelf tilt."""

    crest_db: float | None
    """Loop peak over loop RMS."""

    transient_db: float | None
    """Median over hits: peak in the first 10 ms over RMS 10-40 ms later."""

    floor_db: float | None
    """5th percentile of 10 ms frame RMS below the 95th. Low means a clean gap."""

    tail_db: float | None
    """Median over hits: RMS just before the next hit over the hit's own peak
    RMS. Nearer 0 means a wetter or more squashed room."""

    tail_density: float | None
    """Share of frames 10 to 40 dB under the loud frames: the audible room."""

    side_mid_db: float | None
    """Side over mid energy. ``None`` for mono."""

    correlation: float | None
    """Left/right correlation. ``None`` for mono."""


TEXTURE_FIELDS = tuple(item.name for item in fields(LoopTexture))


def measure_texture(samples: np.ndarray, sample_rate: int) -> LoopTexture:
    """Measure decoded floats, shape (frames,) or (frames, 1 or 2)."""

    audio = prepare(samples, sample_rate)
    peak = float(np.abs(audio).max())
    if peak == 0:
        raise LoopAnalysisError("silent audio")
    audio = audio / peak
    mono = audio.mean(axis=1)
    if not mono.any():
        raise LoopAnalysisError("channels cancel in mono")

    air = float(np.sum(_band(mono, 8_000, 18_000) ** 2))
    body = float(np.sum(_band(mono, 300, 18_000) ** 2))
    presence = float(np.sum(_band(mono, 1_000, 8_000) ** 2))

    size = round(_FRAME_S * TARGET_RATE)
    usable = mono[: mono.size // size * size].reshape(-1, size)
    frames = np.sqrt(np.mean(usable**2, axis=1))
    loud = float(np.percentile(frames, 95))
    relative = 20 * np.log10(np.maximum(frames / max(loud, 1e-12), 10 ** (_FLOOR_DB / 20)))

    transient, tail = _hits(mono)
    stereo = measure_timbre(audio, TARGET_RATE)
    return LoopTexture(
        air_db=_ratio_db(air, body),
        shelf_db=_ratio_db(air, presence),
        crest_db=_ratio_db(float(np.max(mono**2)), float(np.mean(mono**2))),
        transient_db=transient,
        floor_db=float(np.percentile(relative, 5)),
        tail_db=tail,
        tail_density=float(np.mean((relative <= -10) & (relative >= -40))),
        side_mid_db=_finite(stereo.side_mid_ratio_db),
        correlation=_finite(stereo.lr_correlation),
    )


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _ratio_db(numerator: float, denominator: float) -> float | None:
    if denominator <= 0:
        return None
    return max(_FLOOR_DB, 10 * math.log10(max(numerator / denominator, 1e-12)))


def _hits(mono: np.ndarray) -> tuple[float | None, float | None]:
    ms = TARGET_RATE / 1000
    onsets = np.rint(detect_onsets(mono) * TARGET_RATE).astype(int)
    transient, tail = [], []
    for start, stop in zip(onsets, np.append(onsets[1:], mono.size)):
        attack = mono[start : start + round(10 * ms)]
        after = mono[start + round(10 * ms) : min(stop, start + round(40 * ms))]
        if after.size < 5 * ms:
            continue
        peak = float(np.max(attack**2))
        if (value := _ratio_db(peak, float(np.mean(after**2)))) is not None:
            transient.append(value)
        if stop - start >= 60 * ms:
            before_next = mono[stop - round(20 * ms) : stop - round(5 * ms)]
            value = _ratio_db(float(np.mean(before_next**2)), float(np.mean(attack**2)))
            if value is not None:
                tail.append(value)
    return (
        float(np.median(transient)) if transient else None,
        float(np.median(tail)) if tail else None,
    )
