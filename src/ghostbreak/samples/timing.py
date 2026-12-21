"""Hit-timing planner: whole ticks plus a sub-tick residual (#102, #21).

Pure arithmetic with no I/O. A target hit time, relative to its grid step,
splits into a signed whole-tick trigger offset (at most ``±23`` ticks at 1X)
and a sub-tick residual that only leading silence can reach. One tick is
1/384 of a whole note, ``60 / (BPM * 96)`` seconds, and 24 ticks make a 16th
step. Rounding is exact (``Fraction`` internally), with ties to even.

Sign convention: positive means later. A positive target is a delay and a
positive tick offset delays the trigger. ``residual = target - ticks * tick``,
so a positive residual means the trigger still lands early and a negative one
means it lands late. Silence only delays playback, so padding is considered
only through a non-negative leading pad.

This module does not write projects or render samples. The tick range matches
the candidate micro-timing helpers in ``ghostbreak.project.microtiming``,
which stay unverified on MKII OS 1.40C (#19).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

TICKS_PER_WHOLE_NOTE = 384
TICKS_PER_16TH = 24
MAX_TICKS = 23
DEFAULT_SAMPLE_RATE = 44_100


def _bpm_fraction(bpm: float) -> Fraction:
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float, Fraction)):
        raise TypeError("bpm must be a number")
    if isinstance(bpm, float) and not math.isfinite(bpm):
        raise ValueError("bpm must be finite and positive")
    value = Fraction(bpm)
    if value <= 0:
        raise ValueError("bpm must be finite and positive")
    return value


def tick_ms(bpm: float) -> float:
    """Milliseconds in one tick at 1X, ``625 / bpm``."""

    return float(Fraction(625) / _bpm_fraction(bpm))


def _target_ticks(target: float | Fraction, bpm: Fraction) -> tuple[Fraction, Fraction]:
    """Return the exact target in ticks and the exact tick length in ms."""

    tick = Fraction(625) / bpm
    if isinstance(target, Fraction):
        return target * TICKS_PER_WHOLE_NOTE, tick
    if isinstance(target, bool) or not isinstance(target, (int, float)):
        raise TypeError("target must be milliseconds (number) or a Fraction of a whole note")
    if isinstance(target, float) and not math.isfinite(target):
        raise ValueError("target must be finite")
    return Fraction(target) / tick, tick


def quantise_ticks_with_residual(target: float | Fraction, bpm: float) -> tuple[int, float]:
    """Round a target delay to whole ticks, clamp to ±23, and return what is left.

    ``target`` is milliseconds, or a ``Fraction`` of a whole note (so
    ``Fraction(1, 32)`` is 12 ticks at any tempo). Returns ``(ticks, residual_ms)``
    with ``residual_ms = target_ms - ticks * tick_ms`` measured after clamping.
    Without clamping the residual lies within half a tick either way. When the
    target is outside the range it also carries the clamped excess.
    """

    exact_ticks, tick = _target_ticks(target, _bpm_fraction(bpm))
    ticks, residual = _quantise(exact_ticks, tick)
    return ticks, float(residual)


def _quantise(exact_ticks: Fraction, tick: Fraction) -> tuple[int, Fraction]:
    ticks = max(-MAX_TICKS, min(MAX_TICKS, round(exact_ticks)))
    return ticks, (exact_ticks - ticks) * tick


@dataclass(frozen=True)
class HitTiming:
    """Plan for one hit. Positive values are later.

    ``ticks`` is the trigger offset to write and ``pad_frames`` is the leading
    silence to prepend to a processed copy of the sample (``0`` means use the
    original). ``residual_ms`` is the error left after the trigger offset and
    padding. ``clamped`` is true when the target needed more than ±23 ticks, so
    the caller should move to another step instead of padding.
    """

    bpm: float
    target_ms: float
    ticks: int
    tick_ms: float
    pad_frames: int
    pad_ms: float
    residual_ms: float
    clamped: bool


def plan_hit_timing(
    target: float | Fraction,
    bpm: float,
    *,
    pcenter_ms: float = 0.0,
    allow_padding: bool = False,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> HitTiming:
    """Plan the trigger offset and optional padding for one hit.

    ``target`` is as for :func:`quantise_ticks_with_residual`. ``pcenter_ms``
    is a P-center correction: the sound is perceived that many milliseconds
    after its onset, so the onset target moves earlier by that amount.

    With ``allow_padding=False`` (the default, as padding stays opt-in) the
    plan is the nearest tick and the residual is reported but not corrected.
    With ``allow_padding=True`` the residual is removed with leading silence
    when the target is within range. A trigger that lands early gets
    ``pad = residual``. One that lands late is triggered a tick earlier, if
    that stays within -23, and padded by ``residual + tick``. Padding is
    rounded to whole frames, so a small residual of at most half a frame
    can remain. Clamped targets are never padded.
    """

    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(pcenter_ms, bool) or not isinstance(pcenter_ms, (int, float)):
        raise TypeError("pcenter_ms must be a number")
    if isinstance(pcenter_ms, float) and not math.isfinite(pcenter_ms):
        raise ValueError("pcenter_ms must be finite")

    bpm_exact = _bpm_fraction(bpm)
    exact_ticks, tick = _target_ticks(target, bpm_exact)
    target_ms = exact_ticks * tick - Fraction(pcenter_ms)
    exact_ticks = target_ms / tick
    ticks, residual = _quantise(exact_ticks, tick)
    clamped = round(exact_ticks) != ticks

    pad_frames = 0
    pad = Fraction(0)
    if allow_padding and not clamped:
        pad_ms = residual
        if residual < 0:
            if ticks - 1 >= -MAX_TICKS:
                ticks -= 1
                pad_ms = residual + tick
            else:
                pad_ms = Fraction(0)
        pad_frames = round(pad_ms * sample_rate / 1000)
        pad = Fraction(pad_frames * 1000, sample_rate)
        residual = target_ms - ticks * tick - pad

    return HitTiming(
        bpm=float(bpm_exact),
        target_ms=float(target_ms),
        ticks=ticks,
        tick_ms=float(tick),
        pad_frames=pad_frames,
        pad_ms=float(pad),
        residual_ms=float(residual),
        clamped=clamped,
    )
