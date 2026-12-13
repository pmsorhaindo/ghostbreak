"""CANDIDATE / UNVERIFIED micro-timing for MKII OS 1.40C.

See docs/research/microtiming-encoding.md (#19). These helpers operate
on the 1X grid and are deliberately separate from the project writers.
"""

from __future__ import annotations

import math
from fractions import Fraction

from ghostbreak.project.bank import MICRO_BASE, _audio_offset, _require_bank, _trig_bit

_LIMIT = 23


def ticks_to_ms(ticks: int, bpm: float) -> float:
    """CANDIDATE / UNVERIFIED. Convert signed 1/384 notes to ms without clipping."""

    if isinstance(ticks, bool) or not isinstance(ticks, int):
        raise TypeError("ticks must be an integer")
    if isinstance(bpm, bool) or not math.isfinite(bpm) or bpm <= 0:
        raise ValueError("bpm must be finite and positive")
    return ticks * 60_000 / (bpm * 96)


def quantise_ticks(ms_or_fraction: float | Fraction, bpm: float) -> int:
    """CANDIDATE / UNVERIFIED. Round to the nearest tick, then clamp to ±23.

    Numbers are milliseconds except for a Fraction of a whole note, e.g.
    Fraction(1, 32) is 12 ticks at any tempo. Exact ties round to even.
    """

    tick_ms = ticks_to_ms(1, bpm)
    if isinstance(ms_or_fraction, Fraction):
        ticks = ms_or_fraction * 384
    else:
        if isinstance(ms_or_fraction, bool) or not math.isfinite(ms_or_fraction):
            raise ValueError("milliseconds must be finite")
        ticks = ms_or_fraction / tick_ms
    return max(-_LIMIT, min(_LIMIT, round(ticks)))


def candidate_encode(ticks: int) -> tuple[int, int]:
    """CANDIDATE / UNVERIFIED. Return byte 1 offset bits and byte 2's 0/128 flag."""

    if isinstance(ticks, bool) or not isinstance(ticks, int):
        raise TypeError("ticks must be an integer")
    if not -_LIMIT <= ticks <= _LIMIT:
        raise ValueError("ticks must be -23 to 23")
    return (ticks // 2) & 0x1F, (ticks & 1) << 7


def candidate_decode(byte1: int, byte2: int) -> int:
    """CANDIDATE / UNVERIFIED. Ignore count and condition. Reject offsets outside ±23."""

    for value in (byte1, byte2):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
            raise ValueError("expected two bytes")
    ticks = ((byte1 & 0x1F) << 1) | (byte2 >> 7)
    if ticks >= 32:
        ticks -= 64
    if not -_LIMIT <= ticks <= _LIMIT:
        raise ValueError("decoded ticks outside -23 to 23")
    return ticks


def _record(bank: bytearray, pattern: int, track: int, step: int) -> int:
    """CANDIDATE / UNVERIFIED. Use the same step order as roundtrip._track_field."""

    _require_bank(bank)
    _trig_bit(step)  # Reuse the step bounds check, ignoring the mask position.
    return _audio_offset(pattern, track) + MICRO_BASE + 2 * (step - 1)


def set_micro_offset(
    bank: bytearray, pattern: int, track: int, step: int, ticks: int
) -> None:
    """CANDIDATE / UNVERIFIED. Set one audio step's offset in place (−23…+23).

    Pattern and track are zero-based. Assume steps 1–64 occupy consecutive
    byte pairs at track+2210. Preserve count and condition, including when
    resetting to zero. No trig is added. Call bank.seal_bank after all edits.
    """

    pos = _record(bank, pattern, track, step)
    offset, odd = candidate_encode(ticks)
    bank[pos] = (bank[pos] & 0xE0) | offset
    bank[pos + 1] = (bank[pos + 1] & 0x7F) | odd


def get_micro_offset(bank: bytearray, pattern: int, track: int, step: int) -> int:
    """CANDIDATE / UNVERIFIED. Read signed ticks using set_micro_offset's indexing."""

    pos = _record(bank, pattern, track, step)
    return candidate_decode(bank[pos], bank[pos + 1])
