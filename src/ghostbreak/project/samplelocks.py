"""Flex sample locks on existing sample trigs. See docs/sample-locks.md.

Patterns and tracks are zero-based, steps and slots one-based. Edits leave
the other locks, masks and checksum alone. Call bank.seal_bank afterwards.
"""

from __future__ import annotations

from ghostbreak.project.bank import (
    PLOCK_BASE,
    PLOCK_STRIDE,
    TRIG_MASK,
    _audio_offset,
    _require_bank,
    _trig_bit,
)

SAMPLE_LOCK_INDEX = 31


def _offset(bank: bytearray, pattern: int, track: int, step: int) -> int:
    _require_bank(bank)
    byte_index, bit = _trig_bit(step)
    audio = _audio_offset(pattern, track)
    if not bank[audio + TRIG_MASK + byte_index] & (1 << bit):
        raise ValueError("sample lock requires a sample trig on this step")
    return audio + PLOCK_BASE + (step - 1) * PLOCK_STRIDE + SAMPLE_LOCK_INDEX


def get_sample_lock(bank: bytearray, pattern: int, track: int, step: int) -> int | None:
    """Return the one-based Flex slot, or None when using the Part default."""

    raw = bank[_offset(bank, pattern, track, step)]
    if raw == 0xFF:
        return None
    if raw > 127:
        raise ValueError("invalid Flex sample lock")
    return raw + 1


def set_sample_lock(
    bank: bytearray, pattern: int, track: int, step: int, slot: int
) -> None:
    """Lock this sample trig to Flex slot 1–128."""

    if isinstance(slot, bool) or not isinstance(slot, int):
        raise TypeError("Flex slot must be an integer")
    if not 1 <= slot <= 128:
        raise ValueError("Flex slot must be 1 to 128")
    bank[_offset(bank, pattern, track, step)] = slot - 1


def clear_sample_lock(bank: bytearray, pattern: int, track: int, step: int) -> None:
    """Restore just the sample-lock byte to 0xFF."""

    bank[_offset(bank, pattern, track, step)] = 0xFF
