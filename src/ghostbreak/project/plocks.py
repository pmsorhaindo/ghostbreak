"""Ordinary audio parameter locks on existing sample trigs.

Patterns (0–15) and tracks (0–7) are zero-based. Steps run from 1 to 64.
Each step has a 32-byte record starting at audio track+98 for step 1.
Only indices 0–29 are available here. Index 31 is the Flex sample lock
(see samplelocks.py and docs/research/parameter-locks.md). Index 30 stays
unconfirmed (it remained 0xFF on Flex), so neither is written here.

Edits leave all trig masks and the checksum alone. Call bank.seal_bank
once after the last edit.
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

AMP_REL_INDEX = 14
PLOCK_DISABLED = 0xFF


def _plock_offset(
    bank: bytearray, pattern: int, track: int, step: int, index: int
) -> int:
    _require_bank(bank)
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("index must be an integer")
    if not 0 <= index <= 29:
        raise ValueError("ordinary p-lock index must be 0 to 29")
    byte_index, bit = _trig_bit(step)
    audio = _audio_offset(pattern, track)
    if not bank[audio + TRIG_MASK + byte_index] & (1 << bit):
        raise ValueError("p-lock requires a sample trig on this step")
    return audio + PLOCK_BASE + (step - 1) * PLOCK_STRIDE + index


def get_plock(
    bank: bytearray, pattern: int, track: int, step: int, index: int
) -> int:
    """Read the raw parameter byte, including ``0xFF`` for an unlocked parameter."""

    return bank[_plock_offset(bank, pattern, track, step, index)]


def set_plock(
    bank: bytearray, pattern: int, track: int, step: int, index: int, value: int
) -> None:
    """Lock one parameter to a raw value of 0–127, preserving other locks."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("value must be an integer")
    if not 0 <= value <= 127:
        raise ValueError("value must be 0 to 127")
    bank[_plock_offset(bank, pattern, track, step, index)] = value


def clear_plock(
    bank: bytearray, pattern: int, track: int, step: int, index: int
) -> None:
    """Restore just this parameter to the unlocked sentinel ``0xFF``."""

    bank[_plock_offset(bank, pattern, track, step, index)] = PLOCK_DISABLED


def set_amp_release_plock(
    bank: bytearray, pattern: int, track: int, step: int, value: int
) -> None:
    """Lock AMP REL to a raw byte. Its time mapping is UNVERIFIED on MKII 1.40C."""

    set_plock(bank, pattern, track, step, AMP_REL_INDEX, value)
