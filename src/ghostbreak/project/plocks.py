"""Audio parameter locks on existing sample trigs, plus the unified lock writer.

Patterns (0–15) and tracks (0–7) are zero-based. Steps run from 1 to 64.
Each step has a 32-byte record starting at audio track+98 for step 1.
:func:`get_plock`, :func:`set_plock` and :func:`clear_plock` address ordinary
indices 0–29. :func:`apply_locks` is the unified writer that maps
``PatternDocument`` locks, velocity-derived amp VOL (index 15) and Flex sample
locks (index 31) onto the bank buffer using :mod:`ghostbreak.project.lockregistry`,
enforcing an explicit ``allow`` policy before mutating any byte.

Index 30 stays unconfirmed (``writer="none"``) and is never written.
Edits leave all trig masks and the checksum alone. Call ``bank.seal_bank``
once after the last edit.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ghostbreak.project.bank import (
    AMP_VOL_INDEX,
    AMP_VOL_UNITY,
    PLOCK_BASE,
    PLOCK_STRIDE,
    TRIG_MASK,
    _audio_offset,
    _pattern_offset,
    _require_bank,
    _trig_bit,
    velocity_to_amp_vol,
)
from ghostbreak.project.lockregistry import (
    LOCK_ENTRIES_BY_INDEX,
    LOCK_ENTRIES_BY_KEY,
    AllowedLocks,
    resolve_allowed_locks,
)
from ghostbreak.project.lockspec import KNOWN, SAMPLE_LOCK_INDEX, lock_status
from ghostbreak.project.samplelocks import set_sample_lock

AMP_REL_INDEX = 14
PLOCK_DISABLED = 0xFF


@dataclass(frozen=True)
class LockWrite:
    """One step's locks for :func:`apply_locks`."""

    track: int
    step: int
    velocity: int | None = None
    sample_lock: int | None = None
    locks: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class LockWriteResult:
    """Summary of bytes written by :func:`apply_locks`."""

    written: int
    indices: frozenset[int]
    preview_only_indices: frozenset[int]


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


def _iter_lock_writes(source: Any, *, fill: bool) -> list[LockWrite]:
    """Normalise a ``PatternDocument``-shaped object or ``LockWrite`` iterable."""

    if hasattr(source, "tracks"):
        writes: list[LockWrite] = []
        for track in source.tracks:
            track_index = track.index
            for step in track.steps:
                plays = getattr(step, "plays", None)
                if callable(plays) and not plays(fill=fill):
                    continue
                writes.append(
                    LockWrite(
                        track=track_index,
                        step=step.step,
                        velocity=step.velocity,
                        sample_lock=step.sample_lock,
                        locks=step.locks,
                    )
                )
        return writes
    if isinstance(source, (str, bytes)) or not isinstance(source, Iterable):
        raise TypeError("source must be a PatternDocument or an iterable of LockWrite")
    items = list(source)
    if not all(isinstance(item, LockWrite) for item in items):
        raise TypeError("source must contain LockWrite objects")
    return items


def _disallow_message(index: int) -> str:
    entry = LOCK_ENTRIES_BY_INDEX[index]
    qualifier = ", preview-only" if entry.preview_only else ""
    return (
        f"lock {entry.key!r} (index {index}, status {entry.status}{qualifier}) "
        "is not allowed; pass allow=... to opt in"
    )


def apply_locks(
    bank: bytearray,
    pattern: int,
    source: Any,
    *,
    allow: AllowedLocks | None = None,
    tracks: Collection[int] | None = None,
    include_velocity: bool = True,
    fill: bool = False,
) -> LockWriteResult:
    """Write step locks from a ``PatternDocument`` or ``LockWrite`` iterable.

    ``allow`` controls which record indices (0–31) may be written, resolved via
    :func:`~ghostbreak.project.lockregistry.resolve_allowed_locks`. By default
    (``allow=None``), only AMP VOL (index 15) and Flex sample locks (index 31)
    are permitted, preserving legacy bank output byte for byte.

    Every lock is validated against ``allow``, writer support, value bounds and
    existing sample trigs before any byte in ``bank`` is modified.
    """

    _require_bank(bank)
    _pattern_offset(pattern)
    if not isinstance(include_velocity, bool):
        raise TypeError("include_velocity must be a bool")
    if not isinstance(fill, bool):
        raise TypeError("fill must be a bool")
    allowed = resolve_allowed_locks(allow)
    writes = _iter_lock_writes(source, fill=fill)

    ops: list[tuple[int, int, int, int]] = []
    for item in writes:
        if tracks is not None and item.track not in tracks:
            continue
        if not isinstance(item.locks, Mapping):
            raise TypeError("locks must be a mapping")
        byte_index, bit = _trig_bit(item.step)
        audio = _audio_offset(pattern, item.track)
        if not bank[audio + TRIG_MASK + byte_index] & (1 << bit):
            raise ValueError("p-lock requires a sample trig on this step")

        for key, value in item.locks.items():
            if not isinstance(key, str) or not key:
                raise ValueError("lock keys must be non-empty strings")
            if key == "sample_lock":
                raise ValueError(
                    "sample_lock must be set via Step.sample_lock (1-128), not locks"
                )
            entry = LOCK_ENTRIES_BY_KEY.get(key)
            if entry is None:
                raise ValueError(f"unknown lock key {key!r}")
            if entry.writer == "none":
                raise ValueError(
                    f"lock {key!r} (index {entry.index}) has no writer support"
                )
            if entry.index not in allowed:
                raise ValueError(_disallow_message(entry.index))
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"lock {key!r} value must be an integer")
            max_value = AMP_VOL_UNITY if entry.index == AMP_VOL_INDEX else 127
            if not 0 <= value <= max_value:
                raise ValueError(f"lock {key!r} value must be 0 to {max_value}")
            ops.append((item.track, item.step, entry.index, value))

        if include_velocity and "vol" not in item.locks and item.velocity is not None:
            if AMP_VOL_INDEX not in allowed:
                raise ValueError(_disallow_message(AMP_VOL_INDEX))
            ops.append(
                (item.track, item.step, AMP_VOL_INDEX, velocity_to_amp_vol(item.velocity))
            )

        if item.sample_lock is not None:
            if SAMPLE_LOCK_INDEX not in allowed:
                raise ValueError(_disallow_message(SAMPLE_LOCK_INDEX))
            slot = item.sample_lock
            if isinstance(slot, bool) or not isinstance(slot, int):
                raise TypeError("Flex slot must be an integer")
            if not 1 <= slot <= 128:
                raise ValueError("Flex slot must be 1 to 128")
            ops.append((item.track, item.step, SAMPLE_LOCK_INDEX, slot))

    written_indices: set[int] = set()
    for track, step, index, value in ops:
        if index == SAMPLE_LOCK_INDEX:
            set_sample_lock(bank, pattern, track, step, value)
        else:
            set_plock(bank, pattern, track, step, index, value)
        written_indices.add(index)

    preview_only = frozenset(
        index for index in written_indices if lock_status(index) is not KNOWN
    )
    return LockWriteResult(
        written=len(ops),
        indices=frozenset(written_indices),
        preview_only_indices=preview_only,
    )
