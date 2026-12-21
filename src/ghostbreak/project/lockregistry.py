"""Parameter-lock metadata for tooling, from docs/research/parameter-locks.md.

Each entry says which byte of the 32-byte step record a control is believed
to use and how much evidence backs that: ``known`` (seen on hardware),
``inferred`` (writer layout and manual order) or ``unknown``. ``lock_registry``
returns plain JSON data. A later ``lockspec`` module can supply its own
entries to :func:`lock_registry` without changing the shape.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ghostbreak.project.bank import PLOCK_BASE, PLOCK_STRIDE, PLOCK_STEPS
from ghostbreak.project.plocks import PLOCK_DISABLED

REGISTRY_SCHEMA = "ghostbreak.locks/1"
SOURCE_DOC = "docs/research/parameter-locks.md"
STATUSES = ("known", "inferred", "unknown")
WRITER_SUPPORT = ("raw-plock", "velocity", "sample-lock", "none")


@dataclass(frozen=True)
class LockEntry:
    """One byte of the step record. ``key`` is the name used in ``Step.locks``."""

    index: int
    key: str
    page: str
    label: str
    status: str
    source: str
    range: str
    writer: str = "raw-plock"
    document_field: str = "locks"

    def __post_init__(self) -> None:
        if not 0 <= self.index < PLOCK_STRIDE:
            raise ValueError("lock index must be within the step record")
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        if self.writer not in WRITER_SUPPORT:
            raise ValueError(f"writer must be one of {WRITER_SUPPORT}")
        if not self.key:
            raise ValueError("lock key must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "key": self.key,
            "page": self.page,
            "label": self.label,
            "status": self.status,
            "source": self.source,
            "range": self.range,
            "writer": self.writer,
            "document_field": self.document_field,
        }


def _inferred(
    index: int, key: str, page: str, label: str, source: str, rng: str, **kw: Any
) -> LockEntry:
    return LockEntry(index, key, page, label, "inferred", source, rng, **kw)


def _unknown(
    index: int,
    key: str,
    page: str,
    label: str,
    source: str,
    rng: str = "unknown",
    **kw: Any,
) -> LockEntry:
    return LockEntry(index, key, page, label, "unknown", source, rng, **kw)


LOCK_ENTRIES: tuple[LockEntry, ...] = (
    _inferred(0, "ptch", "Flex SRC", "PTCH", "W, M A.2", "±1 octave, integer semitones"),
    _inferred(1, "strt", "Flex SRC", "STRT", "W, M A.2, M 13.2.2", "linear start, range unknown, or SL1-SL64"),
    _inferred(2, "len", "Flex SRC", "LEN", "W, M A.2", "slices or time, range unknown"),
    _inferred(3, "rate", "Flex SRC", "RATE", "W, M A.2", "negative reverses, zero stops, limits unknown"),
    _inferred(4, "rtrg", "Flex SRC", "RTRG", "W, M A.2", "retrigs, range unknown"),
    _inferred(5, "rtim", "Flex SRC", "RTIM", "W, M A.2", "sequencer steps, range unknown"),
    _inferred(6, "spd1", "LFO", "SPD1", "W, M 11.4.7", "tempo-synced, range unknown"),
    _inferred(7, "spd2", "LFO", "SPD2", "W, M 11.4.7", "tempo-synced, range unknown"),
    _inferred(8, "spd3", "LFO", "SPD3", "W, M 11.4.7", "tempo-synced, range unknown"),
    _inferred(9, "dep1", "LFO", "DEP1", "W, M 11.4.8", "127 allows full excursion, limits unknown"),
    _inferred(10, "dep2", "LFO", "DEP2", "W, M 11.4.8", "127 allows full excursion, limits unknown"),
    _inferred(11, "dep3", "LFO", "DEP3", "W, M 11.4.8", "127 allows full excursion, limits unknown"),
    _inferred(12, "atk", "AMP", "ATK", "W, M 11.4.5", "time, unit unknown"),
    _inferred(13, "hold", "AMP", "HOLD", "W, M 11.4.5", "steps by default, infinite available"),
    _inferred(14, "rel", "AMP", "REL", "W, M 11.4.5", "time, unit unknown"),
    _inferred(15, "vol", "AMP", "VOL (writer-assumed)", "W, M 11.4.5", "0-64 written, 64 = 0 dB assumed", writer="velocity"),
    _inferred(16, "bal", "AMP", "BAL", "W, M 11.4.5", "unknown"),
    _unknown(17, "amp_n_a", "AMP", "N/A (XVOL is scene-only)", "W, M 11.4.5, M C.7"),
    _unknown(18, "fx1_a", "FX1", "Filter A (BASE)", "M B.2, C.7"),
    _unknown(19, "fx1_b", "FX1", "Filter B (WIDTH)", "M B.2, C.7"),
    _unknown(20, "fx1_c", "FX1", "Filter C (Q)", "M B.2, C.7"),
    _unknown(21, "fx1_d", "FX1", "Filter D (DEPTH)", "M B.2, C.7", "negative inverts, limits unknown"),
    _unknown(22, "fx1_e", "FX1", "Filter E (ATK)", "M B.2, C.7", "time, unit unknown"),
    _unknown(23, "fx1_f", "FX1", "Filter F (DEC)", "M B.2, C.7", "time, unit unknown"),
    _unknown(24, "fx2_a", "FX2", "Delay A (TIME)", "M B.12, C.7", "synced, 256th notes (table 1-128)"),
    _unknown(25, "fx2_b", "FX2", "Delay B (FB)", "M B.12, C.7"),
    _unknown(26, "fx2_c", "FX2", "Delay C (VOL)", "M B.12, C.7"),
    _unknown(27, "fx2_d", "FX2", "Delay D (BASE)", "M B.12, C.7"),
    _unknown(28, "fx2_e", "FX2", "Delay E (WDTH)", "M B.12, C.7"),
    _unknown(29, "fx2_f", "FX2", "Delay F (SEND)", "M B.12, C.7"),
    _unknown(30, "static_slot", "Sample", "Static slot? (unconfirmed, stayed FF on Flex)", "F 12, H", writer="none"),
    LockEntry(
        31,
        "sample_lock",
        "Sample",
        "Flex sample lock",
        "known",
        "H, M 8, 12.6",
        "Flex sample slots 1-128, stored as slot - 1",
        writer="sample-lock",
        document_field="sample_lock",
    ),
)


def lock_registry(entries: Iterable[LockEntry] | None = None) -> dict[str, Any]:
    """Return the lock map as JSON data. ``entries`` overrides the built-in table."""

    items = tuple(LOCK_ENTRIES if entries is None else entries)
    if not all(isinstance(item, LockEntry) for item in items):
        raise TypeError("entries must be LockEntry objects")
    if len({item.index for item in items}) != len(items):
        raise ValueError("lock indexes must be unique")
    if len({item.key for item in items}) != len(items):
        raise ValueError("lock keys must be unique")
    ordered = sorted(items, key=lambda item: item.index)
    return {
        "schema": REGISTRY_SCHEMA,
        "source": SOURCE_DOC,
        "record": {
            "base": PLOCK_BASE,
            "stride": PLOCK_STRIDE,
            "steps": PLOCK_STEPS,
            "unlocked": PLOCK_DISABLED,
        },
        "statuses": list(STATUSES),
        "counts": {
            status: sum(1 for item in ordered if item.status == status)
            for status in STATUSES
        },
        "locks": [item.to_dict() for item in ordered],
    }
