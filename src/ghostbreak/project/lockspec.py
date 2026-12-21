"""Evidence-graded map of the 32 parameter-lock bytes (Frontier 4, #101).

This module is a data transcription of the table in
``docs/research/parameter-locks.md``. Each index of a step's 32-byte lock
record carries a :class:`LockStatus`:

* ``KNOWN``: captured on hardware (only index 31, the Flex sample lock).
* ``INFERRED``: follows the writer's page layout and the manual's control
  order. VOL at 15 is a writer assumption, not a capture.
* ``UNKNOWN``: the assignment is open.

The record facts (``+98 + 32 * (step - 1)`` layout, ``0xFF`` for unlocked and
the sample-trig mask at ``+9``) are hardware-known. Nothing here changes what
the writer or preflight do. ``lockregistry`` builds the ``locks.registry`` RPC
payload from these specs, and ``tests/test_lockspec.py`` keeps them in step
with the doc table. When the research doc changes, update both.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

DOC_PATH = "docs/research/parameter-locks.md"

LOCK_INDEX_COUNT = 32
RECORD_BASE = 98
RECORD_STRIDE = 32
RECORD_STEPS = 64
UNLOCKED_BYTE = 0xFF
TRIG_MASK_OFFSET = 9
SAMPLE_LOCK_INDEX = 31
SAMPLE_LOCK_ENCODING = "slot - 1"


class LockStatus(str, Enum):
    """How much evidence backs an index assignment. Values are the JSON names."""

    KNOWN = "known"
    INFERRED = "inferred"
    UNKNOWN = "unknown"

    def __str__(self) -> str:
        return self.value


KNOWN = LockStatus.KNOWN
INFERRED = LockStatus.INFERRED
UNKNOWN = LockStatus.UNKNOWN


@dataclass(frozen=True)
class LockSpec:
    """One row of the doc table. Text fields hold the doc cell without markdown."""

    index: int
    page: str
    parameter: str
    status: LockStatus
    source: str
    range: str

    def __post_init__(self) -> None:
        if not 0 <= self.index < LOCK_INDEX_COUNT:
            raise ValueError("lock index must be within 0-31")
        if not isinstance(self.status, LockStatus):
            raise TypeError("status must be a LockStatus")


LOCK_SPECS: tuple[LockSpec, ...] = (
    LockSpec(0, "Flex SRC", "PTCH", INFERRED, "W, M A.2", "±1 octave, integer steps in semitones"),
    LockSpec(1, "Flex SRC", "STRT", INFERRED, "W, M A.2, §13.2.2", "linear start, range unknown, or SL1–SL64"),
    LockSpec(2, "Flex SRC", "LEN", INFERRED, "W, M A.2", "slices or time, range unknown"),
    LockSpec(3, "Flex SRC", "RATE", INFERRED, "W, M A.2", "negative reverses, zero stops, limits unknown"),
    LockSpec(4, "Flex SRC", "RTRG", INFERRED, "W, M A.2", "retrigs, range unknown"),
    LockSpec(5, "Flex SRC", "RTIM", INFERRED, "W, M A.2", "sequencer steps, range unknown"),
    LockSpec(6, "LFO", "SPD1", INFERRED, "W, M §11.4.7", "tempo-synced, range unknown"),
    LockSpec(7, "LFO", "SPD2", INFERRED, "W, M §11.4.7", "tempo-synced, range unknown"),
    LockSpec(8, "LFO", "SPD3", INFERRED, "W, M §11.4.7", "tempo-synced, range unknown"),
    LockSpec(9, "LFO", "DEP1", INFERRED, "W, M §11.4.8", "127 allows full excursion, limits unknown"),
    LockSpec(10, "LFO", "DEP2", INFERRED, "W, M §11.4.8", "127 allows full excursion, limits unknown"),
    LockSpec(11, "LFO", "DEP3", INFERRED, "W, M §11.4.8", "127 allows full excursion, limits unknown"),
    LockSpec(12, "AMP", "ATK", INFERRED, "W, M §11.4.5", "time, unit unknown"),
    LockSpec(13, "AMP", "HOLD", INFERRED, "W, M §11.4.5", "steps by default, infinite available"),
    LockSpec(14, "AMP", "REL", INFERRED, "W, M §11.4.5", "time, unit unknown"),
    LockSpec(15, "AMP", "VOL (writer-assumed)", INFERRED, "W, M §11.4.5", "unknown"),
    LockSpec(16, "AMP", "BAL", INFERRED, "W, M §11.4.5", "unknown"),
    LockSpec(17, "AMP", "N/A (XVOL is scene-only)", UNKNOWN, "W, M §11.4.5, C.7", "unknown"),
    LockSpec(18, "FX1", "Filter A · BASE", UNKNOWN, "M B.2, C.7", "unknown"),
    LockSpec(19, "FX1", "Filter B · WIDTH", UNKNOWN, "M B.2, C.7", "unknown"),
    LockSpec(20, "FX1", "Filter C · Q", UNKNOWN, "M B.2, C.7", "unknown"),
    LockSpec(21, "FX1", "Filter D · DEPTH", UNKNOWN, "M B.2, C.7", "negative inverts, limits unknown"),
    LockSpec(22, "FX1", "Filter E · ATK", UNKNOWN, "M B.2, C.7", "time, unit unknown"),
    LockSpec(23, "FX1", "Filter F · DEC", UNKNOWN, "M B.2, C.7", "time, unit unknown"),
    LockSpec(24, "FX2", "Delay A · TIME", UNKNOWN, "M B.12, C.7", "synced, 256th notes (table 1–128)"),
    LockSpec(25, "FX2", "Delay B · FB", UNKNOWN, "M B.12, C.7", "unknown"),
    LockSpec(26, "FX2", "Delay C · VOL", UNKNOWN, "M B.12, C.7", "unknown"),
    LockSpec(27, "FX2", "Delay D · BASE", UNKNOWN, "M B.12, C.7", "unknown"),
    LockSpec(28, "FX2", "Delay E · WDTH", UNKNOWN, "M B.12, C.7", "unknown"),
    LockSpec(29, "FX2", "Delay F · SEND", UNKNOWN, "M B.12, C.7", "unknown"),
    LockSpec(30, "Sample", "Static slot? (unconfirmed, stayed 0xFF on Flex)", UNKNOWN, "F §12, H", "unknown"),
    LockSpec(31, "Sample", "Flex sample lock", KNOWN, "H, M §§8, 12.6", "Flex sample slots 001–128"),
)

LOCK_SPECS_BY_INDEX: dict[int, LockSpec] = {spec.index: spec for spec in LOCK_SPECS}


def lock_spec(index: int) -> LockSpec:
    """Return the spec for ``index`` (0-31)."""

    try:
        return LOCK_SPECS_BY_INDEX[index]
    except (KeyError, TypeError):
        raise ValueError("lock index must be within 0-31") from None


def lock_status(index: int) -> LockStatus:
    return lock_spec(index).status


def record_facts() -> dict[str, Any]:
    """Hardware-known layout facts, as JSON data."""

    return {
        "base": RECORD_BASE,
        "stride": RECORD_STRIDE,
        "steps": RECORD_STEPS,
        "unlocked": UNLOCKED_BYTE,
        "trig_mask_offset": TRIG_MASK_OFFSET,
        "sample_lock_index": SAMPLE_LOCK_INDEX,
        "sample_lock_encoding": SAMPLE_LOCK_ENCODING,
    }
