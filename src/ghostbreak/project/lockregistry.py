"""Parameter-lock metadata for tooling, from docs/research/parameter-locks.md.

Each entry says which byte of the 32-byte step record a control is believed
to use and how much evidence backs that: ``known`` (seen on hardware),
``inferred`` (writer layout and manual order) or ``unknown``. ``lock_registry``
returns plain JSON data. The evidence columns come from
:mod:`ghostbreak.project.lockspec`; :func:`lock_registry` also accepts any
other iterable of :class:`LockEntry` without changing the shape.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ghostbreak.project.lockspec import (
    DOC_PATH,
    LOCK_INDEX_COUNT,
    LOCK_SPECS,
    LockSpec,
    LockStatus,
    record_facts,
)

REGISTRY_SCHEMA = "ghostbreak.locks/1"
SOURCE_DOC = DOC_PATH
STATUSES = tuple(status.value for status in LockStatus)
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
        if not 0 <= self.index < LOCK_INDEX_COUNT:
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


# Tooling bindings per index: (``Step.locks`` key, writer support, document
# field). The evidence columns come from ``lockspec``. These bindings describe
# what the current writer does and are not part of the research table.
_BINDINGS: dict[int, tuple[str, str, str]] = {
    0: ("ptch", "raw-plock", "locks"),
    1: ("strt", "raw-plock", "locks"),
    2: ("len", "raw-plock", "locks"),
    3: ("rate", "raw-plock", "locks"),
    4: ("rtrg", "raw-plock", "locks"),
    5: ("rtim", "raw-plock", "locks"),
    6: ("spd1", "raw-plock", "locks"),
    7: ("spd2", "raw-plock", "locks"),
    8: ("spd3", "raw-plock", "locks"),
    9: ("dep1", "raw-plock", "locks"),
    10: ("dep2", "raw-plock", "locks"),
    11: ("dep3", "raw-plock", "locks"),
    12: ("atk", "raw-plock", "locks"),
    13: ("hold", "raw-plock", "locks"),
    14: ("rel", "raw-plock", "locks"),
    15: ("vol", "velocity", "locks"),
    16: ("bal", "raw-plock", "locks"),
    17: ("amp_n_a", "raw-plock", "locks"),
    18: ("fx1_a", "raw-plock", "locks"),
    19: ("fx1_b", "raw-plock", "locks"),
    20: ("fx1_c", "raw-plock", "locks"),
    21: ("fx1_d", "raw-plock", "locks"),
    22: ("fx1_e", "raw-plock", "locks"),
    23: ("fx1_f", "raw-plock", "locks"),
    24: ("fx2_a", "raw-plock", "locks"),
    25: ("fx2_b", "raw-plock", "locks"),
    26: ("fx2_c", "raw-plock", "locks"),
    27: ("fx2_d", "raw-plock", "locks"),
    28: ("fx2_e", "raw-plock", "locks"),
    29: ("fx2_f", "raw-plock", "locks"),
    30: ("static_slot", "none", "locks"),
    31: ("sample_lock", "sample-lock", "sample_lock"),
}

# The writer's own 0-64 convention for VOL; the research doc lists the range as
# unknown because no VOL lock has been captured.
_RANGE_OVERRIDES = {15: "0-64 written, 64 = 0 dB assumed"}


def entry_from_spec(spec: LockSpec) -> LockEntry:
    key, writer, document_field = _BINDINGS[spec.index]
    return LockEntry(
        spec.index,
        key,
        spec.page,
        spec.parameter,
        spec.status.value,
        spec.source,
        _RANGE_OVERRIDES.get(spec.index, spec.range),
        writer=writer,
        document_field=document_field,
    )


LOCK_ENTRIES: tuple[LockEntry, ...] = tuple(entry_from_spec(spec) for spec in LOCK_SPECS)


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
        "record": record_facts(),
        "statuses": list(STATUSES),
        "counts": {
            status: sum(1 for item in ordered if item.status == status)
            for status in STATUSES
        },
        "locks": [item.to_dict() for item in ordered],
    }
