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
    KNOWN,
    LOCK_INDEX_COUNT,
    LOCK_SPECS,
    SAMPLE_LOCK_INDEX,
    LockSpec,
    LockStatus,
    record_facts,
)

REGISTRY_SCHEMA = "ghostbreak.locks/1"
SOURCE_DOC = DOC_PATH
STATUSES = tuple(status.value for status in LockStatus)
WRITER_SUPPORT = ("raw-plock", "velocity", "sample-lock", "none")

# Legacy default lock set: hardware-known Flex sample lock (31) plus the
# writer-assumed AMP VOL (15). Every other index is rejected until opted in.
AMP_VOL_INDEX = 15
DEFAULT_ALLOWED_LOCKS: frozenset[int] = frozenset({AMP_VOL_INDEX, SAMPLE_LOCK_INDEX})

# Preview-only renderer approximations in ghostbreak.audition.render (#107 F4-F).
RENDERER_PREVIEW_LOCKS: tuple[str, ...] = (
    "atk",
    "hold",
    "ptch",
    "rel",
    "rtim",
    "rtrg",
    "vol",
)

AllowedLockToken = int | str | LockStatus
AllowedLocks = AllowedLockToken | Iterable[AllowedLockToken]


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

    @property
    def preview_only(self) -> bool:
        """True for inferred and unknown locks (everything except hardware-known)."""

        return self.status != KNOWN.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "key": self.key,
            "page": self.page,
            "label": self.label,
            "status": self.status,
            "preview_only": self.preview_only,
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
LOCK_ENTRIES_BY_INDEX: dict[int, LockEntry] = {entry.index: entry for entry in LOCK_ENTRIES}
LOCK_ENTRIES_BY_KEY: dict[str, LockEntry] = {entry.key: entry for entry in LOCK_ENTRIES}


def resolve_allowed_locks(allow: AllowedLocks | None = None) -> frozenset[int]:
    """Resolve an ``allow`` policy to a set of permitted lock indices (0-31).

    ``None`` returns :data:`DEFAULT_ALLOWED_LOCKS` (AMP VOL at 15 and Flex
    sample lock at 31), matching the default writer and preflight behaviour.
    Otherwise ``allow`` may be a single token or an iterable of:

    * :class:`LockStatus` or status name (``"known"``, ``"inferred"``,
      ``"unknown"``) — permits every index carrying that evidence status.
    * A registry key from :data:`LOCK_ENTRIES` (for example ``"vol"``,
      ``"sample_lock"``, ``"ptch"``, ``"rel"``).
    * An integer index in ``0..31``.
    """

    if allow is None:
        return DEFAULT_ALLOWED_LOCKS
    if isinstance(allow, (LockStatus, str, int)) and not isinstance(allow, bool):
        tokens: Iterable[Any] = (allow,)
    elif isinstance(allow, bool):
        raise TypeError("allow must be a lock token, status, or iterable of tokens")
    elif isinstance(allow, Iterable):
        tokens = allow
    else:
        raise TypeError("allow must be a lock token, status, or iterable of tokens")

    resolved: set[int] = set()
    for token in tokens:
        if isinstance(token, LockStatus):
            resolved.update(spec.index for spec in LOCK_SPECS if spec.status is token)
        elif isinstance(token, str):
            if token in STATUSES:
                resolved.update(
                    spec.index for spec in LOCK_SPECS if spec.status.value == token
                )
            elif token in LOCK_ENTRIES_BY_KEY:
                resolved.add(LOCK_ENTRIES_BY_KEY[token].index)
            else:
                raise ValueError(f"unknown lock key or status {token!r}")
        elif isinstance(token, int) and not isinstance(token, bool):
            if not 0 <= token < LOCK_INDEX_COUNT:
                raise ValueError(f"lock index {token} must be within 0-31")
            resolved.add(token)
        else:
            raise TypeError(f"invalid lock allowance token {token!r}")
    return frozenset(resolved)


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
        "default_allowed": sorted(DEFAULT_ALLOWED_LOCKS),
        "renderer_preview_locks": list(RENDERER_PREVIEW_LOCKS),
        "counts": {
            status: sum(1 for item in ordered if item.status == status)
            for status in STATUSES
        },
        "locks": [item.to_dict() for item in ordered],
    }
