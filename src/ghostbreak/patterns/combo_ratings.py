"""Star ratings for patterns, kits and pattern+kit combinations (#150).

One append-only NDJSON log, ``<app_data>/ratings/combo.jsonl``. Each line rates
one target from 1 to 5:

* ``pattern`` names a ``pattern_id`` only,
* ``kit`` names a ``kit_id`` only,
* ``combo`` names both.

The three are never mixed: liking a pattern on one kit says nothing here about
the pattern alone. These are absolute scores for browsing and sorting. The
blind A/B votes that train preferences stay in :mod:`ghostbreak.patterns.ratings`.
Deleting a pattern or kit leaves its ratings in the log.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ghostbreak.appdata import resolve_app_data
from ghostbreak.contained import contained
from ghostbreak.kits.stored import StoredKitError, check_kit_id
from ghostbreak.patterns.ratings import LineError, RatingScan, _write_all, utc_timestamp
from ghostbreak.patterns.store import PatternStoreError, check_pattern_id

COMBO_SCHEMA = "ghostbreak.combo-rating/1"
RATINGS_FOLDER = "ratings"
COMBO_FILE = "combo.jsonl"
TARGETS = ("pattern", "kit", "combo")
MIN_RATING = 1
MAX_RATING = 5
MAX_NOTES_LENGTH = 1000

_KEYS = frozenset(
    {"schema", "timestamp", "target", "pattern_id", "kit_id", "rating", "notes"}
)

RatingKey = tuple[str, str | None, str | None]
"""``(target, pattern_id, kit_id)``."""


class ComboRatingError(ValueError):
    """A rating is malformed."""


@dataclass(frozen=True)
class RatingStats:
    """All ratings of one target."""

    count: int
    mean: float
    latest: int
    last_rated: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean,
            "latest": self.latest,
            "last_rated": self.last_rated,
        }


def combo_ratings_path(app_data: str | Path | None = None) -> Path:
    """The log's path. Raises when the log or its folder is a link."""

    return contained(resolve_app_data(app_data), RATINGS_FOLDER, COMBO_FILE)


def make_rating(
    target: str,
    rating: int,
    *,
    pattern_id: str | None = None,
    kit_id: str | None = None,
    notes: str | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Build one validated record."""

    return validate_combo_rating(
        {
            "schema": COMBO_SCHEMA,
            "timestamp": utc_timestamp() if timestamp is None else timestamp,
            "target": target,
            "pattern_id": pattern_id,
            "kit_id": kit_id,
            "rating": rating,
            "notes": notes,
        }
    )


def validate_combo_rating(record: object) -> dict[str, Any]:
    """Return a copy of ``record`` or raise :class:`ComboRatingError`."""

    if not isinstance(record, Mapping) or set(record) != _KEYS:
        raise ComboRatingError(f"rating must be an object with keys {sorted(_KEYS)}")
    if record["schema"] != COMBO_SCHEMA:
        raise ComboRatingError(f"unsupported schema, expected {COMBO_SCHEMA}")
    target = record["target"]
    if target not in TARGETS:
        raise ComboRatingError(f"target must be one of {list(TARGETS)}")
    try:
        for key, check, used in (
            ("pattern_id", check_pattern_id, target != "kit"),
            ("kit_id", check_kit_id, target != "pattern"),
        ):
            if used:
                check(record[key])
            elif record[key] is not None:
                raise ComboRatingError(f"a {target} rating must not name a {key}")
    except (PatternStoreError, StoredKitError) as exc:
        raise ComboRatingError(str(exc)) from None
    rating = record["rating"]
    if isinstance(rating, bool) or not isinstance(rating, int):
        raise ComboRatingError("rating must be an integer")
    if not MIN_RATING <= rating <= MAX_RATING:
        raise ComboRatingError(f"rating must be {MIN_RATING} to {MAX_RATING}")
    notes = record["notes"]
    if notes is not None and (not isinstance(notes, str) or len(notes) > MAX_NOTES_LENGTH):
        raise ComboRatingError(f"notes must be null or at most {MAX_NOTES_LENGTH} characters")
    try:
        aware = datetime.fromisoformat(record["timestamp"]).tzinfo is not None
    except (TypeError, ValueError):
        aware = False
    if not aware:
        raise ComboRatingError("timestamp must be ISO-8601 with a UTC offset")
    return dict(record)


def append_combo_ratings(
    records: Sequence[Mapping[str, Any]], app_data: str | Path | None = None
) -> None:
    """Validate every record, then append them together in one synced write."""

    lines = [
        json.dumps(validate_combo_rating(record), sort_keys=True, separators=(",", ":"))
        for record in records
    ]
    if not lines:
        raise ComboRatingError("give at least one rating")
    target = combo_ratings_path(app_data)
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(target, flags, 0o600)
    try:
        size = os.fstat(fd).st_size
        # Isolate a line torn by an earlier crash instead of extending it.
        torn = size > 0 and os.pread(fd, 1, size - 1) != b"\n"
        payload = ("\n" if torn else "") + "\n".join(lines) + "\n"
        _write_all(fd, payload.encode("ascii"))
        os.fsync(fd)
    finally:
        os.close(fd)


def scan_combo_ratings(app_data: str | Path | None = None) -> RatingScan:
    """Read the log, collecting corrupt lines instead of raising."""

    target = combo_ratings_path(app_data)
    records: list[dict[str, Any]] = []
    errors: list[LineError] = []
    lines = target.read_bytes().split(b"\n") if target.exists() else []
    for line_no, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            records.append(validate_combo_rating(json.loads(raw)))
        except ComboRatingError as exc:
            errors.append(LineError(line_no, str(exc)))
        except ValueError:
            errors.append(LineError(line_no, "invalid JSON"))
    return RatingScan(tuple(records), tuple(errors))


def rating_stats(records: Iterable[Mapping[str, Any]]) -> dict[RatingKey, RatingStats]:
    """Aggregate records by target. The last line of the log is the latest."""

    grouped: dict[RatingKey, list[Mapping[str, Any]]] = {}
    for record in records:
        key = (record["target"], record["pattern_id"], record["kit_id"])
        grouped.setdefault(key, []).append(record)
    return {
        key: RatingStats(
            count=len(group),
            mean=sum(record["rating"] for record in group) / len(group),
            latest=group[-1]["rating"],
            last_rated=group[-1]["timestamp"],
        )
        for key, group in grouped.items()
    }


def ranked(stats: Mapping[RatingKey, RatingStats], target: str) -> list[dict[str, Any]]:
    """Every rated ``target``, best mean first, then most rated."""

    if target not in TARGETS:
        raise ComboRatingError(f"target must be one of {list(TARGETS)}")
    chosen = [(key, value) for key, value in stats.items() if key[0] == target]
    chosen.sort(key=lambda item: (-item[1].mean, -item[1].count, item[0][1] or "", item[0][2] or ""))
    return [
        {"pattern_id": pattern_id, "kit_id": kit_id, **value.to_dict()}
        for (_, pattern_id, kit_id), value in chosen
    ]
