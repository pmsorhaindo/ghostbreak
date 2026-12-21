"""Private pattern A/B ratings and Bradley–Terry preference fitting (#104 F1-C).

The pattern counterpart of ``audition/ratings.py`` (kit votes, #80) and
``kits/preferences.py`` (kit fit, #84). Three layers:

1. **Schema.** :func:`validate_pattern_rating` checks one versioned record
   (``"schema": "ghostbreak.pattern-rating/1"``, ``"space": "pattern"``). A
   record names two patterns by their canonical PatternDocument hash and
   carries a snapshot of each (without ``meta``), the play order, a vote
   (``"1"``/``"2"`` for the first/second played, ``"t"`` tie, ``"x"`` skip),
   optional tags and a note. Snapshots are re-hashed on load, so a record
   cannot name a pattern it does not contain.
2. **Store.** :func:`append_pattern_rating` appends one NDJSON line to
   ``data/private/ratings/pattern-ab.jsonl``; :func:`scan_pattern_ratings` and
   :func:`read_pattern_ratings` read it back with line-numbered errors. The
   file is separate from the kit log and the two refuse each other's records.
3. **Learning.** :class:`AuditionPair` is one rated pair. It becomes a
   :class:`~ghostbreak.learning.bt.Observation` through
   :func:`~ghostbreak.patterns.features.standardised_pattern_difference`, and
   :func:`fit_pattern_preferences` fits a :class:`PatternPreferences` model
   over :data:`~ghostbreak.patterns.features.PATTERN_FEATURE_SPACE`.

Ratings stay under ``data/private/`` (gitignored); see #36 before ever
committing or publishing them. Nothing here renders audio, touches the CLI or
the RPC server (those are F1-D, F1-F and F1-H).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

from ghostbreak.audition.ratings import RATINGS_FILE, RATINGS_ROOT, VOTES, is_path_like
from ghostbreak.learning import bt
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.patterns.features import (
    PATTERN_CALIBRATION_VERSION,
    PATTERN_FEATURE_SCHEMA_VERSION,
    PATTERN_FEATURE_SPACE,
    SPACE_NAME,
    pattern_feature_vector,
    pattern_scales,
    standardised_pattern_difference,
)

PATTERN_RATINGS_FILE = RATINGS_ROOT / "pattern-ab.jsonl"

RATING_SCHEMA = "ghostbreak.pattern-rating/1"
# Bump when the record layout changes in a way old readers cannot take.
RATING_LOG_VERSION = 1
PRIOR_VERSION = 1

TAGS = frozenset(
    {
        "too-busy",
        "too-sparse",
        "stiff",
        "sloppy",
        "incoherent",
        "weak-groove",
        "great",
    }
)
MAX_NOTES_LENGTH = 1000

DEGENERATE_FEATURES_WARNING = (
    "every rated pattern pair has identical features, so the votes carry no "
    "pattern information and the weights stay at the prior"
)

_REQUIRED = (
    "schema",
    "space",
    "session_id",
    "timestamp",
    "pattern_a_id",
    "pattern_b_id",
    "pattern_a",
    "pattern_b",
    "play_order",
    "vote",
    "tags",
    "feature_schema_version",
    "calibration_version",
)
_OPTIONAL = ("notes",)


class PatternRatingError(ValueError):
    """A pattern rating record is malformed or belongs to another space."""


class PatternRatingLogError(PatternRatingError):
    """A line of the pattern ratings log is corrupt (message names the line)."""


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def utc_timestamp() -> str:
    """Return the current UTC time as an ISO-8601 string with offset."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def snapshot_of(doc: PatternDocument) -> dict[str, Any]:
    """Return the stored snapshot of ``doc``: its document dict without ``meta``.

    ``meta`` holds free-form names and notes and never changes identity, so it
    is not copied into the private log.
    """

    if not isinstance(doc, PatternDocument):
        raise PatternRatingError("pattern must be a PatternDocument")
    data = doc.to_dict()
    data["meta"] = {}
    return data


def validate_pattern_rating(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a normalised pattern rating dict or raise :class:`PatternRatingError`.

    Rejects a missing or unknown key, a ``space`` other than ``"pattern"``
    (kit records have no ``space`` and are refused), a bad vote, tag or
    timestamp, a play order that is not the two named patterns, snapshots that
    do not hash to their ids, non-finite numbers and path-like strings.
    """

    if not isinstance(record, Mapping):
        raise PatternRatingError("rating must be a mapping")
    _reject_non_finite(record)
    space = record.get("space")
    if space != SPACE_NAME:
        raise PatternRatingError(
            f"rating is for space {space!r}, expected {SPACE_NAME!r}"
        )
    missing = [key for key in _REQUIRED if key not in record]
    if missing:
        raise PatternRatingError(f"rating missing {missing}")
    unknown = sorted(set(record) - set(_REQUIRED) - set(_OPTIONAL))
    if unknown:
        raise PatternRatingError(f"rating has unknown keys: {unknown}")
    if record["schema"] != RATING_SCHEMA:
        raise PatternRatingError(
            f"unsupported schema {record['schema']!r}, expected {RATING_SCHEMA}"
        )

    out: dict[str, Any] = {"schema": RATING_SCHEMA, "space": SPACE_NAME}
    out["session_id"] = _token(record["session_id"], "session_id")
    out["timestamp"] = _timestamp(record["timestamp"])
    out["pattern_a_id"] = _digest(record["pattern_a_id"], "pattern_a_id")
    out["pattern_b_id"] = _digest(record["pattern_b_id"], "pattern_b_id")
    if out["pattern_a_id"] == out["pattern_b_id"]:
        raise PatternRatingError("pattern_a_id and pattern_b_id must differ")
    out["pattern_a"] = _snapshot(record["pattern_a"], out["pattern_a_id"], "pattern_a")
    out["pattern_b"] = _snapshot(record["pattern_b"], out["pattern_b_id"], "pattern_b")

    play_order = record["play_order"]
    if not isinstance(play_order, Sequence) or isinstance(play_order, (str, bytes)):
        raise PatternRatingError("play_order must be a sequence of two pattern ids")
    if len(play_order) != 2:
        raise PatternRatingError("play_order must list exactly two pattern ids")
    order = [
        _digest(play_order[0], "play_order[0]"),
        _digest(play_order[1], "play_order[1]"),
    ]
    if set(order) != {out["pattern_a_id"], out["pattern_b_id"]}:
        raise PatternRatingError(
            "play_order must be pattern_a_id and pattern_b_id in some order"
        )
    out["play_order"] = order

    vote = record["vote"]
    if not isinstance(vote, str) or vote not in VOTES:
        raise PatternRatingError(f"vote must be one of {sorted(VOTES)}")
    out["vote"] = vote
    out["tags"] = _tags(record["tags"])
    out["notes"] = _notes(record.get("notes"))
    out["feature_schema_version"] = _nonneg_int(
        record["feature_schema_version"], "feature_schema_version"
    )
    out["calibration_version"] = _nonneg_int(
        record["calibration_version"], "calibration_version"
    )

    _reject_path_like(
        {key: value for key, value in out.items() if key not in _FREE_TEXT_KEYS},
    )
    return out


def vote_outcome(record: Mapping[str, Any]) -> int:
    """Map a validated record to +1 (A preferred), -1 (B preferred) or 0 (tie).

    Skips (``"x"``) have no outcome and raise :class:`PatternRatingError`.
    """

    vote = record["vote"]
    if vote == "t":
        return 0
    if vote not in {"1", "2"}:
        raise PatternRatingError(f"vote {vote!r} has no outcome")
    order = record["play_order"]
    winner = order[0] if vote == "1" else order[1]
    return 1 if winner == record["pattern_a_id"] else -1


# Snapshots carry the ``ghostbreak.pattern/1`` schema URI, which looks like a
# path; they are checked separately in ``_snapshot``. Notes are the user's own
# prose and may hold "4/4" or similar.
_FREE_TEXT_KEYS = frozenset({"pattern_a", "pattern_b", "notes", "schema"})


# ---------------------------------------------------------------------------
# Append-only store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LineError:
    """One corrupt line of a pattern ratings log."""

    line_no: int
    message: str

    def __str__(self) -> str:
        return f"line {self.line_no}: {self.message}"


@dataclass(frozen=True)
class RatingScan:
    """Valid records of a log plus the lines that could not be read."""

    records: tuple[dict[str, Any], ...]
    errors: tuple[LineError, ...] = ()


def append_pattern_rating(
    record: Mapping[str, Any] | AuditionPair,
    *,
    path: Path | str | None = None,
) -> Path:
    """Validate and append one NDJSON record; return the file written.

    The line is written with a single ``O_APPEND`` write and synced, so
    earlier lines are never rewritten. If a crash left the file without a
    final newline, a newline is written first so the torn line stays isolated
    (and is reported by :func:`scan_pattern_ratings`) instead of swallowing
    the new record.
    """

    target = _log_path(path)
    raw = record.to_record() if isinstance(record, AuditionPair) else record
    payload = validate_pattern_rating(raw)
    if target.is_symlink():
        raise PatternRatingError("refusing to write ratings through a symlink")
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(target, flags, 0o600)
    try:
        size = os.fstat(fd).st_size
        prefix = b""
        if size > 0 and os.pread(fd, 1, size - 1) != b"\n":
            prefix = b"\n"
        _write_all(fd, prefix + line.encode("ascii") + b"\n")
        os.fsync(fd)
    finally:
        os.close(fd)
    return target


def scan_pattern_ratings(path: Path | str | None = None) -> RatingScan:
    """Read every line of the log, collecting corrupt lines instead of raising.

    A missing file is an empty log. Blank lines are ignored.
    """

    target = _log_path(path)
    if not target.exists():
        return RatingScan(())
    records: list[dict[str, Any]] = []
    errors: list[LineError] = []
    for line_no, raw in enumerate(target.read_bytes().split(b"\n"), 1):
        if not raw.strip():
            continue
        try:
            text = raw.decode("utf-8")
            data = json.loads(text, parse_constant=_reject_constant)
        except UnicodeDecodeError:
            errors.append(LineError(line_no, "not valid UTF-8"))
            continue
        except (json.JSONDecodeError, PatternRatingError) as exc:
            errors.append(LineError(line_no, f"invalid JSON: {exc}"))
            continue
        try:
            records.append(validate_pattern_rating(data))
        except PatternRatingError as exc:
            errors.append(LineError(line_no, str(exc)))
    return RatingScan(tuple(records), tuple(errors))


def read_pattern_ratings(
    path: Path | str | None = None,
    *,
    skip_corrupt: bool = False,
) -> list[dict[str, Any]]:
    """Return the validated records of the log.

    By default the first corrupt line raises :class:`PatternRatingLogError`
    naming the file and line. With ``skip_corrupt`` corrupt lines are dropped;
    use :func:`scan_pattern_ratings` to see which.
    """

    target = _log_path(path)
    scan = scan_pattern_ratings(target)
    if scan.errors and not skip_corrupt:
        first = scan.errors[0]
        extra = f" (+{len(scan.errors) - 1} more)" if len(scan.errors) > 1 else ""
        raise PatternRatingLogError(f"{target}: {first}{extra}")
    return list(scan.records)


@dataclass(frozen=True)
class PatternRatingStore:
    """A pattern ratings log at ``path`` (default :data:`PATTERN_RATINGS_FILE`)."""

    path: Path = PATTERN_RATINGS_FILE

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))

    def append(self, record: Mapping[str, Any] | AuditionPair) -> Path:
        return append_pattern_rating(record, path=self.path)

    def scan(self) -> RatingScan:
        return scan_pattern_ratings(self.path)

    def load(self, *, skip_corrupt: bool = False) -> list[dict[str, Any]]:
        return read_pattern_ratings(self.path, skip_corrupt=skip_corrupt)

    def pairs(self, *, skip_corrupt: bool = False) -> list[AuditionPair]:
        return [AuditionPair.from_record(r) for r in self.load(skip_corrupt=skip_corrupt)]


# ---------------------------------------------------------------------------
# AuditionPair and Bradley–Terry observations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditionPair:
    """One blind A/B audition of two patterns and the listener's vote.

    ``vote`` is relative to the play order, as for kits: ``"1"`` the pattern
    played first won, ``"2"`` the one played second, ``"t"`` a tie, ``"x"`` a
    skip. ``play_order`` defaults to ``(pattern_a.id, pattern_b.id)``.
    """

    pattern_a: PatternDocument
    pattern_b: PatternDocument
    vote: str = "x"
    play_order: tuple[str, str] | None = None
    session_id: str = "session"
    timestamp: str = field(default_factory=utc_timestamp)
    tags: tuple[str, ...] = ()
    notes: str | None = None

    def __post_init__(self) -> None:
        for name in ("pattern_a", "pattern_b"):
            if not isinstance(getattr(self, name), PatternDocument):
                raise PatternRatingError(f"{name} must be a PatternDocument")
        order = (
            (self.pattern_a.id, self.pattern_b.id)
            if self.play_order is None
            else tuple(self.play_order)
        )
        object.__setattr__(self, "play_order", order)
        object.__setattr__(self, "tags", tuple(self.tags))
        # Run the full schema so an invalid pair cannot be constructed.
        validate_pattern_rating(self.to_record())

    @property
    def outcome(self) -> int:
        """+1 if A preferred, -1 if B preferred, 0 for a tie."""

        return vote_outcome(self.to_record())

    @property
    def is_skip(self) -> bool:
        return self.vote == "x"

    def to_record(self) -> dict[str, Any]:
        """Return the (unvalidated-until-appended) storage record."""

        return {
            "schema": RATING_SCHEMA,
            "space": SPACE_NAME,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "pattern_a_id": self.pattern_a.id,
            "pattern_b_id": self.pattern_b.id,
            "pattern_a": snapshot_of(self.pattern_a),
            "pattern_b": snapshot_of(self.pattern_b),
            "play_order": list(self.play_order or ()),
            "vote": self.vote,
            "tags": list(self.tags),
            "notes": self.notes,
            "feature_schema_version": PATTERN_FEATURE_SCHEMA_VERSION,
            "calibration_version": PATTERN_CALIBRATION_VERSION,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> AuditionPair:
        """Rebuild a pair from a stored record (validated first)."""

        valid = validate_pattern_rating(record)
        return cls(
            pattern_a=PatternDocument.from_dict(valid["pattern_a"]),
            pattern_b=PatternDocument.from_dict(valid["pattern_b"]),
            vote=valid["vote"],
            play_order=tuple(valid["play_order"]),
            session_id=valid["session_id"],
            timestamp=valid["timestamp"],
            tags=tuple(valid["tags"]),
            notes=valid["notes"],
        )

    def to_observation(self, scales: np.ndarray | None = None) -> bt.Observation | None:
        """Return the Bradley–Terry observation, or ``None`` for a skip."""

        if self.is_skip:
            return None
        delta = standardised_pattern_difference(
            self.pattern_a, self.pattern_b, scales
        )
        return bt.Observation(
            delta=delta,
            vote=self.vote,
            outcome=self.outcome,
            item_a_id=self.pattern_a.id,
            item_b_id=self.pattern_b.id,
        )


def observations_from_pairs(
    pairs: Iterable[AuditionPair],
    scales: np.ndarray | None = None,
) -> tuple[list[bt.Observation], int]:
    """Return ``(observations, skipped_count)``; skips are counted, not fitted."""

    scale = pattern_scales() if scales is None else scales
    observations: list[bt.Observation] = []
    skipped = 0
    for pair in pairs:
        observation = pair.to_observation(scale)
        if observation is None:
            skipped += 1
        else:
            observations.append(observation)
    return observations, skipped


def observations_from_records(
    records: Iterable[Mapping[str, Any]],
    scales: np.ndarray | None = None,
) -> tuple[list[bt.Observation], int]:
    """Validate stored records and build observations (see :func:`observations_from_pairs`)."""

    return observations_from_pairs(
        (AuditionPair.from_record(record) for record in records), scales
    )


@dataclass(frozen=True)
class PatternPreferences(bt.FitResult):
    """Pattern-space fit output (also the on-disk weights payload)."""

    space: str = SPACE_NAME

    def to_json(  # type: ignore[override]
        self, space: bt.FeatureSpace | None = None
    ) -> dict[str, Any]:
        """Return the private weights document (no paths, no audio)."""

        return super().to_json(PATTERN_FEATURE_SPACE if space is None else space)

    def score(self, delta: Sequence[float]) -> float:
        """Return ``wᵀ z`` for a standardised feature difference ``z``."""

        w = PATTERN_FEATURE_SPACE.prior_vector(self.weights)
        z = np.asarray(delta, dtype=np.float64).reshape(-1)
        if z.shape != w.shape:
            raise ValueError(
                f"difference length {z.shape[0]} != feature dimension {w.shape[0]}"
            )
        return float(np.dot(w, z))

    def utility(
        self, pattern: PatternDocument, scales: np.ndarray | None = None
    ) -> float:
        """Return ``wᵀ φ(pattern) / scale``, the pattern's Bradley–Terry utility.

        Only differences matter: ``utility(a) − utility(b)`` equals
        ``score(standardised_pattern_difference(a, b))``.
        """

        scale = pattern_scales() if scales is None else np.asarray(scales, dtype=np.float64)
        w = PATTERN_FEATURE_SPACE.prior_vector(self.weights)
        return float(np.dot(w, pattern_feature_vector(pattern) / scale))

    def probability_a_preferred(
        self,
        pattern_a: PatternDocument,
        pattern_b: PatternDocument,
        scales: np.ndarray | None = None,
    ) -> float:
        """Return ``P(A ≻ B) = σ(wᵀ z)`` under the fitted model."""

        delta = standardised_pattern_difference(pattern_a, pattern_b, scales)
        return float(expit(self.score(delta)))


def fit_pattern_preferences(
    ratings: Iterable[AuditionPair | Mapping[str, Any]] | PatternRatingStore | Path | str,
    prior: Mapping[str, float] | Sequence[float] | None = None,
    *,
    scales: np.ndarray | None = None,
    lambda_grid: Sequence[float] = bt.LAMBDA_GRID,
    n_folds: int = bt.CV_FOLDS,
) -> PatternPreferences:
    """Fit regularised Bradley–Terry weights over the pattern feature space.

    ``ratings`` is a log path, a :class:`PatternRatingStore`, or an iterable of
    :class:`AuditionPair` and stored records. Skips are counted in
    ``rejected_count``. No ratings return exactly the prior. Features are
    always recomputed from the stored snapshots with the current extractor, so
    records made under another feature or calibration version are still
    fitted; the stored version fields are provenance only.
    """

    pairs = _coerce_pairs(ratings)
    space = PATTERN_FEATURE_SPACE
    observations, skipped = observations_from_pairs(pairs, scales)

    fitted = bt.fit(
        observations, space, prior, lambda_grid=lambda_grid, n_folds=n_folds
    )
    warnings: list[str] = []
    if fitted.degenerate:
        warnings.append(DEGENERATE_FEATURES_WARNING)
    return PatternPreferences(
        weights=fitted.weights,
        sample_count=fitted.sample_count,
        held_out_accuracy=fitted.held_out_accuracy,
        consistency=_rater_consistency(pairs),
        rejected_count=skipped,
        lambda_=fitted.lambda_,
        log_version=RATING_LOG_VERSION,
        calibration_version=PATTERN_CALIBRATION_VERSION,
        prior_version=PRIOR_VERSION,
        feature_schema_version=PATTERN_FEATURE_SCHEMA_VERSION,
        warnings=tuple(warnings),
    )


def _coerce_pairs(
    ratings: Iterable[AuditionPair | Mapping[str, Any]] | PatternRatingStore | Path | str,
) -> list[AuditionPair]:
    if isinstance(ratings, PatternRatingStore):
        return ratings.pairs()
    if isinstance(ratings, (str, Path)):
        return [AuditionPair.from_record(r) for r in read_pattern_ratings(ratings)]
    return [
        item if isinstance(item, AuditionPair) else AuditionPair.from_record(item)
        for item in ratings
    ]


def _rater_consistency(pairs: Sequence[AuditionPair]) -> float | None:
    """Agreeing repeats ÷ repeats over pairs that appear more than once."""

    by_pair: dict[frozenset[str], list[str]] = {}
    for pair in pairs:
        key = frozenset((pair.pattern_a.id, pair.pattern_b.id))
        if pair.vote in {"t", "x"}:
            outcome = pair.vote
        else:
            assert pair.play_order is not None
            winner = pair.play_order[0] if pair.vote == "1" else pair.play_order[1]
            outcome = f"win:{winner}"
        by_pair.setdefault(key, []).append(outcome)
    repeats = agreeing = 0
    for outcomes in by_pair.values():
        for later in outcomes[1:]:
            repeats += 1
            agreeing += later == outcomes[0]
    return agreeing / repeats if repeats else None


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _log_path(path: Path | str | None) -> Path:
    target = PATTERN_RATINGS_FILE if path is None else Path(path)
    if target.resolve() == RATINGS_FILE.resolve():
        raise PatternRatingError(
            f"{target} is the kit ratings log; pattern ratings use their own file"
        )
    return target


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _reject_constant(name: str) -> Any:
    raise PatternRatingError(f"{name} is not valid JSON")


def _reject_non_finite(value: object) -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PatternRatingError("rating must not contain NaN or infinity")
    elif isinstance(value, Mapping):
        for item in value.values():
            _reject_non_finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_non_finite(item)


def _reject_path_like(value: object, *, where: str = "rating") -> None:
    if isinstance(value, str):
        if is_path_like(value):
            raise PatternRatingError(f"path-like string rejected in {where}: {value!r}")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _reject_path_like(key, where=f"{where}.key")
            _reject_path_like(item, where=f"{where}.{key}")
    elif isinstance(value, Sequence):
        for index, item in enumerate(value):
            _reject_path_like(item, where=f"{where}[{index}]")


def _token(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise PatternRatingError(f"{name} must be a non-empty string")
    return value


def _timestamp(value: object) -> str:
    text = _token(value, "timestamp")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise PatternRatingError(f"timestamp must be ISO-8601: {text!r}") from None
    if parsed.tzinfo is None:
        raise PatternRatingError("timestamp must include a UTC offset")
    return text


def _digest(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise PatternRatingError(f"{name} must be a 64-digit lowercase hex digest")
    return value


def _nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PatternRatingError(f"{name} must be an integer")
    if value < 0:
        raise PatternRatingError(f"{name} must be non-negative")
    return value


def _tags(value: object) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise PatternRatingError("tags must be a sequence of strings")
    tags: list[str] = []
    for tag in value:
        if not isinstance(tag, str):
            raise PatternRatingError("tags must be strings")
        if tag not in TAGS:
            raise PatternRatingError(f"unknown tag: {tag!r}")
        if tag not in tags:
            tags.append(tag)
    return tags


def _notes(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise PatternRatingError("notes must be a string or null")
    if len(value) > MAX_NOTES_LENGTH:
        raise PatternRatingError(f"notes must be at most {MAX_NOTES_LENGTH} characters")
    return value


def _snapshot(value: object, expected_id: str, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PatternRatingError(f"{name} must be a PatternDocument object")
    try:
        doc = PatternDocument.from_dict(value)
    except (TypeError, ValueError) as exc:
        raise PatternRatingError(f"{name} is not a valid PatternDocument: {exc}") from exc
    if doc.id != expected_id:
        raise PatternRatingError(f"{name} does not hash to {name}_id")
    data = snapshot_of(doc)
    # The schema URI contains "/", so it is exempt; everything else is checked.
    _reject_path_like(
        {key: item for key, item in data.items() if key != "schema"}, where=name
    )
    return data


__all__ = [
    "PATTERN_RATINGS_FILE",
    "RATING_LOG_VERSION",
    "RATING_SCHEMA",
    "TAGS",
    "AuditionPair",
    "LineError",
    "PatternPreferences",
    "PatternRatingError",
    "PatternRatingLogError",
    "PatternRatingStore",
    "RatingScan",
    "append_pattern_rating",
    "fit_pattern_preferences",
    "observations_from_pairs",
    "observations_from_records",
    "read_pattern_ratings",
    "scan_pattern_ratings",
    "snapshot_of",
    "validate_pattern_rating",
    "vote_outcome",
]
