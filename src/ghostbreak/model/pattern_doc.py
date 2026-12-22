"""PatternDocument v1, the shared pattern contract (``ghostbreak.pattern/1``).

One JSON document describes a pattern for the writer, renderer, learner and
Electron app. Tracks and steps are zero-based and one-based as in the rest
of the project: tracks from 0, steps from 1, Flex slots from 1, slices
from 1.

``id`` is the SHA-256 hex digest of the canonical JSON of the document
without ``id`` and ``meta``. Canonical JSON uses sorted keys, compact
separators, ASCII escapes and no NaN or infinity. Floats with an integral
value are written as integers so other languages produce the same bytes.
``meta`` is free-form annotation (names, timestamps, notes) and never
changes the identity.

``from_break``/``to_break`` convert to and from ``generator.patterns.Break``
without loss. Micro-timing is not part of a Break, so it travels as
per-step ``micro_ticks`` and comes back out through ``offsets()``, in the
``{(track, step): ticks}`` form the bank writer takes.

A step may carry ``trig_condition``, one Octatrack TRIG CONDITION token (MKII
manual OS 1.40C §12.13; see :data:`TRIG_CONDITION_PATTERN`). It is left out of
the JSON when unset, so documents written before it existed keep their id. The
document is where conditions live for now: the bytes that store them in a bank
file are unverified (#110), so no writer emits them.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from pathlib import Path
from typing import Any

from ghostbreak.generator.patterns import Break
from ghostbreak.project.breakbeat import Hit

SCHEMA_ID = "ghostbreak.pattern/1"
JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"
JSON_SCHEMA_URI = "https://github.com/pmsorhaindo/ghostbreak/schemas/pattern-document.v1.json"
DEFAULT_SCHEMA_PATH = (
    Path(__file__).resolve().parents[3] / "schemas" / "pattern-document.v1.json"
)

MAX_TRACK = 7
MAX_VELOCITY = 127
MAX_MICRO_TICKS = 23
MAX_TRIG_COUNT = 8
MAX_FLEX_SLOT = 128
MAX_SLICE = 64
MAX_LOCK_VALUE = 127
BREAK_STEPS = 64
MAX_STEPS = 64

FILL = "FILL"
NOT_FILL = "!FILL"
# FILL, PRE, NEI and 1ST with their "!" negations, a percentage, or A:B (the
# pattern's A-th play out of every B). The manual names these forms but does
# not list the percentages the unit offers, so 1% to 99% are all accepted.
TRIG_CONDITION_PATTERN = r"^(?:!?(?:FILL|PRE|NEI|1ST)|[1-9][0-9]?%|[1-8]:[2-8])$"
_TRIG_CONDITION = re.compile(TRIG_CONDITION_PATTERN)

GROOVE_SOURCES = ("none", "generated", "explicit")

_TRACK_NAMES = {0: "kick", 1: "snare", 2: "hat", 3: "perc"}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _int_in(name: str, value: object, low: int, high: int) -> int:
    if not _is_int(value):
        raise TypeError(f"{name} must be an integer")
    if not low <= value <= high:  # type: ignore[operator]
        raise ValueError(f"{name} must be {low} to {high}")
    return value  # type: ignore[return-value]


def _optional_int_in(name: str, value: object, low: int, high: int) -> int | None:
    return None if value is None else _int_in(name, value, low, high)


def check_trig_condition(value: object) -> str | None:
    """Return ``value`` when it is a TRIG CONDITION token or ``None``, else raise."""

    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("trig_condition must be a string or null")
    # fullmatch, because "$" alone would let a trailing newline through.
    valid = _TRIG_CONDITION.fullmatch(value) is not None
    if valid and ":" in value:
        first, _, every = value.partition(":")
        valid = int(first) <= int(every)
    if not valid:
        raise ValueError(
            f"unknown trig_condition {value!r}; expected FILL, !FILL, PRE, !PRE, NEI, "
            "!NEI, 1ST, !1ST, a percentage such as 50% or A:B such as 1:2"
        )
    return value


def _optional_str(name: str, value: object) -> str | None:
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{name} must be a string or null")
    return value


def _require_keys(name: str, data: object, required: set[str], optional: set[str]) -> None:
    if not isinstance(data, Mapping):
        raise TypeError(f"{name} must be an object")
    missing = required - set(data)
    if missing:
        raise ValueError(f"{name} is missing {sorted(missing)}")
    unknown = set(data) - required - optional
    if unknown:
        raise ValueError(f"{name} has unknown keys {sorted(unknown)}")


def _check_json_value(name: str, value: object) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{name} keys must be strings")
            _check_json_value(name, item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_json_value(name, item)
    elif isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{name} must not contain NaN or infinity")
    elif value is not None and not isinstance(value, (str, int)):
        raise TypeError(f"{name} must be JSON-serialisable")


def _json_object(name: str, value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    _check_json_value(name, value)
    return copy.deepcopy(dict(value))


@dataclass(frozen=True)
class Step:
    """One trig. ``seq`` is its position in the source hit sequence."""

    step: int
    velocity: int
    seq: int
    micro_ticks: int = 0
    trig_count: int = 1
    sample_lock: int | None = None
    slice: int | None = None
    locks: Mapping[str, int] = field(default_factory=dict)
    trig_condition: str | None = None

    def __post_init__(self) -> None:
        _int_in("step", self.step, 1, MAX_STEPS)
        _int_in("velocity", self.velocity, 0, MAX_VELOCITY)
        _int_in("seq", self.seq, 0, 2**31 - 1)
        _int_in("micro_ticks", self.micro_ticks, -MAX_MICRO_TICKS, MAX_MICRO_TICKS)
        _int_in("trig_count", self.trig_count, 1, MAX_TRIG_COUNT)
        _optional_int_in("sample_lock", self.sample_lock, 1, MAX_FLEX_SLOT)
        _optional_int_in("slice", self.slice, 1, MAX_SLICE)
        if not isinstance(self.locks, Mapping):
            raise TypeError("locks must be an object")
        locks = {}
        for key, value in self.locks.items():
            if not isinstance(key, str):
                raise TypeError("lock names must be strings")
            if not key:
                raise ValueError("lock names must not be empty")
            locks[key] = _int_in(f"lock {key}", value, 0, MAX_LOCK_VALUE)
        object.__setattr__(self, "locks", MappingProxyType(locks))
        check_trig_condition(self.trig_condition)

    def plays(self, *, fill: bool = False) -> bool:
        """Whether the trig sounds with FILL mode on (``fill``) or off.

        Only FILL and !FILL are decided here. Every other condition depends on
        playback history or chance and counts as playing.
        """

        if self.trig_condition == FILL:
            return fill
        if self.trig_condition == NOT_FILL:
            return not fill
        return True

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "step": self.step,
            "velocity": self.velocity,
            "seq": self.seq,
            "micro_ticks": self.micro_ticks,
            "trig_count": self.trig_count,
            "sample_lock": self.sample_lock,
            "slice": self.slice,
            "locks": dict(self.locks),
        }
        # Left out when unset so documents written before trig_condition
        # existed keep their content hash.
        if self.trig_condition is not None:
            data["trig_condition"] = self.trig_condition
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Step:
        _require_keys(
            "step",
            data,
            {"step", "velocity", "seq"},
            {"micro_ticks", "trig_count", "sample_lock", "slice", "locks", "trig_condition"},
        )
        return cls(
            step=data["step"],
            velocity=data["velocity"],
            seq=data["seq"],
            micro_ticks=data.get("micro_ticks", 0),
            trig_count=data.get("trig_count", 1),
            sample_lock=data.get("sample_lock"),
            slice=data.get("slice"),
            locks=data.get("locks", {}),
            trig_condition=data.get("trig_condition"),
        )


@dataclass(frozen=True)
class Track:
    """One audio track and its trigs, in the order they were written."""

    index: int
    steps: tuple[Step, ...]
    name: str | None = None

    def __post_init__(self) -> None:
        _int_in("track index", self.index, 0, MAX_TRACK)
        _optional_str("track name", self.name)
        if isinstance(self.steps, (str, bytes)) or not isinstance(self.steps, Sequence):
            raise TypeError("steps must be a sequence")
        steps = tuple(self.steps)
        if not all(isinstance(step, Step) for step in steps):
            raise TypeError("steps must contain Step objects")
        object.__setattr__(self, "steps", steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "steps": [step.to_dict() for step in self.steps],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Track:
        _require_keys("track", data, {"index", "steps"}, {"name"})
        steps = data["steps"]
        if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
            raise TypeError("steps must be an array")
        return cls(
            index=data["index"],
            name=data.get("name"),
            steps=tuple(Step.from_dict(step) for step in steps),
        )


@dataclass(frozen=True)
class Groove:
    """Where the micro-timing came from. The offsets themselves are in steps."""

    source: str = "none"
    seed: int | None = None
    intensity: float | None = None
    pattern_index: int | None = None
    template_id: str | None = None

    def __post_init__(self) -> None:
        if self.source not in GROOVE_SOURCES:
            raise ValueError(f"groove source must be one of {GROOVE_SOURCES}")
        if self.seed is not None and not _is_int(self.seed):
            raise TypeError("groove seed must be an integer or null")
        if self.intensity is not None:
            if isinstance(self.intensity, bool) or not isinstance(
                self.intensity, (int, float)
            ):
                raise TypeError("groove intensity must be a number or null")
            if not 0 <= self.intensity <= 1:
                raise ValueError("groove intensity must be 0 to 1")
            if isinstance(self.intensity, float) and self.intensity.is_integer():
                object.__setattr__(self, "intensity", int(self.intensity))
        if self.pattern_index is not None:
            _int_in("groove pattern_index", self.pattern_index, 0, 2**31 - 1)
        if self.template_id is not None:
            if not isinstance(self.template_id, str):
                raise TypeError("groove template_id must be a string or null")
            if not self.template_id:
                raise ValueError("groove template_id must not be empty")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "source": self.source,
            "seed": self.seed,
            "intensity": self.intensity,
            "pattern_index": self.pattern_index,
        }
        # Left out when unset so documents written before template_id existed
        # keep their content hash.
        if self.template_id is not None:
            data["template_id"] = self.template_id
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Groove:
        _require_keys(
            "groove",
            data,
            set(),
            {"source", "seed", "intensity", "pattern_index", "template_id"},
        )
        return cls(
            source=data.get("source", "none"),
            seed=data.get("seed"),
            intensity=data.get("intensity"),
            pattern_index=data.get("pattern_index"),
            template_id=data.get("template_id"),
        )


@dataclass(frozen=True)
class Provenance:
    """How the pattern came to be. Part of the identity."""

    generator: str | None = None
    seed: int | None = None
    parent_id: str | None = None

    def __post_init__(self) -> None:
        _optional_str("provenance generator", self.generator)
        if self.seed is not None and not _is_int(self.seed):
            raise TypeError("provenance seed must be an integer or null")
        _optional_str("provenance parent_id", self.parent_id)
        if self.parent_id is not None and not _is_digest(self.parent_id):
            raise ValueError("parent_id must be a 64-digit lowercase hex digest")

    def to_dict(self) -> dict[str, Any]:
        return {"generator": self.generator, "seed": self.seed, "parent_id": self.parent_id}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Provenance:
        _require_keys("provenance", data, set(), {"generator", "seed", "parent_id"})
        return cls(
            generator=data.get("generator"),
            seed=data.get("seed"),
            parent_id=data.get("parent_id"),
        )


def _is_digest(value: str) -> bool:
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class PatternDocument:
    """The shared pattern. ``id`` is derived, never stored on the object."""

    style: str
    bpm_hint: int
    tracks: tuple[Track, ...]
    length: int = BREAK_STEPS
    groove: Groove = field(default_factory=Groove)
    provenance: Provenance = field(default_factory=Provenance)
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.style, str):
            raise TypeError("style must be a string")
        _int_in("bpm_hint", self.bpm_hint, 1, 2**31 - 1)
        _int_in("length", self.length, 1, MAX_STEPS)
        if isinstance(self.tracks, (str, bytes)) or not isinstance(self.tracks, Sequence):
            raise TypeError("tracks must be a sequence")
        tracks = tuple(self.tracks)
        if not all(isinstance(track, Track) for track in tracks):
            raise TypeError("tracks must contain Track objects")
        if len({track.index for track in tracks}) != len(tracks):
            raise ValueError("track indexes must be unique")
        if [t.index for t in tracks] != sorted(t.index for t in tracks):
            raise ValueError("tracks must be in index order")
        seqs = sorted(step.seq for track in tracks for step in track.steps)
        if seqs != list(range(len(seqs))):
            raise ValueError("step seq values must be 0..n-1 without gaps or repeats")
        for track in tracks:
            for step in track.steps:
                if step.step > self.length:
                    raise ValueError(f"step {step.step} is past length {self.length}")
        object.__setattr__(self, "tracks", tracks)
        if not isinstance(self.groove, Groove):
            raise TypeError("groove must be a Groove")
        if not isinstance(self.provenance, Provenance):
            raise TypeError("provenance must be a Provenance")
        object.__setattr__(self, "meta", MappingProxyType(_json_object("meta", self.meta)))

    @property
    def id(self) -> str:
        """SHA-256 hex digest of the canonical JSON, without ``id`` and ``meta``."""

        return hashlib.sha256(self.canonical_json().encode("ascii")).hexdigest()

    def _identity_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_ID,
            "style": self.style,
            "bpm_hint": self.bpm_hint,
            "length": self.length,
            "tracks": [track.to_dict() for track in self.tracks],
            "groove": self.groove.to_dict(),
            "provenance": self.provenance.to_dict(),
        }

    def canonical_json(self) -> str:
        """The exact text the id is computed from."""

        return _canonical(self._identity_dict())

    def to_dict(self) -> dict[str, Any]:
        data = self._identity_dict()
        data["id"] = self.id
        data["meta"] = copy.deepcopy(dict(self.meta))
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PatternDocument:
        _require_keys(
            "pattern document",
            data,
            {"schema", "style", "bpm_hint", "tracks"},
            {"id", "length", "groove", "provenance", "meta"},
        )
        if data["schema"] != SCHEMA_ID:
            raise ValueError(f"unsupported schema {data['schema']!r}, expected {SCHEMA_ID}")
        tracks = data["tracks"]
        if isinstance(tracks, (str, bytes)) or not isinstance(tracks, Sequence):
            raise TypeError("tracks must be an array")
        doc = cls(
            style=data["style"],
            bpm_hint=data["bpm_hint"],
            tracks=tuple(Track.from_dict(track) for track in tracks),
            length=data.get("length", BREAK_STEPS),
            groove=Groove.from_dict(data.get("groove", {})),
            provenance=Provenance.from_dict(data.get("provenance", {})),
            meta=data.get("meta", {}),
        )
        if "id" in data and data["id"] != doc.id:
            raise ValueError("id does not match the document content")
        return doc

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialise with sorted keys. ``indent=None`` gives compact output."""

        separators = (",", ":") if indent is None else None
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=separators,
            indent=indent,
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, text: str | bytes) -> PatternDocument:
        try:
            data = json.loads(text, parse_constant=_reject_constant)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid pattern JSON: {exc}") from None
        return cls.from_dict(data)

    @classmethod
    def from_break(
        cls,
        brk: Break,
        offsets: Mapping[tuple[int, int], int] | None = None,
        *,
        groove: Groove | None = None,
        provenance: Provenance | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> PatternDocument:
        """Capture a Break and optional ``{(track, step): ticks}`` offsets."""

        if not isinstance(brk, Break):
            raise TypeError("brk must be a Break")
        offsets = {} if offsets is None else dict(offsets)
        hit_keys = {(hit.track, hit.step) for hit in brk.hits}
        for key, ticks in offsets.items():
            if key not in hit_keys:
                raise ValueError(f"offset {key} has no hit")
            _int_in(f"offset {key}", ticks, -MAX_MICRO_TICKS, MAX_MICRO_TICKS)

        by_track: dict[int, list[Step]] = {}
        for seq, hit in enumerate(brk.hits):
            by_track.setdefault(hit.track, []).append(
                Step(
                    step=hit.step,
                    velocity=hit.velocity,
                    seq=seq,
                    micro_ticks=offsets.get((hit.track, hit.step), 0),
                )
            )
        tracks = tuple(
            Track(index, tuple(steps), _TRACK_NAMES.get(index))
            for index, steps in sorted(by_track.items())
        )
        if groove is None:
            groove = Groove("explicit" if any(offsets.values()) else "none")
        return cls(
            style=brk.style,
            bpm_hint=brk.bpm_hint,
            tracks=tracks,
            length=brk.steps,
            groove=groove,
            provenance=provenance if provenance is not None else Provenance(),
            meta={} if meta is None else meta,
        )

    def to_break(self) -> Break:
        """Rebuild the Break. Fails rather than drop data a Break cannot hold."""

        if self.length != BREAK_STEPS:
            raise ValueError(f"a Break has {BREAK_STEPS} steps, not {self.length}")
        ordered: list[tuple[int, Hit]] = []
        for track in self.tracks:
            for step in track.steps:
                if step.trig_count != 1 or step.sample_lock is not None:
                    raise ValueError("Break cannot hold trig_count or sample_lock")
                if step.slice is not None or step.locks:
                    raise ValueError("Break cannot hold slice or locks")
                if step.trig_condition is not None:
                    raise ValueError("Break cannot hold trig_condition")
                ordered.append((step.seq, Hit(track.index, step.step, step.velocity)))
        ordered.sort(key=lambda pair: pair[0])
        return Break(self.style, self.bpm_hint, tuple(hit for _, hit in ordered))

    def offsets(self) -> dict[tuple[int, int], int]:
        """Non-zero micro-timing as ``{(track, step): ticks}`` for the writers.

        Raises if two trigs on the same track and step disagree, because the
        writers take one offset per (track, step).
        """

        seen: dict[tuple[int, int], int] = {}
        for track in self.tracks:
            for step in track.steps:
                key = (track.index, step.step)
                if seen.setdefault(key, step.micro_ticks) != step.micro_ticks:
                    raise ValueError(f"conflicting micro_ticks for track/step {key}")
        return {key: ticks for key, ticks in seen.items() if ticks}


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def pattern_json_schema() -> dict[str, Any]:
    """The JSON Schema (draft 2020-12) for a serialised PatternDocument."""

    integer = {"type": "integer"}

    def ranged(low: int, high: int) -> dict[str, Any]:
        return {"type": "integer", "minimum": low, "maximum": high}

    def nullable(schema: dict[str, Any]) -> dict[str, Any]:
        return {"anyOf": [schema, {"type": "null"}]}

    digest = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    step = {
        "type": "object",
        "additionalProperties": False,
        "required": ["step", "velocity", "seq"],
        "properties": {
            "step": ranged(1, MAX_STEPS),
            "velocity": ranged(0, MAX_VELOCITY),
            "seq": ranged(0, 2**31 - 1),
            "micro_ticks": ranged(-MAX_MICRO_TICKS, MAX_MICRO_TICKS),
            "trig_count": ranged(1, MAX_TRIG_COUNT),
            "sample_lock": nullable(ranged(1, MAX_FLEX_SLOT)),
            "slice": nullable(ranged(1, MAX_SLICE)),
            "locks": {
                "type": "object",
                "propertyNames": {"minLength": 1},
                "additionalProperties": ranged(0, MAX_LOCK_VALUE),
            },
            "trig_condition": nullable(
                {"type": "string", "pattern": TRIG_CONDITION_PATTERN}
            ),
        },
    }
    track = {
        "type": "object",
        "additionalProperties": False,
        "required": ["index", "steps"],
        "properties": {
            "index": ranged(0, MAX_TRACK),
            "name": nullable({"type": "string"}),
            "steps": {"type": "array", "items": {"$ref": "#/$defs/step"}},
        },
    }
    groove = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "source": {"enum": list(GROOVE_SOURCES)},
            "seed": nullable(integer),
            "intensity": nullable({"type": "number", "minimum": 0, "maximum": 1}),
            "pattern_index": nullable(ranged(0, 2**31 - 1)),
            "template_id": nullable({"type": "string", "minLength": 1}),
        },
    }
    provenance = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "generator": nullable({"type": "string"}),
            "seed": nullable(integer),
            "parent_id": nullable(digest),
        },
    }
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": JSON_SCHEMA_URI,
        "title": "PatternDocument v1",
        "description": (
            "One ghostbreak pattern. id is the SHA-256 hex digest of the canonical "
            "JSON (sorted keys, compact separators) without id and meta. "
            "JSON Schema cannot express every rule. The Python loader also "
            "requires: unique track indexes in ascending order, step seq "
            "values forming 0..n-1 across the document, every step <= length, "
            "A <= B in an A:B trig_condition, "
            "id equal to the content hash, and integer fields written without "
            "a fractional part (draft 2020-12 accepts 120.0 as an integer). "
            "Consumers that only run JSON Schema must check these themselves."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": ["schema", "style", "bpm_hint", "tracks"],
        "properties": {
            "schema": {"const": SCHEMA_ID},
            "id": digest,
            "style": {"type": "string"},
            "bpm_hint": {"type": "integer", "minimum": 1, "maximum": 2**31 - 1},
            "length": ranged(1, MAX_STEPS),
            "tracks": {"type": "array", "items": {"$ref": "#/$defs/track"}},
            "groove": {"$ref": "#/$defs/groove"},
            "provenance": {"$ref": "#/$defs/provenance"},
            "meta": {"type": "object"},
        },
        "$defs": {
            "step": step,
            "track": track,
            "groove": groove,
            "provenance": provenance,
        },
    }


def schema_text() -> str:
    """Deterministic text of the schema file, with a trailing newline."""

    return json.dumps(pattern_json_schema(), indent=2, sort_keys=True) + "\n"


def export_schema(path: str | Path = DEFAULT_SCHEMA_PATH) -> Path:
    """Write the schema to ``path``, creating its folder, and return the path."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema_text(), encoding="utf-8", newline="\n")
    return path


def schema_is_current(path: str | Path = DEFAULT_SCHEMA_PATH) -> bool:
    """True when the file at ``path`` is byte-identical to the generated schema."""

    path = Path(path)
    return path.is_file() and path.read_bytes() == schema_text().encode("utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ghostbreak.model.pattern_doc",
        description="Write or check schemas/pattern-document.v1.json.",
    )
    parser.add_argument("--check", action="store_true", help="fail if the file is stale")
    parser.add_argument("--path", type=Path, default=DEFAULT_SCHEMA_PATH)
    args = parser.parse_args(argv)
    if args.check:
        if schema_is_current(args.path):
            return 0
        print(f"{args.path} is stale; run without --check to rewrite it", file=sys.stderr)
        return 1
    print(export_schema(args.path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
