"""Versioned, validated sample-processing recipes (F5-C of #105).

A ``Recipe`` is an ordered list of ops that describes what the importer does
to a sample beyond conversion. It is plain data: it round-trips through JSON
and nothing is executed until ``Recipe.apply`` runs. Schema version 1 covers
exactly the opt-in importer flags from #81 and nothing else; each flag maps to
one op and the ops run in the importer's fixed order.

Validation is strict. Unknown ops, unknown or missing parameters, parameters
of the wrong type, duplicate ops, ops out of order, unknown schema names and
unsupported versions are all refused rather than ignored, so a recipe saved by
a newer build can never be silently half-applied by an older one.

A recipe with no ops leaves audio and names alone, which is the importer's
default and stays byte-identical to the importer before recipes existed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping

import numpy as np

from ghostbreak.samples.process import (
    ProcessingRecord,
    display_key,
    fold_mono as fold_mono_audio,
    report_leading_silence,
    trim_tail as trim_tail_audio,
)
from ghostbreak.samples.resample import TARGET_RATE

SCHEMA = "ghostbreak.recipe"
VERSION = 1


class RecipeError(ValueError):
    """A recipe, or a recipe document, failed validation."""


@dataclass(frozen=True)
class LeadingSilenceOp:
    """Record the onset offset; with ``trim`` also cut to 1 ms before it.

    Maps to ``report_leading_silence`` and, with ``trim=True``,
    ``trim_leading``.
    """

    name: ClassVar[str] = "leading_silence"
    order: ClassVar[int] = 0

    trim: bool = False

    def __post_init__(self) -> None:
        _require_bool(self.name, "trim", self.trim)

    @property
    def changes_audio(self) -> bool:
        return self.trim


@dataclass(frozen=True)
class TrimTailOp:
    """Cut the tail at the noise floor or −60 dB, with a 5 ms fade."""

    name: ClassVar[str] = "trim_tail"
    order: ClassVar[int] = 1

    @property
    def changes_audio(self) -> bool:
        return True


@dataclass(frozen=True)
class FoldMonoOp:
    """Fold near-mono stereo to mono when the correlation gates pass."""

    name: ClassVar[str] = "fold_mono"
    order: ClassVar[int] = 2

    @property
    def changes_audio(self) -> bool:
        return True


@dataclass(frozen=True)
class ShortNamesOp:
    """Name pool files with unique first-5 + last-5 display keys."""

    name: ClassVar[str] = "short_names"
    order: ClassVar[int] = 3

    @property
    def changes_audio(self) -> bool:
        return False


Op = LeadingSilenceOp | TrimTailOp | FoldMonoOp | ShortNamesOp

_OPS: dict[str, type] = {
    op.name: op for op in (LeadingSilenceOp, TrimTailOp, FoldMonoOp, ShortNamesOp)
}


@dataclass(frozen=True)
class Recipe:
    """An ordered, validated list of processing ops."""

    ops: tuple[Op, ...] = ()

    def __post_init__(self) -> None:
        ops = self.ops
        if isinstance(ops, (str, bytes, Mapping)) or not hasattr(ops, "__iter__"):
            raise RecipeError("ops must be a sequence of ops")
        ops = tuple(ops)
        last_order = -1
        seen: set[str] = set()
        for op in ops:
            cls = _OPS.get(getattr(type(op), "name", None))  # type: ignore[arg-type]
            if cls is None or type(op) is not cls:
                raise RecipeError(f"not a recipe op: {op!r}")
            if op.name in seen:
                raise RecipeError(f"duplicate op {op.name!r}")
            if op.order < last_order:
                raise RecipeError(
                    f"op {op.name!r} is out of order; version {VERSION} runs "
                    f"{', '.join(_OPS)} in that order"
                )
            seen.add(op.name)
            last_order = op.order
        object.__setattr__(self, "ops", ops)

    @classmethod
    def from_flags(
        cls,
        *,
        trim_tail: bool = False,
        fold_mono: bool = False,
        report_leading_silence: bool = False,
        trim_leading: bool = False,
        short_names: bool = False,
    ) -> Recipe:
        """Map the importer's opt-in flags onto a recipe."""

        trim_tail = bool(trim_tail)
        fold_mono = bool(fold_mono)
        report_leading_silence = bool(report_leading_silence)
        trim_leading = bool(trim_leading)
        short_names = bool(short_names)
        if trim_leading and not report_leading_silence:
            raise RecipeError("trim_leading requires report_leading_silence")
        ops: list[Op] = []
        if report_leading_silence:
            ops.append(LeadingSilenceOp(trim=trim_leading))
        if trim_tail:
            ops.append(TrimTailOp())
        if fold_mono:
            ops.append(FoldMonoOp())
        if short_names:
            ops.append(ShortNamesOp())
        return cls(tuple(ops))

    def get(self, name: str) -> Op | None:
        for op in self.ops:
            if op.name == name:
                return op
        return None

    def without_leading_silence(self) -> Recipe:
        return Recipe(tuple(op for op in self.ops if op.name != LeadingSilenceOp.name))

    @property
    def mutates_audio(self) -> bool:
        """True when any op rewrites samples, so conversion must run."""

        return any(op.changes_audio for op in self.ops)

    @property
    def short_names(self) -> bool:
        return self.get(ShortNamesOp.name) is not None

    @property
    def report_leading_silence(self) -> bool:
        return self.get(LeadingSilenceOp.name) is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "version": VERSION,
            "ops": [_op_to_dict(op) for op in self.ops],
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Recipe:
        if not isinstance(document, Mapping):
            raise RecipeError("recipe must be a JSON object")
        _exact_keys("recipe", document, {"schema", "version", "ops"})
        if document["schema"] != SCHEMA:
            raise RecipeError(f"schema must be {SCHEMA!r}, got {document['schema']!r}")
        version = document["version"]
        if type(version) is not int:
            raise RecipeError("version must be an integer")
        if version != VERSION:
            raise RecipeError(f"unsupported recipe version {version}; expected {VERSION}")
        raw_ops = document["ops"]
        if not isinstance(raw_ops, list):
            raise RecipeError("ops must be a list")
        return cls(tuple(_op_from_dict(raw) for raw in raw_ops))

    def to_json(self) -> str:
        """Canonical JSON: sorted keys, no whitespace. Equal recipes match byte for byte."""

        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> Recipe:
        try:
            document = json.loads(text, object_pairs_hook=_no_duplicate_keys)
        except json.JSONDecodeError as exc:
            raise RecipeError(f"invalid recipe JSON: {exc}") from exc
        return cls.from_dict(document)

    @classmethod
    def load(cls, path: str | Path) -> Recipe:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def apply(
        self,
        samples: np.ndarray,
        *,
        source_name: str,
        pool_name: str | None,
    ) -> tuple[np.ndarray, ProcessingRecord]:
        """Run the ops on 44.1 kHz float audio and return the audio and its record."""

        audio = np.asarray(samples, dtype=np.float64)
        record = ProcessingRecord(source_name=source_name)
        for op in self.ops:
            if isinstance(op, LeadingSilenceOp):
                leading = report_leading_silence(
                    audio, TARGET_RATE, trim_leading=op.trim
                )
                audio = leading.samples
                record = replace(
                    record,
                    report_leading_silence=True,
                    leading_silence_ms=leading.leading_silence_ms,
                    leading_silence_frames=leading.leading_silence_frames,
                    onset_ms=leading.onset_ms,
                    onset_frame=leading.onset_frame,
                    trim_leading=op.trim,
                    leading_trimmed=leading.trimmed,
                )
            elif isinstance(op, TrimTailOp):
                trimmed = trim_tail_audio(audio, TARGET_RATE)
                audio = trimmed.samples
                record = replace(
                    record,
                    trim_tail=True,
                    trim_frame=trimmed.trim_frame,
                    fade_length_frames=trimmed.fade_length_frames,
                    noise_floor_db=trimmed.noise_floor_db,
                )
            elif isinstance(op, FoldMonoOp):
                folded = fold_mono_audio(audio, TARGET_RATE)
                audio = folded.samples
                record = replace(
                    record,
                    fold_mono=True,
                    folded=folded.folded,
                    fold_reason=folded.reason,
                    lr_correlation=folded.lr_correlation,
                    lr_correlation_below_150hz=folded.lr_correlation_below_150hz,
                    mono_fold_loss_db=folded.mono_fold_loss_db,
                )
            elif isinstance(op, ShortNamesOp):
                if pool_name is not None:
                    record = _with_short_name(record, pool_name, source_name)
        return audio, record

    def describe_unmodified(
        self,
        load_samples: Callable[[], np.ndarray],
        *,
        source_name: str,
        pool_name: str,
    ) -> ProcessingRecord:
        """Record report-only and naming ops for audio that is written unchanged.

        ``load_samples`` returns the float audio the pool file will hold and
        is called only when a leading-silence op needs it. Ops that would
        change audio are not run here; callers take that path only when
        ``mutates_audio`` is false.
        """

        record = ProcessingRecord(source_name=source_name)
        if self.short_names:
            record = _with_short_name(record, pool_name, source_name)
        if not self.report_leading_silence:
            return record
        found = report_leading_silence(
            load_samples(), TARGET_RATE, trim_leading=False
        )
        return replace(
            record,
            report_leading_silence=True,
            leading_silence_ms=found.leading_silence_ms,
            leading_silence_frames=found.leading_silence_frames,
            onset_ms=found.onset_ms,
            onset_frame=found.onset_frame,
            trim_leading=False,
            leading_trimmed=False,
        )


def _with_short_name(
    record: ProcessingRecord, pool_name: str, source_name: str
) -> ProcessingRecord:
    return replace(
        record,
        short_names=True,
        display_key=display_key(Path(pool_name).stem),
        source_name=source_name,
    )


def _op_to_dict(op: Op) -> dict[str, Any]:
    body: dict[str, Any] = {"op": op.name}
    for field in fields(op):
        body[field.name] = getattr(op, field.name)
    return body


def _op_from_dict(raw: Any) -> Op:
    if not isinstance(raw, Mapping):
        raise RecipeError("each op must be a JSON object")
    name = raw.get("op")
    if not isinstance(name, str):
        raise RecipeError("each op needs a string 'op' name")
    cls = _OPS.get(name)
    if cls is None:
        raise RecipeError(f"unknown op {name!r}; known ops: {', '.join(_OPS)}")
    params = {key: value for key, value in raw.items() if key != "op"}
    allowed = {field.name for field in fields(cls)}
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise RecipeError(f"op {name!r} has unknown parameter(s): {', '.join(unknown)}")
    return cls(**params)


def _exact_keys(what: str, mapping: Mapping[str, Any], keys: set[str]) -> None:
    missing = sorted(keys - set(mapping))
    extra = sorted(set(mapping) - keys)
    if missing:
        raise RecipeError(f"{what} is missing key(s): {', '.join(missing)}")
    if extra:
        raise RecipeError(f"{what} has unknown key(s): {', '.join(extra)}")


def _require_bool(what: str, key: str, value: object) -> None:
    if type(value) is not bool:
        raise RecipeError(f"{what}: {key} must be a boolean, got {value!r}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RecipeError(f"duplicate key {key!r} in recipe JSON")
        result[key] = value
    return result
