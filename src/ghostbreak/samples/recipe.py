"""Versioned, validated sample-processing recipes (F5-C of #105).

A ``Recipe`` is an ordered list of ops that describes what the importer does
to a sample beyond conversion. It is plain data: it round-trips through JSON
and nothing is executed until ``Recipe.apply`` runs. Schema version 1 covers
the opt-in importer flags from #81 (each maps to one op, run in the importer's
fixed order) and the DSP ops (F5-D: ``hpf``, ``lpf``, ``gate_tail``,
``gain_peak``, ``gain_hit_loudness``, ``pad_leading``; F5-E:
``transient_shape``; F5-F: ``pitch_resample``). The DSP ops are only
ever added by writing a recipe; ``from_flags`` never emits them, and
``pad_leading`` stays opt-in until the #21 blind listen decides.

Validation is strict. Unknown ops, unknown or missing parameters, parameters
of the wrong type, duplicate ops, ops out of order, unknown schema names and
unsupported versions are all refused rather than ignored, so a recipe saved by
a newer build can never be silently half-applied by an older one.

A recipe with no ops leaves audio and names alone, which is the importer's
default and stays byte-identical to the importer before recipes existed.

Naming (F5-G): ``Recipe.name`` is a readable, canonical description,
``Recipe.fingerprint`` is the SHA-256 of the canonical JSON, and
``Recipe.slug`` is a file-name-safe form of both. Recipes that only the flags
can express (no DSP op) have no pool tag, so their pool files keep the names
the importer always gave them; a recipe with a DSP op tags every pool file with
its slug, so two recipes over one source never share a name.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import MISSING, dataclass, fields, replace
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping

import numpy as np

from ghostbreak.samples import dsp
from ghostbreak.samples.process import (
    DspProcessingRecord,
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
    rank: ClassVar[int] = 0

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
    rank: ClassVar[int] = 1

    @property
    def changes_audio(self) -> bool:
        return True


@dataclass(frozen=True)
class FoldMonoOp:
    """Fold near-mono stereo to mono when the correlation gates pass."""

    name: ClassVar[str] = "fold_mono"
    rank: ClassVar[int] = 2

    @property
    def changes_audio(self) -> bool:
        return True


@dataclass(frozen=True)
class ShortNamesOp:
    """Name pool files with unique first-5 + last-5 display keys."""

    name: ClassVar[str] = "short_names"
    rank: ClassVar[int] = 11

    @property
    def changes_audio(self) -> bool:
        return False

@dataclass(frozen=True)
class PitchResampleOp:
    """Band-limited repitch by ``semitones``, as a sampler's pitch knob does (F5-F).

    The sample rate is kept, so +12 doubles every frequency and halves the
    length; -12 halves the frequency and doubles the length. ``0.0`` is an
    exact copy. Pitching up filters out what would alias above Nyquist.
    Runs before the filters and shapers so they act on the repitched hit.
    """

    name: ClassVar[str] = "pitch_resample"
    rank: ClassVar[int] = 3

    semitones: float

    def __post_init__(self) -> None:
        limit = dsp.PITCH_RANGE_SEMITONES
        _set(self, "semitones", _number(self.name, "semitones", self.semitones, -limit, limit))

    @property
    def changes_audio(self) -> bool:
        return True


_CUTOFF_RANGE_HZ = (10.0, 20_000.0)
_FILTER_ORDERS = (1, 8)
_FAST_MS_RANGE = (0.1, 20.0)
_SLOW_MS_RANGE = (5.0, 500.0)
_MAX_PAD_FRAMES = TARGET_RATE
_MAX_PAD_MS = 1000.0


@dataclass(frozen=True)
class HighpassOp:
    """Zero-phase Butterworth high-pass.

    ``order`` is per pass; the forward-backward run makes the net response
    −6 dB at ``cutoff_hz`` and ``12 * order`` dB per octave steep.
    """

    name: ClassVar[str] = "hpf"
    rank: ClassVar[int] = 4

    cutoff_hz: float
    order: int = 2

    def __post_init__(self) -> None:
        _set(self, "cutoff_hz", _number(self.name, "cutoff_hz", self.cutoff_hz, *_CUTOFF_RANGE_HZ))
        _integer(self.name, "order", self.order, *_FILTER_ORDERS)

    @property
    def changes_audio(self) -> bool:
        return True


@dataclass(frozen=True)
class LowpassOp:
    """Zero-phase Butterworth low-pass; same response convention as ``hpf``."""

    name: ClassVar[str] = "lpf"
    rank: ClassVar[int] = 5

    cutoff_hz: float
    order: int = 2

    def __post_init__(self) -> None:
        _set(self, "cutoff_hz", _number(self.name, "cutoff_hz", self.cutoff_hz, *_CUTOFF_RANGE_HZ))
        _integer(self.name, "order", self.order, *_FILTER_ORDERS)

    @property
    def changes_audio(self) -> bool:
        return True


@dataclass(frozen=True)
class TransientShapeOp:
    """Dual-envelope transient shaper (F5-E).

    ``attack_db`` scales the onset and ``sustain_db`` the decaying tail, each
    by up to ±12 dB. A fast and a slow envelope (``fast_ms`` below ``slow_ms``)
    tell them apart; the detector is linked across channels so the stereo
    image does not move. Both gains at 0 is the identity. Nothing limits the
    output, so a boost can pass full scale; follow it with ``gain_peak``.
    """

    name: ClassVar[str] = "transient_shape"
    rank: ClassVar[int] = 6

    attack_db: float = 0.0
    sustain_db: float = 0.0
    fast_ms: float = 5.0
    slow_ms: float = 50.0

    def __post_init__(self) -> None:
        low, high = -dsp.SHAPE_RANGE_DB, dsp.SHAPE_RANGE_DB
        _set(self, "attack_db", _number(self.name, "attack_db", self.attack_db, low, high))
        _set(self, "sustain_db", _number(self.name, "sustain_db", self.sustain_db, low, high))
        _set(self, "fast_ms", _number(self.name, "fast_ms", self.fast_ms, *_FAST_MS_RANGE))
        _set(self, "slow_ms", _number(self.name, "slow_ms", self.slow_ms, *_SLOW_MS_RANGE))
        if self.fast_ms >= self.slow_ms:
            raise RecipeError(f"{self.name}: fast_ms must be below slow_ms")

    @property
    def changes_audio(self) -> bool:
        return True


@dataclass(frozen=True)
class GateTailOp:
    """Fade the tail to silence once it stays below ``threshold_db`` of the peak.

    The gate closes ``hold_ms`` after the last frame above the threshold and
    releases with a raised-cosine over ``release_ms``. Length is unchanged.
    """

    name: ClassVar[str] = "gate_tail"
    rank: ClassVar[int] = 7

    threshold_db: float = -60.0
    hold_ms: float = 10.0
    release_ms: float = 10.0

    def __post_init__(self) -> None:
        _set(self, "threshold_db", _number(self.name, "threshold_db", self.threshold_db, -120.0, -6.0))
        _set(self, "hold_ms", _number(self.name, "hold_ms", self.hold_ms, 0.0, 500.0))
        _set(self, "release_ms", _number(self.name, "release_ms", self.release_ms, 1.0, 500.0))

    @property
    def changes_audio(self) -> bool:
        return True


@dataclass(frozen=True)
class GainPeakOp:
    """Scale so the peak over all channels is exactly ``target_db`` dBFS."""

    name: ClassVar[str] = "gain_peak"
    rank: ClassVar[int] = 8

    target_db: float

    def __post_init__(self) -> None:
        _set(self, "target_db", _number(self.name, "target_db", self.target_db, -60.0, 0.0))

    @property
    def changes_audio(self) -> bool:
        return True


@dataclass(frozen=True)
class GainHitLoudnessOp:
    """Scale so the loudest 50 ms K-weighted block is ``target_db``.

    The measure is ``hit_loudness_db`` from the timbre descriptors. A target
    that would clip is capped at a 0 dBFS peak and recorded as limited.
    """

    name: ClassVar[str] = "gain_hit_loudness"
    rank: ClassVar[int] = 9

    target_db: float

    def __post_init__(self) -> None:
        _set(self, "target_db", _number(self.name, "target_db", self.target_db, -70.0, 0.0))

    @property
    def changes_audio(self) -> bool:
        return True


@dataclass(frozen=True)
class PadLeadingOp:
    """Prepend digital silence: give exactly one of ``frames`` or ``ms``.

    Never added by ``from_flags``; opt-in until the #21 blind listen decides.
    """

    name: ClassVar[str] = "pad_leading"
    rank: ClassVar[int] = 10

    frames: int | None = None
    ms: float | None = None

    def __post_init__(self) -> None:
        if (self.frames is None) == (self.ms is None):
            raise RecipeError(f"{self.name}: give exactly one of frames or ms")
        if self.frames is not None:
            _integer(self.name, "frames", self.frames, 1, _MAX_PAD_FRAMES)
        else:
            ms = _number(self.name, "ms", self.ms, 0.0, _MAX_PAD_MS)
            if dsp.ms_to_frames(ms) < 1:
                raise RecipeError(f"{self.name}: ms rounds to zero frames")
            _set(self, "ms", ms)

    @property
    def pad_frames(self) -> int:
        if self.frames is not None:
            return self.frames
        return dsp.ms_to_frames(self.ms)  # type: ignore[arg-type]

    @property
    def changes_audio(self) -> bool:
        return True


Op = (
    LeadingSilenceOp
    | TrimTailOp
    | FoldMonoOp
    | PitchResampleOp
    | HighpassOp
    | LowpassOp
    | TransientShapeOp
    | GateTailOp
    | GainPeakOp
    | GainHitLoudnessOp
    | PadLeadingOp
    | ShortNamesOp
)

_OPS: dict[str, type] = {
    op.name: op
    for op in sorted(
        (
            LeadingSilenceOp,
            TrimTailOp,
            FoldMonoOp,
            PitchResampleOp,
            HighpassOp,
            LowpassOp,
            TransientShapeOp,
            GateTailOp,
            GainPeakOp,
            GainHitLoudnessOp,
            PadLeadingOp,
            ShortNamesOp,
        ),
        key=lambda op: op.rank,
    )
}
_DSP_OPS = frozenset(
    op.name
    for op in (
        PitchResampleOp,
        HighpassOp,
        LowpassOp,
        TransientShapeOp,
        GateTailOp,
        GainPeakOp,
        GainHitLoudnessOp,
        PadLeadingOp,
    )
)


_SLUG_OPS = 3
_FINGERPRINT_CHARS = 8
DEFAULT_NAME = "default"


@dataclass(frozen=True)
class RecipeShape:
    """The size a recipe leaves a file at, as an upper bound.

    ``frames_exact`` is false when an op can cut frames by an amount only the
    audio decides (``trim_tail``, a leading trim). ``channels_exact`` is false
    when a stereo file may be folded to mono. ``fold_mono`` never changes the
    frame count. Whatever is not exact is the most the output can have.
    """

    frames: int
    channels: int
    frames_exact: bool = True
    channels_exact: bool = True

    @property
    def exact(self) -> bool:
        return self.frames_exact and self.channels_exact


@dataclass(frozen=True)
class Recipe:
    """An ordered, validated list of processing ops."""

    ops: tuple[Op, ...] = ()

    def __post_init__(self) -> None:
        ops = self.ops
        if isinstance(ops, (str, bytes, Mapping)) or not hasattr(ops, "__iter__"):
            raise RecipeError("ops must be a sequence of ops")
        ops = tuple(ops)
        last_rank = -1
        seen: set[str] = set()
        for op in ops:
            cls = _OPS.get(getattr(type(op), "name", None))  # type: ignore[arg-type]
            if cls is None or type(op) is not cls:
                raise RecipeError(f"not a recipe op: {op!r}")
            if op.name in seen:
                raise RecipeError(f"duplicate op {op.name!r}")
            if op.rank < last_rank:
                raise RecipeError(
                    f"op {op.name!r} is out of order; version {VERSION} runs "
                    f"{', '.join(_OPS)} in that order"
                )
            seen.add(op.name)
            last_rank = op.rank
        by_name = {op.name: op for op in ops}
        if GainPeakOp.name in by_name and GainHitLoudnessOp.name in by_name:
            raise RecipeError("gain_peak and gain_hit_loudness cannot both be used")
        hpf, lpf = by_name.get(HighpassOp.name), by_name.get(LowpassOp.name)
        if hpf is not None and lpf is not None and hpf.cutoff_hz >= lpf.cutoff_hz:
            raise RecipeError("hpf cutoff_hz must be below lpf cutoff_hz")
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

    def with_short_names(self) -> Recipe:
        """This recipe plus the trailing ``short_names`` op, if it lacks one."""

        if self.short_names:
            return self
        return Recipe((*self.ops, ShortNamesOp()))

    @property
    def uses_dsp(self) -> bool:
        """True when an op can only come from writing a recipe (not a flag)."""

        return any(op.name in _DSP_OPS for op in self.ops)

    @property
    def name(self) -> str:
        """Readable canonical name, e.g. ``hpf(cutoff_hz=120,order=2)+gain_peak(target_db=-6)``.

        Parameters appear in field order, floats in their shortest exact form
        (``120.0`` is ``120``), so equal recipes share a name and unequal ones
        do not. The empty recipe is ``default``.
        """

        if not self.ops:
            return DEFAULT_NAME
        return "+".join(_op_name(op) for op in self.ops)

    @property
    def fingerprint(self) -> str:
        """SHA-256 hex of the canonical JSON. Equal recipes match, others do not."""

        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @property
    def short_fingerprint(self) -> str:
        return self.fingerprint[:_FINGERPRINT_CHARS]

    @property
    def slug(self) -> str:
        """File-name-safe ``[a-z0-9_-]`` label: leading op names plus the short fingerprint."""

        if not self.ops:
            return DEFAULT_NAME
        names = [op.name for op in self.ops[:_SLUG_OPS]]
        if len(self.ops) > _SLUG_OPS:
            names.append(f"plus{len(self.ops) - _SLUG_OPS}")
        return "-".join((*names, self.short_fingerprint))

    @property
    def pool_tag(self) -> str | None:
        """The suffix this recipe adds to pool file names, or ``None``.

        Only recipes with a DSP op carry one. Flag-equivalent recipes, the empty
        one included, return ``None`` and leave names exactly as before.
        """

        return self.slug if self.uses_dsp else None

    def output_shape(self, frames: int, channels: int) -> RecipeShape:
        """Bound the frames and channels this recipe leaves from 44.1 kHz input.

        Planners use it for slot and RAM budgets without reading audio.
        ``pitch_resample`` and ``pad_leading`` change the length by a known
        amount; the trims and the mono fold can only shrink the file.
        """

        if type(frames) is not int or frames < 1:
            raise RecipeError("frames must be a positive integer")
        if type(channels) is not int or channels not in (1, 2):
            raise RecipeError("channels must be 1 or 2")
        frames_exact = True
        channels_exact = True
        for op in self.ops:
            if isinstance(op, LeadingSilenceOp):
                frames_exact = frames_exact and not op.trim
            elif isinstance(op, TrimTailOp):
                frames_exact = False
            elif isinstance(op, FoldMonoOp):
                channels_exact = channels_exact and channels == 1
            elif isinstance(op, PitchResampleOp) and op.semitones != 0.0:
                ratio = 2.0 ** (op.semitones / 12.0)
                frames = max(1, int(round(frames / ratio)))
            elif isinstance(op, PadLeadingOp):
                frames += op.pad_frames
        return RecipeShape(frames, channels, frames_exact, channels_exact)

    @classmethod
    def from_record(cls, record: ProcessingRecord) -> Recipe | None:
        """The recipe a record names, or ``None`` when it records none.

        Raises ``RecipeError`` when the stored name, fingerprint and JSON
        disagree, or when the JSON is not in canonical form.
        """

        stored = (record.recipe_name, record.recipe_fingerprint, record.recipe_json)
        if all(value is None for value in stored):
            return None
        if any(value is None for value in stored):
            raise RecipeError("record has partial recipe provenance")
        recipe = cls.from_json(record.recipe_json)  # type: ignore[arg-type]
        if recipe.to_json() != record.recipe_json:
            raise RecipeError("record recipe JSON is not canonical")
        if recipe.fingerprint != record.recipe_fingerprint:
            raise RecipeError("record recipe fingerprint does not match its recipe")
        if recipe.name != record.recipe_name:
            raise RecipeError("record recipe name does not match its recipe")
        return recipe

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
        record: ProcessingRecord = (
            DspProcessingRecord(
                source_name=source_name,
                recipe_name=self.name,
                recipe_fingerprint=self.fingerprint,
                recipe_json=self.to_json(),
            )
            if self.uses_dsp
            else ProcessingRecord(source_name=source_name)
        )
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
                loss = folded.mono_fold_loss_db
                if loss is not None and not math.isfinite(loss):
                    loss = None  # L == -R measures -inf, which JSON cannot carry
                record = replace(
                    record,
                    fold_mono=True,
                    folded=folded.folded,
                    fold_reason=folded.reason,
                    lr_correlation=folded.lr_correlation,
                    lr_correlation_below_150hz=folded.lr_correlation_below_150hz,
                    mono_fold_loss_db=loss,
                )
            elif isinstance(op, PitchResampleOp):
                pitched = dsp.pitch_resample(audio, op.semitones)
                audio = pitched.samples
                record = _scale_leading_report(record, pitched.ratio)
                record = replace(
                    record,
                    pitch_resample=True,
                    pitch_semitones=op.semitones,
                    pitch_ratio=pitched.ratio,
                    pitch_frames_in=pitched.frames_in,
                    pitch_frames_out=pitched.frames_out,
                )
            elif isinstance(op, HighpassOp):
                audio = dsp.highpass(audio, op.cutoff_hz, op.order).samples
                record = replace(
                    record, hpf=True, hpf_cutoff_hz=op.cutoff_hz, hpf_order=op.order
                )
            elif isinstance(op, LowpassOp):
                audio = dsp.lowpass(audio, op.cutoff_hz, op.order).samples
                record = replace(
                    record, lpf=True, lpf_cutoff_hz=op.cutoff_hz, lpf_order=op.order
                )
            elif isinstance(op, TransientShapeOp):
                shaped = dsp.transient_shape(
                    audio, op.attack_db, op.sustain_db, op.fast_ms, op.slow_ms
                )
                audio = shaped.samples
                record = replace(
                    record,
                    transient_shape=True,
                    transient_attack_db=op.attack_db,
                    transient_sustain_db=op.sustain_db,
                    transient_fast_ms=op.fast_ms,
                    transient_slow_ms=op.slow_ms,
                    transient_max_gain_db=shaped.max_gain_db,
                    transient_min_gain_db=shaped.min_gain_db,
                )
            elif isinstance(op, GateTailOp):
                gated = dsp.gate_tail(
                    audio, op.threshold_db, op.hold_ms, op.release_ms
                )
                audio = gated.samples
                record = replace(
                    record,
                    gate_tail=True,
                    gate_frame=gated.gate_frame,
                    gate_fade_frames=gated.fade_length_frames,
                )
            elif isinstance(op, GainPeakOp):
                peaked = dsp.gain_to_peak(audio, op.target_db)
                audio = peaked.samples
                record = replace(record, gain_peak=True, gain_peak_db=peaked.gain_db)
            elif isinstance(op, GainHitLoudnessOp):
                loud = dsp.gain_to_hit_loudness(audio, op.target_db, TARGET_RATE)
                audio = loud.samples
                record = replace(
                    record,
                    gain_hit_loudness=True,
                    hit_loudness_before_db=loud.loudness_before_db,
                    hit_loudness_after_db=loud.loudness_after_db,
                    hit_loudness_gain_db=loud.gain_db,
                    hit_loudness_limited=loud.limited,
                )
            elif isinstance(op, PadLeadingOp):
                padded = dsp.pad_leading(audio, op.pad_frames)
                audio = padded.samples
                record = _shift_leading_report(
                    replace(
                        record, pad_leading=True, pad_leading_frames=padded.frames
                    ),
                    padded.frames,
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


def _scale_leading_report(record: ProcessingRecord, ratio: float) -> ProcessingRecord:
    """Move a leading-silence report to where a repitch puts it.

    A repitch by ``ratio`` moves every instant ``t`` to ``t / ratio``.
    """

    if not record.report_leading_silence or record.onset_frame is None or ratio == 1.0:
        return record
    return replace(
        record,
        onset_frame=int(round(record.onset_frame / ratio)),
        onset_ms=record.onset_ms / ratio,
        leading_silence_frames=int(round(record.leading_silence_frames / ratio)),
        leading_silence_ms=record.leading_silence_ms / ratio,
    )


def _shift_leading_report(record: ProcessingRecord, frames: int) -> ProcessingRecord:
    """Move a leading-silence report later by the frames just prepended."""

    if not record.report_leading_silence or record.onset_frame is None:
        return record
    return replace(
        record,
        onset_frame=record.onset_frame + frames,
        onset_ms=record.onset_ms + frames * 1000.0 / TARGET_RATE,
        leading_silence_frames=record.leading_silence_frames + frames,
        leading_silence_ms=record.leading_silence_ms + frames * 1000.0 / TARGET_RATE,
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
        value = getattr(op, field.name)
        if value is not None:
            body[field.name] = value
    return body


def _op_name(op: Op) -> str:
    params = ",".join(
        f"{field.name}={_param_text(getattr(op, field.name))}"
        for field in fields(op)
        if getattr(op, field.name) is not None
    )
    return f"{op.name}({params})" if params else op.name


def _param_text(value: Any) -> str:
    if isinstance(value, float):
        text = repr(value)
        return text[:-2] if text.endswith(".0") else text
    return str(value).lower() if isinstance(value, bool) else str(value)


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
    required = {
        field.name
        for field in fields(cls)
        if field.default is MISSING and field.default_factory is MISSING
    }
    missing = sorted(required - set(params))
    if missing:
        raise RecipeError(f"op {name!r} is missing parameter(s): {', '.join(missing)}")
    return cls(**params)


def _exact_keys(what: str, mapping: Mapping[str, Any], keys: set[str]) -> None:
    missing = sorted(keys - set(mapping))
    extra = sorted(set(mapping) - keys)
    if missing:
        raise RecipeError(f"{what} is missing key(s): {', '.join(missing)}")
    if extra:
        raise RecipeError(f"{what} has unknown key(s): {', '.join(extra)}")


def _set(op: object, key: str, value: object) -> None:
    object.__setattr__(op, key, value)


def _number(what: str, key: str, value: object, low: float, high: float) -> float:
    """Validate a finite real in ``[low, high]`` and return it as a float."""

    if type(value) not in (int, float):
        raise RecipeError(f"{what}: {key} must be a number, got {value!r}")
    number = float(value) + 0.0  # folds -0.0 into 0.0 so equal recipes serialise alike
    if not math.isfinite(number) or not low <= number <= high:
        raise RecipeError(f"{what}: {key} must be between {low:g} and {high:g}, got {value!r}")
    return number


def _integer(what: str, key: str, value: object, low: int, high: int) -> None:
    if type(value) is not int:
        raise RecipeError(f"{what}: {key} must be an integer, got {value!r}")
    if not low <= value <= high:
        raise RecipeError(f"{what}: {key} must be between {low} and {high}, got {value!r}")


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
