"""Opt-in pool processing for the sample importer.

All helpers are pure: they take arrays or names and return results. The
importer calls them only when the matching option is enabled. Defaults stay
off so an untouched import remains byte-identical to today's output.

See ``docs/sample-import.md`` and GitHub issue #81.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, fields
from typing import Any, ClassVar, Mapping, Sequence

import numpy as np
from scipy.ndimage import maximum_filter1d

from ghostbreak.envelope import measure_envelope
from ghostbreak.onset import detect
from ghostbreak.samples.resample import TARGET_RATE
from ghostbreak.timbre import measure_timbre

_FADE_S = 0.005
# Longer than half a cycle at 25 Hz, below any drum fundamental we trim.
_HOLD_S = 0.020
_TRIM_FLOOR_MARGIN_DB = 6.0
_TRIM_PEAK_DB = -60.0
_TRIM_GUARD_DB = -40.0
_FOLD_CORR_MIN = 0.99
_FOLD_LOSS_MIN_DB = -0.5
_LEADING_PRE_ROLL_S = 0.001
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_-]+")
_DISPLAY_SIDE = 5


@dataclass(frozen=True)
class TailTrim:
    """Result of an opt-in tail trim."""

    samples: np.ndarray
    trim_frame: int
    fade_length_frames: int
    noise_floor_db: float
    guard_frame: int


@dataclass(frozen=True)
class MonoFold:
    """Result of an opt-in near-mono fold attempt."""

    samples: np.ndarray
    folded: bool
    reason: str
    lr_correlation: float | None
    lr_correlation_below_150hz: float | None
    mono_fold_loss_db: float | None


@dataclass(frozen=True)
class LeadingSilence:
    """Onset report, with an optional leading trim to 1 ms before onset."""

    samples: np.ndarray
    onset_frame: int | None
    onset_ms: float | None
    leading_silence_frames: int | None
    leading_silence_ms: float | None
    trimmed: bool


@dataclass(frozen=True)
class ProcessingRecord:
    """Per-file processing steps and parameters for the import manifest."""

    trim_tail: bool = False
    trim_frame: int | None = None
    fade_length_frames: int | None = None
    noise_floor_db: float | None = None
    fold_mono: bool = False
    folded: bool = False
    fold_reason: str | None = None
    lr_correlation: float | None = None
    lr_correlation_below_150hz: float | None = None
    mono_fold_loss_db: float | None = None
    report_leading_silence: bool = False
    leading_silence_ms: float | None = None
    leading_silence_frames: int | None = None
    onset_ms: float | None = None
    onset_frame: int | None = None
    trim_leading: bool = False
    leading_trimmed: bool = False
    short_names: bool = False
    display_key: str | None = None
    source_name: str | None = None

    # Recipe provenance (F5-G) is a real field only on ``DspProcessingRecord``.
    # Plain records have none, so ``asdict`` of a flag-only import keeps the
    # shape it had before recipes were named; these read as ``None`` there.
    recipe_name: ClassVar[str | None] = None
    recipe_fingerprint: ClassVar[str | None] = None
    recipe_json: ClassVar[str | None] = None

    def to_dict(self) -> dict[str, Any]:
        """Every field as plain JSON types. ``from_dict`` rebuilds an equal record."""

        return asdict(self)

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> ProcessingRecord:
        """Rebuild a record from ``to_dict`` output, refusing unknown keys.

        A document with only the base keys is a plain ``ProcessingRecord``; one
        with any DSP or provenance key is a ``DspProcessingRecord``, which
        must carry every DSP key. The provenance keys may be absent, as in a
        record written before recipes were named; they then read as ``None``.
        """

        if not isinstance(document, Mapping):
            raise ValueError("processing record must be a JSON object")
        base = {field.name for field in fields(ProcessingRecord)}
        full = {field.name for field in fields(DspProcessingRecord)}
        keys = set(document)
        unknown = sorted(keys - full)
        if unknown:
            raise ValueError(f"processing record has unknown key(s): {', '.join(unknown)}")
        if keys <= base:
            return ProcessingRecord(**document)
        optional = {"recipe_name", "recipe_fingerprint", "recipe_json"}
        missing = sorted(full - keys - optional)
        if missing:
            raise ValueError(f"processing record is missing key(s): {', '.join(missing)}")
        return DspProcessingRecord(**document)


@dataclass(frozen=True)
class DspProcessingRecord(ProcessingRecord):
    """``ProcessingRecord`` plus the F5-D, F5-E and F5-F DSP ops (#105).

    Recipes without a DSP op keep returning a plain ``ProcessingRecord``, so
    the records of the existing import flags do not change shape.

    ``recipe_name``, ``recipe_fingerprint`` and ``recipe_json`` (F5-G) say
    which recipe made the file: the readable name, the SHA-256 of the
    canonical JSON, and that JSON itself. ``Recipe.from_record`` checks the
    three agree and returns the recipe.
    """

    pitch_resample: bool = False
    pitch_semitones: float | None = None
    pitch_ratio: float | None = None
    pitch_frames_in: int | None = None
    pitch_frames_out: int | None = None
    hpf: bool = False
    hpf_cutoff_hz: float | None = None
    hpf_order: int | None = None
    lpf: bool = False
    lpf_cutoff_hz: float | None = None
    lpf_order: int | None = None
    transient_shape: bool = False
    transient_attack_db: float | None = None
    transient_sustain_db: float | None = None
    transient_fast_ms: float | None = None
    transient_slow_ms: float | None = None
    transient_max_gain_db: float | None = None
    transient_min_gain_db: float | None = None
    gate_tail: bool = False
    gate_frame: int | None = None
    gate_fade_frames: int | None = None
    gain_peak: bool = False
    gain_peak_db: float | None = None
    gain_hit_loudness: bool = False
    hit_loudness_before_db: float | None = None
    hit_loudness_after_db: float | None = None
    hit_loudness_gain_db: float | None = None
    hit_loudness_limited: bool = False
    pad_leading: bool = False
    pad_leading_frames: int | None = None
    recipe_name: str | None = None  # type: ignore[misc]
    recipe_fingerprint: str | None = None  # type: ignore[misc]
    recipe_json: str | None = None  # type: ignore[misc]


def trim_tail(samples: np.ndarray, sample_rate: int = TARGET_RATE) -> TailTrim:
    """Cut after the last loud frame or at −60 dB, with a 5 ms raised-cosine fade.

    Never trims before the −40 dB crossing after the peak. Crossings use a
    20 ms forward-hold envelope so zero crossings in bipolar audio do not
    count. The noise floor comes from ``measure_envelope``.
    """

    audio = as_framed(samples)
    envelope = measure_envelope(audio, sample_rate)
    floor_db = envelope.noise_floor_db
    if floor_db is None:
        # Fall back to a trailing absolute-level estimate relative to peak.
        mono_abs = np.mean(np.abs(audio), axis=1)
        peak = float(np.max(mono_abs))
        if peak <= 0.0:
            raise ValueError("cannot trim_tail a silent file")
        edge = max(1, len(mono_abs) // 20)
        floor_amp = float(np.median(mono_abs[-2 * edge :]))
        floor_db = 20.0 * math.log10(max(floor_amp / peak, 1e-12))
    floor_db = float(floor_db)

    mono = np.mean(np.abs(audio), axis=1)
    peak_idx = int(np.argmax(mono))
    peak = float(mono[peak_idx])
    if peak <= 0.0:
        raise ValueError("cannot trim_tail a silent file")

    # Instantaneous |x| touches zero twice per cycle, which would read as
    # every threshold at once. The hold envelope looks forward over a window
    # longer than a half cycle of the lowest drum fundamental, so a crossing
    # is the first point where nothing louder follows within that window.
    hold = _forward_hold(mono, max(1, int(round(_HOLD_S * sample_rate))))

    peak_db = 20.0 * math.log10(peak)
    floor_gate_db = peak_db + floor_db + _TRIM_FLOOR_MARGIN_DB
    floor_gate = 10.0 ** (floor_gate_db / 20.0)
    minus_60 = peak * 10.0 ** (_TRIM_PEAK_DB / 20.0)
    minus_40 = peak * 10.0 ** (_TRIM_GUARD_DB / 20.0)

    after_peak = hold[peak_idx:]
    guard_rel = np.flatnonzero(after_peak <= minus_40)
    if not guard_rel.size:
        raise ValueError("cannot trim_tail before a −40 dB crossing exists")
    guard_frame = peak_idx + int(guard_rel[0])

    candidates: list[int] = []
    loud = np.flatnonzero(mono > floor_gate)
    if loud.size:
        candidates.append(int(loud[-1]) + 1)
    cut_60 = np.flatnonzero(after_peak <= minus_60)
    if cut_60.size:
        candidates.append(peak_idx + int(cut_60[0]))

    if not candidates:
        trim_frame = audio.shape[0]
    else:
        trim_frame = min(candidates)
    trim_frame = max(trim_frame, guard_frame)
    trim_frame = min(trim_frame, audio.shape[0])

    fade_length = min(int(round(_FADE_S * sample_rate)), trim_frame)
    output = audio[:trim_frame].copy()
    if fade_length > 0:
        # Raised-cosine (Hann half): 1 at the fade start, 0 at the cut.
        ramp = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_length) / fade_length))
        output[-fade_length:] *= ramp[:, None]
    return TailTrim(
        samples=output,
        trim_frame=trim_frame,
        fade_length_frames=fade_length,
        noise_floor_db=floor_db,
        guard_frame=guard_frame,
    )


def _forward_hold(level: np.ndarray, window: int) -> np.ndarray:
    """``out[n] = max(level[n : n + window])``, zero past the end."""

    return maximum_filter1d(
        level, size=window, origin=-(window // 2), mode="constant", cval=0.0
    )


def fold_mono(samples: np.ndarray, sample_rate: int = TARGET_RATE) -> MonoFold:
    """Fold to mono only when L/R correlation and fold loss pass the gates."""

    audio = as_framed(samples)
    if audio.shape[1] == 1:
        return MonoFold(
            samples=audio,
            folded=False,
            reason="already_mono",
            lr_correlation=None,
            lr_correlation_below_150hz=None,
            mono_fold_loss_db=None,
        )

    timbre = measure_timbre(audio, sample_rate)
    corr = timbre.lr_correlation
    corr_low = timbre.lr_correlation_below_150hz
    loss = timbre.mono_fold_loss_db

    if corr is None:
        reason = f"corr_undefined {timbre.undefined.get('lr_correlation', 'unknown')}"
        return MonoFold(audio, False, reason, corr, corr_low, loss)
    if corr <= _FOLD_CORR_MIN:
        return MonoFold(
            audio,
            False,
            f"corr_full_band {corr:.2f} < {_FOLD_CORR_MIN}",
            corr,
            corr_low,
            loss,
        )
    if corr_low is None:
        reason = (
            "corr_low_band undefined "
            f"{timbre.undefined.get('lr_correlation_below_150hz', 'unknown')}"
        )
        return MonoFold(audio, False, reason, corr, corr_low, loss)
    if corr_low <= _FOLD_CORR_MIN:
        return MonoFold(
            audio,
            False,
            f"corr_low_band {corr_low:.2f} < {_FOLD_CORR_MIN}",
            corr,
            corr_low,
            loss,
        )
    if loss is None:
        reason = f"fold_loss_undefined {timbre.undefined.get('mono_fold_loss_db', 'unknown')}"
        return MonoFold(audio, False, reason, corr, corr_low, loss)
    if loss < _FOLD_LOSS_MIN_DB:
        return MonoFold(
            audio,
            False,
            f"fold_loss {loss:.2f} dB < {_FOLD_LOSS_MIN_DB} dB",
            corr,
            corr_low,
            loss,
        )

    folded = np.mean(audio, axis=1, keepdims=True)
    return MonoFold(
        samples=folded,
        folded=True,
        reason="folded",
        lr_correlation=corr,
        lr_correlation_below_150hz=corr_low,
        mono_fold_loss_db=loss,
    )


def report_leading_silence(
    samples: np.ndarray,
    sample_rate: int = TARGET_RATE,
    *,
    trim_leading: bool = False,
) -> LeadingSilence:
    """Measure onset with #22's detector; optionally cut to 1 ms before it."""

    audio = as_framed(samples)
    mono = np.mean(audio, axis=1)
    if sample_rate != TARGET_RATE:
        raise ValueError("leading-silence report expects 44.1 kHz audio")
    onset = detect(mono)
    if onset.first_transient_s is None:
        return LeadingSilence(
            samples=audio,
            onset_frame=None,
            onset_ms=None,
            leading_silence_frames=None,
            leading_silence_ms=None,
            trimmed=False,
        )

    onset_frame = int(round(onset.first_transient_s * sample_rate))
    onset_ms = onset.first_transient_s * 1000.0
    leading_frames = onset_frame
    leading_ms = onset_ms
    output = audio
    trimmed = False
    if trim_leading:
        keep_from = max(0, onset_frame - int(round(_LEADING_PRE_ROLL_S * sample_rate)))
        output = audio[keep_from:].copy()
        trimmed = keep_from > 0
    return LeadingSilence(
        samples=output,
        onset_frame=onset_frame,
        onset_ms=onset_ms,
        leading_silence_frames=leading_frames,
        leading_silence_ms=leading_ms,
        trimmed=trimmed,
    )


def short_names(names: Sequence[str]) -> tuple[str, ...]:
    """Return ASCII ``[A-Za-z0-9_-]`` stems with unique first-5 + last-5 keys.

    Collisions are resolved in input order by appending a decimal counter
    before the final five characters, so the batch stays deterministic.
    """

    used_keys: set[str] = set()
    result: list[str] = []
    for index, raw in enumerate(names):
        stem = _sanitize_stem(raw)
        if not stem:
            stem = f"sample_{index + 1:02d}"
        candidate = _ensure_display_length(stem)
        key = _display_key(candidate)
        counter = 2
        while key in used_keys:
            candidate = _collide(stem, counter)
            key = _display_key(candidate)
            counter += 1
            if counter > 10_000:
                raise ValueError(f"cannot resolve short name for {raw!r}")
        used_keys.add(key)
        result.append(candidate)
    return tuple(result)


def display_key(name: str) -> str:
    """Return the 10-character BEG+END key the MKII shows by default."""

    return _display_key(name)


def as_framed(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise ValueError("expected mono or stereo audio")
    if audio.shape[0] == 0:
        raise ValueError("audio has no frames")
    if not np.isfinite(audio).all():
        raise ValueError("non-finite sample")
    return audio


def _sanitize_stem(name: str) -> str:
    stem = name.rsplit(".", 1)[0] if "." in name else name
    cleaned = _SAFE_NAME.sub("_", stem).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned


def _display_key(name: str) -> str:
    if len(name) <= _DISPLAY_SIDE:
        return name
    if len(name) < 2 * _DISPLAY_SIDE:
        # Overlap the middle so the key is still first5+last5 shaped.
        return name[:_DISPLAY_SIDE] + name[-_DISPLAY_SIDE:]
    return name[:_DISPLAY_SIDE] + name[-_DISPLAY_SIDE:]


def _ensure_display_length(stem: str) -> str:
    if len(stem) >= 2 * _DISPLAY_SIDE:
        return stem
    # Pad deterministically so BEG+END covers ten character slots.
    return (stem + ("_" * (2 * _DISPLAY_SIDE)))[: 2 * _DISPLAY_SIDE]


def _collide(stem: str, counter: int) -> str:
    base = _ensure_display_length(stem)
    token = f"_{counter:02d}"
    # Keep the first five fixed; rewrite the tail so the display key changes.
    head = base[:_DISPLAY_SIDE]
    tail_body = f"{counter:02d}{base[_DISPLAY_SIDE:]}".replace("__", "_")
    tail = (tail_body + token)[-_DISPLAY_SIDE:]
    return head + "_" + tail if len(head + tail) < 2 * _DISPLAY_SIDE else head + tail
