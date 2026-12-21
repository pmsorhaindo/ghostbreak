"""Preview and commit a versioned sample-processing recipe (#105, F5-H).

``preview_recipe`` validates a :class:`~ghostbreak.samples.recipe.Recipe`,
applies it to a source and caches the result as
``<cache_dir>/<sha256>.wav`` (the same studio cache ``pattern.render`` and
``kit.chain_preview`` use). It never mutates the source and never writes
``.ot``, ``markers.work``, a kit bank or any p-lock file.

``commit_recipe`` runs the same validation and then imports the processed
copy into a set's ``AUDIO`` pool through
:func:`~ghostbreak.samples.pool.import_samples`, so
:class:`~ghostbreak.samples.process.ProcessingRecord` provenance (F5-G)
is recorded the same way as a normal import.

``pad_leading`` stays opt-in: neither the empty recipe nor
:meth:`Recipe.from_flags` adds it. See ``docs/padding-policy.md``.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ghostbreak.audition.pattern_render import (
    DEFAULT_FAMILY,
    MAX_SEED,
    STUDIO_CACHE,
    store_wav,
)
from ghostbreak.samples.audio import encode_wav, read_audio
from ghostbreak.samples.convert import prepare_audio, quantize_pcm
from ghostbreak.samples.pool import ImportedSample, import_samples
from ghostbreak.samples.process import ProcessingRecord
from ghostbreak.samples.recipe import PadLeadingOp, Recipe, RecipeError
from ghostbreak.samples.resample import TARGET_RATE
from ghostbreak.samples.synth import FAMILIES, VOICES, render_voice
from ghostbreak.timbre import measure_hit_loudness

PREVIEW_SCHEMA = "ghostbreak.process-preview"
COMMIT_SCHEMA = "ghostbreak.process-commit"
SCHEMA_VERSION = 1
PREVIEW_BITS = 24
SOURCE_KEYS = frozenset({"kind", "family", "role", "seed", "path"})
SYNTHETIC_KIND = "synthetic"
PATH_KIND = "path"
DEFAULT_ROLE = "kick"


@dataclass(frozen=True)
class AudioMetrics:
    """Peak / RMS / hit-loudness snapshot of one float buffer."""

    frames: int
    channels: int
    sample_rate: int
    duration_s: float
    peak: float
    rms: float
    loudness_db: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "duration_s": self.duration_s,
            "peak": self.peak,
            "rms": self.rms,
            "loudness_db": self.loudness_db,
        }


@dataclass(frozen=True)
class ResolvedSource:
    """Float audio ready for ``Recipe.apply``, plus a display name and origin."""

    samples: np.ndarray
    source_name: str
    origin: dict[str, Any]
    path: Path | None = None


@dataclass(frozen=True)
class RecipePreview:
    """Cached preview WAV plus before/after metrics and provenance."""

    path: Path
    sha256: str
    recipe: Recipe
    processing: ProcessingRecord
    before: AudioMetrics
    after: AudioMetrics
    source: dict[str, Any]
    bit_depth: int = PREVIEW_BITS

    @property
    def pad_leading(self) -> bool:
        return self.recipe.get(PadLeadingOp.name) is not None

    def to_dict(self) -> dict[str, Any]:
        after = self.after.to_dict()
        return {
            "schema": PREVIEW_SCHEMA,
            "version": SCHEMA_VERSION,
            "read_only": True,
            "path": str(self.path),
            "sha256": self.sha256,
            "wav_bytes": self.path.stat().st_size,
            "sample_rate": self.after.sample_rate,
            "channels": self.after.channels,
            "bit_depth": self.bit_depth,
            "frames": self.after.frames,
            "duration_s": self.after.duration_s,
            "peak": self.after.peak,
            "rms": self.after.rms,
            "loudness_db": self.after.loudness_db,
            "before": self.before.to_dict(),
            "after": after,
            "recipe": self.recipe.to_dict(),
            "recipe_name": self.recipe.name,
            "recipe_fingerprint": self.recipe.fingerprint,
            "processing": self.processing.to_dict(),
            "pad_leading": self.pad_leading,
            "source": self.source,
        }


@dataclass(frozen=True)
class RecipeCommit:
    """One pool import produced by ``commit_recipe``."""

    sample: ImportedSample
    recipe: Recipe
    source: dict[str, Any]
    sha256: str

    @property
    def pad_leading(self) -> bool:
        return self.recipe.get(PadLeadingOp.name) is not None

    def to_dict(self) -> dict[str, Any]:
        sample = self.sample
        return {
            "schema": COMMIT_SCHEMA,
            "version": SCHEMA_VERSION,
            "path": str(sample.pool_path),
            "project_path": sample.project_path,
            "source_name": sample.source_name,
            "source_sha256": sample.source_sha256,
            "sha256": self.sha256,
            "sample_rate": sample.sample_rate,
            "channels": sample.channels,
            "bit_depth": sample.bit_depth,
            "frames": sample.frames,
            "duration_s": sample.frames / sample.sample_rate,
            "container": sample.container,
            "byte_copied": sample.byte_copied,
            "dither_applied": sample.dither_applied,
            "recipe": self.recipe.to_dict(),
            "recipe_name": self.recipe.name,
            "recipe_fingerprint": self.recipe.fingerprint,
            "processing": sample.processing.to_dict(),
            "pad_leading": self.pad_leading,
            "source": self.source,
        }


def preview_recipe(
    source: str | Mapping[str, Any] | None,
    recipe: Mapping[str, Any] | Recipe | None = None,
    *,
    cache_dir: str | Path | None = None,
    bit_depth: int = PREVIEW_BITS,
) -> RecipePreview:
    """Apply ``recipe`` to ``source`` and cache the WAV under ``cache_dir``.

    ``source`` is a filesystem path (string) or a synthetic sample ref
    ``{"kind": "synthetic", "family", "role", "seed"}`` (every key optional;
    defaults match ``pattern.render``'s kit family and seed). ``recipe`` is a
    versioned recipe document or :class:`Recipe`; omit it for the empty
    recipe (``pad_leading`` off). The only file written is
    ``<cache_dir>/<sha256>.wav``.
    """

    if bit_depth not in (16, 24) or isinstance(bit_depth, bool):
        raise ValueError("bit_depth must be 16 or 24")
    resolved = resolve_source(source)
    parsed = parse_recipe(recipe)
    before = measure_metrics(resolved.samples)
    processed, record = parsed.apply(
        resolved.samples,
        source_name=resolved.source_name,
        pool_name=_preview_pool_name(resolved.source_name, parsed),
    )
    after = measure_metrics(processed)
    pcm = quantize_pcm(
        processed, bit_depth, dither=False, rng=np.random.default_rng(0)
    )
    data = encode_wav(pcm, TARGET_RATE, bit_depth)
    digest = hashlib.sha256(data).hexdigest()
    path = store_wav(data, STUDIO_CACHE if cache_dir is None else cache_dir)
    return RecipePreview(
        path=path,
        sha256=digest,
        recipe=parsed,
        processing=record,
        before=before,
        after=after,
        source=resolved.origin,
        bit_depth=bit_depth,
    )


def commit_recipe(
    source: str | Mapping[str, Any] | None,
    audio_pool: str | Path,
    recipe: Mapping[str, Any] | Recipe | None = None,
    *,
    bit_depth: int | None = None,
    container: str = "wav",
    dither_seed: int | None = None,
) -> RecipeCommit:
    """Import ``source`` through ``recipe`` into ``audio_pool``.

    Uses :func:`import_samples`, so DSP recipes get ``DspProcessingRecord``
    provenance and pool-name tags exactly as a CLI import would. Synthetic
    sources are materialised to a temporary WAV first; path sources are
    never modified. Nothing writes ``.ot``, banks, markers or p-locks.
    """

    if bit_depth is not None and (
        isinstance(bit_depth, bool) or bit_depth not in (16, 24)
    ):
        raise ValueError("bit_depth must be 16 or 24")
    parsed = parse_recipe(recipe)
    resolved = resolve_source(source)
    pool = Path(audio_pool)

    if resolved.path is not None:
        result = import_samples(
            [resolved.path],
            pool,
            bit_depth=bit_depth,
            container=container,
            dither_seed=dither_seed,
            recipe=parsed,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="ghostbreak-process-") as scratch:
            temp = Path(scratch) / resolved.source_name
            pcm = quantize_pcm(
                resolved.samples,
                PREVIEW_BITS,
                dither=False,
                rng=np.random.default_rng(0),
            )
            temp.write_bytes(encode_wav(pcm, TARGET_RATE, PREVIEW_BITS))
            result = import_samples(
                [temp],
                pool,
                bit_depth=bit_depth,
                container=container,
                dither_seed=dither_seed,
                recipe=parsed,
            )

    sample = result.samples[0]
    digest = hashlib.sha256(sample.pool_path.read_bytes()).hexdigest()
    return RecipeCommit(
        sample=sample,
        recipe=parsed,
        source=resolved.origin,
        sha256=digest,
    )


def parse_recipe(recipe: Mapping[str, Any] | Recipe | None) -> Recipe:
    """Validate a recipe payload. ``None`` / omit → empty recipe (no pad)."""

    if recipe is None:
        return Recipe()
    if isinstance(recipe, Recipe):
        return recipe
    if not isinstance(recipe, Mapping):
        raise RecipeError("recipe must be a JSON object")
    return Recipe.from_dict(recipe)


def resolve_source(source: str | Mapping[str, Any] | None) -> ResolvedSource:
    """Load a path or render a synthetic sample ref to 44.1 kHz float audio."""

    if source is None:
        raise ValueError("source is required")
    if isinstance(source, str):
        return _from_path(source)
    if not isinstance(source, Mapping):
        raise TypeError("source must be a path string or an object")
    unknown = set(source) - SOURCE_KEYS
    if unknown:
        raise ValueError(f"source has unknown keys {sorted(unknown)}")

    has_path = "path" in source
    kind = source.get("kind")
    if kind is None:
        kind = PATH_KIND if has_path else SYNTHETIC_KIND
    if not isinstance(kind, str):
        raise ValueError(f"source kind must be {SYNTHETIC_KIND!r} or {PATH_KIND!r}")

    if kind == PATH_KIND:
        path_value = source.get("path")
        if not isinstance(path_value, str) or not path_value:
            raise ValueError("source.path must be a non-empty string")
        extra = set(source) - {"kind", "path"}
        if extra:
            raise ValueError(f"path source has unknown keys {sorted(extra)}")
        return _from_path(path_value)

    if kind == SYNTHETIC_KIND:
        if has_path:
            raise ValueError("synthetic source cannot include path")
        return _from_synthetic(source)

    raise ValueError(f"source kind must be {SYNTHETIC_KIND!r} or {PATH_KIND!r}")


def measure_metrics(samples: np.ndarray, sample_rate: int = TARGET_RATE) -> AudioMetrics:
    """Peak, RMS and hit loudness of a ``(frames, channels)`` float buffer."""

    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio.reshape(-1, 1)
    if audio.ndim != 2 or audio.shape[1] not in (1, 2):
        raise ValueError("samples must have shape (frames, 1) or (frames, 2)")
    frames = int(audio.shape[0])
    channels = int(audio.shape[1])
    if frames < 1:
        raise ValueError("audio has no frames")
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio**2)))
    loudness = measure_hit_loudness(audio, sample_rate)
    return AudioMetrics(
        frames=frames,
        channels=channels,
        sample_rate=sample_rate,
        duration_s=frames / sample_rate,
        peak=peak,
        rms=rms,
        loudness_db=None if loudness is None else float(loudness),
    )


def _from_path(path_text: str) -> ResolvedSource:
    path = Path(path_text)
    if not path.is_file():
        raise ValueError(f"source path does not exist: {path.name}")
    data = read_audio(path)
    prepared = prepare_audio(data, bit_depth=None)
    origin = {"kind": PATH_KIND, "path": str(path.resolve()), "name": path.name}
    return ResolvedSource(
        samples=prepared.samples,
        source_name=path.name,
        origin=origin,
        path=path.resolve(),
    )


def _from_synthetic(spec: Mapping[str, Any]) -> ResolvedSource:
    family = spec.get("family", DEFAULT_FAMILY)
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError(f"source family must be one of {sorted(FAMILIES)}")
    role = spec.get("role", DEFAULT_ROLE)
    if not isinstance(role, str) or role not in VOICES:
        raise ValueError(f"source role must be one of {list(VOICES)}")
    seed = spec.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("source seed must be an integer")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"source seed must be 0 to {MAX_SEED}")
    samples = render_voice(role, seed, family)
    name = f"{role}.wav"
    origin = {
        "kind": SYNTHETIC_KIND,
        "family": family,
        "role": role,
        "seed": seed,
        "name": name,
    }
    return ResolvedSource(samples=samples, source_name=name, origin=origin)


def _preview_pool_name(source_name: str, recipe: Recipe) -> str:
    tag = recipe.pool_tag
    if tag is None:
        return source_name
    path = Path(source_name)
    return f"{path.stem}-{tag}{path.suffix or '.wav'}"


__all__ = [
    "COMMIT_SCHEMA",
    "PREVIEW_SCHEMA",
    "SCHEMA_VERSION",
    "AudioMetrics",
    "RecipeCommit",
    "RecipePreview",
    "ResolvedSource",
    "commit_recipe",
    "measure_metrics",
    "parse_recipe",
    "preview_recipe",
    "resolve_source",
]
