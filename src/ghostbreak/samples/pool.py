"""Copy samples into a set's AUDIO pool as 44.1 kHz files.

The original paths are read-only. A SHA-256 manifest is taken before any
copy is written and checked after the batch, including when a later file
fails. Plain 44.1 kHz, 16- or 24-bit, mono or stereo PCM WAV (format tag 1)
and big-endian AIFF are copied byte for byte. ``WAVE_FORMAT_EXTENSIBLE`` and
AIFC (``NONE`` / ``sowt``) at that same rate and depth are rewritten as plain
PCM, with no resample and no dither. Everything else is converted and written
as WAV unless ``container="aiff"``.

Each result carries ``project_path``, the string a later ``project.work``
writer should put after ``PATH=``. It uses forward slashes and is relative
to the project folder. The pool must be the set's ``AUDIO`` folder or a
directory inside it, so a copy at ``AUDIO/kicks/kick.wav`` is
``../AUDIO/kicks/kick.wav``. This module does not write the project.

Repeated inputs are not collapsed. Each one is copied, and both results
carry the same ``source_sha256``. Which copy occupies a slot is the
writer's decision. Names in one batch are matched case-insensitively,
because a FAT32 card treats ``Kick.wav`` and ``kick.wav`` as one file.

A pool file from an earlier import is overwritten only by the same source.
A different source with that name is numbered (``kick-2.wav``), so projects
that already use the first copy keep their sound.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ghostbreak.samples.audio import (
    AudioInfo,
    UnsupportedAudio,
    encode_aiff,
    encode_wav,
    probe,
    read_audio,
)
from ghostbreak.samples.convert import convert_audio, prepare_audio, quantize_pcm
from ghostbreak.samples.manifest import (
    SourceRecord,
    build_manifest,
    verify_manifest,
)
from ghostbreak.samples.process import (
    ProcessingRecord,
    display_key,
    short_names as allocate_short_names,
)
from ghostbreak.samples.recipe import Recipe
from ghostbreak.samples.resample import TARGET_RATE

_CONTAINERS = ("wav", "aiff")


@dataclass(frozen=True)
class ImportedSample:
    """One pool copy and the facts the project writer needs.

    ``project_path`` is relative to the project folder, with forward
    slashes. ``pool_path`` is the copy that was written. ``source_name``
    is the source file's name only, with no directory. ``source_sha256``
    is the manifest digest of that source. The same digest on two results
    means the caller passed the same bytes twice; this module still writes
    both copies. ``processing`` records every opt-in step and parameter.
    """

    source_name: str
    source_sha256: str
    project_path: str
    pool_path: Path
    sample_rate: int
    bit_depth: int
    channels: int
    frames: int
    container: str
    byte_copied: bool
    dither_applied: bool
    gain: float
    dc_baseline_removed: tuple[float, ...]
    processing: ProcessingRecord = ProcessingRecord()


@dataclass(frozen=True)
class ImportResult:
    """Copies in input order, plus the source manifest that was verified."""

    samples: tuple[ImportedSample, ...]
    manifest: tuple[SourceRecord, ...]


def import_samples(
    sources: Sequence[str | Path],
    audio_pool: str | Path,
    *,
    bit_depth: int | None = None,
    container: str = "wav",
    dither_seed: int | None = None,
    trim_tail: bool = False,
    fold_mono: bool = False,
    report_leading_silence: bool = False,
    trim_leading: bool = False,
    short_names: bool = False,
    recipe: Recipe | None = None,
) -> ImportResult:
    """Import ``sources`` into ``audio_pool`` and return slot path info.

    ``bit_depth`` defaults to keeping 16- and 24-bit integer sources and
    writing float or wider integer sources as 24-bit. Pass 16 to dither
    24-bit and float material down to 16-bit. ``container`` selects the
    file written for converted audio. Compliant files are byte-copied in
    their original container either way. ``dither_seed`` makes a dithered
    batch repeatable; the default draws a fresh seed.

    Opt-in processing (``trim_tail``, ``fold_mono``, ``report_leading_silence``,
    ``trim_leading``, ``short_names``) defaults to off so existing callers keep
    byte-identical output. ``trim_leading`` requires ``report_leading_silence``.

    The flags are shorthand for a ``Recipe`` (``Recipe.from_flags``), and the
    import always runs through one. Pass ``recipe`` instead of the flags to
    supply it directly; combining ``recipe`` with any of the flags is an error.

    A recipe with a DSP op tags its pool files, ``kick.wav`` becoming
    ``kick-<slug>.wav`` (``Recipe.slug``), so outputs of different recipes
    never share a name. Flag-equivalent recipes add no tag, and with
    ``short_names`` the allocated stems are kept as they are (the display key
    has no room for a tag).
    """

    if container not in _CONTAINERS:
        raise ValueError("container must be 'wav' or 'aiff'")
    if bit_depth is not None and bit_depth not in (16, 24):
        raise ValueError("bit_depth must be 16 or 24")
    flags_given = (
        trim_tail or fold_mono or report_leading_silence or trim_leading or short_names
    )
    if recipe is not None:
        if not isinstance(recipe, Recipe):
            raise TypeError("recipe must be a Recipe")
        if flags_given:
            raise ValueError("pass either recipe or the processing flags, not both")
    else:
        recipe = Recipe.from_flags(
            trim_tail=trim_tail,
            fold_mono=fold_mono,
            report_leading_silence=report_leading_silence,
            trim_leading=trim_leading,
            short_names=short_names,
        )

    pool = Path(audio_pool)
    if pool.exists() and not pool.is_dir():
        raise NotADirectoryError(pool)
    if _audio_tail(pool) is None and _audio_tail(pool.resolve()) is None:
        raise ValueError(
            "audio pool must be the set's AUDIO folder, or a folder inside it"
        )
    pool.mkdir(parents=True, exist_ok=True)

    source_paths = [Path(source) for source in sources]
    manifest = build_manifest(source_paths)
    by_path = {record.path: record for record in manifest}
    forbidden = set(by_path)
    rng = np.random.default_rng(dither_seed)
    used_names: set[str] = set()
    planned_names = _plan_names(source_paths, recipe.short_names)
    imported: list[ImportedSample] = []
    try:
        for index, source in enumerate(source_paths):
            record = by_path[source.resolve()]
            imported.append(
                _import_one(
                    source,
                    pool,
                    forbidden,
                    used_names,
                    bit_depth,
                    container,
                    rng,
                    record.sha256,
                    recipe,
                    planned_names[index] if planned_names is not None else None,
                )
            )
    finally:
        verify_manifest(manifest)
    return ImportResult(samples=tuple(imported), manifest=manifest)


def _import_one(
    source: Path,
    pool: Path,
    forbidden: set[Path],
    used_names: set[str],
    bit_depth: int | None,
    container: str,
    rng: np.random.Generator,
    source_sha256: str,
    recipe: Recipe,
    planned_stem: str | None,
) -> ImportedSample:
    info = probe(source)
    if info.frames < 1:
        raise UnsupportedAudio(f"{source.name} has no audio frames")
    if info.channels not in (1, 2):
        raise UnsupportedAudio(
            f"{source.name}: {info.channels} channels; the Octatrack takes mono or stereo"
        )
    if not recipe.mutates_audio and _can_byte_copy(info, bit_depth):
        suffix = source.suffix or f".{info.container}"
        filename = _pool_filename(source.name, suffix, planned_stem, recipe)
        destination = pool / _allocate_name(
            filename, pool, used_names, forbidden, source, recipe
        )
        _atomic_write(destination, _read_bytes(source))
        processing = _measure_only_processing(source, info, recipe, destination.name)
        return _result(
            source=source,
            source_sha256=source_sha256,
            destination=destination,
            pool=pool,
            sample_rate=TARGET_RATE,
            bit_depth=info.bits,
            channels=info.channels,
            frames=info.frames,
            container=info.container,
            byte_copied=True,
            dither_applied=False,
            gain=1.0,
            dc_baseline_removed=tuple(0.0 for _ in range(info.channels)),
            processing=processing,
        )
    if not recipe.mutates_audio and _can_repack(info, bit_depth):
        return _repack(
            source,
            info,
            pool,
            forbidden,
            used_names,
            container,
            source_sha256,
            recipe,
            planned_stem,
        )

    data = read_audio(source)
    suffix = ".wav" if container == "wav" else ".aiff"
    filename = _pool_filename(f"{source.stem}{suffix}", suffix, planned_stem, recipe)
    destination = pool / _allocate_name(
        filename, pool, used_names, forbidden, source, recipe
    )

    if recipe.mutates_audio:
        prepared = prepare_audio(data, bit_depth=bit_depth)
        samples, processing = recipe.apply(
            prepared.samples,
            source_name=source.name,
            pool_name=destination.name,
        )
        pcm = quantize_pcm(
            samples,
            prepared.bit_depth,
            dither=prepared.dither,
            rng=rng,
        )
        bit_depth_out = prepared.bit_depth
        dither_applied = prepared.dither
        gain = prepared.gain
        dc_removed = prepared.dc_baseline_removed
    else:
        converted = convert_audio(data, bit_depth=bit_depth, rng=rng)
        pcm = converted.pcm
        processing = recipe.describe_unmodified(
            lambda: _pcm_to_float(converted.pcm, converted.bit_depth),
            source_name=source.name,
            pool_name=destination.name,
        )
        bit_depth_out = converted.bit_depth
        dither_applied = converted.dither_applied
        gain = converted.gain
        dc_removed = converted.dc_baseline_removed

    if container == "wav":
        payload = encode_wav(pcm, TARGET_RATE, bit_depth_out)
    else:
        payload = encode_aiff(pcm, TARGET_RATE, bit_depth_out)
    _atomic_write(destination, payload)
    return _result(
        source=source,
        source_sha256=source_sha256,
        destination=destination,
        pool=pool,
        sample_rate=TARGET_RATE,
        bit_depth=bit_depth_out,
        channels=int(pcm.shape[1]),
        frames=int(pcm.shape[0]),
        container=container,
        byte_copied=False,
        dither_applied=dither_applied,
        gain=gain,
        dc_baseline_removed=dc_removed,
        processing=processing,
    )


def _repack(
    source: Path,
    info: AudioInfo,
    pool: Path,
    forbidden: set[Path],
    used_names: set[str],
    container: str,
    source_sha256: str,
    recipe: Recipe,
    planned_stem: str | None,
) -> ImportedSample:
    """Rewrite extensible WAV or AIFC as plain PCM. Samples are not filtered."""

    data = read_audio(source)
    # 16- and 24-bit integer codes survive a float64 round trip exactly.
    # Dither stays off: nothing about the precision changed.
    pcm = quantize_pcm(
        data.samples, info.bits, dither=False, rng=np.random.default_rng(0)
    )
    suffix = ".wav" if container == "wav" else ".aiff"
    filename = _pool_filename(f"{source.stem}{suffix}", suffix, planned_stem, recipe)
    destination = pool / _allocate_name(
        filename, pool, used_names, forbidden, source, recipe
    )
    if container == "wav":
        payload = encode_wav(pcm, TARGET_RATE, info.bits)
    else:
        payload = encode_aiff(pcm, TARGET_RATE, info.bits)
    _atomic_write(destination, payload)
    processing = _measure_only_processing(source, info, recipe, destination.name)
    return _result(
        source=source,
        source_sha256=source_sha256,
        destination=destination,
        pool=pool,
        sample_rate=TARGET_RATE,
        bit_depth=info.bits,
        channels=info.channels,
        frames=info.frames,
        container=container,
        byte_copied=False,
        dither_applied=False,
        gain=1.0,
        dc_baseline_removed=tuple(0.0 for _ in range(info.channels)),
        processing=processing,
    )


def _plan_names(
    source_paths: Sequence[Path], enabled: bool
) -> tuple[str, ...] | None:
    if not enabled:
        return None
    return allocate_short_names([path.name for path in source_paths])


def _pool_filename(
    fallback: str,
    suffix: str,
    planned_stem: str | None,
    recipe: Recipe,
) -> str:
    if recipe.short_names and planned_stem is not None:
        return f"{planned_stem}{suffix}"
    tag = recipe.pool_tag
    if tag is None:
        return fallback
    name = Path(fallback)
    return f"{name.stem}-{tag}{name.suffix}"


def _measure_only_processing(
    source: Path,
    info: AudioInfo,
    recipe: Recipe,
    pool_name: str,
) -> ProcessingRecord:
    """Record report-only / naming steps without rewriting audio bytes."""

    if recipe.report_leading_silence and info.sample_rate != TARGET_RATE:
        # Report runs after conversion on the mutating path; byte-copy files
        # are already 44.1 kHz, so this branch is defensive only.
        recipe = recipe.without_leading_silence()
    return recipe.describe_unmodified(
        lambda: read_audio(source).samples,
        source_name=source.name,
        pool_name=pool_name,
    )


def _pcm_to_float(pcm: np.ndarray, bit_depth: int) -> np.ndarray:
    scale = float(2 ** (bit_depth - 1))
    return np.asarray(pcm, dtype=np.float64) / scale


def _is_native_pcm(info: AudioInfo, bit_depth: int | None) -> bool:
    """44.1 kHz, 16- or 24-bit, mono or stereo, at the requested depth."""

    return (
        info.sample_rate == TARGET_RATE
        and info.sample_format == "pcm"
        and info.bits in (16, 24)
        and info.channels in (1, 2)
        and (bit_depth is None or bit_depth == info.bits)
    )


def _can_byte_copy(info: AudioInfo, bit_depth: int | None) -> bool:
    """True when the file is already plain WAV or AIFF and must not be touched."""

    return info.plain_pcm and _is_native_pcm(info, bit_depth)


def _can_repack(info: AudioInfo, bit_depth: int | None) -> bool:
    """True for extensible WAV or AIFC that can be rewritten without converting."""

    return (not info.plain_pcm) and _is_native_pcm(info, bit_depth)


def _result(
    *,
    source: Path,
    source_sha256: str,
    destination: Path,
    pool: Path,
    sample_rate: int,
    bit_depth: int,
    channels: int,
    frames: int,
    container: str,
    byte_copied: bool,
    dither_applied: bool,
    gain: float,
    dc_baseline_removed: tuple[float, ...],
    processing: ProcessingRecord = ProcessingRecord(),
) -> ImportedSample:
    project_path = _project_path(pool, destination.name)
    return ImportedSample(
        source_name=source.name,
        source_sha256=source_sha256,
        project_path=project_path,
        pool_path=destination,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        channels=channels,
        frames=frames,
        container=container,
        byte_copied=byte_copied,
        dither_applied=dither_applied,
        gain=gain,
        dc_baseline_removed=dc_baseline_removed,
        processing=processing,
    )


def _project_path(pool: Path, filename: str) -> str:
    """``../AUDIO/...`` from the project folder to this pool file.

    ``Path('.')`` is resolved first, so a pool opened from inside ``AUDIO``
    does not produce an empty segment. A subdirectory such as ``AUDIO/kicks``
    keeps the ``AUDIO`` prefix. A pool that is not under a directory named
    ``AUDIO`` is refused rather than given a path the project file cannot use.
    """

    relative = _audio_tail(pool)
    if relative is None:
        relative = _audio_tail(pool.resolve())
    if relative is None:
        raise ValueError(
            "audio pool must be the set's AUDIO folder, or a folder inside it"
        )
    project_path = "../" + "/".join((*relative, filename))
    if "\\" in project_path or "//" in project_path or not filename:
        raise RuntimeError("pool path contained a backslash or an empty segment")
    return project_path


def _audio_tail(pool: Path) -> tuple[str, ...] | None:
    """Folders from the set's ``AUDIO`` root down to ``pool``.

    Several folders can be named ``audio``. The root is the innermost one
    spelled ``AUDIO``, as the Octatrack writes it, or the innermost in any
    case when none is. If its parent is also named ``audio``, the parent is
    the root and the folder is nested in it.
    """

    parts = (pool.resolve() if ".." in pool.parts else pool.absolute()).parts
    named = [i for i, part in enumerate(parts) if part.casefold() == "audio"]
    if not named:
        return None
    root = max((i for i in named if parts[i] == "AUDIO"), default=named[-1])
    while root - 1 in named:
        root -= 1
    return ("AUDIO",) + parts[root + 1 :]


def _allocate_name(
    filename: str,
    pool: Path,
    used_names: set[str],
    forbidden: set[Path],
    source: Path,
    recipe: Recipe,
) -> str:
    """Return a pool name for ``source`` that replaces no other sample.

    The names tried are ``filename``, then ``-2``, ``-3`` and so on. One that
    is already on disk is reused only when it holds a copy of ``source``.
    """

    if "/" in filename or "\\" in filename or not filename or filename in (".", ".."):
        raise UnsupportedAudio("source file name cannot be used in the audio pool")
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    if not stem:
        raise UnsupportedAudio("source file name cannot be used in the audio pool")
    on_disk = _existing_names(pool)
    holds_copy = _copy_check(source, recipe)
    used_keys = {display_key(Path(name).stem) for name in used_names}
    number = 1
    while number < 10_000:
        candidate = filename if number == 1 else f"{stem}-{number}{suffix}"
        folded = candidate.casefold()
        destination = (pool / candidate).resolve()
        occupied = on_disk.get(folded)
        # A number changes the end of a short name, which the display key shows.
        key_taken = (
            recipe.short_names
            and number > 1
            and display_key(Path(folded).stem) in used_keys
        )
        if (
            folded not in used_names
            and destination not in forbidden
            and not key_taken
            and (
                occupied is None
                or (occupied == candidate and holds_copy(pool / candidate))
            )
        ):
            used_names.add(folded)
            return candidate
        number += 1
    raise UnsupportedAudio(f"no free name in the pool for {filename}")


def _copy_check(source: Path, recipe: Recipe) -> Callable[[Path], bool]:
    """Return a test for "this pool file was imported from ``source``".

    The pool keeps no record of its sources, so the audio is compared. A byte
    copy equals the source. A converted copy equals the source converted again
    at the copy's bit depth, with this recipe or any set of the import flags,
    since flags add no name tag. Dither moves a sample by at most 1 LSB.
    """

    @cache
    def conversions(bits: int) -> list[tuple[np.ndarray, int]]:
        data = read_audio(source)
        prepared = prepare_audio(data, bit_depth=bits)
        recipes = [recipe] + [
            Recipe.from_flags(
                trim_tail=tail,
                fold_mono=fold,
                report_leading_silence=lead,
                trim_leading=lead,
            )
            for tail, fold, lead in product((False, True), repeat=3)
        ]
        limit = 1 if prepared.dither else 0
        versions: list[tuple[np.ndarray, int]] = []
        for option in recipes:
            try:
                samples, _ = option.apply(
                    prepared.samples, source_name=source.name, pool_name=None
                )
            except ValueError:
                continue  # An op that refuses this audio never made a copy of it.
            versions.append((_to_pcm(samples, bits), limit))
        if _is_native_pcm(data.info, bits):
            # Repacked without conversion.
            versions.append((_to_pcm(data.samples, bits), 0))
        return versions

    def holds_copy(path: Path) -> bool:
        if _read_bytes(path) == _read_bytes(source):
            return True
        try:
            existing = read_audio(path)
        except UnsupportedAudio:
            return False
        if not _is_native_pcm(existing.info, None):
            return False
        pcm = _to_pcm(existing.samples, existing.info.bits)
        return any(
            pcm.shape == other.shape
            and int(np.max(np.abs(pcm - other), initial=0)) <= limit
            for other, limit in conversions(existing.info.bits)
        )

    return holds_copy


def _to_pcm(samples: np.ndarray, bits: int) -> np.ndarray:
    """Undithered integer codes, wide enough to subtract."""

    return quantize_pcm(
        samples, bits, dither=False, rng=np.random.default_rng(0)
    ).astype(np.int32)


def _existing_names(pool: Path) -> dict[str, str]:
    """Map case-folded file names already in the pool to the name on disk."""

    if not pool.is_dir():
        return {}
    found: dict[str, str] = {}
    for entry in pool.iterdir():
        if entry.is_file():
            found.setdefault(entry.name.casefold(), entry.name)
    return found


def _read_bytes(path: Path) -> bytes:
    with path.open("rb") as handle:
        return handle.read()


def _atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.parent / f".{path.name}.{os.getpid()}.partial"
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
