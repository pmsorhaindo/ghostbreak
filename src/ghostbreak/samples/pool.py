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
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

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
    fold_mono as fold_mono_audio,
    report_leading_silence,
    short_names as allocate_short_names,
    trim_tail as trim_tail_audio,
)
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
    """

    if container not in _CONTAINERS:
        raise ValueError("container must be 'wav' or 'aiff'")
    if bit_depth is not None and bit_depth not in (16, 24):
        raise ValueError("bit_depth must be 16 or 24")
    if trim_leading and not report_leading_silence:
        raise ValueError("trim_leading requires report_leading_silence")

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
    options = _ImportOptions(
        trim_tail=trim_tail,
        fold_mono=fold_mono,
        report_leading_silence=report_leading_silence,
        trim_leading=trim_leading,
        short_names=short_names,
    )
    planned_names = _plan_names(source_paths, short_names)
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
                    options,
                    planned_names[index] if planned_names is not None else None,
                )
            )
    finally:
        verify_manifest(manifest)
    return ImportResult(samples=tuple(imported), manifest=manifest)


@dataclass(frozen=True)
class _ImportOptions:
    trim_tail: bool = False
    fold_mono: bool = False
    report_leading_silence: bool = False
    trim_leading: bool = False
    short_names: bool = False

    @property
    def mutates_audio(self) -> bool:
        return self.trim_tail or self.fold_mono or self.trim_leading


def _import_one(
    source: Path,
    pool: Path,
    forbidden: set[Path],
    used_names: set[str],
    bit_depth: int | None,
    container: str,
    rng: np.random.Generator,
    source_sha256: str,
    options: _ImportOptions,
    planned_stem: str | None,
) -> ImportedSample:
    info = probe(source)
    if info.frames < 1:
        raise UnsupportedAudio(f"{source.name} has no audio frames")
    if info.channels not in (1, 2):
        raise UnsupportedAudio(
            f"{source.name}: {info.channels} channels; the Octatrack takes mono or stereo"
        )
    if not options.mutates_audio and _can_byte_copy(info, bit_depth):
        filename = _pool_filename(source.name, source.suffix, planned_stem, options)
        destination = pool / _allocate_name(filename, pool, used_names, forbidden)
        _atomic_write(destination, _read_bytes(source))
        processing = _measure_only_processing(source, info, options, destination.name)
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
    if not options.mutates_audio and _can_repack(info, bit_depth):
        return _repack(
            source,
            info,
            pool,
            forbidden,
            used_names,
            container,
            source_sha256,
            options,
            planned_stem,
        )

    data = read_audio(source)
    suffix = ".wav" if container == "wav" else ".aiff"
    filename = _pool_filename(f"{source.stem}{suffix}", suffix, planned_stem, options)
    destination = pool / _allocate_name(filename, pool, used_names, forbidden)

    if options.mutates_audio:
        prepared = prepare_audio(data, bit_depth=bit_depth)
        samples, processing = _apply_options(
            prepared.samples,
            options,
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
        processing = _silence_report_from_samples(
            _pcm_to_float(converted.pcm, converted.bit_depth),
            options,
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
    options: _ImportOptions,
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
    filename = _pool_filename(f"{source.stem}{suffix}", suffix, planned_stem, options)
    destination = pool / _allocate_name(filename, pool, used_names, forbidden)
    if container == "wav":
        payload = encode_wav(pcm, TARGET_RATE, info.bits)
    else:
        payload = encode_aiff(pcm, TARGET_RATE, info.bits)
    _atomic_write(destination, payload)
    processing = _measure_only_processing(source, info, options, destination.name)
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
    options: _ImportOptions,
) -> str:
    if options.short_names and planned_stem is not None:
        ext = suffix if suffix.startswith(".") else f".{suffix.lstrip('.')}"
        if not ext or ext == ".":
            ext = Path(fallback).suffix or ".wav"
        return f"{planned_stem}{ext}"
    return fallback


def _measure_only_processing(
    source: Path,
    info: AudioInfo,
    options: _ImportOptions,
    pool_name: str,
) -> ProcessingRecord:
    """Record report-only / naming steps without rewriting audio bytes."""

    record = ProcessingRecord(source_name=source.name)
    if options.short_names:
        stem = Path(pool_name).stem
        record = replace(
            record,
            short_names=True,
            display_key=display_key(stem),
            source_name=source.name,
        )
    if not options.report_leading_silence:
        return record
    if info.sample_rate != TARGET_RATE:
        # Report runs after conversion on the mutating path; byte-copy files
        # are already 44.1 kHz, so this branch is defensive only.
        return record
    data = read_audio(source)
    leading = report_leading_silence(data.samples, TARGET_RATE, trim_leading=False)
    return replace(
        record,
        report_leading_silence=True,
        leading_silence_ms=leading.leading_silence_ms,
        leading_silence_frames=leading.leading_silence_frames,
        onset_ms=leading.onset_ms,
        onset_frame=leading.onset_frame,
        trim_leading=False,
        leading_trimmed=False,
    )


def _apply_options(
    samples: np.ndarray,
    options: _ImportOptions,
    *,
    source_name: str,
    pool_name: str | None,
) -> tuple[np.ndarray, ProcessingRecord]:
    audio = np.asarray(samples, dtype=np.float64)
    record = ProcessingRecord(source_name=source_name)

    if options.report_leading_silence or options.trim_leading:
        leading = report_leading_silence(
            audio, TARGET_RATE, trim_leading=options.trim_leading
        )
        audio = leading.samples
        record = replace(
            record,
            report_leading_silence=True,
            leading_silence_ms=leading.leading_silence_ms,
            leading_silence_frames=leading.leading_silence_frames,
            onset_ms=leading.onset_ms,
            onset_frame=leading.onset_frame,
            trim_leading=options.trim_leading,
            leading_trimmed=leading.trimmed,
        )

    if options.trim_tail:
        trimmed = trim_tail_audio(audio, TARGET_RATE)
        audio = trimmed.samples
        record = replace(
            record,
            trim_tail=True,
            trim_frame=trimmed.trim_frame,
            fade_length_frames=trimmed.fade_length_frames,
            noise_floor_db=trimmed.noise_floor_db,
        )

    if options.fold_mono:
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

    if options.short_names and pool_name is not None:
        stem = Path(pool_name).stem
        record = replace(
            record,
            short_names=True,
            display_key=display_key(stem),
            source_name=source_name,
        )
    return audio, record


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


def _silence_report_from_samples(
    samples: np.ndarray,
    options: _ImportOptions,
    *,
    source_name: str,
    pool_name: str,
) -> ProcessingRecord:
    """Attach report-only / naming fields after a non-mutating conversion."""

    record = ProcessingRecord(source_name=source_name)
    if options.short_names:
        stem = Path(pool_name).stem
        record = replace(
            record,
            short_names=True,
            display_key=display_key(stem),
            source_name=source_name,
        )
    if not options.report_leading_silence:
        return record
    leading = report_leading_silence(samples, TARGET_RATE, trim_leading=False)
    return replace(
        record,
        report_leading_silence=True,
        leading_silence_ms=leading.leading_silence_ms,
        leading_silence_frames=leading.leading_silence_frames,
        onset_ms=leading.onset_ms,
        onset_frame=leading.onset_frame,
        trim_leading=False,
        leading_trimmed=False,
    )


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
    parts = pool.parts
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].casefold() == "audio":
            return ("AUDIO",) + parts[index + 1 :]
    return None


def _allocate_name(
    filename: str,
    pool: Path,
    used_names: set[str],
    forbidden: set[Path],
) -> str:
    if "/" in filename or "\\" in filename or not filename or filename in (".", ".."):
        raise UnsupportedAudio("source file name cannot be used in the audio pool")
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    if not stem:
        raise UnsupportedAudio("source file name cannot be used in the audio pool")
    on_disk = _existing_names(pool)
    number = 1
    while number < 10_000:
        candidate = filename if number == 1 else f"{stem}-{number}{suffix}"
        folded = candidate.casefold()
        destination = (pool / candidate).resolve()
        occupied = on_disk.get(folded)
        different_case = occupied is not None and occupied != candidate
        if folded not in used_names and destination not in forbidden and not different_case:
            used_names.add(folded)
            return candidate
        number += 1
    raise UnsupportedAudio(f"no free name in the pool for {filename}")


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
