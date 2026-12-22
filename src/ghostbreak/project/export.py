"""Export PatternDocuments to an Octatrack project using the unified lock writer (#107).

:func:`export_project` writes 1–16 ``PatternDocument`` objects into bank A of a
new set inside ``card_folder``, applying step locks through
:func:`~ghostbreak.project.plocks.apply_locks` and validating the written set
with :func:`~ghostbreak.project.preflight.check_set`.

By default only AMP VOL (index 15) and Flex sample locks (index 31) are
allowed, matching every other bank writer. Opting into inferred or unknown
locks via ``allow_locks`` writes those bytes and marks them as preview-only in
the returned summary and warnings.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ghostbreak.audition.pattern_render import (
    BIT_DEPTH,
    FULL_TRACK_ROLES,
    encode_render,
    synthetic_kit,
)
from ghostbreak.audition.render import SAMPLE_RATE
from ghostbreak.kits.stored import load_stored_kit
from ghostbreak.project.bank import (
    AMP_VOL_INDEX,
    LENGTH_64,
    assign_flex,
    new_bank,
    seal_bank,
    set_four_bar_scale,
    set_pattern_scale,
    set_sample_trig,
)
from ghostbreak.project.bankwrite import MODWERK_OS_VERSION
from ghostbreak.project.card import CardWriteError, WrittenSet, _write_set
from ghostbreak.project.custom_bank import (
    BANK_SLOTS,
    FILL,
    MAX_BPM,
    MIN_BPM,
    NOT_FILL,
    Pattern,
)
from ghostbreak.project.kitbanks import (
    DEFAULT_FLEX_RAM_MB,
    HARDWARE_PENDING_LOCKS,
    _estimate_imported_size,
    check_pre_import_budgets,
)
from ghostbreak.project.lockregistry import (
    DEFAULT_ALLOWED_LOCKS,
    LOCK_ENTRIES_BY_INDEX,
    AllowedLocks,
    resolve_allowed_locks,
)
from ghostbreak.project.lockspec import SAMPLE_LOCK_INDEX
from ghostbreak.project.microtiming import set_micro_offset
from ghostbreak.project.plocks import apply_locks
from ghostbreak.project.preflight import (
    CONDITIONAL_TRIGS_PENDING,
    Expectations,
    Report,
    check_set,
)
from ghostbreak.samples import ImportedSample, import_samples

_DITHER_SEED = 0


@dataclass(frozen=True)
class ExportedProject:
    """Result of :func:`export_project`."""

    written: WrittenSet
    report: Report
    bpm: int
    patterns: int
    steps: int
    micro_timing: bool
    allowed_locks: frozenset[int]
    locks_written: int
    written_lock_indices: frozenset[int]
    preview_only_lock_indices: frozenset[int]
    warnings: tuple[str, ...] = ()

    @property
    def preview_only(self) -> bool:
        """True when any non-default inferred or unknown lock byte was written."""

        return bool(self.preview_only_lock_indices - DEFAULT_ALLOWED_LOCKS)

    def to_dict(self) -> dict[str, Any]:
        return {
            "exported": True,
            "set_dir": str(self.written.set_dir),
            "project_dir": str(self.written.project_dir),
            "bpm": self.bpm,
            "patterns": self.patterns,
            "steps": self.steps,
            "samples": len(self.written.samples),
            "bank_checksum": self.written.bank_checksums[0],
            "micro_timing": self.micro_timing,
            "allowed_locks": sorted(self.allowed_locks),
            "locks_written": self.locks_written,
            "written_locks": [
                LOCK_ENTRIES_BY_INDEX[idx].key for idx in sorted(self.written_lock_indices)
            ],
            "preview_only": self.preview_only,
            "preview_only_locks": [
                LOCK_ENTRIES_BY_INDEX[idx].key
                for idx in sorted(self.preview_only_lock_indices)
            ],
            "warnings": list(self.warnings),
            "preflight": {
                "passed": self.report.passed,
                "listing": "failed" if self.report.listing else "passed",
                "project": "failed" if self.report.project else "passed",
                "parent": "pending",
                "files": len(self.report.hashes),
                "observed_locks": [
                    LOCK_ENTRIES_BY_INDEX[idx].key
                    for idx in sorted(self.report.observed_locks)
                ],
                "preview_only_locks": [
                    LOCK_ENTRIES_BY_INDEX[idx].key
                    for idx in self.report.preview_only_locks
                ],
            },
        }


def _all_steps(pattern: Pattern) -> list[tuple[int, Any]]:
    return [(track.index, step) for track in pattern.tracks for step in track.steps]


def _active_steps(pattern: Pattern) -> list[tuple[int, Any]]:
    return [
        (track.index, step)
        for track in pattern.tracks
        for step in track.steps
        if step.plays()
    ]


def _validate_patterns(
    docs: Sequence[Pattern],
    *,
    bpm: int | None,
    micro_timing: bool,
    allowed: frozenset[int],
    voiced_tracks: set[int],
    max_slot: int,
) -> tuple[int, int, bool, bool, tuple[int, ...]]:
    if not 1 <= len(docs) <= BANK_SLOTS:
        raise ValueError(f"a project needs 1 to {BANK_SLOTS} patterns, got {len(docs)}")
    if not isinstance(micro_timing, bool):
        raise TypeError("micro_timing must be a bool")

    steps = docs[0].length
    if any(doc.length != steps for doc in docs):
        raise ValueError("all patterns in an export must have the same length")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= LENGTH_64:
        raise ValueError("pattern length must be 1 to 64")

    tempo = docs[0].bpm_hint if bpm is None else bpm
    if isinstance(tempo, bool) or not isinstance(tempo, int):
        raise TypeError("bpm must be an integer")
    if not MIN_BPM <= tempo <= MAX_BPM:
        raise ValueError(f"bpm must be {MIN_BPM} to {MAX_BPM}")

    has_micro_offsets = False
    has_fill_conditions = False
    omitted_tracks: set[int] = set()
    # Validate all locks and micro-timing on a scratch bank before touching disk.
    scratch = new_bank(tempo, sealed=False)
    for index, doc in enumerate(docs):
        all_steps = _all_steps(doc)
        seen_all: set[tuple[int, int]] = set()
        for track, step in all_steps:
            if step.trig_count != 1:
                raise ValueError(
                    f"pattern {index + 1} track {track + 1} step {step.step} "
                    f"has trig_count={step.trig_count}; trig counts are not written"
                )
            if step.slice is not None:
                raise ValueError(
                    f"pattern {index + 1} track {track + 1} step {step.step} "
                    f"has slice={step.slice}; slices are not written"
                )
            if step.trig_condition not in (None, FILL, NOT_FILL):
                raise ValueError(
                    f"pattern {index + 1} track {track + 1} step {step.step} "
                    f"has trig_condition {step.trig_condition!r} with no safe equivalent; "
                    f"{CONDITIONAL_TRIGS_PENDING}"
                )
            if step.trig_condition in (FILL, NOT_FILL):
                has_fill_conditions = True
            pos = (track, step.step)
            if pos in seen_all:
                raise ValueError(
                    f"pattern {index + 1} track {track + 1} step {step.step} has stacked trigs"
                )
            seen_all.add(pos)

        active = _active_steps(doc)
        sounding = {track for track, _ in active if track in voiced_tracks}
        omitted_tracks.update(track for track, _ in active if track not in voiced_tracks)
        if not {0, 1, 2} <= sounding:
            raise ValueError(
                f"pattern {index + 1} needs kick, snare and hat trigs on voiced tracks"
            )
        seen_positions: set[tuple[int, int]] = set()
        for track, step in active:
            if track not in voiced_tracks:
                continue
            pos = (track, step.step)
            seen_positions.add(pos)
            set_sample_trig(scratch, index, track, step.step)
            if step.sample_lock is not None and step.sample_lock > max_slot:
                raise ValueError(
                    f"pattern {index + 1} track {track + 1} step {step.step} "
                    f"sample_lock {step.sample_lock:03} exceeds available Flex slots (1–{max_slot})"
                )
        if micro_timing:
            offsets = {
                key: ticks for key, ticks in doc.offsets().items() if key in seen_positions
            }
            if any(
                (step == 1 and ticks < 0) or (step == steps and ticks > 0)
                for (_, step), ticks in offsets.items()
            ):
                raise ValueError(
                    "step 1 cannot play early and the last step cannot play late"
                )
            if offsets:
                has_micro_offsets = True
        apply_locks(scratch, index, doc, allow=allowed, tracks=voiced_tracks)
    return (
        tempo,
        steps,
        has_micro_offsets,
        has_fill_conditions,
        tuple(sorted(omitted_tracks)),
    )


def _write_synthetic_voices(
    voices: Mapping[int, np.ndarray],
    used_tracks: Sequence[int],
    audio_dir: Path,
) -> tuple[ImportedSample, ...]:
    """Encode synthetic voices straight into the set's ``AUDIO`` folder."""

    samples: list[ImportedSample] = []
    for track in used_tracks:
        raw = voices[track]
        stereo = np.column_stack((raw, raw)) if raw.ndim == 1 else raw
        wav_bytes = encode_render(stereo)
        filename = f"t{track + 1}_voice.wav"
        destination = audio_dir / filename
        destination.write_bytes(wav_bytes)
        samples.append(
            ImportedSample(
                source_name=filename,
                source_sha256=hashlib.sha256(wav_bytes).hexdigest(),
                project_path=f"../AUDIO/{filename}",
                pool_path=destination,
                sample_rate=SAMPLE_RATE,
                bit_depth=BIT_DEPTH,
                channels=2,
                frames=int(stereo.shape[0]),
                container="wav",
                byte_copied=True,
                dither_applied=False,
                gain=1.0,
                dc_baseline_removed=(0.0, 0.0),
            )
        )
    return tuple(samples)


def export_project(
    patterns: Sequence[Pattern],
    card_folder: str | Path,
    set_name: str,
    project_name: str,
    *,
    kit: Mapping[str, Any] | None = None,
    kit_dir: str | Path | None = None,
    bpm: int | None = None,
    micro_timing: bool = False,
    allow_locks: AllowedLocks | None = None,
    os_version: str = MODWERK_OS_VERSION,
    flex_ram_budget_mb: float = DEFAULT_FLEX_RAM_MB,
) -> ExportedProject:
    """Write ``patterns`` to bank A of a new Octatrack set and preflight it.

    ``kit`` is a synthetic kit spec (see :func:`synthetic_kit`); ``kit_dir`` is
    a stored kit folder (:func:`load_stored_kit`). Give at most one of the two;
    omitting both uses the default synthetic kit.

    ``allow_locks`` controls which p-lock indices may be written through
    :func:`~ghostbreak.project.plocks.apply_locks` and checked by
    :func:`~ghostbreak.project.preflight.check_set`. Leaving it ``None`` keeps
    the default policy (AMP VOL at 15 and Flex sample locks at 31); supplying
    an explicit allowlist replaces that default.
    """

    if kit is not None and kit_dir is not None:
        raise ValueError("give either kit or kit_dir, not both")
    docs = tuple(patterns)
    allowed = resolve_allowed_locks(allow_locks)

    synthetic_voices: dict[int, np.ndarray] | None = None
    ordered_sources: list[Path] = []
    used_tracks: list[int] = []
    track_slots: dict[int, int] = {}

    if kit_dir is not None:
        stored = load_stored_kit(kit_dir)
        card_resolved = Path(card_folder).resolve()
        if card_resolved.is_relative_to(stored.folder.parent):
            raise CardWriteError("the card folder must be outside the kit library")
        track_files = stored.track_files()
        used_tracks = sorted(
            {
                track
                for doc in docs
                for track, _ in _active_steps(doc)
                if track in track_files
            }
        )
        for track in used_tracks:
            path = track_files[track]
            if path not in ordered_sources:
                ordered_sources.append(path)
            track_slots[track] = ordered_sources.index(path) + 1
        max_slot = len(ordered_sources)
    else:
        synthetic_voices = synthetic_kit(kit, default_roles=FULL_TRACK_ROLES)
        used_tracks = sorted(
            {
                track
                for doc in docs
                for track, _ in _active_steps(doc)
                if track in synthetic_voices
            }
        )
        track_slots = {track: slot for slot, track in enumerate(used_tracks, start=1)}
        max_slot = len(used_tracks)

    (
        tempo,
        steps,
        has_micro_offsets,
        has_fill_conditions,
        omitted_tracks,
    ) = _validate_patterns(
        docs,
        bpm=bpm,
        micro_timing=micro_timing,
        allowed=allowed,
        voiced_tracks=set(track_slots),
        max_slot=max_slot,
    )
    if synthetic_voices is not None:
        frame_channels = [(int(synthetic_voices[t].shape[0]), 2) for t in used_tracks]
        check_pre_import_budgets(
            len(used_tracks), frame_channels, budget_mb=flex_ram_budget_mb
        )
    else:
        check_pre_import_budgets(
            len(ordered_sources),
            [_estimate_imported_size(path) for path in ordered_sources],
            budget_mb=flex_ram_budget_mb,
        )

    locks_written = 0
    written_indices: set[int] = set()
    preview_only_indices: set[int] = set()

    def prepare(audio_dir: Path) -> tuple[tuple[ImportedSample, ...], bytes]:
        nonlocal locks_written
        if synthetic_voices is not None:
            imported_samples = _write_synthetic_voices(
                synthetic_voices, used_tracks, audio_dir
            )
        else:
            imported_samples = import_samples(
                ordered_sources, audio_dir, container="wav", dither_seed=_DITHER_SEED
            ).samples
        bank = new_bank(tempo, sealed=False)
        for index, doc in enumerate(docs):
            if steps == LENGTH_64:
                set_four_bar_scale(bank, index)
            else:
                set_pattern_scale(bank, index, length=steps)
            active = [
                (track, step)
                for track, step in _active_steps(doc)
                if track in track_slots
            ]
            written_keys = {(track, step.step) for track, step in active}
            offsets = (
                {k: v for k, v in doc.offsets().items() if k in written_keys}
                if micro_timing
                else {}
            )
            for track, step in active:
                set_sample_trig(bank, index, track, step.step)
                if ticks := offsets.get((track, step.step)):
                    set_micro_offset(bank, index, track, step.step, ticks)
            summary = apply_locks(
                bank, index, doc, allow=allowed, tracks=track_slots
            )
            locks_written += summary.written
            written_indices.update(summary.indices)
            preview_only_indices.update(summary.preview_only_indices)
        for track, slot in track_slots.items():
            assign_flex(bank, track, slot)
        seal_bank(bank)
        return imported_samples, bytes(bank)

    written = _write_set(
        card_folder,
        set_name,
        project_name,
        tempo,
        os_version,
        prepare,
        sources=tuple(ordered_sources),
    )

    try:
        report = check_set(
            written.set_dir,
            expect=Expectations(
                patterns=len(docs),
                steps=steps,
                bpm=tempo,
                custom=True,
                allowed_locks=allowed,
            ),
        )
        failures = report.listing + report.project
        if failures:
            raise ValueError(f"preflight failed: {'; '.join(failures[:5])}")
    except BaseException:
        shutil.rmtree(written.set_dir, ignore_errors=True)
        raise

    warnings_list: list[str] = []
    extra_preview = sorted(preview_only_indices - DEFAULT_ALLOWED_LOCKS)
    if extra_preview:
        names = ", ".join(LOCK_ENTRIES_BY_INDEX[i].key for i in extra_preview)
        warnings_list.append(
            f"preview-only locks written ({names}): inferred/unknown lock indices "
            "are unverified on MKII OS 1.40C"
        )
    if SAMPLE_LOCK_INDEX in written_indices and AMP_VOL_INDEX in written_indices:
        warnings_list.append(HARDWARE_PENDING_LOCKS)
    if has_micro_offsets:
        warnings_list.append("micro-timing bytes are unverified on hardware (#19)")
    if has_fill_conditions:
        warnings_list.append(
            f"{CONDITIONAL_TRIGS_PENDING}. Patterns are written as they play outside "
            "FILL mode: !FILL trigs become plain trigs and FILL trigs are left out"
        )
    if omitted_tracks:
        names = ", ".join(f"T{track + 1}" for track in omitted_tracks)
        warnings_list.append(
            f"kit has no sample for track(s) {names}; their trigs were left out"
        )

    return ExportedProject(
        written=written,
        report=report,
        bpm=tempo,
        patterns=len(docs),
        steps=steps,
        micro_timing=micro_timing,
        allowed_locks=allowed,
        locks_written=locks_written,
        written_lock_indices=frozenset(written_indices),
        preview_only_lock_indices=frozenset(preview_only_indices),
        warnings=tuple(warnings_list),
    )
