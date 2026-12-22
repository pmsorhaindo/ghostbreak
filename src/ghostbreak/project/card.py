"""Write a new set onto a card folder, and refuse any folder already there.

The card folder must already exist. The set directory must not. This module
creates the set, its ``AUDIO`` pool and the project directory, then writes
only inside them. On failure it deletes the set directory it created and
nothing else.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ghostbreak.project.bank import (
    assign_flex,
    blank_arrangement,
    flex_markers,
    new_bank,
    seal_bank,
    set_four_bar_scale,
    set_normal_pair_scale,
    set_sample_trig,
)
from ghostbreak.project.breakbeat import Hit, four_bar_break
from ghostbreak.project.checksum import stored_checksum
from ghostbreak.project.microtiming import set_micro_offset
from ghostbreak.project.plocks import LockWrite, apply_locks
from ghostbreak.project.project_text import (
    DEFAULT_OS_VERSION,
    FlexSlot,
    project_text,
)
from ghostbreak.samples import ImportedSample, import_samples


# A fixed seed so a dithered resample repeats. Byte-copied 44.1 kHz files
# never draw from it. The project, banks, markers and arrangements have no
# timestamps and do not depend on dict order or the locale.
_DITHER_SEED = 0


class CardWriteError(RuntimeError):
    """The card path is missing, or the set folder was not ours to write."""


@dataclass(frozen=True)
class WrittenSet:
    """Paths created by one successful write, all inside the set directory."""

    card: Path
    set_dir: Path
    audio_dir: Path
    project_dir: Path
    samples: tuple[ImportedSample, ...]
    project_file: Path
    bank_checksums: tuple[int, ...]


def write_break(
    card_folder: str | Path,
    set_name: str,
    project_name: str,
    kick: str | Path,
    snare: str | Path,
    hat: str | Path,
    *,
    bpm: int = 165,
    os_version: str = DEFAULT_OS_VERSION,
) -> WrittenSet:
    """Import three one-shots and write the milestone-1 project beside them.

    Slot 1 is the kick on track 1, slot 2 the snare on track 2, slot 3 the
    hat on track 3. Pattern 1 of bank 1 is the 4-bar break. The other banks
    are empty at the same tempo. Only these three files are read. Two calls
    with the same bytes, names, tempo and ``os_version`` write the same
    project, banks, markers, arrangements and copies. ``os_version`` is the
    ``OS_VERSION`` string; the default is the 1.40 reference, because no
    1.40C project was surveyed.
    """

    sources = (kick, snare, hat)

    def prepare(audio_dir: Path) -> tuple[tuple[ImportedSample, ...], bytes]:
        imported = import_samples(
            sources, audio_dir, container="wav", dither_seed=_DITHER_SEED
        )
        bank = _break_bank(bpm, [four_bar_break()], {0: 1, 1: 2, 2: 3})
        return imported.samples, bank

    return _write_set(
        card_folder, set_name, project_name, bpm, os_version, prepare, sources=sources
    )


def _write_set(
    card_folder: str | Path,
    set_name: str,
    project_name: str,
    bpm: int,
    os_version: str,
    prepare: Callable[
        [Path], tuple[tuple[ImportedSample, ...], bytes | Sequence[bytes]]
    ],
    *,
    sources: tuple[str | Path, ...] = (),
) -> WrittenSet:
    """Create a new set and write the slot-ordered imports and bank from prepare.

    ``prepare`` returns imported samples and either one bank payload (written
    to bank 1) or a sequence of payloads for banks 1..N. Unused banks stay
    empty at ``bpm``.
    """

    card = _existing_dir(card_folder)
    set_segment = _segment(set_name, "set name")
    project_segment = _segment(project_name, "project name")
    if project_segment.upper() == "AUDIO":
        raise CardWriteError("project name AUDIO would collide with the sample pool")
    set_dir = card / set_segment
    folded = set_segment.casefold()
    for entry in card.iterdir():
        if entry.name.casefold() == folded:
            raise CardWriteError(
                f"refusing to write into existing folder {entry.name}; "
                "the writer only creates a new set folder"
            )
    if set_dir.resolve().parent != card:
        raise CardWriteError("set path escapes the card folder")
    for source in sources:
        if not Path(source).is_file():
            raise CardWriteError(f"sample does not exist: {source}")
    # Validate tempo and OS_VERSION before creating any directory.
    project_text(bpm=bpm, os_version=os_version)

    created = False
    try:
        try:
            set_dir.mkdir()
        except FileExistsError as exc:
            raise CardWriteError(
                f"refusing to write into existing folder {set_segment}; "
                "the writer only creates a new set folder"
            ) from exc
        created = True
        audio_dir = set_dir / "AUDIO"
        project_dir = set_dir / project_segment
        audio_dir.mkdir()
        project_dir.mkdir()
        samples, bank_payload = prepare(audio_dir)
        banks = _bank_payloads(bank_payload)
        _assert_inside(audio_dir, card)
        slots = tuple(
            FlexSlot(index, sample.project_path)
            for index, sample in enumerate(samples, start=1)
        )
        text = project_text(bpm=bpm, os_version=os_version, flex_slots=slots)
        markers = flex_markers(
            (slot.slot, sample.frames)
            for slot, sample in zip(slots, samples, strict=True)
        )
        project_file = project_dir / "project.work"
        project_file.write_bytes(text)

        empty = bytes(new_bank(bpm))
        checksums: list[int] = []
        for number in range(1, 17):
            payload = banks[number - 1] if number <= len(banks) else empty
            path = project_dir / f"bank{number:02d}.work"
            path.write_bytes(payload)
            checksums.append(stored_checksum(payload))
        arrangement = blank_arrangement()
        for number in range(1, 9):
            (project_dir / f"arr{number:02d}.work").write_bytes(arrangement)
        (project_dir / "markers.work").write_bytes(markers)
        _assert_inside(project_dir, card)
    except BaseException:
        if created:
            shutil.rmtree(set_dir, ignore_errors=True)
        raise

    return WrittenSet(
        card=card,
        set_dir=set_dir,
        audio_dir=audio_dir,
        project_dir=project_dir,
        samples=samples,
        project_file=project_file,
        bank_checksums=tuple(checksums),
    )


def _bank_payloads(payload: bytes | Sequence[bytes]) -> tuple[bytes, ...]:
    """Normalise prepare()'s bank return value to a non-empty bank tuple."""

    if isinstance(payload, (bytes, bytearray)):
        return (bytes(payload),)
    banks = tuple(bytes(bank) for bank in payload)
    if not banks:
        raise ValueError("prepare must return at least one bank")
    if len(banks) > 16:
        raise ValueError("a project has at most 16 banks")
    return banks


def _break_bank(
    bpm: int, patterns: Iterable[tuple[Hit, ...]], track_slots: Mapping[int, int],
    *, bars: int = 4,
    micro: Sequence[Mapping[tuple[int, int], int]] | None = None,
    micro_timing: bool = False,
) -> bytes:
    bank = new_bank(bpm, sealed=False)
    for pattern, hits in enumerate(patterns):
        if bars == 4:
            set_four_bar_scale(bank, pattern)
        else:
            set_normal_pair_scale(bank, pattern, bars=bars)
        offsets = micro[pattern] if micro is not None and micro_timing else {}
        last = bars * 16
        if any((step == 1 and t < 0) or (step == last and t > 0) for (_, step), t in offsets.items()):
            # The edge rule of docs/groove.md, held here whatever made the offsets.
            raise ValueError("step 1 cannot play early and the last step cannot play late")
        lock_writes: list[LockWrite] = []
        for hit in hits:
            if hit.track not in track_slots:
                continue
            set_sample_trig(bank, pattern, hit.track, hit.step)
            if ticks := offsets.get((hit.track, hit.step)):
                set_micro_offset(bank, pattern, hit.track, hit.step, ticks)
            lock_writes.append(LockWrite(hit.track, hit.step, velocity=hit.velocity))
        apply_locks(bank, pattern, lock_writes)
    for track, slot in track_slots.items():
        assign_flex(bank, track, slot)
    seal_bank(bank)
    return bytes(bank)


def _existing_dir(card_folder: str | Path) -> Path:
    card = Path(card_folder)
    if not card.is_dir():
        raise CardWriteError(f"card folder does not exist: {card_folder}")
    resolved = card.resolve()
    if not resolved.is_dir():
        raise CardWriteError(f"card folder does not exist: {card_folder}")
    return resolved


_FAT_ILLEGAL = set(':*?"<>|')


def _segment(name: str, what: str) -> str:
    if not isinstance(name, str) or name == "" or name != name.strip() or not name.isascii():
        raise CardWriteError(f"{what} must be a single ASCII folder name")
    if name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise CardWriteError(f"{what} must be a single folder name")
    if any(ord(char) < 32 for char in name):
        raise CardWriteError(f"{what} contains a control character")
    if any(char in _FAT_ILLEGAL for char in name) or name.endswith("."):
        raise CardWriteError(f"{what} is not a legal FAT32 name")
    if len(name) > 64:
        raise CardWriteError(f"{what} is longer than 64 characters")
    return name


def _assert_inside(path: Path, card: Path) -> None:
    if card not in path.resolve().parents:
        raise CardWriteError(f"{path.name} is outside the card folder")
