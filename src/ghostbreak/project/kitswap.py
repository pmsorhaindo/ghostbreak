"""Re-skin a project by writing a sibling project in the same set.

See docs/kit-swap.md. Bank and arrangement files stay byte-identical. Only
mapped ``PATH=`` lines and the matching ``markers.work`` records change.
No ``.strd`` files are written. Sample locks keep their slot numbers, so
locked hits follow the re-pointed Flex slots automatically.
"""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ghostbreak.project.bank import (
    MARKER_RECORD_SIZE,
    MARKERS_CHECKSUM_START,
    MARKERS_SIZE,
    _MARKERS_HEADER,
    flex_markers,
)
from ghostbreak.project.card import CardWriteError, _assert_inside, _existing_dir, _segment
from ghostbreak.project.checksum import store_checksum, stored_checksum
from ghostbreak.project.existing_format import Project, validate_project
from ghostbreak.project.project_text import FlexSlot, _check_slots
from ghostbreak.samples import ImportedSample, import_samples

_DITHER_SEED = 0
_WORK_COPIES = tuple(
    [f"bank{n:02d}.work" for n in range(1, 17)]
    + [f"arr{n:02d}.work" for n in range(1, 9)]
)


@dataclass(frozen=True)
class SwappedProject:
    """Paths created by one successful sibling-project kit swap."""

    card: Path
    set_dir: Path
    audio_dir: Path
    kit_dir: Path
    source_dir: Path
    project_dir: Path
    samples: tuple[ImportedSample, ...]
    project_file: Path
    mapping: tuple[tuple[int, str], ...]


def swap_project_kit(
    set_dir: str | Path,
    source_project: str,
    new_project: str,
    mapping: Mapping[int, str | Path],
    *,
    kit_id: str | None = None,
) -> SwappedProject:
    """Copy a project's banks and arrangements, re-point mapped Flex slots.

    ``mapping`` is one-based Flex slot → replacement one-shot path. Imports
    land in ``AUDIO/<kit_id>/``; ``kit_id`` defaults to ``new_project``.
    Both new folders are staged under temporary names and renamed into place only after every write succeeds.
    """

    if not mapping:
        raise CardWriteError("mapping must include at least one Flex slot")

    # Check the caller's path before resolving, or a link would be followed silently.
    raw_set = Path(os.path.abspath(set_dir))
    if raw_set.is_symlink():
        raise CardWriteError("refusing a symbolic link as the set folder")
    if raw_set.parent.is_symlink():
        raise CardWriteError("refusing a symbolic link as the card folder")
    set_path = _existing_dir(raw_set)
    card = set_path.parent
    _refuse_symlink_tree(set_path, card)

    source_name = _segment(source_project, "source project name")
    dest_name = _segment(new_project, "project name")
    kit_name = _segment(new_project if kit_id is None else kit_id, "kit id")
    if dest_name.casefold() == "audio":
        raise CardWriteError("project name AUDIO would collide with the sample pool")
    if kit_name.casefold() == "audio":
        raise CardWriteError("kit id AUDIO would collide with the sample pool")
    if dest_name.casefold() == source_name.casefold():
        raise CardWriteError("refusing to overwrite the source project")

    source_dir = set_path / source_name
    if not source_dir.is_dir() or source_dir.is_symlink():
        raise CardWriteError("source project must be a directory without symbolic links")
    if not source_dir.resolve().is_relative_to(card):
        raise CardWriteError("source is outside the card folder")

    # The set walk above already covers the source project and AUDIO.
    audio_dir = set_path / "AUDIO"
    if not audio_dir.is_dir() or audio_dir.is_symlink():
        raise CardWriteError("set needs an AUDIO pool without symbolic links")

    _refuse_existing_name(set_path, dest_name, "project")
    _refuse_existing_name(audio_dir, kit_name, "kit folder")

    slots = _mapping_slots(mapping)
    sources = [Path(mapping[slot]) for slot in slots]
    for source in sources:
        if not source.is_file() or source.is_symlink():
            raise CardWriteError(f"sample does not exist: {source}")

    files = _snapshot_project(source_dir)
    relative = Path(source_name)
    # validate_project expects keys relative to the set root.
    set_files = {relative / name: data for name, data in files.items()}
    # Include AUDIO paths named by the source project so PATH lookups work.
    for path, data in _snapshot_audio_names(audio_dir).items():
        set_files[path] = data
    info = validate_project(set_files, relative)
    _check_mapped_flex(info, slots)

    staged_project: Path | None = None
    staged_kit: Path | None = None
    try:
        staged_project = Path(
            tempfile.mkdtemp(prefix=".gbswap_proj_", dir=set_path)
        )
        staged_kit = Path(tempfile.mkdtemp(prefix=".gbswap_kit_", dir=audio_dir))
        _assert_inside(staged_project, card.resolve())
        _assert_inside(staged_kit, card.resolve())
        if staged_project.is_symlink() or staged_kit.is_symlink():
            raise CardWriteError("refusing symbolic link staging paths")

        for name in _WORK_COPIES:
            (staged_project / name).write_bytes(files[name])

        imported = import_samples(
            sources, staged_kit, container="wav", dither_seed=_DITHER_SEED
        ).samples
        if len(imported) != len(slots):
            raise CardWriteError("import count does not match the mapping")

        # PATH= must name the final kit folder; the importer saw only the stage.
        path_by_slot = {
            slot: f"../AUDIO/{kit_name}/{sample.pool_path.name}"
            for slot, sample in zip(slots, imported, strict=True)
        }
        _check_slots(tuple(FlexSlot(slot, path) for slot, path in path_by_slot.items()))
        text = _rewrite_paths(files["project.work"], info, path_by_slot)
        frames_by_slot = {
            slot: sample.frames for slot, sample in zip(slots, imported, strict=True)
        }
        markers = _rewrite_markers(files["markers.work"], frames_by_slot)
        (staged_project / "project.work").write_bytes(text)
        (staged_project / "markers.work").write_bytes(markers)

        # Re-check existence just before the rename window.
        _refuse_existing_name(set_path, dest_name, "project")
        _refuse_existing_name(audio_dir, kit_name, "kit folder")

        final_project = set_path / dest_name
        final_kit = audio_dir / kit_name
        _assert_inside(final_project, card)
        _assert_inside(final_kit, card)
        os.rename(staged_kit, final_kit)
        staged_kit = None
        try:
            os.rename(staged_project, final_project)
        except BaseException:
            shutil.rmtree(final_kit, ignore_errors=True)
            raise
        staged_project = None
        samples = tuple(
            ImportedSample(
                source_name=sample.source_name,
                source_sha256=sample.source_sha256,
                project_path=path_by_slot[slot],
                pool_path=final_kit / sample.pool_path.name,
                sample_rate=sample.sample_rate,
                bit_depth=sample.bit_depth,
                channels=sample.channels,
                frames=sample.frames,
                container=sample.container,
                byte_copied=sample.byte_copied,
                dither_applied=sample.dither_applied,
                gain=sample.gain,
                dc_baseline_removed=sample.dc_baseline_removed,
            )
            for slot, sample in zip(slots, imported, strict=True)
        )
    except BaseException:
        if staged_project is not None:
            shutil.rmtree(staged_project, ignore_errors=True)
        if staged_kit is not None:
            shutil.rmtree(staged_kit, ignore_errors=True)
        raise

    return SwappedProject(
        card=card.resolve(),
        set_dir=set_path,
        audio_dir=audio_dir,
        kit_dir=final_kit,
        source_dir=source_dir,
        project_dir=final_project,
        samples=samples,
        project_file=final_project / "project.work",
        mapping=tuple((slot, path_by_slot[slot]) for slot in slots),
    )


def _mapping_slots(mapping: Mapping[int, str | Path]) -> list[int]:
    slots: list[int] = []
    seen: set[int] = set()
    for key in mapping:
        if isinstance(key, bool) or not isinstance(key, int):
            raise CardWriteError("mapping keys must be Flex slot integers")
        if key in seen:
            raise CardWriteError(f"Flex slot {key} is mapped twice")
        seen.add(key)
        slots.append(key)
    return sorted(slots)


def _check_mapped_flex(info: Project, slots: list[int]) -> None:
    # Flex and Static each have their own 1-128 list, so a Static slot with
    # the same number does not make the Flex slot unsafe to re-point.
    for slot in slots:
        if 129 <= slot <= 136:
            raise CardWriteError(f"refusing recorder slot {slot}")
        if not 1 <= slot <= 128:
            raise CardWriteError(f"mapped slot {slot} is outside Flex slots 1-128")
        if slot not in info.flex:
            if slot in info.static:
                raise CardWriteError(f"refusing Static slot {slot}")
            raise CardWriteError(f"mapped slot {slot} is not an assigned Flex sample")


def _refuse_existing_name(parent: Path, name: str, what: str) -> None:
    folded = name.casefold()
    for entry in parent.iterdir():
        if entry.name.casefold() == folded:
            raise CardWriteError(
                f"refusing existing {what} {entry.name}; "
                "compared case-insensitively for FAT volumes"
            )


def _refuse_symlink_tree(root: Path, card: Path) -> None:
    """Walk without following links; refuse any symlink or special file."""

    flags = os.O_RDONLY | os.O_NOFOLLOW

    def visit(folder: int, relative: Path) -> None:
        names = sorted(os.listdir(folder))
        if len(set(map(str.casefold, names))) != len(names):
            raise CardWriteError("source names collide ignoring case")
        for name in names:
            path = relative / name
            mode = os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise CardWriteError(f"refusing symbolic link or special file {path}")
            if stat.S_ISDIR(mode):
                child = os.open(name, flags | os.O_DIRECTORY, dir_fd=folder)
                try:
                    visit(child, path)
                finally:
                    os.close(child)

    folder = os.open(root, flags | os.O_DIRECTORY)
    try:
        visit(folder, Path(root.name))
    finally:
        os.close(folder)
    if not root.resolve().is_relative_to(card.resolve()):
        raise CardWriteError(f"{root.name} is outside the card folder")


def _snapshot_project(project: Path) -> dict[str, bytes]:
    """Read the 26 working files without following links. Ignore ``.strd``."""

    required = {"project.work", "markers.work", *_WORK_COPIES}
    flags = os.O_RDONLY | os.O_NOFOLLOW
    files: dict[str, bytes] = {}
    folder = os.open(project, flags | os.O_DIRECTORY)
    try:
        for name in sorted(os.listdir(folder)):
            mode = os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise CardWriteError(f"refusing symbolic link or special file {name}")
            if not stat.S_ISREG(mode):
                continue
            if name.endswith(".strd"):
                continue
            if name not in required:
                continue
            with os.fdopen(os.open(name, flags, dir_fd=folder), "rb") as stream:
                files[name] = stream.read()
    finally:
        os.close(folder)
    missing = required - files.keys()
    if missing:
        raise CardWriteError(f"source project missing {sorted(missing)[0]}")
    return files


def _snapshot_audio_names(audio: Path) -> dict[Path, bytes]:
    """Record AUDIO relative paths for PATH existence checks. Bodies unused."""

    files: dict[Path, bytes] = {}
    flags = os.O_RDONLY | os.O_NOFOLLOW

    def visit(folder: int, relative: Path) -> None:
        for name in sorted(os.listdir(folder)):
            path = relative / name
            mode = os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise CardWriteError(f"refusing symbolic link or special file {path}")
            if stat.S_ISDIR(mode):
                child = os.open(name, flags | os.O_DIRECTORY, dir_fd=folder)
                try:
                    visit(child, path)
                finally:
                    os.close(child)
            else:
                files[path] = b""

    folder = os.open(audio, flags | os.O_DIRECTORY)
    try:
        visit(folder, Path("AUDIO"))
    finally:
        os.close(folder)
    return files


def _rewrite_paths(
    text: bytes, info: Project, path_by_slot: Mapping[int, str]
) -> bytes:
    """Replace only the ``PATH=`` values of the mapped Flex sample blocks."""

    replacements: list[tuple[int, int, bytes]] = []
    for slot, new_path in path_by_slot.items():
        block_start = info.flex[slot]
        end = text.find(b"[/SAMPLE]\r\n", block_start)
        if end < 0:
            raise CardWriteError(f"unclosed SAMPLE block for slot {slot}")
        block = text[block_start:end]
        line_at = block.find(b"\r\nPATH=")
        if line_at < 0:
            raise CardWriteError(f"missing PATH for slot {slot}")
        line_start = block_start + line_at + 2
        line_end = text.find(b"\r\n", line_start)
        if line_end < 0:
            raise CardWriteError(f"missing PATH line ending for slot {slot}")
        replacements.append((line_start, line_end, f"PATH={new_path}".encode("ascii")))
    replacements.sort(key=lambda item: item[0], reverse=True)
    result = text
    for start, end, payload in replacements:
        result = result[:start] + payload + result[end:]
    return result


def _rewrite_markers(markers: bytes, frames_by_slot: Mapping[int, int]) -> bytes:
    """Zero each mapped record and set ``trim_end``, then reseal the checksum."""

    if len(markers) != MARKERS_SIZE:
        raise CardWriteError("markers.work unexpected size")
    fresh = flex_markers(frames_by_slot.items())
    result = bytearray(markers)
    for slot in frames_by_slot:
        start = len(_MARKERS_HEADER) + (slot - 1) * MARKER_RECORD_SIZE
        record = slice(start, start + MARKER_RECORD_SIZE)
        result[record] = fresh[record]
    store_checksum(result, MARKERS_CHECKSUM_START)
    if stored_checksum(result) != sum(result[MARKERS_CHECKSUM_START:-2]) & 0xFFFF:
        raise CardWriteError("markers.work checksum mismatch after rewrite")
    return bytes(result)
