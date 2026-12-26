"""Read-only checks on a generated set, plus a separate parent snapshot mode.

Layout and sums follow docs/research/octatrack_file_format.md (§§1–7, 9, 11–13)
and docs/project-writer.md. Only the scale codes are shared with the writer.
"""

from __future__ import annotations

import argparse
import json
import stat
from dataclasses import dataclass, field, replace
from pathlib import Path

from ghostbreak.project.bank import SCALE_1X, SCALE_HALF, SCALE_QUARTER
from ghostbreak.project.lockregistry import (
    AMP_VOL_INDEX,
    DEFAULT_ALLOWED_LOCKS,
    LOCK_ENTRIES_BY_INDEX,
    AllowedLocks,
    resolve_allowed_locks,
)
from ghostbreak.project.lockspec import (
    KNOWN,
    LOCK_SPECS,
    RECORD_BASE,
    RECORD_STEPS,
    RECORD_STRIDE,
    SAMPLE_LOCK_INDEX,
    UNLOCKED_BYTE,
    lock_status,
)
from ghostbreak.samples.audio import probe
from ghostbreak.samples.manifest import sha256_file

_NORMAL_SCALE = {4: SCALE_1X, 8: SCALE_HALF, 16: SCALE_QUARTER}

# File tag, total bytes, version at byte 21, first byte included in the sum.
_BINARY = {
    **{f"bank{i:02}.work": (b"BANK", 636_113, 23, 20) for i in range(1, 17)},
    **{f"arr{i:02}.work": (b"ARRA", 11_336, 6, 16) for i in range(1, 9)},
    "markers.work": (b"SAMP", 207_000, 4, 16),
}


# Bank plans show this whenever a document has trig conditions. The readers in
# this module cannot check condition bytes either, for the same reason.
CONDITIONAL_TRIGS_PENDING = (
    "hardware pending: how a bank file stores FILL and other trig conditions is "
    "unverified on MKII OS 1.40C until the #110 capture, so none are written"
)

_BANK_LETTERS = "ABCDEFGHIJKLMNOP"


@dataclass(frozen=True)
class _Track:
    """One sounding audio track, with one-based numbers for the run sheet."""

    pattern: int
    track: int
    slot: int
    mask: int
    project: str = ""
    bank: str = "A"

    def led_row(self) -> str:
        pages = []
        for start in range(0, 64, 16):
            keys = [str(i + 1) for i in range(16) if self.mask & (1 << (start + i))]
            pages.append(",".join(keys) or "-")
        label = f"{self.project}  " if self.project else ""
        return (
            f"{label}{self.bank}{self.pattern:02}  T{self.track}  "
            f"{self.slot:03}  " + " | ".join(pages)
        )


@dataclass
class Report:
    """Failures, set-relative SHA-256 digests and the multi-pattern run sheet."""

    listing: list[str] = field(default_factory=list)
    project: list[str] = field(default_factory=list)
    parent: list[str] = field(default_factory=list)
    hashes: dict[str, str] = field(default_factory=dict)
    slots: dict[int, str] = field(default_factory=dict)
    trigs: list[_Track] = field(default_factory=list)
    project_slots: dict[str, dict[int, str]] = field(default_factory=dict)
    bank_ranges: dict[int, set[int]] = field(default_factory=dict)
    observed_locks: set[int] = field(default_factory=set)

    @property
    def passed(self) -> bool:
        return not (self.listing or self.project or self.parent)

    @property
    def preview_only_locks(self) -> tuple[int, ...]:
        """Observed lock indices whose assignment is inferred or unknown (preview-only)."""

        return tuple(
            sorted(index for index in self.observed_locks if lock_status(index) is not KNOWN)
        )


def _identity(card: Path) -> list[int]:
    info = card.stat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("expected a card folder")
    return [info.st_dev, info.st_ino]


def snapshot(card: Path, output: Path) -> None:
    """List immediate siblings only. Never open their files or descend into them."""

    card = card.resolve(strict=True)
    identity = _identity(card)
    siblings = {}
    for entry in sorted(card.parent.iterdir()):
        if entry != card:
            info = entry.lstat()
            siblings[entry.name] = [info.st_mode, info.st_ino, info.st_size, info.st_mtime_ns]
    with output.open("x", encoding="utf-8") as handle:
        json.dump({"card": identity, "siblings": siblings}, handle, indent=2)
        handle.write("\n")


def _compare(card: Path, before: Path | None, after: Path | None) -> None:
    if before is None or after is None:
        raise ValueError("need both --parent-listing-before and --parent-listing-after")
    if before.samefile(after):
        raise ValueError("need two separate snapshots")
    identity = _identity(card)
    listings = []
    for path in (before, after):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("card") != identity:
            raise ValueError("snapshot does not match this card folder")
        if not isinstance(data.get("siblings"), dict):
            raise ValueError("invalid parent listing")
        listings.append(data["siblings"])
    if listings[0] != listings[1]:
        raise ValueError("parent listing changed outside <card-folder>")


def _inventory(root: Path, report: Report) -> tuple[set[Path], set[Path]]:
    files, folders = set(), set()

    def visit(folder: Path) -> None:
        for path in sorted(folder.iterdir()):
            relative = path.relative_to(root)
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                folders.add(relative)
                visit(path)
            elif stat.S_ISREG(mode):
                files.add(relative)
                report.hashes[relative.as_posix()] = sha256_file(path)
            else:
                report.listing.append(f"{relative} is a link or special file")

    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a set folder")
    visit(root)
    return files, folders


def _audio(root: Path, files: set[Path], errors: list[str]) -> dict[str, int]:
    """Index only verified files, so no PATH from project text is ever opened."""

    frames = {}
    for path in sorted(files):
        if path.parts[0] != "AUDIO":
            continue
        try:
            info = probe(root / path)
            if info.sample_rate != 44_100:
                raise ValueError(f"{info.sample_rate} Hz, expected 44100 Hz")
            if (
                path.suffix.lower() not in {".wav", ".wave"}
                or info.container != "wav" or not info.plain_pcm
                or info.sample_format != "pcm" or info.bits not in (16, 24)
                or info.channels not in (1, 2) or not info.frames
            ):
                raise ValueError("expected a nonempty mono/stereo 16/24-bit PCM WAV")
            frames["../" + path.as_posix()] = info.frames
        except (ValueError, OSError) as exc:
            errors.append(f"{path} - {exc}")
    if not frames:
        errors.append("AUDIO has no valid WAV copies")
    return frames


def _sections(data: bytes) -> dict[str, list[dict[str, str]]]:
    lines = data.decode("ascii").split("\r\n")
    if lines[-1] or any("\r" in line or "\n" in line for line in lines):
        raise ValueError("expected CRLF line endings")

    sections = {}
    section = None
    for line in lines:
        if line.startswith("[/"):
            if section is None or line != f"[/{section}]":
                raise ValueError("unmatched section boundary")
            section = None
        elif line.startswith("[") and line.endswith("]"):
            if section is not None:
                raise ValueError("nested section")
            section = line[1:-1]
            fields = {}
            sections.setdefault(section, []).append(fields)
        elif "=" in line:
            key, value = line.split("=", 1)
            if section is None or (key == "PATH" and section != "SAMPLE"):
                raise ValueError(f"misplaced {key}")
            if key in fields and key in {
                "TYPE", "VERSION", "TEMPOx24", "PATTERN_TEMPO_ENABLED", "SLOT", "PATH"
            }:
                raise ValueError(f"duplicate {key}")
            fields[key] = value
    if section is not None or any(len(sections.get(key, [])) != 1 for key in ("META", "SETTINGS")):
        raise ValueError("missing or incomplete project section")
    return sections


def _project_text(data: bytes, expect: Expectations) -> dict[int, str]:
    """Collect Flex paths for comparison with the verified AUDIO inventory."""

    sections = _sections(data)
    meta = sections["META"][0]
    if meta.get("TYPE") != "OCTATRACK DPS-1 PROJECT" or not meta.get("OS_VERSION"):
        raise ValueError("invalid project header")
    if meta.get("VERSION") != "19":
        raise ValueError("expected VERSION=19")
    settings = sections["SETTINGS"][0]
    if settings.get("TEMPOx24") != str(expect.bpm * 24):
        raise ValueError(f"expected TEMPOx24={expect.bpm * 24}")
    if expect.generated and settings.get("PATTERN_TEMPO_ENABLED") != "0":
        raise ValueError("expected PATTERN_TEMPO_ENABLED=0")

    slots = {}
    for sample in sections.get("SAMPLE", []):
        number = sample.get("SLOT", "")
        if len(number) != 3 or not number.isdigit() or sample.get("TYPE") != "FLEX":
            raise ValueError("invalid Flex slot")
        slot = int(number)
        path = sample.get("PATH")
        if 129 <= slot <= 136 and path == "":
            continue
        if slot in slots or not 1 <= slot <= 128:
            raise ValueError(f"invalid or duplicate slot {number}")
        slots[slot] = path or ""
    if not slots:
        raise ValueError("missing sample assignments")
    return slots


@dataclass(frozen=True)
class Expectations:
    """Number of populated patterns at the start of bank 1 and their length."""

    patterns: int = 1
    steps: int = 64
    bpm: int = 165
    bars: int = 4
    banks: int = 1
    # A caller-chosen rhythm, so one pattern need not be the milestone break.
    custom: bool = False
    allowed_locks: AllowedLocks = DEFAULT_ALLOWED_LOCKS

    def __post_init__(self) -> None:
        if type(self.bars) is not int or self.bars not in _NORMAL_SCALE:
            raise ValueError("bars must be 4, 8 or 16")
        if self.bars != 4 and self.steps != 64:
            raise ValueError("8- and 16-bar breaks require 64 steps")
        if type(self.banks) is not int or not 1 <= self.banks <= 16:
            raise ValueError("banks must be 1 to 16")
        object.__setattr__(self, "allowed_locks", resolve_allowed_locks(self.allowed_locks))

    @property
    def milestone(self) -> bool:
        return (
            not self.custom
            and self.patterns == 1
            and self.steps == 64
            and self.bars == 4
            and self.banks == 1
        )

    @property
    def generated(self) -> bool:
        """Include single long breaks, preserving custom step checks at 1X."""
        return self.custom or self.patterns > 1 or self.bars != 4 or self.banks > 1


# Page-local LEDs from the milestone break table in docs/project-writer.md.
_PAGES = ((1, 3, 8, 11, 14), (5, 13, 15), (1, 3, 5, 7, 9, 11, 13, 15))


def _flex_slot(data: bytes, part: int, track: int, where: str) -> int:
    """Compare the active part's working and saved track defaults."""

    slots = []
    for copy in (part, part + 4):
        base = 585_430 + copy * 6_331
        if data[base : base + 4] != b"PART":
            raise ValueError(f"{where} bad part header")
        if data[base + 0x2B + track] != 1:
            raise ValueError(f"{where} missing Flex assignment")
        slots.append(data[base + 0x2D3 + track * 5 + 1] + 1)
    if slots[0] != slots[1]:
        raise ValueError(f"{where} working and saved Flex slots differ")
    return slots[0]


def _check_locks(
    track: bytes,
    mask: int,
    where: str,
    slots: dict[int, str],
    allowed: frozenset[int] = DEFAULT_ALLOWED_LOCKS,
    observed: set[int] | None = None,
    *,
    require_vol: bool = True,
) -> None:
    """Validate step p-lock records via the ``lockspec`` registry.

    With default ``allowed`` (:data:`DEFAULT_ALLOWED_LOCKS`, indices 15 and 31),
    every trig accepts AMP VOL in 0–64 (required when ``require_vol`` is true),
    may carry a Flex sample lock in 1–128, and rejects every other inferred or
    unknown lock byte.
    """

    if any(track[17:33]):
        raise ValueError(f"{where} unexpected trigless or lock mask")
    unlocked_record = bytes((UNLOCKED_BYTE,)) * RECORD_STRIDE
    locks = track[RECORD_BASE : RECORD_BASE + RECORD_STEPS * RECORD_STRIDE]
    if not mask and locks == unlocked_record * RECORD_STEPS:
        return
    for step_index in range(RECORD_STEPS):
        record = locks[step_index * RECORD_STRIDE : (step_index + 1) * RECORD_STRIDE]
        step = f"{where} step {step_index + 1}"
        if mask & (1 << step_index):
            if AMP_VOL_INDEX in allowed:
                vol = record[AMP_VOL_INDEX]
                if vol == UNLOCKED_BYTE:
                    if require_vol:
                        raise ValueError(f"{step} missing amp VOL lock on sample trig")
                elif vol > 64:
                    raise ValueError(f"{step} amp VOL lock {vol} outside 0–64")
                elif observed is not None:
                    observed.add(AMP_VOL_INDEX)
            for spec in LOCK_SPECS:
                idx = spec.index
                if idx == AMP_VOL_INDEX and AMP_VOL_INDEX in allowed:
                    continue
                raw = record[idx]
                if raw == UNLOCKED_BYTE:
                    continue
                if idx not in allowed:
                    entry = LOCK_ENTRIES_BY_INDEX[idx]
                    qualifier = ", preview-only" if entry.preview_only else ""
                    raise ValueError(
                        f"{step} unexpected additional p-lock at index {idx} "
                        f"({entry.key}, {spec.status.value}{qualifier})"
                    )
                if idx == SAMPLE_LOCK_INDEX:
                    slot = raw + 1
                    if slot > 128:
                        raise ValueError(f"{step} sample lock outside Flex slots 1–128")
                    if slots and slot not in slots:
                        raise ValueError(f"{step} unassigned Flex slot {slot:03}")
                elif raw > 127:
                    entry = LOCK_ENTRIES_BY_INDEX[idx]
                    raise ValueError(
                        f"{step} p-lock at index {idx} ({entry.key}) value {raw} outside 0–127"
                    )
                if observed is not None:
                    observed.add(idx)
        elif record != unlocked_record:
            raise ValueError(f"{step} p-lock without a sample trig")


def _pattern(
    data: bytes,
    index: int,
    active: bool,
    expect: Expectations,
    report: Report,
    *,
    bank_letter: str = "A",
) -> None:
    label = f"pattern {index + 1}"
    start = 22 + index * 36_588
    pattern = data[start : start + 36_588]
    length = expect.steps if active else 16
    scale = _NORMAL_SCALE[expect.bars] if active else SCALE_1X
    normal = bytes((length, scale))
    track_length = length if scale == SCALE_1X else 16
    pair = bytes((track_length, SCALE_1X))
    tail = pattern[-12:]
    if pattern[:8] != b"PTRN" + bytes(4):
        raise ValueError(f"{label} bad header")
    if tail[:6] != b"\x00" + pair + normal + b"\x00":
        raise ValueError(f"{label} expected length {length}, scale 0x{scale:02X}, Normal mode")
    if int.from_bytes(tail[-2:], "big") != expect.bpm * 24:
        raise ValueError(f"{label} expected {expect.bpm} BPM")
    part = tail[7]
    if part > 3:
        raise ValueError(f"{label} invalid part")

    sounding = set()
    for track in range(8):
        where = f"{label} track {track + 1}"
        audio = 8 + track * 2_338
        midi = 18_712 + track * 2_233
        if pattern[audio : audio + 4] != b"TRAC" or pattern[midi : midi + 4] != b"MTRA":
            raise ValueError(f"{where} bad track header")
        if pattern[audio + 89 : audio + 91] != pair or pattern[midi + 49 : midi + 51] != pair:
            raise ValueError(f"{where} expected length {track_length} and scale 0x02")

        # The last mask byte holds steps 1–8, starting at its low bit.
        trigs = pattern[audio + 9 : audio + 17]
        mask = int.from_bytes(trigs, "big")
        if active and expect.milestone and track < 3:
            page = sum(1 << (step - 1) for step in _PAGES[track])
            if trigs != page.to_bytes(2, "big") * 4:
                raise ValueError(f"{where} trigs differ from the four-bar break")
        if mask:
            if not active or mask >> length or (expect.milestone and track >= 3):
                raise ValueError(f"{where} unexpected sample trig")
            sounding.add(track)
            slot = _flex_slot(data, part, track, where)
            if report.slots and slot not in report.slots:
                raise ValueError(f"{where} unassigned Flex slot {slot:03}")
            if expect.milestone and slot != track + 1:
                raise ValueError(f"{where} wrong Flex slot {slot:03}")
            if expect.generated:
                report.trigs.append(
                    _Track(index + 1, track + 1, slot, mask, bank=bank_letter)
                )
        _check_locks(
            pattern[audio : audio + 2_338],
            mask,
            where,
            report.slots,
            expect.allowed_locks,
            report.observed_locks,
            require_vol=expect.generated,
        )
    if active and not {0, 1, 2} <= sounding:
        raise ValueError(f"{label} needs kick, snare and hat trigs")


def _bank_number(name: str) -> int | None:
    # bank01.work … bank16.work are 11 characters.
    if len(name) == 11 and name.startswith("bank") and name.endswith(".work"):
        number = name[4:6]
        if number.isdigit():
            return int(number)
    return None


def _binary(name: str, data: bytes, expect: Expectations, report: Report) -> None:
    errors = report.project
    tag, size, version, start = _BINARY[name]
    if len(data) != size:
        raise ValueError(f"expected {size} bytes, got {len(data)}")
    if data[:21] != b"FORM" + bytes(4) + b"DPS1" + tag + bytes(5):
        errors.append(f"{name} bad header")
    if data[21] != version:
        errors.append(f"{name} expected version {version}")
    stored = int.from_bytes(data[-2:], "big")
    computed = sum(data[start:-2]) % 65536
    if stored != computed:
        errors.append(f"{name} checksum stored {stored:04X}, computed {computed:04X}")
    if tag == b"BANK":
        number = _bank_number(name) or 0
        populated = 1 <= number <= expect.banks
        letter = _BANK_LETTERS[number - 1] if populated else "A"
        for index in range(16):
            active = populated and index < expect.patterns
            try:
                _pattern(
                    data, index, active, expect, report, bank_letter=letter
                )
            except ValueError as exc:
                errors.append(f"{name} - {exc}")
        if populated and expect.banks > 1:
            try:
                _check_working_saved_parts(data, name)
                report.bank_ranges[number] = _part_default_slots(data)
            except ValueError as exc:
                errors.append(f"{name} - {exc}")


def _part_default_slots(data: bytes) -> set[int]:
    """Flex slots used as Part defaults in this bank (working + saved)."""

    slots: set[int] = set()
    for part in range(8):
        base = 585_430 + part * 6_331
        for track in range(8):
            if data[base + 0x2B + track] != 1:
                continue
            slots.add(data[base + 0x2D3 + track * 5 + 1] + 1)
    return slots


def _kit_folder_slots(project_slots: dict[int, str]) -> dict[int, set[int]]:
    """Map bank number → Flex slots whose PATH lives under ``AUDIO/kitNN/``."""

    ranges: dict[int, set[int]] = {}
    for slot, path in project_slots.items():
        relative = path[3:] if path.startswith("../") else path
        parts = relative.split("/")
        if len(parts) < 2 or parts[0] != "AUDIO":
            continue
        folder = parts[1]
        if len(folder) == 5 and folder.startswith("kit") and folder[3:].isdigit():
            bank = int(folder[3:])
            if 1 <= bank <= 16:
                ranges.setdefault(bank, set()).add(slot)
    return ranges


def _bank_owned_slots(
    slots: dict[int, str], project_slots: dict[str, dict[int, str]], banks: int
) -> dict[int, str]:
    """Return the slot paths that say which bank owns each Flex slot.

    A sibling kit swap re-points slots to ``AUDIO/<kit-id>/``, which names no
    bank. It keeps the slot numbers and every unmapped PATH (docs/kit-swap.md),
    so the project it was copied from still shows the owners. Without such a
    source in the set, the project has to show them itself.
    """

    def owned(paths: dict[int, str]) -> set[int]:
        ranges = _kit_folder_slots(paths)
        return {slot for bank in ranges if bank <= banks for slot in ranges[bank]}

    kept = owned(slots)
    # A swapped PATH is always ../AUDIO/<kit-id>/<file>.
    if any(
        not path.startswith("../AUDIO/") or path.count("/") != 3
        for slot, path in slots.items()
        if slot not in kept
    ):
        return slots
    for source in project_slots.values():
        if (
            source.keys() == slots.keys() == owned(source)
            and all(source[slot] == slots[slot] for slot in kept)
        ):
            return source
    return slots


def _check_working_saved_parts(data: bytes, where: str) -> None:
    """Require working Parts to match their saved copies byte-for-byte."""

    for part in range(4):
        working = 585_430 + part * 6_331
        saved = working + 4 * 6_331
        if data[working : working + 6_331] != data[saved : saved + 6_331]:
            raise ValueError(f"{where} working and saved Part {part + 1} differ")


def _check_bank_lock_range(
    data: bytes, patterns: int, allowed: set[int], where: str
) -> None:
    """Every sample lock must land in this bank's allowed kit-folder slot set."""

    if not allowed:
        return
    low = min(allowed)
    high = max(allowed)
    for index in range(patterns):
        start = 22 + index * 36_588
        for track in range(8):
            audio = start + 8 + track * 2_338
            mask = int.from_bytes(data[audio + 9 : audio + 17], "big")
            locks = data[audio + 98 : audio + 98 + 64 * 32]
            for step in range(64):
                if not mask & (1 << step):
                    continue
                raw = locks[step * 32 + 31]
                if raw == 255:
                    continue
                slot = raw + 1
                if slot not in allowed:
                    raise ValueError(
                        f"{where} pattern {index + 1} track {track + 1} "
                        f"step {step + 1} sample lock {slot:03} outside "
                        f"bank slot range {low:03}-{high:03}"
                    )


def _check_samples(
    report: Report, audio: dict[str, int], markers: bytes | None, trigs: list[_Track]
) -> None:
    """Check each assignment once and identify the patterns that use it."""

    for slot, path in report.slots.items():
        patterns = sorted({row.pattern for row in trigs if row.slot == slot})
        names = ", ".join(f"A{i:02}" for i in patterns)
        used = f" (used by {names})" if names else ""
        if "\\" in path:
            report.project.append(f"project.work - slot {slot:03} PATH contains a backslash{used}")
        elif path not in audio:
            report.project.append(
                f"project.work - slot {slot:03} PATH missing or not a 44100 Hz WAV in AUDIO{used}"
            )
        elif markers is not None:
            frames = audio[path]
            offset = 22 + (slot - 1) * 784
            if markers[offset : offset + 8] != bytes(4) + frames.to_bytes(4, "big"):
                report.project.append(
                    f"markers.work - slot {slot:03} expected trim from 0 to {frames} frames{used}"
                )


def _inspect(root: Path, expect: Expectations, report: Report) -> None:
    files, folders = _inventory(root, report)
    audio = _audio(root, files, report.listing)
    projects = sorted(p for p in folders if len(p.parts) == 1 and p.name != "AUDIO")
    if not projects:
        raise ValueError("expected a project directory beside AUDIO")
    # Milestone sets have one project and three pool WAVs. Sibling kit swaps
    # keep those banks and add another project plus AUDIO/<kit-id>/ copies.
    if expect.milestone and len(projects) == 1 and len(audio) != 3:
        report.listing.append("expected three milestone WAV copies in AUDIO")
    expected = {
        project / name
        for project in projects
        for name in (*_BINARY, "project.work")
    }
    actual = {p for p in files | folders if p.parts[0] != "AUDIO"}
    for path in sorted(expected - files):
        report.listing.append(f"missing {path}")
    for path in sorted(actual - expected - set(projects)):
        report.listing.append(f"unexpected {path}")

    project_banks: dict[str, dict[int, bytes]] = {}
    for project in projects:
        markers = None
        report.slots = {}
        report.bank_ranges = {}
        bank_payloads = project_banks[project.name] = {}
        first_trig = len(report.trigs)
        for name in ("project.work", *_BINARY):
            relative = project / name
            if relative not in files:
                report.project.append(f"cannot check missing {relative}")
                continue
            try:
                data = (root / relative).read_bytes()
                if name == "project.work":
                    report.slots = _project_text(data, expect)
                else:
                    _binary(name, data, expect, report)
                    if name == "markers.work":
                        markers = data
                    number = _bank_number(name)
                    if number is not None and 1 <= number <= expect.banks:
                        bank_payloads[number] = data
            except (OSError, ValueError) as exc:
                report.project.append(f"{relative} - {exc}")
        label = project.name if len(projects) > 1 else ""
        report.trigs[first_trig:] = [
            replace(row, project=label) for row in report.trigs[first_trig:]
        ]
        report.project_slots[project.name] = report.slots
        _check_samples(report, audio, markers, report.trigs[first_trig:])
    # A swap may sort before its source, so wait until every project is read.
    if expect.banks > 1:
        for name, bank_payloads in project_banks.items():
            owners = _bank_owned_slots(
                report.project_slots[name], report.project_slots, expect.banks
            )
            _check_multi_bank_slot_ownership(
                report, owners, bank_payloads, expect.patterns
            )


def _check_multi_bank_slot_ownership(
    report: Report,
    owners: dict[int, str],
    bank_payloads: dict[int, bytes],
    patterns: int,
) -> None:
    """Reject cross-bank locks and overlapping kit-folder slot intervals."""

    folder_ranges = _kit_folder_slots(owners)
    if not folder_ranges:
        report.project.append(
            "multi-bank set is missing AUDIO/kitNN/ Flex PATH assignments"
        )
        return

    # Contiguous [low, high] intervals must not overlap across banks.
    intervals: list[tuple[int, int, int]] = []
    for bank, slots in sorted(folder_ranges.items()):
        low, high = min(slots), max(slots)
        intervals.append((bank, low, high))
        report.bank_ranges[bank] = set(range(low, high + 1))
    for index, (bank, low, high) in enumerate(intervals):
        for other, olow, ohigh in intervals[index + 1 :]:
            if low <= ohigh and olow <= high:
                report.project.append(
                    f"bank{bank:02d} slot range {low:03}-{high:03} overlaps "
                    f"bank{other:02d} range {olow:03}-{ohigh:03}"
                )

    for bank, data in sorted(bank_payloads.items()):
        allowed = folder_ranges.get(bank, set())
        where = f"bank{bank:02d}.work"
        for slot in _part_default_slots(data):
            if slot not in allowed:
                report.project.append(
                    f"{where} Part Flex slot {slot:03} is outside AUDIO/kit{bank:02d}/"
                )
        try:
            _check_bank_lock_range(data, patterns, allowed, where)
        except ValueError as exc:
            report.project.append(str(exc))


def check_set(
    folder: Path,
    *,
    parent_listing_before: Path | None = None,
    parent_listing_after: Path | None = None,
    expect: Expectations = Expectations(),
) -> Report:
    """Check all three points. A missing comparison cannot pass point 3."""

    report = Report()
    try:
        _inspect(folder, expect, report)
    except (OSError, ValueError) as exc:
        report.listing.append(str(exc))
        report.project.append("cannot inspect project")
    try:
        _compare(folder.resolve().parent, parent_listing_before, parent_listing_after)
    except (OSError, ValueError) as exc:
        report.parent.append(str(exc))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="set folder (card folder for --snapshot)")
    parser.add_argument("--snapshot", type=Path, metavar="FILE", help="save parent listing")
    parser.add_argument("--parent-listing-before", type=Path, metavar="FILE")
    parser.add_argument("--parent-listing-after", type=Path, metavar="FILE")
    parser.add_argument("--patterns", type=int, default=1, help="patterns in bank 1 (1–16)")
    parser.add_argument(
        "--banks",
        type=int,
        default=1,
        help="populated kit banks at the start of the project (1–16)",
    )
    parser.add_argument("--steps", type=int, default=64, help="steps per break (default 64)")
    parser.add_argument("--bars", type=int, choices=(4, 8, 16), default=4, help="bars per break")
    parser.add_argument("--bpm", type=int, default=165, help="expected BPM (default 165)")
    parser.add_argument(
        "--custom",
        action="store_true",
        help="the set is a custom bank, so one pattern need not be the milestone break",
    )
    parser.add_argument(
        "--allow-locks",
        default=None,
        help="comma-separated lock keys, statuses, or indices (default: vol,sample_lock)",
    )
    args = parser.parse_args(argv)
    if args.snapshot:
        if args.parent_listing_before or args.parent_listing_after:
            parser.error("take snapshots separately from checking the set")
        try:
            snapshot(args.folder, args.snapshot)
        except (OSError, ValueError) as exc:
            print(f"FAIL snapshot - {exc}")
            return 1
        return 0
    if not (
        1 <= args.patterns <= 16
        and 1 <= args.banks <= 16
        and 1 <= args.steps <= 64
        and 30 <= args.bpm <= 300
    ):
        parser.error("expected 1–16 patterns, 1–16 banks, 1–64 steps and 30–300 BPM")
    try:
        allowed = (
            DEFAULT_ALLOWED_LOCKS
            if args.allow_locks is None
            else [
                int(tok) if tok.isdigit() else tok
                for tok in (part.strip() for part in args.allow_locks.split(","))
                if tok
            ]
        )
        expect = Expectations(
            args.patterns,
            args.steps,
            args.bpm,
            args.bars,
            args.banks,
            custom=args.custom,
            allowed_locks=allowed,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    report = check_set(
        args.folder,
        parent_listing_before=args.parent_listing_before,
        parent_listing_after=args.parent_listing_after,
        expect=expect,
    )
    for point, errors in (
        ("1 Folder listing (AUDIO, 26 .work files, no .strd)", report.listing),
        ("2 Project files and sample paths", report.project),
        ("3 Parent listing outside <card-folder>", report.parent),
    ):
        print("FAIL" if errors else "PASS", point)
        for error in errors:
            print(f"  {error}")
    if expect.generated:
        print("Flex  WAV in AUDIO")
        many = len(report.project_slots) > 1
        for name, slots in sorted(report.project_slots.items()):
            for slot, path in sorted(slots.items()):
                if path.startswith("../AUDIO/") and path.removeprefix("../") in report.hashes:
                    print(f"{name + '  ' if many else ''}{slot:03}   {path.removeprefix('../AUDIO/')}")
        print("Trig LEDs by pattern, track and Flex slot")
        print("Pat  Tr  Flex Page 1 | Page 2 | Page 3 | Page 4")
        for row in report.trigs:
            print(row.led_row())
    print("SHA-256  File")
    for path, digest in sorted(report.hashes.items()):
        print(f"{digest}  {path}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
