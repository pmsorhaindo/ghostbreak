"""Validate the working files and edit only known fields of an existing project.

See docs/research/octatrack_file_format.md §§2–7. Keep the original text
and byte offsets so even unfamiliar project settings survive unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ghostbreak.generator import Break, GrooveTemplate
from ghostbreak.project import bank
from ghostbreak.project.bankwrite import _check_groove, _check_micro_timing, _groove_breaks
from ghostbreak.project.card import _break_bank
from ghostbreak.project.checksum import store_checksum, stored_checksum
from ghostbreak.project.project_text import FlexSlot, _check_slots, _sample
from ghostbreak.samples import ImportedSample


@dataclass(frozen=True)
class Project:
    tempo: int  # TEMPOx24, including fractional BPM
    flex: dict[int, int]  # slot -> byte offset of its [SAMPLE] line
    static: set[int]

    def allocate(self, needed: int) -> list[int]:
        free = [i for i in range(1, 129) if i not in self.flex]
        if len(free) < needed:
            raise ValueError(
                f"Flex slots: {needed} needed, {len(free)} free "
                f"({128 - len(self.static)} Static free, Flex kits only)"
            )
        return free[:needed]


def _sections(data: bytes) -> Iterator[tuple[int, bytes, dict[bytes, bytes]]]:
    section = None
    offset = 0
    for raw in data.splitlines(keepends=True):
        if not raw.endswith(b"\r\n"):
            raise ValueError("project.work needs CRLF line endings")
        line = raw[:-2]
        if line.startswith(b"[/"):
            if not section or line != b"[/" + section + b"]":
                raise ValueError("unmatched project section")
            yield start, section, fields
            section = None
        elif line.startswith(b"[") and line.endswith(b"]"):
            if section is not None:
                raise ValueError("nested project section")
            section = line[1:-1]
            start = offset
            fields = {}
        elif line and not line.startswith(b"#"):
            key, sep, value = line.partition(b"=")
            if not section or not key or not sep:
                raise ValueError("invalid project.work line")
            # Some settings (e.g. TRIG_MODE_MIDI) deliberately repeat.
            if key in fields and key in {b"TYPE", b"VERSION", b"TEMPOx24", b"SLOT", b"PATH"}:
                raise ValueError("duplicate project field")
            fields[key] = value
        offset += len(raw)
    if section is not None:
        raise ValueError("unclosed project section")


def read_project(data: bytes, project: Path, files: Mapping[Path, bytes]) -> Project:
    sections = _sections(data)
    header = {}
    for expected in (b"META", b"SETTINGS", b"STATES"):
        _, name, fields = next(sections, (0, b"", {}))
        if name != expected:
            raise ValueError(f"expected [{expected.decode()}] in project.work")
        header[name] = fields
    meta = header[b"META"]
    if (
        meta.get(b"TYPE") != b"OCTATRACK DPS-1 PROJECT"
        or meta.get(b"VERSION") != b"19"
        or not meta.get(b"OS_VERSION")
    ):
        raise ValueError("expected Octatrack project VERSION=19 with OS_VERSION")
    tempo = header[b"SETTINGS"].get(b"TEMPOx24", b"")
    if not tempo.isdigit() or not 1 <= int(tempo) <= 65535:
        raise ValueError("invalid TEMPOx24")

    flex = {}
    static = set()
    names = {path.as_posix().casefold() for path in files}
    for offset, name, fields in sections:
        kind = fields.get(b"TYPE")
        number = fields.get(b"SLOT", b"")
        if name != b"SAMPLE" or kind not in (b"FLEX", b"STATIC") or not number.isdigit():
            raise ValueError("invalid SAMPLE record")
        slot = int(number)
        if kind == b"FLEX" and 1 <= slot <= 136 and slot not in flex:
            flex[slot] = offset
        elif kind == b"STATIC" and 1 <= slot <= 128 and slot not in static:
            static.add(slot)
        else:
            raise ValueError(f"invalid or duplicate {kind.decode()} slot {slot}")
        path = fields.get(b"PATH")
        if slot > 128 and path == b"":
            continue
        if not path or b"\\" in path:
            raise ValueError(f"invalid PATH for slot {slot}")
        # Look up the path in the snapshot. Never open a project-supplied path.
        relative = Path(path.decode("utf-8"))
        if relative.parts[:1] == ("..",):
            relative = Path(*relative.parts[1:])
        else:
            relative = project / relative
        if relative.as_posix().casefold() not in names:
            raise ValueError(f"slot {slot} PATH missing from source set")
    if not all(slot in flex for slot in range(129, 137)):
        raise ValueError("missing Flex recorder slots")
    return Project(int(tempo), flex, static)


def add_samples(
    project: Project, text: bytes, markers: bytes,
    slots: Sequence[int], samples: Sequence[ImportedSample],
) -> tuple[bytes, bytes]:
    """Insert new blocks before the next occupied Flex slot or recorder."""
    if not slots:
        return text, markers
    entries = tuple(
        FlexSlot(slot, sample.project_path)
        for slot, sample in zip(slots, samples, strict=True)
    )
    additions = {}
    for entry in _check_slots(entries):
        offset = min(pos for slot, pos in project.flex.items() if slot > entry.slot)
        lines = _sample("FLEX", entry.slot, entry.path, project.tempo, 0, tsmode=0, gain=48)
        additions.setdefault(offset, []).extend([*lines, ""])
    for offset in sorted(additions, reverse=True):
        block = "\r\n".join([*additions[offset], ""]).encode("ascii")
        text = text[:offset] + block + text[offset:]

    fresh = bank.flex_markers((n, sample.frames) for n, sample in zip(slots, samples))
    result = bytearray(markers)
    for slot in slots:
        start = len(bank._MARKERS_HEADER) + (slot - 1) * bank.MARKER_RECORD_SIZE
        record = slice(start, start + bank.MARKER_RECORD_SIZE)
        result[record] = fresh[record]
    store_checksum(result, bank.MARKERS_CHECKSUM_START)
    return text, bytes(result)


def _pattern(number: int) -> int:
    return bank.PATTERN_BASE + (number - 1) * bank.PATTERN_SIZE


def _validate_bank(name: str, data: bytes) -> None:
    def check(offset: int, tag: bytes) -> None:
        if not data.startswith(tag, offset):
            raise ValueError(f"{name} invalid {tag[:4].decode()} at offset {offset}")

    for number in range(1, 17):
        start = _pattern(number)
        check(start, b"PTRN" + bytes(4))
        for track in range(bank.AUDIO_TRACK_COUNT):
            audio = start + bank.AUDIO_TRACK_BASE + track * bank.AUDIO_TRACK_SIZE
            check(audio, b"TRAC")
            if data[audio + 8] != track:
                raise ValueError(f"{name} invalid audio track index")
            check(start + bank.MIDI_TRACK_BASE + track * bank.MIDI_TRACK_SIZE, b"MTRA")
    for part in range(bank.PART_COUNT):
        start = bank.PART_BASE + part * bank.PART_SIZE
        check(start, b"PART")
        if data[start + 8] != part % 4:
            raise ValueError(f"{name} invalid Part index")


def validate_project(files: Mapping[Path, bytes], project: Path) -> Project:
    def required(name: str) -> bytes:
        if project / name not in files:
            raise ValueError(f"missing {name}")
        return files[project / name]

    def binary(name: str, size: int, header: bytes, start: int) -> bytes:
        data = required(name)
        if len(data) != size or not data.startswith(header):
            raise ValueError(f"{name} unexpected size, header or version")
        if stored_checksum(data) != sum(data[start:-2]) & 0xFFFF:
            raise ValueError(f"{name} checksum mismatch")
        return data

    info = read_project(required("project.work"), project, files)
    binary("markers.work", bank.MARKERS_SIZE, bank._MARKERS_HEADER, bank.MARKERS_CHECKSUM_START)
    for i in range(1, 9):
        binary(
            f"arr{i:02}.work", bank.ARRANGEMENT_SIZE, bank._ARRANGEMENT_HEADER,
            bank.ARRANGEMENT_CHECKSUM_START,
        )
    for i in range(1, 17):
        name = f"bank{i:02}.work"
        data = binary(name, bank.BANK_SIZE, bank._BANK_HEADER, bank.BANK_CHECKSUM_START)
        _validate_bank(name, data)
    return info


def _part_default_offsets(track: int) -> Iterator[tuple[int, int]]:
    """Yield the machine and Flex slot offsets in every working and saved Part."""
    for part in range(bank.PART_COUNT):
        base = bank.PART_BASE + part * bank.PART_SIZE
        machine = base + bank.MACHINE_BASE + track
        slot = base + bank.SLOT_BASE + track * bank.SLOT_STRIDE + bank.FLEX_SLOT_FIELD
        yield machine, slot


def shared_defaults(
    data: bytes, patterns: Sequence[int], tracks: int, project: Project,
) -> dict[int, int]:
    """Protect defaults used by unpicked patterns without interpreting Part links."""
    shared = {}
    for track in range(tracks):
        empty = bank._audio_track(track)
        for number in range(1, 17):
            if number in patterns:
                continue
            start = _pattern(number) + bank.AUDIO_TRACK_BASE + track * bank.AUDIO_TRACK_SIZE
            audio = data[start : start + bank.AUDIO_TRACK_SIZE]
            if (
                audio[:bank.TRACK_LENGTH] == empty[:bank.TRACK_LENGTH]
                and audio[bank.TRACK_SCALE + 1:] == empty[bank.TRACK_SCALE + 1:]
            ):
                continue
            where = f"unpicked pattern {number} shares track {track + 1}"
            defaults = [(data[m], data[s] + 1) for m, s in _part_default_offsets(track)]
            machine, slot = defaults[0]
            for copy, (other_machine, other_slot) in enumerate(defaults[1:], 1):
                if (other_machine, other_slot) != defaults[0]:
                    saved, part = divmod(copy, bank.PART_COUNT // 2)
                    kind = "saved" if saved else "working"
                    raise ValueError(
                        f"{where} with different (machine, Flex slot) values in "
                        f"working Part 1 ({machine}, {slot:03}) and "
                        f"{kind} Part {part + 1} ({other_machine}, {other_slot:03})"
                    )
            if machine != bank.MACHINE_FLEX or slot > 128 or slot not in project.flex:
                raise ValueError(
                    f"{where} without one assigned Flex default across working and saved Parts"
                )
            shared[track] = slot
            break
    return shared


def fill_bank(
    original: bytes, patterns: Sequence[int], breaks: Sequence[Break],
    track_slots: Mapping[int, int], *, bars: int = 4,
    groove: float = 0.0, groove_seed: int | None = None,
    groove_template: GrooveTemplate | None = None, micro_timing: bool = False,
) -> bytes:
    _check_groove(bars, groove)
    _check_micro_timing(groove, micro_timing)
    if len(patterns) != len(breaks):
        raise ValueError("expected one break per selected pattern")
    hits, micro = [p.hits for p in breaks], None
    if bars == 4:
        # write_existing supplies the bank seed. Standalone breaks carry no seed.
        timing_seed = 0 if groove_seed is None else groove_seed
        hits, micro = _groove_breaks(
            breaks, (number - 1 for number in patterns), seed=timing_seed, intensity=groove,
            template=groove_template,
        )
    # The scratch bank's tempo is never copied.
    generated = _break_bank(120, hits, track_slots, bars=bars, micro=micro,
        micro_timing=micro_timing,
    )
    result = bytearray(original)
    for index, number in enumerate(patterns, 1):
        start, source = _pattern(number), _pattern(index)
        # Keep the six bytes after scale mode (including Part link and tempo).
        length = bank.PATTERN_SCALE_MODE + 1
        result[start : start + length] = generated[source : source + length]
    for track in track_slots:
        for machine, field in _part_default_offsets(track):
            result[machine] = generated[machine]
            result[field] = generated[field]
    bank.seal_bank(result)
    return bytes(result)
