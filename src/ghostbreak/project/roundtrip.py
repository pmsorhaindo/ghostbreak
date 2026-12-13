"""Read-only comparison of a written project and a SAVE PROJECT copy."""

from __future__ import annotations

import argparse
import heapq
import json
import os
import re
import stat
import sys
from collections.abc import Iterator
from itertools import groupby, zip_longest
from pathlib import Path

from ghostbreak.project import bank
from ghostbreak.project.breakbeat import four_bar_break
from ghostbreak.project.checksum import stored_checksum, wrapping_sum

_CHECKSUM_START = {
    "bank": bank.BANK_CHECKSUM_START,
    "markers": bank.MARKERS_CHECKSUM_START,
    "arrangement": bank.ARRANGEMENT_CHECKSUM_START,
    "ot": 16,
}
_TAIL = {
    bank.PATTERN_PER_TRACK_MULTIPLIER: "per-track multiplier",
    bank.PATTERN_MASTER_LEN_PER_TRACK: "per-track master length",
    bank.PATTERN_MASTER_SCALE_PER_TRACK: "per-track master scale",
    bank.PATTERN_MASTER_LEN: "master length",
    bank.PATTERN_MASTER_SCALE: "master scale",
    bank.PATTERN_SCALE_MODE: "scale mode",
    0x8EE7: "part assignment",
    bank.PATTERN_TEMPO: "tempo",
    bank.PATTERN_TEMPO + 1: "tempo",
}
_PREVIEW = 16
_PROJECT_KEY = re.compile(rb"[A-Za-z0-9_]+(?==)|\[/?[A-Z]+\]")
# Per-track records populated by bank._part, relative to the PART header.
_PART_RECORDS = (
    (51, 30, "source values"),
    (291, 24, "LFO/amp/FX values"),
    (483, 30, "source setup"),
    (763, 30, "track setup"),
    (1003, 32, "MIDI values"),
    (1259, 36, "MIDI setup"),
    (1547, 12, "recorder setup"),
)


def _kind(path: Path) -> str:
    if path.suffix.lower() == ".ot":
        return "ot"
    if path.suffix.lower() in (".work", ".strd"):
        stem = path.stem.lower()
        if stem in ("project", "markers"):
            return stem
        if re.fullmatch(r"bank[0-9]+", stem):
            return "bank"
        if re.fullmatch(r"arr(?:angement)?[0-9]+", stem):
            return "arrangement"
    return "raw"


def _track_field(offset: int, midi: bool) -> str:
    if offset < 8:
        return "header"
    if offset == 8:
        return "track index"
    if offset == (bank.MIDI_LENGTH if midi else bank.TRACK_LENGTH):
        return "length"
    if offset == (bank.MIDI_SCALE if midi else bank.TRACK_SCALE):
        return "scale"
    if not midi:
        mask = (offset - bank.TRIG_MASK) // 8
        if 0 <= mask < 3:
            return ("trig mask", "trigless mask", "p-lock mask (+25)")[mask]
        if bank.MICRO_BASE <= offset < bank.MICRO_BASE + bank.MICRO_SIZE:
            return f"step {(offset - bank.MICRO_BASE) // 2 + 1} micro-timing/repeats/condition"
    step, byte = divmod(offset - (57 if midi else bank.PLOCK_BASE), bank.PLOCK_STRIDE)
    if 0 <= step < bank.PLOCK_STEPS:
        if not midi and byte == bank.AMP_VOL_INDEX:
            return f"step {step + 1} amp-volume p-lock"
        if not midi and byte in (30, 31):
            return f"step {step + 1} sample lock candidate +{byte}"
        return f"step {step + 1} p-lock"
    return "raw"


def _bank_field(offset: int) -> str:
    if offset < bank.PART_BASE:
        pattern, pos = divmod(offset - bank.PATTERN_BASE, bank.PATTERN_SIZE)
        prefix = f"pattern {pattern + 1} / "
        if pos < bank.AUDIO_TRACK_BASE:
            return prefix + "header"
        if pos < bank.MIDI_TRACK_BASE:
            track, byte = divmod(pos - bank.AUDIO_TRACK_BASE, bank.AUDIO_TRACK_SIZE)
            return prefix + f"track {track + 1} / " + _track_field(byte, False)
        if pos < bank.PATTERN_PER_TRACK_MULTIPLIER:
            track, byte = divmod(pos - bank.MIDI_TRACK_BASE, bank.MIDI_TRACK_SIZE)
            return prefix + f"MIDI track {track + 1} / " + _track_field(byte, True)
        return prefix + _TAIL.get(pos, "raw")

    part, pos = divmod(offset - bank.PART_BASE, bank.PART_SIZE)
    if part >= bank.PART_COUNT:
        if part == bank.PART_COUNT and 5 <= pos < 33:
            return f"part {(pos - 5) // 7 + 1} name"
        return "raw"
    copy, number = divmod(part, 4)
    prefix = f"{'saved' if copy else 'working'} part {number + 1} / "
    if pos <= 8:
        return prefix + ("header" if pos < 8 else "part index")
    track = pos - bank.MACHINE_BASE
    if 0 <= track < bank.AUDIO_TRACK_COUNT:
        return prefix + f"track {track + 1} / machine type"
    track, byte = divmod(pos - bank.SLOT_BASE, bank.SLOT_STRIDE)
    if 0 <= track < bank.AUDIO_TRACK_COUNT:
        slot = {0: "Static", bank.FLEX_SLOT_FIELD: "Flex", 4: "pickup"}.get(byte, "raw")
        return prefix + f"track {track + 1} / {slot} sample slot"
    for base, stride, name in _PART_RECORDS:
        track = (pos - base) // stride
        if 0 <= track < bank.AUDIO_TRACK_COUNT:
            return prefix + f"track {track + 1} / {name}"
    return prefix + "raw"


def _field(kind: str, data: bytes, offset: int) -> str:
    if kind == "raw":
        return "raw"
    if kind == "project":
        start = data.rfind(b"\n", 0, offset) + 1
        key = _PROJECT_KEY.match(data, start)
        return key[0].decode("ascii") if key else "raw"
    if kind != "ot" and offset < bank.PATTERN_BASE:
        return "version" if offset == 21 else "header"
    if len(data) >= _CHECKSUM_START[kind] + 2 and offset >= len(data) - 2:
        return "checksum"
    if kind == "ot":
        if offset in (0x2B, 0x2C):
            return "gain"
        return "header" if offset < 16 else "raw"
    if kind == "bank":
        return _bank_field(offset)
    if kind == "markers":
        slot, pos = divmod(offset - bank.PATTERN_BASE, bank.MARKER_RECORD_SIZE)
        if slot < 264 and pos < bank.MARKER_TRIM_END + 4:
            if slot < 128:
                name = f"Flex slot {slot + 1}"
            elif slot < 136:
                name = f"recorder buffer {slot - 127}"
            else:
                name = f"Static slot {slot - 135}"
            return name + (" / trim_start" if pos < bank.MARKER_TRIM_END else " / trim_end")
    return "raw"


def _runs(kind: str, written: bytes, saved: bytes) -> Iterator[dict]:
    """Split adjacent changes at field boundaries and at the shorter EOF."""
    start = None
    field = None
    shared = min(len(written), len(saved))
    for offset, (old, new) in enumerate(zip_longest(written, saved)):
        label = None
        if old != new:
            label = _field(kind, saved if old is None else written, offset)
            if old is not None and new is not None and len(written) != len(saved):
                other = _field(kind, saved, offset)
                if label != other:
                    label = f"{label} -> {other}"
        if label != field or offset == shared:
            if start is not None:
                yield _run(start, offset, field, written, saved)
            start = offset if label else None
            field = label
    if start is not None:
        yield _run(start, max(len(written), len(saved)), field, written, saved)


def _run(start: int, end: int, field: str, written: bytes, saved: bytes) -> dict:
    stop = min(end, start + _PREVIEW)
    return {
        "offset": start, "length": end - start, "field": field,
        "written": written[start:stop].hex(), "saved": saved[start:stop].hex(),
    }


def _pattern(data: bytes, base: int) -> dict:
    def pair(pos: int) -> list[int]:
        return list(data[base + pos : base + pos + 2])

    return {
        "master": pair(bank.PATTERN_MASTER_LEN),
        "per_track_master": pair(bank.PATTERN_MASTER_LEN_PER_TRACK),
        "multiplier": data[base + bank.PATTERN_PER_TRACK_MULTIPLIER],
        "mode": data[base + bank.PATTERN_SCALE_MODE],
        "audio": [
            pair(bank.AUDIO_TRACK_BASE + t * bank.AUDIO_TRACK_SIZE + bank.TRACK_LENGTH)
            for t in range(bank.AUDIO_TRACK_COUNT)
        ],
        "midi": [
            pair(bank.MIDI_TRACK_BASE + t * bank.MIDI_TRACK_SIZE + bank.MIDI_LENGTH)
            for t in range(bank.AUDIO_TRACK_COUNT)
        ],
    }


def _velocity_checks(data: bytes) -> list[dict]:
    """Compare the known bank 1 pattern 1 hits, including any removed locks."""
    checks = []
    for hit in four_bar_break():
        offset = (
            bank.PATTERN_BASE + bank.AUDIO_TRACK_BASE + hit.track * bank.AUDIO_TRACK_SIZE
            + bank.PLOCK_BASE + (hit.step - 1) * bank.PLOCK_STRIDE + bank.AMP_VOL_INDEX
        )
        expected = bank.velocity_to_amp_vol(hit.velocity)
        checks.append(
            {
                "track": hit.track + 1,
                "step": hit.step,
                "offset": offset,
                "velocity": hit.velocity,
                "expected": expected,
                "actual": data[offset],
                "match": data[offset] == expected,
            }
        )
    return checks


def _facts(path: Path, kind: str, data: bytes) -> dict:
    if kind == "project":
        match = re.search(rb"(?m)^OS_VERSION=([^\r\n]*)", data)
        return {"OS_VERSION": match[1].decode("ascii", "replace") if match else None}
    start = _CHECKSUM_START[kind]
    stored = stored_checksum(data) if len(data) >= 2 else None
    computed = wrapping_sum(data, start) if len(data) >= start + 2 else None
    facts = {
        "checksum": {
            "stored": stored,
            "recomputed": computed,
            "match": stored == computed if computed is not None else None,
        }
    }
    if kind != "ot":
        facts["version"] = data[21] if len(data) > 21 else None
    if kind == "bank":
        if len(data) != bank.BANK_SIZE:
            facts["warning"] = "unexpected bank size, skipping fixed-layout facts"
            return facts
        facts["patterns"] = [
            _pattern(data, bank.PATTERN_BASE + p * bank.PATTERN_SIZE)
            for p in range(bank.PATTERN_COUNT)
        ]
        facts["writer_flex_type"] = bank.MACHINE_FLEX
        facts["machine_types"] = []
        for part in range(bank.PART_COUNT):
            base = bank.PART_BASE + part * bank.PART_SIZE + bank.MACHINE_BASE
            facts["machine_types"].append(list(data[base : base + bank.AUDIO_TRACK_COUNT]))
        if path.stem.lower() == "bank01":
            facts["amp_volume"] = _velocity_checks(data)
    return facts


def _files(folder: Path, side: str) -> Iterator[tuple[Path, str, bytes]]:
    """Walk in path-component order. Never follow links, even at open time."""
    def walk(directory: int, relative: Path) -> Iterator[tuple[Path, str, bytes]]:
        for name in sorted(os.listdir(directory)):
            path = relative / name
            mode = os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode
            if stat.S_ISDIR(mode):
                child = os.open(name, flags | os.O_DIRECTORY, dir_fd=directory)
                try:
                    yield from walk(child, path)
                finally:
                    os.close(child)
            elif stat.S_ISREG(mode):
                with os.fdopen(os.open(name, flags, dir_fd=directory), "rb") as stream:
                    data = stream.read()
                yield path, side, data
            else:
                raise OSError(f"refusing symbolic link or special file {path}")

    flags = os.O_RDONLY | os.O_NOFOLLOW
    root = os.open(folder, flags | os.O_DIRECTORY)
    try:
        yield from walk(root, Path())
    finally:
        os.close(root)


def diff_projects(
    written: str | Path, saved: str | Path, *, max_diffs: int | None = None
) -> dict:
    """Return a JSON-ready report. The optional run limit applies across files."""
    if max_diffs is not None and max_diffs < 0:
        raise ValueError("max_diffs must be non-negative")
    files = {}
    facts = {}
    count = 0
    sources = _files(Path(written), "written"), _files(Path(saved), "saved")
    pairs = heapq.merge(*sources, key=lambda row: row[0])
    for path, group in groupby(pairs, key=lambda row: row[0]):
        name = path.as_posix()
        kind = _kind(path)
        copies = {side: data for _, side, data in group}
        old, new = copies.get("written"), copies.get("saved")
        if kind != "raw":
            facts[name] = {side: _facts(path, kind, data) for side, data in copies.items()}
        runs = []
        truncated = False
        if old is None:
            status = "extra"
        elif new is None:
            status = "missing"
        elif old == new:
            status = "identical"
        elif count == max_diffs:
            status = "changed"
            truncated = True
        else:
            status = "changed"
            for run in _runs(kind, old, new):
                if max_diffs is not None and count >= max_diffs:
                    truncated = True
                    break
                runs.append(run)
                count += 1
        files[name] = {
            "status": status,
            "written_size": len(old) if old is not None else None,
            "saved_size": len(new) if new is not None else None,
            "runs": runs,
            "truncated": truncated,
        }
    identical = all(file["status"] == "identical" for file in files.values())
    return {"identical": identical, "files": files, "facts": facts}


def _groups(rows: list) -> Iterator[tuple[str, object]]:
    """Label consecutive identical records by their 1-based range."""
    start = 1
    for value, group in groupby(rows):
        end = start + len(list(group)) - 1
        yield str(start) if start == end else f"{start}-{end}", value
        start = end + 1


def _bank_lines(facts: dict) -> Iterator[str]:
    def tracks(rows: list) -> str:
        return " ".join(f"{span}={value}" for span, value in _groups(rows))

    for span, p in _groups(facts["patterns"]):
        yield (
            f"pattern {span} length/scale master={p['master']} "
            f"per-track master={p['per_track_master']} mode={p['mode']} "
            f"multiplier={p['multiplier']} audio {tracks(p['audio'])} MIDI {tracks(p['midi'])}"
        )
    for span, machines in _groups(facts["machine_types"]):
        yield (
            f"part copies {span} machine type (writer Flex={facts['writer_flex_type']}) "
            f"tracks {tracks(machines)}"
        )
    if "amp_volume" in facts:
        checks = facts["amp_volume"]
        mapping = {check["velocity"]: check["expected"] for check in checks}
        bad = [check for check in checks if not check["match"]]
        yield (
            f"pattern 1 amp-volume p-lock velocity->expected {mapping} "
            f"({len(checks) - len(bad)}/{len(checks)} match)"
        )
        for check in bad:
            yield (
                f"track {check['track']} step {check['step']} velocity {check['velocity']} "
                f"expected {check['expected']} actual {check['actual']} MISMATCH"
            )


def format_report(report: dict) -> str:
    """Render a report with offsets in hex and facts in decimal."""
    lines = ["Identical" if report["identical"] else "Differences (written -> saved)"]
    for name, file in report["files"].items():
        lines.append(
            f"{name} {file['status']}  {file['written_size']} -> {file['saved_size']} bytes"
        )
        for run in file["runs"]:
            more = "..." if run["length"] > _PREVIEW else ""
            lines.append(
                f"  0x{run['offset']:06X} +{run['length']} {run['field']}  "
                f"{run['written'] or '-'} -> {run['saved'] or '-'}{more}"
            )
        if file["truncated"]:
            lines.append("  More runs omitted by --max-diffs")

    lines.append("\n1.40C facts (observed bytes, interpreted at writer offsets)")
    for name, sides in report["facts"].items():
        if sides.get("written") == sides.get("saved"):
            sides = {"both": sides["written"]}
        for side, facts in sides.items():
            label = f"{name} {side}"
            if "OS_VERSION" in facts:
                lines.append(f"{label} OS_VERSION={facts['OS_VERSION']!r}")
                continue
            if "version" in facts:
                label += f" version={facts['version']}"
            check = facts["checksum"]
            state = {True: "OK", False: "MISMATCH", None: "unavailable"}[check["match"]]
            lines.append(
                f"{label} checksum stored={check['stored']} "
                f"recomputed={check['recomputed']} {state}"
            )
            if "warning" in facts:
                lines.append(f"  {facts['warning']}")
            if "patterns" in facts:
                lines.extend(f"  {line}" for line in _bank_lines(facts))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ghostbreak.project.roundtrip",
        description="Compare a written project folder with its MKII SAVE PROJECT copy.",
    )
    parser.add_argument("written", type=Path)
    parser.add_argument("saved", type=Path)
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    parser.add_argument("--max-diffs", type=int, default=200, help="run limit (default 200)")
    args = parser.parse_args(argv)
    try:
        report = diff_projects(args.written, args.saved, max_diffs=args.max_diffs)
        print(json.dumps(report) if args.json else format_report(report))
    except (OSError, ValueError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 2
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
