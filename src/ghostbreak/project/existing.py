"""Fill selected banks in a new copy of a local set. See docs/existing-project.md."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from ghostbreak.generator import GrooveTemplate, generate_bank, generate_phrase_bank
from ghostbreak.project.bankwrite import _timing_seed
from ghostbreak.project.card import CardWriteError, WrittenSet, _existing_dir, _segment
from ghostbreak.project.checksum import stored_checksum
from ghostbreak.project.existing_format import (
    add_samples,
    fill_bank,
    shared_defaults,
    validate_project,
)
from ghostbreak.project.groove_args import add_groove_arguments, groove_options
from ghostbreak.samples import import_samples
from ghostbreak.samples.index import DEFAULT_INDEX
from ghostbreak.samples.selection import _representative, assign_slots, select_samples


def _numbers(values: Iterable[int], label: str) -> list[int]:
    numbers = list(values)
    if not numbers or any(type(n) is not int or not 1 <= n <= 16 for n in numbers):
        raise ValueError(f"choose {label} from 1 to 16")
    return sorted(set(numbers))


def _snapshot(root: Path) -> tuple[list[Path], dict[Path, bytes]]:
    """Read regular files without following links. Include empty directories."""
    dirs = []
    files = {}
    flags = os.O_RDONLY | os.O_NOFOLLOW

    def visit(folder: int, relative: Path) -> None:
        names = sorted(os.listdir(folder))
        if len(set(map(str.casefold, names))) != len(names):
            raise CardWriteError("source names collide ignoring case")
        for name in names:
            path = relative / name
            mode = os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode
            if stat.S_ISDIR(mode):
                dirs.append(path)
                child = os.open(name, flags | os.O_DIRECTORY, dir_fd=folder)
                try:
                    visit(child, path)
                finally:
                    os.close(child)
            elif stat.S_ISREG(mode):
                with os.fdopen(os.open(name, flags, dir_fd=folder), "rb") as stream:
                    files[path] = stream.read()
            else:
                raise CardWriteError(f"refusing symbolic link or special file {path}")

    folder = os.open(root, flags | os.O_DIRECTORY)
    try:
        visit(folder, Path())
    finally:
        os.close(folder)
    return dirs, files


def _source_project(card: Path, source: Path) -> Path:
    source = source.absolute()
    root = card.absolute()
    if not source.is_relative_to(root):
        root = card.resolve()
    if not source.is_relative_to(root):
        raise CardWriteError("source is outside the card folder")
    relative = source.relative_to(root)
    if len(relative.parts) < 2 or ".." in relative.parts or relative.name.casefold() == "audio":
        raise CardWriteError("expected a source set/project under the card folder")
    current = card.resolve()
    for part in relative.parts:
        current /= part
        if current.is_symlink() or not current.is_dir():
            raise CardWriteError("source must be a directory without symbolic links")
    return current


def _new_pool(audio: Path, files: Iterable[Path]) -> Path:
    # The importer may replace exact matches in an existing pool. Always
    # give it an empty subfolder, even when filling a previously filled set.
    taken = {p.name.casefold() for p in audio.iterdir()}
    taken.update(p.name.casefold() for p in files if p.parent == Path("AUDIO"))
    name = "GHOST"
    suffix = 2
    while name.casefold() in taken:
        name = f"GHOST-{suffix}"
        suffix += 1
    pool = audio / name
    pool.mkdir()
    return pool


def write_existing(
    card_folder: str | Path,
    source: str | Path,
    dest_set: str,
    rows: Iterable[Mapping[str, object]],
    source_pool: str | Path,
    *,
    banks: Iterable[int],
    patterns: Iterable[int] = range(1, 17),
    seed: int,
    bars: int = 4,
    groove: float = 0.0,
    groove_seed: int | None = None,
    groove_template: GrooveTemplate | None = None,
    micro_timing: bool = False,
) -> WrittenSet:
    """Copy the source project's whole set and fill one-based banks and patterns.

    ``groove``, ``groove_seed``, ``groove_template`` and ``micro_timing`` work as
    in :func:`~ghostbreak.project.bankwrite.write_bank`.
    """
    timing_seed = _timing_seed(seed, groove_seed, bars, groove, micro_timing, groove_template)
    selected = _numbers(banks, "banks")
    picked = _numbers(patterns, "patterns")
    if Path(card_folder).is_symlink():
        raise CardWriteError("refusing a symbolic link as the card folder")
    card = _existing_dir(card_folder)
    dest = card / _segment(dest_set, "set name")
    if any(entry.name.casefold() == dest.name.casefold() for entry in card.iterdir()):
        raise CardWriteError("refusing to write into an existing set or in place")
    source_dir = _source_project(Path(card_folder), Path(source))
    project = Path(source_dir.name)
    dirs, files = _snapshot(source_dir.parent)
    if Path("AUDIO") not in dirs or project not in dirs:
        raise CardWriteError("source set needs AUDIO and the named project")
    info = validate_project(files, project)

    rhythms = {
        project / f"bank{n:02}.work": (
            n,
            generate_bank(seed + n - 1, count=len(picked))
            if type(bars) is int and bars == 4
            else generate_phrase_bank(seed + n - 1, count=len(picked), bars=bars),
        )
        for n in selected
    }
    representatives = [_representative(group) for _, group in rhythms.values()]
    kits = select_samples(representatives, rows, seed=seed)
    defaults = {}
    needed = {}
    for path, kit in zip(rhythms, kits, strict=True):
        defaults[path] = shared_defaults(files[path], picked, len(kit), info)
        needed[path] = {i: sample for i, sample in enumerate(kit) if i not in defaults[path]}

    sources = list(assign_slots(tuple(tracks.values()) for tracks in needed.values()))
    slots = info.allocate(len(sources))
    assigned = dict(zip(sources, slots, strict=True))
    for path, (n, group) in rhythms.items():
        new = {i: assigned[sample] for i, sample in needed[path].items()}
        files[path] = fill_bank(
            files[path], picked, group, defaults[path] | new, bars=bars, groove=groove,
            groove_seed=timing_seed + n - 1, groove_template=groove_template,
            micro_timing=micro_timing,
        )

    root = Path(source_pool).resolve()
    if dest.is_relative_to(root):
        raise ValueError("destination must be outside the source pool")
    inputs = [root / path for path in sources]
    if any(not p.resolve().is_relative_to(root) or not p.is_file() for p in inputs):
        raise ValueError("missing sample or source outside the indexed pool")

    audio = dest / "AUDIO"
    text, markers = project / "project.work", project / "markers.work"
    dest.mkdir()  # A failed exclusive create must never enter cleanup.
    try:
        for folder in dirs:
            (dest / folder).mkdir()
        copies = ()
        if inputs:
            copies = import_samples(inputs, _new_pool(audio, files), dither_seed=0).samples
        files[text], files[markers] = add_samples(info, files[text], files[markers], slots, copies)
        for path, data in files.items():
            (dest / path).write_bytes(data)
        checksums = tuple(
            stored_checksum(files[project / f"bank{n:02}.work"]) for n in range(1, 17)
        )
        return WrittenSet(card, dest, audio, dest / project, copies, dest / text, checksums)
    except BaseException:
        shutil.rmtree(dest)
        raise


def _ranges(value: str) -> list[int]:
    numbers = []
    for item in value.split(","):
        left, sep, right = item.partition("-")
        start = int(left)
        stop = int(right) if sep else start
        if not 1 <= start <= stop <= 16:
            raise argparse.ArgumentTypeError("expected numbers or ascending ranges in 1–16")
        numbers.extend(range(start, stop + 1))
    return numbers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path, help="existing local card folder")
    parser.add_argument("--source", type=Path, required=True, help="copied project directory")
    parser.add_argument("--dest-set", required=True, help="new set name")
    parser.add_argument("--banks", type=_ranges, required=True, help="e.g. 2,3,5-8")
    parser.add_argument("--patterns", type=_ranges, default="1-16", help="default 1-16")
    parser.add_argument("--bars", type=int, choices=(4, 8, 16), default=4, help="bars per break")
    parser.add_argument("--seed", type=int, required=True)
    add_groove_arguments(parser)
    parser.add_argument("--pool", type=Path, required=True, help="indexed one-shot folder")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args(argv)
    try:
        rows = json.loads(args.index.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not all(
            isinstance(row, dict) and "class" in row and "path" in row for row in rows
        ):
            raise ValueError("expected a sample index with class and path fields")
        written = write_existing(
            args.card, args.source, args.dest_set, rows, args.pool,
            banks=args.banks, patterns=args.patterns, seed=args.seed, bars=args.bars,
            **groove_options(args),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"existing: {exc}", file=sys.stderr)
        return 2
    print(
        f"wrote {written.set_dir.name}/{written.project_dir.name}, "
        f"{len(written.samples)} new Flex samples"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
