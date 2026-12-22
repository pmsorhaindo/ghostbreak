"""Mine private loops into a groove pool. No file name, path or audio is kept or printed."""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import NoReturn

from ghostbreak.generator import STYLES
from ghostbreak.groove.analyzer import LoopAnalysis, analyze_loop
from ghostbreak.groove.private import file_identity, is_inside, private_json, private_root
from ghostbreak.groove.templates import (
    KINDS, GrooveProfile, layer_toploop, pool_loops, read_pool, write_pool,
)
from ghostbreak.groove.texture import LoopTexture, measure_texture
from ghostbreak.groove.toploop import TOP_ROLES, is_toploop
from ghostbreak.samples.audio import read_audio

DEFAULT_OUTPUT = Path("groove", "templates.json")
"""Relative to the private root."""
DEFAULT_MIN_FIT = 0.6
_EXTENSIONS = {".wav", ".aif", ".aiff"}
_BPM = re.compile(r"(?<![0-9.])([0-9]{2,3})[ _-]?bpm", re.IGNORECASE)

_Loop = tuple[LoopAnalysis, LoopTexture]


def _sources(folder: Path) -> Iterator[Path]:
    for path in sorted(folder.iterdir()):
        if path.is_symlink() or path.name.startswith("."):
            continue
        if path.is_dir():
            yield from _sources(path)
        elif path.suffix.casefold() in _EXTENSIONS and path.is_file():
            yield path


def _named_bpm(path: Path) -> float | None:
    """Tempo from a name such as ``x_174bpm``. Used for the fit, never stored."""

    match = _BPM.search(path.stem)
    return float(match[1]) if match and 30 <= int(match[1]) <= 300 else None


class _QuietParser(argparse.ArgumentParser):
    """argparse quotes the offending argument, which may be a private path."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: invalid arguments, not repeated here as they may be private\n")


def mine_folders(
    folders: list[Path], *, kind: str = "auto", bpm: float | None = None,
    min_fit: float = DEFAULT_MIN_FIT,
) -> tuple[dict[str, list[_Loop]], Counter[str]]:
    """Return analysed loops by kind and the count of skipped files by reason.

    A file reached twice, through repeated or nested folders or a hard link,
    counts once: ``shareable`` relies on the number of distinct loops.
    """

    found: dict[str, list[_Loop]] = {"break": [], "toploop": []}
    skipped: Counter[str] = Counter()
    seen: set[tuple[int, int]] = set()  # Never leaves this function.
    for path in (path for folder in folders for path in _sources(folder)):
        try:
            identity = file_identity(path)
            if identity in seen:
                skipped["same file again"] += 1
                continue
            seen.add(identity)
            audio = read_audio(path)
        except (OSError, ValueError):
            skipped["unreadable"] += 1
            continue
        try:
            rate = audio.info.sample_rate
            tempo = bpm if bpm is not None else _named_bpm(path)
            roles = {"allowed_roles": TOP_ROLES} if kind == "toploop" else {}
            loop = analyze_loop(audio.samples, rate, bpm=tempo, **roles)
            texture = measure_texture(audio.samples, rate)
        except ValueError:
            skipped["not a measurable loop"] += 1
            continue
        if loop.fit < min_fit:
            skipped["poor grid fit"] += 1
            continue
        label = kind if kind != "auto" else "toploop" if is_toploop(loop) else "break"
        found[label].append((loop, texture))
    return found, skipped


def _build(
    template_id: str, found: dict[str, list[_Loop]], style: str | None
) -> list[GrooveProfile]:
    """One profile per kind found, plus their layered hybrid when both are."""

    mixed = all(found.values())
    profiles = []
    for kind, loops in found.items():
        if loops:
            name = f"{template_id}-{kind}" if mixed else template_id
            profiles.append(pool_loops(
                name, [loop for loop, _ in loops], [texture for _, texture in loops],
                kind=kind, style=style,
            ))
    if mixed:
        profiles.append(layer_toploop(template_id, *profiles))
    return profiles


def main(argv: list[str] | None = None) -> int:
    parser = _QuietParser(
        prog="ghostbreak-groove-mine",
        description=(
            "Measure the timing, dynamics and texture of drum breaks and top loops, and pool "
            "them into one anonymous groove template. Sources are only read."
        ),
    )
    parser.add_argument("folders", nargs="+", type=Path, help="folders of WAV or AIFF loops")
    parser.add_argument("--id", required=True, help="template id; do not use a pack name")
    parser.add_argument(
        "--kind", choices=("auto", *KINDS[:2]), default="auto",
        help="auto treats a loop without kick and snare as a top loop",
    )
    parser.add_argument("--style", choices=STYLES, help="generator style this feel suits")
    parser.add_argument("--bpm", type=float, help="tempo of every loop, if they share one")
    parser.add_argument(
        "--min-fit", type=float, default=DEFAULT_MIN_FIT,
        help=f"reject loops that agree less with a sixteenth grid (default {DEFAULT_MIN_FIT})",
    )
    parser.add_argument(
        "--output", type=Path,
        help="a .json under data/private/ (default data/private/groove/templates.json)",
    )
    args = parser.parse_intermixed_args(argv)

    try:
        folders = [folder.resolve() for folder in args.folders]
        if not all(folder.is_dir() for folder in folders):
            raise ValueError("a source folder does not exist")
        if args.bpm is not None and not 30 <= args.bpm <= 300:
            raise ValueError("--bpm must be between 30 and 300")
        if not 0 <= args.min_fit <= 1:
            raise ValueError("--min-fit must be between 0 and 1")
        output = private_json(args.output or private_root() / DEFAULT_OUTPUT)
        if is_inside(output, folders):
            raise ValueError("output must be outside the source folders")
        pool = read_pool(output) if output.exists() else {}
        found, skipped = mine_folders(
            folders, kind=args.kind, bpm=args.bpm, min_fit=args.min_fit
        )
        for reason, count in sorted(skipped.items()):
            print(f"skipped {count}: {reason}", file=sys.stderr)
        if dense := sum(loop.dense for loops in found.values() for loop, _ in loops):
            print(f"{dense} loops are so fast that quiet hits may be missing", file=sys.stderr)
        profiles = _build(args.id, found, args.style)
        if not profiles:
            raise ValueError("no loop could be measured")
        write_pool(output, {**pool, **{profile.id: profile for profile in profiles}}.values())
    except OSError as exc:
        # str(exc) would name the path.
        print(f"ghostbreak-groove-mine: {exc.strerror or 'file error'}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"ghostbreak-groove-mine: {exc}", file=sys.stderr)
        return 2

    for profile in profiles:
        print(
            f"{profile.id}: {profile.kind}, {profile.loops} loops, {profile.hits} hits, "
            f"swing {profile.template.swing:+d} ticks"
            + ("" if profile.shareable else " (too few loops to share)")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
