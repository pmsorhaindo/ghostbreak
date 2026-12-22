"""Mine private loops into a groove pool. No file name, path or audio is kept or printed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NoReturn

from ghostbreak.generator import STYLES
from ghostbreak.groove.mining import (
    DEFAULT_MIN_FIT,
    MINE_KINDS,
    audio_files,
    build_profiles,
    check_anonymous,
    mine_loops,
    profile_ids,
    source_names,
)
from ghostbreak.groove.private import is_inside, private_json, private_root
from ghostbreak.groove.templates import POOL_FILE, check_learned_id, read_pool, write_pool


class _QuietParser(argparse.ArgumentParser):
    """argparse quotes the offending argument, which may be a private path."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: invalid arguments, not repeated here as they may be private\n")


def main(argv: list[str] | None = None) -> int:
    parser = _QuietParser(
        prog="ghostbreak-groove-mine",
        description=(
            "Measure the timing, dynamics and texture of drum breaks and top loops, and pool "
            "them into one anonymous groove template. Sources are only read."
        ),
    )
    parser.add_argument("folders", nargs="+", type=Path, help="folders of WAV or AIFF loops")
    parser.add_argument(
        "--id", required=True,
        help="template id; not a source's file, folder or pack name, nor a built-in id",
    )
    parser.add_argument(
        "--kind", choices=MINE_KINDS, default="auto",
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
        check_learned_id(args.id)
        given = [folder.absolute() for folder in args.folders]
        folders = [folder.resolve() for folder in args.folders]
        if not all(folder.is_dir() for folder in folders):
            raise ValueError("a source folder does not exist")
        if args.bpm is not None and not 30 <= args.bpm <= 300:
            raise ValueError("--bpm must be between 30 and 300")
        if not 0 <= args.min_fit <= 1:
            raise ValueError("--min-fit must be between 0 and 1")
        output = private_json(args.output or private_root() / POOL_FILE)
        if is_inside(output, folders):
            raise ValueError("output must be outside the source folders")
        pool = read_pool(output) if output.exists() else {}
        files = list(audio_files(folders))
        names = source_names([*given, *folders, *files])
        check_anonymous(profile_ids(args.id), names)
        found, skipped = mine_loops(files, kind=args.kind, bpm=args.bpm, min_fit=args.min_fit)
        for reason, count in sorted(skipped.items()):
            print(f"skipped {count}: {reason}", file=sys.stderr)
        if dense := sum(loop.dense for loops in found.values() for loop, _ in loops):
            print(f"{dense} loops are so fast that quiet hits may be missing", file=sys.stderr)
        profiles = build_profiles(args.id, found, args.style, sources=names)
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
