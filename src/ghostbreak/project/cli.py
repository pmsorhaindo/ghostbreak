"""``ghostbreak-project`` writes one milestone-1 set into a card folder.

The card folder is an argument. Nothing in this program names a home
directory or a user. An existing set folder is refused.
"""

from __future__ import annotations

import argparse
import sys

from ghostbreak.project.card import CardWriteError, write_break
from ghostbreak.project.project_text import DEFAULT_OS_VERSION


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ghostbreak-project",
        description=(
            "Write one 4-bar Octatrack break into a new set folder. "
            "The card folder must exist. The set folder must not."
        ),
    )
    parser.add_argument("card", help="existing card folder; the set is created inside it")
    parser.add_argument("--set", dest="set_name", required=True, help="new set folder name")
    parser.add_argument("--project", required=True, help="new project folder name")
    parser.add_argument("--kick", required=True, help="kick one-shot to copy into AUDIO")
    parser.add_argument("--snare", required=True, help="snare one-shot to copy into AUDIO")
    parser.add_argument("--hat", required=True, help="hat one-shot to copy into AUDIO")
    parser.add_argument("--bpm", type=int, default=165, help="integer tempo, default 165")
    parser.add_argument(
        "--os-version",
        default=DEFAULT_OS_VERSION,
        help="OS_VERSION string, default the surveyed 1.40 value",
    )
    args = parser.parse_args(argv)
    try:
        written = write_break(
            args.card,
            args.set_name,
            args.project,
            args.kick,
            args.snare,
            args.hat,
            bpm=args.bpm,
            os_version=args.os_version,
        )
    except (CardWriteError, ValueError, OSError, RuntimeError) as exc:
        print(f"ghostbreak-project: {exc}", file=sys.stderr)
        return 2
    checksum = written.bank_checksums[0]
    print(
        f"wrote {written.set_dir.name}/{written.project_dir.name} "
        f"at {args.bpm} BPM, bank01 checksum 0x{checksum:04X}, "
        f"OS_VERSION={args.os_version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
