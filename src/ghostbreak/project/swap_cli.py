"""``ghostbreak-swap`` writes a sibling project with re-pointed Flex slots.

The set folder already exists. A new project folder and ``AUDIO/<kit-id>/``
are created beside the source. See docs/kit-swap.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ghostbreak.project.card import CardWriteError
from ghostbreak.project.kitswap import swap_project_kit


def _slot_map(value: str) -> tuple[int, Path]:
    slot_text, sep, path_text = value.partition("=")
    if not sep or not slot_text or not path_text:
        raise argparse.ArgumentTypeError("expected SLOT=PATH, for example 1=kick.wav")
    if not slot_text.isdigit():
        raise argparse.ArgumentTypeError("slot must be an integer")
    return int(slot_text), Path(path_text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ghostbreak-swap",
        description=(
            "Re-skin a project by writing a sibling project in the same set. "
            "Banks and arrangements are copied byte for byte. Only mapped "
            "PATH= lines and markers.work trim records change."
        ),
    )
    parser.add_argument(
        "set_dir",
        help="existing set folder (contains AUDIO and the source project)",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="source project folder name inside the set",
    )
    parser.add_argument(
        "--project",
        required=True,
        help="new sibling project folder name",
    )
    parser.add_argument(
        "--kit-id",
        default=None,
        help="new AUDIO/<kit-id>/ folder for the imported one-shots (default: --project)",
    )
    parser.add_argument(
        "--map",
        dest="maps",
        metavar="SLOT=PATH",
        action="append",
        required=True,
        type=_slot_map,
        help="Flex slot to replacement one-shot; repeat for each mapped slot",
    )
    args = parser.parse_args(argv)
    mapping = {}
    for slot, path in args.maps:
        if slot in mapping:
            parser.error(f"Flex slot {slot} is mapped twice")
        mapping[slot] = path
    try:
        written = swap_project_kit(
            args.set_dir,
            args.source,
            args.project,
            mapping,
            kit_id=args.kit_id,
        )
    except (CardWriteError, ValueError, OSError, RuntimeError) as exc:
        print(f"ghostbreak-swap: {exc}", file=sys.stderr)
        return 2
    slots = ", ".join(f"{slot:03d}" for slot, _ in written.mapping)
    print(
        f"wrote {written.set_dir.name}/{written.project_dir.name} "
        f"with kit {written.kit_dir.name}, remapped slots {slots}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
