"""The groove options shared by the bank-writing command lines. See docs/groove.md."""

from __future__ import annotations

import argparse
from typing import Any


def add_groove_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--groove", type=float, default=0.0, help="groove intensity, 0 (on the grid) to 1"
    )
    parser.add_argument(
        "--groove-seed", type=int, help="seed of the timing variation (default --seed)"
    )
    parser.add_argument(
        "--groove-template",
        metavar="ID",
        help=(
            "a style, a subgenre such as jungle-chopped, or an id mined with "
            "ghostbreak-groove-mine (default: each pattern's own style)"
        ),
    )
    parser.add_argument(
        "--micro-timing",
        action="store_true",
        help="allow --groove to write micro-timing bytes (unverified on hardware, #19)",
    )


def groove_options(args: argparse.Namespace) -> dict[str, Any]:
    """Keyword arguments for the writers. Raises ``ValueError`` for an unknown template."""

    template = None
    if args.groove_template is not None:
        # The miner pulls in the audio stack, which a plain write does not need.
        from ghostbreak.groove import find_template, read_private_pool

        template = find_template(args.groove_template, read_private_pool())
    return {
        "groove": args.groove,
        "groove_seed": args.groove_seed,
        "groove_template": template,
        "micro_timing": args.micro_timing,
    }
