"""``ghostbreak-audition patterns`` — blind A/B pattern rating (#104 F1-D).

Generates seeded candidate pairs from the pattern bank, renders each pair with
one synthetic kit, level-matches the two sides, exports WAV pairs under
``data/private/audition-sessions/`` and appends each vote to the pattern
ratings store ``data/private/ratings/pattern-ab.jsonl``. Reading votes goes
through an injectable function and playback through an injectable player, so
tests drive the whole session without a TTY or audio device.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from ghostbreak.audition.pattern_render import DEFAULT_FAMILY
from ghostbreak.audition.pattern_session import (
    MAX_PAIRS,
    PlayFn,
    build_pattern_session,
    collect_pattern_vote,
    export_pattern_session_wavs,
    generate_candidate_pairs,
    log_pattern_trial,
    play_afplay,
)
from ghostbreak.audition.render import SCALES
from ghostbreak.audition.session import InputFn
from ghostbreak.patterns.learn import load_pattern_fit
from ghostbreak.patterns.ratings import PATTERN_RATINGS_FILE
from ghostbreak.samples.synth import FAMILIES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ghostbreak-audition patterns",
        description=(
            "Render pattern A/B pairs offline, export level-matched WAV pairs "
            "under data/private/, collect blind votes into the pattern ratings log."
        ),
    )
    parser.add_argument("--seed", type=int, required=True, help="session + bank seed")
    parser.add_argument(
        "--pairs",
        type=int,
        default=4,
        help=(
            f"number of unique pattern pairs, 1 to {MAX_PAIRS} "
            "(session also adds one repeat)"
        ),
    )
    parser.add_argument(
        "--active", nargs="?", const=True, type=Path, metavar="WEIGHTS",
        help="choose informative pairs using the private pattern fit or a neutral cold start",
    )
    parser.add_argument(
        "--style",
        default="jungle",
        help="generator style for the candidate bank (default jungle)",
    )
    parser.add_argument(
        "--groove-intensity",
        type=float,
        default=0.5,
        help="micro-timing intensity 0 to 1 for candidates (default 0.5)",
    )
    parser.add_argument("--bpm", type=float, default=None, help="override tempo")
    parser.add_argument(
        "--scale",
        default="1X",
        choices=SCALES,
        help="pattern scale for step length",
    )
    parser.add_argument(
        "--kit-family",
        default=DEFAULT_FAMILY,
        choices=sorted(FAMILIES),
        help=f"synthetic kit family for both sides (default {DEFAULT_FAMILY})",
    )
    parser.add_argument(
        "--kit-seed", type=int, default=0, help="synthetic kit seed (default 0)"
    )
    parser.add_argument(
        "--session-root",
        type=Path,
        default=None,
        help="override data/private/audition-sessions",
    )
    parser.add_argument(
        "--ratings",
        type=Path,
        default=None,
        help=f"override {PATTERN_RATINGS_FILE}",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="write WAV pairs and exit without voting",
    )
    parser.add_argument(
        "--afplay",
        action="store_true",
        help="optional macOS afplay of each WAV after export",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: InputFn | None = None,
    stdin: TextIO | None = None,
    play_fn: PlayFn | None = None,
) -> int:
    """Run a pattern audition session; return the process exit code."""

    args = build_parser().parse_args(None if argv is None else list(argv))
    player = play_fn or play_afplay
    try:
        if not 0.0 <= args.groove_intensity <= 1.0:
            raise ValueError("--groove-intensity must be between 0 and 1")
        if args.bpm is not None and not args.bpm > 0:
            raise ValueError("--bpm must be positive")
        model = None
        if args.active is not None:
            model = load_pattern_fit(None if args.active is True else args.active)
            if args.active is not True and model is None:
                raise ValueError(f"no pattern weights at {args.active}")
        pairs = generate_candidate_pairs(
            args.seed,
            args.pairs,
            style=args.style,
            groove_intensity=args.groove_intensity,
            bpm=args.bpm,
            scale=args.scale,
            active=args.active is not None,
            model=model,
        )
        session = build_pattern_session(pairs, args.seed, root=args.session_root)
        wavs = export_pattern_session_wavs(
            session,
            {"kind": "synthetic", "family": args.kit_family, "seed": args.kit_seed},
        )
        print(
            f"session {session.session_id}: {len(session.trials)} trials "
            f"({sum(t.is_repeat for t in session.trials)} repeat) under {session.root}"
        )
        for (path_1, path_2), trial in zip(wavs, session.trials, strict=True):
            print(f"  trial {trial.index:02d}: {path_1.name} / {path_2.name}")
            if args.afplay:
                player(path_1)
                player(path_2)
            if args.export_only:
                continue
            collect_pattern_vote(trial, input_fn=input_fn, stdin=stdin or sys.stdin)
            log_pattern_trial(session, trial, ratings_path=args.ratings)
            print(f"  logged vote={trial.vote} tags={trial.tags}")
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        EOFError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"ghostbreak-audition patterns: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
