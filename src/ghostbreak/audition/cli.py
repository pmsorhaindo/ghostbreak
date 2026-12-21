"""``ghostbreak-audition`` — private level-matched blind A/B sessions (#80).

WAV pair export under ``data/private/`` is the primary listening path.
Optional ``--afplay`` uses macOS ``afplay`` after each export. Stdin is
read through an injectable function so tests can drive votes without a TTY.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TextIO

import numpy as np

from ghostbreak.audition.features import FEATURE_FIELDS, load_features_by_sha
from ghostbreak.audition.render import SAMPLE_RATE
from ghostbreak.audition.session import (
    AuditionPair,
    InputFn,
    build_session,
    collect_vote,
    export_session_wavs,
    log_trial,
    play_afplay,
)
from ghostbreak.generator import generate_bank
from ghostbreak.kits import Kit, KitEntry, kit_id, load_kit
from ghostbreak.samples.audio import read_audio
from ghostbreak.samples.features import (
    CACHE_VERSION,
    CALIBRATION_VERSION,
    DEFAULT_FEATURES,
)
from ghostbreak.samples.resample import resample_to_44100


PATTERNS_COMMAND = "patterns"


def main(
    argv: list[str] | None = None,
    *,
    input_fn: InputFn | None = None,
    stdin: TextIO | None = None,
) -> int:
    tokens = sys.argv[1:] if argv is None else list(argv)
    if tokens[:1] == [PATTERNS_COMMAND]:
        from ghostbreak.audition.pattern_cli import main as patterns_main

        return patterns_main(tokens[1:], input_fn=input_fn, stdin=stdin)

    parser = argparse.ArgumentParser(
        prog="ghostbreak-audition",
        description=(
            "Render kit A/B pairs offline, export level-matched WAV pairs "
            "under data/private/, collect blind votes into the ratings log."
        ),
        epilog="For pattern A/B rating run: ghostbreak-audition patterns --help",
    )
    parser.add_argument("--seed", type=int, required=True, help="session + pattern seed")
    parser.add_argument(
        "--pairs",
        type=int,
        default=4,
        help="number of unique kit pairs (session also adds one repeat)",
    )
    parser.add_argument(
        "--kits",
        nargs="+",
        help="kit names under data/private/kits/ (need at least two)",
    )
    parser.add_argument(
        "--pool",
        type=Path,
        help="sample pool root for resolving kit relative_path entries",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="use in-memory click kits (no pool); for dry runs and tests",
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=None,
        help=(
            "sample descriptor cache keyed by sha256 for the ratings log "
            f"(default {DEFAULT_FEATURES}); ignored with --synthetic"
        ),
    )
    parser.add_argument(
        "--style",
        default="jungle",
        help="generator style when building breaks (default jungle)",
    )
    parser.add_argument("--bpm", type=float, default=None, help="override tempo")
    parser.add_argument(
        "--scale",
        default="1X",
        choices=("1X", "1/2X", "1/4X"),
        help="pattern scale for step length",
    )
    parser.add_argument(
        "--bars",
        type=int,
        default=4,
        help="bars recorded in the ratings log (default 4)",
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
        help="override data/private/ratings/kit-ab.jsonl",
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
    args = parser.parse_args(argv)

    try:
        pairs = _build_pairs(args)
        session = build_session(
            pairs,
            args.seed,
            root=args.session_root,
        )
        wavs = export_session_wavs(session)
        print(
            f"session {session.session_id}: {len(session.trials)} trials "
            f"({sum(t.is_repeat for t in session.trials)} repeat) under {session.root}"
        )
        for (path_1, path_2), trial in zip(wavs, session.trials, strict=True):
            print(f"  trial {trial.index:02d}: {path_1.name} / {path_2.name}")
            if args.afplay:
                play_afplay(path_1)
                play_afplay(path_2)
            if args.export_only:
                continue
            collect_vote(trial, input_fn=input_fn, stdin=stdin or sys.stdin)
            log_trial(session, trial, ratings_path=args.ratings)
            print(f"  logged vote={trial.vote} tags={trial.tags}")
    except (ValueError, TypeError, OSError, RuntimeError, EOFError) as exc:
        print(f"ghostbreak-audition: {exc}", file=sys.stderr)
        return 2
    return 0


def _build_pairs(args: argparse.Namespace) -> list[AuditionPair]:
    if args.pairs < 1:
        raise ValueError("--pairs must be at least 1")
    breaks = generate_bank(args.seed, count=min(16, max(args.pairs, 1)), styles=[args.style])
    tempo = float(args.bpm) if args.bpm is not None else float(breaks[0].bpm_hint)

    if args.synthetic:
        kits = [_synthetic_kit(i, style=args.style) for i in range(max(2, args.pairs + 1))]
        voices = {
            kit_id(kit): _click_voices(seed=i, gain=0.2 + 0.05 * i)
            for i, kit in enumerate(kits)
        }
        features_by_sha = _synthetic_features(kits)
    else:
        if not args.kits or len(args.kits) < 2:
            raise ValueError("pass at least two --kits, or use --synthetic")
        if args.pool is None:
            raise ValueError("--pool is required when loading kits")
        kits = [load_kit(name) for name in args.kits]
        voices = {
            kit_id(kit): _load_kit_voices(kit, args.pool) for kit in kits
        }
        features_by_sha = load_features_by_sha(args.features)
        core_shas = {
            entry.sha256 for kit in kits for entry in kit.core.values()
        }
        missing = sorted(sha[:12] for sha in core_shas - features_by_sha.keys())
        if len(missing) == len(core_shas):
            raise ValueError(
                "feature cache has no rows for any kit core sample; "
                "feature differences would all be zeros (check --features)"
            )
        if missing:
            print(
                "ghostbreak-audition: warning: no descriptors for core samples "
                f"{', '.join(missing)}…; their feature deltas log as zeros",
                file=sys.stderr,
            )

    pairs: list[AuditionPair] = []
    for index in range(args.pairs):
        kit_a = kits[index % len(kits)]
        kit_b = kits[(index + 1) % len(kits)]
        if kit_id(kit_a) == kit_id(kit_b):
            kit_b = kits[(index + 2) % len(kits)]
        pattern = breaks[index % len(breaks)]
        pairs.append(
            AuditionPair(
                break_=pattern,
                kit_a=kit_a,
                kit_b=kit_b,
                kit_a_voices=voices[kit_id(kit_a)],
                kit_b_voices=voices[kit_id(kit_b)],
                tempo=tempo,
                style=pattern.style,
                pattern_seed=args.seed,
                bars=args.bars,
                scale=args.scale,
                features_by_sha=features_by_sha,
            )
        )
    return pairs


def _synthetic_kit(index: int, *, style: str) -> Kit:
    digest = f"{index:064x}"
    return Kit(
        style=style,
        seed=index,
        core={
            "kick": KitEntry(digest, f"synth/kick_{index}.wav"),
            "snare": KitEntry(f"{index + 1:064x}", f"synth/snare_{index}.wav"),
            "hat": KitEntry(f"{index + 2:064x}", f"synth/hat_{index}.wav"),
        },
        variants={},
        config_hash="synthetic",
        index_hash="synthetic",
        cache_version=CACHE_VERSION,
        calibration_version=CALIBRATION_VERSION,
    )


def _synthetic_features(kits: list[Kit]) -> dict[str, dict[str, float]]:
    """Distinct per-sha descriptors so synthetic logs carry non-zero deltas."""

    rows: dict[str, dict[str, float]] = {}
    for kit in kits:
        for entry in kit.core.values():
            level = int(entry.sha256, 16) + 1
            rows[entry.sha256] = {
                field: (position + 1) * (1.0 + 0.1 * level)
                for position, field in enumerate(FEATURE_FIELDS)
            }
    return rows


def _click_voices(*, seed: int, gain: float) -> dict[int, np.ndarray]:
    """One-sample clicks per track so onset tests stay exact."""

    rng = np.random.default_rng(seed)
    voices: dict[int, np.ndarray] = {}
    for track in range(3):
        click = np.zeros(8, dtype=np.float64)
        click[0] = gain * (0.8 + 0.2 * float(rng.random()))
        voices[track] = click
    return voices


def _load_kit_voices(kit: Kit, pool: Path) -> dict[int, np.ndarray]:
    role_track = {"kick": 0, "snare": 1, "hat": 2, "perc": 3}
    voices: dict[int, np.ndarray] = {}
    for role, track in role_track.items():
        entry = kit.core.get(role)
        if entry is None:
            continue
        path = pool / entry.relative_path
        data = read_audio(path)
        samples = data.samples
        if data.info.sample_rate != SAMPLE_RATE:
            samples = resample_to_44100(samples, data.info.sample_rate)
        voices[track] = samples
    if not voices:
        raise ValueError(f"kit {kit_id(kit)[:12]}… has no loadable core voices")
    return voices


if __name__ == "__main__":
    raise SystemExit(main())
