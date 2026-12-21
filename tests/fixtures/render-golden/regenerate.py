"""Rewrite the golden render fixtures: ``python tests/fixtures/render-golden/regenerate.py``.

Run it only when the reference renderer or a synthetic kit changes on
purpose, bump ``RENDER_VERSION`` if the audio meaning changed, and review
the diff. Each case keeps its ``request`` (the ``pattern.render`` params) and
rewrites ``expected`` from a fresh render with ``audition/render.py``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ghostbreak.audition.pattern_render import render_pattern
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import Groove, PatternDocument, Provenance, Step, Track

HERE = Path(__file__).resolve().parent
SCHEMA = "ghostbreak.render-golden/1"
RMS_TOLERANCE = 5e-4
PEAK_TOLERANCE = 5e-4


def _short_pattern() -> PatternDocument:
    plan = {
        0: ("kick", [(1, 120, 0), (9, 110, -2)]),
        1: ("snare", [(5, 118, 0), (13, 100, 4)]),
        2: ("hat", [(s, 60 + 8 * (s % 4), (i % 3) - 1) for i, s in enumerate(range(1, 17, 2))]),
        4: ("clap", [(8, 96, 0), (16, 80, 0)]),
    }
    seq = 0
    tracks = []
    for index, (name, trigs) in plan.items():
        steps = []
        for step, velocity, ticks in trigs:
            steps.append(Step(step, velocity, seq, micro_ticks=ticks))
            seq += 1
        tracks.append(Track(index, tuple(steps), name))
    return PatternDocument(
        style="golden-short",
        bpm_hint=100,
        tracks=tuple(tracks),
        length=16,
        groove=Groove("explicit"),
        provenance=Provenance(generator="render-golden"),
    )


def cases() -> list[dict]:
    dnb = generate_pattern_bank(1, 1, ["DnB"])[0]
    house = generate_pattern_bank(3, 1, ["house"], groove_intensity=1.0)[0]
    return [
        {
            "name": "dnb-bright-clean",
            "description": "Generated DnB break, default synthetic kit, 1X, no micro-timing.",
            "request": {"pattern": dnb.to_dict(), "kit": None, "tempo": None, "scale": "1X"},
        },
        {
            "name": "house-dark-lofi-groove",
            "description": "Generated house break with generated groove on the dark-lofi kit.",
            "request": {
                "pattern": house.to_dict(),
                "kit": {"kind": "synthetic", "family": "dark-lofi", "seed": 5},
                "tempo": None,
                "scale": "1X",
            },
        },
        {
            "name": "short-half-scale-custom-kit",
            "description": (
                "Hand-built 16-step pattern at 1/2X with a tempo override, explicit "
                "micro-ticks and a custom track-to-voice map that voices track 4."
            ),
            "request": {
                "pattern": _short_pattern().to_dict(),
                "kit": {
                    "kind": "synthetic",
                    "family": "bright-clean",
                    "seed": 2,
                    "tracks": {"0": "kick", "1": "ghost_snare", "2": "shaker", "4": "clap"},
                },
                "tempo": 90,
                "scale": "1/2X",
            },
        },
    ]


def expected_for(request: dict) -> dict:
    document = PatternDocument.from_dict(request["pattern"])
    with tempfile.TemporaryDirectory() as scratch:
        result = render_pattern(
            document,
            request["kit"],
            tempo=request["tempo"],
            scale=request["scale"],
            cache_dir=scratch,
        )
    return {
        "sha256": result.sha256,
        "render_version": result.render_version,
        "sample_rate": result.sample_rate,
        "channels": result.channels,
        "bit_depth": result.bit_depth,
        "frames": result.frames,
        "rms": round(result.rms, 6),
        "rms_tolerance": RMS_TOLERANCE,
        "peak": round(result.peak, 6),
        "peak_tolerance": PEAK_TOLERANCE,
    }


def main() -> int:
    for case in cases():
        case["schema"] = SCHEMA
        case["expected"] = expected_for(case["request"])
        ordered = {key: case[key] for key in ("schema", "name", "description", "request", "expected")}
        path = HERE / f"{case['name']}.json"
        path.write_text(json.dumps(ordered, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(path.name, case["expected"]["sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
