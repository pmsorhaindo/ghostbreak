"""Four-bar breaks on a sixteenth-note grid. See docs/break-generator.md."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import product

from ghostbreak.project.breakbeat import Hit

_KICK, _SNARE, _HAT, _PERC = range(4)


@dataclass(frozen=True)
class Break:
    """One pattern in step then track order, with a suggested listening tempo."""

    style: str
    bpm_hint: int
    hits: tuple[Hit, ...]
    steps: int = field(default=64, init=False)


@dataclass(frozen=True)
class _Groove:
    bpm: int
    extra_hat: float
    ghost: float
    perc: float
    fill: float


_GROOVES = {
    "DnB": _Groove(172, extra_hat=0.25, ghost=0.30, perc=0.20, fill=0.50),
    "jungle": _Groove(165, extra_hat=0.60, ghost=0.55, perc=0.40, fill=0.80),
    "house": _Groove(124, extra_hat=0.20, ghost=0.10, perc=0.30, fill=0.20),
    "groovier techno": _Groove(132, extra_hat=0.45, ghost=0.15, perc=0.65, fill=0.40),
}
STYLES = tuple(_GROOVES)

# One quiet hat just before a beat in each bar of a two-bar phrase.
# Only these pickups use multiples of four on the hat track. Sampling
# without replacement keeps all 16 rhythms distinct even without perc.
_PICKUPS = tuple(product((4, 8, 12, 16), repeat=2))


def generate_bank(
    seed: int, count: int = 16, styles: Sequence[str] | None = None
) -> list[Break]:
    """Generate 1–16 distinct breaks, cycling through the styles in order."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an integer")
    if not 1 <= count <= 16:
        raise ValueError("count must be 1 to 16")
    if styles is None:
        styles = STYLES
    if isinstance(styles, str) or not isinstance(styles, Sequence):
        raise TypeError("styles must be an ordered sequence of style names")
    if not styles or any(style not in STYLES for style in styles):
        raise ValueError(f"choose at least one style from {STYLES}")

    rng = random.Random(seed)
    bank: list[Break] = []
    for index, phrase in enumerate(rng.sample(_PICKUPS, count)):
        style = styles[index % len(styles)]
        hits: list[Hit] = []
        for bar, pickup in enumerate(phrase * 2):
            hits.extend(_bar(rng, style, bar, pickup))
        bank.append(Break(style, _GROOVES[style].bpm, tuple(hits)))
    return bank


def _bar(rng: random.Random, style: str, bar: int, pickup: int) -> list[Hit]:
    groove = _GROOVES[style]
    hits: list[Hit] = []

    def add(track: int, step: int, velocity: int) -> None:
        hits.append(Hit(track, bar * 16 + step, velocity))

    add(_KICK, 1, 124)
    if style == "DnB":
        add(_KICK, 11, 112)
        if rng.random() < 0.5:
            add(_KICK, rng.choice((3, 8, 15)), 88)
    elif style == "jungle":
        add(_KICK, rng.choice((7, 8)), 96)
        add(_KICK, rng.choice((10, 11)), 110)
    else:
        for step in (5, 9, 13):
            add(_KICK, step, 116)
        if style == "groovier techno" and rng.random() < 0.5:
            add(_KICK, rng.choice((8, 16)), 82)

    if style != "groovier techno":
        add(_SNARE, 5, 122)
    add(_SNARE, 12 if style == "jungle" and bar == 3 else 13, 116)
    for step in (4, 7, 10):
        if rng.random() < groove.ghost:
            add(_SNARE, step, rng.randint(36, 54))

    for beat in (1, 5, 9, 13):
        if style != "house":
            add(_HAT, beat, 92 if style == "DnB" else 68)
        add(_HAT, beat + 2, 68 if style == "DnB" else 92)
        if rng.random() < groove.extra_hat:
            add(_HAT, beat + 1, 44)
    add(_HAT, pickup, 52)

    for step in (3, 6, 11, 14):
        if rng.random() < groove.perc:
            add(_PERC, step, rng.randint(60, 84))

    if bar in (1, 3) and rng.random() < groove.fill:
        if style == "jungle":
            add(_SNARE, 14, 58)
        add(_SNARE, 15, 76)
        add(_SNARE, 16, 96)

    return sorted(hits, key=lambda hit: (hit.step, hit.track))
