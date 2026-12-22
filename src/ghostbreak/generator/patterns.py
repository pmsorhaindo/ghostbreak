"""Four-bar breaks on a sixteenth-note grid. See docs/break-generator.md."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import product
from types import MappingProxyType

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
class GeneratorParams:
    """Tempo hint and per-opportunity probabilities for a generated break."""

    bpm: int
    extra_hat: float
    ghost: float
    perc: float
    fill: float

    def __post_init__(self) -> None:
        if type(self.bpm) is not int or not 1 <= self.bpm <= 2**31 - 1:
            raise ValueError("bpm must be a positive 32-bit integer")
        for name in ("extra_hat", "ghost", "perc", "fill"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a probability from 0 to 1")


STYLE_PARAMS = MappingProxyType({
    "DnB": GeneratorParams(172, extra_hat=0.25, ghost=0.30, perc=0.20, fill=0.50),
    "jungle": GeneratorParams(165, extra_hat=0.60, ghost=0.55, perc=0.40, fill=0.80),
    "house": GeneratorParams(124, extra_hat=0.20, ghost=0.10, perc=0.30, fill=0.20),
    "groovier techno": GeneratorParams(132, extra_hat=0.45, ghost=0.15, perc=0.65, fill=0.40),
})
STYLES = tuple(STYLE_PARAMS)

# One quiet hat just before a beat in each bar of a two-bar phrase.
# Only these pickups use multiples of four on the hat track. Sampling
# without replacement keeps all 16 rhythms distinct even without perc.
_PICKUPS = tuple(product((4, 8, 12, 16), repeat=2))


def generate_bank(
    seed: int, count: int = 16, styles: Sequence[str] | None = None,
    *, params: GeneratorParams | None = None,
) -> list[Break]:
    """Cycle through styles, using their defaults unless params overrides them."""

    return next(_bank_draws(seed, count, styles, params, _PICKUPS, _draw_break))


def _bank_draws(
    seed: int,
    count: int,
    styles: Sequence[str] | None,
    params: GeneratorParams | None,
    motifs: Sequence[tuple[int, int]],
    draw: Callable[[random.Random, str, GeneratorParams, tuple[int, int]], Break],
) -> Iterator[list[Break]]:
    """Draw banks with the same distinct hat motifs and style at each index.

    The first pass is the original generator. Only ranking consumes more draws.
    """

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

    if params is not None and not isinstance(params, GeneratorParams):
        raise TypeError("params must be GeneratorParams or None")
    rng = random.Random(seed)
    layout = [
        (styles[index % len(styles)], motif)
        for index, motif in enumerate(rng.sample(motifs, count))
    ]
    while True:
        yield [draw(rng, style, params or STYLE_PARAMS[style], motif) for style, motif in layout]


def _draw_break(
    rng: random.Random, style: str, params: GeneratorParams, phrase: tuple[int, int],
) -> Break:
    hits: list[Hit] = []
    for bar, pickup in enumerate(phrase * 2):
        hits.extend(_bar(rng, style, params, bar, pickup))
    return Break(style, params.bpm, tuple(hits))


def _bar(
    rng: random.Random, style: str, params: GeneratorParams, bar: int, pickup: int,
) -> list[Hit]:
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
        if rng.random() < params.ghost:
            add(_SNARE, step, rng.randint(36, 54))

    for beat in (1, 5, 9, 13):
        if style != "house":
            add(_HAT, beat, 92 if style == "DnB" else 68)
        add(_HAT, beat + 2, 68 if style == "DnB" else 92)
        if rng.random() < params.extra_hat:
            add(_HAT, beat + 1, 44)
    add(_HAT, pickup, 52)

    for step in (3, 6, 11, 14):
        if rng.random() < params.perc:
            add(_PERC, step, rng.randint(60, 84))

    if bar in (1, 3) and rng.random() < params.fill:
        if style == "jungle":
            add(_SNARE, 14, 58)
        add(_SNARE, 15, 76)
        add(_SNARE, 16, 96)

    return sorted(hits, key=lambda hit: (hit.step, hit.track))
