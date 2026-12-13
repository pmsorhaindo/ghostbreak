"""Four-bar phrases within a single 64-step pattern. See docs/phrase-breaks.md."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

from ghostbreak.generator.patterns import (
    STYLES, Break, _GROOVES, _HAT, _KICK, _PERC, _SNARE, generate_bank,
)
from ghostbreak.project.breakbeat import Hit


@dataclass(frozen=True, kw_only=True)
class PhraseBreak(Break):
    """A break whose step duration depends on its bar count."""

    bars: int


# The first two bars choose from four hat rhythms each. Drawing pairs without
# replacement keeps even a single-style bank distinct without percussion.
_HAT_PAIRS = tuple(product(range(4), repeat=2))
_QUARTER_HATS = ((1, 3), (2, 4), (1, 4), (2, 3))


def generate_phrase_bank(
    seed: int, count: int = 16, styles: Sequence[str] | None = None, *, bars: int = 4,
) -> list[Break]:
    """Return original Break objects for four bars and PhraseBreak objects for 8 or 16."""

    if type(bars) is not int or bars not in (4, 8, 16):
        raise ValueError("bars must be 4, 8 or 16")
    if bars == 4:
        return generate_bank(seed, count, styles)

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
    for index, pair in enumerate(rng.sample(_HAT_PAIRS, count)):
        style = styles[index % len(styles)]
        hits = []
        for bar in range(bars):
            phrase, position = divmod(bar, 4)
            motif = (pair[position % 2] + phrase + position // 2) % 4
            hits.extend(_bar(rng, style, bars, bar, motif))
        bank.append(
            PhraseBreak(style=style, bpm_hint=_GROOVES[style].bpm, hits=tuple(hits), bars=bars)
        )
    return bank


def _bar(rng: random.Random, style: str, bars: int, bar: int, motif: int) -> list[Hit]:
    width = 64 // bars
    eighths = width == 8
    beats = (1, 3, 5, 7) if eighths else (1, 2, 3, 4)
    groove = _GROOVES[style]
    fill = bar % 4 == 3
    final = bar == bars - 1
    # A roll replaces any backbeat on the same step.
    velocities: dict[tuple[int, int], int] = {}

    velocities[1, _KICK] = 124
    if style == "DnB":
        velocities[6 if eighths else 3, _KICK] = 112
        if eighths and rng.random() < 0.5:
            velocities[rng.choice((2, 8)), _KICK] = 88
    elif style == "jungle":
        if eighths:
            velocities[4, _KICK] = 96
            velocities[rng.choice((5, 6)), _KICK] = 110
        else:
            velocities[rng.choice((2, 3, 4)), _KICK] = 110
    else:
        for step in beats[1:]:
            velocities[step, _KICK] = 116
        if eighths and style == "groovier techno" and rng.random() < 0.5:
            velocities[8, _KICK] = 82

    if style != "groovier techno":
        velocities[beats[1], _SNARE] = 120
    velocities[beats[3], _SNARE] = 116
    if eighths and not fill and rng.random() < groove.ghost:
        velocities[rng.choice((2, 4, 6)), _SNARE] = rng.randint(36, 54)

    # Drop hats to open phrase three, then build to a full grid in the last two bars.
    if bar != 8:
        if bar >= bars - 2:
            hats = range(1, width + 1)
        elif eighths:
            hats = [2, 4, 6, 8]
            if style == "house":
                hats.append(beats[motif])
            else:
                hats.extend(step for step in beats if step != beats[motif])
        else:
            hats = _QUARTER_HATS[motif]
        for step in hats:
            strong = step % 2 == 1 if style == "DnB" else step % 2 == 0
            velocities[step, _HAT] = 92 if strong else 68

    if rng.random() < groove.perc:
        velocities[rng.choice((2, 4, 6, 8) if eighths else beats), _PERC] = rng.randint(60, 84)

    if fill:
        if eighths:
            # Accent the pickup even if the groove already put a quiet kick here.
            velocities[8, _KICK] = 112 if final else 100
        roll = (84, 104, 120) if eighths else (96, 120)
        if final:
            roll = (76, 94, 110, 127)
        for step, velocity in enumerate(roll, width - len(roll) + 1):
            velocities[step, _SNARE] = velocity

    return [
        Hit(track, bar * width + step, velocity)
        for (step, track), velocity in sorted(velocities.items())
    ]
