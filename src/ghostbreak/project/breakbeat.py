"""The one 4-bar break milestone 1 writes.

Same 16-step cell on every bar, so the trig LEDs match across the four
pages. The numbers are musical velocities, 0–127. The bank writer maps
them onto amp VOL 0–64, so 127 is 0 dB and nothing boosts past unity.
Bar 4 step 1 kicks harder so the four bars are not identical. Steps are
1-based.
"""

from __future__ import annotations

from dataclasses import dataclass

# (track, step within the bar, velocity). Track 0 kick, 1 snare, 2 hat.
_CELL: tuple[tuple[int, int, int], ...] = (
    (0, 1, 120),
    (0, 3, 80),
    (0, 8, 110),
    (0, 11, 100),
    (0, 14, 70),
    (1, 5, 127),
    (1, 13, 110),
    (1, 15, 48),
    (2, 1, 90),
    (2, 3, 55),
    (2, 5, 80),
    (2, 7, 48),
    (2, 9, 88),
    (2, 11, 52),
    (2, 13, 78),
    (2, 15, 44),
)

# Kick on the downbeat of bar 4, still step 1 of that page.
_BAR4_KICK = 127


@dataclass(frozen=True)
class Hit:
    """One sample trig and its amp-volume lock."""

    track: int
    step: int
    velocity: int


def four_bar_break() -> tuple[Hit, ...]:
    """64-step pattern: the 16-step cell, four times, with one louder kick."""

    hits: list[Hit] = []
    for bar in range(4):
        for track, step, velocity in _CELL:
            if bar == 3 and track == 0 and step == 1:
                velocity = _BAR4_KICK
            hits.append(Hit(track, bar * 16 + step, velocity))
    return tuple(hits)
