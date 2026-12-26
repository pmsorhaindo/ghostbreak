"""Native Octatrack fills: FILL and !FILL trigs inside a pattern (#149).

A fill lives in bar 4 of a 64-step pattern. FILL trigs sound only while the
Octatrack is in FILL mode, !FILL trigs only while it is not (MKII manual
§12.13–12.14), so holding FILL swaps the phrase end without changing pattern.

A track has one trig per step and a trig has one condition. A fill therefore
never stacks two trigs: it adds FILL trigs on free steps, turns existing trigs
that should make room into !FILL, and leaves a hit that belongs to both alone.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping

from ghostbreak.model.pattern_doc import FILL, NOT_FILL

KICK, SNARE, HAT, PERC = range(4)
FILL_BAR = 49  # first step of bar 4
HALF_BAR = 57
LAST_STEP = 64

Hits = dict[tuple[int, int], int]
"""``{(track, step): velocity}``, the shape the variation builder works in."""

Conditions = dict[tuple[int, int], str]

_Fill = Callable[["_Builder"], None]


class _Builder:
    def __init__(self, hits: Mapping[tuple[int, int], int], rng: random.Random) -> None:
        self.hits: Hits = dict(hits)
        self.base = frozenset(hits)
        self.conditions: Conditions = {}
        self.shared: set[tuple[int, int]] = set()  # base hits the fill plays too
        self.rng = rng

    def add(self, track: int, step: int, velocity: int) -> None:
        """Add a FILL trig, unless the base pattern already plays that step."""

        key = (track, step)
        if key in self.base:
            # The fill needs this hit too, so it must not be muted.
            self.conditions.pop(key, None)
            self.shared.add(key)
            return
        self.hits[key] = max(1, min(127, velocity))
        self.conditions[key] = FILL

    def mute(self, track: int, first: int) -> None:
        """Make the base trigs of ``track`` from ``first`` on drop out during FILL."""

        for key in self.base:
            if key[0] == track and key[1] >= first:
                self.conditions[key] = NOT_FILL

    def make_room(self) -> None:
        """Mute one track's hits, sparing those the fill plays while any others are left."""

        for spared in (self.shared, frozenset()):
            for first in (HALF_BAR, FILL_BAR):
                for track in (HAT, KICK, PERC, SNARE):
                    keys = {k for k in self.base - spared if k[0] == track and k[1] >= first}
                    if keys:
                        self.conditions.update(dict.fromkeys(keys, NOT_FILL))
                        return

    def ramp(self, track: int, steps: tuple[int, ...], low: int, high: int) -> None:
        for index, step in enumerate(steps):
            rise = (high - low) * index / max(1, len(steps) - 1)
            self.add(track, step, round(low + rise) + self.rng.randint(-3, 3))


def _snare_roll(fill: _Builder) -> None:
    """Snares crowd in to the bar line while kick and percussion drop out."""

    fill.mute(KICK, HALF_BAR)
    fill.mute(PERC, HALF_BAR)
    steps = fill.rng.choice(
        ((57, 58, 59, 60, 61, 62, 63, 64), (57, 59, 61, 62, 63, 64), (58, 60, 61, 62, 63, 64))
    )
    fill.ramp(SNARE, steps, 58, 122)


def _perc_rush(fill: _Builder) -> None:
    """A 3-3-2 percussion run over the bar, with the hats out of its way."""

    fill.mute(HAT, HALF_BAR)
    fill.ramp(PERC, (49, 52, 55, 57, 60, 63, 64), 70, 112)
    # Snares too, so the fill still speaks on a kit without percussion.
    fill.ramp(SNARE, (60, 63, 64), 70, 112)


def _kick_dropout(fill: _Builder) -> None:
    """The kick leaves for the bar and sixteenth hats build in its place."""

    fill.mute(KICK, FILL_BAR + 1)
    fill.ramp(HAT, tuple(range(HALF_BAR, LAST_STEP + 1)), 48, 108)
    fill.ramp(SNARE, (62, 64), 84, 114)


def _break_chop(fill: _Builder) -> None:
    """The last backbeat is swapped for a chopped snare and kick answer."""

    fill.mute(SNARE, HALF_BAR + 1)
    fill.mute(HAT, LAST_STEP - 3)
    fill.ramp(SNARE, fill.rng.choice(((56, 59, 60, 62, 63), (55, 58, 60, 63, 64))), 72, 120)
    fill.ramp(KICK, fill.rng.choice(((54, 61), (58, 62))), 96, 110)


FILLS: Mapping[str, _Fill] = {
    "snare-roll": _snare_roll,
    "perc-rush": _perc_rush,
    "kick-dropout": _kick_dropout,
    "break-chop": _break_chop,
}

# First entry is the genre's signature fill; families take them in turn.
GENRE_FILLS: Mapping[str, tuple[str, ...]] = {
    "dnb": ("snare-roll", "break-chop", "perc-rush", "kick-dropout"),
    "jungle": ("break-chop", "snare-roll", "perc-rush", "kick-dropout"),
    "techno": ("kick-dropout", "perc-rush", "snare-roll"),
    "house": ("kick-dropout", "snare-roll", "perc-rush"),
}


def add_fill(
    hits: Mapping[tuple[int, int], int], kind: str, rng: random.Random
) -> tuple[Hits, Conditions]:
    """Return ``hits`` with a ``kind`` fill in bar 4, plus the conditions by hit.

    Hits absent from the conditions play either way. The result always has at
    least one FILL and one !FILL trig when the base pattern plays in bar 4.
    """

    if kind not in FILLS:
        raise ValueError(f"fill must be one of {sorted(FILLS)}")
    fill = _Builder(hits, rng)
    FILLS[kind](fill)
    if NOT_FILL not in fill.conditions.values():
        # The usual hits were already missing here (a breakdown has no late
        # kicks), so clear the hats, or whatever else the bar still holds.
        fill.make_room()
    return fill.hits, fill.conditions
