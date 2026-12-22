"""Shaker, hat, ride and percussion loops, with no kick or snare to lean on.

Tick zero is the median of the hits on the four beats. See docs/groove-mining.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ghostbreak.groove.analyzer import BAR_STEPS, GHOST_DB, LoopAnalysis, LoopEvent, analyze_loop

TOP_ROLES = ("hat", "perc")
_POSITIONS = ("beat", "e", "and", "a")


@dataclass(frozen=True)
class TopLoopAnalysis:
    """Phrasing of one top loop. ``loop`` holds the timing measurements."""

    loop: LoopAnalysis

    pocket_ticks: Mapping[str, float]
    """Median offset of ``beat``, ``e``, ``and`` and ``a``. Positive is late."""

    accents_db: tuple[float | None, ...]
    """Median level by sixteenth of the bar. The loudest cell is 0 dB."""

    accent_range_db: float
    ghost_fraction: float
    ghost_spacing_steps: float | None
    """Median distance between a quiet hit and the next quiet hit."""

    ghost_ratio_db: float | None
    """Median level of a quiet hit against the loud hit before it."""

    ghost_decay_db: float | None
    """Median change from one quiet hit to the next one in the same run."""

    drift_ticks: float | None
    """Standard deviation of timing once the repeating pattern is removed."""

    drift_persistence: float | None
    """Lag-1 correlation of that residual. 0 is white, 1 wanders."""

    push_db_coupling: float | None
    """Ticks per dB. Negative: hits played harder than usual land early."""


def analyze_toploop(
    samples: np.ndarray,
    sample_rate: int,
    *,
    bpm: float | None = None,
    bpm_range: tuple[float, float] = (80.0, 180.0),
    downbeat_s: float = 0.0,
) -> TopLoopAnalysis:
    """Analyse a top loop. Every hit is a hat or percussion; nothing is a kick or snare."""

    return summarise_toploop(analyze_loop(
        samples, sample_rate, bpm=bpm, bpm_range=bpm_range, downbeat_s=downbeat_s,
        allowed_roles=TOP_ROLES,
    ))


def is_toploop(loop: LoopAnalysis) -> bool:
    """True when kick and snare together make up under a tenth of the hits."""

    backbone = sum(event.role not in TOP_ROLES for event in loop.events)
    return backbone < 0.1 * len(loop.events)


def summarise_toploop(loop: LoopAnalysis) -> TopLoopAnalysis:
    """Describe the hat and percussion layer of any analysed loop."""

    events = [event for event in loop.events if event.role in TOP_ROLES]
    if not events:
        raise ValueError("the loop has no hat or percussion hits")
    pocket = {}
    for index, name in enumerate(_POSITIONS):
        ticks = [e.offset_ticks for e in events if e.position % 4 == index]
        if ticks:
            pocket[name] = float(np.median(ticks))

    cells: list[list[float]] = [[] for _ in range(BAR_STEPS)]
    for event in events:
        cells[event.position].append(event.level_db)
    levels = [float(np.median(cell)) if cell else None for cell in cells]
    seen = [level for level in levels if level is not None]
    top = max(seen)

    spacing, ratio, decay = _ghosts(events)
    roles = {event.role for event in events}
    return TopLoopAnalysis(
        loop=loop,
        pocket_ticks=pocket,
        accents_db=tuple(None if level is None else level - top for level in levels),
        accent_range_db=top - min(seen),
        ghost_fraction=sum(event.ghost for event in events) / len(events),
        ghost_spacing_steps=spacing, ghost_ratio_db=ratio, ghost_decay_db=decay,
        drift_ticks=_weighted(loop, loop.spread, roles),
        drift_persistence=loop.persistence,
        push_db_coupling=_weighted(loop, loop.coupling, roles),
    )


def _weighted(
    loop: LoopAnalysis, values: Mapping[str, float], roles: set[str]
) -> float | None:
    names = [name for name in values if name in roles]
    if not names:
        return None
    return float(np.average(
        [values[name] for name in names], weights=[loop.roles[name].count for name in names]
    ))


def _ghosts(events: list[LoopEvent]) -> tuple[float | None, float | None, float | None]:
    """Spacing, level against the last accent, and decay within a run."""

    ratio, decay = [], []
    accent = previous = None
    for event in events:
        if event.level_db > GHOST_DB:
            accent, previous = event, None
            continue
        if accent is not None and event.step - accent.step < BAR_STEPS:
            ratio.append(event.level_db - accent.level_db)
        if previous is not None:
            decay.append(event.level_db - previous.level_db)
        previous = event
    quiet = [event.step for event in events if event.ghost]
    spacing = np.diff(quiet)

    def median(values: object) -> float | None:
        array = np.asarray(values, dtype=float)
        return float(np.median(array)) if array.size else None

    return median(spacing), median(ratio), median(decay)
