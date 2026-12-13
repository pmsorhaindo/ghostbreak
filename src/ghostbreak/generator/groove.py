"""Seeded micro-timing on generated breaks. See docs/groove.md."""

from __future__ import annotations

import random
from dataclasses import dataclass

from ghostbreak.generator.patterns import Break


@dataclass(frozen=True)
class _Profile:
    swing: int
    push_pull: tuple[int, int, int, int]  # Kick, snare, hat, percussion
    jitter: int = 1


_PROFILES = {
    "DnB": _Profile(2, (0, 1, -1, 0)),
    "jungle": _Profile(5, (0, 2, -1, 0)),
    "house": _Profile(3, (0, 1, 0, 0)),
    "groovier techno": _Profile(4, (0, 0, -1, 1)),
}


def _validate_groove(seed: int, intensity: float) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(intensity, bool) or not isinstance(intensity, (int, float)):
        raise TypeError("intensity must be a number")
    if not 0 <= intensity <= 1:
        raise ValueError("intensity must be finite and between 0 and 1")


def groove_offsets(
    pattern: Break, *, seed: int, intensity: float = 1.0, pattern_index: int = 0
) -> dict[tuple[int, int], int]:
    """Return non-zero signed ticks by (track, step) for one zero-based pattern."""

    if not isinstance(pattern, Break):
        raise TypeError("pattern must be a Break")
    if pattern.style not in _PROFILES:
        raise ValueError(f"unknown style: {pattern.style}")
    _validate_groove(seed, intensity)
    if isinstance(pattern_index, bool) or not isinstance(pattern_index, int):
        raise TypeError("pattern_index must be an integer")
    if pattern_index < 0:
        raise ValueError("pattern_index must be non-negative")
    if intensity == 0:
        return {}

    profile = _PROFILES[pattern.style]
    rng = random.Random(f"{seed}:{pattern_index}")
    offsets = {}
    for hit in pattern.hits:
        ticks = profile.push_pull[hit.track]
        if hit.step % 2 == 0:
            ticks += profile.swing
        if hit.track in (2, 3):
            ticks += rng.randint(-profile.jitter, profile.jitter)
        ticks = max(-23, min(23, round(ticks * intensity)))
        if (hit.step == 1 and ticks < 0) or (hit.step == pattern.steps and ticks > 0):
            continue
        if ticks:
            offsets[hit.track, hit.step] = ticks
    return offsets
