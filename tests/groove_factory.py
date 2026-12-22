"""Synthetic loops with planted timing, level and texture. No recorded audio."""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache

import numpy as np

from ghostbreak.samples.synth import render_voice

SR = 44_100
VOICES = {"kick": "kick", "snare": "snare", "hat": "closed_hat", "perc": "shaker"}
PlantedHit = tuple[str, int, float, float]  # role, step, ticks, dB


@cache
def _voice(role: str, seed: int, family: str) -> np.ndarray:
    return render_voice(VOICES[role], seed, family)[:, 0]


def render_hits(
    hits: Iterable[PlantedHit], bpm: float, bars: int, *, seed: int = 0,
    family: str = "bright-clean", lag_ms: float = 0.0,
) -> np.ndarray:
    """Mix voices at exact tick offsets. The file is a whole number of bars."""

    size = round(bars * 240 / bpm * SR)
    mix = np.zeros(size + SR)
    for role, step, ticks, level_db in hits:
        seconds = ((step - 1) * 24 + ticks) * 60 / (bpm * 96) + lag_ms / 1000
        start = max(0, round(seconds * SR))
        voice = _voice(role, seed, family) * 10 ** (level_db / 20)
        mix[start : start + voice.size] += voice[: mix.size - start]
    return 0.4 * mix[:size]


def planted_break(
    bars: int = 4, *, swing: float = 4, snare: float = 3, hat: float = -2, drag: float = 2,
) -> list[PlantedHit]:
    """Kick on 1 and 11, snare on 5 and 13, ghosts on 8 and 10, hats elsewhere."""

    hits: list[PlantedHit] = []
    for bar in range(bars):
        start = bar * 16
        hits += [("kick", start + step, 0, 0) for step in (1, 11)]
        hits += [("snare", start + step, snare, -2) for step in (5, 13)]
        hits += [("snare", start + step, snare + drag + swing, -16) for step in (8, 10)]
        for step in (1, 2, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15, 16):
            even = step % 2 == 0
            hits.append(("hat", start + step, hat + swing * even, -14 if even else -10))
    return hits


def planted_toploop(
    role: str = "hat", bars: int = 4, *, pocket: tuple[float, ...] = (0, 5, -2, 4),
    accents: tuple[float, ...] = (0, -12, -4, -6),
) -> list[PlantedHit]:
    return [
        (role, step, pocket[(step - 1) % 4], accents[(step - 1) % 4])
        for step in range(1, 16 * bars + 1)
    ]
