"""Shared helpers for the seeded drum synth (#76).

Keep these out of ``conftest.py`` so parallel Wave 1 PRs do not fight over
fixture edits. Later kit-pipeline slices import from this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ghostbreak.samples.synth import (
    FAMILIES,
    SAMPLE_RATE,
    VOICES,
    render_kit,
    render_voice,
    write_kit,
)

DEFAULT_FAMILY = "bright-clean"
DEFAULT_SEED = 0


def synth_voice(
    role: str,
    *,
    seed: int = DEFAULT_SEED,
    family: str = DEFAULT_FAMILY,
) -> np.ndarray:
    """Return one synthetic voice as float64 ``(frames, channels)``."""

    return render_voice(role, seed, family)


def synth_kit_arrays(
    *,
    seed: int = DEFAULT_SEED,
    family: str = DEFAULT_FAMILY,
) -> dict[str, np.ndarray]:
    """Return every voice for a family as float arrays."""

    return render_kit(family, seed)


def synth_kit_dir(
    folder: Path,
    *,
    seed: int = DEFAULT_SEED,
    family: str = DEFAULT_FAMILY,
) -> Path:
    """Write a kit under ``folder`` and return the ``kit.json`` path."""

    return write_kit(folder, family, seed)


__all__ = [
    "DEFAULT_FAMILY",
    "DEFAULT_SEED",
    "FAMILIES",
    "SAMPLE_RATE",
    "VOICES",
    "synth_kit_arrays",
    "synth_kit_dir",
    "synth_voice",
]
