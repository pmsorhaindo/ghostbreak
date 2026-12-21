"""Load a manifest kit's samples as per-track voices for the reference renderer.

Tracks follow :data:`ghostbreak.audition.render.ROLE_BY_TRACK`: 0–3 are the core
roles, 4–7 the aux tracks (alternate roles, falling back to the core sample
they mirror). Samples are read from the pool, resampled to 44.1 kHz and
returned untouched in level, the same way tracks 0–3 always were.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ghostbreak.audition.render import SAMPLE_RATE, TRACK_ROLES, kit_track_entries
from ghostbreak.kits import Kit
from ghostbreak.samples.audio import read_audio
from ghostbreak.samples.resample import resample_to_44100


def load_kit_voices(
    kit: Kit, pool: Path, tracks: Iterable[int] = TRACK_ROLES
) -> dict[int, np.ndarray]:
    """Return ``{track: float audio}`` for ``tracks`` the kit can voice.

    Tracks the kit has no sample for are omitted and stay silent. Two tracks
    that resolve to the same pool file share one decoded array.
    """

    wanted = sorted({int(track) for track in tracks})
    for track in wanted:
        if track not in TRACK_ROLES:
            raise ValueError(f"track must be 0 to {len(TRACK_ROLES) - 1}")
    entries = kit_track_entries(kit)
    decoded: dict[str, np.ndarray] = {}
    voices: dict[int, np.ndarray] = {}
    for track in wanted:
        entry = entries.get(track)
        if entry is None:
            continue
        if entry.relative_path not in decoded:
            data = read_audio(Path(pool) / entry.relative_path)
            samples = data.samples
            if data.info.sample_rate != SAMPLE_RATE:
                samples = resample_to_44100(samples, data.info.sample_rate)
            decoded[entry.relative_path] = samples
        voices[track] = decoded[entry.relative_path]
    return voices
