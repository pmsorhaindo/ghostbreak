"""Rank stored kits by how close they come to a mined texture.

Texture is a property of sound, so it cannot move a trig. It can choose the kit
a grooved pattern is written with.
"""

from __future__ import annotations

from collections.abc import Sequence

from ghostbreak.audition.pattern_render import SAMPLE_RATE, render_pattern_audio
from ghostbreak.groove.analyzer import LoopAnalysisError
from ghostbreak.groove.templates import TextureProfile
from ghostbreak.groove.texture import measure_texture
from ghostbreak.kits.stored import StoredKit
from ghostbreak.model.pattern_doc import PatternDocument


def rank_kits(
    texture: TextureProfile,
    document: PatternDocument,
    kits: Sequence[StoredKit],
    *,
    tempo: float | None = None,
) -> list[tuple[StoredKit, float | None]]:
    """Render ``document`` on each kit and return the kits, nearest texture first.

    The distance is :meth:`TextureProfile.distance`. ``None``, for a render with
    nothing to compare, sorts last. Nothing is written.
    """

    ranked: list[tuple[StoredKit, float | None]] = []
    for kit in kits:
        audio = render_pattern_audio(document, kit.voices(), tempo=tempo)
        try:
            distance = texture.distance(measure_texture(audio, SAMPLE_RATE))
        except LoopAnalysisError:
            distance = None
        ranked.append((kit, distance))
    return sorted(ranked, key=lambda item: (item[1] is None, item[1] or 0.0))
