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


class KitAudioError(ValueError):
    """A kit's samples could not be read or decoded. Names no file.

    ``index`` is the kit's position in the list given to :func:`rank_kits`.
    """

    def __init__(self, index: int) -> None:
        self.index = index
        super().__init__(f"kit {index + 1} has a sample that could not be read or decoded")


def rank_kits(
    texture: TextureProfile,
    document: PatternDocument,
    kits: Sequence[StoredKit],
    *,
    tempo: float | None = None,
) -> list[tuple[StoredKit, float | None]]:
    """Render ``document`` on each kit and return the kits, nearest texture first.

    The distance is :meth:`TextureProfile.distance`. ``None``, for a render with
    nothing to compare, sorts last. Nothing is written. A kit whose samples
    cannot be decoded raises :class:`KitAudioError`.
    """

    ranked: list[tuple[StoredKit, float | None]] = []
    for index, kit in enumerate(kits):
        try:
            voices = kit.voices()
        except (OSError, ValueError):  # Their messages can name the sample.
            raise KitAudioError(index) from None
        audio = render_pattern_audio(document, voices, tempo=tempo)
        try:
            distance = texture.distance(measure_texture(audio, SAMPLE_RATE))
        except LoopAnalysisError:
            distance = None
        ranked.append((kit, distance))
    return sorted(ranked, key=lambda item: (item[1] is None, item[1] or 0.0))
