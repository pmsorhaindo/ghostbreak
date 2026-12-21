"""Seeded micro-timing on generated breaks. See docs/groove.md."""

from __future__ import annotations

import random
from dataclasses import dataclass

from ghostbreak.generator.patterns import Break


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class GrooveTemplate:
    """Micro-timing recipe: swing, per-track push/pull and hat/perc jitter, in ticks.

    ``push_pull`` is ordered kick, snare, hat, percussion. ``id`` is what a
    PatternDocument records in ``groove.template_id``. The built-in templates
    use the style names as ids, so a Break's style selects its template.
    """

    id: str
    swing: int
    push_pull: tuple[int, int, int, int]
    jitter: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("template id must be a non-empty string")
        if not _is_int(self.swing):
            raise TypeError("swing must be an integer")
        if (
            not isinstance(self.push_pull, tuple)
            or len(self.push_pull) != 4
            or not all(_is_int(ticks) for ticks in self.push_pull)
        ):
            raise TypeError("push_pull must be a tuple of four integers")
        if not _is_int(self.jitter):
            raise TypeError("jitter must be an integer")
        if self.jitter < 0:
            raise ValueError("jitter must be non-negative")


BUILTIN_TEMPLATES = {
    template.id: template
    for template in (
        GrooveTemplate("DnB", 2, (0, 1, -1, 0)),
        GrooveTemplate("jungle", 5, (0, 2, -1, 0)),
        GrooveTemplate("house", 3, (0, 1, 0, 0)),
        GrooveTemplate("groovier techno", 4, (0, 0, -1, 1)),
    )
}


def get_template(template_id: str) -> GrooveTemplate:
    """Return the built-in template with this id."""

    try:
        return BUILTIN_TEMPLATES[template_id]
    except (KeyError, TypeError):
        raise ValueError(f"unknown groove template: {template_id}") from None


def _validate_groove(seed: int, intensity: float) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(intensity, bool) or not isinstance(intensity, (int, float)):
        raise TypeError("intensity must be a number")
    if not 0 <= intensity <= 1:
        raise ValueError("intensity must be finite and between 0 and 1")


def groove_offsets(
    pattern: Break,
    *,
    seed: int,
    intensity: float = 1.0,
    pattern_index: int = 0,
    template: GrooveTemplate | None = None,
) -> dict[tuple[int, int], int]:
    """Return non-zero signed ticks by (track, step) for one zero-based pattern.

    Without ``template`` the built-in template named after ``pattern.style``
    applies. An explicit ``template`` replaces it, whatever the style.
    """

    if not isinstance(pattern, Break):
        raise TypeError("pattern must be a Break")
    if template is None:
        if pattern.style not in BUILTIN_TEMPLATES:
            raise ValueError(f"unknown style: {pattern.style}")
    elif not isinstance(template, GrooveTemplate):
        raise TypeError("template must be a GrooveTemplate or None")
    _validate_groove(seed, intensity)
    if isinstance(pattern_index, bool) or not isinstance(pattern_index, int):
        raise TypeError("pattern_index must be an integer")
    if pattern_index < 0:
        raise ValueError("pattern_index must be non-negative")
    if intensity == 0:
        return {}

    profile = BUILTIN_TEMPLATES[pattern.style] if template is None else template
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
