"""Seeded micro-timing on generated breaks. See docs/groove.md."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from ghostbreak.generator.patterns import Break
from ghostbreak.project.bank import AMP_VOL_UNITY
from ghostbreak.project.breakbeat import Hit

BAR_STEPS = 16
DRIFT_BARS = 4
GHOST_VELOCITY = 60
"""A snare hit at or below this velocity is a ghost note. The generator writes 36-58."""
_GHOST_RUN_STEPS = 4

Curve = tuple[float | None, ...]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _numbers(name: str, values: object, count: int, low: float, high: float) -> None:
    if not isinstance(values, tuple) or len(values) != count:
        raise TypeError(f"{name} must be a tuple of {count} numbers")
    for value in values:
        _number(name, value, low, high)


def _number(name: str, value: object, low: float, high: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    if not low <= value <= high:  # False for NaN too.
        raise ValueError(f"{name} must be between {low} and {high}")


def _curves(name: str, curves: object, low: float, high: float) -> None:
    if not isinstance(curves, tuple) or len(curves) != 4:
        raise TypeError(f"{name} must be a tuple of four step curves")
    for curve in curves:
        if not isinstance(curve, tuple) or len(curve) != BAR_STEPS:
            raise TypeError(f"{name} curves must be tuples of {BAR_STEPS} steps")
        for value in curve:
            if value is not None:
                _number(name, value, low, high)


_NO_CURVES: tuple[Curve, ...] = ((None,) * BAR_STEPS,) * 4


@dataclass(frozen=True)
class GrooveFeel:
    """Timing and dynamics beyond a static swing. Tracks are kick, snare, hat, percussion.

    A ``None`` cell means no evidence: timing falls back to the template's
    swing and push/pull, and velocity stays as generated.
    """

    offsets: tuple[Curve, ...] = _NO_CURVES
    """Ticks from the grid by track and sixteenth of the bar. Includes swing."""

    accents: tuple[Curve, ...] = _NO_CURVES
    """dB relative to the track's loudest hit, by track and sixteenth."""

    spread: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """Standard deviation in ticks of the humanizer, by track."""

    level_spread: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """Standard deviation in dB of hit-to-hit level, by track."""

    coupling: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """Ticks per dB. Negative: a hit played harder than usual lands early."""

    persistence: float = 0.0
    """Lag-1 correlation of the humanizer. 0 is white jitter; higher drifts."""

    ghost_drag: float = 0.0
    """Extra ticks on snare ghost notes."""

    ghost_level: float | None = None
    """dB of the first ghost in a run, relative to the loudest snare."""

    ghost_decay: float = 0.0
    """dB added per further ghost in a run."""

    bar_drift: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """Ticks added to every track in bars 1-4 of the phrase."""

    def __post_init__(self) -> None:
        _curves("offsets", self.offsets, -23, 23)
        _curves("accents", self.accents, -60, 12)
        _numbers("spread", self.spread, 4, 0, 12)
        _numbers("level_spread", self.level_spread, 4, 0, 24)
        _numbers("coupling", self.coupling, 4, -4, 4)
        _number("persistence", self.persistence, 0, 0.99)
        _number("ghost_drag", self.ghost_drag, -12, 12)
        if self.ghost_level is not None:
            _number("ghost_level", self.ghost_level, -60, 0)
        _number("ghost_decay", self.ghost_decay, -24, 24)
        _numbers("bar_drift", self.bar_drift, DRIFT_BARS, -12, 12)


@dataclass(frozen=True)
class GrooveTemplate:
    """Micro-timing recipe: swing, per-track push/pull and hat/perc jitter, in ticks.

    ``push_pull`` is ordered kick, snare, hat, percussion. ``id`` is what a
    PatternDocument records in ``groove.template_id``. The built-in templates
    use the style names as ids, so a Break's style selects its template.

    ``feel`` is optional. With it, the feel's curves and humanizer replace
    ``jitter``, and ``swing`` and ``push_pull`` only fill the unobserved steps.
    """

    id: str
    swing: int
    push_pull: tuple[int, int, int, int]
    jitter: int = 1
    feel: GrooveFeel | None = None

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
        if self.feel is not None and not isinstance(self.feel, GrooveFeel):
            raise TypeError("feel must be a GrooveFeel or None")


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


def _resolve(
    pattern: Break, seed: int, intensity: float, pattern_index: int,
    template: GrooveTemplate | None,
) -> GrooveTemplate:
    """Validate the shared arguments and return the template that applies."""

    if not isinstance(pattern, Break):
        raise TypeError("pattern must be a Break")
    if template is None:
        if pattern.style not in BUILTIN_TEMPLATES:
            raise ValueError(f"unknown style: {pattern.style}")
    elif not isinstance(template, GrooveTemplate):
        raise TypeError("template must be a GrooveTemplate or None")
    elif template.feel is not None and template.id in BUILTIN_TEMPLATES:
        # A document records only the id, and a style's id must mean velocities
        # left as generated. Otherwise a feel could later be applied twice.
        raise ValueError("a template with a feel cannot use a style default's id")
    _validate_groove(seed, intensity)
    if isinstance(pattern_index, bool) or not isinstance(pattern_index, int):
        raise TypeError("pattern_index must be an integer")
    if pattern_index < 0:
        raise ValueError("pattern_index must be non-negative")
    return BUILTIN_TEMPLATES[pattern.style] if template is None else template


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

    profile = _resolve(pattern, seed, intensity, pattern_index, template)
    if intensity == 0:
        return {}

    if profile.feel is None:
        raw = _static_ticks(pattern, profile, random.Random(f"{seed}:{pattern_index}"))
    else:
        raw = _feel_ticks(pattern, profile, _humanize(pattern, profile.feel, seed, pattern_index))
    offsets = {}
    for hit, ticks in zip(pattern.hits, raw, strict=True):
        ticks = max(-23, min(23, round(ticks * intensity)))
        if (hit.step == 1 and ticks < 0) or (hit.step == pattern.steps and ticks > 0):
            continue
        if ticks:
            offsets[hit.track, hit.step] = ticks
    return offsets


def _static_ticks(
    pattern: Break, profile: GrooveTemplate, rng: random.Random
) -> list[float]:
    raw: list[float] = []
    for hit in pattern.hits:
        ticks = profile.push_pull[hit.track]
        if hit.step % 2 == 0:
            ticks += profile.swing
        if hit.track in (2, 3):
            ticks += rng.randint(-profile.jitter, profile.jitter)
        raw.append(ticks)
    return raw


def _is_ghost(hit: Hit) -> bool:
    return hit.track == 1 and hit.velocity <= GHOST_VELOCITY


def _humanize(
    pattern: Break, feel: GrooveFeel, seed: int, pattern_index: int
) -> list[tuple[float, float]]:
    """Return (ticks, dB) deviations per hit, in hit order.

    Both timing and velocity use the same seeded draw, so a hit pushed harder
    than usual also moves by ``coupling``. Each track follows its own
    first-order autoregressive walk with unit variance.
    """

    rng = random.Random(f"{seed}:{pattern_index}:feel")
    keep = feel.persistence
    fresh = math.sqrt(1 - keep * keep)
    state: dict[int, tuple[float, float]] = {}
    deviations = []
    for hit in pattern.hits:
        # Truncate at two sigma. A rare large deviation reads as a mistake.
        draw = [max(-2.0, min(2.0, rng.gauss(0, 1))) for _ in range(2)]
        if hit.track in state:
            draw = [keep * old + fresh * new for old, new in zip(state[hit.track], draw)]
        state[hit.track] = draw[0], draw[1]
        level = feel.level_spread[hit.track] * draw[1]
        ticks = feel.spread[hit.track] * draw[0] + feel.coupling[hit.track] * level
        deviations.append((ticks, level))
    return deviations


def _feel_ticks(
    pattern: Break, profile: GrooveTemplate, deviations: list[tuple[float, float]]
) -> list[float]:
    feel = profile.feel
    assert feel is not None
    raw = []
    for hit, (deviation, _) in zip(pattern.hits, deviations, strict=True):
        bar, index = divmod(hit.step - 1, BAR_STEPS)
        ticks = feel.offsets[hit.track][index]
        if ticks is None:
            ticks = profile.push_pull[hit.track] + (profile.swing if index % 2 else 0)
        if _is_ghost(hit):
            ticks += feel.ghost_drag
        raw.append(ticks + feel.bar_drift[bar % DRIFT_BARS] + deviation)
    return raw


def _scale_velocity(velocity: float, db: float) -> float:
    """Apply dB to a velocity, as the audition renderer will turn it back into gain.

    ``velocity_to_amp_vol`` maps 127 to amp VOL 64, and the renderer counts one
    VOL step as 1 dB, so a dB is a fixed 127/64 of velocity. The Octatrack's
    own VOL curve is uncaptured. When it is, change both; see docs/groove.md.
    """

    return velocity + db * 127 / AMP_VOL_UNITY


def groove_velocities(
    pattern: Break,
    *,
    seed: int,
    intensity: float = 1.0,
    pattern_index: int = 0,
    template: GrooveTemplate | None = None,
) -> tuple[Hit, ...]:
    """Return the pattern's hits with the template's dynamics applied.

    Tracks and steps never change. ``intensity`` moves each velocity from the
    generated value (0) to the template's contour (1). Templates without a
    ``feel``, including the four style defaults, return the hits unchanged.
    Pass the generated pattern, not an already shaped one.
    """

    profile = _resolve(pattern, seed, intensity, pattern_index, template)
    feel = profile.feel
    if feel is None or intensity == 0:
        return pattern.hits

    loudest: dict[int, int] = {}
    for hit in pattern.hits:
        loudest[hit.track] = max(hit.velocity, loudest.get(hit.track, 0))
    shaped = []
    run, last_ghost = 0, -BAR_STEPS
    deviations = _humanize(pattern, feel, seed, pattern_index)
    for hit, (_, level) in zip(pattern.hits, deviations, strict=True):
        if _is_ghost(hit):
            run = run + 1 if hit.step - last_ghost <= _GHOST_RUN_STEPS else 0
            last_ghost = hit.step
            accent = feel.ghost_level
            if accent is not None:
                accent = min(0.0, accent + run * feel.ghost_decay)
        else:
            if hit.track == 1:
                last_ghost = -BAR_STEPS  # A backbeat ends the run.
            accent = feel.accents[hit.track][(hit.step - 1) % BAR_STEPS]
        velocity = float(hit.velocity)
        if accent is not None:
            target = _scale_velocity(loudest[hit.track], accent)
            velocity += intensity * (target - velocity)
        velocity = _scale_velocity(velocity, intensity * level)
        shaped.append(replace(hit, velocity=max(1, min(127, round(velocity)))))
    return tuple(shaped)


def apply_groove(
    pattern: Break,
    *,
    seed: int,
    intensity: float = 1.0,
    pattern_index: int = 0,
    template: GrooveTemplate | None = None,
) -> tuple[Break, dict[tuple[int, int], int]]:
    """Return the pattern with shaped velocities and its matching tick offsets."""

    options = {
        "seed": seed, "intensity": intensity,
        "pattern_index": pattern_index, "template": template,
    }
    offsets = groove_offsets(pattern, **options)
    return replace(pattern, hits=groove_velocities(pattern, **options)), offsets
