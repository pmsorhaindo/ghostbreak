"""Pool loop measurements into anonymous groove profiles, and the built-in subgenres.

A profile holds medians and distributions over loops. It has no field for a
file name, path, pack or audio, and reading JSON rejects any unknown key.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import Any

import numpy as np

from ghostbreak.generator.groove import (
    _GHOST_RUN_STEPS, BAR_STEPS, BUILTIN_TEMPLATES, DRIFT_BARS, Curve, GrooveFeel, GrooveTemplate,
)
from ghostbreak.groove.analyzer import MAX_TICKS, ROLES, LoopAnalysis
from ghostbreak.groove.texture import TEXTURE_FIELDS, LoopTexture

POOL_SCHEMA = "ghostbreak.groove-pool.v1"
KINDS = ("break", "toploop", "hybrid")
ORIGINS = ("mined", "design")
SHAREABLE_LOOPS = 5
"""Fewer loops than this can describe one recording rather than a style."""

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,63}")
_HISTOGRAM = 2 * MAX_TICKS + 1


@dataclass(frozen=True)
class TextureProfile:
    """Quartiles of each texture field over the loops that could measure it."""

    loops: int
    quartiles: Mapping[str, tuple[float, float, float] | None]
    """Field name to (p25, median, p75)."""

    def __post_init__(self) -> None:
        if set(self.quartiles) != set(TEXTURE_FIELDS):
            raise ValueError(f"texture fields must be {TEXTURE_FIELDS}")
        _count("texture loops", self.loops)
        for values in self.quartiles.values():
            if values is not None and (len(values) != 3 or list(values) != sorted(values)):
                raise ValueError("texture quartiles must be three increasing numbers")
        object.__setattr__(self, "quartiles", MappingProxyType(dict(self.quartiles)))

    def distance(self, texture: LoopTexture) -> float | None:
        """Mean distance from the medians in interquartile ranges. 0 is typical.

        Use it to rank rendered loops or kits against a mined feel. ``None``
        when no field is measurable on both sides.
        """

        gaps = []
        for name, values in self.quartiles.items():
            value = getattr(texture, name)
            if values is not None and value is not None:
                floor = 0.05 if name in ("tail_density", "correlation") else 1.0
                gaps.append(abs(value - values[1]) / max(values[2] - values[0], floor))
        return float(np.mean(gaps)) if gaps else None


@dataclass(frozen=True)
class GrooveProfile:
    """A template with the evidence behind it."""

    template: GrooveTemplate
    kind: str
    origin: str
    """``mined`` from audio, or a ``design`` starting point that nobody measured."""

    style: str | None = None
    bpm: int | None = None
    loops: int = 0
    hits: int = 0
    swing_density: float | None = None
    histograms: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    """Share of hits per tick, -23 to +23, by role. Every loop counts the same."""

    texture: TextureProfile | None = None
    basis: tuple[str, ...] = ()
    """For a design: which choices follow a publication."""

    def __post_init__(self) -> None:
        if not isinstance(self.template, GrooveTemplate):
            raise TypeError("template must be a GrooveTemplate")
        _check_id(self.template.id)
        if self.kind not in KINDS or self.origin not in ORIGINS:
            raise ValueError(f"kind must be in {KINDS} and origin in {ORIGINS}")
        if self.style is not None and self.style not in BUILTIN_TEMPLATES:
            raise ValueError(f"style must be one of {tuple(BUILTIN_TEMPLATES)}")
        if self.origin == "mined" and self.basis:
            raise ValueError("a mined profile carries no free text")
        _count("loops", self.loops)
        _count("hits", self.hits)
        if self.bpm is not None and not 30 <= self.bpm <= 300:
            raise ValueError("bpm must be between 30 and 300")
        if self.swing_density is not None and not 0 <= self.swing_density <= 1:
            raise ValueError("swing_density must be between 0 and 1")
        for role, shares in self.histograms.items():
            if role not in ROLES or len(shares) != _HISTOGRAM:
                raise ValueError(f"histograms need {_HISTOGRAM} shares by role")
        object.__setattr__(self, "histograms", MappingProxyType(dict(self.histograms)))

    @property
    def id(self) -> str:
        return self.template.id

    @property
    def shareable(self) -> bool:
        """Whether enough loops are pooled to publish, once Michael approves."""

        return self.origin == "design" or self.loops >= SHAREABLE_LOOPS


def _count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _check_id(value: object) -> None:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("id must be 1-64 letters, digits, spaces, hyphens or underscores")


# Pooling


def pool_loops(
    template_id: str,
    analyses: Sequence[LoopAnalysis],
    textures: Sequence[LoopTexture] = (),
    *,
    kind: str = "break",
    style: str | None = None,
) -> GrooveProfile:
    """Pool analysed loops into one mined profile.

    Each loop is reduced to its own medians first, so a long loop weighs the
    same as a short one. From five loops up, a step needs two loops behind it.
    Pool loops that share a feel: medians over unlike grooves describe none.
    """

    _check_id(template_id)
    if not analyses:
        raise ValueError("pool at least one loop")
    support = 2 if len(analyses) >= SHAREABLE_LOOPS else 1
    offsets = [_pool_curve([a.curve(r) for a in analyses], support, -23, 23) for r in ROLES]
    accents = [_pool_curve([a.curve(r, "level") for a in analyses], support, -60, 0) for r in ROLES]
    push = [_median([a.push_pull.get(role) for a in analyses]) for role in ROLES]
    spread = [_pooled(analyses, lambda a, r=r: a.spread.get(r), 0, 12) for r in ROLES]
    level_spread = [_pooled(analyses, lambda a, r=r: a.level_spread.get(r), 0, 24) for r in ROLES]
    coupling = [_pooled(analyses, lambda a, r=r: a.coupling.get(r), -4, 4) for r in ROLES]
    # Hats and percussion are easily confused, above all in a wet room, and one
    # shaker loop should drive both tracks. Each fills what the other lacks.
    for table in (offsets, accents):
        table[2:] = _fill(table[2], table[3]), _fill(table[3], table[2])
    seen = [any(role in a.roles for a in analyses) for role in ROLES[2:]]
    if seen[0] != seen[1]:
        source, target = (2, 3) if seen[0] else (3, 2)
        for values in (push, spread, level_spread, coupling):
            values[target] = values[source]

    ghosts = [_ghost_levels(analysis) for analysis in analyses]
    drifts = [a.bar_drift for a in analyses if a.bar_drift is not None]
    feel = GrooveFeel(
        offsets=tuple(offsets), accents=tuple(accents), spread=tuple(spread),
        level_spread=tuple(level_spread), coupling=tuple(coupling),
        persistence=_pooled(analyses, lambda a: a.persistence, 0, 0.95),
        ghost_drag=_pooled(analyses, lambda a: a.ghost_drag, -12, 12),
        ghost_level=_clip(_median([level for level, _ in ghosts]), -60, 0),
        ghost_decay=_clip(_median([decay for _, decay in ghosts]) or 0.0, -24, 24),
        bar_drift=tuple(
            _clip(_median([drift[bar] for drift in drifts]) or 0.0, -12, 12)
            for bar in range(DRIFT_BARS)
        ),
    )
    template = GrooveTemplate(
        template_id,
        swing=round(_median([a.swing_ticks for a in analyses]) or 0.0),
        push_pull=tuple(round(value or 0.0) for value in push),
        jitter=round((spread[2] + spread[3]) / 2),
        feel=feel,
    )
    return GrooveProfile(
        template, kind=kind, origin="mined", style=style,
        bpm=round(_median([a.bpm for a in analyses])),
        loops=len(analyses), hits=sum(len(a.events) for a in analyses),
        swing_density=_r(np.mean([a.swing_density for a in analyses])),
        histograms=_histograms(analyses),
        texture=pool_textures(textures) if textures else None,
    )


def pool_textures(textures: Sequence[LoopTexture]) -> TextureProfile:
    if not textures:
        raise ValueError("pool at least one texture")
    quartiles: dict[str, tuple[float, float, float] | None] = {}
    for name in TEXTURE_FIELDS:
        values = [v for t in textures if (v := getattr(t, name)) is not None]
        quartiles[name] = (
            tuple(_r(v) for v in np.percentile(values, (25, 50, 75))) if values else None
        )
    return TextureProfile(len(textures), quartiles)


def layer_toploop(template_id: str, base: GrooveProfile, top: GrooveProfile) -> GrooveProfile:
    """Kick, snare and ghosts from ``base``; hats and percussion from ``top``.

    ``texture`` stays that of ``base``, whose full mix it describes.
    """

    _check_id(template_id)
    low, high = base.template, top.template
    a, b = low.feel or _static_feel(low), high.feel or _static_feel(high)

    def join(x: tuple, y: tuple) -> tuple:
        return x[:2] + y[2:]

    feel = GrooveFeel(
        offsets=join(a.offsets, b.offsets), accents=join(a.accents, b.accents),
        spread=join(a.spread, b.spread), level_spread=join(a.level_spread, b.level_spread),
        coupling=join(a.coupling, b.coupling), persistence=b.persistence or a.persistence,
        ghost_drag=a.ghost_drag, ghost_level=a.ghost_level, ghost_decay=a.ghost_decay,
        bar_drift=a.bar_drift,
    )
    # Unobserved kick and snare steps keep the base swing. The top's own swing
    # must be written into its open cells before the two share one number.
    filled = tuple(
        tuple(
            _clip(high.push_pull[track] + (high.swing if i % 2 else 0), -23, 23)
            if value is None else value
            for i, value in enumerate(feel.offsets[track])
        ) if track >= 2 else feel.offsets[track]
        for track in range(4)
    )
    feel = GrooveFeel(**{**_fields(feel), "offsets": filled})
    template = GrooveTemplate(
        template_id, low.swing, join(low.push_pull, high.push_pull), high.jitter, feel
    )
    origin = "mined" if "mined" in (base.origin, top.origin) else "design"
    # A pool is only as anonymous as its smaller mined half.
    counts = [p.loops for p in (base, top) if p.origin == "mined"]
    return GrooveProfile(
        template, kind="hybrid", origin=origin, style=base.style, bpm=base.bpm,
        loops=min(counts, default=0), hits=base.hits + top.hits,
        swing_density=top.swing_density, texture=base.texture,
        histograms={
            **{r: h for r, h in base.histograms.items() if r in ROLES[:2]},
            **{r: h for r, h in top.histograms.items() if r in ROLES[2:]},
        },
    )


def _static_feel(template: GrooveTemplate) -> GrooveFeel:
    return GrooveFeel(spread=(0.0, 0.0, float(template.jitter), float(template.jitter)))


def _fields(feel: GrooveFeel) -> dict[str, Any]:
    return {name: getattr(feel, name) for name in GrooveFeel.__dataclass_fields__}


def _r(value: float) -> float:
    return round(float(value), 3) + 0.0  # No negative zero.


def _median(values: Iterable[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return float(np.median(known)) if known else None


def _clip(value: float | None, low: float, high: float) -> float | None:
    return None if value is None else _r(min(high, max(low, value)))


def _pooled(
    analyses: Sequence[LoopAnalysis], get: Callable[[LoopAnalysis], float | None],
    low: float, high: float,
) -> float:
    return _clip(_median([get(a) for a in analyses]) or 0.0, low, high) or 0.0


def _pool_curve(curves: Sequence[Curve], support: int, low: float, high: float) -> Curve:
    cells = []
    for values in zip(*curves, strict=True):
        known = [value for value in values if value is not None]
        cells.append(_clip(_median(known), low, high) if len(known) >= support else None)
    return tuple(cells)


def _fill(curve: Curve, other: Curve) -> Curve:
    return tuple(b if a is None else a for a, b in zip(curve, other, strict=True))


def _ghost_levels(analysis: LoopAnalysis) -> tuple[float | None, float | None]:
    """Median level of the first ghost in a run, and the change per further one."""

    first, change = [], []
    previous = None
    for event in analysis.events:
        if event.role != "snare":
            continue
        if not event.ghost:
            previous = None
        else:
            if previous is not None and event.step - previous.step <= _GHOST_RUN_STEPS:
                change.append(event.level_db - previous.level_db)
            else:
                first.append(event.level_db)
            previous = event
    return _median(first), _median(change)


def _histograms(analyses: Sequence[LoopAnalysis]) -> dict[str, tuple[float, ...]]:
    pooled = {}
    for role in ROLES:
        shares = [
            np.array(a.roles[role].histogram) / a.roles[role].count
            for a in analyses if role in a.roles
        ]
        if shares:
            pooled[role] = tuple(_r(value) for value in np.mean(shares, axis=0))
    return pooled


# JSON


def template_to_dict(template: GrooveTemplate) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": template.id, "swing": template.swing,
        "push_pull": list(template.push_pull), "jitter": template.jitter,
    }
    if template.feel is not None:
        data["feel"] = {
            name: _listed(value) for name, value in _fields(template.feel).items()
        }
    return data


def _listed(value: Any) -> Any:
    return [_listed(item) for item in value] if isinstance(value, tuple) else value


def _tupled(value: Any) -> Any:
    return tuple(_tupled(item) for item in value) if isinstance(value, list) else value


def template_from_dict(data: Mapping[str, Any]) -> GrooveTemplate:
    values = _known(data, GrooveTemplate.__dataclass_fields__, "template")
    if values.get("feel") is not None:
        values["feel"] = GrooveFeel(
            **_known(values["feel"], GrooveFeel.__dataclass_fields__, "feel")
        )
    return GrooveTemplate(**values)


def profile_to_dict(profile: GrooveProfile) -> dict[str, Any]:
    texture = profile.texture
    return {
        "template": template_to_dict(profile.template),
        "kind": profile.kind, "origin": profile.origin, "style": profile.style,
        "bpm": profile.bpm, "loops": profile.loops, "hits": profile.hits,
        "swing_density": profile.swing_density,
        "histograms": {role: list(shares) for role, shares in profile.histograms.items()},
        "texture": None if texture is None else {
            "loops": texture.loops,
            "quartiles": {
                name: _listed(values) for name, values in texture.quartiles.items()
            },
        },
        "basis": list(profile.basis),
    }


def profile_from_dict(data: Mapping[str, Any]) -> GrooveProfile:
    values = _known(data, GrooveProfile.__dataclass_fields__, "profile")
    values["template"] = template_from_dict(values.get("template") or {})
    if values.get("texture") is not None:
        values["texture"] = TextureProfile(
            **_known(values["texture"], ("loops", "quartiles"), "texture")
        )
    return GrooveProfile(**values)


def _known(data: object, allowed: Iterable[str], where: str) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{where} must be an object")
    if set(data) - set(allowed):
        # The key itself could be a file name, so it is not repeated.
        raise ValueError(f"{where} has an unknown field")
    return {key: _tupled(_deep(value)) for key, value in data.items()}


def _deep(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _tupled(item) for key, item in value.items()}
    return value


def write_pool(path: str | Path, profiles: Iterable[GrooveProfile]) -> None:
    """Write a pool of profiles atomically. Ids must be unique."""

    listed = list(profiles)
    if len({profile.id for profile in listed}) != len(listed):
        raise ValueError("profile ids must be unique")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        {"schema": POOL_SCHEMA, "profiles": [profile_to_dict(p) for p in listed]},
        indent=1, allow_nan=False,
    )
    temporary = NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False)
    try:
        with temporary:
            temporary.write(text + "\n")
        Path(temporary.name).replace(target)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def read_pool(path: str | Path) -> dict[str, GrooveProfile]:
    """Read a pool as id to profile."""

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ValueError("the groove pool is not valid JSON") from None
    if not isinstance(data, dict) or data.get("schema") != POOL_SCHEMA:
        raise ValueError(f"the groove pool must have schema {POOL_SCHEMA}")
    if set(data) != {"schema", "profiles"} or not isinstance(data["profiles"], list):
        raise ValueError("the groove pool holds a schema and a list of profiles")
    try:
        profiles = [profile_from_dict(item) for item in data["profiles"]]
    except TypeError:
        raise ValueError("a groove profile has a missing or mistyped field") from None
    if len({profile.id for profile in profiles}) != len(profiles):
        raise ValueError("profile ids must be unique")
    return {profile.id: profile for profile in profiles}


# Built-in subgenres. Design starting points, not measurements: no published
# microtiming data was found for these styles. See docs/groove-mining.md.

_FRANE = "Base swing within 1.0-1.3:1, as in most of the 30 breaks in Frane (2017)."
_BACKBEAT = "Snare late on beat 2 but not on beat 4, frequent in Frane (2017)."
_ACCENT = "Off-sixteenth hats about 6 dB down, as in the Frane & Shams (2017) stimuli."
_LAID_BACK = "Louder snares sit later, the majority pattern in Danielsen et al. (2015)."
_GRID = "Kick on the grid and feel carried by dynamics, after Brovig-Hanssen et al. (2022)."
_DESIGN = "All other values are design choices to be tuned by ear."


def _by_beat(beat: float, e: float, and_: float, a: float) -> Curve:
    return (beat, e, and_, a) * 4


def _design(
    template_id: str, style: str, bpm: int, *,
    swing: int, push_pull: tuple[int, int, int, int],
    hats: Curve, percs: Curve,
    beat_two: float = 0.0, top_pocket: Curve = (0.0,) * BAR_STEPS,
    spread: tuple[float, float, float, float],
    level_spread: tuple[float, float, float, float],
    coupling: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    persistence: float = 0.5,
    ghosts: tuple[float, float, float] = (0.0, -15.0, 0.0),
    bar_drift: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    basis: tuple[str, ...],
) -> GrooveProfile:
    offsets = [
        [float(push + (swing if step % 2 else 0)) for step in range(BAR_STEPS)]
        for push in push_pull
    ]
    offsets[1][4] += beat_two
    for track in (2, 3):
        offsets[track] = [a + b for a, b in zip(offsets[track], top_pocket, strict=True)]
    empty: Curve = (None,) * BAR_STEPS
    drag, level, decay = ghosts
    return GrooveProfile(
        GrooveTemplate(template_id, swing, push_pull, 1, GrooveFeel(
            offsets=tuple(tuple(row) for row in offsets),
            # Kicks, backbeats and fills keep the velocities the generator chose.
            accents=(empty, empty, hats, percs),
            spread=spread, level_spread=level_spread, coupling=coupling,
            persistence=persistence, ghost_drag=drag, ghost_level=level, ghost_decay=decay,
            bar_drift=bar_drift,
        )),
        kind="hybrid", origin="design", style=style, bpm=bpm, basis=(*basis, _DESIGN),
    )


_BREAK_SPREAD = (0.4, 0.6, 0.8, 1.0)
_BREAK_LEVELS = (0.8, 1.2, 1.5, 1.5)
_CLUB_SPREAD = (0.0, 0.2, 0.5, 0.8)
_CLUB_LEVELS = (0.0, 0.5, 1.0, 1.5)
_LATE_WHEN_LOUD = (0.0, 0.15, 0.0, 0.0)

SUBGENRES: Mapping[str, GrooveProfile] = MappingProxyType({profile.id: profile for profile in (
    _design(
        "dnb-two-step", "DnB", 174, swing=1, push_pull=(0, 1, -1, 0), beat_two=1.0,
        hats=_by_beat(0, -8, -3, -8), percs=_by_beat(-3, -6, 0, -6),
        spread=(0.2, 0.4, 0.6, 0.8), level_spread=(0.5, 0.8, 1.2, 1.5),
        coupling=_LATE_WHEN_LOUD, ghosts=(1.0, -16.0, -1.0), bar_drift=(0.0, 0.0, 0.0, -0.5),
        basis=(_FRANE, _BACKBEAT, _LAID_BACK),
    ),
    _design(
        "dnb-liquid", "DnB", 172, swing=3, push_pull=(0, 1, 0, 1), beat_two=1.0,
        hats=_by_beat(-1, -6, 0, -7), percs=_by_beat(-4, -2, 0, -5),
        top_pocket=_by_beat(0, 0.5, 0, 1), spread=_BREAK_SPREAD, level_spread=_BREAK_LEVELS,
        coupling=_LATE_WHEN_LOUD, persistence=0.6, ghosts=(1.5, -15.0, -2.0),
        bar_drift=(0.0, 0.5, 0.0, -0.5), basis=(_FRANE, _BACKBEAT, _ACCENT, _LAID_BACK),
    ),
    _design(
        "dnb-halftime", "DnB", 170, swing=2, push_pull=(0, 3, 0, 1),
        hats=_by_beat(0, -9, -2, -5), percs=_by_beat(0, -4, -4, -1),
        spread=(0.3, 0.6, 1.0, 1.2), level_spread=_BREAK_LEVELS, coupling=_LATE_WHEN_LOUD,
        ghosts=(2.0, -17.0, -1.0), basis=(_FRANE, _LAID_BACK),
    ),
    _design(
        "jungle-chopped", "jungle", 165, swing=3, push_pull=(0, 1, -1, 0), beat_two=2.0,
        hats=_by_beat(0, -6, -2, -6), percs=_by_beat(-3, -1, -4, 0),
        top_pocket=_by_beat(0, 0, -0.5, 1), spread=(0.6, 0.8, 1.0, 1.2),
        level_spread=(1.0, 1.5, 1.8, 2.0), coupling=_LATE_WHEN_LOUD, persistence=0.4,
        ghosts=(1.5, -14.0, -2.0), bar_drift=(0.0, 0.5, 0.0, -1.0),
        basis=(_FRANE, _BACKBEAT, _ACCENT, _LAID_BACK),
    ),
    _design(
        "jungle-atmospheric", "jungle", 160, swing=2, push_pull=(0, 2, 0, 1), beat_two=1.0,
        hats=_by_beat(-1, -7, 0, -7), percs=_by_beat(-5, -2, -2, 0),
        spread=_BREAK_SPREAD, level_spread=_BREAK_LEVELS, coupling=_LATE_WHEN_LOUD,
        persistence=0.7, ghosts=(2.0, -17.0, -1.5), bar_drift=(0.0, 0.5, 0.5, 0.0),
        basis=(_FRANE, _BACKBEAT, _LAID_BACK),
    ),
    _design(
        "techno-peak", "groovier techno", 138, swing=0, push_pull=(0, 0, -1, 0),
        hats=_by_beat(-8, -10, 0, -9), percs=_by_beat(-4, 0, -4, -2),
        spread=(0.0, 0.0, 0.3, 0.5), level_spread=_CLUB_LEVELS, basis=(_GRID,),
    ),
    _design(
        "techno-minimal", "groovier techno", 127, swing=3, push_pull=(0, 0, 0, 1),
        hats=_by_beat(-9, -5, 0, -7), percs=_by_beat(-6, 0, -8, -2),
        top_pocket=_by_beat(0, -0.5, 0, 1), spread=_CLUB_SPREAD, level_spread=(0.0, 0.5, 1.5, 2.0),
        persistence=0.8, ghosts=(1.0, -16.0, 0.0), bar_drift=(0.0, 0.0, 0.5, -0.5), basis=(_GRID,),
    ),
    _design(
        "techno-dub", "groovier techno", 122, swing=2, push_pull=(0, 1, 1, 2),
        # Three-sixteenth echoes that fade across the bar.
        hats=_by_beat(-8, -8, 0, -6),
        percs=(0.0, -12.0, -12.0, -3.0, -12.0, -12.0, -6.0, -12.0,
               -12.0, -9.0, -12.0, -12.0, -12.0, -12.0, -12.0, -12.0),
        spread=_CLUB_SPREAD, level_spread=_CLUB_LEVELS, persistence=0.8, basis=(_GRID,),
    ),
    _design(
        "techno-broken", "groovier techno", 134, swing=4, push_pull=(0, 1, -1, 1),
        hats=_by_beat(-4, -7, 0, -3), percs=_by_beat(-3, -5, -2, 0),
        spread=(0.2, 0.4, 0.8, 1.0), level_spread=(0.5, 0.8, 1.5, 2.0),
        ghosts=(1.5, -14.0, -1.0), bar_drift=(0.0, 0.5, 0.0, -0.5), basis=(_GRID,),
    ),
    _design(
        "house-deep", "house", 121, swing=4, push_pull=(0, 1, 1, 1),
        hats=_by_beat(-9, -7, 0, -5), percs=_by_beat(-2, -6, 0, -3),
        spread=_CLUB_SPREAD, level_spread=_CLUB_LEVELS, persistence=0.7,
        ghosts=(1.5, -16.0, 0.0), basis=(_GRID,),
    ),
    _design(
        "house-jackin", "house", 126, swing=6, push_pull=(0, 0, 0, 0),
        hats=_by_beat(-7, -6, 0, -3), percs=_by_beat(-3, -4, -1, 0),
        top_pocket=_by_beat(0, -0.5, 0, 0.5), spread=_CLUB_SPREAD,
        level_spread=(0.0, 0.8, 1.2, 1.5), ghosts=(1.0, -13.0, -1.0), basis=(_GRID,),
    ),
    _design(
        "house-tech", "house", 127, swing=2, push_pull=(0, 0, -1, 0),
        hats=_by_beat(-9, -8, 0, -6), percs=_by_beat(-5, -1, -3, 0),
        spread=(0.0, 0.1, 0.4, 0.6), level_spread=_CLUB_LEVELS,
        bar_drift=(0.0, 0.0, 0.0, -0.5), basis=(_GRID,),
    ),
    _design(
        "house-garage", "house", 132, swing=7, push_pull=(0, 1, -1, 0),
        hats=_by_beat(-6, -7, 0, -2), percs=_by_beat(-4, -3, -2, 0),
        spread=(0.2, 0.3, 0.6, 0.9), level_spread=(0.5, 0.8, 1.5, 1.8),
        ghosts=(1.0, -14.0, -1.0), basis=(_GRID,),
    ),
)})


def subgenres_for(style: str) -> tuple[GrooveProfile, ...]:
    """Built-in subgenre profiles for one generator style."""

    if style not in BUILTIN_TEMPLATES:
        raise ValueError(f"unknown style: {style}")
    return tuple(profile for profile in SUBGENRES.values() if profile.style == style)


def find_template(
    template_id: str, pool: Mapping[str, GrooveProfile] | None = None
) -> GrooveTemplate:
    """Look an id up in ``pool``, then the subgenres, then the style defaults."""

    for profiles in (pool or {}, SUBGENRES):
        if template_id in profiles:
            return profiles[template_id].template
    if template_id in BUILTIN_TEMPLATES:
        return BUILTIN_TEMPLATES[template_id]
    raise ValueError(f"unknown groove template: {template_id}")
