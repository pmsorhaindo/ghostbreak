"""Families of 2 to 8 related patterns that sit side by side in a bank (#149).

One seed fixes a family's core groove: genre feel, tempo, kick choices, ghosts
and percussion. Each member is that groove with one musical change, so moving
from A to B to C reads as a progression rather than a new beat. The last member
is always the turnaround. Every member carries its own native fill
(:mod:`ghostbreak.generator.fills`).

``generate_family`` returns PatternDocuments. Names and ordering live in
``meta`` (``family_id``, ``variation_label``, ``bank_order_hint``); the family
id and label are also in the provenance, so members of different families never
share a pattern id.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from ghostbreak.generator.fills import (
    FILL_BAR,
    GENRE_FILLS,
    HAT,
    KICK,
    PERC,
    SNARE,
    Hits,
    add_fill,
)
from ghostbreak.generator.groove import GrooveTemplate, apply_groove, get_template
from ghostbreak.generator.patterns import Break
from ghostbreak.model.pattern_doc import Groove, PatternDocument, Provenance, Track
from ghostbreak.project.breakbeat import Hit

GENERATOR_NAME = "variation_family"
MIN_VARIATIONS = 2
MAX_VARIATIONS = 8
DEFAULT_VARIATIONS = 4
MIN_BPM = 30
MAX_BPM = 300
MAX_SEED = 2**31 - 1
LABELS = "ABCDEFGH"

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,39}")


@dataclass(frozen=True)
class Feel:
    """Steps (1 to 16) of one subgenre's bar. Bars 2 and 4 may differ on kick and snare."""

    bpm: int
    kick: tuple[int, ...]
    snare: tuple[int, ...]
    hats: tuple[int, ...]
    extra_kicks: tuple[int, ...]
    ghosts: tuple[int, ...]
    busy_hats: tuple[int, ...]
    perc: tuple[int, ...]
    answer_kick: tuple[int, ...] | None = None
    answer_snare: tuple[int, ...] | None = None
    accent_offbeat: bool = False


_ODD = (1, 3, 5, 7, 9, 11, 13, 15)
_EVEN = (2, 4, 6, 8, 10, 12, 14, 16)
_OFFBEATS = (3, 7, 11, 15)
_FOUR = (1, 5, 9, 13)

_DNB = Feel(
    172, (1, 11), (5, 13), _ODD,
    extra_kicks=(3, 8, 15), ghosts=(4, 7, 8, 10, 12, 16), busy_hats=(2, 6, 10, 14),
    perc=(3, 6, 11, 14),
)
_JUNGLE = Feel(
    165, (1, 3, 11), (5, 13), _ODD,
    extra_kicks=(7, 10, 12), ghosts=(8, 10, 12, 16), busy_hats=(4, 8, 12, 16),
    perc=(2, 6, 7, 10, 14), answer_kick=(1, 3, 11), answer_snare=(5, 15),
)
_TECHNO = Feel(
    132, _FOUR, (13,), _OFFBEATS,
    extra_kicks=(4, 8, 12, 16), ghosts=(4, 7, 10, 15), busy_hats=(2, 6, 10, 14),
    perc=(3, 4, 7, 10, 12, 15), accent_offbeat=True,
)
_HOUSE = Feel(
    124, _FOUR, (5, 13), _OFFBEATS,
    extra_kicks=(8, 12, 16), ghosts=(4, 8, 10, 16), busy_hats=(1, 5, 9, 13, 16),
    perc=(4, 6, 10, 11, 14), accent_offbeat=True,
)

# Subgenre names follow the kit taxonomy (#147), so a kit and a pattern family
# made for the same subgenre carry the same tag.
FEELS: Mapping[str, Mapping[str | None, Feel]] = {
    "dnb": {
        None: _DNB,
        "liquid": replace(_DNB, ghosts=(4, 8, 10, 12), extra_kicks=(8, 15)),
        "neurofunk": replace(_DNB, bpm=174, kick=(1, 7, 11), extra_kicks=(3, 4, 14)),
        "roller": replace(_DNB, bpm=174, answer_kick=(1, 8, 11), busy_hats=_EVEN),
        "jump_up": replace(_DNB, bpm=174, kick=(1, 4, 11), extra_kicks=(7, 12, 15)),
        "minimal_deep": replace(_DNB, hats=_OFFBEATS, extra_kicks=(8, 14), ghosts=(4, 10, 16)),
        "halftime": replace(
            _DNB, kick=(1, 4), snare=(9,), extra_kicks=(7, 12, 15), ghosts=(6, 11, 14, 16)
        ),
    },
    "jungle": {
        None: _JUNGLE,
        "oldschool_ragga": replace(_JUNGLE, bpm=162, extra_kicks=(7, 8, 10), perc=(2, 4, 7, 10, 12, 15)),
        "amen_choppage": replace(
            _JUNGLE, bpm=168, snare=(5, 8, 13), answer_snare=(5, 11, 15), busy_hats=_EVEN
        ),
        "atmospheric": replace(_JUNGLE, bpm=160, kick=(1, 11), answer_kick=(1, 7, 11)),
        "darkside": replace(_JUNGLE, bpm=164, kick=(1, 4, 11), answer_kick=(1, 4, 10)),
    },
    "techno": {
        None: _TECHNO,
        "groovier_funky": replace(_TECHNO, snare=(5, 13)),
        "hypnotic_dub": replace(_TECHNO, bpm=130, snare=(8,), ghosts=(3, 11, 14), extra_kicks=(16,)),
        "raw_industrial": replace(_TECHNO, bpm=142, hats=_ODD, extra_kicks=(4, 7, 12, 15, 16)),
        "minimal": replace(_TECHNO, bpm=127, perc=(4, 7, 12, 15), extra_kicks=(12, 16)),
        "peak_time": replace(_TECHNO, bpm=136, snare=(5, 13), busy_hats=_EVEN),
    },
    "house": {
        None: _HOUSE,
        "deep": replace(_HOUSE, bpm=122, extra_kicks=(8, 16), perc=(4, 7, 10, 15)),
        "tech": replace(_HOUSE, bpm=127, busy_hats=_EVEN, perc=(2, 4, 7, 10, 12, 15)),
        "classic_90s": replace(_HOUSE, bpm=124, busy_hats=(1, 5, 9, 13, 14, 16)),
        "garage_ukg": replace(
            _HOUSE, bpm=132, kick=(1, 11), answer_kick=(1, 8, 11), extra_kicks=(4, 14, 16)
        ),
        "minimal_micro": replace(_HOUSE, bpm=125, perc=(4, 11, 14), ghosts=(8, 16)),
        "afro_organic": replace(_HOUSE, bpm=121, perc=(1, 4, 7, 9, 11, 12, 15), extra_kicks=(4, 12)),
    },
}
GENRES = tuple(FEELS)

# The base generator's style name. It selects the groove template.
STYLE_BY_GENRE: Mapping[str, str] = {
    "dnb": "DnB",
    "jungle": "jungle",
    "techno": "groovier techno",
    "house": "house",
}
_GENRE_ALIASES = {
    **{name: name for name in GENRES},
    "groovier_techno": "techno",
    "drum_and_bass": "dnb",
}

# What each family size plays, in bank order.
PROGRESSIONS: Mapping[int, tuple[str, ...]] = {
    2: ("core", "turnaround"),
    3: ("stripped", "core", "turnaround"),
    4: ("stripped", "core", "busy", "turnaround"),
    5: ("stripped", "core", "percussive", "busy", "turnaround"),
    6: ("stripped", "core", "percussive", "busy", "syncopated", "turnaround"),
    7: ("stripped", "core", "percussive", "busy", "syncopated", "breakdown", "turnaround"),
    8: (
        "stripped", "core", "percussive", "busy", "syncopated", "breakdown", "peak",
        "turnaround",
    ),
}


@dataclass(frozen=True)
class VariationFamily:
    """Related patterns in bank order."""

    family_id: str
    name: str
    genre: str
    subgenre: str | None
    bpm: int
    seed: int
    patterns: tuple[PatternDocument, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "name": self.name,
            "genre": self.genre,
            "subgenre": self.subgenre,
            "bpm": self.bpm,
            "seed": self.seed,
            "count": len(self.patterns),
        }


def _slug(name: str) -> str:
    return re.sub(r"[\s/-]+", "_", name.strip().casefold())


def resolve_genre(genre: object, subgenre: object = None) -> tuple[str, str | None]:
    """Return canonical genre and subgenre names, or raise ``ValueError``.

    Case, spaces, slashes and hyphens do not matter: ``"Jump-up"`` is ``jump_up``.
    """

    key = _GENRE_ALIASES.get(_slug(genre)) if isinstance(genre, str) else None
    if key is None:
        raise ValueError(f"genre must be one of {list(GENRES)}")
    if subgenre is None:
        return key, None
    name = _slug(subgenre) if isinstance(subgenre, str) else None
    if not name or name not in FEELS[key]:
        known = sorted(sub for sub in FEELS[key] if sub)
        raise ValueError(f"{key} subgenre must be one of {known}")
    return key, name


def generate_family(
    genre: str,
    *,
    subgenre: str | None = None,
    seed: int = 0,
    count: int = DEFAULT_VARIATIONS,
    name: str | None = None,
    bpm: int | None = None,
    groove_intensity: float = 0.0,
    groove_template: GrooveTemplate | None = None,
) -> VariationFamily:
    """Generate ``count`` adjacent variations of one groove, each with a native fill.

    The same arguments give the same documents. ``bpm`` defaults to the
    subgenre's tempo and ``name`` to ``<GENRE>-<SUBGENRE>-<seed>``; members are
    called ``<name>_A``, ``<name>_B`` and so on.

    ``groove_template`` replaces the style's own timing. One with a ``feel`` also
    shapes velocity. It does nothing while ``groove_intensity`` is 0.
    """

    genre, subgenre = resolve_genre(genre, subgenre)
    _integer("seed", seed, 0, MAX_SEED)
    _integer("count", count, MIN_VARIATIONS, MAX_VARIATIONS)
    feel = FEELS[genre][subgenre]
    bpm = feel.bpm if bpm is None else _integer("bpm", bpm, MIN_BPM, MAX_BPM)
    slug = genre if subgenre is None else f"{genre}-{subgenre}"
    if name is None:
        name = f"{slug.upper()}-{seed}"
    elif not isinstance(name, str) or not _NAME.fullmatch(name) or name != name.strip():
        raise ValueError(
            "name must be 1 to 40 letters, digits, spaces, '-' or '_', starting with "
            "a letter or digit"
        )
    # Checked by groove_offsets too, but it must be a number before it is hashed.
    if isinstance(groove_intensity, bool) or not isinstance(groove_intensity, (int, float)):
        raise TypeError("groove_intensity must be a number")
    if not 0 <= groove_intensity <= 1:
        raise ValueError("groove_intensity must be 0 to 1")
    if groove_template is not None and not isinstance(groove_template, GrooveTemplate):
        raise TypeError("groove_template must be a GrooveTemplate or None")

    settings = [genre, subgenre, seed, count, name, bpm, float(groove_intensity)]
    if groove_template is not None and groove_intensity:
        # The whole template: mining again can change what an id stands for.
        settings.append(asdict(groove_template))
    digest = hashlib.sha256(json.dumps(settings).encode("ascii")).hexdigest()
    family_id = f"{slug}-{seed}-{digest[:10]}"

    core = _Core(feel, random.Random(f"family:{slug}:{seed}"))
    fills = GENRE_FILLS[genre]
    built: dict[str, PatternDocument] = {}

    def document(index: int, role: str) -> PatternDocument:
        label = LABELS[index]
        kind = fills[0] if role == "turnaround" else fills[(index + 1) % len(fills)]
        rng = random.Random(f"fill:{slug}:{seed}:{role}")
        hits, conditions = add_fill(core.variation(role), kind, rng)
        brk = Break(
            STYLE_BY_GENRE[genre],
            bpm,
            tuple(
                Hit(track, step, velocity)
                for (track, step), velocity in sorted(
                    hits.items(), key=lambda item: (item[0][1], item[0][0])
                )
            ),
        )
        offsets, groove = {}, Groove()
        if groove_intensity:
            # One pattern_index for all, so the family shares its timing feel.
            template = groove_template or get_template(brk.style)
            brk, offsets = apply_groove(
                brk, seed=seed, intensity=groove_intensity, template=template
            )
            groove = Groove(
                "generated", seed=seed, intensity=groove_intensity, pattern_index=0,
                template_id=template.id,
            )
        doc = PatternDocument.from_break(
            brk,
            offsets,
            groove=groove,
            provenance=Provenance(
                f"{GENERATOR_NAME}:{family_id}:{label}",
                seed,
                None if role == "core" else built["core"].id,
            ),
            meta={
                "name": f"{name}_{label}",
                "family_id": family_id,
                "family_name": name,
                "variation_label": label,
                "variation_role": role,
                "bank_order_hint": index,
                "genre": genre,
                "subgenre": subgenre,
                "fill": kind,
            },
        )
        return replace(doc, tracks=tuple(_with_conditions(t, conditions) for t in doc.tracks))

    roles = PROGRESSIONS[count]
    # The core comes first because the others name it as their parent.
    for role in sorted(roles, key=lambda role: role != "core"):
        built[role] = document(roles.index(role), role)
    return VariationFamily(
        family_id, name, genre, subgenre, bpm, seed, tuple(built[role] for role in roles)
    )


def _with_conditions(track: Track, conditions: Mapping[tuple[int, int], str]) -> Track:
    return replace(
        track,
        steps=tuple(
            replace(step, trig_condition=conditions.get((track.index, step.step)))
            for step in track.steps
        ),
    )


class _Core:
    """The seeded choices every member of a family shares."""

    def __init__(self, feel: Feel, rng: random.Random) -> None:
        self.feel = feel
        self.extra = tuple(rng.sample(feel.extra_kicks, min(2, len(feel.extra_kicks))))
        self.pushed_bars = rng.choice(((1, 3), (0, 2), (1,), (3,)))
        self.ghosts = tuple(rng.sample(feel.ghosts, min(3, len(feel.ghosts))))
        self.perc = tuple(sorted(rng.sample(feel.perc, min(3, len(feel.perc)))))
        self.perc_answer = tuple(sorted(rng.sample(feel.perc, min(2, len(feel.perc)))))
        # Velocity feel by track and step in the bar, repeated in every bar.
        self.lean = {(t, s): rng.randint(-4, 4) for t in range(4) for s in range(1, 17)}

    def variation(self, role: str) -> Hits:
        hits: Hits = {}
        for bar in range(4):
            self._bar(hits, role, bar)
        if role in ("turnaround", "peak"):
            self._turn(hits)
        return hits

    def _bar(self, hits: Hits, role: str, bar: int) -> None:
        feel = self.feel
        answer = bar % 2 == 1

        def put(track: int, steps: tuple[int, ...], velocity: int) -> None:
            for step in steps:
                level = max(1, min(127, velocity + self.lean[track, step]))
                hits.setdefault((track, bar * 16 + step), level)

        full = role in ("busy", "peak")
        snares = feel.answer_snare if answer and feel.answer_snare else feel.snare
        put(SNARE, snares, 118)

        kicks = feel.answer_kick if answer and feel.answer_kick else feel.kick
        if role == "breakdown":
            put(KICK, (1,) if not answer else (), 120)
        else:
            put(KICK, (1,), 123)
            put(KICK, kicks, 112)
            if role != "stripped" and bar in self.pushed_bars:
                put(KICK, self.extra[:1], 90)
            if role in ("syncopated", "peak"):
                put(KICK, self.extra, 96)

        if role == "stripped":
            put(HAT, _OFFBEATS, 80)
            return
        strong = _OFFBEATS if feel.accent_offbeat else _FOUR
        put(HAT, tuple(step for step in feel.hats if step in strong), 92)
        put(HAT, feel.hats, 68)
        put(SNARE, self.ghosts[: 3 if full else 1], 44)
        if full:
            put(HAT, feel.busy_hats, 50)
        if role in ("percussive", "breakdown") or full:
            put(PERC, self.perc_answer if answer else self.perc, 74)

    def _turn(self, hits: Hits) -> None:
        """Turn bar 4 around: pushed kicks, a snare pickup, hats out at the end."""

        last = FILL_BAR - 1
        for step in self.extra:
            hits.setdefault((KICK, last + step), 98)
        for step, velocity in ((14, 62), (15, 82), (16, 102)):
            hits[SNARE, last + step] = max(velocity, hits.get((SNARE, last + step), 0))
        for step in (14, 15, 16):
            hits.pop((HAT, last + step), None)


def _integer(name: str, value: object, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be {low} to {high}")
    return value


__all__ = [
    "FEELS",
    "GENRES",
    "PROGRESSIONS",
    "STYLE_BY_GENRE",
    "Feel",
    "VariationFamily",
    "generate_family",
    "resolve_genre",
]
