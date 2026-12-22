"""Genre and subgenre taxonomy for kit generation and evaluation (#147).

Four parent genres (``dnb``, ``jungle``, ``techno``, ``house``) each map to one
of the generator styles in :mod:`ghostbreak.kits.presets`, whose presets are
unchanged. Each subgenre ships its own folklore JSON under
``folklore/subgenres/`` with targets, weights, decay factor and tempo, and
reuses its parent's generator style. Like the base presets, the files hold no
sample data and every target is tagged ``"source": "folklore"``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from types import MappingProxyType
from typing import Any

from ghostbreak.kits.manifest import CORE_ROLES
from ghostbreak.kits.presets import StylePreset, _parse_preset, load_preset
from ghostbreak.samples.features import CALIBRATION_FIELDS

SUBGENRES: MappingProxyType[str, tuple[str, ...]] = MappingProxyType(
    {
        "dnb": ("liquid", "neurofunk", "roller", "jump_up", "minimal_deep", "halftime"),
        "jungle": ("oldschool_ragga", "amen_choppage", "atmospheric", "darkside"),
        "techno": ("groovier_funky", "hypnotic_dub", "raw_industrial", "minimal", "peak_time"),
        "house": (
            "deep",
            "tech",
            "classic_90s",
            "garage_ukg",
            "minimal_micro",
            "afro_organic",
        ),
    }
)
GENRES = tuple(SUBGENRES)

# Parent genre → (generator style, label, tempo, description).
_PARENTS = {
    "dnb": ("DnB", "Drum & bass", 172, "Fast two-step breaks with tight, bright drums."),
    "jungle": ("jungle", "Jungle", 165, "Chopped, sampled breaks with lo-fi character."),
    "techno": (
        "groovier techno",
        "Techno",
        132,
        "Four-to-the-floor kicks with percussion-led grooves.",
    ),
    "house": ("house", "House", 124, "Four-to-the-floor kicks with offbeat hats and claps."),
}


@dataclass(frozen=True)
class GenreTarget:
    """What a kit is generated for or evaluated against.

    ``subgenre`` is ``None`` for a parent genre, whose preset is the shipped
    base style preset.
    """

    genre: str
    subgenre: str | None
    label: str
    description: str
    bpm: int
    preset: StylePreset

    @property
    def style(self) -> str:
        """The generator style that makes patterns for this target."""

        return self.preset.style

    @property
    def key(self) -> str:
        """``genre`` or ``genre-subgenre``: a stable, path-safe name."""

        return self.genre if self.subgenre is None else f"{self.genre}-{self.subgenre}"

    def describe(self) -> dict[str, Any]:
        return {
            "genre": self.genre,
            "subgenre": self.subgenre,
            "label": self.label,
            "description": self.description,
            "style": self.style,
            "bpm": self.bpm,
        }


def resolve_target(genre: str, subgenre: str | None = None) -> GenreTarget:
    """Look up a genre, or one of its subgenres.

    Case, spaces, slashes and hyphens do not matter (``"Jump-up"`` is ``jump_up``). The
    four generator style names are accepted as their parent genre.
    """

    genre_key = _genre_key(genre)
    if subgenre is None:
        return _parent(genre_key)
    if not isinstance(subgenre, str) or _slug(subgenre) not in SUBGENRES[genre_key]:
        raise ValueError(
            f"unknown {genre_key} subgenre {subgenre!r}; "
            f"expected one of {list(SUBGENRES[genre_key])}"
        )
    return _subgenre(genre_key, _slug(subgenre))


def all_targets(genre: str | None = None) -> tuple[GenreTarget, ...]:
    """Every parent and subgenre in taxonomy order, optionally for one genre."""

    genres = GENRES if genre is None else (_genre_key(genre),)
    return tuple(
        target
        for name in genres
        for target in (_parent(name), *(_subgenre(name, sub) for sub in SUBGENRES[name]))
    )


def genre_tree() -> list[dict[str, Any]]:
    """The taxonomy as JSON: parent genres, each with its subgenres."""

    return [
        {
            **_parent(genre).describe(),
            "subgenres": [_subgenre(genre, sub).describe() for sub in SUBGENRES[genre]],
        }
        for genre in GENRES
    ]


def _slug(name: str) -> str:
    return re.sub(r"[\s/-]+", "_", name.strip().casefold())


def _genre_key(genre: object) -> str:
    if isinstance(genre, str):
        slug = _slug(genre)
        if slug in SUBGENRES:
            return slug
        for key, (style, *_rest) in _PARENTS.items():
            if slug == _slug(style):
                return key
    raise ValueError(f"unknown genre {genre!r}; expected one of {list(GENRES)}")


@lru_cache(maxsize=None)
def _parent(genre: str) -> GenreTarget:
    style, label, bpm, description = _PARENTS[genre]
    return GenreTarget(genre, None, label, description, bpm, load_preset(style))


@lru_cache(maxsize=None)
def _subgenre(genre: str, subgenre: str) -> GenreTarget:
    name = f"{genre}-{subgenre}.json"
    source = resources.files("ghostbreak.kits.folklore").joinpath("subgenres", name)
    raw = json.loads(source.read_text(encoding="utf-8"))
    return _parse_subgenre(raw, genre, subgenre)


def _parse_subgenre(raw: Any, genre: str, subgenre: str) -> GenreTarget:
    where = f"subgenre preset {genre}/{subgenre}"
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a JSON object")
    if raw.get("genre") != genre or raw.get("subgenre") != subgenre:
        raise ValueError(f"{where} names a different genre or subgenre")
    for name in ("label", "description"):
        if not isinstance(raw.get(name), str) or not raw[name]:
            raise ValueError(f"{where} needs a non-empty {name}")
    bpm = raw.get("bpm")
    if isinstance(bpm, bool) or not isinstance(bpm, int) or bpm <= 0:
        raise ValueError(f"{where} bpm must be a positive integer")
    preset = _parse_preset(raw, expected_style=_PARENTS[genre][0])
    if set(preset.targets) != set(CORE_ROLES):
        raise ValueError(f"{where} needs targets for {list(CORE_ROLES)}")
    unknown = {name for fields in preset.targets.values() for name in fields} - set(
        CALIBRATION_FIELDS
    )
    if unknown:
        raise ValueError(f"{where} targets unknown descriptors {sorted(unknown)}")
    return GenreTarget(genre, subgenre, raw["label"], raw["description"], bpm, preset)


__all__ = [
    "GENRES",
    "SUBGENRES",
    "GenreTarget",
    "all_targets",
    "genre_tree",
    "resolve_target",
]
