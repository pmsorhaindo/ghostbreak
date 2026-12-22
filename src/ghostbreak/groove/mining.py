"""Analyse folders of private loops and pool them. Sources are only read.

Nothing returned or raised here holds a file name or path.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from ghostbreak.groove.analyzer import LoopAnalysis, analyze_loop
from ghostbreak.groove.private import file_identity
from ghostbreak.groove.templates import KINDS, GrooveProfile, layer_toploop, pool_loops
from ghostbreak.groove.texture import LoopTexture, measure_texture
from ghostbreak.groove.toploop import TOP_ROLES, is_toploop
from ghostbreak.samples.audio import read_audio

DEFAULT_MIN_FIT = 0.6
MINE_KINDS = ("auto", *KINDS[:2])
EXTENSIONS = frozenset((".wav", ".aif", ".aiff"))
_BPM = re.compile(r"(?<![0-9.])([0-9]{2,3})[ _-]?bpm", re.IGNORECASE)

MinedLoop = tuple[LoopAnalysis, LoopTexture]


def _sources(folder: Path) -> Iterator[Path]:
    for path in sorted(folder.iterdir()):
        if path.is_symlink() or path.name.startswith("."):
            continue
        if path.is_dir():
            yield from _sources(path)
        elif path.suffix.casefold() in EXTENSIONS and path.is_file():
            yield path


def audio_files(paths: Iterable[Path]) -> Iterator[Path]:
    """Yield the loops in ``paths``, which are folders or single files."""

    for path in paths:
        if path.is_file():
            yield path
        else:
            yield from _sources(path)


def _named_bpm(path: Path) -> float | None:
    """Tempo from a name such as ``x_174bpm``. Used for the fit, never stored."""

    match = _BPM.search(path.stem)
    return float(match[1]) if match and 30 <= int(match[1]) <= 300 else None


def mine_loops(
    paths: Iterable[Path], *, kind: str = "auto", bpm: float | None = None,
    min_fit: float = DEFAULT_MIN_FIT,
) -> tuple[dict[str, list[MinedLoop]], Counter[str]]:
    """Return analysed loops by kind and the count of skipped files by reason.

    ``paths`` are folders, searched to any depth, or single files.

    A file reached twice, through repeated or nested folders or a hard link,
    counts once: ``shareable`` relies on the number of distinct loops.
    """

    found: dict[str, list[MinedLoop]] = {"break": [], "toploop": []}
    skipped: Counter[str] = Counter()
    seen: set[tuple[int, int]] = set()  # Never leaves this function.
    for path in audio_files(paths):
        try:
            identity = file_identity(path)
            if identity in seen:
                skipped["same file again"] += 1
                continue
            seen.add(identity)
            audio = read_audio(path)
        except (OSError, ValueError):
            skipped["unreadable"] += 1
            continue
        try:
            rate = audio.info.sample_rate
            tempo = bpm if bpm is not None else _named_bpm(path)
            roles = {"allowed_roles": TOP_ROLES} if kind == "toploop" else {}
            loop = analyze_loop(audio.samples, rate, bpm=tempo, **roles)
            texture = measure_texture(audio.samples, rate)
        except ValueError:
            skipped["not a measurable loop"] += 1
            continue
        if loop.fit < min_fit:
            skipped["poor grid fit"] += 1
            continue
        label = kind if kind != "auto" else "toploop" if is_toploop(loop) else "break"
        found[label].append((loop, texture))
    return found, skipped


def build_profiles(
    template_id: str, found: Mapping[str, list[MinedLoop]], style: str | None
) -> list[GrooveProfile]:
    """One profile per kind found, plus their layered hybrid when both are."""

    mixed = all(found.values())
    profiles = []
    for kind, loops in found.items():
        if loops:
            name = f"{template_id}-{kind}" if mixed else template_id
            profiles.append(pool_loops(
                name, [loop for loop, _ in loops], [texture for _, texture in loops],
                kind=kind, style=style,
            ))
    if mixed:
        profiles.append(layer_toploop(template_id, *profiles))
    return profiles
