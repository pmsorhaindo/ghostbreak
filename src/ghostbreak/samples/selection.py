"""Choose indexed one-shots and import one copy per project Flex slot."""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ghostbreak.generator import Break
from ghostbreak.samples import pool
from ghostbreak.samples.pool import ImportedSample
from ghostbreak.samples.recipe import Recipe

_TRACK_CLASSES = ("kick", "snare", "hat", "perc")
_FLEX_LIMIT = 128


@dataclass(frozen=True)
class TrackSample:
    """One zero-based track, its one-based slot and its pool-relative source."""

    track: int
    slot: int
    source: Path
    imported: ImportedSample

    @property
    def imported_name(self) -> str:
        return self.imported.pool_path.name


@dataclass(frozen=True)
class BreakSamples:
    """Assignments for one zero-based pattern in the generated bank."""

    break_index: int
    tracks: tuple[TrackSample, ...]


@dataclass(frozen=True)
class SamplePlan:
    """Per-pattern choices and the unique imports in Flex slot order."""

    breaks: tuple[BreakSamples, ...]
    slots: tuple[ImportedSample, ...]


def _class_choices(
    rows: Iterable[Mapping[str, object]], seed: int
) -> list[list[Path]]:
    """Shuffle each class in track order, independent of the order of index rows."""

    by_class: dict[str, set[Path]] = {label: set() for label in _TRACK_CLASSES}
    for row in rows:
        label = row["class"]
        if label == "other":
            continue
        if not isinstance(label, str) or label not in by_class:
            raise ValueError(f"unknown sample class {label!r}")
        path = row["path"]
        if not isinstance(path, str):
            raise ValueError("expected a string index path")
        relative = Path(path)
        if not relative.parts or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("index paths must stay inside the source pool")
        by_class[label].add(relative)

    rng = random.Random(seed)
    choices = []
    for label in _TRACK_CLASSES:
        paths = sorted(by_class[label], key=Path.as_posix)
        if not paths and label != "perc":
            raise ValueError(f"missing required sample class: {label}")
        rng.shuffle(paths)
        choices.append(paths)
    return choices


def select_samples(
    breaks: Sequence[Break], rows: Iterable[Mapping[str, object]], *, seed: int
) -> tuple[tuple[Path, ...], ...]:
    """Return relative source paths in break then track order, without reading files."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not 1 <= len(breaks) <= 16:
        raise ValueError("a bank needs 1 to 16 breaks")

    choices = _class_choices(rows, seed)
    selections = []
    for index, pattern in enumerate(breaks):
        has_perc = any(hit.track == 3 for hit in pattern.hits)
        # Count through combinations without building their Cartesian product.
        # Rotate each class by earlier digits so the slower tracks vary too.
        remaining, rotation = index, 0
        selected = []
        for track, paths in enumerate(choices):
            if track == 3 and (not paths or not has_perc):
                continue
            remaining, digit = divmod(remaining, len(paths))
            selected.append(paths[(digit + rotation) % len(paths)])
            rotation += digit
        selections.append(tuple(selected))
    return tuple(selections)


def assign_slots(selections: Iterable[Sequence[Path]]) -> dict[Path, int]:
    """Number distinct source paths in first-use order across the project."""

    slots: dict[Path, int] = {}
    for tracks in selections:
        for path in tracks:
            if path in slots:
                continue
            if len(slots) == _FLEX_LIMIT:
                raise ValueError(f"project exceeds the {_FLEX_LIMIT} Flex slot limit")
            slots[path] = len(slots) + 1
    return slots


def _representative(patterns: Sequence[Break]) -> Break:
    """Include percussion in the kit if any pattern in the group uses it."""

    for pattern in patterns:
        if any(hit.track == 3 for hit in pattern.hits):
            return pattern
    return patterns[0]


def _import_sources(
    paths: Iterable[Path],
    source_pool: str | Path,
    audio_dir: str | Path,
    recipe: Recipe | None = None,
) -> tuple[ImportedSample, ...]:
    """Resolve pool-relative paths, refuse escapes, and import with dither_seed=0.

    ``recipe`` of ``None`` is the plain default import, byte for byte.
    """

    root = Path(source_pool).resolve()
    if Path(audio_dir).resolve().is_relative_to(root):
        # The importer only protects selected sources from name collisions.
        raise ValueError("AUDIO must be outside the source pool")
    sources = [root / path for path in paths]
    if any(not source.resolve().is_relative_to(root) for source in sources):
        raise ValueError("indexed source resolves outside the source pool")
    return pool.import_samples(
        sources, audio_dir, dither_seed=0, recipe=recipe
    ).samples


def import_break_samples(
    breaks: Sequence[Break],
    rows: Iterable[Mapping[str, object]],
    source_pool: str | Path,
    audio_pool: str | Path,
    *,
    seed: int,
) -> SamplePlan:
    """Select and import a bank's one-shots into a separate AUDIO pool."""

    selections = select_samples(breaks, rows, seed=seed)
    slots = assign_slots(selections)
    copies = _import_sources(slots, source_pool, audio_pool)
    assignments = []
    for index, paths in enumerate(selections):
        tracks = []
        for track, path in enumerate(paths):
            slot = slots[path]
            tracks.append(TrackSample(track, slot, path, copies[slot - 1]))
        assignments.append(BreakSamples(index, tuple(tracks)))
    return SamplePlan(tuple(assignments), copies)
