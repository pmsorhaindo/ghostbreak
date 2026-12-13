"""Plan Flex slots for generated hits without reading audio. See docs/sample-locks.md."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ghostbreak.generator import Break
from ghostbreak.project.bankwrite import _representative
from ghostbreak.project.breakbeat import Hit
from ghostbreak.samples.selection import assign_slots, select_samples

PatternSlots = tuple[tuple[Hit, int], ...]


@dataclass(frozen=True)
class Variants:
    """Choose a second snare for ghosts, a second hat, or a kit per pattern."""

    ghost_snares: bool = True
    alternate_hats: bool = True
    per_pattern: bool = False


@dataclass(frozen=True)
class VariantPlan:
    """One-based slots by track and by hit, with relative sources in slot order."""

    defaults: tuple[int, ...]
    patterns: tuple[PatternSlots, ...]
    sources: tuple[Path, ...]


def _slot_plan(
    defaults: tuple[Path, ...], patterns: Sequence[dict[Hit, Path]]
) -> VariantPlan:
    """Reserve the Part defaults first, then number new paths in hit order."""

    slots = assign_slots([defaults, *(tuple(pattern.values()) for pattern in patterns)])
    return VariantPlan(
        defaults=tuple(slots[path] for path in defaults),
        patterns=tuple(
            tuple((hit, slots[path]) for hit, path in pattern.items())
            for pattern in patterns
        ),
        sources=tuple(slots),
    )


def plan_variants(
    breaks: Sequence[Break],
    rows: Iterable[Mapping[str, object]],
    *,
    seed: int,
    variants: Variants = Variants(),
) -> VariantPlan:
    """Pick each hit's sample, skipping percussion when the index lacks it."""

    if not 1 <= len(breaks) <= 16:
        raise ValueError("a bank needs 1 to 16 breaks")
    # The first two selections differ in each class with multiple choices.
    # Ask for both even when the bank shares one base kit.
    if variants.per_pattern and len(breaks) > 1:
        kits = select_samples(breaks, rows, seed=seed)
    else:
        kits = select_samples([_representative(breaks)] * 2, rows, seed=seed)
    # Percussion can first appear after pattern 1.
    defaults = kits[0][:3] + next((kit[3:] for kit in kits if len(kit) == 4), ())

    patterns = []
    for index, pattern in enumerate(breaks):
        kit = kits[index] if variants.per_pattern else defaults
        hits = {}
        hats = 0
        for hit in pattern.hits:
            track = hit.track
            if track == 3 and len(kit) == 3:
                continue
            path = kit[track]
            if track == 2:
                hats += 1
            ghost = variants.ghost_snares and track == 1 and hit.velocity <= 54
            alternate = variants.alternate_hats and track == 2 and hats % 2 == 0
            if ghost or alternate:
                path = kits[1][track] if path == kits[0][track] else kits[0][track]
            hits[hit] = path
        patterns.append(hits)
    return _slot_plan(defaults, patterns)
