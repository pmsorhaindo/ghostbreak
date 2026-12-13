"""Write a seeded bank with shared Flex defaults. See docs/bank-writer.md."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ghostbreak.generator import Break, generate_bank, generate_phrase_bank
from ghostbreak.project.breakbeat import four_bar_break
from ghostbreak.project.card import WrittenSet, _break_bank, _write_set
from ghostbreak.project.project_text import DEFAULT_OS_VERSION
from ghostbreak.samples import ImportedSample
from ghostbreak.samples.selection import assign_slots, import_break_samples, select_samples

MODWERK_OS_VERSION = "R0178  MW 0.8.5"


def _representative(patterns: Sequence[Break]) -> Break:
    """Include percussion in the kit if any pattern in the group uses it."""

    for pattern in patterns:
        if any(hit.track == 3 for hit in pattern.hits):
            return pattern
    return patterns[0]


@dataclass(frozen=True)
class GroupedKits:
    """Proposed Part defaults in track order and relative sources in slot order."""

    kits: tuple[tuple[int, ...], ...]
    sources: tuple[Path, ...]


def plan_grouped_kits(
    breaks: Sequence[Break], rows: Iterable[Mapping[str, object]], *, seed: int
) -> GroupedKits:
    """Plan one kit per four patterns without importing or linking Parts."""

    if not 1 <= len(breaks) <= 16:
        raise ValueError("a bank needs 1 to 16 breaks")
    representatives = [
        _representative(breaks[start : start + 4]) for start in range(0, len(breaks), 4)
    ]
    selections = select_samples(representatives, rows, seed=seed)
    slots = assign_slots(selections)
    kits = tuple(tuple(slots[path] for path in kit) for kit in selections)
    return GroupedKits(kits, tuple(slots))


def write_bank(
    card_folder: str | Path,
    set_name: str,
    project_name: str,
    rows: Iterable[Mapping[str, object]],
    source_pool: str | Path,
    *,
    seed: int,
    count: int = 16,
    styles: Sequence[str] | None = None,
    bpm: int = 165,
    os_version: str | None = None,
    bars: int = 4,
) -> WrittenSet:
    """Write 1–16 breaks. A single four-bar pattern uses the milestone-1 break.

    All patterns share one kit until Part switching is verified on hardware.
    The same seed drives rhythm generation and indexed sample selection.
    """

    if type(bars) is int and bars == 4:
        patterns = generate_bank(seed, count=count, styles=styles)
    else:
        patterns = generate_phrase_bank(seed, count=count, styles=styles, bars=bars)
    milestone = count == 1 and bars == 4
    if milestone:
        patterns[0] = replace(patterns[0], hits=four_bar_break())
    if os_version is None:
        os_version = DEFAULT_OS_VERSION if milestone else MODWERK_OS_VERSION

    def prepare(audio_dir: Path) -> tuple[tuple[ImportedSample, ...], bytes]:
        plan = import_break_samples(
            [_representative(patterns)], rows, source_pool, audio_dir, seed=seed
        )
        track_slots = {item.track: item.slot for item in plan.breaks[0].tracks}
        bank = _break_bank(bpm, (pattern.hits for pattern in patterns), track_slots, bars=bars)
        return plan.slots, bank

    return _write_set(card_folder, set_name, project_name, bpm, os_version, prepare)
