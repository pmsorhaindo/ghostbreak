"""Write a seeded bank with shared Flex defaults. See docs/bank-writer.md."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ghostbreak.generator import (
    Break, GrooveTemplate, apply_groove, generate_bank, generate_phrase_bank,
)
from ghostbreak.generator.groove import _validate_groove
from ghostbreak.project.breakbeat import Hit, four_bar_break
from ghostbreak.project.card import WrittenSet, _break_bank, _write_set
from ghostbreak.project.project_text import DEFAULT_OS_VERSION
from ghostbreak.samples import ImportedSample
from ghostbreak.samples.selection import (
    _representative,
    assign_slots,
    import_break_samples,
    select_samples,
)

MODWERK_OS_VERSION = "R0178  MW 0.8.5"


def _check_groove(bars: int, groove: float) -> None:
    if bars != 4 and groove != 0:
        raise ValueError("groove requires bars=4 (sixteenth-note grid)")


def _check_micro_timing(groove: float, micro_timing: bool) -> None:
    if not isinstance(micro_timing, bool):
        raise TypeError("micro_timing must be a bool")
    if groove != 0 and not micro_timing:
        raise ValueError(
            "groove writes micro-timing bytes that are unverified on hardware (#19); "
            "pass micro_timing=True to opt in"
        )


def _timing_seed(
    seed: int, groove_seed: int | None, bars: int, groove: float, micro_timing: bool = False,
    template: GrooveTemplate | None = None,
) -> int:
    _check_groove(bars, groove)
    timing_seed = seed if groove_seed is None else groove_seed
    _validate_groove(timing_seed, groove)
    _check_micro_timing(groove, micro_timing)
    if template is not None and not isinstance(template, GrooveTemplate):
        raise TypeError("groove_template must be a GrooveTemplate or None")
    return timing_seed


def _groove_breaks(
    patterns: Iterable[Break], indexes: Iterable[int], *, seed: int, intensity: float,
    template: GrooveTemplate | None,
) -> tuple[list[tuple[Hit, ...]], list[dict[tuple[int, int], int]]]:
    """Return each pattern's hits with the template's dynamics, and its tick offsets.

    Pick samples from the generated patterns, not from these hits: a changed
    velocity must not turn a backbeat into a ghost note.
    """

    grooved = [
        apply_groove(
            pattern, seed=seed, intensity=intensity, pattern_index=index, template=template
        )
        for pattern, index in zip(patterns, indexes, strict=True)
    ]
    return [pattern.hits for pattern, _ in grooved], [offsets for _, offsets in grooved]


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
    groove: float = 0.0,
    groove_seed: int | None = None,
    groove_template: GrooveTemplate | None = None,
    micro_timing: bool = False,
    kits: int = 1,
    variants: bool = False,
    flex_ram_budget_mb: float = 64.0,
) -> WrittenSet:
    """Write 1–16 breaks. A single four-bar pattern uses the milestone-1 break.

    All patterns share one kit until Part switching is verified on hardware.
    The same seed drives rhythm generation and indexed sample selection.
    Four-bar groove defaults to the bank seed. The milestone break stays on the grid.
    Micro-timing bytes are unverified on hardware (#19), so a nonzero ``groove``
    needs ``micro_timing=True``; the default output has no micro-timing offsets.
    ``groove_template`` replaces the per-style defaults on every pattern. One with
    a ``feel`` also shapes the amp VOL locks. It does nothing while ``groove`` is 0.

    Pass ``kits`` > 1 to write the same breaks into banks 1..N with one kit
    per bank (#82). ``kits=1`` keeps today's single-bank byte layout.
    """

    if isinstance(kits, bool) or not isinstance(kits, int) or not 1 <= kits <= 16:
        raise ValueError("kits must be an integer from 1 to 16")
    if kits != 1 or variants:
        from ghostbreak.project.kitbanks import write_kit_banks

        return write_kit_banks(
            card_folder,
            set_name,
            project_name,
            rows,
            source_pool,
            seed=seed,
            kits=kits,
            count=count,
            styles=styles,
            bpm=bpm,
            os_version=os_version,
            bars=bars,
            groove=groove,
            groove_seed=groove_seed,
            groove_template=groove_template,
            micro_timing=micro_timing,
            variants=variants,
            flex_ram_budget_mb=flex_ram_budget_mb,
        )

    timing_seed = _timing_seed(seed, groove_seed, bars, groove, micro_timing, groove_template)
    if type(bars) is int and bars == 4:
        patterns = generate_bank(seed, count=count, styles=styles)
    else:
        patterns = generate_phrase_bank(seed, count=count, styles=styles, bars=bars)
    milestone = count == 1 and bars == 4
    micro = None
    if milestone:
        patterns[0] = replace(patterns[0], hits=four_bar_break())
    hits = [p.hits for p in patterns]
    if bars == 4 and not milestone:
        hits, micro = _groove_breaks(
            patterns, range(count), seed=timing_seed, intensity=groove, template=groove_template
        )
    if os_version is None:
        os_version = DEFAULT_OS_VERSION if milestone else MODWERK_OS_VERSION

    def prepare(audio_dir: Path) -> tuple[tuple[ImportedSample, ...], bytes]:
        plan = import_break_samples(
            [_representative(patterns)], rows, source_pool, audio_dir, seed=seed
        )
        track_slots = {item.track: item.slot for item in plan.breaks[0].tracks}
        bank = _break_bank(bpm, hits, track_slots, bars=bars, micro=micro,
            micro_timing=micro_timing,
        )
        return plan.slots, bank

    return _write_set(card_folder, set_name, project_name, bpm, os_version, prepare)
