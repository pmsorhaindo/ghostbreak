"""Write the same breaks into several banks, one kit per bank (#82).

Bank *b* holds kit *b* as Flex defaults in all working and saved Parts.
Pattern data (trigs, amp VOL, micro-timing) is copied verbatim. Lock-free
by default; opt-in variant roles reuse :mod:`ghostbreak.project.samplelocks`
with a disjoint slot range per bank. See ``docs/kit-banks-run-sheet.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ghostbreak.generator import Break, GrooveTemplate, generate_phrase_bank
from ghostbreak.generator.groove import _validate_groove
from ghostbreak.kits.adapter import kit_to_variant_inputs
from ghostbreak.kits.manifest import Kit
from ghostbreak.project.bank import seal_bank
from ghostbreak.project.bankwrite import (
    MODWERK_OS_VERSION,
    _check_groove,
    _groove_breaks,
    _timing_seed,
)
from ghostbreak.project.breakbeat import Hit, four_bar_break
from ghostbreak.project.card import WrittenSet, _break_bank, _write_set
from ghostbreak.project.groove_args import add_groove_arguments, groove_options
from ghostbreak.project.plocks import LockWrite, apply_locks
from ghostbreak.project.project_text import DEFAULT_OS_VERSION
from ghostbreak.samples import ImportedSample
from ghostbreak.samples.audio import probe
from ghostbreak.samples.index import DEFAULT_INDEX
from ghostbreak.samples.process import short_names as allocate_short_names
from ghostbreak.samples.recipe import Recipe
from ghostbreak.samples.resample import TARGET_RATE
from ghostbreak.samples.selection import (
    _import_sources,
    _representative,
    select_samples,
)

if TYPE_CHECKING:
    from ghostbreak.patterns.ratings import PatternPreferences

MAX_KITS = 16
LAYOUT_ONE_SLOT_PER_HIT = "one-slot-per-hit"
LAYOUT_CHAIN = "chain"
LAYOUTS = (LAYOUT_ONE_SLOT_PER_HIT, LAYOUT_CHAIN)
MAX_FLEX_SLOTS = 128
POOL_FOLDER_LIMIT = 1024
DEFAULT_FLEX_RAM_MB = 64.0
FLEX_RAM_MARGIN = 0.10
HARDWARE_PENDING_LOCKS = (
    "hardware pending: Flex sample locks combined with amp VOL are "
    "unverified on MKII OS 1.40C"
)


@dataclass(frozen=True)
class FlexRamEstimate:
    """Estimated Flex RAM for both in-RAM bit depths (LOAD_24BIT_FLEX unknown)."""

    bytes_16bit: int
    bytes_24bit: int
    budget_bytes: int
    margin: float

    @property
    def exceeds_budget(self) -> bool:
        usable = int(self.budget_bytes * (1.0 - self.margin))
        return self.bytes_16bit > usable or self.bytes_24bit > usable


@dataclass(frozen=True)
class KitBankPlan:
    """One bank's Part defaults, optional variant sources and slot range."""

    defaults: tuple[Path, ...]
    variant_sources: Mapping[str, Path]
    slot_start: int
    slot_end: int

    @property
    def sources(self) -> tuple[Path, ...]:
        """Distinct pool-relative paths in Part-default then variant order."""

        seen: list[Path] = []
        for path in self.defaults:
            if path not in seen:
                seen.append(path)
        for role in sorted(self.variant_sources):
            path = self.variant_sources[role]
            if path not in seen:
                seen.append(path)
        return tuple(seen)


def estimate_flex_ram(
    slots: Sequence[tuple[int, int]],
    *,
    budget_mb: float = DEFAULT_FLEX_RAM_MB,
    margin: float = FLEX_RAM_MARGIN,
) -> FlexRamEstimate:
    """Estimate Flex RAM for ``(frames, channels)`` slots at 16-bit and 24-bit."""

    if isinstance(budget_mb, bool) or not isinstance(budget_mb, (int, float)):
        raise ValueError("flex RAM budget must be a positive number of megabytes")
    try:
        budget_float = float(budget_mb)
    except OverflowError:
        raise ValueError("flex RAM budget is out of range") from None
    if not math.isfinite(budget_float) or budget_float <= 0:
        raise ValueError("flex RAM budget must be a positive number of megabytes")
    budget_scaled = budget_float * 1024 * 1024
    if not math.isfinite(budget_scaled):
        raise ValueError("flex RAM budget is out of range")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        raise ValueError("flex RAM margin must be in [0, 1)")
    try:
        margin_float = float(margin)
    except OverflowError:
        raise ValueError("flex RAM margin must be in [0, 1)") from None
    if not math.isfinite(margin_float) or not 0 <= margin_float < 1:
        raise ValueError("flex RAM margin must be in [0, 1)")
    total_16 = 0
    total_24 = 0
    for frames, channels in slots:
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
            raise ValueError("frames must be a positive integer")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels not in (1, 2):
            raise ValueError("channels must be 1 or 2")
        total_16 += frames * channels * 2
        total_24 += frames * channels * 3
    return FlexRamEstimate(
        bytes_16bit=total_16,
        bytes_24bit=total_24,
        budget_bytes=int(budget_scaled),
        margin=margin_float,
    )


def check_pre_import_budgets(
    slot_count: int,
    frame_channels: Sequence[tuple[int, int]],
    *,
    budget_mb: float = DEFAULT_FLEX_RAM_MB,
    margin: float = FLEX_RAM_MARGIN,
) -> FlexRamEstimate:
    """Raise ``ValueError`` before import when slots or Flex RAM exceed limits."""

    if isinstance(slot_count, bool) or not isinstance(slot_count, int) or slot_count < 0:
        raise ValueError("slot count must be a non-negative integer")
    if slot_count > MAX_FLEX_SLOTS:
        raise ValueError(
            f"project exceeds the {MAX_FLEX_SLOTS} Flex slot limit "
            f"({slot_count} distinct slots)"
        )
    estimate = estimate_flex_ram(frame_channels, budget_mb=budget_mb, margin=margin)
    if estimate.exceeds_budget:
        usable = int(estimate.budget_bytes * (1.0 - estimate.margin))
        raise ValueError(
            f"estimated Flex RAM exceeds the {budget_mb:g} MB budget "
            f"with {margin:.0%} margin "
            f"(16-bit {estimate.bytes_16bit} bytes, 24-bit {estimate.bytes_24bit} bytes, "
            f"usable {usable} bytes)"
        )
    return estimate


def plan_kit_banks(
    breaks: Sequence[Break],
    rows: Iterable[Mapping[str, object]] | None = None,
    *,
    seed: int,
    kits: int = 1,
    kit_manifests: Sequence[Kit] | None = None,
    variants: bool = False,
) -> tuple[KitBankPlan, ...]:
    """Plan per-bank defaults and disjoint slot ranges without reading audio."""

    if isinstance(kits, bool) or not isinstance(kits, int) or not 1 <= kits <= MAX_KITS:
        raise ValueError(f"kits must be an integer from 1 to {MAX_KITS}")
    if not 1 <= len(breaks) <= 16:
        raise ValueError("a bank needs 1 to 16 breaks")
    if kit_manifests is not None:
        if len(kit_manifests) != kits:
            raise ValueError(f"expected {kits} kit manifests, got {len(kit_manifests)}")
        role_sets = {frozenset(kit.core) for kit in kit_manifests}
        if len(role_sets) != 1:
            raise ValueError("kit manifests must share the same core roles")
        planned = [_plan_from_manifest(kit, variants=variants) for kit in kit_manifests]
    else:
        if rows is None:
            raise ValueError("rows or kit_manifests are required")
        planned = _plan_from_rows(breaks, rows, seed=seed, kits=kits, variants=variants)
    return _assign_ranges(planned)


def write_kit_banks(
    card_folder: str | Path,
    set_name: str,
    project_name: str,
    rows: Iterable[Mapping[str, object]] | None,
    source_pool: str | Path,
    *,
    seed: int,
    kits: int = 1,
    count: int = 16,
    styles: Sequence[str] | None = None,
    bpm: int = 165,
    os_version: str | None = None,
    bars: int = 4,
    groove: float = 0.0,
    groove_seed: int | None = None,
    groove_template: GrooveTemplate | None = None,
    micro_timing: bool = False,
    kit_manifests: Sequence[Kit] | None = None,
    variants: bool = False,
    flex_ram_budget_mb: float = DEFAULT_FLEX_RAM_MB,
    layout: str = LAYOUT_ONE_SLOT_PER_HIT,
    prefer: PatternPreferences | None = None,
) -> WrittenSet:
    """Write the same generated breaks into banks 1..N, one kit per bank.

    With no preferences, ``kits=1`` without variant locks matches :func:`write_bank`.
    A nonzero pattern model ranks candidates even for a single four-bar slot.
    Part saved/edited flag bytes ``0x9B4AE``–``0x9B4B2`` stay as the fresh
    writer leaves them today.

    ``layout`` must be ``"one-slot-per-hit"``. ``"chain"`` can be planned with
    :func:`ghostbreak.project.kitlayout.plan_layout` but not written: the slice
    marker encoding is unverified on hardware (#106, #110).
    """

    if layout == LAYOUT_CHAIN:
        raise ValueError(
            "layout='chain' is plan-only (ghostbreak.project.kitlayout.plan_layout); "
            "the slice marker encoding is unverified on hardware"
        )
    if layout != LAYOUT_ONE_SLOT_PER_HIT:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    if isinstance(kits, bool) or not isinstance(kits, int) or not 1 <= kits <= MAX_KITS:
        raise ValueError(f"kits must be an integer from 1 to {MAX_KITS}")

    timing_seed = _timing_seed(seed, groove_seed, bars, groove, micro_timing, groove_template)
    if prefer is not None and not any(prefer.weights.values()):
        prefer = None
    patterns, hits, micro = _patterns(
        seed, count, styles, bars, groove, timing_seed, groove_template, prefer
    )

    plan = plan_kit_banks(
        patterns,
        rows,
        seed=seed,
        kits=kits,
        kit_manifests=kit_manifests,
        variants=variants,
    )
    # Each bank imports its own copies into AUDIO/kitNN/, so slot/RAM budgets
    # count per-bank paths even when two kits share a relative source path.
    import_paths = tuple(path for bank in plan for path in bank.sources)
    _check_budgets_for_pool(import_paths, source_pool, budget_mb=flex_ram_budget_mb)

    if os_version is None:
        milestone = count == 1 and bars == 4 and kits == 1 and not variants and prefer is None
        os_version = DEFAULT_OS_VERSION if milestone else MODWERK_OS_VERSION

    if variants and _count_variant_locks(patterns, plan):
        warnings.warn(HARDWARE_PENDING_LOCKS, stacklevel=2)

    def prepare(audio_dir: Path) -> tuple[tuple[ImportedSample, ...], Sequence[bytes]]:
        if kits == 1 and not variants and kit_manifests is None:
            # Preserve write_bank's flat AUDIO layout without regenerating the bank.
            copies = _import_sources(import_paths, source_pool, audio_dir)
            slot_of = {(0, path): slot for slot, path in enumerate(import_paths, 1)}
        else:
            copies, slot_of = _import_sharded(plan, source_pool, audio_dir, short_names=True)
        banks: list[bytes] = []
        for bank_index, kit in enumerate(plan):
            track_slots = {
                track: slot_of[(bank_index, path)]
                for track, path in enumerate(kit.defaults)
            }
            payload = _break_bank(
                bpm,
                hits,
                track_slots,
                bars=bars,
                micro=micro,
                micro_timing=micro_timing,
            )
            if variants and kit.variant_sources:
                bank = bytearray(payload)
                _apply_variant_locks(
                    bank, patterns, kit, slot_of, bank_index, track_slots
                )
                seal_bank(bank)
                payload = bytes(bank)
            banks.append(payload)
        return copies, banks

    return _write_set(card_folder, set_name, project_name, bpm, os_version, prepare)


def _patterns(
    seed: int,
    count: int,
    styles: Sequence[str] | None,
    bars: int,
    groove: float,
    timing_seed: int,
    template: GrooveTemplate | None,
    prefer: PatternPreferences | None = None,
) -> tuple[
    list[Break], list[tuple[Hit, ...]], list[dict[tuple[int, int], int]] | None
]:
    """Return the generated breaks, the hits to write and their tick offsets."""

    from dataclasses import replace

    _check_groove(bars, groove)
    _validate_groove(timing_seed, groove)
    if prefer is None:
        patterns = generate_phrase_bank(seed, count=count, styles=styles, bars=bars)
    else:
        from ghostbreak.patterns.selection import preferred_bank

        patterns = preferred_bank(
            prefer, seed, count, styles, bars=bars, groove=groove,
            timing_seed=timing_seed, template=template,
        )
    milestone = count == 1 and bars == 4 and prefer is None
    micro = None
    if milestone:
        patterns[0] = replace(patterns[0], hits=four_bar_break())
    hits = [p.hits for p in patterns]
    if bars == 4 and not milestone:
        hits, micro = _groove_breaks(
            patterns, range(count), seed=timing_seed, intensity=groove, template=template
        )
    return patterns, hits, micro


def _plan_from_manifest(kit: Kit, *, variants: bool) -> tuple[tuple[Path, ...], dict[str, Path]]:
    # Consume kit_to_variant_inputs defaults / variant_sources directly so
    # plan_variants cannot re-shuffle rows by seed (PR #92 review note).
    inputs = kit_to_variant_inputs(kit)
    defaults = inputs.defaults
    if not defaults:
        raise ValueError("kit has no core Part defaults")
    variant_sources = dict(inputs.variant_sources) if variants else {}
    return defaults, variant_sources


def _plan_from_rows(
    breaks: Sequence[Break],
    rows: Iterable[Mapping[str, object]],
    *,
    seed: int,
    kits: int,
    variants: bool,
) -> list[tuple[tuple[Path, ...], dict[str, Path]]]:
    row_list = list(rows)
    # ``select_samples`` caps at 16 representatives. Ask for one selection per
    # kit, but at least two when variants are on so kits=1 still gets a distinct
    # alt. Stay within 16 for kits=1..16 (never kits*2).
    need = max(kits, 2 if variants else 1)
    reps = [_representative(breaks)] * need
    selections = select_samples(reps, row_list, seed=seed)
    planned: list[tuple[tuple[Path, ...], dict[str, Path]]] = []
    for index in range(kits):
        defaults = selections[index]
        variant_sources: dict[str, Path] = {}
        if variants:
            alt = selections[(index + 1) % len(selections)]
            if len(alt) > 1 and alt[1] != defaults[1]:
                variant_sources["ghost_snare"] = alt[1]
            if len(alt) > 2 and alt[2] != defaults[2]:
                variant_sources["alt_hat"] = alt[2]
            if len(alt) > 3 and len(defaults) > 3 and alt[3] != defaults[3]:
                variant_sources["second_perc"] = alt[3]
        planned.append((defaults, variant_sources))
    return planned


def _assign_ranges(
    planned: Sequence[tuple[tuple[Path, ...], dict[str, Path]]]
) -> tuple[KitBankPlan, ...]:
    banks: list[KitBankPlan] = []
    next_slot = 1
    for defaults, variant_sources in planned:
        sources = _ordered_unique((*defaults, *variant_sources.values()))
        count = len(sources)
        if next_slot + count - 1 > MAX_FLEX_SLOTS:
            raise ValueError(
                f"project exceeds the {MAX_FLEX_SLOTS} Flex slot limit "
                f"({next_slot + count - 1} distinct slots)"
            )
        banks.append(
            KitBankPlan(
                defaults=defaults,
                variant_sources=dict(variant_sources),
                slot_start=next_slot,
                slot_end=next_slot + count - 1,
            )
        )
        next_slot += count
    return tuple(banks)


def _ordered_unique(paths: Iterable[Path]) -> tuple[Path, ...]:
    seen: list[Path] = []
    for path in paths:
        if path not in seen:
            seen.append(path)
    return tuple(seen)


def _check_budgets_for_pool(
    relative_paths: Sequence[Path],
    source_pool: str | Path,
    *,
    budget_mb: float,
    recipe: Recipe | None = None,
) -> FlexRamEstimate:
    root = Path(source_pool).resolve()
    # Reuse #74 pool-boundary checks: refuse escapes before probing.
    absolute = [root / path for path in relative_paths]
    if any(not source.resolve().is_relative_to(root) for source in absolute):
        raise ValueError("indexed source resolves outside the source pool")
    if any(not source.is_file() for source in absolute):
        missing = next(source for source in absolute if not source.is_file())
        raise ValueError(f"sample does not exist: {missing}")
    frame_channels = [_estimate_imported_size(source, recipe) for source in absolute]
    return check_pre_import_budgets(
        len(relative_paths), frame_channels, budget_mb=budget_mb
    )


def _estimate_imported_size(
    source: Path, recipe: Recipe | None = None
) -> tuple[int, int]:
    """Predict post-import frames/channels for Flex RAM (44.1 kHz PCM).

    With a ``recipe`` the frames are those it leaves, or at most that many when
    a trim or mono fold makes the size depend on the audio, so the estimate
    never undercounts. ``None`` predicts the plain import, as before.
    """

    info = probe(source)
    if info.frames < 1:
        raise ValueError(f"{source.name} has no audio frames")
    if info.channels not in (1, 2):
        raise ValueError(f"{source.name}: expected mono or stereo")
    if info.sample_rate == TARGET_RATE:
        frames = info.frames
    else:
        frames = max(1, int(round(info.frames * TARGET_RATE / info.sample_rate)))
    if recipe is not None:
        frames = recipe.output_shape(frames, info.channels).frames
    return frames, info.channels


def _import_sharded(
    plan: Sequence[KitBankPlan],
    source_pool: str | Path,
    audio_dir: str | Path,
    *,
    short_names: bool,
    recipe: Recipe | None = None,
) -> tuple[tuple[ImportedSample, ...], dict[tuple[int, Path], int]]:
    """Import each kit into ``AUDIO/kitNN/``, sharding folders at 1,024 entries.

    ``recipe`` processes every file in the batch; ``None`` is the plain import.
    """

    root = Path(source_pool).resolve()
    audio = Path(audio_dir)
    if audio.resolve().is_relative_to(root):
        raise ValueError("AUDIO must be outside the source pool")

    # Flatten sources in slot order with per-bank identity so two kits can
    # share a relative path while still occupying disjoint Flex slots.
    flat: list[tuple[int, Path]] = []
    for bank_index, kit in enumerate(plan):
        for path in kit.sources:
            flat.append((bank_index, path))
    if len(flat) > MAX_FLEX_SLOTS:
        raise ValueError(
            f"project exceeds the {MAX_FLEX_SLOTS} Flex slot limit "
            f"({len(flat)} distinct slots)"
        )

    stems: tuple[str, ...] | None = None
    if short_names:
        stems = allocate_short_names([path.name for _, path in flat])

    copies: list[ImportedSample] = []
    slot_of: dict[tuple[int, Path], int] = {}
    # Group by bank for folder layout.
    by_bank: dict[int, list[tuple[Path, str | None]]] = {}
    for index, (bank_index, path) in enumerate(flat):
        stem = stems[index] if stems is not None else None
        by_bank.setdefault(bank_index, []).append((path, stem))

    for bank_index in sorted(by_bank):
        entries = by_bank[bank_index]
        folders = _shard_folders(audio / f"kit{bank_index + 1:02d}", len(entries))
        offset = 0
        for folder, capacity in folders:
            batch = entries[offset : offset + capacity]
            offset += capacity
            imported = _import_named_batch(
                [path for path, _ in batch],
                [stem for _, stem in batch],
                root,
                folder,
                recipe,
            )
            for path, sample in zip((p for p, _ in batch), imported, strict=True):
                slot = len(copies) + 1
                copies.append(sample)
                slot_of[(bank_index, path)] = slot
    return tuple(copies), slot_of


def _shard_folders(kit_dir: Path, count: int) -> list[tuple[Path, int]]:
    """Return ``(folder, capacity)`` shards so no folder exceeds 1,024 entries."""

    if count <= 0:
        return []
    if count <= POOL_FOLDER_LIMIT:
        return [(kit_dir, count)]
    shards: list[tuple[Path, int]] = []
    remaining = count
    index = 0
    while remaining > 0:
        take = min(POOL_FOLDER_LIMIT, remaining)
        shards.append((kit_dir / f"s{index:02d}", take))
        remaining -= take
        index += 1
    return shards


def _import_named_batch(
    relative_paths: Sequence[Path],
    stems: Sequence[str | None],
    source_root: Path,
    dest_dir: Path,
    recipe: Recipe | None = None,
) -> tuple[ImportedSample, ...]:
    """Import sources into ``dest_dir``, optionally forcing short pool names.

    Short stems are final, so a recipe imported under them gets the
    ``short_names`` op and adds no name tag (the display key has no room).
    """

    sources = [source_root / path for path in relative_paths]
    if any(not source.resolve().is_relative_to(source_root) for source in sources):
        raise ValueError("indexed source resolves outside the source pool")
    if all(stem is None for stem in stems):
        return _import_sources(relative_paths, source_root, dest_dir, recipe)

    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        staged: list[Path] = []
        for source, stem in zip(sources, stems, strict=True):
            if stem is None:
                raise ValueError("short name stems must cover the whole batch")
            link = Path(tmp) / f"{stem}{source.suffix}"
            try:
                os.link(source.resolve(), link)
            except OSError:
                link.write_bytes(source.read_bytes())
            staged.append(link)
        # Import by absolute staged paths: build a tiny fake pool whose
        # relative names are the short stems, still outside AUDIO.
        staged_root = Path(tmp)
        relative = [path.relative_to(staged_root) for path in staged]
        staged_recipe = None if recipe is None else recipe.with_short_names()
        return _import_sources(relative, staged_root, dest_dir, staged_recipe)


def _variant_path_for_hit(
    hit,
    *,
    hats: int,
    percs: int,
    defaults: Sequence[Path],
    variant_sources: Mapping[str, Path],
) -> Path:
    """Return the pool path this hit should play, including opt-in variants."""

    track = hit.track
    path = defaults[track]
    ghost = (
        track == 1 and hit.velocity <= 54 and "ghost_snare" in variant_sources
    )
    alternate = (
        track == 2
        and hats % 2 == 0
        and ("alt_hat" in variant_sources or "open_hat" in variant_sources)
    )
    second_perc = (
        track == 3 and percs % 2 == 0 and "second_perc" in variant_sources
    )
    if ghost:
        return variant_sources["ghost_snare"]
    if alternate:
        return variant_sources.get("alt_hat") or variant_sources["open_hat"]
    if second_perc:
        return variant_sources["second_perc"]
    return path


def _count_variant_locks(
    patterns: Sequence[Break], plan: Sequence[KitBankPlan]
) -> int:
    """Count hits that would receive a sample lock under the variant rules."""

    total = 0
    for kit in plan:
        if not kit.variant_sources:
            continue
        for pattern in patterns:
            hats = 0
            percs = 0
            for hit in pattern.hits:
                if hit.track >= len(kit.defaults):
                    continue
                if hit.track == 2:
                    hats += 1
                if hit.track == 3:
                    percs += 1
                path = _variant_path_for_hit(
                    hit,
                    hats=hats,
                    percs=percs,
                    defaults=kit.defaults,
                    variant_sources=kit.variant_sources,
                )
                if path != kit.defaults[hit.track]:
                    total += 1
    return total


def _apply_variant_locks(
    bank: bytearray,
    patterns: Sequence[Break],
    kit: KitBankPlan,
    slot_of: Mapping[tuple[int, Path], int],
    bank_index: int,
    track_slots: Mapping[int, int],
) -> int:
    """Lock ghost snares, alternate hats and second perc into this bank's slots.

    Returns the number of sample-lock bytes written.
    """

    written = 0
    for pattern_index, pattern in enumerate(patterns):
        hats = 0
        percs = 0
        pattern_locks: list[LockWrite] = []
        for hit in pattern.hits:
            track = hit.track
            if track >= len(kit.defaults):
                continue
            if track == 2:
                hats += 1
            if track == 3:
                percs += 1
            path = _variant_path_for_hit(
                hit,
                hats=hats,
                percs=percs,
                defaults=kit.defaults,
                variant_sources=kit.variant_sources,
            )
            locked = slot_of[(bank_index, path)]
            if locked != track_slots[track]:
                pattern_locks.append(LockWrite(track, hit.step, sample_lock=locked))
        if pattern_locks:
            written += apply_locks(
                bank, pattern_index, pattern_locks, include_velocity=False
            ).written
    return written


def main(argv: list[str] | None = None) -> int:
    """CLI for the fresh multi-bank kit writer (``--kits N``)."""

    parser = argparse.ArgumentParser(
        prog="ghostbreak-banks",
        description=(
            "Write the same generated breaks into banks 1..N, one kit per bank. "
            "With --kits 1 the set matches write_bank byte for byte."
        ),
    )
    parser.add_argument("card", help="existing card folder; the set is created inside it")
    parser.add_argument("--set", dest="set_name", required=True, help="new set folder name")
    parser.add_argument("--project", required=True, help="new project folder name")
    parser.add_argument(
        "--pool",
        required=True,
        help="source one-shot pool described by the private index",
    )
    parser.add_argument(
        "--index",
        default=None,
        help="private index JSON (default: data/private index path)",
    )
    parser.add_argument("--seed", type=int, required=True, help="generator and selection seed")
    parser.add_argument(
        "--kits",
        type=int,
        default=1,
        help="number of banks/kits to write (1–16, default 1)",
    )
    parser.add_argument("--count", type=int, default=16, help="patterns per bank (1–16)")
    parser.add_argument("--bpm", type=int, default=165, help="project tempo")
    parser.add_argument("--bars", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument(
        "--prefer", nargs="?", const=True, type=Path, metavar="WEIGHTS",
        help="rank patterns using ghostbreak-learn --space pattern weights (default private fit)",
    )
    add_groove_arguments(parser)
    parser.add_argument(
        "--variants",
        action="store_true",
        help="opt-in ghost snare / alternate hat locks (hardware pending)",
    )
    parser.add_argument(
        "--flex-ram-mb",
        type=float,
        default=DEFAULT_FLEX_RAM_MB,
        help="Flex RAM budget in MB before the 10%% margin (default 64)",
    )
    parser.add_argument(
        "--os-version",
        default=None,
        help="OS_VERSION string (default depends on kits/count)",
    )
    args = parser.parse_args(argv)
    index_path = Path(args.index) if args.index else DEFAULT_INDEX
    try:
        rows = json.loads(index_path.read_text(encoding="utf-8"))
        prefer = None
        if args.prefer is not None:
            from ghostbreak.patterns.learn import PATTERN_WEIGHTS_FILE, load_pattern_fit

            path = PATTERN_WEIGHTS_FILE if args.prefer is True else args.prefer
            prefer = load_pattern_fit(path)
            if prefer is None:
                raise ValueError(f"no pattern weights at {path}, run ghostbreak-learn --space pattern")
        written = write_kit_banks(
            args.card,
            args.set_name,
            args.project,
            rows,
            args.pool,
            seed=args.seed,
            kits=args.kits,
            prefer=prefer,
            count=args.count,
            bpm=args.bpm,
            bars=args.bars,
            **groove_options(args),
            variants=args.variants,
            flex_ram_budget_mb=args.flex_ram_mb,
            os_version=args.os_version,
        )
    except (OSError, ValueError, RuntimeError, TypeError, json.JSONDecodeError) as exc:
        print(f"ghostbreak-banks: {exc}", file=sys.stderr)
        return 2
    checksum = written.bank_checksums[0]
    print(
        f"wrote {written.set_dir.name}/{written.project_dir.name} "
        f"with {args.kits} kit bank(s), bank01 checksum 0x{checksum:04X}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
