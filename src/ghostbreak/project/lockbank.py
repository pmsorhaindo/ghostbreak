"""Opt-in bank writer for per-hit Flex samples. See docs/sample-locks.md."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ghostbreak.generator import generate_bank
from ghostbreak.generator.variants import Variants, plan_variants
from ghostbreak.project.bank import seal_bank
from ghostbreak.project.bankwrite import MODWERK_OS_VERSION, write_bank
from ghostbreak.project.card import WrittenSet, _break_bank, _write_set
from ghostbreak.project.plocks import LockWrite, apply_locks
from ghostbreak.samples import ImportedSample
from ghostbreak.samples.selection import _import_sources


def write_lock_bank(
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
    variants: Variants = Variants(),
) -> WrittenSet:
    """Write 2–16 breaks with Flex sample locks alongside amp VOL (hardware pending).

    Warn about the unverified combination only when a hit needs a sample lock.
    As in write_bank, count=1 always writes the unchanged milestone kit and rhythm.
    """

    if count == 1:
        return write_bank(
            card_folder, set_name, project_name, rows, source_pool,
            seed=seed, count=count, styles=styles, bpm=bpm, os_version=os_version,
        )
    breaks = generate_bank(seed, count=count, styles=styles)
    plan = plan_variants(breaks, rows, seed=seed, variants=variants)
    locks = [
        (index, hit, slot)
        for index, pattern in enumerate(plan.patterns)
        for hit, slot in pattern
        if slot != plan.defaults[hit.track]
    ]
    if locks:
        warnings.warn(
            "hardware pending: Flex sample locks combined with amp VOL are "
            "unverified on MKII OS 1.40C",
            stacklevel=2,
        )
    if os_version is None:
        os_version = MODWERK_OS_VERSION

    def prepare(audio_dir: Path) -> tuple[tuple[ImportedSample, ...], bytes]:
        copies = _import_sources(plan.sources, source_pool, audio_dir)
        defaults = dict(enumerate(plan.defaults))
        bank = bytearray(_break_bank(bpm, (pattern.hits for pattern in breaks), defaults))
        by_pattern: dict[int, list[LockWrite]] = {}
        for index, hit, slot in locks:
            by_pattern.setdefault(index, []).append(
                LockWrite(hit.track, hit.step, sample_lock=slot)
            )
        for index, pattern_locks in by_pattern.items():
            apply_locks(bank, index, pattern_locks, include_velocity=False)
        seal_bank(bank)
        return copies, bytes(bank)

    return _write_set(card_folder, set_name, project_name, bpm, os_version, prepare)
