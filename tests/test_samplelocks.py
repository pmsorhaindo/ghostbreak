"""Flex sample locks in synthetic banks and temporary sets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ghostbreak.generator import generate_bank
from ghostbreak.generator.variants import Variants, _slot_plan, plan_variants
from ghostbreak.project.bank import (
    new_bank,
    seal_bank,
    set_amp_volume_plock,
    set_sample_trig,
)
from ghostbreak.project.bankwrite import write_bank
from ghostbreak.project.breakbeat import Hit
from ghostbreak.project.card import WrittenSet
from ghostbreak.project.lockbank import write_lock_bank
from ghostbreak.project.preflight import Expectations, Report, check_set, snapshot
from ghostbreak.project.samplelocks import (
    clear_sample_lock,
    get_sample_lock,
    set_sample_lock,
)
from ghostbreak.samples.selection import select_samples

from audio_factory import sha256, write_pcm_wav


@pytest.mark.parametrize("slot", [1, 2, 128])
def test_only_byte_31_changes(slot: int) -> None:
    bank = new_bank(sealed=False)
    set_sample_trig(bank, 15, 7, 64)
    set_amp_volume_plock(bank, 15, 7, 64, 42)
    seal_bank(bank)
    before = bank.copy()
    assert get_sample_lock(bank, 15, 7, 64) is None

    set_sample_lock(bank, 15, 7, 64, slot)
    assert get_sample_lock(bank, 15, 7, 64) == slot
    expected = before.copy()
    record = 22 + 15 * 36_588 + 8 + 7 * 2_338 + 98 + 63 * 32
    expected[record + 31] = slot - 1
    assert bank == expected  # Includes masks, byte 30, VOL and stored checksum.

    clear_sample_lock(bank, 15, 7, 64)
    assert bank[record + 31] == 0xFF
    assert bank == before


def test_requires_sample_trig_and_valid_slot() -> None:
    bank = new_bank()
    set_sample_trig(bank, 0, 0, 1)
    before = bank.copy()
    with pytest.raises(ValueError, match="sample trig"):
        get_sample_lock(bank, 0, 0, 2)
    with pytest.raises(ValueError, match="sample trig"):
        set_sample_lock(bank, 0, 0, 2, 2)
    with pytest.raises(ValueError, match="sample trig"):
        clear_sample_lock(bank, 0, 0, 2)
    for slot in (0, 129):
        with pytest.raises(ValueError, match="1 to 128"):
            set_sample_lock(bank, 0, 0, 1, slot)
    with pytest.raises(TypeError, match="integer"):
        set_sample_lock(bank, 0, 0, 1, True)
    assert bank == before


def _rows(choices: int) -> list[dict[str, str]]:
    return [
        {"class": label, "path": f"{label}/{i}/hit.wav"}
        for label in ("kick", "snare", "hat", "perc")
        for i in range(choices)
    ]


def test_ghost_snares_and_alternate_hats_without_percussion() -> None:
    patterns = generate_bank(38)
    rows = _rows(4)[:12]
    plan = plan_variants(patterns, rows, seed=38)
    assert plan == plan_variants(patterns, reversed(rows), seed=38)
    assert plan != plan_variants(patterns, rows, seed=39)
    assert plan.defaults == (1, 2, 3)
    assert len(set(plan.sources)) == len(plan.sources) == 5
    for pattern, assignments in zip(patterns, plan.patterns, strict=True):
        assert [h for h, _ in assignments] == [h for h in pattern.hits if h.track < 3]
        hats = [h for h in pattern.hits if h.track == 2]
        ghosts = [h for h in pattern.hits if h.track == 1 and h.velocity <= 54]
        assert {h for h, s in assignments if s != plan.defaults[h.track]} == set(
            ghosts + hats[1::2]
        )
        for hit, slot in assignments:
            assert plan.sources[slot - 1].parts[0] == ("kick", "snare", "hat")[hit.track]


def test_per_pattern_kits_match_selection_and_reuse_slots() -> None:
    patterns = generate_bank(103)
    rows = _rows(4)
    kits = select_samples(patterns, rows, seed=103)
    assert len(kits[0]) == 3 and len(kits[1]) == 4
    options = Variants(ghost_snares=False, alternate_hats=False, per_pattern=True)
    plan = plan_variants(patterns, rows, seed=103, variants=options)
    assert plan.sources[:4] == (*kits[0], kits[1][3])
    assert len(plan.sources) == len(set(plan.sources)) == 16
    for assignments, kit in zip(plan.patterns, kits, strict=True):
        for hit, slot in assignments:
            assert plan.sources[slot - 1] == kit[hit.track]


def test_slot_budget_counts_distinct_defaults_and_hits() -> None:
    paths = tuple(Path(f"hit{i}.wav") for i in range(129))
    first = {Hit(1, i + 1, 48): path for i, path in enumerate(paths[:64])}
    second = {Hit(2, i + 1, 72): path for i, path in enumerate(paths[64:128])}
    assert _slot_plan(paths[:3], [first, second]).sources == paths[:128]
    second[Hit(0, 1, 100)] = paths[128]
    with pytest.raises(ValueError, match="128 Flex slot limit"):
        _slot_plan(paths[:3], [first, second])


def _library(root: Path, rows: list[dict[str, str]]) -> None:
    for i, row in enumerate(rows):
        path = root / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        rate = 48000 if row["class"] == "hat" else 44100
        write_pcm_wav(path, np.arange(480 + i, dtype=np.int16), rate)


def _tree(root: Path) -> dict[Path, str]:
    return {p.relative_to(root): sha256(p) for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "count,choices,variants",
    [
        (1, 3, Variants()),
        (16, 3, Variants(ghost_snares=False, alternate_hats=False)),
        (5, 1, Variants(per_pattern=True)),
    ],
)
def test_no_variants_matches_write_bank(tmp_path, count, choices, variants, recwarn) -> None:
    rows = _rows(choices)
    root = tmp_path / "pool"
    _library(root, rows)
    old = write_bank(tmp_path, "OLD", "BANK", rows, root, seed=103, count=count)
    new = write_lock_bank(
        tmp_path, "NEW", "BANK", rows, root, seed=103, count=count, variants=variants
    )
    assert not recwarn.list
    assert _tree(new.set_dir) == _tree(old.set_dir)


def test_refuse_source_pool_and_escaping_variant(tmp_path: Path) -> None:
    rows = _rows(2)
    root = tmp_path / "pool"
    _library(root, rows)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="outside the source pool"):
        write_lock_bank(root, "SET", "BANK", rows, root, seed=39)
    assert not (root / "SET").exists()

    plan = plan_variants(generate_bank(39), rows, seed=39)
    extra = root / plan.sources[-1]
    target = tmp_path / "outside.wav"
    target.write_bytes(extra.read_bytes())
    link = extra.parent / "link.wav"
    link.symlink_to(target)
    for row in rows:
        if root / row["path"] == extra:
            row["path"] = link.relative_to(root).as_posix()
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="outside the source pool"):
        write_lock_bank(tmp_path, "SET", "BANK", rows, root, seed=39)
    assert not (tmp_path / "SET").exists()


def _locked(tmp_path: Path, variants: Variants) -> WrittenSet:
    card = tmp_path / "card"
    card.mkdir()
    rows = _rows(3)
    root = tmp_path / "pool"
    _library(root, rows)
    before = _tree(root)
    snapshot(card, card / "before.json")
    with pytest.warns(UserWarning, match="hardware pending.*amp VOL"):
        result = write_lock_bank(
            card, "SET", "BANK", reversed(rows), root, seed=103, variants=variants
        )
    snapshot(card, card / "after.json")
    assert _tree(root) == before
    return result


def _check(written: WrittenSet) -> Report:
    return check_set(
        written.set_dir,
        parent_listing_before=written.card / "before.json",
        parent_listing_after=written.card / "after.json",
        expect=Expectations(patterns=16),
    )


@pytest.mark.parametrize("variants,slots", [(Variants(), 6), (Variants(per_pattern=True), 12)])
def test_locked_set_round_trip(tmp_path, variants, slots) -> None:
    locked = _locked(tmp_path, variants)
    report = _check(locked)
    assert report.passed, report
    plan = plan_variants(generate_bank(103), _rows(3), seed=103, variants=variants)
    assert len(locked.samples) == len(plan.sources) == len(report.slots) == slots
    root = locked.card.parent / "pool"
    for slot, sample in enumerate(locked.samples, 1):
        assert sample.source_sha256 == sha256(root / plan.sources[slot - 1])
        assert report.slots[slot] == sample.project_path
    data = (locked.project_dir / "bank01.work").read_bytes()
    for part in range(8):
        base = 585_430 + part * 6_331
        for track, slot in enumerate(plan.defaults):
            assert data[base + 43 + track] == 1
            assert data[base + 0x2D4 + 5 * track] == slot - 1
    locked_tracks = set()
    for index, pattern in enumerate(plan.patterns):
        for hit, slot in pattern:
            audio = 22 + index * 36_588 + 8 + hit.track * 2_338
            record = audio + 98 + (hit.step - 1) * 32
            expected = bytearray(b"\xff" * 32)
            expected[15] = (hit.velocity * 64 + 63) // 127
            if slot != plan.defaults[hit.track]:
                expected[31] = slot - 1
                locked_tracks.add(hit.track)
            assert data[record : record + 32] == expected
    assert locked_tracks == ({0, 1, 2, 3} if variants.per_pattern else {1, 2})


@pytest.mark.parametrize(
    "offset,value,reason",
    [
        (98 + 32 + 31, 1, "step 2 p-lock without a sample trig"),
        (98 + 30, 0, "unexpected additional p-lock"),
        (98 + 14, 32, "unexpected additional p-lock"),
        (25, 1, "unexpected trigless or lock mask"),
        (98 + 15, 255, "missing amp VOL lock"),
        (98 + 31, 128, "outside Flex slots"),
        (98 + 31, 127, "unassigned Flex slot 128"),
    ],
)
def test_preflight_rejects_bad_locks(tmp_path, offset, value, reason) -> None:
    locked = _locked(tmp_path, Variants(per_pattern=True))
    path = locked.project_dir / "bank01.work"
    data = bytearray(path.read_bytes())
    # A02 T1 has a sample lock and VOL on step 1, and no trig on step 2.
    audio = 22 + 36_588 + 8
    assert data[audio + 98 + 31] != 255
    data[audio + offset] = value
    seal_bank(data)
    path.write_bytes(data)
    report = _check(locked)
    assert not report.passed
    assert len(report.project) == 1 and reason in report.project[0]
