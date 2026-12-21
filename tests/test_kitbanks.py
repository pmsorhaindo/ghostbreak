"""Synthetic-only coverage for the multi-bank kit writer (#82)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.generator import generate_bank
from ghostbreak.project.bank import PART_BASE, PART_SIZE, new_bank, seal_bank
from ghostbreak.project.bankwrite import write_bank
from ghostbreak.project.checksum import stored_checksum
from ghostbreak.project.kitbanks import (
    check_pre_import_budgets,
    estimate_flex_ram,
    plan_kit_banks,
    write_kit_banks,
)
from ghostbreak.project.microtiming import get_micro_offset
from ghostbreak.project.preflight import Expectations, check_set
from ghostbreak.project.samplelocks import get_sample_lock, set_sample_lock
from ghostbreak.samples.process import display_key, short_names
from audio_factory import write_pcm_wav
from synth_fixtures import DEFAULT_FAMILY, synth_kit_dir


def _rows(choices: int = 4) -> list[dict[str, str]]:
    return [
        {"class": label, "path": f"{label}/{i}/hit.wav"}
        for label in ("kick", "snare", "hat", "perc")
        for i in range(choices)
    ]


def _library(root: Path, rows: list[dict[str, str]], *, frames: int = 441) -> None:
    for index, row in enumerate(rows):
        path = root / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        write_pcm_wav(
            path,
            np.arange(frames + index, dtype=np.int16),
            44100,
        )


def _tree(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _part_flex(data: bytes, track: int) -> int:
    slots = []
    for part in range(8):
        base = PART_BASE + part * PART_SIZE
        assert data[base + 0x2B + track] == 1
        slots.append(data[base + 0x2D3 + track * 5 + 1] + 1)
    assert len(set(slots)) == 1
    return slots[0]


def _diff_offsets(a: bytes, b: bytes) -> list[int]:
    return [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]


def _is_part_flex_byte(offset: int) -> bool:
    if offset < PART_BASE:
        return False
    part, pos = divmod(offset - PART_BASE, PART_SIZE)
    if part >= 8:
        return False
    # Machine type (Flex=1) stays the same across kits; only the Flex slot
    # field in the five-byte slot record differs between banks.
    for track in range(8):
        if pos == 0x2D3 + track * 5 + 1:
            return True
    return False


def _is_sample_lock_byte(offset: int) -> bool:
    if offset < 22 or offset >= PART_BASE:
        return False
    pattern, rest = divmod(offset - 22, 36_588)
    if pattern >= 16 or rest < 8:
        return False
    track_off = rest - 8
    if track_off >= 8 * 2_338:
        return False
    track, local = divmod(track_off, 2_338)
    if local < 98:
        return False
    lock_off = local - 98
    step, field = divmod(lock_off, 32)
    return step < 64 and field == 31


def test_kits_one_matches_write_bank_byte_identical(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    rows = _rows(2)
    _library(root, rows)
    seed = 103
    old = write_bank(tmp_path, "OLD", "BANK", rows, root, seed=seed, count=4)
    new = write_kit_banks(
        tmp_path, "NEW", "BANK", rows, root, seed=seed, count=4, kits=1
    )
    via_flag = write_bank(
        tmp_path, "FLAG", "BANK", rows, root, seed=seed, count=4, kits=1
    )
    assert _tree(new.set_dir) == _tree(old.set_dir)
    assert _tree(via_flag.set_dir) == _tree(old.set_dir)


def test_four_banks_four_patterns_parts_checksums_and_diff(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    rows = _rows(4)
    _library(root, rows)
    written = write_kit_banks(
        tmp_path, "SET", "BREAKS", rows, root, seed=39, count=4, kits=4
    )
    project = written.project_dir
    empty = bytes(new_bank(165))
    banks = []
    for number in range(1, 17):
        data = (project / f"bank{number:02d}.work").read_bytes()
        assert stored_checksum(data) == int.from_bytes(data[-2:], "big")
        assert written.bank_checksums[number - 1] == stored_checksum(data)
        if number <= 4:
            banks.append(data)
            for part in range(4):
                working = PART_BASE + part * PART_SIZE
                saved = working + 4 * PART_SIZE
                assert data[working : working + PART_SIZE] == data[saved : saved + PART_SIZE]
            # Fresh-writer Part flag bytes stay untouched.
            assert data[0x9B4AE:0x9B4B3] == empty[0x9B4AE:0x9B4B3]
        else:
            assert data == empty

    # Each bank gets a distinct kit in a disjoint slot range.
    ranges = []
    for data in banks:
        tracks = 4 if data[PART_BASE + 0x2B + 3] == 1 else 3
        slots = {_part_flex(data, track) for track in range(tracks)}
        ranges.append(slots)
    for left, right in zip(ranges, ranges[1:], strict=False):
        assert left.isdisjoint(right)

    first = banks[0]
    for other in banks[1:]:
        for offset in _diff_offsets(first, other):
            assert _is_part_flex_byte(offset) or offset >= len(other) - 2

    report = check_set(
        written.set_dir, expect=Expectations(patterns=4, banks=4)
    )
    assert not report.project and not report.listing, report.project or report.listing
    assert report.bank_ranges[1].isdisjoint(report.bank_ranges[2])

    markers = (project / "markers.work").read_bytes()
    for index, sample in enumerate(written.samples):
        with wave.open(str(sample.pool_path), "rb") as wav:
            frames = wav.getnframes()
        offset = 22 + index * 784 + 4
        assert int.from_bytes(markers[offset : offset + 4], "big") == frames
        assert sample.frames == frames


def test_variant_locks_remap_into_disjoint_ranges(tmp_path: Path, recwarn) -> None:
    root = tmp_path / "pool"
    rows = _rows(4)
    _library(root, rows)
    written = write_kit_banks(
        tmp_path,
        "LOCKS",
        "BREAKS",
        rows,
        root,
        seed=103,
        count=4,
        kits=2,
        variants=True,
    )
    assert any("hardware pending" in str(w.message) for w in recwarn.list)
    plan = plan_kit_banks(
        generate_bank(103, count=4), rows, seed=103, kits=2, variants=True
    )
    assert plan[0].slot_end < plan[1].slot_start
    banks = [
        (written.project_dir / f"bank{n:02d}.work").read_bytes() for n in (1, 2)
    ]
    for bank_index, data in enumerate(banks):
        kit = plan[bank_index]
        buf = bytearray(data)
        for pattern in range(4):
            for track in range(4):
                for step in range(1, 65):
                    try:
                        locked = get_sample_lock(buf, pattern, track, step)
                    except ValueError:
                        continue
                    if locked is None:
                        continue
                    assert kit.slot_start <= locked <= kit.slot_end
    report = check_set(
        written.set_dir, expect=Expectations(patterns=4, banks=2)
    )
    assert not report.project and not report.listing, report.project
    assert report.bank_ranges[1].isdisjoint(report.bank_ranges[2])


def test_slot_and_ram_budget_errors_before_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "pool"
    rows = _rows(4)
    _library(root, rows, frames=441)
    monkeypatch.setattr("ghostbreak.project.kitbanks.MAX_FLEX_SLOTS", 5)
    with pytest.raises(ValueError, match="5 Flex slot limit"):
        write_kit_banks(
            tmp_path, "MANY", "BREAKS", rows, root, seed=1, count=2, kits=4
        )
    assert not (tmp_path / "MANY").exists()
    monkeypatch.setattr("ghostbreak.project.kitbanks.MAX_FLEX_SLOTS", 128)

    long_rows = _rows(1)
    long_pool = tmp_path / "longpool"
    _library(long_pool, long_rows, frames=44_100 * 30)
    with pytest.raises(ValueError, match="Flex RAM"):
        write_kit_banks(
            tmp_path,
            "LOUD",
            "BREAKS",
            long_rows,
            long_pool,
            seed=1,
            count=2,
            kits=4,
            flex_ram_budget_mb=1.0,
        )
    assert not (tmp_path / "LOUD").exists()

    with pytest.raises(ValueError, match="128 Flex slot limit"):
        check_pre_import_budgets(129, [(100, 1)] * 129)
    estimate = estimate_flex_ram([(1000, 2)] * 10, budget_mb=64.0)
    assert estimate.bytes_16bit == 10 * 1000 * 2 * 2
    assert estimate.bytes_24bit == 10 * 1000 * 2 * 3
    assert not estimate.exceeds_budget


def test_short_name_collisions_deterministic() -> None:
    names = ["kick_pack_long_name_aa.wav", "kick_pack_long_name_aa.wav", "x.wav"]
    first = short_names(names)
    second = short_names(names)
    assert first == second
    keys = [display_key(name) for name in first]
    assert len(keys) == len(set(keys))


def test_audio_sharding_above_folder_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "ghostbreak.project.kitbanks.POOL_FOLDER_LIMIT", 3
    )
    root = tmp_path / "pool"
    # One kit with more sources than the lowered folder limit forces shards.
    rows = [
        {"class": label, "path": f"{label}/{i}.wav"}
        for label in ("kick", "snare", "hat", "perc")
        for i in range(2)
    ]
    _library(root, rows)
    written = write_kit_banks(
        tmp_path, "SHARD", "BREAKS", rows, root, seed=7, count=2, kits=2
    )
    for kit_dir in sorted(written.audio_dir.iterdir()):
        if not kit_dir.is_dir():
            continue
        entries = list(kit_dir.iterdir())
        files = [p for p in entries if p.is_file()]
        folders = [p for p in entries if p.is_dir()]
        assert len(files) + len(folders) <= 3
        for shard in folders:
            assert len(list(shard.iterdir())) <= 3


def test_microtiming_identical_across_banks(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    rows = _rows(3)
    _library(root, rows)
    written = write_kit_banks(
        tmp_path,
        "GROOVE",
        "BREAKS",
        rows,
        root,
        seed=39,
        count=4,
        kits=3,
        groove=0.5,
        micro_timing=True,
    )
    banks = [
        bytearray((written.project_dir / f"bank{n:02d}.work").read_bytes())
        for n in range(1, 4)
    ]
    first = banks[0]
    for other in banks[1:]:
        for pattern in range(4):
            for track in range(4):
                for step in range(1, 65):
                    assert get_micro_offset(first, pattern, track, step) == get_micro_offset(
                        other, pattern, track, step
                    )


def test_synth_kit_pool_smoke(tmp_path: Path) -> None:
    """#76 synthetic kit WAVs are enough to drive a small multi-bank write."""

    kit_json = synth_kit_dir(tmp_path / "synth", seed=0, family=DEFAULT_FAMILY)
    kit_dir = kit_json.parent
    mapping = {
        "kick": "kick.wav",
        "snare": "snare.wav",
        "hat": "closed_hat.wav",
        "perc": "rim.wav",
    }
    rows = [
        {"class": role, "path": filename}
        for role, filename in mapping.items()
    ]
    written = write_kit_banks(
        tmp_path, "SYN", "BREAKS", rows, kit_dir, seed=0, count=2, kits=1
    )
    assert len(written.samples) >= 3
    assert (written.project_dir / "bank01.work").is_file()


def test_preflight_rejects_cross_bank_lock(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    rows = _rows(4)
    _library(root, rows)
    with pytest.warns(UserWarning, match="hardware pending"):
        written = write_kit_banks(
            tmp_path,
            "CROSS",
            "BREAKS",
            rows,
            root,
            seed=103,
            count=4,
            kits=2,
            variants=True,
        )
    path = written.project_dir / "bank01.work"
    data = bytearray(path.read_bytes())
    # Lock a bank-1 hit to an unused slot that belongs to bank 2's kit folder.
    foreign = max(check_set(written.set_dir, expect=Expectations(patterns=4, banks=2)).bank_ranges[2])
    # Find any sample trig on track 0 and force a foreign lock.
    set_sample_lock(data, 0, 0, 1, foreign)
    seal_bank(data)
    path.write_bytes(data)
    report = check_set(written.set_dir, expect=Expectations(patterns=4, banks=2))
    assert any("outside bank slot range" in err for err in report.project), report.project


def test_preflight_rejects_mismatched_working_saved_part(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    rows = _rows(2)
    _library(root, rows)
    written = write_kit_banks(
        tmp_path, "PARTS", "BREAKS", rows, root, seed=39, count=2, kits=2
    )
    path = written.project_dir / "bank01.work"
    data = bytearray(path.read_bytes())
    saved = PART_BASE + 4 * PART_SIZE
    data[saved + 0x2D3 + 1] ^= 0x01
    seal_bank(data)
    path.write_bytes(data)
    report = check_set(written.set_dir, expect=Expectations(patterns=2, banks=2))
    assert any("working and saved Part" in err for err in report.project), report.project


@pytest.mark.parametrize("kits", [9, 16])
def test_variants_plan_supports_nine_to_sixteen_kits(kits: int) -> None:
    rows = _rows(4)
    patterns = generate_bank(7, count=4)
    plan = plan_kit_banks(patterns, rows, seed=7, kits=kits, variants=True)
    assert len(plan) == kits
    assert plan[0].slot_end < plan[1].slot_start
    assert plan[-1].slot_end <= 128


def test_kits_one_variants_writes_sample_locks(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    rows = _rows(4)
    _library(root, rows)
    plan = plan_kit_banks(
        generate_bank(103, count=4), rows, seed=103, kits=1, variants=True
    )
    assert plan[0].variant_sources
    with pytest.warns(UserWarning, match="hardware pending"):
        written = write_kit_banks(
            tmp_path,
            "ONEVAR",
            "BREAKS",
            rows,
            root,
            seed=103,
            count=4,
            kits=1,
            variants=True,
        )
    data = bytearray((written.project_dir / "bank01.work").read_bytes())
    locks = [
        get_sample_lock(data, pattern, track, step)
        for pattern in range(4)
        for track in range(4)
        for step in range(1, 65)
        if _has_trig(data, pattern, track, step)
    ]
    assert any(slot is not None for slot in locks)


def test_second_perc_locks_on_track_three(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    rows = _rows(4)
    _library(root, rows)
    with pytest.warns(UserWarning, match="hardware pending"):
        written = write_kit_banks(
            tmp_path,
            "PERC",
            "BREAKS",
            rows,
            root,
            seed=103,
            count=4,
            kits=2,
            variants=True,
        )
    plan = plan_kit_banks(
        generate_bank(103, count=4), rows, seed=103, kits=2, variants=True
    )
    assert any("second_perc" in kit.variant_sources for kit in plan)
    data = bytearray((written.project_dir / "bank01.work").read_bytes())
    locked_perc = {
        get_sample_lock(data, pattern, 3, step)
        for pattern in range(4)
        for step in range(1, 65)
        if _has_trig(data, pattern, 3, step)
    }
    locked_perc.discard(None)
    assert locked_perc
    assert locked_perc <= set(range(plan[0].slot_start, plan[0].slot_end + 1))


def test_kits_one_enforces_flex_ram_budget(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    rows = _rows(1)
    _library(root, rows, frames=44_100)
    with pytest.raises(ValueError, match="Flex RAM"):
        write_kit_banks(
            tmp_path,
            "TINY",
            "BREAKS",
            rows,
            root,
            seed=1,
            count=2,
            kits=1,
            flex_ram_budget_mb=0.0001,
        )
    assert not (tmp_path / "TINY").exists()


def test_bool_kits_rejected() -> None:
    with pytest.raises(ValueError, match="kits must be an integer"):
        plan_kit_banks(generate_bank(1, count=2), _rows(1), seed=1, kits=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kits must be an integer"):
        write_bank(
            Path("/tmp"), "X", "Y", _rows(1), Path("/tmp"), seed=1, kits=True  # type: ignore[arg-type]
        )


def _has_trig(data: bytes, pattern: int, track: int, step: int) -> bool:
    audio = 22 + pattern * 36_588 + 8 + track * 2_338
    mask = int.from_bytes(data[audio + 9 : audio + 17], "big")
    return bool(mask & (1 << (step - 1)))
