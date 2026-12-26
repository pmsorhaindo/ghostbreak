"""Sibling-project kit swap against synthetic sets only."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from audio_factory import sha256, write_pcm_wav
from ghostbreak.project.bank import (
    MARKER_RECORD_SIZE,
    MARKERS_CHECKSUM_START,
    assign_flex,
    seal_bank,
)
from ghostbreak.project.card import CardWriteError, WrittenSet, write_break
from ghostbreak.project.checksum import store_checksum, stored_checksum
from ghostbreak.project.existing_format import validate_project
from ghostbreak.project.kitswap import SwappedProject, swap_project_kit
from ghostbreak.project.bankwrite import write_bank
from ghostbreak.project.preflight import Expectations, check_set, snapshot
from ghostbreak.project.roundtrip import diff_projects
from ghostbreak.project.samplelocks import get_sample_lock, set_sample_lock
from ghostbreak.project.swap_cli import main


def _wav(path: Path, frames: int, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    write_pcm_wav(path, rng.integers(-8000, 8000, size=(frames, 1), dtype=np.int16), 44100)
    return path


def _tree(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _digest_tree(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.fixture
def kit_a(tmp_path: Path) -> tuple[WrittenSet, Path, Path, Path]:
    card = tmp_path / "card"
    card.mkdir()
    pool = tmp_path / "pool_a"
    pool.mkdir()
    kick = _wav(pool / "kick.wav", 220, seed=1)
    snare = _wav(pool / "snare.wav", 330, seed=2)
    hat = _wav(pool / "hat.wav", 110, seed=3)
    written = write_break(card, "SET", "BREAK", kick, snare, hat, bpm=165)
    return written, kick, snare, hat


@pytest.fixture
def kit_b(tmp_path: Path) -> dict[int, Path]:
    pool = tmp_path / "pool_b"
    pool.mkdir()
    # Different lengths so trim_end must change.
    return {
        1: _wav(pool / "kick_b.wav", 480, seed=11),
        2: _wav(pool / "snare_b.wav", 640, seed=12),
        3: _wav(pool / "hat_b.wav", 160, seed=13),
    }


def _swap(written: WrittenSet, mapping: dict[int, Path], **kwargs) -> SwappedProject:
    return swap_project_kit(
        written.set_dir,
        written.project_dir.name,
        kwargs.pop("new_project", "BREAK_B"),
        mapping,
        kit_id=kwargs.pop("kit_id", "kitb"),
        **kwargs,
    )


def test_byte_identity_paths_markers_and_preflight(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, kick, snare, hat = kit_a
    source = written.project_dir
    # Device-save style snapshots on the source; none must be copied.
    strd_names = ("project.strd", "markers.strd", "bank01.strd")
    for name in strd_names:
        (source / name).write_bytes((source / name.replace(".strd", ".work")).read_bytes())
    before_set = _digest_tree(written.set_dir)
    before_sources = {path: sha256(path) for path in (kick, snare, hat, *kit_b.values())}

    swapped = _swap(written, kit_b)

    # Source project and original AUDIO files unchanged.
    for relative, digest in before_set.items():
        if relative.startswith(f"{source.name}/") or (
            relative.startswith("AUDIO/") and "/kitb/" not in relative
        ):
            assert sha256(written.set_dir / relative) == digest
    for path, digest in before_sources.items():
        assert sha256(path) == digest

    dest = swapped.project_dir
    assert not list(dest.glob("*.strd"))
    assert {p.name for p in dest.iterdir()} == {
        "project.work",
        "markers.work",
        *[f"bank{n:02d}.work" for n in range(1, 17)],
        *[f"arr{n:02d}.work" for n in range(1, 9)],
    }

    report = diff_projects(source, dest, max_diffs=0)
    work_changed = {
        name
        for name, row in report["files"].items()
        if name.endswith(".work") and row["status"] != "identical"
    }
    assert work_changed == {"project.work", "markers.work"}
    # Source .strd snapshots stay only on the source; none appear in dest.
    assert {name for name in report["files"] if name.endswith(".strd")} == set(strd_names)
    for name in (
        *[f"bank{n:02d}.work" for n in range(1, 17)],
        *[f"arr{n:02d}.work" for n in range(1, 9)],
    ):
        assert (source / name).read_bytes() == (dest / name).read_bytes()

    old_text = (source / "project.work").read_bytes()
    new_text = (dest / "project.work").read_bytes()
    for slot, sample in zip((1, 2, 3), swapped.samples, strict=True):
        assert f"PATH={written.samples[slot - 1].project_path}".encode() in old_text
        assert f"PATH={sample.project_path}".encode() in new_text
        assert sample.project_path.startswith("../AUDIO/kitb/")
    rebuilt = new_text
    for slot, sample in zip((1, 2, 3), swapped.samples, strict=True):
        rebuilt = rebuilt.replace(
            f"PATH={sample.project_path}".encode(),
            f"PATH={written.samples[slot - 1].project_path}".encode(),
        )
    assert rebuilt == old_text

    old_markers = bytearray((source / "markers.work").read_bytes())
    new_markers = (dest / "markers.work").read_bytes()
    expected = bytearray(old_markers)
    expected_frames = {1: 480, 2: 640, 3: 160}
    for slot, sample in zip((1, 2, 3), swapped.samples, strict=True):
        start = 22 + (slot - 1) * MARKER_RECORD_SIZE
        expected[start : start + MARKER_RECORD_SIZE] = bytes(MARKER_RECORD_SIZE)
        expected[start + 4 : start + 8] = sample.frames.to_bytes(4, "big")
        assert sample.frames == expected_frames[slot]
        assert int.from_bytes(new_markers[start + 4 : start + 8], "big") == sample.frames
    store_checksum(expected, MARKERS_CHECKSUM_START)
    assert new_markers == expected
    assert stored_checksum(new_markers) == sum(new_markers[MARKERS_CHECKSUM_START:-2]) & 0xFFFF

    files = {
        Path(p.relative_to(written.set_dir).as_posix()): p.read_bytes()
        for p in written.set_dir.rglob("*")
        if p.is_file() and p.suffix != ".strd"
    }
    validate_project(files, Path(dest.name))
    # Preflight lists .strd as unexpected; strip the synthetic snapshots first.
    for name in strd_names:
        (source / name).unlink()
    before = written.card / "before.json"
    after = written.card / "after.json"
    snapshot(written.card, before)
    snapshot(written.card, after)
    preflight = check_set(
        written.set_dir,
        parent_listing_before=before,
        parent_listing_after=after,
    )
    assert preflight.passed, preflight.listing + preflight.project + preflight.parent


def test_sample_lock_byte_unchanged_after_swap(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, *_ = kit_a
    bank_path = written.project_dir / "bank01.work"
    bank = bytearray(bank_path.read_bytes())
    set_sample_lock(bank, 0, 0, 1, 1)
    seal_bank(bank)
    bank_path.write_bytes(bank)
    lock_before = get_sample_lock(bytearray(bank_path.read_bytes()), 0, 0, 1)
    assert lock_before == 1

    swapped = _swap(written, kit_b)
    after = bytearray((swapped.project_dir / "bank01.work").read_bytes())
    assert get_sample_lock(after, 0, 0, 1) == 1
    assert after == bank
    text = swapped.project_file.read_bytes()
    assert f"PATH={swapped.samples[0].project_path}".encode() in text


def test_refuses_existing_target_case_insensitive(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, *_ = kit_a
    (written.set_dir / "New_Project").mkdir()
    with pytest.raises(CardWriteError, match="existing project"):
        _swap(written, kit_b, new_project="new_project")
    assert not (written.audio_dir / "kitb").exists()

    (written.audio_dir / "KitB").mkdir()
    with pytest.raises(CardWriteError, match="existing kit"):
        _swap(written, kit_b, new_project="BREAK_B", kit_id="kitb")
    assert not (written.set_dir / "BREAK_B").exists()


def test_refuses_audio_project_name(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, *_ = kit_a
    with pytest.raises(CardWriteError, match="AUDIO"):
        _swap(written, kit_b, new_project="audio")
    assert list(written.set_dir.iterdir())  # set still intact
    assert not any(p.name.startswith(".gbswap_") for p in written.set_dir.rglob("*"))


def test_refuses_symlinks(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, *_ = kit_a
    link = written.card / "linkset"
    link.symlink_to(written.set_dir)
    with pytest.raises(CardWriteError, match="symbolic link"):
        swap_project_kit(link, "BREAK", "BREAK_B", kit_b, kit_id="kitb")

    nested = written.project_dir / "alias"
    nested.symlink_to(written.audio_dir)
    with pytest.raises(CardWriteError, match="symbolic link"):
        _swap(written, kit_b)
    nested.unlink()


def test_refuses_source_outside_card(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, *_ = kit_a
    with pytest.raises(CardWriteError, match="single folder name"):
        swap_project_kit(written.set_dir, "../outside", "BREAK_B", kit_b, kit_id="kitb")
    missing = written.set_dir / "Missing"
    # A name that is not present under the set/card is refused.
    with pytest.raises(CardWriteError, match="source project must be a directory"):
        swap_project_kit(written.set_dir, "Missing", "BREAK_B", kit_b, kit_id="kitb")
    assert not missing.exists()
    assert not (written.set_dir / "BREAK_B").exists()


def test_refuses_static_and_recorder_slots(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, *_ = kit_a
    text = written.project_file.read_bytes()
    static = (
        b"[SAMPLE]\r\nTYPE=STATIC\r\nSLOT=004\r\nPATH=../AUDIO/kick.wav\r\n"
        b"BPMx24=3960\r\nTSMODE=0\r\nLOOPMODE=0\r\nGAIN=48\r\n"
        b"TRIGQUANTIZATION=-1\r\n[/SAMPLE]\r\n\r\n"
    )
    recorder = b"[SAMPLE]\r\nTYPE=FLEX\r\nSLOT=129"
    written.project_file.write_bytes(text.replace(recorder, static + recorder))

    with pytest.raises(CardWriteError, match="Static"):
        _swap(written, {4: kit_b[1]})
    with pytest.raises(CardWriteError, match="recorder"):
        _swap(written, {129: kit_b[1]})
    assert not (written.set_dir / "BREAK_B").exists()
    assert not (written.audio_dir / "kitb").exists()


def test_failure_after_import_cleans_staged_folders(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, *_ = kit_a
    before = _digest_tree(written.set_dir)
    with patch(
        "ghostbreak.project.kitswap._rewrite_paths",
        side_effect=RuntimeError("injected failure"),
    ):
        with pytest.raises(RuntimeError, match="injected failure"):
            _swap(written, kit_b)
    assert _digest_tree(written.set_dir) == before
    assert not (written.set_dir / "BREAK_B").exists()
    assert not (written.audio_dir / "kitb").exists()
    leftovers = [
        p for p in written.set_dir.rglob("*") if ".gbswap_" in p.name
    ]
    assert leftovers == []


def test_cli_writes_sibling(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path], capsys
) -> None:
    written, *_ = kit_a
    argv = [
        str(written.set_dir),
        "--source",
        "BREAK",
        "--project",
        "BREAK_B",
        "--kit-id",
        "kitb",
        "--map",
        f"1={kit_b[1]}",
        "--map",
        f"2={kit_b[2]}",
        "--map",
        f"3={kit_b[3]}",
    ]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "BREAK_B" in out and "kitb" in out
    assert (written.set_dir / "BREAK_B" / "project.work").is_file()
    assert (written.audio_dir / "kitb").is_dir()


def test_refuses_symlinked_card_folder(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path], tmp_path: Path
) -> None:
    written, *_ = kit_a
    link_card = tmp_path / "link_card"
    link_card.symlink_to(written.card, target_is_directory=True)
    before = _digest_tree(written.set_dir)
    with pytest.raises(CardWriteError, match="symbolic link"):
        swap_project_kit(
            link_card / written.set_dir.name, "BREAK", "BREAK_B", kit_b, kit_id="kitb"
        )
    assert _digest_tree(written.set_dir) == before
    assert not (written.set_dir / "BREAK_B").exists()
    assert not (written.audio_dir / "kitb").exists()


def test_flex_slot_swaps_when_static_slot_shares_its_number(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, *_ = kit_a
    static = (
        f"[SAMPLE]\r\nTYPE=STATIC\r\nSLOT=001\r\nPATH={written.samples[0].project_path}\r\n"
        "BPMx24=3960\r\nTSMODE=0\r\nLOOPMODE=0\r\nGAIN=48\r\n"
        "TRIGQUANTIZATION=-1\r\n[/SAMPLE]\r\n\r\n"
    ).encode()
    recorder = b"[SAMPLE]\r\nTYPE=FLEX\r\nSLOT=129"
    text = written.project_file.read_bytes()
    written.project_file.write_bytes(text.replace(recorder, static + recorder))

    swapped = _swap(written, {1: kit_b[1]})
    new_text = swapped.project_file.read_bytes()
    assert static in new_text
    assert f"PATH={swapped.samples[0].project_path}\r\n".encode() in new_text
    assert new_text.count(f"PATH={written.samples[0].project_path}\r\n".encode()) == 1



def test_static_only_slot_is_still_refused(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, *_ = kit_a
    static = (
        f"[SAMPLE]\r\nTYPE=STATIC\r\nSLOT=004\r\nPATH={written.samples[0].project_path}\r\n"
        "BPMx24=3960\r\nTSMODE=0\r\nLOOPMODE=0\r\nGAIN=48\r\n"
        "TRIGQUANTIZATION=-1\r\n[/SAMPLE]\r\n\r\n"
    ).encode()
    recorder = b"[SAMPLE]\r\nTYPE=FLEX\r\nSLOT=129"
    text = written.project_file.read_bytes()
    written.project_file.write_bytes(text.replace(recorder, static + recorder))
    with pytest.raises(CardWriteError, match="Static slot 4"):
        _swap(written, {4: kit_b[1]})
    assert not (written.set_dir / "BREAK_B").exists()


def test_partial_swap_resampled_input_zeroes_only_mapped_record(
    kit_a: tuple[WrittenSet, Path, Path, Path], tmp_path: Path
) -> None:
    written, *_ = kit_a
    markers_path = written.project_dir / "markers.work"
    markers = bytearray(markers_path.read_bytes())
    # Slot 1 (unmapped) and slot 2 (mapped) both carry non-trim marker fields.
    for slot in (1, 2):
        start = 22 + (slot - 1) * MARKER_RECORD_SIZE
        markers[start] = 5
        markers[start + 30] = 7
        markers[start + 100] = 9
    store_checksum(markers, MARKERS_CHECKSUM_START)
    markers_path.write_bytes(markers)

    wav48 = tmp_path / "snare48.wav"
    rng = np.random.default_rng(5)
    write_pcm_wav(wav48, rng.integers(-8000, 8000, size=(4800, 1), dtype=np.int16), 48000)
    source_hash = sha256(wav48)

    swapped = _swap(written, {2: wav48})
    sample = swapped.samples[0]
    assert sample.frames == 4410 and sample.frames != 4800
    assert sha256(wav48) == source_hash

    old = bytes(markers)
    new = (swapped.project_dir / "markers.work").read_bytes()
    one = 22
    two = 22 + MARKER_RECORD_SIZE
    assert new[one : one + MARKER_RECORD_SIZE] == old[one : one + MARKER_RECORD_SIZE]
    expected_two = bytearray(MARKER_RECORD_SIZE)
    expected_two[4:8] = sample.frames.to_bytes(4, "big")
    assert new[two : two + MARKER_RECORD_SIZE] == expected_two
    body = slice(22 + 2 * MARKER_RECORD_SIZE, -2)
    assert new[body] == old[body]
    assert stored_checksum(new) == sum(new[MARKERS_CHECKSUM_START:-2]) & 0xFFFF

    old_text = (written.project_dir / "project.work").read_bytes()
    new_text = swapped.project_file.read_bytes()
    unchanged = f"PATH={written.samples[0].project_path}\r\n".encode()
    assert unchanged in new_text
    assert (
        new_text.replace(sample.project_path.encode(), written.samples[1].project_path.encode())
        == old_text
    )


def test_preflight_checks_each_project_in_a_swapped_generated_set(tmp_path: Path) -> None:
    card = tmp_path / "card"
    card.mkdir()
    pool = tmp_path / "pool"
    rows = []
    for i, label in enumerate(("kick", "snare", "hat")):
        path = pool / label / "hit.wav"
        path.parent.mkdir(parents=True)
        _wav(path, 480 + i, seed=i)
        rows.append({"class": label, "path": path.relative_to(pool).as_posix()})
    generated = write_bank(card, "SET", "BREAKS", rows, pool, seed=39, count=3)
    kit = {}
    for i, label in enumerate(("kick", "snare", "hat"), 1):
        kit[i] = _wav(tmp_path / f"b_{label}.wav", 700 + i, seed=20 + i)
    swapped = _swap(generated, kit, new_project="ALT")
    assert swapped.project_dir.name == "ALT"

    snapshot(card, card / "before.json")
    snapshot(card, card / "after.json")
    report = check_set(
        generated.set_dir,
        parent_listing_before=card / "before.json",
        parent_listing_after=card / "after.json",
        expect=Expectations(patterns=3, bpm=165),
    )
    assert report.passed, report.listing + report.project + report.parent
    assert set(report.project_slots) == {"ALT", "BREAKS"}
    assert report.project_slots["ALT"] != report.project_slots["BREAKS"]
    rows_by_project = {
        name: [row for row in report.trigs if row.project == name] for name in ("ALT", "BREAKS")
    }
    assert rows_by_project["ALT"] and len(rows_by_project["ALT"]) == len(rows_by_project["BREAKS"])
    assert len(report.trigs) == 2 * len(rows_by_project["ALT"])

    (generated.set_dir / "audio").mkdir()
    stray = check_set(
        generated.set_dir,
        parent_listing_before=card / "before.json",
        parent_listing_after=card / "after.json",
        expect=Expectations(patterns=3, bpm=165),
    )
    assert not stray.passed


@pytest.fixture
def two_banks(tmp_path: Path) -> WrittenSet:
    """A two-bank set that passes preflight with ``banks=2``."""

    card = tmp_path / "card"
    card.mkdir()
    pool = tmp_path / "pool"
    rows = []
    for i, label in enumerate(("kick", "snare", "hat")):
        for choice in range(2):
            path = pool / label / f"{choice}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            _wav(path, 480 + 10 * i + choice, seed=10 * i + choice)
            rows.append({"class": label, "path": path.relative_to(pool).as_posix()})
    written = write_bank(card, "SET", "BREAKS", rows, pool, seed=39, count=2, kits=2)
    assert _two_bank_errors(written) == []
    return written


def _two_bank_errors(written: WrittenSet) -> list[str]:
    report = check_set(written.set_dir, expect=Expectations(patterns=2, banks=2))
    return report.listing + report.project


def _first_slot(written: WrittenSet, folder: str) -> int:
    """First Flex slot whose sample lives in ``AUDIO/<folder>/``."""

    return next(
        slot
        for slot, sample in enumerate(written.samples, 1)
        if sample.project_path.startswith(f"../AUDIO/{folder}/")
    )


# ALT sorts before its source BREAKS and ZED after it. A two-bank set leaves the
# folder name kit03 free, so it is a legal kit id too.
@pytest.mark.parametrize("new_project", ["ALT", "ZED"])
@pytest.mark.parametrize("kit_id", ["kitb", "kit03"])
@pytest.mark.parametrize("whole_kit", [False, True])
def test_multi_bank_preflight_accepts_sibling_kit_swap(
    two_banks: WrittenSet, kit_b: dict[int, Path], new_project: str, kit_id: str, whole_kit: bool
) -> None:
    slots = range(1, len(two_banks.samples) + 1) if whole_kit else [1]
    mapping = {slot: kit_b[(slot - 1) % 3 + 1] for slot in slots}
    _swap(two_banks, mapping, new_project=new_project, kit_id=kit_id)
    assert _two_bank_errors(two_banks) == []


def test_multi_bank_preflight_accepts_swap_of_a_swap(
    two_banks: WrittenSet, kit_b: dict[int, Path]
) -> None:
    _swap(two_banks, {1: kit_b[1]}, new_project="ALT")
    swap_project_kit(
        two_banks.set_dir, "ALT", "ALT2", {_first_slot(two_banks, "kit02"): kit_b[2]}, kit_id="kitc"
    )
    assert _two_bank_errors(two_banks) == []


def test_multi_bank_preflight_rejects_cross_bank_lock_in_swapped_project(
    two_banks: WrittenSet, kit_b: dict[int, Path]
) -> None:
    # The foreign slot is itself swapped, so its PATH no longer names a bank.
    foreign = _first_slot(two_banks, "kit02")
    swapped = _swap(two_banks, {1: kit_b[1], foreign: kit_b[2]})
    bank_path = swapped.project_dir / "bank01.work"
    bank = bytearray(bank_path.read_bytes())
    mask = int.from_bytes(bank[22 + 8 + 9 : 22 + 8 + 17], "big")
    step = next(i + 1 for i in range(64) if mask & (1 << i))
    set_sample_lock(bank, 0, 0, step, foreign)
    seal_bank(bank)
    bank_path.write_bytes(bank)

    errors = _two_bank_errors(two_banks)
    assert len(errors) == 1, errors
    assert f"sample lock {foreign:03} outside bank slot range" in errors[0]


def test_multi_bank_preflight_rejects_cross_bank_part_slot_in_swapped_project(
    two_banks: WrittenSet, kit_b: dict[int, Path]
) -> None:
    foreign = _first_slot(two_banks, "kit02")
    swapped = _swap(two_banks, {1: kit_b[1], foreign: kit_b[2]})
    bank_path = swapped.project_dir / "bank01.work"
    bank = bytearray(bank_path.read_bytes())
    assign_flex(bank, 0, foreign)
    seal_bank(bank)
    bank_path.write_bytes(bank)

    assert _two_bank_errors(two_banks) == [
        f"bank01.work Part Flex slot {foreign:03} is outside AUDIO/kit01/"
    ]


def test_multi_bank_preflight_rejects_unswapped_path_in_another_banks_folder(
    two_banks: WrittenSet, kit_b: dict[int, Path]
) -> None:
    swapped = _swap(two_banks, {1: kit_b[1]})
    foreign = _first_slot(two_banks, "kit02")
    text = swapped.project_file.read_bytes()
    old = f"PATH={two_banks.samples[1].project_path}\r\n".encode()
    assert old in text
    new = f"PATH={two_banks.samples[foreign - 1].project_path}\r\n".encode()
    swapped.project_file.write_bytes(text.replace(old, new))

    errors = _two_bank_errors(two_banks)
    assert "bank01.work Part Flex slot 002 is outside AUDIO/kit01/" in errors


def test_kit_id_defaults_to_new_project(
    kit_a: tuple[WrittenSet, Path, Path, Path], kit_b: dict[int, Path]
) -> None:
    written, *_ = kit_a
    swapped = swap_project_kit(
        written.set_dir, written.project_dir.name, "KITB", {1: kit_b[1]}
    )
    assert swapped.kit_dir == written.audio_dir / "KITB"
    assert swapped.samples[0].project_path.startswith("../AUDIO/KITB/")
