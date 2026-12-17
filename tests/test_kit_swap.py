"""Sibling-project kit swap against synthetic sets only."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from audio_factory import sha256, write_pcm_wav
from ghostbreak.project.bank import MARKER_RECORD_SIZE, MARKERS_CHECKSUM_START, seal_bank
from ghostbreak.project.card import CardWriteError, WrittenSet, write_break
from ghostbreak.project.checksum import store_checksum, stored_checksum
from ghostbreak.project.existing_format import validate_project
from ghostbreak.project.kitswap import SwappedProject, swap_project_kit
from ghostbreak.project.preflight import check_set, snapshot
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
