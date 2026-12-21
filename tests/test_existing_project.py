"""Existing-set edits against synthetic copies only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from audio_factory import write_float32_wav, write_pcm_wav
from ghostbreak.generator import generate_bank, generate_phrase_bank
from ghostbreak.project import preflight
from ghostbreak.project.bankwrite import write_bank
from ghostbreak.project.card import CardWriteError, WrittenSet
from ghostbreak.project.checksum import store_checksum
from ghostbreak.project.existing import main, write_existing
from ghostbreak.project.existing_format import fill_bank
from ghostbreak.project.roundtrip import diff_projects

ROWS = [{"class": name, "path": f"{name}.wav"} for name in ("kick", "snare", "hat")]


@pytest.fixture
def source(tmp_path: Path) -> WrittenSet:
    card = tmp_path / "card"
    card.mkdir()
    pool = tmp_path / "pool"
    pool.mkdir()
    for i, row in enumerate(ROWS):
        write_pcm_wav(pool / row["path"], np.arange(240 + i, dtype=np.int16), 44100)
    return write_bank(card, "COPY", "TEST", ROWS, pool, seed=39, count=2, bpm=137)


def _tree(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _fill(source: WrittenSet, dest: str = "FILLED", **kwargs) -> WrittenSet:
    return write_existing(
        source.card, source.project_dir, dest, ROWS, source.card.parent / "pool",
        seed=51, **kwargs,
    )


def _slot(number: int, kind: str = "FLEX") -> bytes:
    return (
        f"[SAMPLE]\r\nTYPE={kind}\r\nSLOT={number:03}\r\nPATH=../AUDIO/kick.wav\r\n"
        "BPMx24=2880\r\nTSMODE=0\r\nLOOPMODE=0\r\nGAIN=37\r\n"
        "TRIGQUANTIZATION=-1\r\n[/SAMPLE]\r\n\r\n"
    ).encode()


def _insert(source: WrittenSet, records: bytes) -> None:
    data = source.project_file.read_bytes()
    recorder = b"[SAMPLE]\r\nTYPE=FLEX\r\nSLOT=129"
    source.project_file.write_bytes(data.replace(recorder, records + recorder))


def _edit(path: Path, offset: int, value: int) -> None:
    data = bytearray(path.read_bytes())
    data[offset] = value
    store_checksum(data, 20 if path.name.startswith("bank") else 16)
    path.write_bytes(data)


def _pattern(data: bytes, n: int) -> bytes:
    start = 22 + (n - 1) * 36588
    return data[start : start + 36588]


def test_copy_preserves_everything_but_selected_records(source: WrittenSet) -> None:
    project = source.project_dir
    _insert(source, _slot(4, "STATIC") + _slot(5))
    _edit(project / "arr03.work", 233, 45)
    _edit(project / "markers.work", 22 + 784 * 4 + 30, 7)
    _edit(project / "markers.work", 22 + 784 * 139 + 4, 1)
    _edit(project / "bank02.work", 22 + 36588 - 5, 2)
    _edit(project / "bank02.work", 585430 + 60, 53)
    _edit(project / "bank02.work", 585430 + 0x1B, 0x6D)
    _edit(project / "bank02.work", 585430 + 4 * 6331 + 46, 1)  # Saved track 4
    _edit(project / "bank02.work", 0x9B4B2, 1)
    _edit(project / "bank02.work", -9, 77)
    (project / "bank02.strd").write_bytes((project / "bank02.work").read_bytes())
    (source.set_dir / "OTHER").mkdir()
    (source.set_dir / "OTHER" / "notes").write_bytes(b"keep")
    (source.audio_dir / "ghost").mkdir()
    (source.audio_dir / "GhOsT-2").write_bytes(b"keep")
    pool = source.card.parent / "pool"
    write_float32_wav(pool / "kick.wav", np.linspace(0, 0.1, 480), 48000)
    before, library = _tree(source.set_dir), _tree(pool)

    first = _fill(source, banks=[16, 2], patterns=[16, 1])
    second = _fill(source, "AGAIN", banks=[2, 16], patterns=[1, 16])
    after = _tree(first.set_dir)
    assert after == _tree(second.set_dir)
    assert _tree(source.set_dir) == before and _tree(pool) == library
    assert (first.audio_dir / "ghost").is_dir()
    assert len(first.samples) == 3
    assert first.samples[0].frames == 441
    assert after.keys() - before.keys() == {
        Path("AUDIO/GHOST-3") / row["path"] for row in ROWS
    }

    changed = {"bank02.work", "bank16.work", "markers.work", "project.work"}
    report = diff_projects(project, first.project_dir, max_diffs=0)
    assert {name for name, row in report["files"].items() if row["status"] != "identical"} == changed
    for path, data in before.items():
        if path.parent != Path("TEST") or path.name not in changed:
            assert after[path] == data
    for path, data in after.items():
        if path.suffix == ".work" and path.name != "project.work":
            start = 20 if path.name.startswith("bank") else 16
            assert int.from_bytes(data[-2:], "big") == sum(data[start:-2]) & 0xFFFF
            assert report["facts"][path.name]["saved"]["checksum"]["match"]

    text = first.project_file.read_bytes()
    markers = bytearray(before[Path("TEST/markers.work")])
    for n, sample in zip((4, 6, 7), first.samples, strict=True):
        block = (
            f"[SAMPLE]\r\nTYPE=FLEX\r\nSLOT={n:03}\r\nPATH={sample.project_path}\r\n"
            f"BPMx24={137 * 24}\r\nTSMODE=0\r\nLOOPMODE=0\r\nGAIN=48\r\n"
            "TRIGQUANTIZATION=-1\r\n[/SAMPLE]\r\n\r\n"
        ).encode()
        assert text.count(block) == 1
        text = text.replace(block, b"")
        trim = 22 + 784 * (n - 1) + 4
        markers[trim : trim + 4] = sample.frames.to_bytes(4, "big")
    assert text == source.project_file.read_bytes()
    store_checksum(markers, 16)
    assert markers == after[Path("TEST/markers.work")]

    for n in (2, 16):
        path = Path(f"TEST/bank{n:02}.work")
        old, new = before[path], after[path]
        expected = bytearray(old)
        for i, rhythm in zip((1, 16), generate_bank(51 + n - 1, count=2), strict=True):
            pattern = _pattern(new, i)
            assert pattern[-6:] == _pattern(old, i)[-6:]
            assert pattern[-12:-6] == bytes.fromhex("004002400200")
            for track in range(3):
                start = 8 + track * 2338
                mask = sum(1 << (hit.step - 1) for hit in rhythm.hits if hit.track == track)
                assert pattern[start + 9 : start + 17] == mask.to_bytes(8, "big")
            start = 22 + (i - 1) * 36588
            expected[start : start + 36588] = pattern
        for part in range(8):
            base = 585430 + part * 6331
            for track, raw in enumerate((3, 5, 6)):
                expected[base + 43 + track] = 1
                expected[base + 723 + track * 5 + 1] = raw
        store_checksum(expected, 20)
        assert new == expected


@pytest.mark.parametrize(("bars", "scale"), [(4, 2), (8, 4), (16, 5)])
def test_partial_populated_bank_reuses_kit_and_keeps_all_parts(
    source: WrittenSet, bars: int, scale: int,
) -> None:
    first = _fill(source, banks=[1], patterns=[2], bars=bars, groove=0.0)
    assert not first.samples
    assert first.project_file.read_bytes() == source.project_file.read_bytes()
    before = _tree(source.set_dir)
    after = _tree(first.set_dir)
    path = Path("TEST/bank01.work")
    old, new = before.pop(path), after.pop(path)
    assert before == after
    assert old[:22 + 36588] == new[:22 + 36588]
    assert old[22 + 2 * 36588:-2] == new[22 + 2 * 36588:-2]
    assert _pattern(old, 2) != _pattern(new, 2)
    assert _pattern(new, 2)[-6:] == _pattern(old, 2)[-6:]
    for track in range(8):
        start = 8 + track * 2338 + 2210
        assert _pattern(new, 2)[start : start + 128] == bytes(128)
    report = diff_projects(source.project_dir, first.project_dir, max_diffs=0)
    assert {p for p, r in report["files"].items() if r["status"] != "identical"} == {path.name}
    pattern = report["facts"][path.name]["saved"]["patterns"][1]
    assert pattern["master"] == [64, scale] and pattern["mode"] == 0
    pair = [64 if bars == 4 else 16, 2]
    assert pattern["per_track_master"] == pair
    assert pattern["audio"] == pattern["midi"] == [pair] * 8

    _edit(source.project_dir / "bank01.work", 585430 + 43, 0)
    with pytest.raises(ValueError, match="unpicked pattern 1 shares track 1"):
        _fill(source, "UNSAFE", banks=[1], patterns=[2])
    assert not (source.card / "UNSAFE").exists()


@pytest.mark.parametrize(("copy", "field", "value", "detail"), [
    (2, 724, 1, "working Part 3 (1, 002)"),
    (7, 43, 0, "saved Part 4 (0, 001)"),
    (7, 724, 1, "saved Part 4 (1, 002)"),
])
def test_protected_track_refuses_part_mismatch(
    source: WrittenSet, copy: int, field: int, value: int, detail: str,
) -> None:
    # Only one copy differs on track 1. Slot 002 is also assigned.
    _edit(source.project_dir / "bank01.work", 585430 + copy * 6331 + field, value)
    with pytest.raises(ValueError, match="unpicked pattern 1 shares track 1") as error:
        _fill(source, banks=[1], patterns=[2])
    assert "working Part 1 (1, 001)" in str(error.value)
    assert detail in str(error.value)
    assert not (source.card / "FILLED").exists()


def test_shared_kit_can_add_percussion_and_share_it_across_banks(source: WrittenSet) -> None:
    pool = source.card.parent / "pool"
    write_pcm_wav(pool / "perc.wav", np.arange(120, dtype=np.int16), 44100)
    rows = [*ROWS, {"class": "perc", "path": "perc.wav"}]
    filled = write_existing(
        source.card, source.project_dir, "MORE", rows, pool,
        banks=[1, 2], patterns=[3, 4], seed=51,
    )
    # A keeps its three sounds. B gets a fresh kit. Both use the same new perc.
    assert [sample.source_name for sample in filled.samples] == [
        "perc.wav", "kick.wav", "snare.wav", "hat.wav",
    ]
    for name, slots in (("bank01.work", [1, 2, 3, 4]), ("bank02.work", [5, 6, 7, 4])):
        data = (filled.project_dir / name).read_bytes()
        for part in range(4):
            start = 585430 + part * 6331 + 724
            assert [data[start + 5 * track] + 1 for track in range(4)] == slots
        mask = 8 + 2338 * 3 + 9
        assert any(any(_pattern(data, n)[mask : mask + 8]) for n in (3, 4))


def test_full_bank_replaces_rhythms_without_reclaiming_slots(source: WrittenSet) -> None:
    filled = _fill(source, banks=[1])
    assert len(filled.samples) == 3
    data = (filled.project_dir / "bank01.work").read_bytes()
    old = (source.project_dir / "bank01.work").read_bytes()
    expected = bytearray(old)
    for part in range(8):
        start = 585430 + part * 6331 + 724
        expected[start : start + 15 : 5] = bytes((3, 4, 5))
    assert data[585430:-2] == expected[585430:-2]
    for n in range(1, 17):
        assert _pattern(data, n) != _pattern(old, n)
        assert _pattern(data, n)[-9] == 64


def _check_preflight(filled: WrittenSet, before: Path) -> preflight.Report:
    after = filled.card / "after.json"
    preflight.snapshot(filled.card, after)
    report = preflight.check_set(
        filled.set_dir, parent_listing_before=before, parent_listing_after=after,
        expect=preflight.Expectations(patterns=2, bpm=137),
    )
    assert report.passed, (report.listing, report.project, report.parent)
    return report


def test_preflight_accepts_shared_kit(source: WrittenSet) -> None:
    before = source.card / "before.json"
    preflight.snapshot(source.card, before)
    filled = _fill(source, banks=[1], patterns=[2])
    assert not filled.samples
    report = _check_preflight(filled, before)
    for pattern in (1, 2):
        slots = {row.track: row.slot for row in report.trigs if row.pattern == pattern}
        assert slots == {1: 1, 2: 2, 3: 3}


def test_preflight_accepts_filled_bank_with_percussion(source: WrittenSet) -> None:
    pool = source.card.parent / "pool"
    write_pcm_wav(pool / "perc.wav", np.arange(120, dtype=np.int16), 44100)
    rows = [*ROWS, {"class": "perc", "path": "perc.wav"}]
    before = source.card / "before.json"
    preflight.snapshot(source.card, before)
    filled = write_existing(
        source.card, source.project_dir, "FILLED", rows, pool,
        banks=[1], patterns=[1, 2], seed=51,
    )
    report = _check_preflight(filled, before)
    assert {(row.track, row.slot) for row in report.trigs} == {(1, 4), (2, 5), (3, 6), (4, 7)}
    data = (filled.project_dir / "bank01.work").read_bytes()
    for part in range(8):
        base = 585430 + part * 6331
        assert data[base + 43 : base + 47] == bytes([1] * 4)
        assert data[base + 724 : base + 744 : 5] == bytes((3, 4, 5, 6))


def test_capacity_before_mkdir(source: WrittenSet, monkeypatch: pytest.MonkeyPatch) -> None:
    _insert(source, b"".join(_slot(i) for i in range(4, 127)))

    def unexpected(*args, **kwargs):
        pytest.fail("tried to create output before capacity check")

    monkeypatch.setattr(Path, "mkdir", unexpected)
    with pytest.raises(ValueError, match="3 needed, 2 free"):
        _fill(source, banks=[2, 3])


@pytest.mark.parametrize("selection", [
    {"banks": [0]}, {"banks": [17]}, {"banks": []},
    {"banks": [1], "patterns": [-1]}, {"banks": [2], "patterns": [17]},
])
def test_bad_selection(source: WrittenSet, selection: dict) -> None:
    with pytest.raises(ValueError, match="1 to 16"):
        _fill(source, **selection)
    assert not (source.card / "FILLED").exists()


def test_paths_and_links(source: WrittenSet, tmp_path: Path) -> None:
    keep = source.card / "Keep"
    keep.mkdir()
    for dest in ("COPY", "copy", "KEEP", "../escape"):
        with pytest.raises(CardWriteError):
            _fill(source, dest, banks=[2])
    outside = tmp_path / "outside"
    outside.mkdir()
    link = source.card / "link"
    link.symlink_to(outside, target_is_directory=True)
    for project in (outside / "TEST", link / "TEST", source.card / ".." / "outside" / "TEST"):
        with pytest.raises(CardWriteError):
            write_existing(source.card, project, "NEW", ROWS, tmp_path, banks=[2], seed=51)
    (source.audio_dir / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(CardWriteError, match="symbolic link"):
        _fill(source, banks=[2])
    assert set(source.card.iterdir()) == {source.set_dir, keep, link}
    assert not list(outside.iterdir())


@pytest.mark.parametrize("damage", ["missing", "checksum", "track", "slot", "path"])
def test_bad_source(source: WrittenSet, damage: str) -> None:
    project = source.project_dir
    if damage == "missing":
        (project / "arr08.work").unlink()
    elif damage == "checksum":
        path = project / "markers.work"
        path.write_bytes(path.read_bytes()[:-2] + b"\x00\x00")
    elif damage == "track":
        _edit(project / "bank16.work", 22 + 8, 0)
    elif damage == "slot":
        _insert(source, _slot(3))
    else:
        source.project_file.write_bytes(source.project_file.read_bytes().replace(
            b"../AUDIO/kick.wav", b"../../outside.wav"
        ))
    with pytest.raises(ValueError):
        _fill(source, banks=[2])
    assert list(source.card.iterdir()) == [source.set_dir]


def test_cleanup_after_write_failure(source: WrittenSet, monkeypatch: pytest.MonkeyPatch) -> None:
    (source.card / "keep").write_bytes(b"keep")
    before = _tree(source.card)
    write = Path.write_bytes

    def fail(path: Path, data: bytes) -> int:
        if path.name == "markers.work":
            raise OSError("card full")
        return write(path, data)

    monkeypatch.setattr(Path, "write_bytes", fail)
    with pytest.raises(OSError, match="card full"):
        _fill(source, banks=[2])
    assert _tree(source.card) == before
    assert not (source.card / "FILLED").exists()


@pytest.mark.parametrize(("options", "scale"), [([], 2), (["--bars", "8"], 4)])
def test_cli(source: WrittenSet, tmp_path: Path, options: list[str], scale: int) -> None:
    index = tmp_path / "index.json"
    index.write_text(json.dumps(ROWS))
    args = [
        str(source.card), "--source", str(source.project_dir), "--dest-set", "NEW",
        "--banks", "2,3", "--patterns", "4-5,8", "--seed", "51",
        "--index", str(index), "--pool", str(tmp_path / "pool"), *options,
    ]
    assert main(args) == 0
    assert main(args) == 2
    for name in ("bank02.work", "bank03.work"):
        data = (source.card / "NEW" / "TEST" / name).read_bytes()
        assert [i for i in range(1, 17) if _pattern(data, i)[-9] == 64] == [4, 5, 8]
        assert all(_pattern(data, i)[-8] == scale for i in (4, 5, 8))


def test_four_bar_defaults(source: WrittenSet) -> None:
    # Pin all file paths and bytes for a two-pattern set and its bank 2 fill (B01, B16).
    def digest(written: WrittenSet) -> str:
        result = hashlib.sha256()
        for path, data in sorted(_tree(written.set_dir).items()):
            result.update(path.as_posix().encode())
            result.update(data)
        return result.hexdigest()

    filled = _fill(source, banks=[2], patterns=[1, 16])
    assert digest(source) == "bf990287f31b3dac5ddce3c251f6f43d8b0804f4ffc754eb3f5080a2506bbf1e"
    assert digest(filled) == "67c796572fe24dfa90fd16b076d8b785157f53bc0dbaeae3c8c16979617de2ec"


@pytest.mark.parametrize("bars", [8, 16])
def test_long_breaks_refuse_groove_before_writing(source: WrittenSet, bars: int) -> None:
    before = _tree(source.card)
    pool = source.card.parent / "pool"
    with pytest.raises(ValueError, match="groove requires bars=4"):
        write_bank(source.card, "NEW", "TEST", ROWS, pool, seed=66, count=1, bars=bars, groove=0.5)
    with pytest.raises(ValueError, match="groove requires bars=4"):
        _fill(source, banks=[1], patterns=[2], bars=bars, groove=0.5)
    original = (source.project_dir / "bank01.work").read_bytes()
    breaks = generate_phrase_bank(51, count=1, bars=bars)
    with pytest.raises(ValueError, match="groove requires bars=4"):
        fill_bank(original, [2], breaks, {0: 1, 1: 2, 2: 3}, bars=bars, groove=0.5)
    assert list(source.card.iterdir()) == [source.set_dir]
    assert _tree(source.card) == before


@pytest.mark.parametrize("groove", [0.0, 0.75])
def test_explicit_four_bars_matches_default_with_groove(source: WrittenSet, groove: float) -> None:
    pool = source.card.parent / "pool"
    options = dict(seed=39, count=2, groove=groove, groove_seed=0, micro_timing=True)
    default = write_bank(source.card, "DEFAULT", "TEST", ROWS, pool, **options)
    explicit = write_bank(source.card, "FOUR", "TEST", ROWS, pool, bars=4, **options)
    assert _tree(default.set_dir) == _tree(explicit.set_dir)

    selection = dict(
        banks=[2], patterns=[1, 16], groove=groove, groove_seed=0, micro_timing=True
    )
    filled = _fill(source, "FILLED", **selection)
    other = _fill(source, "FILLED4", bars=4, **selection)
    assert _tree(filled.set_dir) == _tree(other.set_dir)
