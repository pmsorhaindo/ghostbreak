"""Read back generated banks and synthetic pool copies from temporary sets."""

from __future__ import annotations

import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.generator import Break, generate_bank
from ghostbreak.project.bank import new_bank
from ghostbreak.project.bankwrite import plan_grouped_kits, write_bank
from ghostbreak.project.card import CardWriteError, WrittenSet, write_break
from ghostbreak.samples.selection import select_samples

from audio_factory import sha256, write_float32_wav, write_pcm_wav


def _rows(choices: int = 1) -> list[dict[str, str]]:
    return [
        {"class": label, "path": f"{label}/{i}/hit.wav"}
        for label in ("kick", "snare", "hat", "perc")
        for i in range(choices)
    ]


def _library(root: Path, rows: list[dict[str, str]]) -> None:
    for index, row in enumerate(rows):
        path = root / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if row["class"] == "kick":
            write_float32_wav(path, np.linspace(0, 0.1, 480 + index), 48000)
        else:
            write_pcm_wav(path, np.arange(240 + index, dtype=np.int16), 44100)


def _tree(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _check_pattern(data: bytes, pattern: Break, tracks: int, bpm: int) -> tuple[int, ...]:
    # Check the whole tail, including the unchanged bytes before the tempo.
    assert data[-12:-2] == bytes.fromhex("00400240020000000000")
    assert int.from_bytes(data[-2:], "big") == bpm * 24
    masks = []
    for track in range(8):
        audio = 8 + track * 2338
        midi = 18712 + track * 2233
        assert data[audio + 89 : audio + 91] == b"\x40\x02"
        assert data[midi + 49 : midi + 51] == b"\x40\x02"
        hits = {h.step: h.velocity for h in pattern.hits if h.track == track and track < tracks}
        mask = int.from_bytes(data[audio + 9 : audio + 17], "big")
        assert mask == sum(1 << (step - 1) for step in hits)
        masks.append(mask)
        locks = bytearray(b"\xff" * (64 * 32))
        for step, velocity in hits.items():
            locks[(step - 1) * 32 + 15] = (velocity * 64 + 63) // 127
        assert data[audio + 98 : audio + 98 + len(locks)] == locks
    return tuple(masks)


@pytest.mark.parametrize(("count", "tracks"), [(16, 4), (5, 3)])
def test_generated_bank(tmp_path: Path, count: int, tracks: int) -> None:
    card = tmp_path / "card"
    card.mkdir()
    root = tmp_path / "library"
    rows = _rows(4)[: tracks * 4]
    _library(root, rows)
    before = _tree(root)
    seed, bpm = 103, 148
    patterns = generate_bank(seed, count)
    if count == 16:
        assert not any(h.track == 3 for h in patterns[0].hits)
    representative = next(p for p in patterns if any(h.track == 3 for h in p.hits))
    first = write_bank(card, "A", "BREAKS", rows, root, seed=seed, count=count, bpm=bpm)
    second = write_bank(
        card, "B", "BREAKS", reversed(rows), root, seed=seed, count=count, bpm=bpm
    )
    assert _tree(first.set_dir) == _tree(second.set_dir)
    assert _tree(root) == before

    project = first.project_dir
    assert set(first.set_dir.iterdir()) == {first.audio_dir, project}
    text = first.project_file.read_bytes()
    assert b"OS_VERSION=R0178  MW 0.8.5\r\n" in text
    assert text.count(b"TEMPOx24=") == 1
    assert f"TEMPOx24={bpm * 24}\r\n".encode() in text
    assert b"PATTERN_TEMPO_ENABLED=0\r\n" in text

    bank = (project / "bank01.work").read_bytes()
    empty = bytes(new_bank(bpm))
    rhythms = set()
    for index, pattern in enumerate(patterns):
        start = 22 + index * 36588
        rhythms.add(_check_pattern(bank[start : start + 36588], pattern, tracks, bpm))
    assert len(rhythms) == count
    unused = slice(22 + count * 36588, 585430)
    assert bank[unused] == empty[unused]
    for part in range(8):
        base = 585430 + part * 6331
        assert bank[base + 43 : base + 51] == bytes([1] * tracks + [0] * (8 - tracks))
        for track in range(tracks):
            assert bank[base + 0x2D3 + track * 5 + 1] == track

    (expected,) = select_samples([representative], rows, seed=seed)
    assert len(expected) == tracks
    _check_kit(first, root, expected)
    _check_files(first, empty)


def _check_kit(written: WrittenSet, root: Path, expected: tuple[Path, ...]) -> None:
    # Only one kit goes to disk, even with multiple choices per class.
    text = written.project_file.read_bytes()
    assert len(written.samples) == len(expected) == text.count(b"PATH=../AUDIO/")
    assert set(written.audio_dir.iterdir()) == {s.pool_path for s in written.samples}
    markers = (written.project_dir / "markers.work").read_bytes()
    for index, sample in enumerate(written.samples):
        assert sample.source_sha256 == sha256(root / expected[index])
        path = f"../AUDIO/{sample.pool_path.name}"
        assert f"SLOT={index + 1:03d}\r\nPATH={path}\r\n".encode() in text
        with wave.open(str(sample.pool_path), "rb") as wav:
            assert wav.getframerate() == 44100
            offset = 22 + 784 * index + 4
            assert int.from_bytes(markers[offset : offset + 4], "big") == wav.getnframes()
    assert not any(markers[22 + 784 * len(expected) : -2])


def _check_files(written: WrittenSet, empty: bytes) -> None:
    project = written.project_dir
    assert len(list(project.iterdir())) == 26
    for number in range(1, 17):
        data = (project / f"bank{number:02d}.work").read_bytes()
        if number > 1:
            assert data == empty
        assert int.from_bytes(data[-2:], "big") == sum(data[20:-2]) & 0xFFFF
        assert written.bank_checksums[number - 1] == int.from_bytes(data[-2:], "big")
    for name in ["markers", *(f"arr{i:02d}" for i in range(1, 9))]:
        data = (project / f"{name}.work").read_bytes()
        assert int.from_bytes(data[-2:], "big") == sum(data[16:-2]) & 0xFFFF


def test_fresh_bank_saved_parts_match_working_parts(tmp_path: Path) -> None:
    root = tmp_path / "library"
    rows = _rows()
    _library(root, rows)
    written = write_bank(tmp_path, "NEW", "BREAKS", rows, root, seed=39)
    data = (written.project_dir / "bank01.work").read_bytes()
    for part in range(4):
        working = 585430 + part * 6331
        saved = working + 4 * 6331
        assert data[working : working + 6331] == data[saved : saved + 6331]


def test_grouped_plan_selects_once_per_four_and_reuses_slots() -> None:
    perc = generate_bank(37, count=2)[1]
    assert any(h.track == 3 for h in perc.hits)
    plain = replace(perc, hits=tuple(h for h in perc.hits if h.track != 3))
    patterns = [plain] * 3 + [perc] + [plain] * 4 + [perc] * 8
    rows = _rows(4)[:4] + _rows()[1:]  # Four kicks, one of each other class.
    plan = plan_grouped_kits(patterns, rows, seed=39)
    assert plan == plan_grouped_kits(patterns, reversed(rows), seed=39)
    assert plan.kits == ((1, 2, 3, 4), (5, 2, 3), (6, 2, 3, 4), (7, 2, 3, 4))
    assert len(set(plan.sources)) == len(plan.sources) == 7
    expected = select_samples([perc, plain, perc, perc], rows, seed=39)
    for kit, paths in zip(plan.kits, expected, strict=True):
        assert tuple(plan.sources[slot - 1] for slot in kit) == paths
    partial = plan_grouped_kits(patterns[:9], rows, seed=39)
    assert partial.kits == plan.kits[:3]
    assert partial.sources == plan.sources[:6]


@pytest.mark.parametrize("options", [{}, {"bpm": 132, "os_version": "R0178  MW 0.8.5"}])
def test_one_break_matches_milestone_file_for_file(tmp_path: Path, options: dict) -> None:
    root = tmp_path / "library"
    rows = _rows()
    _library(root, rows)
    sources = [root / row["path"] for row in rows[:3]]
    old = write_break(tmp_path, "OLD", "BREAK", *sources, **options)
    new = write_bank(tmp_path, "NEW", "BREAK", rows, root, seed=39, count=1, **options)
    assert _tree(new.set_dir) == _tree(old.set_dir)


def test_refuse_existing_set_and_clean_up_failed_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "library"
    rows = _rows()
    _library(root, rows)
    card = tmp_path / "card"
    existing = card / "keep"
    existing.mkdir(parents=True)
    (existing / "notes").write_bytes(b"keep")
    with pytest.raises(CardWriteError, match="refusing"):
        write_bank(card, "KEEP", "BREAKS", rows, root, seed=39)
    with pytest.raises(CardWriteError):
        write_bank(card, "../escape", "BREAKS", rows, root, seed=39)

    write = Path.write_bytes

    def fail_late(path: Path, data: bytes) -> int:
        if path.name == "markers.work":
            raise OSError("card full")
        return write(path, data)

    monkeypatch.setattr(Path, "write_bytes", fail_late)
    with pytest.raises(OSError, match="card full"):
        write_bank(card, "NEW", "BREAKS", rows, root, seed=39)
    assert list(card.iterdir()) == [existing]
    assert _tree(existing) == {Path("notes"): b"keep"}
