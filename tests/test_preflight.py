"""Pre-flight uses only synthetic sets made in the pytest temp directory."""

from pathlib import Path

import numpy as np
import pytest

from audio_factory import sha256, write_pcm_wav
from ghostbreak.generator import generate_bank
from ghostbreak.project import WrittenSet, write_break
from ghostbreak.project.bank import (
    assign_flex,
    new_bank,
    seal_bank,
    set_pattern_scale,
    set_sample_trig,
)
from ghostbreak.project.preflight import check_set, main, snapshot


@pytest.fixture
def written(tmp_path: Path) -> WrittenSet:
    card = tmp_path / "card"
    card.mkdir()
    sources = []
    for i, name in enumerate(("Low drum.wav", "Mid.wav", "High.wav")):
        path = tmp_path / name
        write_pcm_wav(path, np.arange(120 + i, dtype=np.int16), 44100)
        sources.append(path)
    assert main([str(card), "--snapshot", str(card / "before.json")]) == 0
    result = write_break(card, "SET", "BREAK", *sources)
    assert main([str(card), "--snapshot", str(card / "after.json")]) == 0
    return result


def _args(written: WrittenSet) -> list[str]:
    return [
        str(written.set_dir),
        "--parent-listing-before", str(written.card / "before.json"),
        "--parent-listing-after", str(written.card / "after.json"),
    ]


def _run(written: WrittenSet, capsys, *failed: int, options=()) -> str:
    assert main([*_args(written), *options]) == int(bool(failed))
    output = capsys.readouterr().out
    for point in (1, 2, 3):
        status = "FAIL" if point in failed else "PASS"
        assert f"{status} {point} " in output
    return output


def test_writer_passes_and_hashes_every_file(written, capsys) -> None:
    def table():
        return sorted(
            f"{sha256(path)}  {path.relative_to(written.set_dir).as_posix()}"
            for path in written.set_dir.rglob("*") if path.is_file()
        )

    original = table()
    assert len(original) == 29
    output = _run(written, capsys)
    assert sorted(output.split("SHA-256  File\n")[1].splitlines()) == original == table()


@pytest.mark.parametrize("name", ["bank16.work", "markers.work", "arr08.work"])
@pytest.mark.parametrize("offset,reason", [(4, "header"), (21, "version"), (-1, "checksum")])
def test_binary_corruption(written, capsys, name, offset, reason) -> None:
    path = written.project_dir / name
    data = bytearray(path.read_bytes())
    data[offset] ^= 1
    path.write_bytes(data)
    output = _run(written, capsys, 2)
    assert any(name in line and reason in line for line in output.splitlines())


@pytest.mark.parametrize(
    "old,new,reason",
    [
        (b"\r\n", b"\n", "CRLF"),
        (b"../AUDIO/", b"..\\AUDIO\\", "backslash"),
        (b"../AUDIO/Low drum.wav", b"../../Low drum.wav", "PATH"),
        (b"../AUDIO/Low drum.wav", b"", "PATH"),
        (b"VERSION=19", b"VERSION=18", "VERSION=19"),
        (b"TEMPOx24=3960", b"TEMPOx24=2880", "TEMPOx24"),
    ],
)
def test_project_text(written, capsys, old, new, reason) -> None:
    path = written.project_file
    path.write_bytes(path.read_bytes().replace(old, new))
    assert reason in _run(written, capsys, 2)


@pytest.mark.parametrize("damage", ["missing", "48000", "link"])
def test_wav_is_checked_in_pool_and_by_slot(written, capsys, damage) -> None:
    copy = written.samples[0].pool_path
    if damage == "48000":
        write_pcm_wav(copy, np.zeros(120, dtype=np.int16), 48000)
    else:
        copy.unlink()
        if damage == "link":
            copy.symlink_to(written.card.parent / copy.name)
    output = _run(written, capsys, 1, 2)
    assert "slot 001 PATH" in output
    if damage == "48000":
        assert "48000 Hz" in output
    if damage == "link":
        assert "link or special file" in output
        assert "AUDIO/Low drum.wav" not in output.split("SHA-256  File\n")[1]


def test_unreferenced_audio_and_strd_are_checked_and_hashed(written, capsys) -> None:
    extra = written.project_dir / "bank01.strd"
    extra.write_bytes(b"unexpected")
    write_pcm_wav(written.audio_dir / "extra.wav", np.zeros(80, dtype=np.int16), 48000)
    output = _run(written, capsys, 1)
    assert "unexpected BREAK/bank01.strd" in output
    assert "48000 Hz" in output
    assert f"{sha256(extra)}  BREAK/bank01.strd" in output


def test_missing_work_and_truncated_bank(written, capsys) -> None:
    (written.project_dir / "arr03.work").unlink()
    (written.project_dir / "bank01.work").write_bytes(b"FORM")
    output = _run(written, capsys, 1, 2)
    assert "missing BREAK/arr03.work" in output
    assert "expected 636113 bytes" in output


@pytest.mark.parametrize(
    "offset,reason",
    [
        (22 + 0x8EE3, "length 64"),
        (22 + 8 + 89, "length 64"),
        (22 + 18_712 + 50, "scale"),
        (22 + 8 + 9, "trigs"),
        (585_430 + 0x2D4, "Flex slots differ"),
        (22 + 15 * 36_588 + 0x8EEA, "pattern 16 expected 165 BPM"),
    ],
)
def test_bank_with_valid_checksum_but_wrong_layout(written, capsys, offset, reason) -> None:
    path = written.project_dir / "bank01.work"
    data = bytearray(path.read_bytes())
    data[offset] ^= 1
    seal_bank(data)
    path.write_bytes(data)
    output = _run(written, capsys, 2)
    assert reason in output
    assert "checksum" not in output


def test_blank_trim_with_valid_checksum(written, capsys) -> None:
    path = written.project_dir / "markers.work"
    data = bytearray(path.read_bytes())
    data[26:30] = bytes(4)
    data[-2:] = (sum(data[16:-2]) % 65536).to_bytes(2, "big")
    path.write_bytes(data)
    assert "slot 001 expected trim" in _run(written, capsys, 2)


def test_all_sixteen_generated_patterns(written, capsys) -> None:
    path = written.project_dir / "bank01.work"
    bank = new_bank(165, sealed=False)
    for track in range(3):
        assign_flex(bank, track, track + 1)
    for index, pattern in enumerate(generate_bank(seed=32)):
        set_pattern_scale(bank, index, length=pattern.steps)
        for hit in pattern.hits:
            if hit.track < 3:
                set_sample_trig(bank, index, hit.track, hit.step)
    seal_bank(bank)
    path.write_bytes(bank)
    options = ("--patterns", "16")
    _run(written, capsys, options=options)
    set_sample_trig(bank, 15, 3, 64)
    seal_bank(bank)
    path.write_bytes(bank)
    assert "pattern 16 track 4 missing Flex" in _run(written, capsys, 2, options=options)


def test_modwerk_and_other_expectations(tmp_path, capsys) -> None:
    card = tmp_path / "card"
    card.mkdir()
    source = tmp_path / "tone.wav"
    write_pcm_wav(source, np.zeros((480, 2), dtype=np.int32), 48000)
    snapshot(card, card / "before.json")
    result = write_break(
        card, "SET", "BREAK", source, source, source, bpm=124, os_version="R0178  MW 0.8.5"
    )
    path = result.project_dir / "bank01.work"
    bank = new_bank(124, sealed=False)
    set_pattern_scale(bank, 0, length=32)
    for track in range(3):
        assign_flex(bank, track, track + 1)
        set_sample_trig(bank, 0, track, 32)
    seal_bank(bank)
    path.write_bytes(bank)
    snapshot(card, card / "after.json")
    _run(result, capsys, options=("--steps", "32", "--bpm", "124"))
    set_sample_trig(bank, 0, 0, 33)
    seal_bank(bank)
    path.write_bytes(bank)
    output = _run(result, capsys, 2, options=("--steps", "32", "--bpm", "124"))
    assert "unexpected sample trig" in output


def test_sibling_added_between_snapshots(written, capsys) -> None:
    (written.card.parent / "extra.txt").write_text("outside")
    snapshot(written.card, written.card / "changed.json")
    args = _args(written)
    args[-1] = str(written.card / "changed.json")
    assert main(args) == 1
    output = capsys.readouterr().out
    assert "PASS 1" in output and "PASS 2" in output and "FAIL 3" in output
    assert "parent listing changed" in output


def test_no_false_pass_without_two_listings(written, capsys) -> None:
    report = check_set(written.set_dir)
    assert not report.passed and report.parent
    before = written.card / "before.json"
    assert main([str(written.card), "--snapshot", str(before)]) != 0
    assert main([*_args(written)[:-1], str(before)]) != 0
    assert "FAIL 3" in capsys.readouterr().out
