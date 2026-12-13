"""Pre-flight uses only synthetic sets made in the pytest temp directory."""

from pathlib import Path

import numpy as np
import pytest

from audio_factory import sha256, write_pcm_wav
from ghostbreak.generator import STYLES, generate_bank
from ghostbreak.project import WrittenSet, write_break
from ghostbreak.project.bank import (
    assign_flex,
    new_bank,
    seal_bank,
    set_amp_volume_plock,
    set_pattern_scale,
    set_sample_trig,
    velocity_to_amp_vol,
)
from ghostbreak.project.bankwrite import write_bank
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
    assert "Trig LEDs" not in output and "Flex  WAV" not in output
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
                set_amp_volume_plock(
                    bank, index, hit.track, hit.step, velocity_to_amp_vol(hit.velocity)
                )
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


_FULL = ("--patterns", "16")


def _generated(tmp_path: Path, seed: int = 103, tracks: int = 4, count: int = 16) -> WrittenSet:
    card = tmp_path / "card"
    card.mkdir()
    pool = tmp_path / "pool"
    rows = []
    for i, label in enumerate(("kick", "snare", "hat", "perc")[:tracks]):
        path = pool / label / "hit.wav"
        path.parent.mkdir(parents=True)
        write_pcm_wav(path, np.arange(480 + i, dtype=np.int16), 48000 if i == 3 else 44100)
        rows.append({"class": label, "path": path.relative_to(pool).as_posix()})
    snapshot(card, card / "before.json")
    result = write_bank(card, "SET", "BREAKS", rows, pool, seed=seed, count=count)
    snapshot(card, card / "after.json")
    return result


@pytest.mark.parametrize("style", STYLES)
def test_required_trig_tracks_across_styles(style) -> None:
    for seed in (0, 37, 39, 103):
        for pattern in generate_bank(seed, styles=[style]):
            assert {0, 1, 2} <= {hit.track for hit in pattern.hits}


@pytest.mark.parametrize("seed,tracks", [(39, 4), (40, 3), (103, 4)])
def test_full_bank_run_sheet(tmp_path, capsys, seed, tracks) -> None:
    result = _generated(tmp_path, seed, tracks)
    output = _run(result, capsys, options=_FULL)
    for slot, sample in enumerate(result.samples, 1):
        assert f"{slot:03}   {sample.pool_path.name}\n" in output
    assert len(result.samples) == tracks
    assert len(output.split("SHA-256  File\n")[1].splitlines()) == 26 + tracks
    expected = []
    for number, pattern in enumerate(generate_bank(seed), 1):
        for track in range(tracks):
            steps = [h.step for h in pattern.hits if h.track == track]
            if not steps:
                continue
            pages = []
            for start in range(0, 64, 16):
                keys = [str(step - start) for step in steps if start < step <= start + 16]
                pages.append(",".join(keys) or "-")
            expected.append(f"A{number:02}  T{track + 1}  {track + 1:03}  " + " | ".join(pages))
    assert "Page 1 | Page 2 | Page 3 | Page 4" in output
    assert [line for line in output.splitlines() if line.startswith("A")] == expected


@pytest.fixture
def full(tmp_path: Path) -> WrittenSet:
    # A01 has no percussion for this seed, but later patterns use slot 004.
    return _generated(tmp_path)


def _reseal(path: Path, data: bytearray) -> None:
    seal_bank(data)
    path.write_bytes(data)


@pytest.mark.parametrize(
    "offset,value,reason",
    [
        (16, 0, "step 1 p-lock without a sample trig"),
        (17, 1, "unexpected trigless or lock mask"),
        (25, 1, "unexpected trigless or lock mask"),
        (98 + 15, 255, "step 1 missing amp VOL lock"),
        (98 + 15, 65, "step 1 amp VOL lock 65 outside"),
        (98 + 30, 0, "step 1 unexpected additional p-lock"),
        (98 + 32 + 15, 40, "step 2 p-lock without a sample trig"),
    ],
)
def test_pattern_16_trigs_and_locks(full, capsys, offset, value, reason) -> None:
    path = full.project_dir / "bank01.work"
    data = bytearray(path.read_bytes())
    # The eight-byte mask ends at +16. The next byte is a separate mask.
    data[22 + 15 * 36_588 + 8 + offset] = value
    _reseal(path, data)
    output = _run(full, capsys, 2, options=_FULL)
    assert f"pattern 16 track 1 {reason}" in output
    assert "checksum" not in output


def test_late_pattern_lengths_and_scale(full, capsys) -> None:
    path = full.project_dir / "bank01.work"
    data = bytearray(path.read_bytes())
    set_pattern_scale(data, 10, length=32)
    set_pattern_scale(data, 13, scale=1)
    _reseal(path, data)
    output = _run(full, capsys, 2, options=_FULL)
    assert "pattern 11 expected length 64" in output
    assert "pattern 14 expected length 64, scale 0x02" in output


def test_trig_beyond_requested_length(tmp_path, capsys) -> None:
    result = _generated(tmp_path, seed=1, count=2)  # Both end on step 63.
    path = result.project_dir / "bank01.work"
    data = bytearray(path.read_bytes())
    for index in range(2):
        set_pattern_scale(data, index, length=63)
    options = ("--patterns", "2", "--steps", "63")
    _reseal(path, data)
    _run(result, capsys, options=options)
    set_sample_trig(data, 1, 0, 64)
    set_amp_volume_plock(data, 1, 0, 64, 64)
    _reseal(path, data)
    output = _run(result, capsys, 2, options=options)
    assert "pattern 2 track 1 unexpected sample trig" in output


def test_full_bank_uses_project_tempo(full, capsys) -> None:
    path = full.project_file
    setting = b"PATTERN_TEMPO_ENABLED="
    path.write_bytes(path.read_bytes().replace(setting + b"0", setting + b"1"))
    assert "expected PATTERN_TEMPO_ENABLED=0" in _run(full, capsys, 2, options=_FULL)


def test_unassigned_percussion_slot(full, capsys) -> None:
    path = full.project_dir / "bank01.work"
    data = bytearray(path.read_bytes())
    assign_flex(data, 3, 5)
    _reseal(path, data)
    output = _run(full, capsys, 2, options=_FULL)
    assert "pattern 16 track 4 unassigned Flex slot 005" in output


@pytest.mark.parametrize("damage", ["missing", "48000", "blank", "short", "start"])
def test_percussion_path_and_trim(full, capsys, damage) -> None:
    sample = full.samples[3]
    if damage == "missing":
        path = full.project_file
        text = path.read_bytes().replace(sample.project_path.encode(), b"../AUDIO/lost.wav")
        path.write_bytes(text)
    elif damage == "48000":
        write_pcm_wav(sample.pool_path, np.arange(sample.frames, dtype=np.int16), 48000)
    else:
        path = full.project_dir / "markers.work"
        data = bytearray(path.read_bytes())
        offset = 22 + 3 * 784
        start = int(damage == "start")
        end = 0 if damage == "blank" else sample.frames - int(damage == "short")
        data[offset : offset + 8] = start.to_bytes(4, "big") + end.to_bytes(4, "big")
        data[-2:] = (sum(data[16:-2]) % 65536).to_bytes(2, "big")
        path.write_bytes(data)
    failed = (1, 2) if damage == "48000" else (2,)
    output = _run(full, capsys, *failed, options=_FULL)
    reason = "PATH" if damage in ("missing", "48000") else "expected trim"
    line = next(line for line in output.splitlines() if f"slot 004 {reason}" in line)
    assert "A16" in line and "A01" not in line
    assert "checksum" not in output


@pytest.mark.parametrize("bank", ["bank01.work", "bank12.work"])
def test_full_bank_checksum(full, capsys, bank) -> None:
    path = full.project_dir / bank
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    assert f"{bank} checksum" in _run(full, capsys, 2, options=_FULL)


def test_partial_bank_unused_patterns(tmp_path, capsys) -> None:
    result = _generated(tmp_path, count=5)
    options = ("--patterns", "5")
    _run(result, capsys, options=options)
    for bank in ("bank01.work", "bank16.work"):
        path = result.project_dir / bank
        data = bytearray(path.read_bytes())
        set_sample_trig(data, 5, 0, 1)
        set_amp_volume_plock(data, 6, 3, 16, 64)
        _reseal(path, data)
    output = _run(result, capsys, 2, options=options)
    for bank in ("bank01.work", "bank16.work"):
        assert f"{bank} - pattern 6 track 1 unexpected sample trig" in output
        assert f"{bank} - pattern 7 track 4 step 16 p-lock without a sample trig" in output
