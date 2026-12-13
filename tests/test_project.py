"""Bank, project text, and card writer. Fixtures are generated, not copied."""

from __future__ import annotations

import hashlib
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.project.bank import (
    assign_flex,
    blank_arrangement,
    blank_markers,
    flex_markers,
    new_bank,
    seal_bank,
    set_amp_volume_plock,
    velocity_to_amp_vol,
    set_four_bar_scale,
    set_sample_trig,
)
from ghostbreak.project.breakbeat import four_bar_break
from ghostbreak.project.card import CardWriteError, write_break
from ghostbreak.project.cli import main
from ghostbreak.project.project_text import DEFAULT_OS_VERSION, FlexSlot, project_text

from audio_factory import sha256, sine, write_float32_wav, write_pcm_wav

BANK_SHA = "5e073a5435039df19d77249b42f80de6704b532febec008c34f96c05ce9e6312"
PROJECT_SHA = "3d27478a8d02417d71120121ae2055fa92a28f0f7c6ec2fa6332a794c39771b4"
MARKERS_SHA = "b7e0bba96b79c7851653891fa64fb1cea9746df47a5dbfc0ecc0397a5f4e7bf3"
ARRANGEMENT_SHA = "e21ee32c5571a9c0b8c89cf3877fc1fae20dce25c158e0d6dfc6cb90a165a80c"

PATTERN_SIZE = 36_588
PATTERN_BASE = 22
AUDIO_TRACK_SIZE = 2_338
PART_BASE = 585_430
PART_SIZE = 6_331


def _sum16(data: bytes, start: int) -> int:
    """Independent of the writer: wrapping u16 over data[start:-2]."""

    total = 0
    for value in data[start:-2]:
        total = (total + value) & 0xFFFF
    return total


def _wav(path: Path, frequency: float) -> None:
    pcm = (sine(44100, frequency, 0.02, 0.4) * 32767).astype(np.int16)
    write_pcm_wav(path, pcm, 44100)


def test_default_bank_length_header_and_checksum() -> None:
    bank = bytes(new_bank(120))
    assert len(bank) == 636_113
    assert bank[:4] == b"FORM"
    assert bank[8:16] == b"DPS1BANK"
    assert bank[21] == 0x17
    assert _sum16(bank, 20) == (bank[-2] << 8) | bank[-1]
    assert bank[PATTERN_BASE : PATTERN_BASE + 4] == b"PTRN"
    assert bank[PATTERN_BASE + 8 : PATTERN_BASE + 12] == b"TRAC"


def test_checksum_follows_a_mutation() -> None:
    bank = bytearray(new_bank(165))
    bank[100] ^= 0x01
    seal_bank(bank)
    assert _sum16(bytes(bank), 20) == (bank[-2] << 8) | bank[-1]
    assert len(bank) == 636_113


def test_tempo_165_changes_only_the_pattern_words() -> None:
    slow = bytes(new_bank(120))
    fast = bytes(new_bank(165))
    diffs = [index for index in range(len(slow) - 2) if slow[index] != fast[index]]
    assert diffs == [22 + pattern * PATTERN_SIZE + 0x8EEA + byte for pattern in range(16) for byte in (0, 1)]
    assert fast[22 + 0x8EEA : 22 + 0x8EEC] == bytes.fromhex("0f78")
    assert _sum16(fast, 20) == (fast[-2] << 8) | fast[-1]


def test_four_bar_scale_is_64_steps_at_1x_on_one_pattern() -> None:
    bank = new_bank(165, sealed=False)
    set_four_bar_scale(bank, 0)
    base = PATTERN_BASE
    assert bank[base + 0x8EE1] == 0x40
    assert bank[base + 0x8EE2] == 0x02
    assert bank[base + 0x8EE3] == 0x40
    assert bank[base + 0x8EE4] == 0x02
    track = base + 8
    assert bank[track + 89] == 0x40
    assert bank[track + 90] == 0x02
    midi = base + 18_712
    assert bank[midi + 49] == 0x40
    assert bank[midi + 50] == 0x02
    other = base + PATTERN_SIZE
    assert bank[other + 0x8EE1] == 0x10
    assert bank[other + 8 + 89] == 0x10


def test_trig_bits_and_only_the_volume_plock() -> None:
    bank = new_bank(165, sealed=False)
    set_sample_trig(bank, 0, 0, 1)
    set_sample_trig(bank, 0, 0, 16)
    set_sample_trig(bank, 0, 0, 64)
    set_amp_volume_plock(bank, 0, 0, 1, 120)
    track = PATTERN_BASE + 8
    mask = bank[track + 9 : track + 17]
    # Step 1 is bit 0 of mask byte 7. Step 16 is bit 7 of byte 6. Step 64 is bit 7 of byte 0.
    assert mask[7] == 0x01
    assert mask[6] == 0x80
    assert mask[0] == 0x80
    assert mask[1:6] == bytes(5)
    record = bank[track + 98 : track + 98 + 32]
    assert record[15] == 120
    assert all(record[index] == 0xFF for index in range(32) if index != 15)
    untouched = bank[track + 98 + 32 : track + 98 + 64]
    assert untouched == b"\xff" * 32
    assert bank[track + 2210 : track + 2338] == bytes(128)
    assert bank[track + 17 : track + 25] == bytes(8)
    assert bank[track + 25 : track + 33] == bytes(8)


def test_flex_assignment_is_on_every_part_copy() -> None:
    bank = new_bank(120, sealed=False)
    assign_flex(bank, 0, 1)
    assign_flex(bank, 1, 2)
    assign_flex(bank, 2, 3)
    for part in range(8):
        base = PART_BASE + part * PART_SIZE
        assert bank[base + 0x2B : base + 0x2B + 8] == bytes([1, 1, 1, 0, 0, 0, 0, 0])
        slots = bank[base + 0x2D3 : base + 0x2D3 + 15]
        assert slots[0:5] == bytes([0, 0, 0, 0, 0x80])
        assert slots[5:10] == bytes([1, 1, 0, 0, 0x81])
        assert slots[10:15] == bytes([2, 2, 0, 0, 0x82])
        assert bank[base + 8] == part % 4


def test_part_names_and_blank_siblings() -> None:
    bank = bytes(new_bank(120))
    tail = bank[636_078:-2]
    assert tail[:5] == bytes(5)
    assert tail[5:12] == b"ONE\x00\x00\x00\x00"
    assert tail[12:19] == b"TWO\x00\x00\x00\x00"
    assert tail[19:26] == b"THREE\x00\x00"
    assert tail[26:33] == b"FOUR\x00\x00\x00"
    markers = blank_markers()
    arrangement = blank_arrangement()
    assert len(markers) == 207_000
    assert markers[8:16] == b"DPS1SAMP"
    assert markers[21] == 4
    assert _sum16(markers, 16) == 0x0004
    assert markers[-2:] == b"\x00\x04"
    assert len(arrangement) == 11_336
    assert arrangement[8:16] == b"DPS1ARRA"
    assert arrangement[21] == 6
    assert _sum16(arrangement, 16) == 0x0006


def test_flex_markers_change_only_trim_ends_and_checksum() -> None:
    blank = blank_markers()
    assert flex_markers([]) == blank
    assignments = [(3, 0x01020304), (1, 1), (128, 0xFFFFFFFF), (2, 0xABCD)]
    markers = flex_markers(assignments)
    assert isinstance(markers, bytes)
    assert len(markers) == 207_000
    assert markers[:22] == b"FORM" + bytes(4) + b"DPS1SAMP" + bytes(5) + b"\x04"

    offsets = {1: 0x1A, 2: 0x32A, 3: 0x63A, 128: 0x1850A}
    expected = bytearray(blank)
    for slot, frames in assignments:
        offset = offsets[slot]
        assert offset == 22 + 784 * (slot - 1) + 4
        expected[offset : offset + 4] = frames.to_bytes(4, "big")
    assert markers[:-2] == expected[:-2]
    assert markers[-2:] == _sum16(markers, 16).to_bytes(2, "big")


def test_markers_checksum_wraps() -> None:
    markers = flex_markers((slot, 0xFFFFFFFF - slot) for slot in range(1, 129))
    total = sum(markers[16:-2])
    assert total > 0xFFFF
    assert markers[-2:] == (total & 0xFFFF).to_bytes(2, "big")


@pytest.mark.parametrize("invalid", [True, False, 1.0, "1", None])
def test_markers_require_integer_slots_and_frames(invalid) -> None:
    with pytest.raises(TypeError):
        flex_markers([(invalid, 100)])
    with pytest.raises(TypeError):
        flex_markers([(1, invalid)])


@pytest.mark.parametrize("pair", [(0, 1), (129, 1), (1, 0), (1, -1), (1, 2**32)])
def test_markers_reject_out_of_range_values(pair) -> None:
    with pytest.raises(ValueError):
        flex_markers([pair])


def test_markers_reject_duplicate_slots() -> None:
    with pytest.raises(ValueError):
        flex_markers([(2, 200), (1, 300), (2, 400)])


def test_project_text_is_crlf_and_version_19() -> None:
    text = project_text(
        bpm=165,
        flex_slots=(
            FlexSlot(1, "../AUDIO/kick.wav"),
            FlexSlot(2, "../AUDIO/snare.wav"),
            FlexSlot(3, "../AUDIO/hat.wav"),
        ),
    )
    assert b"\n" not in text.replace(b"\r\n", b"")
    assert b"VERSION=19\r\n" in text
    assert b"OS_VERSION=" + DEFAULT_OS_VERSION.encode("ascii") + b"\r\n" in text
    assert b"TEMPOx24=3960\r\n" in text
    assert b"PATH=../AUDIO/kick.wav\r\n" in text
    assert b"\\" not in text
    assert b"TRACK=0\r\n" in text
    assert text.endswith(b"############################\r\n\r\n")
    # Assigned slots are zero-padded and sit before the recorder slots.
    assert text.find(b"SLOT=001\r\n") < text.find(b"SLOT=129\r\n")
    assigned = text.split(b"SLOT=129\r\n", 1)[0]
    assert b"TSMODE=0\r\n" in assigned
    assert b"GAIN=48\r\n" in assigned
    assert b"TSMODE=2\r\n" not in assigned
    recorders = text.split(b"SLOT=129\r\n", 1)[1]
    assert b"TSMODE=2\r\n" in recorders
    assert b"GAIN=72\r\n" in recorders
    with pytest.raises(ValueError):
        project_text(bpm=165, flex_slots=(FlexSlot(1, r"..\AUDIO\kick.wav"),))
    with pytest.raises(ValueError):
        project_text(bpm=165, flex_slots=(FlexSlot(1, "../AUDIO/../../kick.wav"),))
    with pytest.raises(ValueError):
        project_text(bpm=165, flex_slots=(FlexSlot(1, "../AUDIO/kïck.wav"),))
    with pytest.raises(TypeError):
        project_text(bpm=165, flex_slots=(FlexSlot(True, "../AUDIO/kick.wav"),))


def test_os_version_is_configurable() -> None:
    stamped = project_text(bpm=120, os_version="R9999 TEST")
    assert b"OS_VERSION=R9999 TEST\r\n" in stamped
    with pytest.raises(ValueError):
        project_text(bpm=120, os_version="bad\r\nVERSION=1")


def test_break_is_four_bars_of_the_cell() -> None:
    kicks = {1: 120, 3: 80, 8: 110, 11: 100, 14: 70}
    snares = {5: 127, 13: 110, 15: 48}
    hats = {1: 90, 3: 55, 5: 80, 7: 48, 9: 88, 11: 52, 13: 78, 15: 44}
    expected: list[tuple[int, int, int]] = []
    for bar in range(4):
        for step, velocity in kicks.items():
            if bar == 3 and step == 1:
                velocity = 127
            expected.append((0, bar * 16 + step, velocity))
        expected.extend((1, bar * 16 + step, velocity) for step, velocity in snares.items())
        expected.extend((2, bar * 16 + step, velocity) for step, velocity in hats.items())
    assert [(hit.track, hit.step, hit.velocity) for hit in four_bar_break()] == expected


def test_written_break_bank_has_those_trigs_and_nothing_else() -> None:
    bank = new_bank(165, sealed=False)
    set_four_bar_scale(bank, 0)
    for hit in four_bar_break():
        set_sample_trig(bank, 0, hit.track, hit.step)
        set_amp_volume_plock(bank, 0, hit.track, hit.step, velocity_to_amp_vol(hit.velocity))
    for track in range(3):
        base = PATTERN_BASE + 8 + track * AUDIO_TRACK_SIZE
        steps = {hit.step for hit in four_bar_break() if hit.track == track}
        for step in range(1, 65):
            group = (step - 1) // 8
            bit = (step - 1) % 8
            pressed = (bank[base + 9 + (7 - group)] & (1 << bit)) != 0
            assert pressed is (step in steps)
            record = bank[base + 98 + (step - 1) * 32 : base + 98 + step * 32]
            if step in steps:
                velocity = next(hit.velocity for hit in four_bar_break() if hit.track == track and hit.step == step)
                assert record[15] == velocity_to_amp_vol(velocity)
                assert record[15] <= 64
                assert all(record[index] == 0xFF for index in range(32) if index != 15)
            else:
                assert record == b"\xff" * 32
        assert bank[base + 2210 : base + 2338] == bytes(128)
    # Tracks 3–7 and pattern 2 stay empty of sample trigs.
    quiet = PATTERN_BASE + 8 + 3 * AUDIO_TRACK_SIZE
    assert bank[quiet + 9 : quiet + 17] == bytes(8)
    second = PATTERN_BASE + PATTERN_SIZE + 8
    assert bank[second + 9 : second + 17] == bytes(8)


@pytest.mark.parametrize(
    ("build", "digest"),
    [
        (lambda: bytes(new_bank(120)), BANK_SHA),
        (lambda: project_text(bpm=120, selected_track=5), PROJECT_SHA),
        (blank_markers, MARKERS_SHA),
        (blank_arrangement, ARRANGEMENT_SHA),
    ],
)
def test_defaults_match_reference_digests(build, digest: str) -> None:
    assert hashlib.sha256(build()).hexdigest() == digest


def test_writer_source_does_not_embed_a_golden_checksum() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "ghostbreak" / "project"
    blob = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py")).lower()
    assert "98fb" not in blob
    assert "999c" not in blob


def test_cli_writes_a_new_set_and_leaves_sources_alone(tmp_path: Path) -> None:
    card = tmp_path / "card"
    card.mkdir()
    kick, snare, hat = (tmp_path / name for name in ("kick.wav", "snare.wav", "hat.wav"))
    _wav(kick, 60)
    _wav(snare, 180)
    _wav(hat, 4000)
    before = {path: sha256(path) for path in (kick, snare, hat)}
    code = main(
        [
            str(card),
            "--set",
            "GHOST",
            "--project",
            "BREAK",
            "--kick",
            str(kick),
            "--snare",
            str(snare),
            "--hat",
            str(hat),
            "--bpm",
            "165",
            "--os-version",
            "R9999 TEST",
        ]
    )
    assert code == 0
    project = card / "GHOST" / "BREAK"
    names = sorted(path.name for path in project.iterdir())
    expected = (
        ["project.work"]
        + [f"arr{number:02d}.work" for number in range(1, 9)]
        + [f"bank{number:02d}.work" for number in range(1, 17)]
        + ["markers.work"]
    )
    assert names == sorted(expected)
    text = (project / "project.work").read_bytes()
    assert b"\n" not in text.replace(b"\r\n", b"")
    assert b"OS_VERSION=R9999 TEST\r\n" in text
    assert b"TEMPOx24=3960\r\n" in text
    assert b"TRACK=0\r\n" in text
    assert b"SLOT=001\r\n" in text
    assert b"GAIN=48\r\n" in text
    assert b"TSMODE=0\r\n" in text
    assert b"PATH=../AUDIO/kick.wav\r\n" in text
    assert b"PATH=../AUDIO/snare.wav\r\n" in text
    assert b"PATH=../AUDIO/hat.wav\r\n" in text
    bank = (project / "bank01.work").read_bytes()
    assert len(bank) == 636_113
    assert _sum16(bank, 20) == (bank[-2] << 8) | bank[-1]
    assert (project / "bank02.work").read_bytes() == bytes(new_bank(165))
    assert (project / "bank02.work").read_bytes() != bank
    assert {sha256(path) for path in (kick, snare, hat)} == set(before.values())
    for path, digest in before.items():
        assert sha256(path) == digest
    audio = sorted(path.name for path in (card / "GHOST" / "AUDIO").iterdir())
    assert audio == ["hat.wav", "kick.wav", "snare.wav"]


def test_refuses_an_existing_set_without_touching_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    card = tmp_path / "card"
    existing = card / "GHOST"
    existing.mkdir(parents=True)
    sentinel = existing / "keep.txt"
    sentinel.write_text("stay")
    kick = tmp_path / "kick.wav"
    _wav(kick, 60)
    code = main(
        [
            str(card),
            "--set",
            "GHOST",
            "--project",
            "BREAK",
            "--kick",
            str(kick),
            "--snare",
            str(kick),
            "--hat",
            str(kick),
        ]
    )
    assert code == 2
    assert sentinel.read_text() == "stay"
    assert list(existing.iterdir()) == [sentinel]
    assert "refusing" in capsys.readouterr().err


def test_refuses_a_case_variant_of_an_existing_set(tmp_path: Path) -> None:
    card = tmp_path / "card"
    (card / "ghost").mkdir(parents=True)
    kick = tmp_path / "kick.wav"
    _wav(kick, 60)
    with pytest.raises(CardWriteError):
        write_break(card, "GHOST", "BREAK", kick, kick, kick)
    assert [path.name for path in card.iterdir()] == ["ghost"]


def test_refuses_a_fat32_illegal_set_name(tmp_path: Path) -> None:
    card = tmp_path / "card"
    card.mkdir()
    kick = tmp_path / "kick.wav"
    _wav(kick, 60)
    for name in ("GHOST:1", "GHOST.", "ghost*", "göste"):
        with pytest.raises(CardWriteError):
            write_break(card, name, "BREAK", kick, kick, kick)
    assert list(card.iterdir()) == []


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("rate", [44100, 48000])
def test_two_milestone_writes_are_byte_identical(tmp_path: Path, rate: int) -> None:
    """Check full-length Flex playback ranges for copied and resampled WAVs."""

    names = ("Low tone.wav", "Mid_tone.wav", "High - tone.wav")
    # At 48 kHz, 959 * 147 / 160 is just over 881, so only rounding up gives 882.
    input_frames = (959, 1440, 1920)
    pool = tmp_path / "pool" / "AUDIO"
    pool.mkdir(parents=True)
    sources = []
    for index, name in enumerate(names):
        path = pool / name
        tone = sine(rate, 55 + index * 30, input_frames[index] / rate, 0.25, channels=2)
        if rate == 44100:
            write_pcm_wav(path, (tone * 8_388_607).astype(np.int32), rate)
        else:
            write_float32_wav(path, tone, rate)
        sources.append(path)

    def once(label: str) -> Path:
        card = tmp_path / label
        card.mkdir()
        return write_break(card, "GHOSTBREAK", "BREAK", *sources).set_dir

    written = once("card-a")
    first = _tree(written)
    assert first == _tree(once("card-b"))
    assert set(first) >= {
        "BREAK/project.work",
        "BREAK/bank01.work",
        "BREAK/markers.work",
        "BREAK/arr01.work",
    }
    text = first["BREAK/project.work"]
    markers = first["BREAK/markers.work"]
    for index, source in enumerate(sources):
        assert f"SLOT={index + 1:03d}\r\n".encode() in text
        assert f"PATH=../AUDIO/{source.name}\r\n".encode() in text
        if rate == 44100:
            assert first[f"AUDIO/{source.name}"] == source.read_bytes()
        # Read the output WAV independently of the importer's frame count.
        with wave.open(str(written / "AUDIO" / source.name), "rb") as wav:
            assert wav.getframerate() == 44100
            assert wav.getnchannels() == 2
            frames = wav.getnframes()
        assert frames == math.ceil(input_frames[index] * 44100 / rate)
        offset = 22 + 784 * index
        record = markers[offset : offset + 784]
        assert record[:4] == bytes(4)
        assert int.from_bytes(record[4:8], "big") == frames
        assert record[8:] == bytes(784 - 8)
    assert not any(markers[22 + 784 * 3 : -2])
    assert markers[-2:] == _sum16(markers, 16).to_bytes(2, "big")


def test_full_velocity_is_unity_gain() -> None:
    assert velocity_to_amp_vol(127) == 64
    assert velocity_to_amp_vol(0) == 0
    assert velocity_to_amp_vol(64) < 64


def test_refuses_a_nested_set_name_and_a_missing_card(tmp_path: Path) -> None:
    card = tmp_path / "card"
    card.mkdir()
    kick = tmp_path / "kick.wav"
    _wav(kick, 60)
    assert main([str(card), "--set", "a/b", "--project", "BREAK", "--kick", str(kick), "--snare", str(kick), "--hat", str(kick)]) == 2
    assert list(card.iterdir()) == []
    missing = tmp_path / "no-card"
    assert main([str(missing), "--set", "GHOST", "--project", "BREAK", "--kick", str(kick), "--snare", str(kick), "--hat", str(kick)]) == 2
    assert not missing.exists()


def test_missing_sample_creates_nothing(tmp_path: Path) -> None:
    card = tmp_path / "card"
    card.mkdir()
    missing = tmp_path / "missing.wav"
    with pytest.raises(CardWriteError):
        write_break(card, "GHOST", "BREAK", missing, missing, missing)
    assert list(card.iterdir()) == []


def test_failed_import_removes_the_set_it_created(tmp_path: Path) -> None:
    card = tmp_path / "card"
    card.mkdir()
    notes = tmp_path / "notes.txt"
    notes.write_text("not audio")
    with pytest.raises(Exception):
        write_break(card, "GHOST", "BREAK", notes, notes, notes)
    assert not (card / "GHOST").exists()
    assert list(card.iterdir()) == []


def test_no_personal_paths_or_work_fixtures() -> None:
    root = Path(__file__).resolve().parents[1]
    banned = (b"/Users" + b"/", b"/home" + b"/", b"Octatrack" + b"Backups")
    skip = {".git", ".venv", "__pycache__", ".pytest_cache"}
    for path in root.rglob("*"):
        if not path.is_file() or skip.intersection(path.parts):
            continue
        if path.suffix in {".pyc", ".work", ".strd"} or path.name.endswith(".egg-info"):
            continue
        if ".egg-info" in path.parts:
            continue
        blob = path.read_bytes()
        for needle in banned:
            assert needle not in blob, f"{needle!r} in {path}"
    fixtures = [path for path in root.rglob("*") if path.suffix in {".work", ".strd"} and ".git" not in path.parts]
    assert fixtures == []
