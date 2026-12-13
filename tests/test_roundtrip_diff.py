"""SAVE PROJECT simulations on synthetic copies only."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from audio_factory import sha256, write_pcm_wav
from ghostbreak.project import bank, write_break
from ghostbreak.project.breakbeat import four_bar_break
from ghostbreak.project.checksum import store_checksum
from ghostbreak.project.project_text import DEFAULT_OS_VERSION
from ghostbreak.project.roundtrip import diff_projects, format_report, main


@pytest.fixture
def projects(tmp_path: Path) -> tuple[Path, Path]:
    hit = tmp_path / "hit.wav"
    write_pcm_wav(hit, np.arange(100, dtype=np.int16), 44100)
    written = write_break(tmp_path, "SET", "BREAK", hit, hit, hit).project_dir
    return written, shutil.copytree(written, tmp_path / "saved")


def test_identical_project_checks_every_file(projects, capsys):
    written, saved = projects
    assert main([str(written), str(saved), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["identical"]
    assert len(report["files"]) == 26
    for name, file in report["files"].items():
        assert file["status"] == "identical"
        assert not file["runs"]
        facts = report["facts"][name]
        assert facts["written"] == facts["saved"]
        if name == "project.work":
            assert facts["saved"] == {"OS_VERSION": DEFAULT_OS_VERSION}
            continue
        data = (saved / name).read_bytes()
        start = 20 if name.startswith("bank") else 16
        assert facts["saved"]["checksum"] == {
            "stored": int.from_bytes(data[-2:], "big"),
            "recomputed": sum(data[start:-2]) & 0xFFFF,
            "match": True,
        }
        if name.startswith("bank"):
            patterns = facts["saved"]["patterns"]
            assert len(patterns) == 16
            for index, pattern in enumerate(patterns):
                pair = [64 if name == "bank01.work" and index == 0 else 16, 2]
                assert pattern["master"] == pattern["per_track_master"] == pair
                assert pattern["audio"] == pattern["midi"] == [pair] * 8
    first = report["facts"]["bank01.work"]["saved"]
    assert first["writer_flex_type"] == 1
    assert first["machine_types"] == [[1, 1, 1, 0, 0, 0, 0, 0]] * 8
    assert len(first["amp_volume"]) == len(four_bar_break())
    assert all(check["match"] for check in first["amp_volume"])
    text = format_report(report)
    assert "pattern 2-16 length/scale" in text
    assert "64/64 match" in text


def test_resealed_changes_in_last_pattern_and_saved_part(projects):
    written, saved = projects
    project = saved / "project.work"
    project.write_bytes(
        project.read_bytes().replace(DEFAULT_OS_VERSION.encode(), b"R0178  MW 0.8.5")
    )
    path = saved / "bank01.work"
    data = bytearray(path.read_bytes())
    last = 22 + 15 * 36588
    track = last + 8 + 7 * 2338
    midi = last + 18712 + 7 * 2233
    part = 585430 + 7 * 6331
    changes = {
        16: "header",
        21: "version",
        22 + 8 + 98 + 15: "pattern 1 / track 1 / step 1 amp-volume p-lock",
        track + 9: "pattern 16 / track 8 / trig mask",
        track + 89: "pattern 16 / track 8 / length",
        track + 90: "pattern 16 / track 8 / scale",
        track + 2210 + 126: "step 64 micro-timing",
        midi + 50: "pattern 16 / MIDI track 8 / scale",
        last + 0x8EE1: "per-track master length",
        last + 0x8EE4: "master scale",
        part + 0x2B + 2: "saved part 4 / track 3 / machine type",
        part + 291 + 24: "saved part 4 / track 2 / LFO/amp/FX values",
        part + 0x2D3 + 11: "saved part 4 / track 3 / Flex sample slot",
    }
    for offset in changes:
        data[offset] ^= 1
    data[22 + 8 + 98 + 15] = 255
    bank.seal_bank(data)
    path.write_bytes(data)
    shutil.copyfile(path, saved / "bank01.strd")

    def snapshot():
        return {p: sha256(p) for root in projects for p in root.iterdir()}

    before = snapshot()
    report = diff_projects(written, saved)
    assert snapshot() == before
    files = report["files"]
    assert not report["identical"]
    assert files["bank01.strd"]["status"] == "extra"
    assert files["project.work"]["runs"][0]["field"] == "OS_VERSION"
    runs = files["bank01.work"]["runs"]
    fields = {run["offset"]: run["field"] for run in runs}
    for offset, field in changes.items():
        assert field in fields[offset]
    assert runs[-1]["field"] == "checksum"
    assert runs[-1]["offset"] >= len(data) - 2
    assert report["facts"]["project.work"]["saved"]["OS_VERSION"] == "R0178  MW 0.8.5"
    facts = report["facts"]["bank01.work"]["saved"]
    assert facts == report["facts"]["bank01.strd"]["saved"]
    assert facts["checksum"]["match"]
    assert facts["version"] == 22
    pattern = facts["patterns"][-1]
    assert pattern["audio"][-1] == [17, 3]
    assert pattern["midi"][-1] == [16, 3]
    assert pattern["master"] == [16, 3]
    assert pattern["per_track_master"] == [17, 2]
    assert facts["machine_types"][-1][2] == 0
    check = facts["amp_volume"][0]
    assert check["expected"] == bank.velocity_to_amp_vol(120)
    assert check["actual"] == 255 and not check["match"]
    assert "actual 255 MISMATCH" in format_report(report)


def test_marker_trim_and_arrangement_checksum(projects, capsys):
    written, saved = projects
    path = saved / "markers.work"
    data = bytearray(path.read_bytes())
    data[16] = 1
    data[22:30] = bytes.fromhex("0102030405060708")
    store_checksum(data, bank.MARKERS_CHECKSUM_START)
    path.write_bytes(data)
    arr = saved / "arr08.work"
    data = bytearray(arr.read_bytes())
    data[16] = 1
    data[80] = 2
    arr.write_bytes(data)
    arr.rename(saved / "arrangement08.strd")
    (saved / "arr01.work").write_bytes(data)
    assert main([str(written), str(saved)]) == 1
    text = capsys.readouterr().out
    assert "1.40C facts" in text
    assert "0x000016 +4 Flex slot 1 / trim_start" in text
    assert "0x00001A +4 Flex slot 1 / trim_end" in text
    assert "0x000050 +1 raw" in text
    assert "arr08.work missing" in text
    assert "arrangement08.strd extra" in text
    assert text.count("checksum stored=6 recomputed=9 MISMATCH") == 2
    assert "markers.work saved version=4 checksum stored=241 recomputed=241 OK" in text


def test_raw_runs_sizes_and_limit(tmp_path, capsys):
    left, right = tmp_path / "left", tmp_path / "right"
    for folder in (left, right):
        (folder / "items").mkdir(parents=True)
    (left / "items/a").write_bytes(b"aXbY" + b"\x00" * 100)
    (right / "items/a").write_bytes(b"aZbZ" + b"\xff" * 120)
    (left / "items.bin").write_bytes(b"abc")
    (right / "items.bin").write_bytes(b"a")
    (right / "empty").touch()
    files = diff_projects(left, right)["files"]
    assert files["empty"]["status"] == "extra"
    assert files["items/a"]["written_size"] == 104
    assert files["items/a"]["saved_size"] == 124
    runs = files["items/a"]["runs"]
    assert [(r["offset"], r["length"]) for r in runs] == [(1, 1), (3, 101), (104, 20)]
    assert runs[1]["saved"] == "5a" + "ff" * 15
    assert runs[2]["written"] == ""
    assert files["items.bin"]["runs"] == [
        {"offset": 1, "length": 2, "field": "raw", "written": "6263", "saved": ""}
    ]
    for limit in (0, 1, 3, 4):
        assert main([str(left), str(right), "--max-diffs", str(limit), "--json"]) == 1
        files = json.loads(capsys.readouterr().out)["files"]
        assert sum(len(f["runs"]) for f in files.values()) == limit
        assert files["items.bin"]["truncated"] == (limit < 4)
        assert files["items/a"]["truncated"] == (limit < 3)


def test_short_files_and_missing_version(tmp_path):
    saved = tmp_path / "saved"
    written = tmp_path / "written"
    saved.mkdir()
    written.mkdir()
    (saved / "bank02.work").write_bytes(b"x")
    (written / "bank02.work").write_bytes(b"xyz")
    (saved / "project.work").write_bytes(b"PATH=../missing\r\n")
    report = diff_projects(written, saved, max_diffs=0)
    assert report["files"]["bank02.work"]["truncated"]
    assert report["facts"]["bank02.work"]["saved"]["checksum"]["match"] is None
    assert report["facts"]["project.work"]["saved"]["OS_VERSION"] is None
    assert "unexpected bank size" in format_report(report)


def test_snapshot_only_and_identical_bad_checksums(tmp_path, capsys):
    written = tmp_path / "written"
    saved = tmp_path / "saved"
    written.mkdir()
    saved.mkdir()
    snapshot = saved / "markers.strd"
    data = bytearray(bank.blank_markers())
    data[-1] ^= 1
    snapshot.write_bytes(data)
    args = [str(written), str(saved)]
    assert main(args) == 1
    assert "markers.strd extra" in capsys.readouterr().out
    shutil.copyfile(snapshot, written / snapshot.name)
    assert main(args) == 0
    assert "checksum stored=5 recomputed=4 MISMATCH" in capsys.readouterr().out
    snapshot.write_bytes(data[:-2])
    file = diff_projects(written, saved)["files"][snapshot.name]
    assert [(r["field"], r["length"]) for r in file["runs"]] == [("checksum", 2)]


def test_errors_and_links(tmp_path, capsys):
    folder = tmp_path / "project"
    folder.mkdir()
    args = [str(folder), str(folder)]
    assert main([str(folder), str(tmp_path / "missing")]) == 2
    assert main([*args, "--max-diffs", "-1"]) == 2
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
    link = folder / "escape"
    link.symlink_to(tmp_path, target_is_directory=True)
    assert main(args) == 2
    assert "refusing" in capsys.readouterr().err
    link.unlink()
    link.symlink_to(tmp_path / "missing")
    with pytest.raises(OSError, match="refusing"):
        diff_projects(folder, folder)
