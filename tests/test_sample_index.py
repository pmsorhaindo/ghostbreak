"""Index synthetic one-shots in a temporary working directory."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.samples.audio import encode_aiff
from ghostbreak.samples.index import main

from audio_factory import sha256, write_pcm_wav


@pytest.fixture
def pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    folder = Path("pool")
    folder.mkdir()
    return folder


def _wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_pcm_wav(path, np.arange(64, dtype=np.int32).reshape(32, 2), 48000)


def test_source_metadata_and_repeatable_private_index(pool: Path) -> None:
    wav = pool / "Kicks" / "Deep" / "snare.WAV"
    _wav(wav)
    aiff = pool / "kit_SD02.aif"
    aiff.write_bytes(encode_aiff(np.zeros((13, 1), dtype=np.int16), 96000, 16))
    wav.chmod(0o444)
    before = {p: (sha256(p), p.stat().st_mode) for p in (wav, aiff)}
    (pool / "notes.txt").write_text("ignored")
    (pool / "._kit_SD02.aif").write_bytes(b"sidecar")
    (pool / "link.wav").symlink_to(wav.resolve())
    (pool / "cycle").symlink_to(pool.resolve(), target_is_directory=True)
    paths = set(pool.rglob("*"))

    assert main([str(pool)]) == 0
    index = Path("data/private/sample-index.json")
    first = index.read_bytes()
    assert json.loads(first) == [
        {
            "path": "Kicks/Deep/snare.WAV",
            "class": "kick",
            "class_source": "folder",
            "sample_rate": 48000,
            "bit_depth": 24,
            "channels": 2,
            "frames": 32,
            "sha256": before[wav][0],
        },
        {
            "path": "kit_SD02.aif",
            "class": "snare",
            "class_source": "filename",
            "sample_rate": 96000,
            "bit_depth": 16,
            "channels": 1,
            "frames": 13,
            "sha256": before[aiff][0],
        },
    ]
    assert main([str(pool)]) == 0
    assert index.read_bytes() == first
    assert not Path("data/private/sample-labels.json").exists()
    assert set(pool.rglob("*")) == paths
    assert {p: (sha256(p), p.stat().st_mode) for p in before} == before


def test_taxonomy_and_report(pool: Path, capsys: pytest.CaptureFixture[str]) -> None:
    expected = {
        "Percussion/Hi-Hats/low/kick.wav": "hat",
        "Snare & Kick/kit_BD01.wav": "kick",
        "Bass Drums/01.wav": "kick",
        "Snares/001.wav": "snare",
        "kit-hH9.wav": "hat",
        "kit_PERC-2.wav": "perc",
        "shakers/03.wav": "perc",
        "chatter.wav": "other",
        "kick_snare.wav": "other",
    }
    for key in reversed(expected):
        _wav(pool / key)
    output = Path("private/custom.json")
    assert main([str(pool), "--output", str(output)]) == 0
    rows = json.loads(output.read_text())
    assert [(row["path"], row["class"]) for row in rows] == sorted(expected.items())
    assert capsys.readouterr().out.splitlines() == [
        "kick=2 snare=1 hat=2 perc=2 other=2",
        "unclassified: chatter.wav",
        "unclassified: kick_snare.wav",
    ]


def test_overrides_apply_to_exact_paths_even_with_identical_bytes(
    pool: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for key in ("Kicks/x.wav", "Kicks/y.wav", "x.wav", "hat.wav"):
        _wav(pool / key)
    labels = Path("data/private/sample-labels.json")
    labels.parent.mkdir(parents=True)
    contents = '{"Kicks/x.wav": "snare", "x.wav": "perc", "hat.wav": "other"}'
    labels.write_text(contents)
    assert main([str(pool)]) == 0
    rows = json.loads(Path("data/private/sample-index.json").read_text())
    assert [(row["class"], row["class_source"]) for row in rows] == [
        ("snare", "override"),
        ("kick", "folder"),
        ("other", "override"),
        ("perc", "override"),
    ]
    assert capsys.readouterr().out.strip() == "kick=1 snare=1 hat=0 perc=1 other=1"
    assert labels.read_text() == contents


@pytest.mark.parametrize("bad", [None, "{", "[]", '{"x.wav":"bad"}', '{"y.wav":"hat"}'])
def test_bad_overrides_preserve_previous_index(pool: Path, bad: str | None) -> None:
    _wav(pool / "x.wav")
    labels = Path("corrections.json")
    labels.write_text('{"x.wav":"hat"}')
    output = Path("index.json")
    args = [str(pool), "--overrides", str(labels), "--output", str(output)]
    assert main(args) == 0
    first = output.read_bytes()
    assert json.loads(first)[0]["class"] == "hat"
    if bad is None:
        labels.unlink()
    else:
        labels.write_text(bad)
    assert main(args) == 2
    assert output.read_bytes() == first


def test_refuse_output_collisions(pool: Path) -> None:
    source = pool / "kick.wav"
    _wav(source)
    before = sha256(source)
    labels = Path("corrections.json")
    labels.write_text("{}")
    link = Path("link.json")
    link.symlink_to(source)
    for output in (source, pool / "index.json", link, labels):
        assert main([str(pool), "--overrides", str(labels), "--output", str(output)]) == 2
    assert sha256(source) == before
    assert not (pool / "index.json").exists()
    assert link.is_symlink()
    assert labels.read_text() == "{}"


def test_invalid_audio_preserves_previous_index(
    pool: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _wav(pool / "kick.wav")
    assert main([str(pool)]) == 0
    index = Path("data/private/sample-index.json")
    first = index.read_bytes()
    (pool / "broken.wav").write_bytes(b"broken")
    assert main([str(pool)]) == 2
    assert "broken.wav" in capsys.readouterr().err
    assert index.read_bytes() == first
