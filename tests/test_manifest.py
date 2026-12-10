"""Source files stay byte-for-byte unchanged."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ghostbreak.samples.manifest import (
    SourceIntegrityError,
    build_manifest,
    verify_manifest,
)
from ghostbreak.samples.pool import import_samples

from audio_factory import sha256, write_pcm_wav


def test_manifest_detects_a_changed_byte(tmp_path: Path) -> None:
    source = tmp_path / "kick.wav"
    write_pcm_wav(source, np.zeros((32, 1), dtype=np.int16), 44100)
    manifest = build_manifest([source])
    verify_manifest(manifest)
    blob = bytearray(source.read_bytes())
    blob[-1] ^= 0x01
    source.write_bytes(blob)
    with pytest.raises(SourceIntegrityError):
        verify_manifest(manifest)


def test_import_checks_the_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "snare.wav"
    write_pcm_wav(source, np.full((64, 1), 1000, dtype=np.int16), 44100)
    seen: dict[str, bool] = {}
    real = verify_manifest

    def wrapped(manifest):
        seen["checked"] = True
        real(manifest)

    monkeypatch.setattr("ghostbreak.samples.pool.verify_manifest", wrapped)
    import_samples([source], tmp_path / "set" / "AUDIO")
    assert seen["checked"] is True


def test_manifest_is_checked_when_a_later_file_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = tmp_path / "kick.wav"
    bad = tmp_path / "wide.wav"
    write_pcm_wav(good, np.zeros((32, 1), dtype=np.int16), 44100)
    write_pcm_wav(bad, np.zeros((16, 5), dtype=np.int16), 44100)
    seen: dict[str, bool] = {}
    real = verify_manifest

    def wrapped(manifest):
        seen["checked"] = True
        real(manifest)

    monkeypatch.setattr("ghostbreak.samples.pool.verify_manifest", wrapped)
    with pytest.raises(ValueError, match="mono or stereo"):
        import_samples([good, bad], tmp_path / "set" / "AUDIO")
    assert seen["checked"] is True
    assert sha256(good) == build_manifest([good])[0].sha256


def test_import_leaves_the_source_hash_and_mode(tmp_path: Path) -> None:
    source = tmp_path / "library" / "hat.wav"
    source.parent.mkdir()
    tone = (0.2 * np.sin(2 * np.pi * 880 * np.arange(480) / 48000) * 32767).astype(np.int16)
    write_pcm_wav(source, tone.reshape(-1, 1), 48000)
    before = sha256(source)
    source.chmod(0o444)
    mode = source.stat().st_mode
    result = import_samples([source], tmp_path / "set" / "AUDIO")
    assert sha256(source) == before
    assert source.stat().st_mode == mode
    assert result.manifest[0].sha256 == before
    assert result.samples[0].pool_path.resolve() != source.resolve()
    source.chmod(0o644)
