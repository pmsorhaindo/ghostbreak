"""Seeded drum synth: determinism, headers, peaks and envelopes (#76)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.envelope import measure_envelope
from ghostbreak.samples.audio import probe, read_audio
from ghostbreak.samples.convert import true_peak
from ghostbreak.samples.pool import import_samples
from ghostbreak.samples.synth import (
    BIT_DEPTH,
    FAMILIES,
    PEAK_CEILING,
    SAMPLE_RATE,
    VOICES,
    render_kit,
    render_voice,
    write_kit,
)
from synth_fixtures import synth_kit_arrays, synth_kit_dir, synth_voice


def test_same_seed_is_deterministic() -> None:
    a = render_kit("bright-clean", 11)
    b = render_kit("bright-clean", 11)
    for role in VOICES:
        assert np.array_equal(a[role], b[role])


def test_different_seed_changes_a_voice() -> None:
    a = render_kit("bright-clean", 1)
    b = render_kit("bright-clean", 2)
    assert any(not np.array_equal(a[role], b[role]) for role in VOICES)


def test_wav_files_are_byte_identical(tmp_path: Path) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    write_kit(first, "dark-lofi", 5)
    write_kit(second, "dark-lofi", 5)
    for role in VOICES:
        assert (first / f"{role}.wav").read_bytes() == (
            second / f"{role}.wav"
        ).read_bytes()
    assert (first / "kit.json").read_text() == (second / "kit.json").read_text()


def test_write_kit_headers_and_importer_byte_copy(tmp_path: Path) -> None:
    manifest_path = write_kit(tmp_path / "kit", "bright-clean", 0)
    listing = json.loads(manifest_path.read_text())
    assert listing["sample_rate"] == SAMPLE_RATE
    assert listing["bit_depth"] == BIT_DEPTH
    assert listing["family"] == "bright-clean"
    assert set(listing["voices"]) == set(VOICES)

    sources = [tmp_path / "kit" / f"{role}.wav" for role in VOICES]
    for source in sources:
        info = probe(source)
        assert info.sample_rate == 44100
        assert info.bits == 24
        assert info.container == "wav"
        assert info.sample_format == "pcm"
        assert info.plain_pcm is True

    pool = tmp_path / "set" / "AUDIO"
    result = import_samples(sources, pool)
    for sample, source in zip(result.samples, sources, strict=True):
        assert sample.byte_copied is True
        assert sample.pool_path.read_bytes() == source.read_bytes()


def test_peaks_at_or_below_ceiling() -> None:
    for family in FAMILIES:
        for role, samples in render_kit(family, 3).items():
            assert np.isfinite(samples).all(), role
            assert float(np.max(np.abs(samples))) <= PEAK_CEILING + 1e-12
            assert true_peak(samples) <= PEAK_CEILING + 1e-9


def test_voices_pass_envelope_valid() -> None:
    for family, params in FAMILIES.items():
        for role, samples in render_kit(family, 9).items():
            measured = measure_envelope(samples, SAMPLE_RATE)
            if params.room_tail_s > 0 and "long_tail" in measured.flags:
                assert measured.flags == ("long_tail",), (family, role, measured.flags)
            else:
                assert measured.valid, (family, role, measured.flags)


def test_open_hat_decay_at_least_twice_closed() -> None:
    closed = measure_envelope(
        render_voice("closed_hat", 4, "bright-clean"), SAMPLE_RATE
    )
    opened = measure_envelope(
        render_voice("open_hat", 4, "bright-clean"), SAMPLE_RATE
    )
    assert closed.valid and opened.valid
    assert closed.decay_20db_s is not None and opened.decay_20db_s is not None
    assert opened.decay_20db_s >= 2 * closed.decay_20db_s


def test_dark_lofi_bandwidth_below_bright_clean() -> None:
    assert FAMILIES["dark-lofi"].bandwidth_hz < FAMILIES["bright-clean"].bandwidth_hz


def test_fixture_helpers(tmp_path: Path) -> None:
    arrays = synth_kit_arrays(seed=0, family="bright-clean")
    assert set(arrays) == set(VOICES)
    assert np.array_equal(arrays["kick"], synth_voice("kick"))
    manifest = synth_kit_dir(tmp_path / "fx", seed=0, family="bright-clean")
    assert manifest.name == "kit.json"
    decoded = read_audio(tmp_path / "fx" / "kick.wav")
    assert decoded.info.sample_rate == 44100
    assert decoded.info.bits == 24


def test_unknown_family_and_role_raise() -> None:
    with pytest.raises(ValueError, match="unknown family"):
        render_kit("vhs-crinkle", 0)
    with pytest.raises(ValueError, match="unknown role"):
        render_voice("cowbell", 0, "bright-clean")
