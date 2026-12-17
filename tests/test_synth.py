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
from ghostbreak.timbre import measure_timbre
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

SEEDS = range(8)


def _ceiling_hz(samples: np.ndarray, width_hz: float = 1000.0) -> float:
    """Highest frequency of the band-averaged power spectrum within 60 dB of
    its peak. Averaging keeps a narrow tonal kick from hiding its bandwidth."""

    mono = samples.mean(axis=1)
    power = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(mono.size, 1 / SAMPLE_RATE)
    width = max(1, int(width_hz / (freqs[1] - freqs[0])))
    power = np.convolve(power, np.ones(width) / width, mode="same")
    db = 10 * np.log10(power / power.max() + 1e-30)
    return float(freqs[np.flatnonzero(db >= -60.0)[-1]])


def test_same_seed_is_deterministic() -> None:
    a = render_kit("bright-clean", 11)
    b = render_kit("bright-clean", 11)
    for role in VOICES:
        assert np.array_equal(a[role], b[role])


def test_different_seed_changes_a_voice() -> None:
    a = render_kit("bright-clean", 1)
    b = render_kit("bright-clean", 2)
    assert any(not np.array_equal(a[role], b[role]) for role in VOICES)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_wav_files_are_byte_identical(tmp_path: Path, family: str) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    write_kit(first, family, 5)
    write_kit(second, family, 5)
    for role in VOICES:
        assert (first / f"{role}.wav").read_bytes() == (
            second / f"{role}.wav"
        ).read_bytes()
    assert (first / "kit.json").read_text() == (second / "kit.json").read_text()


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_write_kit_headers_and_importer_byte_copy(
    tmp_path: Path, family: str
) -> None:
    manifest_path = write_kit(tmp_path / "kit", family, 0)
    listing = json.loads(manifest_path.read_text())
    assert listing["sample_rate"] == SAMPLE_RATE
    assert listing["bit_depth"] == BIT_DEPTH
    assert listing["family"] == family
    assert set(listing["voices"]) == set(VOICES)

    sources = [tmp_path / "kit" / f"{role}.wav" for role in VOICES]
    expected_channels = 2 if FAMILIES[family].stereo_width > 0 else 1
    for source in sources:
        info = probe(source)
        assert info.sample_rate == 44100
        assert info.bits == 24
        assert info.channels == expected_channels
        assert info.container == "wav"
        assert info.sample_format == "pcm"
        assert info.plain_pcm is True

    pool = tmp_path / "set" / "AUDIO"
    result = import_samples(sources, pool)
    for sample, source in zip(result.samples, sources, strict=True):
        assert sample.byte_copied is True
        assert sample.pool_path.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_peaks_stay_under_ceiling_in_memory_and_on_disk(
    tmp_path: Path, family: str
) -> None:
    for seed in range(10):
        folder = tmp_path / f"{family}-{seed}"
        write_kit(folder, family, seed)
        for role, samples in render_kit(family, seed).items():
            assert np.isfinite(samples).all(), role
            assert float(np.max(np.abs(samples))) <= PEAK_CEILING
            assert true_peak(samples) <= PEAK_CEILING
            decoded = read_audio(folder / f"{role}.wav").samples
            assert float(np.max(np.abs(decoded))) < 1.0
            assert true_peak(decoded) <= PEAK_CEILING, (family, seed, role)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_channel_of_every_voice_is_envelope_valid(family: str) -> None:
    for seed in SEEDS:
        for role, samples in render_kit(family, seed).items():
            for channel in range(samples.shape[1]):
                measured = measure_envelope(samples[:, channel], SAMPLE_RATE)
                assert measured.valid, (family, seed, role, channel, measured.flags)
            assert measure_envelope(samples, SAMPLE_RATE).valid


def test_clap_is_valid_across_many_seeds() -> None:
    # Seeds 17, 82 and 83 used to flag long_tail on bright-clean.
    for family in FAMILIES:
        for seed in range(200):
            samples = render_voice("clap", seed, family)
            measured = measure_envelope(samples, SAMPLE_RATE)
            assert measured.valid, (family, seed, measured.flags)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_stereo_channels_decay_into_silence(family: str) -> None:
    tail = int(0.04 * SAMPLE_RATE)
    for role, samples in render_kit(family, 3).items():
        peak = float(np.max(np.abs(samples)))
        assert float(np.max(np.abs(samples[-tail:]))) < 10 ** (-50 / 20) * peak, role
        assert abs(float(samples[0].max())) < 0.05 * peak, role
    if FAMILIES[family].stereo_width > 0:
        assert render_voice("snare", 3, family).shape[1] == 2


def test_dark_lofi_bandwidth_is_below_bright_clean_in_rendered_audio() -> None:
    for seed in range(5):
        dark = render_kit("dark-lofi", seed)
        bright = render_kit("bright-clean", seed)
        for role in VOICES:
            assert _ceiling_hz(dark[role]) < _ceiling_hz(bright[role]), (seed, role)
            # Nothing, including noise, room and widening, passes the ceiling.
            spectrum = np.abs(np.fft.rfft(dark[role].mean(axis=1))) ** 2
            freqs = np.fft.rfftfreq(dark[role].shape[0], 1 / SAMPLE_RATE)
            above = spectrum[freqs > 1.6 * FAMILIES["dark-lofi"].bandwidth_hz]
            assert above.max() < 1e-6 * spectrum.max(), (seed, role)


def test_ghost_snare_is_quieter_and_shorter_than_snare() -> None:
    for family in FAMILIES:
        for seed in range(6):
            snare = render_voice("snare", seed, family)
            ghost = render_voice("ghost_snare", seed, family)
            assert np.max(np.abs(ghost)) < 0.8 * np.max(np.abs(snare)), (family, seed)
            assert np.sqrt(np.mean(ghost**2)) < 0.7 * np.sqrt(np.mean(snare**2))
            d_ghost = measure_envelope(ghost, SAMPLE_RATE).decay_20db_s
            d_snare = measure_envelope(snare, SAMPLE_RATE).decay_20db_s
            assert d_ghost is not None and d_snare is not None
            assert d_ghost < d_snare, (family, seed)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_open_hat_decay_at_least_twice_closed(family: str) -> None:
    for seed in range(4):
        closed = measure_envelope(render_voice("closed_hat", seed, family), SAMPLE_RATE)
        opened = measure_envelope(render_voice("open_hat", seed, family), SAMPLE_RATE)
        assert closed.valid and opened.valid
        assert closed.decay_20db_s is not None and opened.decay_20db_s is not None
        assert opened.decay_20db_s >= 2 * closed.decay_20db_s, (family, seed)


def test_fixture_helpers(tmp_path: Path) -> None:
    arrays = synth_kit_arrays(seed=0, family="bright-clean")
    assert set(arrays) == set(VOICES)
    assert np.array_equal(arrays["kick"], synth_voice("kick"))
    manifest = synth_kit_dir(tmp_path / "fx", seed=0, family="bright-clean")
    assert manifest.name == "kit.json"
    decoded = read_audio(tmp_path / "fx" / "kick.wav")
    assert decoded.info.sample_rate == 44100
    assert decoded.info.bits == 24


def test_unknown_family_role_and_negative_seed_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown family"):
        render_kit("vhs-crinkle", 0)
    with pytest.raises(ValueError, match="unknown role"):
        render_voice("cowbell", 0, "bright-clean")
    with pytest.raises(ValueError, match="non-negative"):
        render_voice("kick", -1, "bright-clean")
    with pytest.raises(ValueError, match="non-negative"):
        render_kit("bright-clean", -1)
    with pytest.raises(ValueError, match="non-negative"):
        write_kit(tmp_path / "neg", "bright-clean", -1)
    assert not (tmp_path / "neg").exists()


def test_timbre_descriptor_bands() -> None:
    """Descriptor checks from #76, now that #75 provides them."""

    ceilings: dict[str, list[float]] = {"dark-lofi": [], "bright-clean": []}
    for seed in range(4):
        dark = render_kit("dark-lofi", seed)
        bright = render_kit("bright-clean", seed)
        for family, kit in (("dark-lofi", dark), ("bright-clean", bright)):
            centroid = measure_timbre(kit["kick"], SAMPLE_RATE).spectral_centroid_hz
            assert centroid is not None and centroid < 300.0, (family, seed)
        for role in VOICES:
            low = measure_timbre(dark[role], SAMPLE_RATE).bandwidth_ceiling_hz
            high = measure_timbre(bright[role], SAMPLE_RATE).bandwidth_ceiling_hz
            assert low is not None and high is not None
            ceilings["dark-lofi"].append(low)
            ceilings["bright-clean"].append(high)
            # A saturated, tonal kick gains harmonics that a clean one lacks,
            # so the per-voice ordering is asserted for every other voice.
            if role != "kick":
                assert low < high, (seed, role)
    assert np.median(ceilings["dark-lofi"]) < np.median(ceilings["bright-clean"])
