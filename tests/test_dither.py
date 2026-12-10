"""TPDF dither when bit depth drops, and silence when it does not."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ghostbreak.samples.audio import AudioData, AudioInfo, read_audio
from ghostbreak.samples.convert import convert_audio, quantize_pcm

from ghostbreak.samples.pool import import_samples

from audio_factory import write_float32_wav, write_pcm_wav


def _audio(samples: np.ndarray, rate: int, bits: int, sample_format: str) -> AudioData:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    info = AudioInfo(
        container="wav",
        sample_format=sample_format,
        sample_rate=rate,
        channels=int(values.shape[1]),
        bits=bits,
        frames=int(values.shape[0]),
    )
    return AudioData(samples=values, info=info)


def test_tpdf_on_silence_is_two_lsb_peak_to_peak() -> None:
    # A zero signal plus TPDF, then rounded, lands on {-1, 0, 1} with
    # about three quarters of the samples on 0. Rectangular dither of
    # the same peak-to-peak width would put about half the samples on 0.
    silence = np.zeros((40_000, 1), dtype=np.float64)
    pcm = quantize_pcm(
        silence, 16, dither=True, rng=np.random.default_rng(27)
    )
    codes, counts = np.unique(pcm, return_counts=True)
    assert set(codes.tolist()) <= {-1, 0, 1}
    assert set(codes.tolist()) != {0}
    share = {int(code): count / pcm.size for code, count in zip(codes, counts)}
    assert 0.72 < share.get(0, 0.0) < 0.78
    assert share.get(-1, 0.0) > 0.05
    assert share.get(1, 0.0) > 0.05


def test_same_seed_repeats_and_a_new_seed_does_not() -> None:
    samples = np.full((4096, 1), 0.1, dtype=np.float64)
    first = quantize_pcm(samples, 16, dither=True, rng=np.random.default_rng(4))
    second = quantize_pcm(samples, 16, dither=True, rng=np.random.default_rng(4))
    third = quantize_pcm(samples, 16, dither=True, rng=np.random.default_rng(5))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, third)


def test_no_dither_when_24_bit_is_kept() -> None:
    rate = 48000
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(rate // 4) / rate)
    audio = _audio(tone, rate, 24, "pcm")
    first = convert_audio(audio, bit_depth=None, rng=np.random.default_rng(1))
    second = convert_audio(audio, bit_depth=None, rng=np.random.default_rng(2))
    assert first.bit_depth == 24
    assert first.dither_applied is False
    assert np.array_equal(first.pcm, second.pcm)


def test_float_to_16_dithers_and_24_to_16_dithers(tmp_path: Path) -> None:
    quiet = np.zeros((256, 1), dtype=np.float32)
    float_path = tmp_path / "float.wav"
    write_float32_wav(float_path, quiet, 44100)
    imported = import_samples(
        [float_path], tmp_path / "AUDIO", bit_depth=16, dither_seed=3
    )
    assert imported.samples[0].byte_copied is False
    assert imported.samples[0].dither_applied is True
    assert imported.samples[0].bit_depth == 16
    assert imported.samples[0].sample_rate == 44100

    pcm = np.zeros((128, 1), dtype=np.int32)
    source = tmp_path / "wide.wav"
    write_pcm_wav(source, pcm, 44100)
    # stdlib wave wrote 24-bit zeros. Forcing 16-bit must dither.
    # Zeros quantise to a spread of codes only because dither is added.
    dropped = import_samples(
        [source], tmp_path / "pool16" / "AUDIO", bit_depth=16, dither_seed=9
    )
    assert dropped.samples[0].dither_applied is True
    assert dropped.samples[0].byte_copied is False
    codes = np.rint(read_audio(dropped.samples[0].pool_path).samples * 32768.0)
    present = set(np.unique(codes).tolist())
    assert present <= {-1, 0, 1}
    assert present != {0}
