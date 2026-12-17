"""Synthetic-only timbre, loudness and stereo checks for #75."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from ghostbreak.timbre import (
    apply_k_weighting,
    describe_oneshot,
    k_weighting_sos,
    measure_timbre,
)

_RATE = 44_100


def _sine(
    frequency: float,
    seconds: float,
    amplitude: float,
    *,
    rate: int = _RATE,
    phase: float = 0.0,
) -> np.ndarray:
    t = np.arange(round(seconds * rate)) / rate
    return amplitude * np.sin(2 * np.pi * frequency * t + phase)


def test_pyproject_runtime_deps_are_numpy_and_scipy_only() -> None:
    text = open("pyproject.toml", encoding="utf-8").read()
    start = text.index("dependencies = [")
    end = text.index("]", start)
    block = text[start:end]
    assert "numpy" in block and "scipy" in block
    assert "librosa" not in block and "pyloudnorm" not in block and "soxr" not in block


def test_one_khz_sine_centroid_and_flatness() -> None:
    x = _sine(1_000.0, 0.5, 0.5)
    result = measure_timbre(x, _RATE)
    assert result.spectral_centroid_hz == pytest.approx(1_000.0, rel=0.02)
    assert result.flatness_attack is not None and result.flatness_attack < 0.05
    assert result.flatness_body is not None and result.flatness_body < 0.05


def test_white_noise_flatness_and_lowpassed_ceiling() -> None:
    rng = np.random.default_rng(75)
    noise = rng.normal(size=round(0.5 * _RATE))
    noise /= np.max(np.abs(noise))
    flat = measure_timbre(noise, _RATE)
    assert flat.flatness_body is not None and flat.flatness_body > 0.5

    # Brick-wall at 8 kHz so the −60 dB ceiling lands on the cutoff.
    spectrum = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(len(noise), 1 / _RATE)
    spectrum[freqs > 8_000.0] = 0.0
    low = np.fft.irfft(spectrum, n=len(noise))
    low /= np.max(np.abs(low))
    ceiling = measure_timbre(low, _RATE)
    assert ceiling.bandwidth_ceiling_hz == pytest.approx(8_000.0, rel=0.10)


def test_k_weighting_calibration_mono_and_dual_mono() -> None:
    # Peak amplitude 0.1 → −20 dBFS peak, −23.01 dBFS RMS for a sine.
    amplitude = 0.1
    peak_dbfs = 20.0 * math.log10(amplitude)
    rms_dbfs = 20.0 * math.log10(amplitude / math.sqrt(2.0))
    assert peak_dbfs == pytest.approx(-20.0, abs=1e-9)
    assert rms_dbfs == pytest.approx(-23.0102999566, abs=1e-6)

    mono = _sine(997.0, 1.0, amplitude)
    mono_result = measure_timbre(mono, _RATE)
    assert mono_result.hit_loudness_db == pytest.approx(-23.0, abs=0.2)

    stereo = np.column_stack((mono, mono))
    stereo_result = measure_timbre(stereo, _RATE)
    assert stereo_result.hit_loudness_db == pytest.approx(-20.0, abs=0.2)
    assert stereo_result.hit_loudness_db == pytest.approx(
        mono_result.hit_loudness_db + 10.0 * math.log10(2.0), abs=0.05
    )


def test_k_weighting_helper_is_public_and_stable_at_48k() -> None:
    sos = k_weighting_sos(48_000)
    assert sos.shape == (2, 6)
    # BS.1770-5 Annex 1 tabulated shelf (a0-normalised).
    assert sos[0, 0] == pytest.approx(1.53512485958697, rel=1e-6)
    filtered = apply_k_weighting(_sine(997.0, 0.2, 0.1), _RATE)
    assert filtered.shape == (round(0.2 * _RATE),)
    assert np.isfinite(filtered).all()


def test_intersample_over_true_peak() -> None:
    # fs/4 sine at 45°: samples hit ±√2/2 while the continuous peak is 1.
    x = _sine(_RATE / 4, 0.1, 1.0, phase=math.pi / 4)
    sample_peak = float(np.max(np.abs(x)))
    result = measure_timbre(x, _RATE)
    assert result.sample_peak_dbfs is not None and result.true_peak_dbtp is not None
    assert result.true_peak_dbtp - result.sample_peak_dbfs > 2.0
    assert 20.0 * math.log10(sample_peak) == pytest.approx(
        result.sample_peak_dbfs, abs=1e-9
    )


def test_stereo_identical_channels() -> None:
    mono = _sine(440.0, 0.3, 0.4)
    stereo = np.column_stack((mono, mono))
    result = measure_timbre(stereo, _RATE)
    assert result.lr_correlation == pytest.approx(1.0, abs=1e-9)
    assert result.side_mid_ratio_db is None
    assert result.undefined["side_mid_ratio_db"] == "no_side_or_mid"
    assert result.mono_fold_loss_db == pytest.approx(0.0, abs=1e-9)


def test_stereo_inverted_fold_loss_flagged() -> None:
    left = _sine(440.0, 0.3, 0.4)
    stereo = np.column_stack((left, -left))
    result = measure_timbre(stereo, _RATE)
    assert result.mono_fold_loss_db == -math.inf
    assert result.lr_correlation == pytest.approx(-1.0, abs=1e-9)


def test_low_band_correlation_for_inverted_50hz() -> None:
    left = _sine(50.0, 0.5, 0.5)
    stereo = np.column_stack((left, -left))
    result = measure_timbre(stereo, _RATE)
    assert result.lr_correlation_below_150hz == pytest.approx(-1.0, abs=1e-3)


def test_raw_rise_time_on_linear_attack_click() -> None:
    rate = _RATE
    rise = 0.005
    # Lead-in then linear rise, matching the envelope ramp fixtures so LAT is
    # defined on the smoothed path (#24).
    t = np.arange(round((0.25 + 2 * rise) * rate)) / rate
    triangle = np.maximum(0.0, 1.0 - np.abs(t - 0.1 - rise) / rise)
    click = 0.6 * triangle * np.sin(2 * np.pi * 1_000.0 * t)
    result = measure_timbre(click, rate)
    # 10%→90% of a linear ramp of duration R is 0.8·R.
    assert result.rise_time_s == pytest.approx(0.8 * rise, abs=0.001)
    composed = describe_oneshot(click, rate, instrument="kick")
    # LAT stays as documented: 5 Hz smoothing broadens a fast ramp
    # (decay-envelope-measures.md: a 10 ms ramp reads ~71 ms).
    assert composed.envelope.attack_s is not None
    assert composed.envelope.attack_s > 0.05
    assert composed.envelope.log_attack_time == pytest.approx(
        math.log10(composed.envelope.attack_s), abs=1e-9
    )
    assert composed.timbre.rise_time_s == result.rise_time_s


def test_synthetic_kick_and_hat_band_ratios() -> None:
    rate = _RATE
    t = np.arange(round(0.4 * rate)) / rate
    # Descending sine sweep into the sub/body region.
    kick = np.sin(2 * np.pi * (80.0 - 40.0 * t) * t) * np.exp(-t / 0.12)
    kick_result = measure_timbre(kick, rate)
    assert kick_result.band_sub is not None and kick_result.band_air is not None
    assert kick_result.band_sub > kick_result.band_air
    assert kick_result.band_sub + kick_result.band_body > kick_result.band_mid

    rng = np.random.default_rng(75)
    noise = rng.normal(size=round(0.25 * rate))
    sos = butter(4, 4_000 / (rate / 2), btype="high", output="sos")
    hat = sosfilt(sos, noise)
    hat /= np.max(np.abs(hat))
    hat_result = measure_timbre(hat, rate)
    assert hat_result.band_air is not None and hat_result.band_sub is not None
    assert hat_result.band_air > hat_result.band_sub
    assert hat_result.band_air > hat_result.band_body


def test_undefined_measures_carry_reasons() -> None:
    silent = measure_timbre(np.zeros(round(0.1 * _RATE)), _RATE)
    assert silent.hit_loudness_db is None
    assert silent.undefined["hit_loudness_db"] == "silent"

    short = measure_timbre(np.ones(round(0.01 * _RATE)), _RATE)
    assert short.spectral_centroid_hz is None
    assert short.undefined["spectral_centroid_hz"] == "too_short"

    mono = measure_timbre(_sine(440.0, 0.2, 0.3), _RATE)
    assert mono.lr_correlation is None
    assert mono.undefined["lr_correlation"] == "mono"


@pytest.mark.parametrize("seconds", [0.03, 0.08])
def test_short_hit_loudness_without_padding(seconds: float) -> None:
    # 30 ms exercises the single-block branch (under the 50 ms window); 80 ms
    # exercises the sliding window. Zero-padding to 400 ms would read ~−30 dB.
    x = _sine(997.0, seconds, 0.1)
    assert len(x) / _RATE < 0.4
    result = measure_timbre(x, _RATE)
    assert result.hit_loudness_db == pytest.approx(-23.0, abs=0.3)


def test_loudness_cumsum_matches_direct_sliding_window() -> None:
    rng = np.random.default_rng(75)
    x = rng.normal(size=(round(0.3 * _RATE), 2)) * np.linspace(1.0, 0.0, round(0.3 * _RATE))[:, None]
    weighted = apply_k_weighting(x, _RATE)
    window = round(0.050 * _RATE)
    total = np.sum(weighted**2, axis=1)
    direct = np.convolve(total, np.ones(window) / window, mode="valid").max()
    expected = -0.691 + 10.0 * math.log10(direct)
    assert measure_timbre(x, _RATE).hit_loudness_db == pytest.approx(expected, abs=1e-6)


def test_rolloff_and_early_crest() -> None:
    sine = measure_timbre(_sine(1_000.0, 0.5, 0.5), _RATE)
    assert sine.rolloff_85_hz == pytest.approx(1_000.0, rel=0.05)
    assert sine.rolloff_95_hz == pytest.approx(1_000.0, rel=0.05)
    assert sine.early_crest_db == pytest.approx(20.0 * math.log10(math.sqrt(2.0)), abs=0.1)

    rng = np.random.default_rng(75)
    noise = rng.normal(size=round(0.5 * _RATE))
    broad = measure_timbre(noise / np.max(np.abs(noise)), _RATE)
    assert broad.rolloff_85_hz is not None and broad.rolloff_95_hz is not None
    assert broad.rolloff_85_hz < broad.rolloff_95_hz
    assert broad.rolloff_85_hz == pytest.approx(0.85 * _RATE / 2, rel=0.05)

    t = np.arange(round(0.3 * _RATE)) / _RATE
    hit = np.sin(2 * np.pi * 1_000.0 * t) * np.exp(-t / 0.01)
    assert measure_timbre(hit, _RATE).early_crest_db > sine.early_crest_db + 3.0


@pytest.mark.parametrize("tau", [0.010, 0.020])
def test_flatness_of_decaying_noise_tracks_tonality_not_decay(tau: float) -> None:
    rng = np.random.default_rng(75)
    t = np.arange(round(0.3 * _RATE)) / _RATE
    hit = rng.normal(size=len(t)) * np.exp(-t / tau)
    result = measure_timbre(hit, _RATE)
    assert result.flatness_attack is not None and result.flatness_body is not None
    assert result.flatness_body > 0.5
    assert result.flatness_attack > 0.5


def test_flatness_of_noise_burst_then_silence() -> None:
    rng = np.random.default_rng(76)
    x = np.zeros(round(0.3 * _RATE))
    x[: round(0.04 * _RATE)] = rng.normal(size=round(0.04 * _RATE))
    result = measure_timbre(x, _RATE)
    assert result.flatness_body is not None and result.flatness_body > 0.5


def test_low_band_correlation_undefined_without_low_energy() -> None:
    rng = np.random.default_rng(77)
    sos = butter(4, 4_000 / (_RATE / 2), btype="high", output="sos")
    left = sosfilt(sos, rng.normal(size=round(0.3 * _RATE)))
    right = sosfilt(sos, rng.normal(size=round(0.3 * _RATE)))
    result = measure_timbre(np.column_stack((left, right)), _RATE)
    assert result.lr_correlation_below_150hz is None
    assert result.undefined["lr_correlation_below_150hz"] == "no_low_band_energy"
    assert result.lr_correlation == pytest.approx(0.0, abs=0.1)


def test_undefined_mapping_is_read_only() -> None:
    result = measure_timbre(np.zeros(round(0.1 * _RATE)), _RATE)
    with pytest.raises(TypeError):
        result.undefined["hit_loudness_db"] = "x"  # type: ignore[index]


def test_input_validation() -> None:
    x = _sine(440.0, 0.1, 0.1)
    with pytest.raises(ValueError):
        measure_timbre(x, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        measure_timbre(x[: round(0.01 * 3000)], 3000)
    with pytest.raises(ValueError):
        measure_timbre(np.zeros((1000, 3)) + 0.1, _RATE)
    with pytest.raises(ValueError):
        describe_oneshot(np.zeros((5000, 3)) + 0.1, _RATE)


def test_timing_report_for_one_second_mono() -> None:
    x = _sine(440.0, 1.0, 0.5)
    measure_timbre(x, _RATE)
    runs = []
    for _ in range(9):
        start = time.perf_counter()
        measure_timbre(x, _RATE)
        runs.append((time.perf_counter() - start) * 1_000.0)
    median_ms = sorted(runs)[len(runs) // 2]
    print(f"measure_timbre 1 s mono median: {median_ms:.2f} ms (budget 10 ms, not asserted)")
    assert median_ms > 0.0
