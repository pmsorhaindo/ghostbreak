"""Swept-sine alias rejection and the designed stopband."""

from __future__ import annotations

import numpy as np
from scipy.signal import freqz

from ghostbreak.samples.resample import (
    DESIGN_ATTEN_DB,
    STOPBAND_HZ,
    TARGET_RATE,
    polyphase_filter,
    resample_to_44100,
)

# Measured on SciPy 1.18.1 / NumPy 2.5.5 with the chirps in this test:
#   96 kHz passband residual -117.5 dB; RMS from 23 kHz through the sweep -114.6 dB
#   48 kHz passband residual -116.7 dB; RMS from 23.0 to 23.4 kHz -102.1 dB
# The 48 kHz figure is the stricter one: that sweep only has time to sit in the
# top of the stopband. Gates stay above the measurement and far below the
# default Kaiser beta=5 result (about -11 dB at 23 kHz).
PASSBAND_ERROR_LIMIT_DB = -100.0
ALIAS_RMS_LIMIT_DB = -96.0


def _chirp(
    frames: int, sample_rate: int, f0: float, f1: float, seconds: float, amplitude: float = 0.5
) -> tuple[np.ndarray, float]:
    time = np.arange(frames) / sample_rate
    rate = (f1 - f0) / seconds
    phase = 2 * np.pi * (f0 * time + 0.5 * rate * time * time)
    return amplitude * np.sin(phase), rate


def _swept_levels(src_rate: int, seconds: float, f0: float, f1: float) -> tuple[float, float]:
    frames = int(round(seconds * src_rate))
    source, rate = _chirp(frames, src_rate, f0, f1, seconds)
    converted = resample_to_44100(source, src_rate)
    times = np.arange(converted.shape[0]) / TARGET_RATE
    reference, _ = _chirp(converted.shape[0], TARGET_RATE, f0, f1, seconds)
    instantaneous = f0 + rate * times
    guard = np.zeros(converted.shape[0], dtype=bool)
    guard[:2000] = True
    guard[-2000:] = True
    audible = (instantaneous >= 2000) & (instantaneous <= 15000) & ~guard
    original = reference[audible]
    actual = converted[audible]
    gain = float(np.dot(actual, original) / np.dot(original, original))
    error = actual - gain * original
    error_db = 20 * np.log10(
        np.sqrt(np.mean(error**2)) / np.sqrt(np.mean(original**2))
    )
    rejected = (instantaneous >= 23000) & (instantaneous <= f1 - 200) & ~guard
    leaked = converted[rejected]
    alias_db = 20 * np.log10(
        np.sqrt(np.mean(leaked**2)) / np.sqrt(np.mean(original**2))
    )
    return float(error_db), float(alias_db)


def test_swept_sine_aliases_stay_under_the_stated_floor() -> None:
    error_96, alias_96 = _swept_levels(96000, 1.0, 500.0, 42000.0)
    error_48, alias_48 = _swept_levels(48000, 2.0, 200.0, 23600.0)
    assert error_96 <= PASSBAND_ERROR_LIMIT_DB
    assert alias_96 <= ALIAS_RMS_LIMIT_DB
    assert error_48 <= PASSBAND_ERROR_LIMIT_DB
    assert alias_48 <= ALIAS_RMS_LIMIT_DB


def test_stopband_from_the_new_nyquist_meets_96_db() -> None:
    for src_rate in (48000, 96000):
        _up, _down, coeffs = polyphase_filter(src_rate)
        frequencies, response = freqz(coeffs, worN=262144, fs=_up * src_rate)
        magnitude = 20 * np.log10(np.maximum(np.abs(response), 1e-20))
        stop = frequencies >= STOPBAND_HZ
        audible = (frequencies >= 20) & (frequencies <= 20_000)
        assert float(np.max(magnitude[stop])) <= -DESIGN_ATTEN_DB
        assert float(np.max(np.abs(magnitude[audible]))) <= 0.05


def test_impulse_stays_on_the_source_timebase() -> None:
    source = np.zeros(4800)
    source[1000] = 0.5
    converted = resample_to_44100(source, 48000)
    expected = int(round(1000 * TARGET_RATE / 48000))
    assert int(np.argmax(np.abs(converted))) == expected
