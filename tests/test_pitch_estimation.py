"""Reproduce the synthetic measurements in docs/research/pitch-estimation.md."""

import math
from collections.abc import Iterator

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from ghostbreak.pitch import estimate_pitch

_RATE = 44_100
_METHODS = ("yin", "pyin", "spectrum")


def _tone(hz: float, t: np.ndarray, phase: float = 0.0) -> np.ndarray:
    return np.sin(2 * np.pi * hz * t + phase)


def _hits() -> Iterator[tuple[str, np.ndarray, float, float | None]]:
    rng = np.random.default_rng(25)
    t = np.arange(round(0.200 * _RATE)) / _RATE
    for start, end in [(70, 45), (85, 55), (95, 60), (105, 70)]:
        # Integrate a linear glide that settles at 80 ms. Leave a noisy click
        # on the front so including the attack would change the measurement.
        glide = np.minimum(t, 0.080)
        cycles = end * t + (start - end) * (glide - glide**2 / 0.160)
        for decay in (0.080, 0.140, 0.220):
            x = np.exp(-t / decay) * np.sin(2 * np.pi * cycles + rng.uniform(0, 2 * np.pi))
            x[:150] += rng.normal(size=150)
            yield "kick", x, end, start - (start - end) * 0.0325 / 0.080

    for hz in (90, 130, 180, 240):
        for harmonic in (0.2, 0.7, 1.5):
            x = _tone(hz, t) + harmonic * _tone(2 * hz, t)
            yield "tom", x * np.exp(-t / 0.120), hz, None

    for hz in (160, 205, 260):
        for noise in (0.10, 0.20, 0.30, 0.40):
            x = _tone(hz, t) + noise * rng.normal(size=len(t))
            yield "snare", x * np.exp(-t / 0.090), hz, None


def _error(hz: float, target: float) -> float:
    return abs(1200 * math.log2(hz / target))


def _report(method: str, name: str, errors: list[float]) -> None:
    stats = f"mean={np.mean(errors):.2f} max={max(errors):.2f}" if errors else "unvoiced"
    print(f"{method} {name} n={len(errors)} {stats}")


@pytest.mark.parametrize("method", _METHODS)
def test_pitched_bodies_and_kick_sweeps(method: str) -> None:
    bodies, starts, ends = [], [], []
    for instrument, x, target, early in _hits():
        result = estimate_pitch(x, _RATE, instrument=instrument, method=method)
        assert result.f0_hz is not None
        assert 0.5 <= result.voiced_prob <= 1
        assert result.method == method
        bodies.append(_error(result.f0_hz, target))
        if early is not None:
            assert result.f0_start_hz is not None and result.f0_end_hz is not None
            assert result.f0_start_hz > result.f0_end_hz
            starts.append(_error(result.f0_start_hz, early))
            ends.append(_error(result.f0_end_hz, target))
        else:
            assert result.f0_start_hz is result.f0_end_hz is None

    octaves = sum(e >= 1100 and abs(e - 1200 * round(e / 1200)) <= 100 for e in bodies)
    for name, errors in (("body", bodies), ("start", starts), ("end", ends)):
        _report(method, name, errors)
    print(f"{method} body octave errors {octaves}/{len(bodies)}")
    assert len(bodies) == 36 and len(starts) == len(ends) == 12
    assert octaves == 0
    assert max(bodies) < 25 and max(ends) < 25
    assert max(starts) < (25 if method == "spectrum" else 120)


@pytest.mark.parametrize("method", _METHODS)
def test_noise_bursts(method: str) -> None:
    rng = np.random.default_rng(26)
    for frames in (2048, 7056):
        t = np.arange(frames) / _RATE
        for i in range(32):
            noise = rng.normal(size=frames)
            if i % 2:
                # Put energy in the search band as well as testing white noise.
                noise = gaussian_filter1d(noise, 0.0004 * _RATE)
            noise *= np.exp(-t / 0.040)
            result = estimate_pitch(noise, _RATE, instrument="snare", method=method)
            assert result.f0_hz is result.f0_start_hz is result.f0_end_hz is None
            assert result.midi_note is result.cents is None
            assert 0 <= result.voiced_prob < 0.5


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("frames", [2048, 3528])
def test_40_hz(method: str, frames: int) -> None:
    t = np.arange(frames) / _RATE
    errors = []
    for phase in np.linspace(0, np.pi, 16, endpoint=False):
        body = np.exp(-t / 0.100) * _tone(40, t, phase)
        x = np.r_[np.zeros(round(0.005 * _RATE)), body]
        result = estimate_pitch(x, _RATE, instrument="kick", method=method)
        assert result.window_s == pytest.approx(frames / _RATE)
        assert result.f0_start_hz is result.f0_end_hz is None
        if result.f0_hz is not None:
            errors.append(_error(result.f0_hz, 40))
    _report(method, f"40 Hz ({frames})", errors)
    if frames == 2048 and method in ("yin", "pyin"):
        assert not errors
    else:
        assert len(errors) == 16 and max(errors) < 30


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("harmonic", [2, 3])
def test_subharmonic_requires_evidence(method: str, harmonic: int) -> None:
    t = np.arange(_RATE // 5) / _RATE
    peak = _tone(55 * harmonic, t)
    for level, target in [(0, 55 * harmonic), (0.5, 55)]:
        x = peak + level * _tone(55, t)
        result = estimate_pitch(x, _RATE, instrument="kick", method=method)
        assert result.f0_hz is not None
        assert _error(result.f0_hz, target) < 20


@pytest.mark.parametrize("cents", [-23, 31])
def test_default_and_signed_display_without_mutating_input(cents: int) -> None:
    rate = 48_000
    x = _tone(440 * 2 ** (cents / 1200), np.arange(rate // 5) / rate)
    x.flags.writeable = False
    result = estimate_pitch(x, rate, instrument="tom")
    assert result.method == "spectrum"
    assert result.window_s == 0.080
    assert result.midi_note == 69
    assert result.cents == pytest.approx(cents, abs=1)


@pytest.mark.parametrize("instrument", ["hat", "cymbal", "clap"])
def test_unvoiced_classes_even_with_a_resonance(instrument: str) -> None:
    x = _tone(500, np.arange(_RATE // 5) / _RATE)
    result = estimate_pitch(x, _RATE, instrument=instrument)
    assert result.f0_hz is result.f0_start_hz is result.f0_end_hz is None
    assert result.midi_note is result.cents is None
    assert result.voiced_prob == result.window_s == 0


@pytest.mark.parametrize("method", _METHODS)
def test_insufficient_evidence(method: str) -> None:
    high = _tone(1200, np.arange(8000) / _RATE)
    for x in (np.array([]), np.ones(5000), np.arange(400), high):
        result = estimate_pitch(x, _RATE, instrument="kick", method=method)
        assert result.f0_hz is result.f0_start_hz is result.f0_end_hz is None
        assert result.midi_note is result.cents is None


def test_probabilistic_threshold_can_abstain_with_nonzero_score() -> None:
    t = np.arange(_RATE // 5) / _RATE
    x = (_tone(200, t) + np.random.default_rng(25).normal(size=len(t))) * np.exp(-t / 0.1)
    result = estimate_pitch(x, _RATE, instrument="snare", method="pyin")
    assert 0 < result.voiced_prob < 0.5
    assert result.f0_hz is None
