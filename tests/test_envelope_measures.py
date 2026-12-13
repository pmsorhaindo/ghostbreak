"""One-shot measures on synthetic signals. No audio files are involved."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ghostbreak.envelope import measure_envelope
from ghostbreak.envelope.measures import _attack


def _hit(rate: int, t60: float, length: float | None = None) -> np.ndarray:
    t = np.arange(round((length or 2 * t60) * rate)) / rate
    return 0.6 * 10 ** (-3 * t / t60) * np.cos(2 * np.pi * 1000 * t)


def _ramp(rate: int, rise: float) -> np.ndarray:
    t = np.arange(round((0.25 + 2 * rise) * rate)) / rate
    triangle = np.maximum(0, 1 - np.abs(t - 0.1 - rise) / rise)
    return 0.6 * triangle * np.sin(2 * np.pi * 1000 * t)


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("t60", [0.06, 0.3, 1.2])
def test_exponential_decay(rate: int, t60: float) -> None:
    result = measure_envelope(_hit(rate, t60), rate)
    assert result.valid
    assert result.t20_s == pytest.approx(t60, rel=0.01)
    assert result.t30_s == pytest.approx(t60, rel=0.01)
    assert result.decay == ("t30_s", result.t30_s)
    assert result.decay_20db_s == pytest.approx(t60 / 3, abs=0.002)
    assert result.decay_40db_s == pytest.approx(2 * t60 / 3, abs=0.002)
    assert result.noise_floor_db == -90
    assert result.tail_to_floor_s == pytest.approx(84 * t60 / 60, abs=0.002)


@pytest.mark.parametrize("rate", [44100, 48000])
@pytest.mark.parametrize("rise", [0.2, 0.4])
def test_linear_rise_and_fall(rate: int, rise: float) -> None:
    result = measure_envelope(_ramp(rate, rise), rate)
    assert result.valid
    # Equal efforts span 10% to 100%. Allow for the 5 Hz low-pass.
    assert result.attack_s == pytest.approx(0.9 * rise, abs=0.004)
    assert result.log_attack_time == pytest.approx(math.log10(0.9 * rise), abs=0.01)
    assert result.temporal_centroid_s == pytest.approx(0.1 + rise, abs=1 / rate)
    assert result.effective_duration_s == pytest.approx(1.2 * rise, abs=0.016)
    # A linear amplitude ramp has a curved dB decay. Preserve the fallback unit.
    assert result.t30_s is None and result.t20_s is None
    assert result.decay == ("decay_40db_s", result.decay_40db_s)


def test_weakest_effort_skips_a_slow_lead_in() -> None:
    envelope = np.interp(np.arange(109), [0, 100, 108], [0, 0.2, 1])
    assert _attack(envelope, 1000) == 0.008


def test_filter_broadens_a_fast_attack() -> None:
    result = measure_envelope(_ramp(48000, 0.01), 48000)
    assert result.attack_s == pytest.approx(0.071, abs=0.001)


def test_quiet_echo_counts_toward_the_gate_but_not_duration() -> None:
    burst = _ramp(48000, 0.4)
    faint = measure_envelope(np.r_[burst, 0.1 * burst], 48000)
    audible = measure_envelope(np.r_[burst, 0.25 * burst], 48000)
    # Only the second echo clears the 15% centroid threshold. Neither clears 40%.
    assert faint.temporal_centroid_s == pytest.approx(0.5, abs=0.001)
    assert 0.6 < audible.temporal_centroid_s < 0.7
    assert faint.effective_duration_s == pytest.approx(audible.effective_duration_s)
    assert faint.tail_to_floor_s > 1.4


def test_stereo_sum_and_cancellation() -> None:
    hit = _hit(48000, 0.3)
    stereo = np.column_stack((hit, 0.5 * hit))
    stereo.setflags(write=False)
    assert measure_envelope(stereo, 48000) == measure_envelope(stereo.mean(axis=1), 48000)
    cancelled = measure_envelope(np.column_stack((hit, -hit)), 48000)
    assert not cancelled.valid
    assert "silent" in cancelled.flags


def test_dc_removed_before_measuring_on_a_copy() -> None:
    samples = _hit(48000, 0.3)[:, None] + 0.02
    original = samples.copy()
    result = measure_envelope(samples, 48000)
    assert np.array_equal(samples, original)
    assert not result.valid and "dc_offset" in result.flags
    assert result.decay is None
    assert result.t30_s == pytest.approx(0.3, rel=0.01)
    assert result.noise_floor_db == -90


def test_fading_end_is_neither_dc_nor_a_known_gate() -> None:
    t = np.arange(14400) / 48000
    result = measure_envelope(0.6 * 10 ** (-3 * t / 0.3), 48000)
    assert result.valid
    assert result.t30_s == pytest.approx(0.3, rel=0.01)
    assert result.tail_to_floor_s is None


def test_noise_floor_limits_the_useful_range() -> None:
    hit = _hit(48000, 0.3)
    noise = np.random.default_rng(24).standard_normal(len(hit))
    low = measure_envelope(hit + 0.0001 * noise, 48000)
    assert low.valid
    assert low.noise_floor_db == pytest.approx(-72, abs=1)
    assert low.tail_to_floor_s == pytest.approx(0.34, abs=0.01)
    high = measure_envelope(hit + 0.01 * noise, 48000)
    assert not high.valid and "high_floor" in high.flags
    assert high.noise_floor_db == pytest.approx(-32, abs=1)
    assert high.t20_s is None and high.t30_s is None
    assert high.decay_40db_s is None
    assert high.decay is None


def test_clipping_detected_before_downmix() -> None:
    hit = _hit(44100, 0.3)
    stereo = np.column_stack((hit, np.clip(hit, -0.3, 0.3)))
    result = measure_envelope(stereo, 44100)
    assert not result.valid and "clipping" in result.flags
    assert result.decay is None


def test_reverberant_tail_makes_one_decay_misleading() -> None:
    dry = _hit(48000, 0.12, 1.2)
    tail = _hit(48000, 0.9, 1.2)
    result = measure_envelope(dry + 0.06 * tail, 48000)
    assert not result.valid and "long_tail" in result.flags
    assert result.tail_to_floor_s > 0.8
    assert result.decay is None


def test_loop_is_not_applicable() -> None:
    result = measure_envelope(np.tile(_hit(44100, 0.1), 4), 44100, is_loop=True)
    assert not result.valid and result.flags == ("loop",)
    assert result.log_attack_time is None and result.decay is None


def test_no_measurable_hit() -> None:
    assert measure_envelope(np.zeros(4800), 48000).flags == ("silent",)
    assert measure_envelope(np.zeros(20), 48000).flags == ("too_short",)
    late = measure_envelope(np.r_[np.zeros(4800), 0.5], 48000)
    assert not late.valid and "unfinished_tail" in late.flags


@pytest.mark.parametrize("samples", [np.zeros((4800, 3)), np.array([np.nan])])
def test_invalid_audio(samples: np.ndarray) -> None:
    with pytest.raises(ValueError):
        measure_envelope(samples, 48000)
