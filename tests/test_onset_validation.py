"""Timing checks on in-memory signals with known sample positions."""

from __future__ import annotations

import numpy as np
import pytest

from ghostbreak.onset import detect
from ghostbreak.onset.detectors import METHODS
from ghostbreak.onset.synthetic import KINDS, make_clip
from ghostbreak.onset.validate import summarize, validate
from ghostbreak.samples.resample import TARGET_RATE


@pytest.mark.parametrize("kind", KINDS)
def test_insertion_sample_and_noise_floor(kind: str) -> None:
    lead = 1427
    clean = make_clip(kind, seed=22, leading_samples=lead, snr_db=np.inf)
    bare = make_clip(kind, seed=22, leading_samples=0, snr_db=np.inf)
    assert clean.onset_sample == lead
    assert np.flatnonzero(clean.samples)[0] == lead
    assert np.array_equal(clean.samples[lead:], bare.samples)

    noisy = make_clip(kind, seed=22, leading_samples=lead, snr_db=40)
    repeat = make_clip(kind, seed=22, leading_samples=lead, snr_db=40)
    assert noisy.onset_sample == lead
    assert np.array_equal(noisy.samples, repeat.samples)
    assert np.any(noisy.samples[:lead])
    signal_power = np.mean(bare.samples**2)
    noise_power = np.mean((noisy.samples - clean.samples) ** 2)
    assert 10 * np.log10(signal_power / noise_power) == pytest.approx(40, abs=0.3)


def test_soft_snare_fades_in_without_moving_ground_truth() -> None:
    lead = 769
    ramp = TARGET_RATE // 100
    base = make_clip("snare", seed=22, leading_samples=lead, snr_db=np.inf)
    soft = make_clip(
        "snare", seed=22, leading_samples=lead, snr_db=np.inf, attack_samples=ramp
    )
    assert soft.onset_sample == np.flatnonzero(soft.samples)[0] == lead
    # Compare relative gain so peak normalisation cancels.
    gain = soft.samples[lead : lead + ramp] / base.samples[lead : lead + ramp]
    np.testing.assert_allclose(gain / gain[-1], np.arange(1, ramp + 1) / ramp)


@pytest.mark.parametrize("method", METHODS)
def test_click_timing_and_report(method: str) -> None:
    clip = make_clip("click", seed=22, leading_samples=1427)
    clip.samples.flags.writeable = False
    result = detect(clip.samples, method)
    assert result.method == method
    assert 0 < result.confidence <= 1
    assert result.first_transient_s == result.leading_silence_s
    assert result.first_transient_s is not None
    estimate = result.first_transient_s * TARGET_RATE
    # With this seed and leads 1427–1490 the spectral errors peaked at 98.2 and 91.2.
    tolerance = {"flux": 102, "superflux": 95, "refined": 1, "frame512": 256}
    assert abs(estimate - clip.onset_sample) <= tolerance[method]
    if method in ("flux", "superflux"):
        # A quarter-hop shift should survive interpolation despite the early bias.
        shifted = make_clip("click", seed=22, leading_samples=clip.onset_sample + 16)
        time = detect(shifted.samples, method).first_transient_s
        assert time is not None
        assert time * TARGET_RATE - estimate == pytest.approx(16, abs=5)


@pytest.mark.parametrize("method", METHODS)
def test_no_attack_is_distinct_from_sample_zero(method: str) -> None:
    for samples in (np.zeros(4096), np.ones(4096), np.random.default_rng(42).normal(0, 1e-5, 4096)):
        miss = detect(samples, method)
        assert miss.first_transient_s is None
        assert miss.leading_silence_s is None
        assert miss.confidence == 0
    click = make_clip("click", seed=42, leading_samples=0)
    assert detect(click.samples, method).first_transient_s == 0


def test_large_hop_quantises_different_clicks_to_the_same_frame() -> None:
    times = []
    for lead in (1025, 1125, 1367, 1537):
        clip = make_clip("click", seed=22, leading_samples=lead)
        time = detect(clip.samples, "frame512").first_transient_s
        assert time is not None
        times.append(time)
    assert np.array(times) * TARGET_RATE == pytest.approx([1024, 1024, 1536, 1536])
    assert (times[2] - times[1]) * 1000 == pytest.approx(11.61, abs=0.005)


def test_metrics_use_signed_errors_and_count_misses_against_both_ticks() -> None:
    row = summarize("example", [-100, 200, 300, None])
    assert row.misses == 1
    assert row.bias == pytest.approx(400 / 3)
    assert row.spread == pytest.approx(np.std([-100, 200, 300]))
    assert row.within_174 == 0.25
    assert row.within_120 == 0.5


def test_synthetic_timing_budget() -> None:
    # Leave the full comparison to python -m ghostbreak.onset.validate.
    results = validate(seeds=(0, 1), leads=(0, 251, 1470), snrs_db=(20, 60))
    rows = {row.method: row for row in results}
    assert set(rows) == {"flux", "superflux", "refined", "frame512"}
    for row in rows.values():
        assert row.total == 48
        assert 0 <= row.within_174 <= row.within_120 <= 1
    refined = rows["refined"]
    assert refined.within_174 == 1
    assert refined.worst_absolute <= 32
    assert refined.spread < rows["flux"].spread
    assert rows["frame512"].within_120 < 1
