"""F5-D: DSP ops for sample-processing recipes (#105).

All audio is synthetic. Filters are checked against their measured response
on steady sines, gains against exact targets, and the gate against the size of
the steps it introduces.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from audio_factory import write_pcm_wav
from ghostbreak.samples import Recipe, RecipeError, dsp
from ghostbreak.samples.audio import read_audio
from ghostbreak.samples.pool import import_samples
from ghostbreak.samples.process import DspProcessingRecord, ProcessingRecord
from ghostbreak.samples.recipe import (
    FoldMonoOp,
    GainHitLoudnessOp,
    GainPeakOp,
    GateTailOp,
    HighpassOp,
    LeadingSilenceOp,
    LowpassOp,
    PadLeadingOp,
    ShortNamesOp,
    TrimTailOp,
)
from ghostbreak.timbre import apply_k_weighting, measure_hit_loudness, measure_timbre

RATE = 44100


def _sine(freq: float, seconds: float = 2.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return amp * np.sin(2.0 * np.pi * freq * t)


def _amplitude(signal: np.ndarray, freq: float) -> float:
    """Amplitude of ``freq`` in the middle half of ``signal`` (edges skipped)."""

    quarter = len(signal) // 4
    middle = signal[quarter : 3 * quarter]
    t = (np.arange(len(signal))[quarter : 3 * quarter]) / RATE
    return 2.0 * abs(np.mean(middle * np.exp(-2j * np.pi * freq * t)))


def _gain_db(filtered: np.ndarray, source: np.ndarray, freq: float) -> float:
    return 20.0 * math.log10(_amplitude(filtered, freq) / _amplitude(source, freq))


def _hit(
    seconds: float = 0.6,
    lead_s: float = 0.05,
    tau: float = 0.08,
    freq: float = 150.0,
    amp: float = 0.4,
) -> np.ndarray:
    frames = int(seconds * RATE)
    out = np.zeros(frames)
    start = int(lead_s * RATE)
    local = np.arange(frames - start) / RATE
    out[start:] = amp * np.exp(-local / tau) * np.sin(2 * np.pi * freq * local)
    return out.reshape(-1, 1)


def _sliding_k_loudness(audio: np.ndarray) -> float:
    """Independent restatement of the 50 ms K-weighted hit loudness."""

    weighted = apply_k_weighting(audio, RATE)
    power = np.sum(weighted**2, axis=1)
    window = round(0.050 * RATE)
    means = np.convolve(power, np.ones(window) / window, mode="valid")
    return -0.691 + 10.0 * math.log10(float(np.max(means)))


# --- hpf / lpf -------------------------------------------------------------


def _expected_db(kind: str, f: float, cutoff: float, order: int) -> float:
    """Net dB of a forward-backward bilinear Butterworth (magnitude squared)."""

    warped = math.tan(math.pi * f / RATE) / math.tan(math.pi * cutoff / RATE)
    ratio = warped if kind == "lowpass" else 1.0 / warped
    return -20.0 * math.log10(1.0 + ratio ** (2 * order))


@pytest.mark.parametrize("order", [1, 2, 4])
def test_hpf_response(order: int) -> None:
    cutoff = 400.0

    def measured(f: float) -> float:
        source = _sine(f)
        return _gain_db(dsp.highpass(source, cutoff, order).samples[:, 0], source, f)

    # Forward-backward squares the magnitude: -6.02 dB at the cutoff.
    assert measured(cutoff) == pytest.approx(-6.0206, abs=0.05)
    assert abs(measured(8000.0)) < 0.05
    for f in (200.0, 100.0, 50.0):
        assert measured(f) == pytest.approx(_expected_db("highpass", f, cutoff, order), abs=0.1)
    # Slope: 12 * order dB per octave once well below the cutoff.
    assert measured(50.0) - measured(100.0) == pytest.approx(-12.0 * order, abs=1.0)


@pytest.mark.parametrize("order", [1, 2, 4])
def test_lpf_response(order: int) -> None:
    cutoff = 2000.0

    def measured(f: float) -> float:
        source = _sine(f)
        return _gain_db(dsp.lowpass(source, cutoff, order).samples[:, 0], source, f)

    assert measured(cutoff) == pytest.approx(-6.0206, abs=0.05)
    assert measured(100.0) == pytest.approx(_expected_db("lowpass", 100.0, cutoff, order), abs=0.01)
    for f in (4000.0, 8000.0, 16000.0):
        assert measured(f) == pytest.approx(_expected_db("lowpass", f, cutoff, order), abs=0.1)
    assert measured(16000.0) < measured(4000.0) - 6.0 * order


def test_filters_attenuate_the_stopband_hard() -> None:
    low = _sine(30.0)
    high = _sine(15000.0)
    assert _gain_db(dsp.highpass(low, 300.0, 4).samples[:, 0], low, 30.0) < -80.0
    assert _gain_db(dsp.lowpass(high, 1000.0, 4).samples[:, 0], high, 15000.0) < -80.0


@pytest.mark.parametrize("kind", ["highpass", "lowpass"])
def test_filters_are_zero_phase_symmetric(kind: str) -> None:
    frames = 8193
    impulse = np.zeros((frames, 1))
    impulse[frames // 2, 0] = 1.0
    out = getattr(dsp, kind)(impulse, 1000.0, 3).samples[:, 0]
    assert np.max(np.abs(out)) > 0.01
    assert int(np.argmax(np.abs(out))) == frames // 2
    np.testing.assert_allclose(out, out[::-1], atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("kind", ["highpass", "lowpass"])
def test_filters_add_no_delay_to_a_passband_sine(kind: str) -> None:
    freq = 5000.0 if kind == "highpass" else 200.0
    source = _sine(freq)
    out = getattr(dsp, kind)(source, 1000.0, 2).samples[:, 0]
    quarter = len(source) // 4
    t = np.arange(len(source))[quarter:-quarter] / RATE
    carrier = np.exp(-2j * np.pi * freq * t)
    phase = np.angle(np.mean(out[quarter:-quarter] * carrier))
    reference = np.angle(np.mean(source[quarter:-quarter] * carrier))
    assert phase == pytest.approx(reference, abs=1e-3)


def test_filters_treat_stereo_channels_independently() -> None:
    left, right = _sine(100.0, 0.5), _sine(5000.0, 0.5)
    both = np.column_stack((left, right))
    for kind in (dsp.highpass, dsp.lowpass):
        together = kind(both, 800.0, 2).samples
        np.testing.assert_allclose(together[:, 0], kind(left, 800.0, 2).samples[:, 0])
        np.testing.assert_allclose(together[:, 1], kind(right, 800.0, 2).samples[:, 0])
        assert together.shape == both.shape


def test_filters_keep_length_and_handle_very_short_files() -> None:
    for frames in (1, 2, 5, 40):
        audio = np.linspace(-0.5, 0.5, frames)
        for kind in (dsp.highpass, dsp.lowpass):
            out = kind(audio, 1000.0, 4).samples
            assert out.shape == (frames, 1)
            assert np.isfinite(out).all()


def test_filters_reject_out_of_range_cutoff() -> None:
    with pytest.raises(ValueError, match="cutoff"):
        dsp.lowpass(_sine(100.0, 0.1), RATE / 2, 2)
    with pytest.raises(ValueError, match="cutoff"):
        dsp.highpass(_sine(100.0, 0.1), 0.0, 2)


# --- gain_peak -------------------------------------------------------------


@pytest.mark.parametrize("target_db", [0.0, -0.3, -6.0, -18.5, -60.0])
def test_gain_peak_hits_the_target_exactly(target_db: float) -> None:
    audio = _hit() * np.array([[1.0]])
    result = dsp.gain_to_peak(audio, target_db)
    assert float(np.max(np.abs(result.samples))) == pytest.approx(
        10.0 ** (target_db / 20.0), rel=1e-12
    )
    # A pure scale: shape is untouched.
    np.testing.assert_allclose(
        result.samples * 10.0 ** (-result.gain_db / 20.0), audio, atol=1e-12
    )


def test_gain_peak_uses_the_peak_over_both_channels() -> None:
    audio = np.column_stack((_sine(200.0, 0.2, 0.1), _sine(300.0, 0.2, 0.4)))
    out = dsp.gain_to_peak(audio, -3.0).samples
    assert float(np.max(np.abs(out))) == pytest.approx(10.0 ** (-3.0 / 20.0))
    # Channel balance is preserved.
    assert np.max(np.abs(out[:, 0])) / np.max(np.abs(out[:, 1])) == pytest.approx(0.25, rel=1e-3)


def test_gain_peak_boosts_and_attenuates_and_refuses_silence() -> None:
    quiet = dsp.gain_to_peak(_hit(amp=0.01), -1.0)
    loud = dsp.gain_to_peak(_hit(amp=3.0), -1.0)
    assert quiet.gain_db > 0.0 > loud.gain_db
    with pytest.raises(ValueError, match="silent"):
        dsp.gain_to_peak(np.zeros((100, 1)), -1.0)
    with pytest.raises(ValueError, match="0 dBFS"):
        dsp.gain_to_peak(_hit(), 0.5)


# --- gain_hit_loudness -----------------------------------------------------


@pytest.mark.parametrize("target_db", [-30.0, -20.0, -14.0, -9.0])
def test_gain_hit_loudness_hits_the_target(target_db: float) -> None:
    audio = _hit(amp=0.2)
    result = dsp.gain_to_hit_loudness(audio, target_db)
    assert not result.limited
    assert measure_hit_loudness(result.samples, RATE) == pytest.approx(target_db, abs=1e-9)
    assert _sliding_k_loudness(result.samples) == pytest.approx(target_db, abs=1e-9)
    assert measure_timbre(result.samples, RATE).hit_loudness_db == pytest.approx(
        target_db, abs=1e-9
    )
    assert result.loudness_after_db == pytest.approx(target_db, abs=1e-9)
    assert result.loudness_before_db == pytest.approx(_sliding_k_loudness(audio))
    assert result.gain_db == pytest.approx(target_db - result.loudness_before_db)


def test_gain_hit_loudness_measures_the_onset_window_not_the_tail() -> None:
    # A loud 20 ms click then a long quiet body: the onset decides the gain.
    audio = np.zeros((RATE, 1))
    audio[2000 : 2000 + 882, 0] = 0.5 * np.sin(2 * np.pi * 1000.0 * np.arange(882) / RATE)
    audio[8000:, 0] = 0.01 * np.sin(2 * np.pi * 1000.0 * np.arange(RATE - 8000) / RATE)
    result = dsp.gain_to_hit_loudness(audio, -25.0)
    onset_block = result.samples[2000 : 2000 + round(0.05 * RATE)]
    assert measure_hit_loudness(onset_block, RATE) == pytest.approx(
        measure_hit_loudness(result.samples, RATE), abs=1e-9
    )
    assert measure_hit_loudness(result.samples, RATE) == pytest.approx(-25.0, abs=1e-9)


def test_gain_hit_loudness_is_k_weighted_not_rms_or_peak() -> None:
    # Same peak, very different K-weighted loudness: a 25 Hz tone sits in
    # the RLB high-pass, a 3 kHz tone gets the shelf boost.
    low, mid = _sine(25.0, 0.5, 0.3), _sine(3000.0, 0.5, 0.3)
    gains = [dsp.gain_to_hit_loudness(x, -20.0).gain_db for x in (low, mid)]
    assert gains[0] - gains[1] > 8.0
    for x in (low, mid):
        assert measure_hit_loudness(dsp.gain_to_hit_loudness(x, -20.0).samples, RATE) == pytest.approx(
            -20.0, abs=1e-9
        )


def test_gain_hit_loudness_sums_stereo_channels() -> None:
    mono = _hit(amp=0.2)
    stereo = np.column_stack((mono[:, 0], mono[:, 0]))
    out_mono = dsp.gain_to_hit_loudness(mono, -20.0)
    out_stereo = dsp.gain_to_hit_loudness(stereo, -20.0)
    assert measure_hit_loudness(out_stereo.samples, RATE) == pytest.approx(-20.0, abs=1e-9)
    # Two identical channels carry twice the power, so need 3.01 dB less gain.
    assert out_mono.gain_db - out_stereo.gain_db == pytest.approx(10.0 * math.log10(2.0), abs=1e-9)


def test_gain_hit_loudness_never_clips() -> None:
    audio = _hit(amp=0.9)
    result = dsp.gain_to_hit_loudness(audio, -1.0)
    assert result.limited
    assert float(np.max(np.abs(result.samples))) == pytest.approx(1.0)
    assert result.loudness_after_db < -1.0
    assert result.loudness_after_db == pytest.approx(
        measure_hit_loudness(result.samples, RATE), abs=1e-9
    )


def test_gain_hit_loudness_refuses_silence_and_handles_short_files() -> None:
    with pytest.raises(ValueError, match="silent"):
        dsp.gain_to_hit_loudness(np.zeros((500, 1)), -20.0)
    short = _sine(1000.0, 0.01, 0.2)  # shorter than one 50 ms block
    result = dsp.gain_to_hit_loudness(short, -20.0)
    assert measure_hit_loudness(result.samples, RATE) == pytest.approx(-20.0, abs=1e-9)


# --- gate_tail -------------------------------------------------------------


def _gate_fixture() -> np.ndarray:
    """A 1 kHz decay with a -70 dB noise floor under it, 1 s long."""

    frames = RATE
    t = np.arange(frames) / RATE
    body = 0.8 * np.exp(-t / 0.05) * np.sin(2 * np.pi * 1000.0 * t)
    noise = 2.5e-4 * np.random.default_rng(3).standard_normal(frames)
    return (body + noise).reshape(-1, 1)


def test_gate_tail_closes_once_with_a_smooth_release() -> None:
    audio = _gate_fixture()
    result = dsp.gate_tail(audio, -50.0, 10.0, 20.0)
    assert result.gate_frame is not None and result.fade_length_frames == 882
    close, fade = result.gate_frame, result.fade_length_frames
    out = result.samples

    assert out.shape == audio.shape
    # Before the gate: bit-exact. After the fade: digital silence.
    np.testing.assert_array_equal(out[:close], audio[:close])
    assert np.all(out[close + fade :] == 0.0)
    # Within the fade the gain only falls, monotonically, from 1 to ~0.
    ratio = out[close : close + fade, 0] / audio[close : close + fade, 0]
    ok = np.abs(audio[close : close + fade, 0]) > 1e-6
    assert ratio[ok][0] == pytest.approx(1.0, abs=1e-3)
    assert np.all(np.diff(ratio[ok]) < 1e-9)
    assert ratio[ok][-1] < 1e-3

    # The gate sits after the last frame above -50 dB of peak, not before.
    peak = float(np.max(np.abs(audio)))
    threshold = peak * 10 ** (-50.0 / 20.0)
    last_loud = int(np.flatnonzero(np.abs(audio[:, 0]) > threshold)[-1])
    assert close == last_loud + 1 + 441


def test_gate_tail_adds_no_click() -> None:
    # A clean 100 Hz decay: the material itself moves very slowly, so any
    # step the gate adds stands out.
    t = np.arange(RATE) / RATE
    audio = (0.8 * np.exp(-t / 0.05) * np.sin(2 * np.pi * 100.0 * t)).reshape(-1, 1)

    def largest_step(signal: np.ndarray, lo: int, hi: int) -> float:
        return float(np.max(np.abs(np.diff(signal[lo:hi, 0]))))

    result = dsp.gate_tail(audio, -50.0, 10.0, 20.0)
    close, fade = result.gate_frame, result.fade_length_frames
    lo, hi = close - 2, close + fade + 2
    own = largest_step(audio, lo, hi)
    assert largest_step(result.samples, lo, hi) <= own * 1.001

    hard = audio.copy()
    hard[close:] = 0.0
    assert largest_step(hard, lo, hi) > 50.0 * own

    # Shorter releases are steeper; none comes near a hard cut.
    for release_ms in (1.0, 5.0):
        steps = largest_step(dsp.gate_tail(audio, -50.0, 10.0, release_ms).samples, lo, hi)
        assert steps < largest_step(hard, lo, hi) / 5.0
    quick = largest_step(dsp.gate_tail(audio, -50.0, 10.0, 1.0).samples, lo, hi)
    assert quick > own


def test_gate_tail_removes_the_noise_floor() -> None:
    audio = _gate_fixture()
    result = dsp.gate_tail(audio, -50.0, 10.0, 10.0)
    tail = result.samples[result.gate_frame + result.fade_length_frames :]
    assert tail.size > 0 and np.max(np.abs(tail)) == 0.0
    assert np.max(np.abs(audio[-1000:])) > 0.0


def test_gate_tail_leaves_a_file_that_never_goes_quiet() -> None:
    audio = _sine(300.0, 0.5, 0.5).reshape(-1, 1)
    result = dsp.gate_tail(audio, -60.0, 10.0, 10.0)
    assert result.gate_frame is None and result.fade_length_frames is None
    np.testing.assert_array_equal(result.samples, audio)
    assert result.samples is not audio


def test_gate_tail_shortens_the_fade_to_fit_and_ends_near_silence() -> None:
    audio = _hit(seconds=0.3, tau=0.01)
    result = dsp.gate_tail(audio, -40.0, 0.0, 500.0)
    close, fade = result.gate_frame, result.fade_length_frames
    assert close + fade == audio.shape[0]
    assert fade < round(0.5 * RATE)
    assert abs(result.samples[-1, 0]) < 1e-3 * np.max(np.abs(audio))


def test_gate_tail_is_relative_to_the_stereo_peak_and_refuses_silence() -> None:
    audio = _gate_fixture()
    stereo = np.column_stack((audio[:, 0], audio[:, 0] * 0.1))
    mono = dsp.gate_tail(audio, -50.0, 10.0, 10.0)
    both = dsp.gate_tail(stereo, -50.0, 10.0, 10.0)
    assert both.gate_frame == mono.gate_frame
    with pytest.raises(ValueError, match="silent"):
        dsp.gate_tail(np.zeros((100, 1)), -50.0, 10.0, 10.0)


# --- pad_leading -----------------------------------------------------------


@pytest.mark.parametrize("frames", [1, 441, 4410])
@pytest.mark.parametrize("channels", [1, 2])
def test_pad_leading_prepends_exactly_that_much_silence(frames: int, channels: int) -> None:
    audio = np.random.default_rng(5).uniform(-0.5, 0.5, (1000, channels))
    out = dsp.pad_leading(audio, frames).samples
    assert out.shape == (1000 + frames, channels)
    assert np.all(out[:frames] == 0.0)
    np.testing.assert_array_equal(out[frames:], audio)


def test_pad_leading_ms_and_frames_agree_in_a_recipe() -> None:
    audio = np.full((100, 1), 0.25)
    by_ms = Recipe((PadLeadingOp(ms=10.0),)).apply(audio, source_name="a.wav", pool_name=None)[0]
    by_frames = Recipe((PadLeadingOp(frames=441),)).apply(audio, source_name="a.wav", pool_name=None)[0]
    assert by_ms.shape == (541, 1)
    np.testing.assert_array_equal(by_ms, by_frames)
    assert PadLeadingOp(ms=2.5).pad_frames == round(2.5 * 44.1)


def test_pad_leading_moves_a_leading_silence_report() -> None:
    hit = np.zeros((RATE // 2, 1))
    hit[2205:, 0] = _hit()[: RATE // 2 - 2205, 0]
    plain = Recipe((LeadingSilenceOp(),)).apply(hit, source_name="a.wav", pool_name=None)[1]
    padded = Recipe((LeadingSilenceOp(), PadLeadingOp(frames=441))).apply(
        hit, source_name="a.wav", pool_name=None
    )
    out, record = padded
    assert plain.onset_frame is not None
    assert record.onset_frame == plain.onset_frame + 441
    assert record.leading_silence_frames == plain.leading_silence_frames + 441
    assert record.onset_ms == pytest.approx(plain.onset_ms + 10.0)
    assert record.pad_leading_frames == 441
    first_sound = int(np.flatnonzero(np.abs(out[:, 0]) > 0.0)[0])
    assert first_sound >= 441 + 2205


# --- recipe wiring and records ---------------------------------------------


def _all_dsp_recipe() -> Recipe:
    return Recipe(
        (
            HighpassOp(cutoff_hz=40.0, order=2),
            LowpassOp(cutoff_hz=12000.0),
            GateTailOp(threshold_db=-50.0),
            GainPeakOp(target_db=-3.0),
            PadLeadingOp(frames=100),
        )
    )


def test_recipe_runs_ops_in_canonical_order_and_records_them() -> None:
    audio = _gate_fixture()
    out, record = _all_dsp_recipe().apply(audio, source_name="k.wav", pool_name=None)
    assert isinstance(record, DspProcessingRecord)
    assert record.hpf and record.hpf_cutoff_hz == 40.0 and record.hpf_order == 2
    assert record.lpf and record.lpf_cutoff_hz == 12000.0 and record.lpf_order == 2
    assert record.gate_tail and record.gate_frame is not None
    assert record.gain_peak and not record.gain_hit_loudness
    assert record.pad_leading and record.pad_leading_frames == 100
    assert out.shape[0] == audio.shape[0] + 100
    assert float(np.max(np.abs(out))) == pytest.approx(10 ** (-3.0 / 20.0), rel=1e-12)
    assert np.all(out[:100] == 0.0)

    expected = dsp.highpass(audio, 40.0, 2).samples
    expected = dsp.lowpass(expected, 12000.0, 2).samples
    expected = dsp.gate_tail(expected, -50.0, 10.0, 10.0).samples
    expected = dsp.gain_to_peak(expected, -3.0).samples
    expected = dsp.pad_leading(expected, 100).samples
    np.testing.assert_array_equal(out, expected)


def test_recipe_gain_hit_loudness_records_before_and_after() -> None:
    out, record = Recipe((GainHitLoudnessOp(target_db=-18.0),)).apply(
        _hit(amp=0.1), source_name="k.wav", pool_name=None
    )
    assert record.gain_hit_loudness and not record.hit_loudness_limited
    assert record.hit_loudness_after_db == pytest.approx(-18.0, abs=1e-9)
    assert record.hit_loudness_gain_db == pytest.approx(
        -18.0 - record.hit_loudness_before_db
    )
    assert measure_hit_loudness(out, RATE) == pytest.approx(-18.0, abs=1e-9)


def test_recipes_without_dsp_ops_keep_the_plain_record() -> None:
    for recipe in (Recipe(), Recipe.from_flags(trim_tail=True, short_names=True)):
        _, record = recipe.apply(_hit(), source_name="a.wav", pool_name="a.wav")
        assert type(record) is ProcessingRecord


def test_from_flags_never_emits_dsp_ops_and_pad_leading_is_opt_in() -> None:
    dsp_names = {"hpf", "lpf", "gate_tail", "gain_peak", "gain_hit_loudness", "pad_leading"}
    for bits in range(32):
        recipe = Recipe.from_flags(
            trim_tail=bool(bits & 1),
            fold_mono=bool(bits & 2),
            report_leading_silence=bool(bits & 4),
            trim_leading=bool(bits & 8) and bool(bits & 4),
            short_names=bool(bits & 16),
        )
        assert not dsp_names & {op.name for op in recipe.ops}
    assert Recipe().ops == ()
    assert "pad_leading" not in Recipe.from_flags(
        trim_tail=True, fold_mono=True, report_leading_silence=True, short_names=True
    ).to_json()


def test_dsp_recipes_round_trip_through_canonical_json() -> None:
    recipe = Recipe(
        (
            TrimTailOp(),
            FoldMonoOp(),
            HighpassOp(cutoff_hz=30, order=3),
            LowpassOp(cutoff_hz=16000),
            GateTailOp(),
            GainHitLoudnessOp(target_db=-20),
            PadLeadingOp(ms=5),
            ShortNamesOp(),
        )
    )
    assert recipe.get("hpf").cutoff_hz == 30.0 and isinstance(recipe.get("hpf").cutoff_hz, float)
    text = recipe.to_json()
    assert Recipe.from_json(text) == recipe
    assert Recipe.from_json(text).to_json() == text
    assert Recipe.from_dict(json.loads(text)) == recipe
    assert Recipe(
        (HighpassOp(cutoff_hz=30.0, order=3),)
    ).to_json() == Recipe((HighpassOp(cutoff_hz=30, order=3),)).to_json()
    document = recipe.to_dict()["ops"]
    assert {"op": "pad_leading", "ms": 5.0} in document
    assert {"op": "gain_peak", "target_db": -3.0} not in document
    assert recipe.mutates_audio


def test_defaults_fill_in_when_parameters_are_omitted() -> None:
    recipe = Recipe.from_dict(
        {
            "schema": "ghostbreak.recipe",
            "version": 1,
            "ops": [{"op": "hpf", "cutoff_hz": 50}, {"op": "gate_tail"}],
        }
    )
    assert recipe.get("hpf").order == 2
    assert dataclasses.asdict(recipe.get("gate_tail")) == {
        "threshold_db": -60.0,
        "hold_ms": 10.0,
        "release_ms": 10.0,
    }


# --- validation ------------------------------------------------------------


def _doc(*ops: dict) -> dict:
    return {"schema": "ghostbreak.recipe", "version": 1, "ops": list(ops)}


@pytest.mark.parametrize(
    ("op", "message"),
    [
        ({"op": "hpf"}, "missing parameter.*cutoff_hz"),
        ({"op": "lpf"}, "missing parameter.*cutoff_hz"),
        ({"op": "gain_peak"}, "missing parameter.*target_db"),
        ({"op": "gain_hit_loudness"}, "missing parameter.*target_db"),
        ({"op": "pad_leading"}, "exactly one of frames or ms"),
        ({"op": "pad_leading", "frames": 10, "ms": 1.0}, "exactly one of frames or ms"),
        ({"op": "hpf", "cutoff_hz": 100, "q": 0.7}, "unknown parameter"),
        ({"op": "hpf", "cutoff_hz": "100"}, "must be a number"),
        ({"op": "hpf", "cutoff_hz": True}, "must be a number"),
        ({"op": "hpf", "cutoff_hz": None}, "must be a number"),
        ({"op": "hpf", "cutoff_hz": float("nan")}, "between"),
        ({"op": "hpf", "cutoff_hz": float("inf")}, "between"),
        ({"op": "hpf", "cutoff_hz": 5}, "between"),
        ({"op": "hpf", "cutoff_hz": 30000}, "between"),
        ({"op": "hpf", "cutoff_hz": 100, "order": 0}, "order must be between"),
        ({"op": "hpf", "cutoff_hz": 100, "order": 9}, "order must be between"),
        ({"op": "hpf", "cutoff_hz": 100, "order": 2.0}, "order must be an integer"),
        ({"op": "hpf", "cutoff_hz": 100, "order": True}, "order must be an integer"),
        ({"op": "lpf", "cutoff_hz": 25000}, "between"),
        ({"op": "gate_tail", "threshold_db": 0.0}, "threshold_db must be between"),
        ({"op": "gate_tail", "threshold_db": -200.0}, "threshold_db must be between"),
        ({"op": "gate_tail", "hold_ms": -1}, "hold_ms must be between"),
        ({"op": "gate_tail", "release_ms": 0}, "release_ms must be between"),
        ({"op": "gate_tail", "release_ms": "fast"}, "must be a number"),
        ({"op": "gain_peak", "target_db": 0.5}, "between"),
        ({"op": "gain_peak", "target_db": -90}, "between"),
        ({"op": "gain_peak", "target_db": [0]}, "must be a number"),
        ({"op": "gain_hit_loudness", "target_db": 1}, "between"),
        ({"op": "gain_hit_loudness", "target_db": -100}, "between"),
        ({"op": "pad_leading", "frames": 0}, "frames must be between"),
        ({"op": "pad_leading", "frames": -5}, "frames must be between"),
        ({"op": "pad_leading", "frames": 44101}, "frames must be between"),
        ({"op": "pad_leading", "frames": 1.5}, "frames must be an integer"),
        ({"op": "pad_leading", "frames": True}, "frames must be an integer"),
        ({"op": "pad_leading", "ms": 0}, "rounds to zero|between"),
        ({"op": "pad_leading", "ms": 0.01}, "rounds to zero"),
        ({"op": "pad_leading", "ms": -3}, "between"),
        ({"op": "pad_leading", "ms": 1001}, "between"),
        ({"op": "pad_leading", "ms": "10"}, "must be a number"),
    ],
)
def test_bad_parameters_are_refused(op: dict, message: str) -> None:
    with pytest.raises(RecipeError, match=message):
        Recipe.from_dict(_doc(op))


def test_constructors_validate_the_same_way() -> None:
    with pytest.raises(RecipeError):
        HighpassOp(cutoff_hz=-1.0)
    with pytest.raises(RecipeError):
        LowpassOp(cutoff_hz=1000.0, order=0)
    with pytest.raises(RecipeError):
        GainPeakOp(target_db=float("nan"))
    with pytest.raises(RecipeError):
        PadLeadingOp()
    with pytest.raises(RecipeError):
        PadLeadingOp(frames=1, ms=1.0)


def test_cross_op_rules() -> None:
    with pytest.raises(RecipeError, match="cannot both be used"):
        Recipe((GainPeakOp(target_db=-3.0), GainHitLoudnessOp(target_db=-20.0)))
    with pytest.raises(RecipeError, match="below lpf"):
        Recipe((HighpassOp(cutoff_hz=5000.0), LowpassOp(cutoff_hz=5000.0)))
    with pytest.raises(RecipeError, match="below lpf"):
        Recipe((HighpassOp(cutoff_hz=8000.0), LowpassOp(cutoff_hz=200.0)))
    Recipe((HighpassOp(cutoff_hz=100.0), LowpassOp(cutoff_hz=200.0)))


def test_op_order_is_enforced() -> None:
    names = [
        "leading_silence",
        "trim_tail",
        "fold_mono",
        "hpf",
        "lpf",
        "gate_tail",
        "gain_peak",
        "pad_leading",
        "short_names",
    ]
    ops = {
        "leading_silence": {"op": "leading_silence"},
        "trim_tail": {"op": "trim_tail"},
        "fold_mono": {"op": "fold_mono"},
        "hpf": {"op": "hpf", "cutoff_hz": 40},
        "lpf": {"op": "lpf", "cutoff_hz": 9000},
        "gate_tail": {"op": "gate_tail"},
        "gain_peak": {"op": "gain_peak", "target_db": -1},
        "pad_leading": {"op": "pad_leading", "frames": 10},
        "short_names": {"op": "short_names"},
    }
    assert Recipe.from_dict(_doc(*(ops[n] for n in names))).to_dict()["ops"][3]["op"] == "hpf"
    for early, late in zip(names, names[1:]):
        with pytest.raises(RecipeError, match="out of order"):
            Recipe.from_dict(_doc(ops[late], ops[early]))
    with pytest.raises(RecipeError, match="out of order"):
        Recipe.from_dict(_doc(ops["pad_leading"], {"op": "gain_hit_loudness", "target_db": -20}))
    with pytest.raises(RecipeError, match="out of order"):
        Recipe.from_dict(_doc({"op": "gain_hit_loudness", "target_db": -20}, ops["gate_tail"]))
    with pytest.raises(RecipeError, match="duplicate op"):
        Recipe.from_dict(_doc(ops["hpf"], ops["hpf"]))


# --- through the importer --------------------------------------------------


def test_import_samples_runs_dsp_recipes(tmp_path: Path) -> None:
    pcm = np.round(_hit(amp=0.2) * 8388607.0).astype(np.int32)
    source = tmp_path / "src" / "kick.wav"
    source.parent.mkdir()
    write_pcm_wav(source, pcm, RATE)
    pool = tmp_path / "set" / "AUDIO"

    recipe = Recipe((HighpassOp(cutoff_hz=30.0), GainPeakOp(target_db=-6.0), PadLeadingOp(ms=10.0)))
    result = import_samples([source], pool, recipe=recipe, dither_seed=1)
    sample = result.samples[0]
    assert not sample.byte_copied
    assert isinstance(sample.processing, DspProcessingRecord)
    assert sample.processing.pad_leading_frames == 441

    written = read_audio(sample.pool_path).samples
    assert written.shape[0] == pcm.shape[0] + 441
    assert np.all(written[:441] == 0.0)
    assert float(np.max(np.abs(written))) == pytest.approx(10 ** (-6.0 / 20.0), abs=1e-6)

    # The same source with an empty recipe is still a byte copy.
    plain = import_samples([source], tmp_path / "plain" / "AUDIO", recipe=Recipe())
    assert plain.samples[0].byte_copied
    assert plain.samples[0].pool_path.read_bytes() == source.read_bytes()
