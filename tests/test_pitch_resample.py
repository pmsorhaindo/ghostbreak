"""F5-F: the ``pitch_resample`` recipe op (#105).

All audio is synthetic. Pitch is checked on steady sines (zero-crossing
frequency, amplitude at a bin), aliasing against a naive decimation that
would fail the same test, and the op's validation and ordering through
``Recipe``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from audio_factory import write_pcm_wav
from ghostbreak.onset.detectors import detect
from ghostbreak.samples import Recipe, RecipeError, dsp
from ghostbreak.samples.audio import read_audio
from ghostbreak.samples.pool import import_samples
from ghostbreak.samples.process import DspProcessingRecord
from ghostbreak.samples.recipe import (
    FoldMonoOp,
    GainPeakOp,
    HighpassOp,
    LeadingSilenceOp,
    PadLeadingOp,
    PitchResampleOp,
    ShortNamesOp,
    TrimTailOp,
)

RATE = 44100


def _sine(freq: float, seconds: float = 1.0, amp: float = 0.5, phase: float = 0.3) -> np.ndarray:
    t = np.arange(int(round(seconds * RATE))) / RATE
    return amp * np.sin(2.0 * np.pi * freq * t + phase)


def _measured_hz(signal: np.ndarray) -> float:
    """Frequency from upward zero crossings in the middle 80% of ``signal``."""

    cut = len(signal) // 10
    middle = signal[cut : len(signal) - cut]
    rising = np.flatnonzero((middle[:-1] < 0.0) & (middle[1:] >= 0.0))
    assert rising.size > 10
    # Linear interpolation of each crossing instant.
    frac = -middle[rising] / (middle[rising + 1] - middle[rising])
    when = rising + frac
    cycles = rising.size - 1
    return cycles * RATE / (when[-1] - when[0])


def _amplitude(signal: np.ndarray, freq: float) -> float:
    """Amplitude of ``freq`` in the middle half of ``signal`` (edges skipped)."""

    quarter = len(signal) // 4
    middle = signal[quarter : 3 * quarter]
    t = np.arange(len(signal))[quarter : 3 * quarter] / RATE
    return 2.0 * abs(np.mean(middle * np.exp(-2j * np.pi * freq * t)))


def _middle_rms(signal: np.ndarray) -> float:
    quarter = len(signal) // 4
    return float(np.sqrt(np.mean(signal[quarter : 3 * quarter] ** 2)))


def _db(value: float, reference: float) -> float:
    return 20.0 * math.log10(max(value, 1e-300) / reference)


def _pitch(samples: np.ndarray, semitones: float) -> np.ndarray:
    return dsp.pitch_resample(samples, semitones).samples


def _noise(frames: int, channels: int, seed: int = 7) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-0.8, 0.8, size=(frames, channels))


# --- identity ---------------------------------------------------------------


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("zero", [0, 0.0, -0.0])
def test_zero_semitones_is_an_exact_copy(channels: int, zero: float) -> None:
    audio = _noise(1234, channels)
    result = dsp.pitch_resample(audio, zero)
    assert result.samples.shape == audio.shape
    assert np.array_equal(result.samples, audio)
    assert result.ratio == 1.0
    assert (result.frames_in, result.frames_out) == (1234, 1234)
    assert not np.shares_memory(result.samples, audio)


def test_zero_semitones_accepts_one_dimensional_mono_and_returns_framed() -> None:
    audio = _noise(100, 1)[:, 0]
    out = dsp.pitch_resample(audio, 0.0).samples
    assert out.shape == (100, 1)
    assert np.array_equal(out[:, 0], audio)


def test_input_is_never_modified() -> None:
    audio = _noise(900, 2)
    before = audio.copy()
    _pitch(audio, 5.0)
    _pitch(audio, -5.0)
    assert np.array_equal(audio, before)


def test_result_is_deterministic() -> None:
    audio = _noise(700, 2)
    assert np.array_equal(_pitch(audio, 3.3), _pitch(audio, 3.3))


# --- pitch and duration -------------------------------------------------------


@pytest.mark.parametrize(
    ("semitones", "freq"),
    [
        (12.0, 440.0),
        (-12.0, 440.0),
        (7.0, 440.0),
        (-7.0, 1000.0),
        (1.0, 3000.0),
        (-1.0, 3000.0),
        (0.37, 2000.0),
        (24.0, 300.0),
        (-24.0, 4000.0),
    ],
)
def test_fundamental_scales_by_two_to_the_semitones_over_twelve(
    semitones: float, freq: float
) -> None:
    out = _pitch(_sine(freq), semitones)[:, 0]
    expected = freq * 2.0 ** (semitones / 12.0)
    assert _measured_hz(out) == pytest.approx(expected, rel=2e-4)


def test_plus_twelve_doubles_frequency_and_halves_duration() -> None:
    source = _sine(500.0)
    result = dsp.pitch_resample(source, 12.0)
    assert result.ratio == 2.0
    assert result.frames_out == len(source) // 2
    assert result.samples.shape == (len(source) // 2, 1)
    assert _measured_hz(result.samples[:, 0]) == pytest.approx(1000.0, rel=1e-4)


def test_minus_twelve_halves_frequency_and_doubles_duration() -> None:
    source = _sine(2000.0)
    result = dsp.pitch_resample(source, -12.0)
    assert result.ratio == 0.5
    assert result.frames_out == len(source) * 2
    assert _measured_hz(result.samples[:, 0]) == pytest.approx(1000.0, rel=1e-4)


def test_plus_seven_matches_the_equal_tempered_fifth() -> None:
    source = _sine(440.0)
    result = dsp.pitch_resample(source, 7.0)
    assert result.ratio == 2.0 ** (7.0 / 12.0)
    assert result.frames_out == round(len(source) / 2.0 ** (7.0 / 12.0))
    assert _measured_hz(result.samples[:, 0]) == pytest.approx(440.0 * 2.0 ** (7.0 / 12.0), rel=1e-4)


@pytest.mark.parametrize("semitones", [-24.0, -13.5, -1.0, 0.5, 7.0, 19.25, 24.0])
def test_duration_is_input_over_ratio(semitones: float) -> None:
    frames = 10_007
    result = dsp.pitch_resample(_noise(frames, 1), semitones)
    expected = round(frames / 2.0 ** (semitones / 12.0))
    assert result.frames_out == result.samples.shape[0] == expected
    assert result.frames_in == frames


def test_pitch_down_then_up_recovers_the_signal() -> None:
    source = _sine(800.0, seconds=0.5) * np.hanning(RATE // 2)
    there = _pitch(source, -12.0)
    back = _pitch(there, 12.0)[:, 0]
    n = min(len(back), len(source))
    assert np.max(np.abs(back[:n] - source[:n])) < 2e-3


def test_passband_amplitude_is_preserved() -> None:
    for semitones, freq in [(12.0, 1000.0), (7.0, 3000.0), (-12.0, 6000.0), (-5.0, 8000.0), (24.0, 400.0)]:
        out = _pitch(_sine(freq, seconds=1.5), semitones)[:, 0]
        shifted = freq * 2.0 ** (semitones / 12.0)
        assert abs(_db(_amplitude(out, shifted), 0.5)) < 0.05, (semitones, freq)


def test_dc_gain_is_unity() -> None:
    constant = np.full((5000, 1), 0.25)
    for semitones in (-24.0, -7.0, 3.0, 12.0, 24.0):
        out = _pitch(constant, semitones)
        quarter = len(out) // 4
        assert np.allclose(out[quarter : 3 * quarter], 0.25, atol=1e-12)


def test_chunking_does_not_change_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    audio = _noise(3000, 2)
    whole = _pitch(audio, 5.0)
    monkeypatch.setattr(dsp, "_PITCH_CHUNK_WEIGHTS", 1)
    assert np.array_equal(_pitch(audio, 5.0), whole)


def test_a_full_scale_input_overshoots_only_slightly() -> None:
    out = _pitch(_sine(100.0, amp=1.0), 7.0)
    assert np.isfinite(out).all()
    assert float(np.max(np.abs(out))) < 1.01


# --- anti-aliasing ----------------------------------------------------------


def _naive_decimate_by_two(samples: np.ndarray) -> np.ndarray:
    return samples[::2]


@pytest.mark.parametrize("freq", [14_000.0, 15_000.0, 16_000.0])
def test_pitching_up_removes_content_that_would_alias(freq: float) -> None:
    # +12 st would put `freq` at 2*freq > Nyquist, which folds to 44100 - 2*freq.
    source = _sine(freq, seconds=1.0, amp=0.5)
    alias_hz = RATE - 2.0 * freq
    assert 0.0 < alias_hz < RATE / 2.0

    naive = _naive_decimate_by_two(source)
    assert abs(_db(_amplitude(naive, alias_hz), 0.5)) < 0.1, "control: naive decimation aliases at full level"

    out = _pitch(source, 12.0)[:, 0]
    assert _db(_amplitude(out, alias_hz), 0.5) < -80.0
    assert _db(_middle_rms(out), 0.5 / math.sqrt(2.0)) < -80.0


def test_alias_suppression_holds_across_fractional_shifts_and_stereo() -> None:
    source = np.stack([_sine(15_000.0), _sine(16_000.0, phase=1.0)], axis=1)
    for semitones in (7.0, 12.0, 19.5, 24.0):
        out = _pitch(source, semitones)
        for channel in range(2):
            level = _middle_rms(out[:, channel])
            assert _db(level, 0.5 / math.sqrt(2.0)) < -60.0, (semitones, channel)


def test_a_chord_keeps_the_audible_partial_and_drops_the_aliasing_one() -> None:
    source = _sine(1_000.0, amp=0.25) + _sine(16_000.0, amp=0.25, phase=1.1)
    out = _pitch(source, 12.0)[:, 0]
    assert abs(_db(_amplitude(out, 2_000.0), 0.25)) < 0.05
    assert _db(_amplitude(out, RATE - 32_000.0), 0.25) < -80.0


def test_pitching_down_rejects_spectral_images() -> None:
    # -12 st on 10 kHz gives 5 kHz; an unfiltered 2x interpolation would also
    # leave an image at 22.05 kHz - 5 kHz = 17.05 kHz.
    out = _pitch(_sine(10_000.0), -12.0)[:, 0]
    assert abs(_db(_amplitude(out, 5_000.0), 0.5)) < 0.05
    assert _db(_amplitude(out, RATE / 2.0 - 5_000.0), 0.5) < -80.0


def test_noise_above_the_new_nyquist_is_filtered_out_when_pitching_up() -> None:
    audio = _noise(RATE, 1)
    out = _pitch(audio, 12.0)[:, 0]
    # Output band is the input's lower half only; energy in the input's upper
    # half must not fold back, so output power matches the lower half's.
    spectrum = np.fft.rfft(audio[:, 0])
    freqs = np.fft.rfftfreq(len(audio), 1.0 / RATE)
    low = spectrum.copy()
    low[freqs > RATE / 4.0] = 0.0
    low_band_power = float(np.mean(np.fft.irfft(low, len(audio)) ** 2))
    out_power = float(np.mean(out[len(out) // 8 : -len(out) // 8] ** 2))
    assert out_power == pytest.approx(low_band_power, rel=0.1)


# --- stereo, silence, short buffers -------------------------------------------


def test_identical_channels_stay_identical_and_match_mono() -> None:
    mono = _noise(2000, 1)
    stereo = np.repeat(mono, 2, axis=1)
    for semitones in (-7.0, 4.5, 12.0):
        out_stereo = _pitch(stereo, semitones)
        assert np.array_equal(out_stereo[:, 0], out_stereo[:, 1])
        assert np.allclose(out_stereo[:, :1], _pitch(mono, semitones), rtol=0, atol=1e-13)


def test_swapping_channels_swaps_the_output() -> None:
    stereo = np.concatenate((_noise(1500, 1, seed=1), _noise(1500, 1, seed=2)), axis=1)
    out = _pitch(stereo, 5.0)
    swapped = _pitch(stereo[:, ::-1], 5.0)
    assert np.array_equal(out[:, ::-1], swapped)


def test_channels_do_not_leak_into_each_other() -> None:
    stereo = np.concatenate((_noise(1500, 1), np.zeros((1500, 1))), axis=1)
    out = _pitch(stereo, -3.0)
    assert np.all(out[:, 1] == 0.0)
    assert np.any(out[:, 0] != 0.0)


def test_opposite_polarity_channels_stay_opposite() -> None:
    mono = _noise(1800, 1)
    out = _pitch(np.concatenate((mono, -mono), axis=1), 9.0)
    assert np.array_equal(out[:, 0], -out[:, 1])


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("semitones", [-24.0, -5.0, 0.0, 5.0, 24.0])
def test_silence_stays_silent_at_the_right_length(channels: int, semitones: float) -> None:
    result = dsp.pitch_resample(np.zeros((2000, channels)), semitones)
    assert result.samples.shape == (round(2000 / 2.0 ** (semitones / 12.0)), channels)
    assert np.all(result.samples == 0.0)
    assert not np.any(np.signbit(result.samples) & (result.samples != 0.0))


@pytest.mark.parametrize("frames", [1, 2, 3, 5, 17])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("semitones", [-24.0, -12.0, -0.5, 0.5, 7.0, 12.0, 24.0])
def test_very_short_buffers_give_finite_output_of_at_least_one_frame(
    frames: int, channels: int, semitones: float
) -> None:
    audio = _noise(frames, channels)
    result = dsp.pitch_resample(audio, semitones)
    assert result.samples.shape == (max(1, round(frames / 2.0 ** (semitones / 12.0))), channels)
    assert np.isfinite(result.samples).all()
    assert float(np.max(np.abs(result.samples))) <= 2.0


def test_a_single_frame_pitched_up_is_its_own_band_limited_value() -> None:
    out = _pitch(np.array([[0.5]]), 12.0)
    assert out.shape == (1, 1)
    # Output frame 0 sits on input frame 0; the kernel centre weight is about
    # twice the cutoff (0.95 * 0.25 * 2 = 0.475) because nothing else is there.
    assert out[0, 0] == pytest.approx(0.5 * 0.475, abs=0.005)


def test_a_hit_keeps_its_shape_when_repitched() -> None:
    t = np.arange(RATE // 2) / RATE
    hit = 0.8 * np.exp(-t / 0.05) * np.sin(2.0 * np.pi * 120.0 * t)
    out = _pitch(hit, 12.0)[:, 0]
    assert len(out) == len(hit) // 2
    assert int(np.argmax(np.abs(out))) < 0.5 * int(np.argmax(np.abs(hit))) + 200
    assert float(np.max(np.abs(out))) == pytest.approx(0.8, abs=0.1)
    assert np.isfinite(out).all()


# --- validation -----------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [24.0001, -24.0001, 25, -100, float("nan"), float("inf"), -float("inf"), True, False, "12", None, [1.0]],
)
def test_dsp_refuses_invalid_semitones(value: object) -> None:
    with pytest.raises(ValueError, match="pitch_resample semitones"):
        dsp.pitch_resample(np.zeros((100, 1)), value)  # type: ignore[arg-type]


def test_dsp_accepts_the_range_limits_and_numpy_scalars() -> None:
    audio = _noise(400, 1)
    assert dsp.pitch_resample(audio, 24.0).frames_out == 100
    assert dsp.pitch_resample(audio, -24.0).frames_out == 1600
    assert dsp.pitch_resample(audio, np.float64(12.0)).frames_out == 200
    assert dsp.pitch_resample(audio, np.int64(-12)).frames_out == 800


@pytest.mark.parametrize(
    "audio",
    [
        np.zeros((0, 1)),
        np.zeros(0),
        np.zeros((100, 3)),
        np.zeros((2, 2, 2)),
        np.array([[0.0], [np.nan]]),
        np.array([[0.0], [np.inf]]),
    ],
)
def test_dsp_refuses_invalid_audio(audio: np.ndarray) -> None:
    with pytest.raises(ValueError):
        dsp.pitch_resample(audio, 3.0)
    with pytest.raises(ValueError):
        dsp.pitch_resample(audio, 0.0)


@pytest.mark.parametrize("bad", [24.5, -25, "12", None, True, float("nan"), float("inf"), [1]])
def test_op_refuses_invalid_semitones(bad: object) -> None:
    with pytest.raises(RecipeError, match="pitch_resample: semitones"):
        PitchResampleOp(semitones=bad)  # type: ignore[arg-type]
    with pytest.raises(RecipeError):
        Recipe.from_dict(_doc({"op": "pitch_resample", "semitones": bad}))


def test_op_requires_semitones_and_refuses_unknown_parameters() -> None:
    with pytest.raises(RecipeError, match="missing parameter.*semitones"):
        Recipe.from_dict(_doc({"op": "pitch_resample"}))
    with pytest.raises(RecipeError, match="unknown parameter.*cents"):
        Recipe.from_dict(_doc({"op": "pitch_resample", "semitones": 1, "cents": 3}))
    with pytest.raises(TypeError):
        PitchResampleOp()  # type: ignore[call-arg]


def test_op_stores_ints_as_floats_and_accepts_the_limits() -> None:
    assert PitchResampleOp(semitones=12).semitones == 12.0
    assert type(PitchResampleOp(semitones=12).semitones) is float
    PitchResampleOp(semitones=24)
    PitchResampleOp(semitones=-24.0)
    PitchResampleOp(semitones=0)


# --- recipe wiring -----------------------------------------------------------


def _doc(*ops: dict) -> dict:
    return {"schema": "ghostbreak.recipe", "version": 1, "ops": list(ops)}


def test_from_flags_never_emits_pitch_resample() -> None:
    every_flag = Recipe.from_flags(
        trim_tail=True,
        fold_mono=True,
        report_leading_silence=True,
        trim_leading=True,
        short_names=True,
    )
    assert every_flag.get("pitch_resample") is None
    assert Recipe.from_flags().ops == ()
    assert Recipe().get("pitch_resample") is None


def test_json_round_trip_is_canonical_and_int_matches_float() -> None:
    recipe = Recipe((PitchResampleOp(semitones=7),))
    assert recipe.to_json() == Recipe((PitchResampleOp(semitones=7.0),)).to_json()
    assert recipe.to_dict()["ops"] == [{"op": "pitch_resample", "semitones": 7.0}]
    assert Recipe.from_json(recipe.to_json()) == recipe
    assert Recipe.from_dict(json.loads(recipe.to_json())) == recipe


def test_canonical_order_sits_after_fold_mono_and_before_the_filters() -> None:
    names = ["leading_silence", "trim_tail", "fold_mono", "pitch_resample", "hpf", "lpf", "transient_shape", "gate_tail", "gain_peak", "pad_leading", "short_names"]
    ops = {
        "leading_silence": {"op": "leading_silence"},
        "trim_tail": {"op": "trim_tail"},
        "fold_mono": {"op": "fold_mono"},
        "pitch_resample": {"op": "pitch_resample", "semitones": -3},
        "hpf": {"op": "hpf", "cutoff_hz": 40},
        "lpf": {"op": "lpf", "cutoff_hz": 9000},
        "transient_shape": {"op": "transient_shape", "attack_db": 3},
        "gate_tail": {"op": "gate_tail"},
        "gain_peak": {"op": "gain_peak", "target_db": -1},
        "pad_leading": {"op": "pad_leading", "frames": 10},
        "short_names": {"op": "short_names"},
    }
    recipe = Recipe.from_dict(_doc(*(ops[n] for n in names)))
    assert [op.name for op in recipe.ops] == names
    for early, late in zip(names, names[1:]):
        with pytest.raises(RecipeError, match="out of order"):
            Recipe.from_dict(_doc(ops[late], ops[early]))
    with pytest.raises(RecipeError, match="duplicate op"):
        Recipe.from_dict(_doc(ops["pitch_resample"], ops["pitch_resample"]))


def test_constructor_order_matches_from_dict() -> None:
    Recipe((FoldMonoOp(), PitchResampleOp(semitones=1.0), HighpassOp(cutoff_hz=30.0), ShortNamesOp()))
    with pytest.raises(RecipeError, match="out of order"):
        Recipe((HighpassOp(cutoff_hz=30.0), PitchResampleOp(semitones=1.0)))
    with pytest.raises(RecipeError, match="out of order"):
        Recipe((PitchResampleOp(semitones=1.0), TrimTailOp()))


def test_a_recipe_with_pitch_resample_mutates_audio_even_at_zero() -> None:
    assert Recipe((PitchResampleOp(semitones=0.0),)).mutates_audio
    assert Recipe((PitchResampleOp(semitones=5.0),)).mutates_audio


def test_apply_returns_the_audio_and_a_dsp_record() -> None:
    audio = _sine(440.0, seconds=0.5)
    out, record = Recipe((PitchResampleOp(semitones=12.0),)).apply(
        audio, source_name="tone.wav", pool_name=None
    )
    assert isinstance(record, DspProcessingRecord)
    assert record.pitch_resample is True
    assert record.pitch_semitones == 12.0
    assert record.pitch_ratio == 2.0
    assert record.pitch_frames_in == len(audio)
    assert record.pitch_frames_out == len(out) == len(audio) // 2
    assert record.hpf is False and record.pad_leading is False
    assert _measured_hz(out[:, 0]) == pytest.approx(880.0, rel=1e-4)


def test_apply_runs_later_ops_on_the_repitched_audio() -> None:
    audio = _sine(300.0, seconds=0.4, amp=0.2)
    recipe = Recipe(
        (PitchResampleOp(semitones=-12.0), GainPeakOp(target_db=-6.0), PadLeadingOp(frames=100))
    )
    out, record = recipe.apply(audio, source_name="t.wav", pool_name=None)
    assert out.shape[0] == len(audio) * 2 + 100
    assert np.all(out[:100] == 0.0)
    assert float(np.max(np.abs(out))) == pytest.approx(10 ** (-6.0 / 20.0))
    assert record.pitch_frames_out == len(audio) * 2


def test_zero_semitones_in_a_recipe_leaves_the_samples_untouched() -> None:
    audio = _noise(500, 2)
    out, record = Recipe((PitchResampleOp(semitones=0.0),)).apply(
        audio, source_name="n.wav", pool_name=None
    )
    assert np.array_equal(out, audio)
    assert record.pitch_ratio == 1.0 and record.pitch_frames_out == 500


def test_dsp_record_fields_default_when_the_op_is_absent() -> None:
    _, record = Recipe((HighpassOp(cutoff_hz=30.0),)).apply(
        _noise(300, 1), source_name="n.wav", pool_name=None
    )
    assert record.pitch_resample is False
    assert record.pitch_semitones is None and record.pitch_frames_out is None


# --- through the importer ----------------------------------------------------------


def test_import_samples_repitches_and_keeps_the_sample_rate(tmp_path: Path) -> None:
    pcm = np.round(_sine(1000.0, seconds=0.5, amp=0.4) * 8388607.0).astype(np.int32)
    source = tmp_path / "src" / "tone.wav"
    source.parent.mkdir()
    write_pcm_wav(source, pcm, RATE)

    result = import_samples(
        [source],
        tmp_path / "set" / "AUDIO",
        recipe=Recipe((PitchResampleOp(semitones=12.0),)),
        dither_seed=1,
    )
    sample = result.samples[0]
    assert not sample.byte_copied
    assert isinstance(sample.processing, DspProcessingRecord)
    assert sample.processing.pitch_frames_out == len(pcm) // 2

    written = read_audio(sample.pool_path)
    assert written.info.sample_rate == RATE
    assert written.samples.shape[0] == len(pcm) // 2
    assert _measured_hz(written.samples[:, 0]) == pytest.approx(2000.0, rel=1e-3)


def test_import_flags_without_the_op_are_unchanged(tmp_path: Path) -> None:
    pcm = np.round(_sine(1000.0, seconds=0.2, amp=0.4) * 8388607.0).astype(np.int32)
    source = tmp_path / "tone.wav"
    write_pcm_wav(source, pcm, RATE)
    plain = import_samples([source], tmp_path / "a" / "AUDIO")
    assert plain.samples[0].byte_copied
    assert not hasattr(plain.samples[0].processing, "pitch_resample")


# --- leading-silence report composes with the repitch ----------------------------


# A fixed amplitude threshold lands a little off the detector's onset when the
# attack is stretched, so compare to the first audible sample within ~0.3 ms.
_FIRST_SOUND_SLACK = 12


def _delayed_hit(lead_s: float = 0.2, channels: int = 1) -> np.ndarray:
    frames = int(RATE * 0.6)
    audio = np.zeros((frames, channels))
    start = int(round(lead_s * RATE))
    t = np.arange(frames - start) / RATE
    audio[start:] = (0.8 * np.exp(-t / 0.1) * np.sin(2.0 * np.pi * 300.0 * t))[:, None]
    return audio


def _run(audio: np.ndarray, *ops: object):
    return Recipe(tuple(ops)).apply(audio, source_name="hit.wav", pool_name=None)  # type: ignore[arg-type]


def _detected_onset_frame(audio: np.ndarray) -> int:
    onset = detect(np.mean(audio, axis=1)).first_transient_s
    assert onset is not None
    return int(round(onset * RATE))


@pytest.mark.parametrize("semitones", [12.0, -12.0, 7.0, -5.0, 24.0, -24.0, 0.37])
def test_leading_silence_report_describes_the_repitched_audio(semitones: float) -> None:
    audio = _delayed_hit()
    _, before = _run(audio, LeadingSilenceOp())
    out, record = _run(audio, LeadingSilenceOp(), PitchResampleOp(semitones=semitones))
    ratio = 2.0 ** (semitones / 12.0)

    assert record.onset_frame == round(before.onset_frame / ratio)
    assert record.leading_silence_frames == round(before.leading_silence_frames / ratio)
    assert record.onset_ms == pytest.approx(before.onset_ms / ratio)
    assert record.leading_silence_ms == pytest.approx(before.leading_silence_ms / ratio)
    # The stored offset must index the audio the recipe returned: the onset
    # detector run on the output agrees to within a few frames (~0.1 ms).
    assert abs(record.onset_frame - _detected_onset_frame(out)) <= 5
    assert record.onset_ms == pytest.approx(record.onset_frame * 1000.0 / RATE, abs=0.05)
    first_sound = int(np.flatnonzero(np.abs(out[:, 0]) > 0.01)[0])
    assert abs(record.onset_frame - first_sound) <= _FIRST_SOUND_SLACK


def test_the_reported_example_halves_the_onset_at_plus_twelve() -> None:
    audio = _delayed_hit()
    _, before = _run(audio, LeadingSilenceOp())
    _, record = _run(audio, LeadingSilenceOp(), PitchResampleOp(semitones=12.0))
    assert before.onset_frame is not None and before.onset_ms is not None
    assert record.onset_frame == round(before.onset_frame / 2)
    assert record.onset_ms == pytest.approx(before.onset_ms / 2.0)
    assert record.onset_ms < 0.6 * before.onset_ms


def test_down_shift_doubles_the_onset() -> None:
    audio = _delayed_hit()
    _, before = _run(audio, LeadingSilenceOp())
    _, record = _run(audio, LeadingSilenceOp(), PitchResampleOp(semitones=-12.0))
    assert record.onset_frame == 2 * before.onset_frame
    assert record.onset_ms == pytest.approx(2.0 * before.onset_ms)


def test_zero_semitones_leaves_the_report_exactly_as_it_was() -> None:
    audio = _delayed_hit()
    _, before = _run(audio, LeadingSilenceOp())
    _, record = _run(audio, LeadingSilenceOp(), PitchResampleOp(semitones=0.0))
    for field in ("onset_frame", "onset_ms", "leading_silence_frames", "leading_silence_ms"):
        assert getattr(record, field) == getattr(before, field), field
    assert record.report_leading_silence is True


@pytest.mark.parametrize("semitones", [12.0, -12.0, 0.0, 7.0, -3.5])
@pytest.mark.parametrize("pad", [1, 100, 441])
def test_pad_leading_composes_with_the_repitched_report(semitones: float, pad: int) -> None:
    audio = _delayed_hit()
    _, pitched = _run(audio, LeadingSilenceOp(), PitchResampleOp(semitones=semitones))
    out, padded = _run(
        audio, LeadingSilenceOp(), PitchResampleOp(semitones=semitones), PadLeadingOp(frames=pad)
    )
    assert padded.onset_frame == pitched.onset_frame + pad
    assert padded.leading_silence_frames == pitched.leading_silence_frames + pad
    assert padded.onset_ms == pytest.approx(pitched.onset_ms + pad * 1000.0 / RATE)
    assert padded.leading_silence_ms == pytest.approx(pitched.leading_silence_ms + pad * 1000.0 / RATE)
    assert np.all(out[:pad] == 0.0)
    assert abs(padded.onset_frame - _detected_onset_frame(out)) <= 5
    first_sound = int(np.flatnonzero(np.abs(out[:, 0]) > 0.01)[0])
    assert abs(padded.onset_frame - first_sound) <= _FIRST_SOUND_SLACK
    assert padded.pitch_frames_out == pitched.pitch_frames_out
    assert padded.pad_leading_frames == pad


def test_the_reported_pad_example_lands_on_the_real_first_sound() -> None:
    audio = _delayed_hit()
    out, record = _run(
        audio, LeadingSilenceOp(), PitchResampleOp(semitones=12.0), PadLeadingOp(frames=100)
    )
    # Not the old (unscaled onset + pad); the scaled onset + pad.
    _, unscaled = _run(audio, LeadingSilenceOp())
    assert record.onset_frame != unscaled.onset_frame + 100
    assert record.onset_frame == round(unscaled.onset_frame / 2) + 100
    assert abs(record.onset_frame - int(np.flatnonzero(np.abs(out[:, 0]) > 0.01)[0])) <= _FIRST_SOUND_SLACK


def test_stereo_report_is_remapped_the_same_way() -> None:
    mono = _delayed_hit()
    stereo = np.repeat(mono, 2, axis=1)
    _, mono_record = _run(mono, LeadingSilenceOp(), PitchResampleOp(semitones=7.0))
    _, stereo_record = _run(stereo, LeadingSilenceOp(), PitchResampleOp(semitones=7.0))
    assert stereo_record.onset_frame == mono_record.onset_frame
    assert stereo_record.onset_ms == mono_record.onset_ms


def test_a_file_with_no_onset_keeps_a_none_report() -> None:
    silent = np.zeros((RATE // 2, 1))
    out, record = _run(silent, LeadingSilenceOp(), PitchResampleOp(semitones=12.0), PadLeadingOp(frames=10))
    assert record.report_leading_silence is True
    assert record.onset_frame is None and record.onset_ms is None
    assert record.leading_silence_frames is None and record.leading_silence_ms is None
    assert np.all(out == 0.0)


def test_pitch_without_a_leading_silence_op_adds_no_report() -> None:
    _, record = _run(_delayed_hit(), PitchResampleOp(semitones=12.0))
    assert record.report_leading_silence is False
    assert record.onset_frame is None and record.onset_ms is None


@pytest.mark.parametrize("semitones", [12.0, -12.0])
def test_trim_leading_keeps_the_same_report_as_without_trimming(semitones: float) -> None:
    # The report is measured on the audio the op saw, trim or not, so the
    # repitch scales it the same way in both cases.
    audio = _delayed_hit()
    kept, plain = _run(audio, LeadingSilenceOp(trim=False), PitchResampleOp(semitones=semitones))
    trimmed, record = _run(audio, LeadingSilenceOp(trim=True), PitchResampleOp(semitones=semitones))
    assert record.leading_trimmed is True
    assert len(trimmed) < len(kept)
    for field in ("onset_frame", "onset_ms", "leading_silence_frames", "leading_silence_ms"):
        assert getattr(record, field) == getattr(plain, field), field


def test_report_survives_a_full_recipe_through_the_importer(tmp_path: Path) -> None:
    pcm = np.round(_delayed_hit()[:, 0] * 8388607.0).astype(np.int32)
    source = tmp_path / "src" / "hit.wav"
    source.parent.mkdir()
    write_pcm_wav(source, pcm, RATE)
    recipe = Recipe(
        (LeadingSilenceOp(), PitchResampleOp(semitones=12.0), GainPeakOp(target_db=-3.0), PadLeadingOp(frames=100))
    )
    sample = import_samples([source], tmp_path / "set" / "AUDIO", recipe=recipe, dither_seed=1).samples[0]
    written = read_audio(sample.pool_path).samples
    record = sample.processing
    assert isinstance(record, DspProcessingRecord)
    first_sound = int(np.flatnonzero(np.abs(written[:, 0]) > 0.01)[0])
    assert abs(record.onset_frame - first_sound) <= _FIRST_SOUND_SLACK
    assert abs(record.onset_frame - _detected_onset_frame(written)) <= 5
