"""F5-E: the dual-envelope transient shaper (#105).

All audio is synthetic: exponentially decaying sine hits, steady sines, DC and
silence. Level changes are measured as the energy ratio between the input and
the output over fixed windows, so the tests check what a listener would hear
(onset louder or quieter than the tail) rather than internal envelopes.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from audio_factory import write_pcm_wav
from ghostbreak.samples import Recipe, RecipeError, dsp
from ghostbreak.samples.audio import read_audio
from ghostbreak.samples.pool import import_samples
from ghostbreak.samples.process import DspProcessingRecord
from ghostbreak.samples.recipe import GainPeakOp, GateTailOp, HighpassOp, TransientShapeOp

RATE = 44100
LEAD_S = 0.05
ONSET = (0.05, 0.10)
TAIL = (0.30, 0.60)


def _hit(
    seconds: float = 0.6,
    tau: float = 0.08,
    freq: float = 150.0,
    amp: float = 0.4,
    lead_s: float = LEAD_S,
) -> np.ndarray:
    frames = int(seconds * RATE)
    out = np.zeros(frames)
    start = int(lead_s * RATE)
    local = np.arange(frames - start) / RATE
    out[start:] = amp * np.exp(-local / tau) * np.sin(2 * np.pi * freq * local)
    return out.reshape(-1, 1)


def _energy_db(audio: np.ndarray, window: tuple[float, float]) -> float:
    chunk = audio[int(window[0] * RATE) : int(window[1] * RATE)]
    return 10.0 * math.log10(float(np.sum(chunk**2)) + 1e-30)


def _change_db(shaped: np.ndarray, source: np.ndarray, window: tuple[float, float]) -> float:
    return _energy_db(shaped, window) - _energy_db(source, window)


def _shape(audio: np.ndarray, attack_db: float, sustain_db: float, **kwargs) -> np.ndarray:
    return dsp.transient_shape(audio, attack_db, sustain_db, **kwargs).samples


# --- identity ---------------------------------------------------------------


@pytest.mark.parametrize("channels", [1, 2])
def test_zero_gains_are_an_exact_identity(channels: int) -> None:
    mono = _hit()
    audio = mono if channels == 1 else np.hstack([mono, 0.5 * mono])
    result = dsp.transient_shape(audio, 0.0, 0.0)
    np.testing.assert_array_equal(result.samples, audio)
    assert result.samples is not audio
    assert result.samples.shape == audio.shape
    assert (result.max_gain_db, result.min_gain_db) == (0.0, 0.0)


def test_one_dimensional_input_is_framed_as_mono() -> None:
    flat = _hit()[:, 0]
    out = dsp.transient_shape(flat, 0.0, 0.0).samples
    assert out.shape == (flat.shape[0], 1)
    assert dsp.transient_shape(flat, 6.0, 0.0).samples.shape == (flat.shape[0], 1)


def test_the_input_is_not_modified() -> None:
    audio = _hit()
    before = audio.copy()
    dsp.transient_shape(audio, 9.0, -9.0)
    np.testing.assert_array_equal(audio, before)


def test_a_steady_sine_is_left_alone_once_the_envelopes_settle() -> None:
    t = np.arange(2 * RATE) / RATE
    sine = (0.4 * np.sin(2 * np.pi * 440.0 * t)).reshape(-1, 1)
    out = _shape(sine, 12.0, -12.0)
    settled = slice(RATE, None)
    np.testing.assert_allclose(out[settled], sine[settled], rtol=1e-4, atol=1e-4)


def test_a_constant_signal_is_finite_and_settles_to_unity() -> None:
    dc = np.full((RATE, 1), 0.25)
    result = dsp.transient_shape(dc, 12.0, -12.0)
    assert np.isfinite(result.samples).all()
    np.testing.assert_allclose(result.samples[RATE // 2 :], dc[RATE // 2 :], rtol=1e-3)
    # The start of a constant looks like an onset, so it is boosted, never cut.
    assert result.samples[0, 0] >= 0.25
    assert result.min_gain_db >= -1e-9


# --- attack and sustain -----------------------------------------------------


@pytest.mark.parametrize("tau", [0.03, 0.08])
def test_positive_attack_boosts_the_onset_relative_to_the_tail(tau: float) -> None:
    source = _hit(tau=tau)
    out = _shape(source, 6.0, 0.0)
    onset = _change_db(out, source, ONSET)
    tail = _change_db(out, source, TAIL)
    assert onset > 4.5
    assert abs(tail) < 0.1
    assert onset - tail > 4.5


@pytest.mark.parametrize("tau", [0.03, 0.08])
def test_negative_attack_attenuates_the_onset_relative_to_the_tail(tau: float) -> None:
    source = _hit(tau=tau)
    out = _shape(source, -6.0, 0.0)
    onset = _change_db(out, source, ONSET)
    tail = _change_db(out, source, TAIL)
    assert onset < -4.5
    assert abs(tail) < 0.1
    assert tail - onset > 4.5


@pytest.mark.parametrize("tau", [0.03, 0.08])
def test_positive_sustain_boosts_the_tail_relative_to_the_onset(tau: float) -> None:
    source = _hit(tau=tau)
    out = _shape(source, 0.0, 6.0)
    onset = _change_db(out, source, ONSET)
    tail = _change_db(out, source, TAIL)
    assert tail > 5.0
    assert abs(onset) < 0.1
    assert tail - onset > 5.0


@pytest.mark.parametrize("tau", [0.03, 0.08])
def test_negative_sustain_attenuates_the_tail_relative_to_the_onset(tau: float) -> None:
    source = _hit(tau=tau)
    out = _shape(source, 0.0, -6.0)
    onset = _change_db(out, source, ONSET)
    tail = _change_db(out, source, TAIL)
    assert tail < -5.0
    assert abs(onset) < 0.1
    assert onset - tail > 5.0


def test_attack_and_sustain_combine_independently() -> None:
    source = _hit()
    both = _shape(source, 6.0, -6.0)
    assert _change_db(both, source, ONSET) > 4.5
    assert _change_db(both, source, TAIL) < -5.0


def test_gain_is_bounded_by_the_requested_amount() -> None:
    source = _hit()
    for attack, sustain in ((12.0, 12.0), (-12.0, -12.0), (12.0, -12.0), (3.0, 0.0)):
        result = dsp.transient_shape(source, attack, sustain)
        assert result.max_gain_db <= max(attack, sustain, 0.0) + 1e-9
        assert result.min_gain_db >= min(attack, sustain, 0.0) - 1e-9
    result = dsp.transient_shape(source, 12.0, -12.0)
    assert result.max_gain_db > 10.0
    assert result.min_gain_db < -11.0


def test_a_louder_boost_moves_the_onset_further() -> None:
    source = _hit()
    small = _change_db(_shape(source, 3.0, 0.0), source, ONSET)
    large = _change_db(_shape(source, 9.0, 0.0), source, ONSET)
    assert 0.0 < small < large


def test_the_shaper_never_moves_or_resizes_the_hit() -> None:
    source = _hit()
    out = _shape(source, 8.0, -8.0)
    assert out.shape == source.shape
    assert np.all(out[: int(LEAD_S * RATE)] == 0.0)
    assert int(np.argmax(np.abs(out))) == pytest.approx(
        int(np.argmax(np.abs(source))), abs=int(0.01 * RATE)
    )


def test_a_hit_that_starts_on_frame_zero_is_still_an_onset() -> None:
    source = _hit(lead_s=0.0)
    out = _shape(source, 6.0, 0.0)
    assert _change_db(out, source, (0.0, 0.05)) > 4.0


def test_time_constants_change_how_long_the_attack_lasts() -> None:
    source = _hit(tau=0.2, seconds=1.0)
    short = _shape(source, 9.0, 0.0, fast_ms=2.0, slow_ms=15.0)
    long = _shape(source, 9.0, 0.0, fast_ms=10.0, slow_ms=150.0)
    window = (0.15, 0.25)
    assert _change_db(long, source, window) > _change_db(short, source, window) + 2.0


# --- stereo -----------------------------------------------------------------


def test_linked_detection_applies_one_gain_to_both_channels() -> None:
    mono = _hit()
    stereo = np.hstack([mono, 0.25 * mono])
    out = _shape(stereo, 9.0, -9.0)
    gain = out[:, 0] / np.where(mono[:, 0] == 0.0, 1.0, mono[:, 0])
    gain_right = out[:, 1] / np.where(mono[:, 0] == 0.0, 1.0, 0.25 * mono[:, 0])
    live = np.abs(mono[:, 0]) > 1e-3
    np.testing.assert_allclose(gain[live], gain_right[live], rtol=1e-12)
    assert not np.allclose(gain[live], 1.0)


@pytest.mark.parametrize("ratio", [1.0, 0.5, 0.1])
def test_stereo_balance_is_preserved_in_every_window(ratio: float) -> None:
    mono = _hit()
    stereo = np.hstack([mono, ratio * mono])
    out = _shape(stereo, 9.0, -9.0)
    for window in (ONSET, (0.10, 0.20), TAIL):
        left = _energy_db(out[:, :1], window)
        right = _energy_db(out[:, 1:], window)
        assert right - left == pytest.approx(20.0 * math.log10(ratio), abs=1e-9)


def test_a_loud_channel_drives_the_gain_of_a_quiet_one() -> None:
    loud = _hit()
    quiet = np.zeros_like(loud)
    quiet[int(0.3 * RATE) : int(0.31 * RATE)] = 0.001
    stereo = np.hstack([loud, quiet])
    linked = _shape(stereo, 9.0, -9.0)
    alone = _shape(quiet, 9.0, -9.0)
    assert not np.allclose(linked[:, 1], alone[:, 0])
    # The quiet channel is shaped by the loud hit's decay, not by its own click.
    window = slice(int(0.3 * RATE), int(0.31 * RATE))
    assert np.all(np.abs(linked[window, 1]) < np.abs(quiet[window, 0]))


def test_stereo_with_different_channel_contents_stays_finite() -> None:
    left = _hit(freq=110.0)
    right = _hit(freq=330.0, tau=0.04)
    out = _shape(np.hstack([left, right]), 12.0, 12.0)
    assert out.shape == (left.shape[0], 2)
    assert np.isfinite(out).all()


# --- silence, short buffers, extreme input ----------------------------------


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize(("attack", "sustain"), [(12.0, 12.0), (-12.0, -12.0), (6.0, -6.0)])
def test_silence_stays_exactly_silent(channels: int, attack: float, sustain: float) -> None:
    silent = np.zeros((RATE // 2, channels))
    result = dsp.transient_shape(silent, attack, sustain)
    np.testing.assert_array_equal(result.samples, silent)
    assert (result.max_gain_db, result.min_gain_db) == (0.0, 0.0)


@pytest.mark.parametrize("frames", [1, 2, 3, 7, 40, 441, 442, 1000])
@pytest.mark.parametrize("channels", [1, 2])
def test_very_short_buffers_are_handled(frames: int, channels: int) -> None:
    rng = np.random.default_rng(frames)
    audio = rng.uniform(-0.5, 0.5, size=(frames, channels))
    for attack, sustain in ((12.0, -12.0), (-12.0, 12.0), (0.0, 5.0)):
        out = dsp.transient_shape(audio, attack, sustain).samples
        assert out.shape == audio.shape
        assert np.isfinite(out).all()
    np.testing.assert_array_equal(dsp.transient_shape(audio, 0.0, 0.0).samples, audio)


def test_a_single_frame_is_scaled_by_at_most_the_attack_gain() -> None:
    out = dsp.transient_shape(np.array([[0.5]]), 6.0, 0.0).samples
    assert 0.5 <= out[0, 0] <= 0.5 * 10 ** (6.0 / 20.0) + 1e-12


def test_an_empty_buffer_is_refused_like_the_other_ops() -> None:
    with pytest.raises(ValueError, match="no frames"):
        dsp.transient_shape(np.zeros((0, 1)), 3.0, 3.0)


def test_non_finite_audio_and_wrong_shapes_are_refused() -> None:
    bad = _hit()
    bad[10, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        dsp.transient_shape(bad, 3.0, 0.0)
    with pytest.raises(ValueError, match="mono or stereo"):
        dsp.transient_shape(np.zeros((100, 3)), 3.0, 0.0)


@pytest.mark.parametrize(
    "audio",
    [
        np.full((RATE // 4, 1), 1.0),
        np.full((RATE // 4, 2), -1.0),
        np.tile([[1.0], [-1.0]], (RATE // 8, 1)),
        np.r_[np.zeros(1000), 1.0, np.zeros(5000)].reshape(-1, 1),
        np.full((2000, 1), 1e-12),
    ],
    ids=["dc-positive", "dc-negative-stereo", "nyquist", "impulse", "denormal-scale"],
)
def test_extreme_signals_stay_finite_and_bounded(audio: np.ndarray) -> None:
    result = dsp.transient_shape(audio, 12.0, 12.0)
    assert np.isfinite(result.samples).all()
    limit = 10 ** (12.0 / 20.0) + 1e-9
    assert np.max(np.abs(result.samples)) <= np.max(np.abs(audio)) * limit


def test_a_tail_below_the_noise_floor_is_not_blown_up_unboundedly() -> None:
    source = _hit(amp=1e-7)
    out = _shape(source, 12.0, 12.0)
    assert np.isfinite(out).all()
    assert np.max(np.abs(out)) <= 1e-7 * 10 ** (12.0 / 20.0) + 1e-15


# --- parameters -------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"attack_db": 12.5, "sustain_db": 0.0}, "attack_db must be between"),
        ({"attack_db": -12.5, "sustain_db": 0.0}, "attack_db must be between"),
        ({"attack_db": 0.0, "sustain_db": 13.0}, "sustain_db must be between"),
        ({"attack_db": 0.0, "sustain_db": -13.0}, "sustain_db must be between"),
        ({"attack_db": float("nan"), "sustain_db": 0.0}, "attack_db must be between"),
        ({"attack_db": 0.0, "sustain_db": float("inf")}, "sustain_db must be between"),
        ({"attack_db": "3", "sustain_db": 0.0}, "attack_db must be a number"),
        ({"attack_db": True, "sustain_db": 0.0}, "attack_db must be a number"),
        ({"attack_db": None, "sustain_db": 0.0}, "attack_db must be a number"),
        ({"attack_db": 3.0, "sustain_db": 0.0, "fast_ms": 0.0}, "fast_ms must be between"),
        ({"attack_db": 3.0, "sustain_db": 0.0, "slow_ms": -1.0}, "slow_ms must be between"),
        ({"attack_db": 3.0, "sustain_db": 0.0, "fast_ms": 50.0, "slow_ms": 50.0}, "below slow_ms"),
        ({"attack_db": 3.0, "sustain_db": 0.0, "fast_ms": 80.0, "slow_ms": 20.0}, "below slow_ms"),
    ],
)
def test_dsp_refuses_bad_parameters(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        dsp.transient_shape(_hit(), **kwargs)


def test_bad_parameters_are_refused_even_when_the_audio_is_silent() -> None:
    with pytest.raises(ValueError, match="attack_db"):
        dsp.transient_shape(np.zeros((100, 1)), 20.0, 0.0)


def test_the_limits_themselves_are_accepted() -> None:
    audio = _hit()
    for attack, sustain in ((12.0, 12.0), (-12.0, -12.0)):
        assert np.isfinite(dsp.transient_shape(audio, attack, sustain).samples).all()


def test_shaping_is_deterministic() -> None:
    audio = _hit()
    np.testing.assert_array_equal(_shape(audio, 7.0, -3.0), _shape(audio, 7.0, -3.0))


# --- the recipe op ----------------------------------------------------------


def _doc(*ops: dict) -> dict:
    return {"schema": "ghostbreak.recipe", "version": 1, "ops": list(ops)}


def test_defaults_fill_in_and_zero_valued_fields_serialise() -> None:
    recipe = Recipe.from_dict(_doc({"op": "transient_shape", "attack_db": 3}))
    op = recipe.get("transient_shape")
    assert dataclasses.asdict(op) == {
        "attack_db": 3.0,
        "sustain_db": 0.0,
        "fast_ms": 5.0,
        "slow_ms": 50.0,
    }
    assert Recipe.from_json(recipe.to_json()) == recipe
    assert recipe.to_json() == Recipe((TransientShapeOp(attack_db=3.0),)).to_json()
    assert recipe.mutates_audio


def test_the_op_with_no_parameters_is_the_identity_recipe_op() -> None:
    audio = np.hstack([_hit(), _hit(freq=90.0)])
    out, record = Recipe((TransientShapeOp(),)).apply(audio, source_name="k.wav", pool_name=None)
    np.testing.assert_array_equal(out, audio)
    assert isinstance(record, DspProcessingRecord)
    assert record.transient_shape
    assert (record.transient_max_gain_db, record.transient_min_gain_db) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("op", "message"),
    [
        ({"op": "transient_shape", "attack_db": 13}, "attack_db must be between"),
        ({"op": "transient_shape", "sustain_db": -13}, "sustain_db must be between"),
        ({"op": "transient_shape", "attack_db": "6"}, "must be a number"),
        ({"op": "transient_shape", "attack_db": True}, "must be a number"),
        ({"op": "transient_shape", "attack_db": float("nan")}, "between"),
        ({"op": "transient_shape", "attack_db": float("-inf")}, "between"),
        ({"op": "transient_shape", "fast_ms": 0.05}, "fast_ms must be between"),
        ({"op": "transient_shape", "fast_ms": 21}, "fast_ms must be between"),
        ({"op": "transient_shape", "slow_ms": 4}, "slow_ms must be between"),
        ({"op": "transient_shape", "slow_ms": 501}, "slow_ms must be between"),
        ({"op": "transient_shape", "fast_ms": 20, "slow_ms": 20}, "fast_ms must be below slow_ms"),
        ({"op": "transient_shape", "fast_ms": 20, "slow_ms": 10}, "must be between|below slow_ms"),
        ({"op": "transient_shape", "attack": 3}, "unknown parameter"),
        ({"op": "transient_shape", "release_ms": 3}, "unknown parameter"),
    ],
)
def test_recipe_refuses_bad_parameters(op: dict, message: str) -> None:
    with pytest.raises(RecipeError, match=message):
        Recipe.from_dict(_doc(op))


def test_constructor_validates_the_same_way() -> None:
    with pytest.raises(RecipeError):
        TransientShapeOp(attack_db=20.0)
    with pytest.raises(RecipeError):
        TransientShapeOp(sustain_db=float("nan"))
    with pytest.raises(RecipeError):
        TransientShapeOp(fast_ms=10.0, slow_ms=5.0)
    assert TransientShapeOp(attack_db=12, sustain_db=-12).attack_db == 12.0


def test_transient_shape_sits_after_the_filters_and_before_gate_and_gain() -> None:
    shape = {"op": "transient_shape", "attack_db": 3}
    hpf = {"op": "hpf", "cutoff_hz": 40}
    lpf = {"op": "lpf", "cutoff_hz": 9000}
    gate = {"op": "gate_tail"}
    gain = {"op": "gain_peak", "target_db": -1}
    pad = {"op": "pad_leading", "frames": 10}
    fold = {"op": "fold_mono"}
    names = lambda recipe: [op.name for op in recipe.ops]  # noqa: E731
    ordered = Recipe.from_dict(_doc(fold, hpf, lpf, shape, gate, gain, pad, {"op": "short_names"}))
    assert names(ordered) == [
        "fold_mono",
        "hpf",
        "lpf",
        "transient_shape",
        "gate_tail",
        "gain_peak",
        "pad_leading",
        "short_names",
    ]
    for early, late in ((lpf, shape), (shape, gate), (shape, gain), (shape, pad), (fold, shape)):
        Recipe.from_dict(_doc(early, late))
        with pytest.raises(RecipeError, match="out of order"):
            Recipe.from_dict(_doc(late, early))
    with pytest.raises(RecipeError, match="duplicate op"):
        Recipe.from_dict(_doc(shape, shape))


def test_from_flags_never_emits_transient_shape() -> None:
    for bits in range(32):
        recipe = Recipe.from_flags(
            trim_tail=bool(bits & 1),
            fold_mono=bool(bits & 2),
            report_leading_silence=bool(bits & 4),
            trim_leading=bool(bits & 8) and bool(bits & 4),
            short_names=bool(bits & 16),
        )
        assert recipe.get("transient_shape") is None
        assert "transient_shape" not in recipe.to_json()
    assert Recipe().get("transient_shape") is None


def test_recipe_runs_the_shaper_in_order_and_records_it() -> None:
    audio = _hit(amp=0.2)
    recipe = Recipe(
        (
            HighpassOp(cutoff_hz=30.0),
            TransientShapeOp(attack_db=6.0, sustain_db=-4.0, fast_ms=3.0, slow_ms=40.0),
            GateTailOp(threshold_db=-50.0),
            GainPeakOp(target_db=-3.0),
        )
    )
    out, record = recipe.apply(audio, source_name="k.wav", pool_name=None)
    assert isinstance(record, DspProcessingRecord)
    assert record.transient_shape
    assert record.transient_attack_db == 6.0
    assert record.transient_sustain_db == -4.0
    assert record.transient_fast_ms == 3.0
    assert record.transient_slow_ms == 40.0
    assert record.transient_max_gain_db > 4.0
    assert record.transient_min_gain_db < -3.0

    expected = dsp.highpass(audio, 30.0, 2).samples
    expected = dsp.transient_shape(expected, 6.0, -4.0, 3.0, 40.0).samples
    expected = dsp.gate_tail(expected, -50.0, 10.0, 10.0).samples
    expected = dsp.gain_to_peak(expected, -3.0).samples
    np.testing.assert_array_equal(out, expected)


def test_a_record_without_the_shaper_leaves_its_fields_unset() -> None:
    _, record = Recipe((HighpassOp(cutoff_hz=30.0),)).apply(
        _hit(), source_name="k.wav", pool_name=None
    )
    assert not record.transient_shape
    assert record.transient_attack_db is None
    assert record.transient_max_gain_db is None


def test_import_samples_runs_the_shaper(tmp_path: Path) -> None:
    source_audio = _hit(amp=0.2)
    pcm = np.round(source_audio * 8388607.0).astype(np.int32)
    source = tmp_path / "src" / "kick.wav"
    source.parent.mkdir()
    write_pcm_wav(source, pcm, RATE)

    recipe = Recipe((TransientShapeOp(attack_db=-6.0, sustain_db=6.0),))
    result = import_samples([source], tmp_path / "set" / "AUDIO", recipe=recipe, dither_seed=1)
    sample = result.samples[0]
    assert not sample.byte_copied
    assert isinstance(sample.processing, DspProcessingRecord)
    assert sample.processing.transient_shape

    written = read_audio(sample.pool_path).samples
    assert written.shape[0] == pcm.shape[0]
    assert _change_db(written, source_audio, ONSET) < -4.0
    assert _change_db(written, source_audio, TAIL) > 4.0
