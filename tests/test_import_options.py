"""Opt-in importer processing (#81). Synthetic signals only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ghostbreak.envelope import measure_envelope
from ghostbreak.samples.audio import read_audio
from ghostbreak.samples.pool import import_samples
from ghostbreak.samples.process import (
    display_key,
    fold_mono,
    report_leading_silence,
    short_names,
    trim_tail,
)
from ghostbreak.samples.resample import TARGET_RATE

from audio_factory import write_pcm_wav


def _pool(tmp_path: Path) -> Path:
    return tmp_path / "set" / "AUDIO"


def _write_mono(path: Path, samples: np.ndarray, bit_depth: int = 16) -> None:
    peak = float(2 ** (bit_depth - 1) - 1)
    pcm = np.round(np.clip(samples, -1.0, 1.0) * peak).astype(
        np.int16 if bit_depth == 16 else np.int32
    )
    if pcm.ndim == 1:
        pcm = pcm.reshape(-1, 1)
    write_pcm_wav(path, pcm, TARGET_RATE)


def _write_stereo(path: Path, left: np.ndarray, right: np.ndarray) -> None:
    stereo = np.column_stack((left, right))
    pcm = np.round(np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    write_pcm_wav(path, pcm, TARGET_RATE)


def _exp_decay(
    *,
    seconds: float,
    tau: float,
    peak: float = 0.5,
    floor_db: float = -90.0,
    seed: int = 0,
) -> np.ndarray:
    """Exponential decay sitting on a noise floor relative to ``peak``."""

    frames = int(round(seconds * TARGET_RATE))
    t = np.arange(frames) / TARGET_RATE
    decay = peak * np.exp(-t / tau)
    floor_amp = peak * 10.0 ** (floor_db / 20.0)
    signal = decay.copy()
    # Keep the decay clean through the −60 dB region; only the trailing bed
    # carries the floor so measure_envelope and the trim gate stay stable.
    switch = int(np.searchsorted(-20.0 * np.log10(np.maximum(decay / peak, 1e-12)), 70.0))
    switch = min(max(switch, frames // 2), frames - 1)
    bed = max(1, frames - switch)
    noise = 0.25 * floor_amp * np.random.default_rng(seed).standard_normal(bed)
    signal[switch:] = floor_amp + noise
    return signal.astype(np.float64)


def test_options_off_byte_identical_to_default_importer(tmp_path: Path) -> None:
    source = tmp_path / "kick.wav"
    samples = _exp_decay(seconds=0.2, tau=0.04, floor_db=-90.0)
    _write_mono(source, samples)
    before = source.read_bytes()
    default_pool = _pool(tmp_path / "default")
    opts_pool = _pool(tmp_path / "opts")
    default = import_samples([source], default_pool)
    explicit = import_samples(
        [source],
        opts_pool,
        trim_tail=False,
        fold_mono=False,
        report_leading_silence=False,
        trim_leading=False,
        short_names=False,
    )
    assert default.samples[0].pool_path.read_bytes() == before
    assert explicit.samples[0].pool_path.read_bytes() == before
    assert (
        default.samples[0].pool_path.read_bytes()
        == explicit.samples[0].pool_path.read_bytes()
    )
    assert explicit.samples[0].processing.trim_tail is False
    assert explicit.samples[0].processing.folded is False


def test_trim_tail_exponential_decay_within_one_ms(tmp_path: Path) -> None:
    tau = 0.05
    peak = 0.5
    samples = _exp_decay(seconds=0.55, tau=tau, peak=peak, floor_db=-90.0, seed=3)
    expected_s = -tau * np.log(10.0 ** (-60.0 / 20.0))
    expected_frame = int(round(expected_s * TARGET_RATE))

    direct = trim_tail(samples, TARGET_RATE)
    assert abs(direct.trim_frame - expected_frame) <= int(0.001 * TARGET_RATE)
    assert direct.fade_length_frames == int(round(0.005 * TARGET_RATE))
    assert direct.trim_frame >= direct.guard_frame

    source = tmp_path / "decay.wav"
    _write_mono(source, samples)
    result = import_samples([source], _pool(tmp_path), trim_tail=True)
    proc = result.samples[0].processing
    assert proc.trim_tail is True
    assert proc.trim_frame is not None
    assert abs(proc.trim_frame - expected_frame) <= int(0.001 * TARGET_RATE)
    assert proc.fade_length_frames == int(round(0.005 * TARGET_RATE))
    assert result.samples[0].frames == proc.trim_frame


def test_trim_tail_never_before_minus_40_with_high_floor(tmp_path: Path) -> None:
    peak = 0.5
    floor_db = -45.0
    # Leading digital silence sits below −60 dB. A whole-file −60 search
    # would cut at frame 0, before the −40 dB crossing on the decay.
    lead = int(0.02 * TARGET_RATE)
    body = _exp_decay(seconds=0.5, tau=0.06, peak=peak, floor_db=floor_db, seed=9)
    samples = np.concatenate((np.zeros(lead), body))
    guard = lead + int(round(-0.06 * np.log(10.0 ** (-40.0 / 20.0)) * TARGET_RATE))

    trimmed = trim_tail(samples, TARGET_RATE)
    assert trimmed.trim_frame >= trimmed.guard_frame
    assert trimmed.guard_frame == pytest.approx(guard, abs=int(0.002 * TARGET_RATE))
    assert trimmed.trim_frame > lead

    source = tmp_path / "high_floor.wav"
    _write_mono(source, samples)
    result = import_samples([source], _pool(tmp_path), trim_tail=True)
    assert result.samples[0].processing.trim_frame is not None
    assert result.samples[0].processing.trim_frame >= trimmed.guard_frame
    assert result.samples[0].frames >= trimmed.guard_frame


def _decaying_sine(
    seconds: float, tau: float, freq: float, peak: float = 0.5, phase: float = 0.0
) -> np.ndarray:
    t = np.arange(int(round(seconds * TARGET_RATE))) / TARGET_RATE
    return peak * np.exp(-t / tau) * np.sin(2 * np.pi * freq * t + phase)


def _kick_chirp(seconds: float, tau: float, peak: float = 0.5) -> np.ndarray:
    """Pitch drop from 150 Hz to 45 Hz under an exponential amplitude decay."""

    t = np.arange(int(round(seconds * TARGET_RATE))) / TARGET_RATE
    phase = 2 * np.pi * (45.0 * t + 105.0 * 0.03 * (1.0 - np.exp(-t / 0.03)))
    return peak * np.exp(-t / tau) * np.sin(phase)


@pytest.mark.parametrize(
    ("name", "signal", "tau", "tolerance_ms"),
    [
        ("sine_100hz", _decaying_sine(1.2, 0.08, 100.0), 0.08, 6.0),
        ("sine_100hz_cosine_phase", _decaying_sine(1.2, 0.08, 100.0, phase=np.pi / 2), 0.08, 6.0),
        ("sine_50hz", _decaying_sine(1.5, 0.08, 50.0), 0.08, 11.0),
        ("kick_chirp", _kick_chirp(1.0, 0.06), 0.06, 12.0),
    ],
)
def test_trim_tail_bipolar_follows_envelope_not_zero_crossings(
    tmp_path: Path, name: str, signal: np.ndarray, tau: float, tolerance_ms: float
) -> None:
    sr = TARGET_RATE
    expected_40 = tau * np.log(10.0 ** (40.0 / 20.0))
    expected_60 = tau * np.log(10.0 ** (60.0 / 20.0))
    tolerance = int(round(tolerance_ms / 1000.0 * sr))

    trimmed = trim_tail(signal, sr)

    # The bug cut at the first zero crossing after the peak, a few ms in.
    assert trimmed.trim_frame / sr > 0.5 * expected_40
    # The cut sits on the -60 dB envelope point, within half a cycle.
    assert abs(trimmed.trim_frame - round(expected_60 * sr)) <= tolerance
    # And never before the -40 dB envelope crossing.
    assert trimmed.guard_frame >= round(expected_40 * sr) - tolerance
    assert trimmed.trim_frame >= trimmed.guard_frame
    assert trimmed.fade_length_frames == int(round(0.005 * sr))
    # The tail energy past the cut is below -60 dB of the peak (pre-fade).
    peak = float(np.max(np.abs(signal)))
    assert float(np.max(np.abs(signal[trimmed.trim_frame :]))) <= peak * 10 ** (-60 / 20) * 1.01

    source = tmp_path / f"{name}.wav"
    _write_mono(source, signal)
    result = import_samples([source], _pool(tmp_path), trim_tail=True)
    proc = result.samples[0].processing
    assert proc.trim_frame is not None
    assert abs(proc.trim_frame - round(expected_60 * sr)) <= tolerance
    assert result.samples[0].frames == proc.trim_frame


def test_trim_tail_bipolar_matches_measure_envelope_minus_40() -> None:
    signal = _decaying_sine(1.2, 0.08, 100.0)
    envelope = measure_envelope(signal, TARGET_RATE)
    assert envelope.decay_40db_s is not None
    trimmed = trim_tail(signal, TARGET_RATE)
    # Agrees with measure_envelope's -40 dB time to within one half cycle.
    assert trimmed.guard_frame / TARGET_RATE == pytest.approx(
        envelope.decay_40db_s, abs=0.006
    )
    assert trimmed.trim_frame / TARGET_RATE > envelope.decay_40db_s


def test_fold_mono_l_equals_r_folds(tmp_path: Path) -> None:
    tone = _exp_decay(seconds=0.15, tau=0.03, floor_db=-80.0, seed=1)
    source = tmp_path / "dual_mono.wav"
    _write_stereo(source, tone, tone)
    result = import_samples([source], _pool(tmp_path), fold_mono=True)
    sample = result.samples[0]
    assert sample.channels == 1
    assert sample.processing.folded is True
    assert sample.processing.fold_reason == "folded"
    assert sample.processing.lr_correlation == pytest.approx(1.0)


def test_fold_mono_l_equals_minus_r_refuses(tmp_path: Path) -> None:
    tone = _exp_decay(seconds=0.15, tau=0.03, floor_db=-80.0, seed=2)
    source = tmp_path / "out_of_phase.wav"
    _write_stereo(source, tone, -tone)
    result = import_samples([source], _pool(tmp_path), fold_mono=True)
    sample = result.samples[0]
    assert sample.channels == 2
    assert sample.processing.folded is False
    assert sample.processing.fold_reason is not None
    assert "fold_loss" in sample.processing.fold_reason or "corr" in sample.processing.fold_reason


def test_fold_mono_wide_hat_corr_0_6_refuses(tmp_path: Path) -> None:
    frames = int(0.12 * TARGET_RATE)
    rng = np.random.default_rng(4)
    left = rng.standard_normal(frames)
    independent = rng.standard_normal(frames)
    target_corr = 0.6
    right = target_corr * left + np.sqrt(1.0 - target_corr**2) * independent
    left = 0.4 * left / max(1e-9, np.max(np.abs(left)))
    right = 0.4 * right / max(1e-9, np.max(np.abs(right)))
    decision = fold_mono(np.column_stack((left, right)), TARGET_RATE)
    assert decision.lr_correlation is not None
    assert decision.lr_correlation == pytest.approx(0.6, abs=0.1)
    assert decision.folded is False
    assert "corr" in decision.reason

    source = tmp_path / "wide_hat.wav"
    _write_stereo(source, left, right)
    result = import_samples([source], _pool(tmp_path), fold_mono=True)
    assert result.samples[0].channels == 2
    assert result.samples[0].processing.folded is False
    assert result.samples[0].processing.fold_reason is not None


def test_leading_silence_report_and_trim(tmp_path: Path) -> None:
    lead_ms = 8.0
    lead = int(round(lead_ms * TARGET_RATE / 1000.0))
    click = np.zeros(lead + 3000, dtype=np.float64)
    click[lead : lead + 80] = 0.7 * np.exp(-np.arange(80) / 8.0)

    reported = report_leading_silence(click, TARGET_RATE, trim_leading=False)
    assert reported.leading_silence_ms == pytest.approx(lead_ms, abs=0.5)
    assert reported.trimmed is False

    trimmed = report_leading_silence(click, TARGET_RATE, trim_leading=True)
    assert trimmed.trimmed is True
    # 1 ms of pre-roll remains before the original onset.
    remaining = trimmed.onset_frame - (len(click) - len(trimmed.samples))
    assert remaining == pytest.approx(int(round(0.001 * TARGET_RATE)), abs=2)
    assert abs(len(click) - len(trimmed.samples) - (lead - int(round(0.001 * TARGET_RATE)))) <= 2

    source = tmp_path / "click.wav"
    _write_mono(source, click)
    reported_import = import_samples(
        [source], _pool(tmp_path / "report"), report_leading_silence=True
    )
    proc = reported_import.samples[0].processing
    assert proc.report_leading_silence is True
    assert proc.leading_silence_ms == pytest.approx(lead_ms, abs=0.5)
    assert proc.leading_silence_frames is not None
    assert proc.trim_leading is False
    assert reported_import.samples[0].byte_copied is True

    trimmed_import = import_samples(
        [source],
        _pool(tmp_path / "trim"),
        report_leading_silence=True,
        trim_leading=True,
    )
    tproc = trimmed_import.samples[0].processing
    assert tproc.trim_leading is True
    assert tproc.leading_trimmed is True
    decoded = read_audio(trimmed_import.samples[0].pool_path).samples[:, 0]
    assert len(decoded) == pytest.approx(
        len(click) - lead + int(round(0.001 * TARGET_RATE)), abs=2
    )


def test_short_names_twenty_long_names_unique_display_keys() -> None:
    names = [
        f"Pack_OneShot_Kick_Layered_Room_Variant_{index:02d}_LongTail_Take.wav"
        for index in range(20)
    ]
    # Force several names to share the same first5+last5 before resolution.
    names[5] = names[0]
    names[6] = names[0]
    allocated = short_names(names)
    assert len(allocated) == 20
    keys = [display_key(name) for name in allocated]
    assert len(set(keys)) == 20
    assert all(len(key) == 10 for key in keys)
    assert all(all(ch.isalnum() or ch in "_-" for ch in name) for name in allocated)


def test_short_names_kept_in_manifest(tmp_path: Path) -> None:
    sources = []
    for index in range(3):
        path = tmp_path / f"Very Long Sample Name Number {index:02d} Take A.wav"
        _write_mono(path, _exp_decay(seconds=0.05, tau=0.01, seed=index))
        sources.append(path)
    result = import_samples(sources, _pool(tmp_path), short_names=True)
    keys = []
    for sample, source in zip(result.samples, sources, strict=True):
        assert sample.processing.short_names is True
        assert sample.processing.source_name == source.name
        assert sample.processing.display_key == display_key(sample.pool_path.stem)
        keys.append(sample.processing.display_key)
        assert sample.pool_path.name != source.name or sample.processing.display_key
    assert len(set(keys)) == 3


def test_manifest_records_trim_fold_and_leading_silence(tmp_path: Path) -> None:
    lead = int(round(0.008 * TARGET_RATE))
    body = _exp_decay(seconds=0.35, tau=0.05, floor_db=-90.0, seed=7)
    left = np.concatenate((np.zeros(lead), body))
    right = left.copy()
    source = tmp_path / "kit_hit.wav"
    _write_stereo(source, left, right)

    result = import_samples(
        [source],
        _pool(tmp_path),
        trim_tail=True,
        fold_mono=True,
        report_leading_silence=True,
        short_names=True,
    )
    proc = result.samples[0].processing
    assert proc.trim_tail is True
    assert proc.trim_frame is not None
    assert proc.fade_length_frames == int(round(0.005 * TARGET_RATE))
    assert proc.fold_mono is True
    assert proc.folded is True
    assert proc.fold_reason == "folded"
    assert proc.report_leading_silence is True
    assert proc.leading_silence_ms == pytest.approx(8.0, abs=0.5)
    assert proc.leading_silence_frames is not None
    assert proc.short_names is True
    assert proc.source_name == source.name
    assert proc.display_key is not None


def test_trim_leading_requires_report_flag(tmp_path: Path) -> None:
    source = tmp_path / "x.wav"
    _write_mono(source, _exp_decay(seconds=0.05, tau=0.01))
    with pytest.raises(ValueError, match="trim_leading requires report_leading_silence"):
        import_samples([source], _pool(tmp_path), trim_leading=True)
