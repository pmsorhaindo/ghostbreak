"""Private descriptor cache (#77). Synthetic fixtures only."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.samples import features as features_mod
from ghostbreak.samples.audio import encode_wav, read_audio
from ghostbreak.samples.convert import quantize_pcm
from ghostbreak.samples.features import (
    CACHE_VERSION,
    build_features,
    main,
)
from ghostbreak.samples.index import main as index_main
from ghostbreak.samples.resample import TARGET_RATE
from ghostbreak.samples.synth import render_voice
from audio_factory import sha256
from synth_fixtures import synth_kit_dir


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    pool = Path("pool")
    pool.mkdir()
    return pool


def _write_float_wav(path: Path, samples: np.ndarray, sample_rate: int = TARGET_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    pcm = quantize_pcm(audio, 24, dither=False, rng=np.random.default_rng(0))
    path.write_bytes(encode_wav(pcm, sample_rate, 24))


def _click_train(
    times_s: list[float],
    *,
    sample_rate: int = TARGET_RATE,
    duration_s: float | None = None,
) -> np.ndarray:
    end = (max(times_s) + 0.08) if duration_s is None else duration_s
    frames = int(round(end * sample_rate))
    mono = np.zeros(frames, dtype=np.float64)
    click = np.linspace(1.0, 0.0, max(8, sample_rate // 500))
    for time in times_s:
        start = int(round(time * sample_rate))
        stop = min(frames, start + click.size)
        mono[start:stop] += click[: stop - start]
    peak = float(np.max(np.abs(mono))) or 1.0
    return (0.9 * mono / peak)[:, None]


def _decay_burst(decay_s: float, *, sample_rate: int = TARGET_RATE) -> np.ndarray:
    """High-passed noise with an approximate −20 dB decay near ``decay_s``."""

    duration = max(0.25, decay_s * 4.0)
    n = int(round(duration * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(n)
    # One-pole high-pass-ish emphasis so envelope measures see a clear hit.
    noise = np.diff(noise, prepend=noise[0])
    tau = max(decay_s / math.log(10.0), 1e-4)
    signal = noise * np.exp(-t / tau)
    attack = min(n, sample_rate // 200)
    signal[:attack] *= np.linspace(0.0, 1.0, attack)
    peak = float(np.max(np.abs(signal))) or 1.0
    return (0.85 * signal / peak)[:, None]


def _index_pool(pool: Path) -> list[dict]:
    assert index_main([str(pool)]) == 0
    return json.loads(Path("data/private/sample-index.json").read_text())


def test_incremental_cache_skips_descriptor_work(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synth_kit_dir(workspace / "kit", seed=1)
    for name in ("kick.wav", "snare.wav", "closed_hat.wav"):
        source = workspace / "kit" / name
        target = workspace / name
        target.write_bytes(source.read_bytes())
    _index_pool(workspace)

    calls = {"timbre": 0}

    real = features_mod._measure_timbre

    def counted(samples, sample_rate):
        calls["timbre"] += 1
        return real(samples, sample_rate)

    monkeypatch.setattr(features_mod, "_measure_timbre", counted)
    assert main([str(workspace)]) == 0
    first_calls = calls["timbre"]
    assert first_calls >= 1
    first = Path("data/private/sample-features.json").read_bytes()

    calls["timbre"] = 0
    assert main([str(workspace)]) == 0
    assert calls["timbre"] == 0
    assert Path("data/private/sample-features.json").read_bytes() == first


def test_sources_read_only_and_edge_cases(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Synth one-shots under class folders.
    kick = render_voice("kick", 2, "bright-clean")
    snare = render_voice("snare", 2, "bright-clean")
    _write_float_wav(workspace / "Kicks" / "kick.wav", kick)
    _write_float_wav(workspace / "Snares" / "snare.wav", snare)

    # 4-click pattern → multi_onset (folder name must not contain "loop").
    _write_float_wav(
        workspace / "Patterns" / "four_click.wav",
        _click_train([0.05, 0.30, 0.55, 0.80]),
    )

    # 96 kHz copy of a short click, analysed after SciPy resampling.
    click_44 = _click_train([0.02], duration_s=0.2)
    mono = click_44[:, 0]
    # Upsample crudely then write as 96 kHz; features resamples with SciPy.
    n96 = int(round(len(mono) * 96000 / TARGET_RATE))
    t44 = np.arange(len(mono)) / TARGET_RATE
    t96 = np.arange(n96) / 96000
    up = np.interp(t96, t44, mono)
    _write_float_wav(workspace / "Kicks" / "click_96k.wav", up[:, None], 96000)

    # Bit-identical stereo → fold loss 0.
    left = render_voice("rim", 4, "bright-clean")[:, 0]
    stereo = np.column_stack((left, left))
    _write_float_wav(workspace / "Perc" / "dual_mono.wav", stereo)

    # 3 s pad → duration reject.
    pad = np.zeros((int(3.0 * TARGET_RATE), 1), dtype=np.float64)
    pad[1000:1040, 0] = np.linspace(0.5, 0.0, 40)
    _write_float_wav(workspace / "Pads" / "long_pad.wav", pad)

    # Short OH_01.wav: open-hat cue wins over a closed-like decay.
    _write_float_wav(workspace / "Hats" / "OH_01.wav", _decay_burst(0.04))

    for path in workspace.rglob("*.wav"):
        path.chmod(0o444)
    before = {
        path: (sha256(path), path.stat().st_mtime_ns, path.stat().st_size, path.stat().st_mode)
        for path in workspace.rglob("*.wav")
    }

    _index_pool(workspace)
    assert main([str(workspace)]) == 0
    out = capsys.readouterr().out
    assert "pool/" not in out
    assert "OH_01" not in out
    assert "one_shots=" in out

    rows = {
        row["path"]: row
        for row in json.loads(Path("data/private/sample-features.json").read_text())
    }
    assert rows["Patterns/four_click.wav"]["one_shot"] is False
    assert rows["Patterns/four_click.wav"]["one_shot_reason"] == "multi_onset"
    assert rows["Kicks/click_96k.wav"]["timbre"]["spectral_centroid_hz"] is not None
    fold = rows["Perc/dual_mono.wav"]["timbre"]["mono_fold_loss_db"]
    assert fold is not None and abs(fold) < 1e-9
    assert rows["Pads/long_pad.wav"]["one_shot"] is False
    assert rows["Pads/long_pad.wav"]["one_shot_reason"] == "duration"
    assert rows["Hats/OH_01.wav"]["subrole"] == "open_hat"
    assert rows["Hats/OH_01.wav"]["subrole_source"] == "filename"

    after = {
        path: (sha256(path), path.stat().st_mtime_ns, path.stat().st_size, path.stat().st_mode)
        for path in before
    }
    assert after == before


def test_hat_acoustic_fallback_and_subrole_overrides(workspace: Path) -> None:
    closed = _decay_burst(0.04)
    opened = _decay_burst(0.30)
    _write_float_wav(workspace / "Hats" / "generic_a.wav", closed)
    _write_float_wav(workspace / "Hats" / "generic_b.wav", opened)
    _write_float_wav(workspace / "Snares" / "snare.wav", render_voice("snare", 0, "bright-clean"))
    _index_pool(workspace)

    assert main([str(workspace)]) == 0
    rows = {
        row["path"]: row
        for row in json.loads(Path("data/private/sample-features.json").read_text())
    }
    assert rows["Hats/generic_a.wav"]["subrole"] == "closed_hat"
    assert rows["Hats/generic_a.wav"]["subrole_source"] == "acoustic"
    assert rows["Hats/generic_b.wav"]["subrole"] == "open_hat"
    assert rows["Hats/generic_b.wav"]["subrole_source"] == "acoustic"

    overrides = Path("data/private/sample-subroles.json")
    overrides.write_text(
        json.dumps({"Hats/generic_a.wav": "open_hat"}, indent=2) + "\n"
    )
    assert main([str(workspace), "--subrole-overrides", str(overrides)]) == 0
    rows = {
        row["path"]: row
        for row in json.loads(Path("data/private/sample-features.json").read_text())
    }
    assert rows["Hats/generic_a.wav"]["subrole"] == "open_hat"
    assert rows["Hats/generic_a.wav"]["subrole_source"] == "override"

    bad = Path("bad-subroles.json")
    bad.write_text(json.dumps({"Snares/snare.wav": "open_hat"}))
    assert main([str(workspace), "--subrole-overrides", str(bad)]) == 2


def test_sample_labels_still_reject_subroles(workspace: Path) -> None:
    _write_float_wav(workspace / "hat.wav", render_voice("closed_hat", 0, "bright-clean"))
    labels = Path("data/private/sample-labels.json")
    labels.parent.mkdir(parents=True, exist_ok=True)
    labels.write_text(json.dumps({"hat.wav": "open_hat"}))
    assert index_main([str(workspace)]) == 2


def test_cache_version_bump_remeasures(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_float_wav(workspace / "Kicks" / "kick.wav", render_voice("kick", 5, "bright-clean"))
    _index_pool(workspace)
    calls = {"n": 0}
    real = features_mod._measure_timbre

    def counted(samples, sample_rate):
        calls["n"] += 1
        return real(samples, sample_rate)

    monkeypatch.setattr(features_mod, "_measure_timbre", counted)
    assert main([str(workspace)]) == 0
    assert calls["n"] == 1
    calls["n"] = 0
    monkeypatch.setattr(features_mod, "CACHE_VERSION", CACHE_VERSION + 1)
    assert main([str(workspace)]) == 0
    assert calls["n"] == 1
    row = json.loads(Path("data/private/sample-features.json").read_text())[0]
    assert row["cache_version"] == CACHE_VERSION + 1


def test_calibration_frozen_without_recalibrate(workspace: Path) -> None:
    _write_float_wav(workspace / "Kicks" / "a.wav", render_voice("kick", 1, "bright-clean"))
    _write_float_wav(workspace / "Kicks" / "b.wav", render_voice("kick", 2, "dark-lofi"))
    _index_pool(workspace)
    assert main([str(workspace)]) == 0
    calibration = Path("data/private/feature-calibration.json")
    first = json.loads(calibration.read_text())
    assert "roles" in first and "kick" in first["roles"]
    kick_stats = first["roles"]["kick"]
    assert "spectral_centroid_hz" in kick_stats

    _write_float_wav(workspace / "Kicks" / "c.wav", render_voice("kick", 3, "bright-clean"))
    _index_pool(workspace)
    assert main([str(workspace)]) == 0
    second = json.loads(calibration.read_text())
    assert second["roles"]["kick"] == kick_stats

    assert main([str(workspace), "--recalibrate"]) == 0
    third = json.loads(calibration.read_text())
    assert third["roles"]["kick"] != kick_stats


def test_unreadable_skipped_not_fatal(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = workspace / "Kicks" / "kick.wav"
    _write_float_wav(good, render_voice("kick", 0, "bright-clean"))
    broken = workspace / "Kicks" / "broken.wav"
    broken.parent.mkdir(parents=True, exist_ok=True)
    broken.write_bytes(b"not-a-wav")
    # Index refuses broken audio; build a hand-written index instead.
    digest = sha256(good)
    Path("data/private").mkdir(parents=True, exist_ok=True)
    index = [
        {
            "path": "Kicks/kick.wav",
            "class": "kick",
            "class_source": "folder",
            "sample_rate": TARGET_RATE,
            "bit_depth": 24,
            "channels": 1,
            "frames": int(read_audio(good).info.frames),
            "sha256": digest,
        },
        {
            "path": "Kicks/broken.wav",
            "class": "kick",
            "class_source": "folder",
            "sample_rate": TARGET_RATE,
            "bit_depth": 24,
            "channels": 1,
            "frames": 10,
            "sha256": "0" * 64,
        },
    ]
    Path("data/private/sample-index.json").write_text(json.dumps(index, indent=2) + "\n")
    assert main([str(workspace)]) == 0
    out = capsys.readouterr().out
    assert "skipped" in out
    assert "broken" not in out
    rows = json.loads(Path("data/private/sample-features.json").read_text())
    assert len(rows) == 1
    assert rows[0]["sha256"] == digest


def test_build_features_unit_helpers(workspace: Path) -> None:
    _write_float_wav(workspace / "Hats" / "hat.wav", _decay_burst(0.04))
    index_rows = _index_pool(workspace)
    rows, rejects, skips = build_features(workspace, index_rows)
    assert len(rows) == 1
    assert rows[0]["subrole"] == "closed_hat"
    assert rejects == {}
    assert skips == []


def test_changed_file_remeasured_and_flam_ok(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = workspace / "Kicks" / "kick.wav"
    _write_float_wav(path, render_voice("kick", 7, "bright-clean"))
    _index_pool(workspace)
    calls = {"n": 0}
    real = features_mod._measure_timbre

    def counted(samples, sample_rate):
        calls["n"] += 1
        return real(samples, sample_rate)

    monkeypatch.setattr(features_mod, "_measure_timbre", counted)
    assert main([str(workspace)]) == 0
    assert calls["n"] == 1

    _write_float_wav(path, render_voice("kick", 8, "dark-lofi"))
    _index_pool(workspace)
    calls["n"] = 0
    assert main([str(workspace)]) == 0
    assert calls["n"] == 1

    flam = _click_train([0.05, 0.05 + 0.025], duration_s=0.35)
    _write_float_wav(workspace / "Snares" / "flam.wav", flam)
    looped = _click_train([0.05], duration_s=0.3)
    _write_float_wav(workspace / "Loops" / "single.wav", looped)
    _index_pool(workspace)
    assert main([str(workspace)]) == 0
    rows = {
        row["path"]: row
        for row in json.loads(Path("data/private/sample-features.json").read_text())
    }
    assert rows["Snares/flam.wav"]["one_shot"] is True
    assert rows["Loops/single.wav"]["one_shot"] is False
    assert rows["Loops/single.wav"]["one_shot_reason"] == "loop_cue"


def _features(pool: Path, *options: str, output: str = "sample-features.json") -> list[dict]:
    target = Path("data/private") / output
    assert main([str(pool), "--output", str(target), *options]) == 0
    return json.loads(target.read_text())


def _assert_warm_matches_cold(pool: Path, *options: str) -> dict:
    """Re-run over the existing cache, compare with an uncached run, return the row."""

    warm = _features(pool, *options)
    Path("data/private/cold.json").unlink(missing_ok=True)
    assert warm == _features(pool, *options, output="cold.json")
    assert len(warm) == 1
    return warm[0]


def _move(pool: Path, old: str, new: str) -> None:
    (pool / new).parent.mkdir(parents=True, exist_ok=True)
    (pool / old).rename(pool / new)
    _index_pool(pool)


def _count_measures(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    real = features_mod._measure_timbre

    def counted(samples, sample_rate):
        calls.append(sample_rate)
        return real(samples, sample_rate)

    monkeypatch.setattr(features_mod, "_measure_timbre", counted)
    return calls


@pytest.mark.parametrize(
    ("path", "samples", "options", "reason"),
    [
        ("Kicks/a.wav", _decay_burst(0.1), ["--max-duration", "0.1"], "duration"),
        ("Crash/a.wav", _decay_burst(0.1), ["--cymbal-max-duration", "0.1"], "duration"),
        (
            "Snares/a.wav",
            _click_train([0.05, 0.075], duration_s=0.35),
            ["--flam-window", "0.01"],
            "multi_onset",
        ),
    ],
    ids=["max-duration", "cymbal-max-duration", "flam-window"],
)
def test_cached_verdict_ignored_changed_gate_options(
    workspace: Path, path: str, samples: np.ndarray, options: list[str], reason: str
) -> None:
    _write_float_wav(workspace / path, samples)
    _index_pool(workspace)
    assert _features(workspace)[0]["one_shot"] is True

    row = _assert_warm_matches_cold(workspace, *options)
    assert (row["one_shot"], row["one_shot_reason"]) == (False, reason)
    # And back: a rejection must not stick either.
    assert _assert_warm_matches_cold(workspace)["one_shot"] is True


@pytest.mark.parametrize(
    ("accepted", "rejected", "samples", "reason"),
    [
        ("Kicks/a.wav", "Kicks/loops/a.wav", _decay_burst(0.1), "loop_cue"),
        (
            "Crash/a.wav",
            "Perc/a.wav",
            _click_train([0.05], duration_s=2.5),
            "duration",
        ),
    ],
    ids=["loop-cue", "cymbal-cue"],
)
def test_cached_verdict_ignored_moved_file(
    workspace: Path, accepted: str, rejected: str, samples: np.ndarray, reason: str
) -> None:
    _write_float_wav(workspace / accepted, samples)
    _index_pool(workspace)
    assert _features(workspace)[0]["one_shot"] is True

    _move(workspace, accepted, rejected)
    row = _assert_warm_matches_cold(workspace)
    assert (row["one_shot"], row["one_shot_reason"]) == (False, reason)

    _move(workspace, rejected, accepted)
    assert _assert_warm_matches_cold(workspace)["one_shot"] is True


def test_cached_pitch_ignored_changed_class(workspace: Path) -> None:
    _write_float_wav(workspace / "a.wav", render_voice("kick", 1, "bright-clean"))
    labels = Path("data/private/sample-labels.json")
    labels.parent.mkdir(parents=True)
    pitches = {}
    for sample_class in ("kick", "snare", "hat", "kick"):
        labels.write_text(json.dumps({"a.wav": sample_class}))
        _index_pool(workspace)
        row = _assert_warm_matches_cold(workspace)
        assert row["class"] == sample_class
        pitches[sample_class] = row["pitch"]
    # The fixture tells the three pitch paths apart.
    assert pitches["hat"] is None
    assert pitches["kick"] != pitches["snare"]


def test_cache_from_before_gate_inputs_were_recorded_is_remeasured(workspace: Path) -> None:
    _write_float_wav(workspace / "Kicks" / "a.wav", _decay_burst(0.1))
    _index_pool(workspace)
    rows = _features(workspace)
    for row in rows:
        row.pop("measured_for", None)
    Path("data/private/sample-features.json").write_text(json.dumps(rows))

    row = _assert_warm_matches_cold(workspace, "--max-duration", "0.1")
    assert row["one_shot_reason"] == "duration"


def test_cache_still_hits_when_gate_inputs_do_not_change(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_float_wav(workspace / "Snares" / "a.wav", _decay_burst(0.1))
    _index_pool(workspace)
    calls = _count_measures(monkeypatch)
    options = ["--max-duration", "inf"]
    _features(workspace, *options)
    assert len(calls) == 1

    # A plain rename, a class with the same pitch path, and a cymbal limit
    # that does not apply to this file.
    _move(workspace, "Snares/a.wav", "Perc/b.wav")
    row = _features(workspace, *options, "--cymbal-max-duration", "1.0")[0]
    assert len(calls) == 1
    assert (row["path"], row["class"]) == ("Perc/b.wav", "perc")
