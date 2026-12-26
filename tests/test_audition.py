"""Synthetic-only offline renderer and blind A/B audition checks for #80."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.audition import (
    AuditionPair,
    LUFS_TARGET,
    SAMPLE_RATE,
    SCALES,
    build_session,
    collect_vote,
    count_repeated_pairs,
    export_session_wavs,
    feature_difference,
    feature_keys,
    is_path_like,
    level_match,
    log_trial,
    render,
    step_duration_s,
    tick_duration_s,
    validate_rating,
    velocity_to_gain_approximate,
)
from ghostbreak.audition import cli as audition_cli
from ghostbreak.audition.cli import main as audition_main
from ghostbreak.audition.features import FEATURE_FIELDS
from ghostbreak.audition.render import FADE_S, amp_vol_to_gain_approximate
from ghostbreak.audition.session import load_blind_mapping
from ghostbreak.kits import Kit, KitEntry, kit_id
from ghostbreak.kits.manifest import CORE_ROLES
from ghostbreak.kits.preferences import fit
from ghostbreak.project.breakbeat import Hit
from ghostbreak.samples.features import CACHE_VERSION, CALIBRATION_VERSION


@dataclass(frozen=True)
class _Break:
    hits: tuple[Hit, ...]
    steps: int = 64
    style: str = "jungle"
    bpm_hint: int = 165


def _click(gain: float = 1.0, length: int = 4) -> np.ndarray:
    buf = np.zeros(length, dtype=np.float64)
    buf[0] = gain
    return buf


def _kit(*, seed: int = 1, style: str = "jungle") -> Kit:
    return Kit(
        style=style,
        seed=seed,
        core={
            "kick": KitEntry(f"{seed:064x}", f"kick_{seed}.wav"),
            "snare": KitEntry(f"{seed + 10:064x}", f"snare_{seed}.wav"),
            "hat": KitEntry(f"{seed + 20:064x}", f"hat_{seed}.wav"),
        },
        variants={},
        config_hash="cfg",
        index_hash="idx",
        cache_version=CACHE_VERSION,
        calibration_version=CALIBRATION_VERSION,
    )


def _onset_samples(audio: np.ndarray, threshold: float = 0.1) -> list[int]:
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    peaks = np.where(np.abs(mono) >= threshold)[0]
    if len(peaks) == 0:
        return []
    # Collapse contiguous runs to the first sample of each click.
    onsets = [int(peaks[0])]
    for sample in peaks[1:]:
        if sample > onsets[-1] + 2:
            onsets.append(int(sample))
    return onsets


def test_click_kit_onsets_at_each_scale() -> None:
    """Onsets land at exact sample positions at 1X, 1/2X and 1/4X."""

    tempo = 165.0
    # Three hits on track 0 at steps 1, 5, 9.
    break_ = _Break(hits=(Hit(0, 1, 127), Hit(0, 5, 127), Hit(0, 9, 127)), steps=16)
    kit = {0: _click(1.0)}

    for scale in ("1X", "1/2X", "1/4X"):
        audio = render(break_, kit, tempo, scale=scale)
        step_frames = step_duration_s(tempo, scale) * SAMPLE_RATE
        expected = []
        for loop in range(2):
            origin = loop * int(round(16 * step_frames))
            for step in (1, 5, 9):
                expected.append(origin + int(round((step - 1) * step_frames)))
        got = _onset_samples(audio)
        assert got == expected, f"scale={scale}: {got} != {expected}"


def test_microtiming_plus_minus_23_ticks() -> None:
    tempo = 165.0
    break_ = _Break(hits=(Hit(0, 5, 127),), steps=16)
    kit = {0: _click(1.0)}
    tick = tick_duration_s(tempo) * SAMPLE_RATE
    step_frames = step_duration_s(tempo, "1X") * SAMPLE_RATE
    base = int(round(4 * step_frames))  # step 5 → index 4

    for ticks in (-23, 23):
        audio = render(break_, kit, tempo, groove={(0, 5): ticks})
        got = _onset_samples(audio)
        # First loop only assertion target; second loop shifts by one loop.
        assert got[0] == base + int(round(ticks * tick))


def test_monophonic_cut_with_2ms_fade() -> None:
    tempo = 165.0
    # Two hits one step apart; long decaying voice on the track.
    break_ = _Break(hits=(Hit(0, 1, 127), Hit(0, 2, 127)), steps=16)
    step_frames = int(round(step_duration_s(tempo) * SAMPLE_RATE))
    decay = np.linspace(1.0, 0.0, step_frames * 3, dtype=np.float64)
    audio = render(break_, {0: decay}, tempo)

    fade_n = max(1, int(round(FADE_S * SAMPLE_RATE)))
    second = step_frames
    # Just before the second trig the first voice is still at full level.
    assert audio[second - 1, 0] == pytest.approx(float(decay[second - 1]), abs=1e-12)
    # Mid-fade: first voice is attenuated by the 2 ms ramp; second voice plays.
    mid_local = fade_n // 2
    mid = second + mid_local
    fade = np.linspace(1.0, 0.0, fade_n, endpoint=True)[mid_local]
    expected_mid = float(decay[second + mid_local]) * float(fade) + float(decay[mid_local])
    assert audio[mid, 0] == pytest.approx(expected_mid, abs=1e-9)
    # After the fade window only the second voice remains (first is cut).
    after = second + fade_n + 1
    assert audio[after, 0] == pytest.approx(float(decay[fade_n + 1]), abs=1e-9)
    # Without the cut, the first voice would still be loud here.
    assert abs(float(decay[after])) > 0.4


def test_level_match_12db_and_peaky_equal_attenuation() -> None:
    rng = np.random.default_rng(0)
    # Long enough for BS.1770 gating (>400 ms); shaped noise so gates pass.
    n = SAMPLE_RATE * 2
    quiet = 0.02 * rng.standard_normal((n, 2))
    loud = quiet * (10.0 ** (12.0 / 20.0))  # +12 dB
    matched = level_match(quiet, loud, SAMPLE_RATE)
    assert abs(matched.lufs_a - matched.lufs_b) <= 0.2
    assert abs(matched.lufs_a - LUFS_TARGET) <= 0.2
    assert abs(matched.lufs_b - LUFS_TARGET) <= 0.2
    assert matched.true_peak_a_dbtp <= -1.0 + 1e-6
    assert matched.true_peak_b_dbtp <= -1.0 + 1e-6

    # Peaky pair: after loudness match one side would exceed -1 dBTP.
    peaky = np.zeros((n, 2), dtype=np.float64)
    peaky[:, :] = 0.01 * rng.standard_normal((n, 2))
    peaky[n // 2, :] = 0.99  # hot impulse
    dull = 0.05 * rng.standard_normal((n, 2))
    peak_match = level_match(dull, peaky, SAMPLE_RATE)
    assert peak_match.peak_attenuation_db > 0.0
    # Equal attenuation: LUFS difference stays within tolerance.
    assert abs(peak_match.lufs_a - peak_match.lufs_b) <= 0.2
    assert peak_match.true_peak_a_dbtp <= -1.0 + 1e-6
    assert peak_match.true_peak_b_dbtp <= -1.0 + 1e-6


def test_four_bar_render_reports_timing(capsys: pytest.CaptureFixture[str]) -> None:
    """A 4-bar render timing is reported without asserting the budget."""

    break_ = _Break(
        hits=tuple(Hit(track, step, 100) for track in range(3) for step in range(1, 65, 4)),
        steps=64,
    )
    kit = {0: _click(0.5, 64), 1: _click(0.5, 64), 2: _click(0.5, 64)}
    start = time.perf_counter()
    audio = render(break_, kit, 165.0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    print(f"4-bar render wall time: {elapsed_ms:.3f} ms ({audio.shape[0]} frames)")
    # No assertion on the budget — acceptance only asks to report it.
    assert audio.ndim == 2 and audio.shape[1] == 2
    captured = capsys.readouterr()
    assert "4-bar render wall time:" in captured.out


def test_cli_mocked_stdin_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    votes = iter(["1", "great", "2", "kick-mud", "t", "", "x", "bad-decay"])

    def fake_input(prompt: str) -> str:
        return next(votes)

    code = audition_main(
        ["--seed", "11", "--pairs", "3", "--synthetic", "--session-root", str(tmp_path / "sessions")],
        input_fn=fake_input,
    )
    assert code == 0
    ratings = Path("data/private/ratings/kit-ab.jsonl")
    assert ratings.is_file()
    lines = ratings.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4  # 3 unique + 1 repeat
    for line in lines:
        record = validate_rating(json.loads(line))
        assert record["vote"] in {"1", "2", "t", "x"}
        assert "/" not in json.dumps(record)


def _cli_records(tmp_path: Path) -> list[dict]:
    ratings = tmp_path / "data" / "private" / "ratings" / "kit-ab.jsonl"
    return [
        validate_rating(json.loads(line))
        for line in ratings.read_text(encoding="utf-8").strip().splitlines()
    ]


def test_cli_synthetic_logs_nonzero_feature_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    answers = iter(["1", ""] * 4)
    code = audition_main(
        ["--seed", "11", "--pairs", "3", "--synthetic", "--session-root", str(tmp_path / "s")],
        input_fn=lambda prompt: next(answers),
    )
    assert code == 0
    records = _cli_records(tmp_path)
    assert len(records) == 4
    for record in records:
        assert record["kit_a_id"] != record["kit_b_id"]
        assert any(value != 0.0 for value in record["feature_difference"])


@pytest.mark.parametrize("scale", SCALES)
def test_cli_logs_votes_at_every_documented_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scale: str
) -> None:
    monkeypatch.chdir(tmp_path)
    answers = iter(["1", "great", "2", ""])
    code = audition_main(
        ["--seed", "11", "--pairs", "1", "--synthetic", "--scale", scale],
        input_fn=lambda prompt: next(answers),
    )
    assert code == 0
    records = _cli_records(tmp_path)
    assert [record["vote"] for record in records] == ["1", "2"]
    assert [record["scale"] for record in records] == [scale, scale]


def test_cli_afplay_nonzero_exit_is_a_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    player = tmp_path / "bin" / "afplay"
    player.parent.mkdir()
    player.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    player.chmod(0o755)
    monkeypatch.setenv("PATH", str(player.parent))
    code = audition_main(
        ["--seed", "11", "--pairs", "1", "--synthetic", "--export-only", "--afplay"]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("ghostbreak-audition: ")
    assert "non-zero exit status 1" in err


def _nested_row(digest: str, scale: float) -> dict:
    return {
        "sha256": digest,
        "timbre": {field: scale * (i + 1) for i, field in enumerate(FEATURE_FIELDS[:11])},
        "envelope": {"decay_20db_s": scale * 0.1, "decay_40db_s": scale * 0.2},
    }


def _patch_kit_loading(monkeypatch: pytest.MonkeyPatch, kits: dict[str, Kit]) -> None:
    monkeypatch.setattr(audition_cli, "load_kit", kits.__getitem__)
    monkeypatch.setattr(
        audition_cli,
        "_load_kit_voices",
        lambda kit, pool: {0: _click(), 1: _click(), 2: _click()},
    )


def _run_cli_with_features(
    tmp_path: Path, features: Path, answers: list[str]
) -> int:
    feed = iter(answers)
    return audition_main(
        [
            "--seed", "3", "--pairs", "1", "--kits", "one", "two",
            "--pool", str(tmp_path), "--features", str(features),
            "--session-root", str(tmp_path / "s"),
        ],
        input_fn=lambda prompt: next(feed),
    )


def test_cli_features_file_feeds_ratings_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    kits = {"one": _kit(seed=1), "two": _kit(seed=2)}
    _patch_kit_loading(monkeypatch, kits)
    rows = [
        _nested_row(entry.sha256, scale=float(kit.seed))
        for kit in kits.values()
        for entry in kit.core.values()
    ]
    features = tmp_path / "features.json"
    features.write_text(json.dumps(rows), encoding="utf-8")  # production array layout

    assert _run_cli_with_features(tmp_path, features, ["1", "", "2", ""]) == 0

    records = _cli_records(tmp_path)
    assert len(records) == 2  # one pair plus its repeat
    for record in records:
        sign = 1.0 if record["kit_a_id"] == kit_id(kits["one"]) else -1.0
        diff = record["feature_difference"]
        # kick centroid and kick decay_20db_s (nested envelope) at scales 1 vs 2.
        assert diff[0] == pytest.approx(-sign)
        assert diff[11] == pytest.approx(-sign * 0.1)
        assert any(value != 0.0 for value in diff)


def test_cli_features_cache_without_kit_rows_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _patch_kit_loading(monkeypatch, {"one": _kit(seed=1), "two": _kit(seed=2)})
    features = tmp_path / "features.json"
    features.write_text(json.dumps([_nested_row("f" * 64, scale=1.0)]), encoding="utf-8")

    assert _run_cli_with_features(tmp_path, features, []) == 2
    assert "no rows for any kit core sample" in capsys.readouterr().err


def test_cli_missing_features_file_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    kits = {"one": _kit(seed=1), "two": _kit(seed=2)}
    monkeypatch.setattr(audition_cli, "load_kit", kits.__getitem__)
    monkeypatch.setattr(
        audition_cli, "_load_kit_voices", lambda kit, pool: {0: _click()}
    )
    code = audition_main(
        [
            "--seed", "3", "--pairs", "1", "--kits", "one", "two",
            "--pool", str(tmp_path), "--features", str(tmp_path / "absent.json"),
            "--export-only", "--session-root", str(tmp_path / "s"),
        ]
    )
    assert code == 2
    assert "feature cache not found" in capsys.readouterr().err


def test_votes_and_tags_valid_and_unknown_rejected(tmp_path: Path) -> None:
    kit_a = _kit(seed=1)
    kit_b = _kit(seed=2)
    pair = AuditionPair(
        break_=_Break(hits=(Hit(0, 1, 127),), steps=16),
        kit_a=kit_a,
        kit_b=kit_b,
        kit_a_voices={0: _click(0.3)},
        kit_b_voices={0: _click(0.4)},
        tempo=165.0,
        style="jungle",
        pattern_seed=1,
        bars=4,
    )
    session = build_session([pair], seed=99, root=tmp_path / "sessions")
    trial = session.trials[0]
    answers = iter(["t", "great,off-style"])
    collect_vote(trial, input_fn=lambda _p: next(answers))
    path = log_trial(session, trial, ratings_path=tmp_path / "kit-ab.jsonl")
    record = json.loads(path.read_text(encoding="utf-8").strip())
    assert record["vote"] == "t"
    assert record["tags"] == ["great", "off-style"]

    with pytest.raises(ValueError, match="unknown tag"):
        collect_vote(
            session.trials[-1],
            input_fn=lambda prompt: "1" if "vote" in prompt else "not-a-tag",
        )


def test_session_contains_exactly_one_repeated_pair(tmp_path: Path) -> None:
    pairs = []
    for i in range(3):
        kit_a = _kit(seed=10 + i)
        kit_b = _kit(seed=20 + i)
        pairs.append(
            AuditionPair(
                break_=_Break(hits=(Hit(0, 1, 100), Hit(1, 5, 100)), steps=16),
                kit_a=kit_a,
                kit_b=kit_b,
                kit_a_voices={0: _click(0.2), 1: _click(0.2)},
                kit_b_voices={0: _click(0.3), 1: _click(0.3)},
                tempo=165.0,
                style="jungle",
                pattern_seed=7,
                bars=4,
            )
        )
    session = build_session(pairs, seed=123, root=tmp_path / "sessions")
    assert count_repeated_pairs(session) == 1
    assert len(session.trials) == 4
    mapping = load_blind_mapping(session)
    repeats = [t for t in mapping["trials"] if t["is_repeat"]]
    assert len(repeats) == 1
    repeat = repeats[0]
    # Same kit ids as one of the non-repeat trials.
    originals = [t for t in mapping["trials"] if not t["is_repeat"]]
    assert any(
        t["kit_a_id"] == repeat["kit_a_id"] and t["kit_b_id"] == repeat["kit_b_id"]
        for t in originals
    )
    # Order re-randomised: blind labels for the repeat need not match the original.
    original = next(
        t
        for t in originals
        if t["kit_a_id"] == repeat["kit_a_id"] and t["kit_b_id"] == repeat["kit_b_id"]
    )
    # Same kits; labels may differ (re-roll). Just check both maps are complete.
    assert set(repeat["label_to_kit"]) == {"1", "2"}
    assert set(original["label_to_kit"]) == {"1", "2"}
    # Blind order reproducible from seed.
    again = build_session(pairs, seed=123, root=tmp_path / "sessions2")
    assert load_blind_mapping(again)["trials"] == mapping["trials"]


def _rating_record() -> dict:
    return {
        "session_id": "s1",
        "timestamp": "2026-12-17T00:00:00Z",
        "style": "jungle",
        "bpm": 165.0,
        "pattern_seed": 1,
        "bars": 4,
        "scale": "1X",
        "kit_a_id": "a" * 64,
        "kit_b_id": "b" * 64,
        "play_order": ["a" * 64, "b" * 64],
        "vote": "1",
        "tags": ["great"],
        "render_version": 1,
        "lufs_target": -14.0,
        "cache_version": 1,
        "calibration_version": 1,
        "feature_difference": [0.0] * len(feature_keys()),
    }


def test_path_like_strings_rejected_by_schema() -> None:
    base = _rating_record()
    assert validate_rating(base)["vote"] == "1"

    for bad in ("/tmp/x", "C:\\kits\\a", "..\\escape", "C:"):
        assert is_path_like(bad)
        dirty = dict(base)
        dirty["session_id"] = bad
        with pytest.raises(ValueError, match="path-like"):
            validate_rating(dirty)

    dirty = dict(base)
    dirty["tags"] = ["great"]
    dirty["style"] = "jungle/path"
    with pytest.raises(ValueError, match="path-like"):
        validate_rating(dirty)


@pytest.mark.parametrize("scale", SCALES)
def test_preferences_read_votes_at_every_documented_scale(
    tmp_path: Path, scale: str
) -> None:
    log = tmp_path / "kit-ab.jsonl"
    record = {**_rating_record(), "scale": scale}
    log.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert fit(log).sample_count == 1


@pytest.mark.parametrize("scale", ["/tmp/x", "1/2X/kick", "1/8X", "..", "C:"])
def test_undocumented_scale_rejected_by_schema(scale: str) -> None:
    with pytest.raises(ValueError, match="scale must be one of"):
        validate_rating({**_rating_record(), "scale": scale})


def test_path_like_field_rejected_alongside_slashed_scale() -> None:
    record = {**_rating_record(), "scale": "1/2X"}
    for key in ("session_id", "timestamp", "style", "kit_a_id", "kit_b_id"):
        with pytest.raises(ValueError, match=f"{key}.*path-like|path-like.*{key}"):
            validate_rating({**record, key: "packs/x"})
    with pytest.raises(ValueError, match="path-like"):
        validate_rating({**record, "play_order": ["a" * 64, "packs/x"]})


def test_tick_scaling_unknown_documented() -> None:
    # 1/2X and 1/4X still use the 1X tick duration.
    assert tick_duration_s(120.0) == pytest.approx(60.0 / (120.0 * 96.0))
    import ghostbreak.audition.render as render_mod

    assert "UNKNOWN" in render_mod.__doc__
    assert "1/2X" in render_mod.__doc__


def test_velocity_proxy_labelled_approximate() -> None:
    assert amp_vol_to_gain_approximate(64) == pytest.approx(1.0)
    assert amp_vol_to_gain_approximate(0) == 0.0
    assert velocity_to_gain_approximate(127) == pytest.approx(1.0)
    assert "approximate" in amp_vol_to_gain_approximate.__doc__.casefold()


def test_feature_difference_length() -> None:
    a = _kit(seed=1)
    b = _kit(seed=2)
    diff = feature_difference(a, b)
    assert len(diff) == len(CORE_ROLES) * len(FEATURE_FIELDS)
    assert len(diff) == len(feature_keys())


def test_blind_reveal_only_after_vote(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pair = AuditionPair(
        break_=_Break(hits=(Hit(0, 1, 127),), steps=16),
        kit_a=_kit(seed=3),
        kit_b=_kit(seed=4),
        kit_a_voices={0: _click(0.25)},
        kit_b_voices={0: _click(0.35)},
        tempo=165.0,
        style="jungle",
        pattern_seed=3,
        bars=4,
    )
    session = build_session([pair], seed=5, root=tmp_path / "s")
    trial = session.trials[0]
    assert trial.revealed is False
    answers = iter(["2", ""])
    collect_vote(trial, input_fn=lambda _p: next(answers))
    assert trial.revealed is True
    out = capsys.readouterr().out
    assert "revealed:" in out


def test_export_wav_pairs(tmp_path: Path) -> None:
    pair = AuditionPair(
        break_=_Break(hits=(Hit(0, 1, 127), Hit(0, 5, 100)), steps=16),
        kit_a=_kit(seed=8),
        kit_b=_kit(seed=9),
        kit_a_voices={0: _click(0.2, 32)},
        kit_b_voices={0: _click(0.5, 32)},
        tempo=165.0,
        style="jungle",
        pattern_seed=8,
        bars=4,
    )
    session = build_session([pair], seed=8, root=tmp_path / "s")
    wavs = export_session_wavs(session)
    assert len(wavs) == 2  # one unique + one repeat
    for path_1, path_2 in wavs:
        assert path_1.is_file() and path_2.is_file()
        assert path_1.stat().st_size > 44
        assert str(path_1).startswith(str(tmp_path))
