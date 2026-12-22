"""Groove mining on synthetic loops with planted timing, dynamics and texture."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from audio_factory import write_pcm_wav
from groove_factory import SR, planted_break, planted_toploop, render_hits
from ghostbreak.audition.render import render, velocity_to_gain_approximate
from ghostbreak.generator.groove import _scale_velocity
from ghostbreak.generator import (
    STYLES, Break, GrooveFeel, GrooveTemplate, apply_groove, generate_bank, groove_offsets,
    groove_velocities,
)
from ghostbreak.groove import (
    SUBGENRES, LoopAnalysisError, analyze_loop, analyze_toploop, find_template, is_toploop,
    build_profiles, layer_toploop, measure_texture, pool_loops, pool_textures, read_pool, subgenres_for,
    summarise_toploop, write_pool,
)
from ghostbreak.groove.analyzer import detect_onsets, swing_ratio, swing_ticks, tick_ms
from ghostbreak.groove.cli import main as mine_main
from ghostbreak.groove.mining import SourceNameError, check_anonymous, source_names
from ghostbreak.groove.private import private_root
from ghostbreak.groove.templates import profile_from_dict, profile_to_dict
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.project.breakbeat import Hit
from ghostbreak.samples.synth import render_voice


@pytest.fixture
def private(tmp_path: Path, monkeypatch) -> Path:
    """A fake checkout as working directory. Returns its private root, not yet created."""

    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    monkeypatch.chdir(checkout)
    return checkout / "data" / "private"


# Analyzer


@pytest.mark.parametrize("family", ["bright-clean", "dark-lofi"])
@pytest.mark.parametrize("bpm", [90, 128, 174])
def test_break_timing_is_recovered_within_a_quarter_tick(bpm, family) -> None:
    hits = planted_break(swing=3, snare=2, hat=-1, drag=2)
    loop = analyze_loop(render_hits(hits, bpm, 4, seed=1, family=family), SR)

    assert loop.bpm == pytest.approx(bpm, abs=0.05)
    assert (loop.bars, loop.anchor) == (4, "kick")
    assert loop.push_pull["kick"] == pytest.approx(0, abs=0.1)
    assert loop.push_pull["snare"] == pytest.approx(2, abs=0.25)
    assert loop.push_pull["hat"] == pytest.approx(-1, abs=0.25)
    assert loop.swing_ticks == pytest.approx(3, abs=0.25)
    assert loop.swing_ratio == pytest.approx(27 / 21, abs=0.03)
    assert loop.swing_percent == pytest.approx(56.25, abs=0.6)
    assert loop.ghost_drag == pytest.approx(2, abs=0.25)
    assert loop.roles["kick"].count == 8
    assert loop.roles["snare"].count == 16
    ghosts = [e for e in loop.events if e.role == "snare" and e.ghost]
    assert {e.position + 1 for e in ghosts} == {8, 10}
    assert np.median([e.level_db for e in ghosts]) == pytest.approx(-14, abs=1.5)


def test_distributions_are_in_ticks_and_milliseconds() -> None:
    loop = analyze_loop(render_hits(planted_break(), 125, 4), SR, bpm=125)
    assert loop.tick_ms == pytest.approx(5.0) == tick_ms(125)
    for stats in loop.roles.values():
        assert stats.mean_ms == pytest.approx(5 * stats.mean_ticks)
        assert stats.p10_ms <= stats.median_ms <= stats.p90_ms
        assert len(stats.histogram) == 47 and sum(stats.histogram) == stats.count
    # Planted snares: backbeats at +3, ghosts at 3 + 2 + 4.
    histogram = loop.roles["snare"].histogram
    assert histogram[23 + 3] == 8 and histogram[23 + 9] == 8


def test_constant_lag_is_removed() -> None:
    plain = analyze_loop(render_hits(planted_break(), 124, 4), SR, bpm=124)
    late = analyze_loop(render_hits(planted_break(), 124, 4, lag_ms=8), SR, bpm=124)
    assert late.lag_ms - plain.lag_ms == pytest.approx(8, abs=0.1)
    assert late.push_pull == pytest.approx(plain.push_pull, abs=0.05)
    assert late.swing_ticks == pytest.approx(plain.swing_ticks, abs=0.05)


def test_swing_density_follows_frane() -> None:
    hits = [("hat", step, 0, 0) for step in range(1, 65) if step % 2 or step % 16 in (2, 8)]
    loop = analyze_loop(render_hits(hits, 120, 4), SR, bpm=120)
    assert loop.swing_density == pytest.approx(2 / 8)
    straight = [("hat", step, 0, 0) for step in range(1, 65, 2)]
    loop = analyze_loop(render_hits(straight, 120, 4), SR, bpm=120)
    assert loop.swing_density == 0 and loop.swing_ticks is None and loop.swing_ratio is None


@pytest.mark.parametrize("steps", [8, 16, 20, 24, 40])
@pytest.mark.parametrize("trim_s", [-0.004, 0.0, 0.004])
def test_swing_density_counts_only_the_steps_analysed(steps, trim_s) -> None:
    def density(played) -> float:
        audio = render_hits([("hat", step, 0, 0) for step in played], 120, 4)
        return analyze_loop(
            audio[: round((steps * 0.125 + trim_s) * SR)], SR, bpm=120
        ).swing_density

    assert density(range(1, steps + 1)) == 1
    half = [step for step in range(1, steps + 1) if step % 2 or step % 4 == 2]
    assert density(half) == pytest.approx(len([s for s in half if s % 2 == 0]) / (steps // 2))


def test_swing_density_after_a_late_downbeat_and_the_length_limit() -> None:
    hits = [("hat", step, 0, 0) for step in range(1, 65)]
    audio = render_hits(hits, 120, 4)
    assert analyze_loop(audio, SR, bpm=120, downbeat_s=0.25).swing_density == 1
    # 123 BPM puts the 64-second limit inside a bar.
    hits = [("hat", step, 0, 0) for step in range(1, 16 * 34 + 1)]
    assert analyze_loop(render_hits(hits, 123, 34), SR, bpm=123).swing_density == 1


@pytest.mark.parametrize("planted", [118, 120, 120.6, 121, 123])
def test_refined_tempo_stays_in_the_range(planted) -> None:
    audio = render_hits([("hat", step, 0, 0) for step in range(1, 33)], planted, 2)
    loop = analyze_loop(audio, SR, bpm_range=(120, 121))
    assert 120 <= loop.bpm <= 121
    if 120 <= planted <= 121:
        assert loop.bpm == pytest.approx(planted, abs=0.05) and loop.fit > 0.99
    else:
        assert loop.fit < 0.8  # An excluded tempo must not look like a good fit.


@pytest.mark.parametrize("bpm", [200, 240, 300])
def test_ghosts_survive_the_tail_of_a_loud_hat_at_the_fastest_tempi(bpm) -> None:
    hits = planted_toploop(bars=2, pocket=(0, 0, 0, 0))
    top = analyze_toploop(render_hits(hits, bpm, 2), SR, bpm=bpm)
    assert [event.step for event in top.loop.events] == list(range(1, 33))
    assert set(top.loop.roles) == {"hat"}
    assert max(abs(event.offset_ticks) for event in top.loop.events) < 0.5
    assert top.accents_db == pytest.approx((0, -12, -4, -6) * 4, abs=2.7)
    assert top.ghost_fraction == pytest.approx(0.25)
    assert top.loop.swing_density == 1 and top.loop.fit > 0.98
    # Other kits still lose ghosts up here, so the result says so.
    assert top.loop.dense is (bpm > 230)


def test_a_decaying_tail_adds_no_hits() -> None:
    sparse = [("hat", step, 0, 0) for step in range(1, 33, 4)]
    top = analyze_toploop(render_hits(sparse, 300, 2), SR, bpm=300)
    assert [event.step for event in top.loop.events] == list(range(1, 33, 4))


@pytest.mark.parametrize("ratio", [1.0, 1.2, 1.3, 2.0])
def test_swing_conversions_are_inverse(ratio) -> None:
    assert swing_ratio(swing_ticks(ratio)) == pytest.approx(ratio)
    assert swing_ticks(2) == pytest.approx(8)


@pytest.mark.parametrize("bpm", [82, 87, 100, 124, 140, 165, 178])
@pytest.mark.parametrize("swing", [0, 2, 5])
def test_tempo_is_found_without_a_hint(bpm, swing) -> None:
    for hits in (planted_break(2, swing=swing), planted_toploop(bars=2, pocket=(0, swing) * 2)):
        assert analyze_loop(render_hits(hits, bpm, 2), SR).bpm == pytest.approx(bpm, abs=0.2)


def test_bpm_settles_a_triplet_swing() -> None:
    # Eight ticks is an exact triplet, which is also a straight faster grid.
    audio = render_hits(planted_break(2, swing=8, snare=0, hat=0, drag=0), 100, 2)
    assert analyze_loop(audio, SR, bpm=100).swing_ratio == pytest.approx(2, abs=0.05)


def test_ghosts_below_the_one_shot_detector_floor_are_found() -> None:
    hits = [("snare", step, 0, -26 if step % 4 == 3 else 0) for step in range(1, 33, 2)]
    assert detect_onsets(render_hits(hits, 120, 2)).size == 16


def test_humanizer_statistics_are_recovered() -> None:
    rng = np.random.default_rng(5)
    persistence, spread, coupling = 0.7, 0.8, -0.3
    bars, state, hits = 16, 0.0, []
    drift = (0.0, 1.0, 0.0, -1.0)
    for step in range(1, 16 * bars + 1):
        state = persistence * state + np.sqrt(1 - persistence**2) * rng.normal()
        level = rng.normal(0, 2)
        ticks = spread * state + coupling * level + drift[(step - 1) // 16 % 4]
        hits.append(("hat", step, ticks, -6 + level))
    loop = analyze_loop(render_hits(hits, 124, bars), SR, bpm=124)
    assert loop.spread["hat"] == pytest.approx(spread, abs=0.2)
    assert loop.level_spread["hat"] == pytest.approx(2, abs=0.4)
    assert loop.coupling["hat"] == pytest.approx(coupling, abs=0.08)
    assert loop.persistence == pytest.approx(persistence, abs=0.2)
    # Correlated noise moves each bar's own mean, so compare with what was
    # really planted rather than with the nominal drift.
    ticks = np.array([hit[2] for hit in hits]).reshape(-1, 4, 16)
    planted = ticks.mean(axis=(0, 2)) - ticks.mean()
    assert loop.bar_drift == pytest.approx(planted, abs=0.15)


def test_white_timing_has_no_coupling_or_persistence() -> None:
    rng = np.random.default_rng(1)
    hits = [("hat", step, rng.normal(), -6 + rng.normal(0, 2)) for step in range(1, 129)]
    loop = analyze_loop(render_hits(hits, 124, 8), SR, bpm=124)
    assert loop.coupling["hat"] == 0
    assert loop.persistence < 0.25


@pytest.mark.parametrize("condition", ["clean", "noise", "saturated", "room"])
def test_accuracy_holds_on_unseen_kits_and_dirty_audio(condition) -> None:
    """The conditions in docs/groove-mining.md, on kits not used for tuning."""

    rng = np.random.default_rng(99)
    errors = []
    for seed in range(40, 48):
        bpm, swing = rng.uniform(85, 178), rng.uniform(0, 6)
        snare, hat = rng.uniform(-3, 3), rng.uniform(-3, 3)
        hits = [
            (role, step, ticks + rng.normal(0, 0.5), level + rng.normal(0, 1))
            for role, step, ticks, level in planted_break(swing=swing, snare=snare, hat=hat)
        ]
        audio = render_hits(
            hits, bpm, 4, seed=seed, family=("bright-clean", "dark-lofi")[seed % 2]
        )
        if condition == "noise":
            audio += rng.standard_normal(audio.size) * np.abs(audio).max() * 10 ** (-50 / 20)
        elif condition == "saturated":
            audio = np.tanh(4 * audio / np.abs(audio).max())
        elif condition == "room":
            t = np.arange(round(0.25 * SR)) / SR
            impulse = rng.standard_normal(t.size) * np.exp(-t / 0.06)
            impulse *= 10 ** (-3 / 20) / np.sqrt(np.sum(impulse**2))
            audio = audio + np.convolve(audio, impulse)[: audio.size]
        assert analyze_loop(audio, SR).bpm == pytest.approx(bpm, abs=0.3)
        loop = analyze_loop(audio, SR, bpm=bpm)
        # A wet room turns some hats into percussion. Pooling treats both alike.
        top = [
            e.offset_ticks for e in loop.events
            if e.role in ("hat", "perc") and e.position % 2 == 0
        ]
        errors.append([
            loop.push_pull["snare"] - snare, np.median(top) - hat, loop.swing_ticks - swing,
        ])
    # Single loops can still be an outlier, which is why pools take medians.
    assert np.median(np.abs(errors), axis=0).max() < 0.5
    assert np.percentile(np.abs(errors), 90) < 1.0


def test_random_timing_fits_worse_than_a_groove() -> None:
    rng = np.random.default_rng(3)
    hits = [("hat", 1, float(t), -3) for t in np.cumsum(rng.uniform(12, 40, 60))]
    noise = analyze_loop(render_hits(hits, 124, 4), SR, bpm=124)
    groove = analyze_loop(render_hits(planted_break(), 124, 4), SR, bpm=124)
    assert noise.fit < 0.4 < 0.75 < groove.fit


def test_role_overrides_and_restrictions() -> None:
    audio = render_hits(planted_break(), 124, 4)
    loop = analyze_loop(audio, SR, bpm=124, role_by_step={11: "perc"})
    assert {e.role for e in loop.events if e.position == 10} == {"perc"}
    loop = analyze_loop(audio, SR, bpm=124, allowed_roles=("kick", "snare"))
    assert set(loop.roles) == {"kick", "snare"}


def test_stereo_and_other_sample_rates() -> None:
    audio = render_hits(planted_break(), 124, 4)
    stereo = analyze_loop(np.column_stack((audio, audio)), SR, bpm=124)
    assert stereo.push_pull == pytest.approx(analyze_loop(audio, SR, bpm=124).push_pull)
    from scipy.signal import resample_poly

    faster = analyze_loop(resample_poly(audio, 160, 147), 48_000, bpm=124)
    assert faster.push_pull == pytest.approx(stereo.push_pull, abs=0.1)


@pytest.mark.parametrize(("audio", "message"), [
    (np.zeros(SR), "silent"),
    (np.ones(100), "half a second"),
    (np.full(SR, np.nan), "non-finite"),
    (np.ones((SR, 3)), "mono or stereo"),
    (np.sin(np.arange(2 * SR) * 0.05), "too few onsets"),
])
def test_unusable_audio_is_refused(audio, message) -> None:
    with pytest.raises(LoopAnalysisError, match=message):
        analyze_loop(audio, SR)


# Top loops


@pytest.mark.parametrize("role", ["hat", "perc"])
@pytest.mark.parametrize("bpm", [100, 126])
def test_toploop_pocket_and_accents(role, bpm) -> None:
    top = analyze_toploop(render_hits(planted_toploop(role), bpm, 4, seed=2), SR)
    assert top.loop.bpm == pytest.approx(bpm, abs=0.05)
    assert top.loop.anchor == "beat"
    assert set(top.loop.roles) == {role}
    # A shaker's 12 ms swell blurs its attack, hence the wider tolerance.
    for name, ticks in zip(("beat", "e", "and", "a"), (0, 5, -2, 4), strict=True):
        assert top.pocket_ticks[name] == pytest.approx(ticks, abs=0.25 if role == "hat" else 0.6)
    assert top.accents_db == pytest.approx((0, -12, -4, -6) * 4, abs=1)
    assert top.accent_range_db == pytest.approx(12, abs=1)
    assert top.ghost_fraction == pytest.approx(0.25)
    assert top.ghost_spacing_steps == 4
    assert top.ghost_ratio_db == pytest.approx(-12, abs=1)
    assert is_toploop(top.loop)


def test_toploop_ghost_runs_decay() -> None:
    hits = planted_toploop(pocket=(0, 0, 0, 0), accents=(0, -11, -14, -17))
    top = analyze_toploop(render_hits(hits, 110, 4), SR, bpm=110)
    assert top.ghost_decay_db == pytest.approx(-3, abs=0.6)
    assert top.ghost_spacing_steps == 1
    assert top.ghost_fraction == pytest.approx(0.75)


def test_toploop_drift_and_coupling() -> None:
    rng = np.random.default_rng(8)
    hits = []
    for role, step, ticks, level in planted_toploop(bars=8, accents=(0, -6, -2, -4)):
        push = rng.normal(0, 2)
        hits.append((role, step, ticks - 0.25 * push + rng.normal(0, 0.5), level + push))
    top = analyze_toploop(render_hits(hits, 124, 8), SR, bpm=124)
    assert top.push_db_coupling == pytest.approx(-0.25, abs=0.08)
    assert top.drift_ticks == pytest.approx(0.5, abs=0.15)


def test_a_break_is_not_a_toploop_but_has_a_top_layer() -> None:
    loop = analyze_loop(render_hits(planted_break(), 124, 4), SR, bpm=124)
    assert not is_toploop(loop)
    assert summarise_toploop(loop).pocket_ticks["and"] == pytest.approx(-2, abs=0.25)


# Texture


def _tail(audio: np.ndarray, seconds: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    t = np.arange(round(seconds * SR)) / SR
    impulse = rng.standard_normal(t.size) * np.exp(-t / (seconds / 4))
    return audio + 0.05 * np.convolve(audio, impulse)[: audio.size]


def test_texture_tracks_each_planted_property() -> None:
    dry = render_hits(planted_break(2), 124, 2)
    base = measure_texture(dry, SR)
    assert base.side_mid_db is None and base.correlation is None

    from scipy.signal import butter, sosfilt

    dark = measure_texture(sosfilt(butter(4, 5_000, fs=SR, output="sos"), dry), SR)
    assert dark.air_db < base.air_db - 10 and dark.shelf_db < base.shelf_db - 10

    roomy = measure_texture(_tail(dry, 0.4), SR)
    assert roomy.tail_db > base.tail_db + 5
    assert roomy.floor_db > base.floor_db + 5

    noise = np.random.default_rng(1).standard_normal(dry.size) * 10 ** (-40 / 20)
    assert measure_texture(dry + noise, SR).floor_db > base.floor_db + 3

    squashed = measure_texture(np.tanh(8 * dry), SR)
    assert squashed.crest_db < base.crest_db - 3
    assert squashed.transient_db < base.transient_db


def test_stereo_width_is_measured_exactly() -> None:
    mid = render_hits(planted_break(2), 124, 2)
    side = np.random.default_rng(2).standard_normal(mid.size)
    side *= 10 ** (-12 / 20) * np.sqrt(np.mean(mid**2) / np.mean(side**2))
    texture = measure_texture(np.column_stack((mid + side, mid - side)), SR)
    assert texture.side_mid_db == pytest.approx(-12, abs=0.2)
    assert 0.8 < texture.correlation < 1


def test_texture_ignores_level() -> None:
    audio = render_hits(planted_break(2), 124, 2)
    loud, quiet = measure_texture(audio, SR), measure_texture(0.1 * audio, SR)
    for name in ("air_db", "crest_db", "transient_db", "floor_db", "tail_db"):
        assert getattr(loud, name) == pytest.approx(getattr(quiet, name), abs=0.01)


def test_texture_distance_ranks_the_matching_room_first() -> None:
    dry = [measure_texture(render_hits(planted_break(2), 124, 2, seed=s), SR) for s in range(3)]
    profile = pool_textures(dry)
    room = measure_texture(_tail(render_hits(planted_break(2), 124, 2, seed=5), 0.4), SR)
    assert profile.distance(dry[0]) < 1 < profile.distance(room)


# Pooling and JSON


def _mined(count: int = 5, **timing):
    hits = planted_break(**timing)
    audio = [render_hits(hits, 124, 4, seed=seed) for seed in range(count)]
    loops = [analyze_loop(a, SR, bpm=124) for a in audio]
    return pool_loops("mined pocket", loops, [measure_texture(a, SR) for a in audio])


@pytest.fixture(scope="module")
def mined():
    return _mined()


def test_pool_recovers_the_planted_template(mined) -> None:
    template, feel = mined.template, mined.template.feel
    assert (template.swing, template.push_pull[:3]) == (4, (0, 3, -2))
    assert feel.offsets[1][4] == pytest.approx(3, abs=0.25)
    assert feel.offsets[1][7] + feel.ghost_drag == pytest.approx(9, abs=0.25)
    assert feel.offsets[2][3] == pytest.approx(2, abs=0.25)
    assert feel.offsets[0][1] is None and feel.accents[0][1] is None
    assert feel.ghost_level == pytest.approx(-14, abs=1.5)
    assert max(feel.spread) < 0.3
    assert (mined.loops, mined.bpm, mined.shareable) == (5, 124, True)
    assert sum(mined.histograms["hat"]) == pytest.approx(1, abs=0.02)


def test_hats_and_percussion_fill_in_for_each_other(mined) -> None:
    feel = mined.template.feel
    assert "perc" not in mined.histograms
    assert feel.offsets[3] == feel.offsets[2] and feel.accents[3] == feel.accents[2]
    assert mined.template.push_pull[3] == -2


def test_each_loop_weighs_the_same() -> None:
    long = analyze_loop(render_hits(planted_break(8, swing=6), 124, 8), SR, bpm=124)
    short = analyze_loop(render_hits(planted_break(1, swing=2), 124, 1), SR, bpm=124)
    pooled = pool_loops("both", [long, short])
    assert pooled.template.swing == 4
    assert not pooled.shareable


def test_cells_backed_by_one_loop_are_dropped_from_a_shareable_pool() -> None:
    hits = planted_break()
    odd = [*hits, *(("kick", bar * 16 + 15, 0, 0) for bar in range(4))]
    loops = [analyze_loop(render_hits(h, 124, 4), SR, bpm=124) for h in (*[hits] * 4, odd)]
    assert pool_loops("one", loops[4:]).template.feel.offsets[0][14] is not None
    assert pool_loops("five", loops).template.feel.offsets[0][14] is None


@pytest.mark.parametrize("loud_step", [1, 7])
def test_sparse_accents_keep_their_range_in_the_pool(loud_step) -> None:
    hits = [
        ("hat", 16 * bar + step, 0, 0 if step == loud_step else -12)
        for bar in range(4) for step in range(1, 17)
    ]
    top = analyze_toploop(render_hits(hits, 120, 4), SR, bpm=120)
    curve = pool_loops("sparse", [top.loop], kind="toploop").template.feel.accents[2]
    assert curve[loud_step - 1] == 0
    assert max(curve) - min(curve) == pytest.approx(top.accent_range_db, abs=0.01)
    assert top.accent_range_db == pytest.approx(12, abs=1)


def test_accents_of_loops_that_peak_on_different_steps_still_start_at_zero() -> None:
    loops = []
    for loud in (1, 9):
        hits = [
            ("hat", 16 * bar + step, 0, 0 if step == loud else -8)
            for bar in range(4) for step in range(1, 17)
        ]
        loops.append(analyze_loop(render_hits(hits, 120, 4), SR, bpm=120))
    curve = pool_loops("both", loops).template.feel.accents[2]
    assert curve[0] == pytest.approx(0, abs=0.5) and curve[8] == pytest.approx(0, abs=0.5)
    assert max(curve) == 0 and curve[4] == pytest.approx(-4, abs=1)


def test_ghost_level_uses_the_same_reference_as_the_accents() -> None:
    # One snare in eight is 6 dB over the others, so the 90th percentile is not the loudest.
    hits = []
    for bar in range(4):
        hits += [("snare", 16 * bar + step, 0, 0 if step == 1 else -6) for step in range(1, 16, 2)]
        hits += [("snare", 16 * bar + 16, 0, -20)]
    feel = pool_loops(
        "snares", [analyze_loop(render_hits(hits, 100, 4), SR, bpm=100)]
    ).template.feel
    assert feel.accents[1][0] == 0
    assert feel.accents[1][4] == pytest.approx(-6, abs=1)
    assert feel.ghost_level == pytest.approx(-20, abs=1.5)


def test_pool_json_round_trip(private: Path, mined) -> None:
    path = private / "pool.json"
    write_pool(path, [mined, *SUBGENRES.values()])
    pool = read_pool(path)
    assert pool["mined pocket"] == mined
    assert all(pool[name] == profile for name, profile in SUBGENRES.items())
    assert [p.name for p in private.iterdir()] == ["pool.json"]
    with pytest.raises(ValueError, match="unique"):
        write_pool(path, [mined, mined])


def test_json_has_no_room_for_a_source(tmp_path: Path, mined) -> None:
    for where in ((), ("template",), ("template", "feel"), ("texture",)):
        data = json.loads(json.dumps(profile_to_dict(mined)))
        target = data
        for key in where:
            target = target[key]
        target["secret_pack.wav"] = 1
        with pytest.raises(ValueError, match="unknown field") as error:
            profile_from_dict(data)
        assert "secret" not in str(error.value)
    for bad in ("../loops/x", "pack/loop", "a.wav", "", "x" * 65):
        with pytest.raises(ValueError, match="id must be"):
            pool_loops(bad, [analyze_loop(render_hits(planted_break(1), 124, 1), SR, bpm=124)])
    with pytest.raises(ValueError, match="free text"):
        replace(mined, basis=("Some Pack Vol 3",))

    path = tmp_path / "pool.json"
    for text in ("{", "[]", '{"schema": "other", "profiles": []}',
                 '{"schema": "ghostbreak.groove-pool.v1", "profiles": [{}]}'):
        path.write_text(text)
        with pytest.raises(ValueError):
            read_pool(path)


_SECRET = "/Volumes/Secret Pack/zz_loop.wav"


def _set(*where, value):
    def change(profile: dict) -> None:
        for key in where[:-1]:
            profile = profile[key]
        profile[where[-1]] = value
    return change


_MALFORMED = {
    "path in histogram": _set("histograms", "hat", 5, value=_SECRET),
    "infinite share": _set("histograms", "hat", 5, value=float("inf")),
    "nan share": _set("histograms", "hat", 5, value=float("nan")),
    "boolean share": _set("histograms", "hat", 5, value=True),
    "negative share": _set("histograms", "hat", 5, value=-0.1),
    "shares over one": _set("histograms", "hat", value=[1] * 47),
    "short histogram": _set("histograms", "hat", value=[1.0]),
    "histogram role": _set("histograms", _SECRET, value=[0.0] * 46 + [1.0]),
    "histogram list": _set("histograms", value=[]),
    "histogram text": _set("histograms", "hat", value="x" * 47),
    "paths in quartile": _set("texture", "quartiles", "air_db", value=["a.wav", "b.wav", "c.wav"]),
    "nan quartile": _set("texture", "quartiles", "air_db", value=[float("nan")] * 3),
    "huge quartile": _set("texture", "quartiles", "air_db", value=[0, 1, 1e9]),
    "boolean quartile": _set("texture", "quartiles", "air_db", value=[False, True, True]),
    "density quartile": _set("texture", "quartiles", "tail_density", value=[0, 1, 2]),
    "falling quartile": _set("texture", "quartiles", "air_db", value=[2, 1, 0]),
    "scalar quartile": _set("texture", "quartiles", "air_db", value=1),
    "quartile list": _set("texture", "quartiles", value=[]),
    "texture count": _set("texture", "loops", value=_SECRET),
    "path in basis": _set("basis", value=[_SECRET]),
    "path in design basis": lambda p: p.update(origin="design", basis=[_SECRET]),
    "nested basis": lambda p: p.update(origin="design", basis=[{"a": _SECRET}]),
    "bpm text": _set("bpm", value=_SECRET),
    "bpm bool": _set("bpm", value=True),
    "bpm nan": _set("bpm", value=float("nan")),
    "density text": _set("swing_density", value=_SECRET),
    "density bool": _set("swing_density", value=True),
    "hits text": _set("hits", value=_SECRET),
    "style": _set("style", value=_SECRET),
    "id": _set("template", "id", value=_SECRET),
    "swing range": _set("template", "swing", value=10**9),
    "swing text": _set("template", "swing", value=_SECRET),
    "push range": _set("template", "push_pull", value=[0, 0, 0, 10**9]),
    "jitter range": _set("template", "jitter", value=10**9),
    "feel text": _set("template", "feel", "spread", value=[_SECRET] * 4),
    "feel nan": _set("template", "feel", "offsets", 0, 0, value=float("nan")),
    "feel list": _set("template", "feel", value=[]),
}


@pytest.mark.parametrize("name", list(_MALFORMED))
def test_malformed_pool_fails_redacted_and_unchanged(
    private: Path, tmp_path: Path, mined, name, capsys
) -> None:
    data = {
        "schema": "ghostbreak.groove-pool.v1",
        "profiles": [json.loads(json.dumps(profile_to_dict(mined)))],
    }
    _MALFORMED[name](data["profiles"][0])
    private.mkdir(parents=True)
    pool = private / "pool.json"
    pool.write_text(json.dumps(data))
    before = pool.read_bytes()
    with pytest.raises(ValueError):
        read_pool(pool)
    source = tmp_path / "loops"
    source.mkdir()
    assert mine_main([str(source), "--id", "x", "--output", str(pool)]) == 2
    error = capsys.readouterr().err
    assert "groove-mine: " in error and "no loop" not in error
    assert not any(word in error for word in ("Secret", ".wav", "zz_", "Traceback"))
    assert pool.read_bytes() == before


def test_unparseable_pools_are_refused_without_a_traceback(private: Path) -> None:
    private.mkdir(parents=True)
    path = private / "pool.json"
    head = b'{"schema": "ghostbreak.groove-pool.v1", "profiles": ['
    for body in (b"\xff", b"[" * 100_000, head + b"1" * 5_000 + b"]}", head + b"[]]}"):
        path.write_bytes(body)
        with pytest.raises(ValueError, match="groove pool|profile must"):
            read_pool(path)


def test_toploop_layers_over_a_break(mined) -> None:
    loop = analyze_toploop(render_hits(planted_toploop("perc"), 124, 4), SR, bpm=124).loop
    top = pool_loops("shaker", [loop], kind="toploop")
    # The shaker drives both of the generator's top tracks.
    assert top.template.feel.offsets[2] == top.template.feel.offsets[3]
    hybrid = layer_toploop("hybrid", mined, top)
    feel = hybrid.template.feel
    assert feel.offsets[:2] == mined.template.feel.offsets[:2]
    assert feel.accents[2:] == top.template.feel.accents[2:]
    assert (hybrid.kind, hybrid.loops, hybrid.shareable) == ("hybrid", 1, False)


# Generator


def _dense(style: str = "jungle") -> Break:
    hits = [Hit(track, step, 100) for step in range(1, 65) for track in range(4)]
    return Break(style, 165, tuple(hits))


def test_templates_without_a_feel_leave_velocity_and_defaults_alone() -> None:
    for index, pattern in enumerate(generate_bank(37)):
        assert groove_velocities(pattern, seed=1, pattern_index=index) is pattern.hits
        shaped, offsets = apply_groove(pattern, seed=1, pattern_index=index)
        assert shaped == pattern
        assert offsets == groove_offsets(pattern, seed=1, pattern_index=index)
    plain = generate_pattern_bank(37, 8, groove_intensity=0.7)
    explicit = generate_pattern_bank(
        37, 8, ["jungle"], groove_intensity=0.7, groove_template=find_template("jungle")
    )
    assert plain[1].groove.template_id == "jungle"
    assert explicit == generate_pattern_bank(37, 8, ["jungle"], groove_intensity=0.7)


def test_empty_feel_equals_the_static_template() -> None:
    static = GrooveTemplate("t", 5, (0, 2, -1, 1), jitter=0)
    pattern = _dense()
    assert groove_offsets(pattern, seed=1, template=replace(static, feel=GrooveFeel())) == (
        groove_offsets(pattern, seed=1, template=static)
    )


def test_feel_curves_ghosts_and_drift_add_up() -> None:
    curve = tuple(float(step) if step < 8 else None for step in range(16))
    empty = (None,) * 16
    feel = GrooveFeel(
        offsets=(empty, curve, empty, empty), ghost_drag=3.0, bar_drift=(0.0, 1.0, 0.0, -2.0),
        ghost_level=-20.0, ghost_decay=-4.0,
    )
    template = GrooveTemplate("t", 5, (0, 2, 0, 0), 0, feel)
    hits = (Hit(1, 5, 120), Hit(1, 8, 50), Hit(1, 10, 50), Hit(1, 21, 120), Hit(1, 53, 120))
    pattern = Break("DnB", 172, hits)
    assert groove_offsets(pattern, seed=1, template=template) == {
        (1, 5): 4, (1, 8): 7 + 3, (1, 10): 2 + 5 + 3, (1, 21): 4 + 1, (1, 53): 4 - 2,
    }
    velocities = [h.velocity for h in groove_velocities(pattern, seed=1, template=template)]
    # A dB is 127/64 of velocity: 120 - 39.7, then 4 dB less for the second ghost.
    assert velocities == [120, 80, 72, 120, 120]


def test_velocity_law_is_the_inverse_of_the_audition_renderer() -> None:
    """Fails if the renderer's gain curve changes without the generator's."""

    for start in (127, 122, 100):
        for db in range(0, -45, -3):
            velocity = round(_scale_velocity(start, db))
            ratio = velocity_to_gain_approximate(velocity) / velocity_to_gain_approximate(start)
            # Velocity and amp VOL both round, to about 0.25 and 1 dB.
            assert 20 * np.log10(ratio) == pytest.approx(db, abs=1.3)


def test_accents_move_with_intensity() -> None:
    accents = ((None,) * 16, (None,) * 16, (0.0, -12.0, -4.0, -6.0) * 4, (None,) * 16)
    template = GrooveTemplate("t", 0, (0, 0, 0, 0), 0, GrooveFeel(accents=accents))
    pattern = _dense()

    def hats(intensity: float) -> list[int]:
        hits = groove_velocities(pattern, seed=1, template=template, intensity=intensity)
        assert [(h.track, h.step) for h in hits] == [(h.track, h.step) for h in pattern.hits]
        assert all(h.velocity == 100 for h in hits if h.track != 2)
        return [h.velocity for h in hits if h.track == 2][:4]

    assert hats(0) == [100] * 4
    assert hats(1) == [100, 76, 92, 88]
    assert hats(0.5) == [100, 88, 96, 94]


def test_timing_and_velocity_share_one_humanizer() -> None:
    feel = GrooveFeel(level_spread=(0.0, 0.0, 3.0, 0.0), coupling=(0.0, 0.0, -2.0, 0.0))
    template = GrooveTemplate("t", 0, (0, 0, 0, 0), 0, feel)
    pattern = _dense()
    shaped, offsets = apply_groove(pattern, seed=4, template=template)
    hats = [h for h in shaped.hits if h.track == 2 and 1 < h.step < 64]
    ticks = [offsets.get((2, h.step), 0) for h in hats]
    assert np.corrcoef([h.velocity for h in hats], ticks)[0, 1] < -0.95
    assert not any(track != 2 for track, _ in offsets)
    assert (shaped, offsets) == apply_groove(pattern, seed=4, template=template)
    assert offsets != groove_offsets(pattern, seed=5, template=template)
    assert offsets != groove_offsets(pattern, seed=4, pattern_index=1, template=template)


def test_persistence_makes_the_drift_smoother() -> None:
    def lag_one(persistence: float) -> float:
        feel = GrooveFeel(spread=(0.0, 0.0, 6.0, 0.0), persistence=persistence)
        template = GrooveTemplate("t", 0, (0, 0, 0, 0), 0, feel)
        values = []
        for seed in range(20):
            offsets = groove_offsets(_dense(), seed=seed, template=template)
            line = [offsets.get((2, step), 0) for step in range(2, 64)]
            values.append(np.corrcoef(line[1:], line[:-1])[0, 1])
        return float(np.mean(values))

    assert abs(lag_one(0)) < 0.15
    assert lag_one(0.8) > 0.6


@pytest.mark.parametrize(("change", "error"), [
    ({"offsets": ((0.0,) * 16,) * 3}, TypeError),
    ({"offsets": ((0.0,) * 15,) * 4}, TypeError),
    ({"offsets": ((24.0,) * 16,) * 4}, ValueError),
    ({"spread": (0.0, 0.0, -1.0, 0.0)}, ValueError),
    ({"persistence": 1.0}, ValueError),
    ({"persistence": float("nan")}, ValueError),
    ({"ghost_level": 3.0}, ValueError),
    ({"coupling": (True, 0.0, 0.0, 0.0)}, TypeError),
    ({"bar_drift": (0.0,) * 3}, TypeError),
])
def test_feel_validation(change, error) -> None:
    with pytest.raises(error):
        GrooveFeel(**change)
    with pytest.raises(TypeError, match="feel"):
        GrooveTemplate("t", 0, (0, 0, 0, 0), feel={})  # type: ignore[arg-type]


def test_mined_template_survives_generation_rendering_and_mining_again(mined) -> None:
    """Closed loop: the generator plays the mined pocket and the analyzer hears it."""

    template = replace(mined.template, feel=replace(mined.template.feel, spread=(0.0,) * 4))
    hits = []
    for bar in range(4):
        start = 16 * bar
        hits += [Hit(0, start + 1, 124), Hit(0, start + 11, 124)]
        hits += [Hit(1, start + 5, 122), Hit(1, start + 13, 122)]
        hits += [Hit(1, start + 8, 50), Hit(1, start + 10, 46)]
        hits += [Hit(2, start + step, 110) for step in (2, 3, 4, 6, 7, 9, 12, 14, 15, 16)]
    pattern = Break("jungle", 124, tuple(sorted(hits, key=lambda h: (h.step, h.track))))
    shaped, offsets = apply_groove(pattern, seed=9, template=template)
    assert offsets[1, 5] == 3 and offsets[2, 4] == 2
    kit = {
        track: render_voice(voice, 3, "bright-clean")[:, 0] * gain
        for track, voice, gain in ((0, "kick", 1), (1, "snare", 1), (2, "closed_hat", 0.5))
    }
    audio = render(shaped, kit, 124, groove=offsets)[: round(4 * 240 / 124 * SR)]
    again = analyze_loop(audio, SR, bpm=124)
    assert again.push_pull["snare"] == pytest.approx(3, abs=0.3)
    assert again.push_pull["hat"] == pytest.approx(-2, abs=0.3)
    assert again.swing_ticks == pytest.approx(4, abs=0.3)

    # The dB contour comes back too, within the renderer's 1 dB steps.
    feel, heard = template.feel, pool_loops("again", [again]).template.feel
    assert feel.accents[2][5] - feel.accents[2][6] == pytest.approx(-4, abs=0.5)
    for cell in (1, 3, 5, 6, 8, 11, 13, 14, 15):
        assert heard.accents[2][cell] - heard.accents[2][6] == pytest.approx(
            feel.accents[2][cell] - feel.accents[2][6], abs=1.3
        )
    assert feel.ghost_level == pytest.approx(-14, abs=1.5)
    assert heard.ghost_level == pytest.approx(feel.ghost_level, abs=1.3)


# Built-in subgenres


def test_subgenres_cover_every_style_and_say_they_are_designs() -> None:
    assert {p.style for p in SUBGENRES.values()} == set(STYLES)
    for style in STYLES:
        assert len(subgenres_for(style)) >= 2
    for profile in SUBGENRES.values():
        assert profile.origin == "design" and profile.loops == 0 and profile.texture is None
        assert any("design choices" in line for line in profile.basis)
        feel = profile.template.feel
        assert len(set(feel.accents[2])) > 1 and max(feel.spread) > 0
        if any("Frane (2017)" in line for line in profile.basis):
            assert 1.0 <= swing_ratio(profile.template.swing) <= 1.3
    assert len({p.template.feel for p in SUBGENRES.values()}) == len(SUBGENRES)


@pytest.mark.parametrize("name", list(SUBGENRES))
def test_subgenres_shape_generated_patterns(name) -> None:
    profile = SUBGENRES[name]
    styles = [profile.style]
    plain = generate_pattern_bank(11, 4, styles)
    shaped = generate_pattern_bank(
        11, 4, styles, groove_intensity=1.0, groove_template=find_template(name)
    )
    for before, after in zip(plain, shaped, strict=True):
        assert after.groove.template_id == name
        assert after.offsets() and all(abs(t) <= 23 for t in after.offsets().values())
        a, b = before.to_break().hits, after.to_break().hits
        assert [(h.track, h.step) for h in a] == [(h.track, h.step) for h in b]
        assert [h.velocity for h in a] != [h.velocity for h in b]
        assert all(1 <= h.velocity <= 127 for h in b)
    assert shaped == generate_pattern_bank(
        11, 4, styles, groove_intensity=1.0, groove_template=find_template(name)
    )


def test_built_in_templates_win_over_the_pool(mined) -> None:
    # An older pool could hold a learned template under a built-in id. It is never used.
    own = replace(mined, template=replace(mined.template, id="dnb-liquid"))
    assert find_template("dnb-liquid", {"dnb-liquid": own}) is SUBGENRES["dnb-liquid"].template
    styled = replace(mined, template=replace(mined.template, id="DnB"))
    assert find_template("DnB", {"DnB": styled}).feel is None
    assert find_template("my feel", {"my feel": mined}) is mined.template
    assert find_template("dnb-liquid") is SUBGENRES["dnb-liquid"].template
    with pytest.raises(ValueError, match="unknown groove template"):
        find_template("nope")
    with pytest.raises(TypeError, match="groove_template"):
        generate_pattern_bank(1, groove_template="dnb-liquid")  # type: ignore[arg-type]


# CLI


@pytest.fixture
def loops(tmp_path: Path) -> Path:
    folder = tmp_path / "Secret Pack Vol 9"
    (folder / "tops").mkdir(parents=True)

    def save(name: str, audio: np.ndarray) -> None:
        pcm = np.rint(audio / np.abs(audio).max() * 30_000).astype(np.int16)
        write_pcm_wav(folder / name, pcm, SR)

    for seed in range(2):
        save(f"zz_break_{seed}_172bpm.wav", render_hits(planted_break(), 172, 4, seed=seed))
    save("tops/zz_shaker_172 BPM.wav", render_hits(planted_toploop(), 172, 4))
    (folder / "zz_broken.wav").write_bytes(b"not audio")
    save("zz_one_shot.wav", render_voice("kick", 0, "bright-clean")[:, 0])
    return folder


def test_cli_mines_a_folder_without_leaking_names(
    tmp_path: Path, private: Path, loops: Path, capsys
) -> None:
    before = {p: p.read_bytes() for p in loops.rglob("*") if p.is_file()}
    output = private / "groove" / "pool.json"
    assert mine_main([str(loops), "--id", "my feel", "--style", "DnB",
                      "--output", str(output)]) == 0
    assert {p: p.read_bytes() for p in loops.rglob("*") if p.is_file()} == before

    pool = read_pool(output)
    assert {name: (p.kind, p.loops) for name, p in pool.items()} == {
        "my feel-break": ("break", 2), "my feel-toploop": ("toploop", 1),
        "my feel": ("hybrid", 1),
    }
    assert pool["my feel-break"].template.swing == 4
    assert pool["my feel-break"].texture.loops == 2
    printed = capsys.readouterr()
    assert "skipped 1: unreadable" in printed.err
    for text in (output.read_text(), printed.out, printed.err):
        for secret in ("zz_", "Secret", "Pack", ".wav", str(tmp_path)):
            assert secret not in text

    # A second run adds to the pool and replaces its own id.
    args = [str(loops / "tops"), "--id", "shaker feel", "--output", str(output), "--kind", "toploop"]
    assert mine_main(args) == 0 and mine_main(args) == 0
    assert set(read_pool(output)) == {*pool, "shaker feel"}
    pattern = generate_pattern_bank(
        3, 1, ["DnB"], groove_intensity=1.0,
        groove_template=find_template("my feel", read_pool(output)),
    )[0]
    assert pattern.offsets()


def test_cli_refuses_unsafe_or_empty_runs(
    tmp_path: Path, private: Path, loops: Path, capsys
) -> None:
    good = str(private / "pool.json")
    empty = tmp_path / "empty"
    empty.mkdir()
    inside = loops / "data" / "private" / "pool.json"
    for args in (
        [str(loops), "--id", "x", "--output", str(tmp_path / "pool.json")],
        [str(loops), "--id", "x", "--output", str(private / "pool.txt")],
        [str(loops), "--id", "x", "--output", str(inside)],
        [str(loops), "--id", "a/b", "--output", good],
        [str(loops), "--id", "x", "--bpm", "5", "--output", good],
        [str(tmp_path / "Secret missing"), "--id", "x", "--output", good],
        [str(empty), "--id", "x", "--output", good],
    ):
        assert mine_main(args) == 2
    assert "Secret" not in capsys.readouterr().err
    assert not private.exists() and not inside.exists()


def test_cli_refuses_ids_that_repeat_a_source(
    tmp_path: Path, private: Path, loops: Path, capsys
) -> None:
    output = private / "groove" / "pool.json"
    alias = tmp_path / "Hidden Alias"
    alias.symlink_to(loops, target_is_directory=True)
    audio = render_hits(planted_break(), 172, 4, seed=5)
    write_pcm_wav(loops / "Mine-break.wav", np.rint(audio / np.abs(audio).max() * 30_000).astype(np.int16), SR)
    for folder, template_id in (
        (loops, "Mine"),  # Its -break id is that file's name.
        (alias, "Hidden Alias"),
        (loops, "tops"),
        (loops, "zz shaker 172 BPM"),
        (loops, "DnB"),
        (loops, "jungle-chopped"),
    ):
        assert mine_main([str(folder), "--id", template_id, "--output", str(output)]) == 2
        printed = capsys.readouterr()
        for secret in ("Secret", "Mine", "Alias", "zz_", str(tmp_path)):
            assert secret not in printed.err + printed.out
    assert not output.exists()


def test_every_built_id_is_checked() -> None:
    names = source_names([Path("/Volumes/Pack/Secret-toploop.wav")])
    with pytest.raises(SourceNameError):
        build_profiles("Secret", {"break": [], "toploop": []}, None, sources=names)
    with pytest.raises(SourceNameError):
        check_anonymous(["secret toploop"], names)
    assert build_profiles("Other", {"break": [], "toploop": []}, None, sources=names) == []
    with pytest.raises(ValueError, match="built-in"):
        pool_loops("DnB", [])


def _unsafe_outputs(checkout: Path, outside: Path) -> dict[str, Path]:
    """Outputs that git would not ignore, or that leave the checkout."""

    root = checkout / "data" / "private"
    root.mkdir(parents=True)
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / "link.json").symlink_to(outside / "x.json")
    (checkout / "docs").mkdir()
    return {
        "nested root": checkout / "docs" / "data" / "private" / "x.json",
        "checkout": checkout / "x.json",
        "relative": Path("local.json"),
        "sibling": checkout / "data" / "private-too" / "x.json",
        "parent": root / ".." / "x.json",
        "far parent": root / "new" / ".." / ".." / ".." / "x.json",
        "other root": outside / "data" / "private" / "x.json",
        "linked folder": root / "link" / "deep" / "x.json",
        "linked file": root / "link.json",
    }


@pytest.mark.parametrize("name", [
    "nested root", "checkout", "relative", "sibling", "parent", "far parent", "other root",
    "linked folder", "linked file",
])
def test_no_entry_point_writes_outside_the_private_root(
    tmp_path: Path, private: Path, mined, name, capsys
) -> None:
    outside, source = tmp_path / "Secret outside", tmp_path / "loops"
    outside.mkdir()
    source.mkdir()
    checkout = private.parent.parent
    output = _unsafe_outputs(checkout, outside)[name]
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="output must be"):
        write_pool(output, [mined])
    assert mine_main([str(source), "--id", "x", "--output", str(output)]) == 2
    error = capsys.readouterr().err
    assert "output must be" in error and "Secret" not in error
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("linked", ["data", "data/private"])
def test_a_symlinked_private_root_is_refused(tmp_path: Path, private: Path, mined, linked) -> None:
    outside = tmp_path / "outside"
    (outside / "private").mkdir(parents=True)
    link = private.parent.parent / linked
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="data/private/"):
        write_pool(private / "x.json", [mined])
    assert not list(outside.rglob("*.json"))


def test_private_root_is_the_one_git_ignores(tmp_path: Path, monkeypatch, mined) -> None:
    checkout = tmp_path / "repo"
    (checkout / "docs").mkdir(parents=True)
    git = ["git", "-C", str(checkout)]
    subprocess.run([*git, "init", "-q"], check=True)
    ignore = Path(__file__).parents[1] / ".gitignore"
    (checkout / ".gitignore").write_text(ignore.read_text())
    # From a subfolder too: data/private is taken at the repository root.
    monkeypatch.chdir(checkout / "docs")
    assert private_root() == checkout.resolve() / "data" / "private"
    write_pool(private_root() / "deep" / "x.json", [mined])
    status = subprocess.run(
        [*git, "status", "--porcelain", "-uall"], check=True, capture_output=True, text=True
    )
    assert status.stdout.split() == ["??", ".gitignore"]


def test_cli_writes_to_the_private_root_by_default(private: Path, loops: Path, monkeypatch) -> None:
    folder = private.parent.parent / "docs"
    folder.mkdir()
    monkeypatch.chdir(folder)
    assert mine_main([str(loops / "tops"), "--id", "x"]) == 0
    assert set(read_pool(private / "groove" / "templates.json")) == {"x"}
    assert not list(folder.iterdir())


def test_output_inside_a_source_is_refused_whatever_its_spelling(
    tmp_path: Path, private: Path, capsys
) -> None:
    source = private / "Audio"
    (source / "sub").mkdir(parents=True)
    names = ["Audio", "Audio/sub", "Audio/new/deep"]
    if (private / "audio").exists():  # A case-insensitive volume.
        names += ["audio", "AUDIO/SUB", "audio/new"]
    link = tmp_path / "elsewhere"
    link.symlink_to(source, target_is_directory=True)
    for argument in (source, link):
        for name in names:
            output = private / name / "pool.json"
            assert mine_main([str(argument), "--id", "x", "--output", str(output)]) == 2
            assert "outside the source" in capsys.readouterr().err
    assert [p.name for p in source.rglob("*")] == ["sub"]


@pytest.mark.parametrize("args", [
    ["{0}", "--id", "demo", "{1}", "--bogus"],
    ["{0}", "--id", "demo", "--bpm", "{1}"],
    ["{0}", "--id", "demo", "--min-fit", "{1}"],
    ["{0}", "--id", "demo", "--kind", "{1}"],
    ["{0}", "--id", "demo", "--style", "{1}"],
    ["{0}", "--id", "demo", "--unknown={1}"],
    ["{0}", "--id", "demo", "--style={1}"],
    ["{0}", "{1}"],
    ["--id", "demo"],
])
def test_argument_errors_do_not_repeat_arguments(private: Path, args, capsys) -> None:
    secret = "/Volumes/Secret-Pack/zz_loops"
    with pytest.raises(SystemExit) as stop:
        mine_main([arg.format(secret, secret) for arg in args])
    assert stop.value.code == 2
    printed = capsys.readouterr()
    assert "invalid arguments" in printed.err
    for word in ("Secret", "zz_", "Volumes", "demo"):
        assert word not in printed.err + printed.out


def test_a_file_counts_once_however_it_is_reached(
    tmp_path: Path, private: Path, loops: Path, capsys
) -> None:
    tops = loops / "tops"
    alias = tmp_path / "alias"
    alias.symlink_to(tops, target_is_directory=True)
    os.link(tops / "zz_shaker_172 BPM.wav", tops / "zz_again.wav")
    output = private / "pool.json"
    # Folders on both sides of an option are accepted.
    args = [str(tops)] * 5 + ["--id", "x", "--output", str(output)] + [str(alias), str(loops)]
    assert mine_main([*args, "--kind", "toploop", "--min-fit", "0"]) == 0
    profile = read_pool(output)["x"]
    assert profile.loops == 3  # Two breaks and one shaker. The rest is unreadable or too short.
    assert mine_main([*[str(tops)] * 5, "--id", "y", "--output", str(output)]) == 0
    profile = read_pool(output)["y"]
    assert (profile.loops, profile.texture.loops, profile.shareable) == (1, 1, False)
    printed = capsys.readouterr()
    assert "same file again" in printed.err
    inode = str((tops / "zz_again.wav").stat().st_ino)
    for text in (printed.out, printed.err, output.read_text()):
        assert "zz_" not in text and "Secret" not in text
    assert inode not in printed.out + printed.err
