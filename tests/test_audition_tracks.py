"""Tracks 4-7 in the reference renderer and its kit lookups (#104 F1-F)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.audition import cli as audition_cli
from ghostbreak.audition.chain_preview import chain_hits
from ghostbreak.audition.kit_voices import load_kit_voices
from ghostbreak.audition.loudness import integrated_loudness, level_match
from ghostbreak.audition.pattern_render import (
    AUX_TRACK_ROLES,
    DEFAULT_TRACK_ROLES,
    FULL_TRACK_ROLES,
    render_pattern,
    render_pattern_audio,
    synthetic_kit,
)
from ghostbreak.audition.pattern_session import (
    PatternPair,
    build_pattern_session,
    export_pattern_session_wavs,
)
from ghostbreak.audition.render import (
    AUX_FALLBACK_ROLE,
    AUX_TRACKS,
    CORE_TRACKS,
    ROLE_BY_TRACK,
    SAMPLE_RATE,
    TRACK_COUNT,
    TRACK_ROLES,
    kit_track_entries,
    render,
    step_duration_s,
    velocity_to_gain_approximate,
)
from ghostbreak.kits import Kit, KitEntry
from ghostbreak.kits.manifest import ALL_ROLES, CORE_ROLES, VARIANT_ROLES
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import PatternDocument, Step, Track
from ghostbreak.project.breakbeat import Hit
from ghostbreak.samples.audio import encode_wav
from ghostbreak.samples.features import CACHE_VERSION, CALIBRATION_VERSION
from ghostbreak.samples.synth import VOICES

TEMPO = 120.0


@dataclass(frozen=True)
class _Break:
    hits: tuple[Hit, ...]
    steps: int = 16


def _click(gain: float = 1.0, length: int = 8) -> np.ndarray:
    buf = np.zeros(length, dtype=np.float64)
    buf[0] = gain
    return buf


def _onsets(audio: np.ndarray, threshold: float = 0.05) -> list[int]:
    mono = np.abs(audio).max(axis=1)
    hot = np.flatnonzero(mono > threshold)
    if hot.size == 0:
        return []
    return [int(hot[0])] + [int(b) for a, b in zip(hot, hot[1:]) if b - a > 1]


def _doc(tracks: dict[int, tuple[tuple[int, int], ...]], *, length: int = 16) -> PatternDocument:
    """``{track: ((step, velocity), ...)}`` as a PatternDocument."""

    flat = sorted(
        (step, track, velocity)
        for track, trigs in tracks.items()
        for step, velocity in trigs
    )
    seq_of = {(step, track): seq for seq, (step, track, _v) in enumerate(flat)}
    built = tuple(
        Track(
            track,
            tuple(Step(step, velocity, seq_of[(step, track)]) for step, velocity in trigs),
        )
        for track, trigs in sorted(tracks.items())
    )
    return PatternDocument("jungle", 140, built, length=length)


CORE_ONLY = _doc({0: ((1, 120), (9, 100)), 1: ((5, 127), (13, 110)), 2: ((3, 90), (11, 80))})
WITH_AUX = _doc(
    {
        0: ((1, 120), (9, 100)),
        1: ((5, 127), (13, 110)),
        2: ((3, 90), (11, 80)),
        4: ((2, 110),),
        5: ((4, 120),),
        6: ((6, 127),),
        7: ((8, 127),),
    }
)


class TestRoleByTrack:
    def test_covers_all_eight_tracks(self) -> None:
        assert TRACK_COUNT == 8
        assert TRACK_ROLES == tuple(range(8))
        assert sorted(ROLE_BY_TRACK) == list(range(8))

    def test_core_tracks_keep_the_generator_convention(self) -> None:
        assert [ROLE_BY_TRACK[t] for t in range(4)] == ["kick", "snare", "hat", "perc"]
        assert tuple(ROLE_BY_TRACK[t] for t in CORE_TRACKS) == CORE_ROLES

    def test_aux_tracks_use_distinct_manifest_roles(self) -> None:
        assert AUX_TRACKS == (4, 5, 6, 7)
        aux = [ROLE_BY_TRACK[t] for t in AUX_TRACKS]
        assert aux == ["alt_kick", "alt_snare", "alt_hat", "second_perc"]
        assert set(aux) <= set(VARIANT_ROLES)
        assert len(set(ROLE_BY_TRACK.values())) == 8
        assert set(ROLE_BY_TRACK.values()) <= ALL_ROLES

    def test_aux_fallback_is_the_mirrored_core_role(self) -> None:
        assert AUX_FALLBACK_ROLE == {4: "kick", 5: "snare", 6: "hat", 7: "perc"}
        assert set(AUX_FALLBACK_ROLE.values()) == set(CORE_ROLES)

    def test_synthetic_defaults_cover_all_tracks_with_known_voices(self) -> None:
        assert sorted(FULL_TRACK_ROLES) == list(range(8))
        assert dict(DEFAULT_TRACK_ROLES) == {0: "kick", 1: "snare", 2: "closed_hat", 3: "rim"}
        assert sorted(AUX_TRACK_ROLES) == [4, 5, 6, 7]
        assert set(FULL_TRACK_ROLES.values()) <= set(VOICES)
        assert len(set(FULL_TRACK_ROLES.values())) == 8


class TestRenderTracks:
    @pytest.mark.parametrize("track", range(8))
    def test_each_track_trigs_at_its_step(self, track: int) -> None:
        kit = {t: _click(0.5 + 0.05 * t) for t in range(8)}
        break_ = _Break((Hit(track, 5, 127),))
        audio = render(break_, kit, TEMPO)
        step = step_duration_s(TEMPO) * SAMPLE_RATE
        loop = int(round(16 * step))
        expected = [int(round(4 * step)), loop + int(round(4 * step))]
        assert _onsets(audio) == expected
        assert audio[expected[0], 0] == pytest.approx(
            (0.5 + 0.05 * track) * velocity_to_gain_approximate(127)
        )

    def test_all_eight_tracks_sound_together(self) -> None:
        kit = {t: _click(0.1 * (t + 1)) for t in range(8)}
        hits = tuple(Hit(t, 1, 127) for t in range(8))
        audio = render(_Break(hits), kit, TEMPO)
        assert audio[0, 0] == pytest.approx(sum(0.1 * (t + 1) for t in range(8)))

    def test_aux_and_core_tracks_apply_the_same_velocity_gain(self) -> None:
        kit = {0: _click(), 4: _click(), 7: _click()}
        for velocity in (1, 40, 90, 127):
            peaks = []
            for track in (0, 4, 7):
                audio = render(_Break((Hit(track, 1, velocity),)), kit, TEMPO)
                peaks.append(float(audio[0, 0]))
            assert peaks[0] == peaks[1] == peaks[2]
            assert peaks[0] == pytest.approx(velocity_to_gain_approximate(velocity))

    def test_aux_tracks_have_their_own_micro_timing(self) -> None:
        kit = {5: _click()}
        groove = {(5, 1): 10}
        base = render(_Break((Hit(5, 1, 127),)), kit, TEMPO)
        shifted = render(_Break((Hit(5, 1, 127),)), kit, TEMPO, groove=groove)
        tick = 60.0 / (TEMPO * 96.0) * SAMPLE_RATE
        assert _onsets(base)[0] == 0
        assert _onsets(shifted)[0] == int(round(10 * tick))

    def test_aux_voice_is_monophonic_per_track_and_independent_of_core(self) -> None:
        long = np.ones(20000, dtype=np.float64) * 0.2
        kit = {0: long, 4: long}
        hits = (Hit(4, 1, 127), Hit(4, 2, 127), Hit(0, 1, 127))
        audio = render(_Break(hits), kit, TEMPO)
        step = int(round(step_duration_s(TEMPO) * SAMPLE_RATE))
        # The aux voice restarts at step 2 instead of stacking (after the 2 ms
        # cut fade), and the core voice keeps playing underneath.
        level = 0.4 * velocity_to_gain_approximate(127)
        assert audio[10, 0] == pytest.approx(level)
        assert audio[step + 500, 0] == pytest.approx(level)
        assert audio[19000, 0] == pytest.approx(level)
        assert audio[20500, 0] == pytest.approx(0.2)

    def test_track_outside_zero_to_seven_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="hit track 8"):
            render(_Break((Hit(8, 1, 100),)), {0: _click()}, TEMPO)
        with pytest.raises(ValueError, match="hit track -1"):
            render(_Break((Hit(-1, 1, 100),)), {0: _click()}, TEMPO)

    @pytest.mark.parametrize("key", [8, -1, True, "4", 4.0])
    def test_kit_keys_outside_zero_to_seven_are_rejected(self, key: object) -> None:
        with pytest.raises(ValueError, match="kit tracks must be integers 0 to 7"):
            render(_Break((Hit(0, 1, 100),)), {key: _click()}, TEMPO)  # type: ignore[dict-item]

    def test_numpy_integer_track_keys_are_accepted(self) -> None:
        audio = render(_Break((Hit(6, 1, 127),)), {np.int64(6): _click()}, TEMPO)
        assert _onsets(audio)[0] == 0

    def test_unvoiced_track_stays_silent(self) -> None:
        silent = render(_Break((Hit(6, 1, 127),)), {0: _click()}, TEMPO)
        assert not np.any(silent)


class TestBackwardCompatibility:
    def test_empty_aux_tracks_leave_a_four_track_render_byte_identical(self) -> None:
        rng = np.random.default_rng(3)
        core = {t: rng.standard_normal((300 + 50 * t, 2)) * 0.3 for t in range(4)}
        aux = {t: rng.standard_normal((900, 2)) for t in range(4, 8)}
        hits = tuple(
            Hit(track, step, 60 + 7 * step % 60)
            for track in range(4)
            for step in range(1, 17, track + 1)
        )
        four = render(_Break(hits), core, TEMPO, groove={(0, 1): 5, (2, 3): -7})
        eight = render(
            _Break(hits), {**core, **aux}, TEMPO, groove={(0, 1): 5, (2, 3): -7}
        )
        assert four.tobytes() == eight.tobytes()

    def test_core_only_pattern_renders_the_same_with_the_default_kit_extended(self) -> None:
        four = synthetic_kit({"tracks": {str(t): r for t, r in DEFAULT_TRACK_ROLES.items()}})
        eight = synthetic_kit(None, default_roles=FULL_TRACK_ROLES)
        assert sorted(four) == [0, 1, 2, 3] and sorted(eight) == list(range(8))
        for scale in ("1X", "1/2X", "1/4X"):
            assert (
                render_pattern_audio(CORE_ONLY, four, scale=scale).tobytes()
                == render_pattern_audio(CORE_ONLY, eight, scale=scale).tobytes()
            )

    def test_render_pattern_core_only_matches_an_explicit_four_track_spec(
        self, tmp_path: Path
    ) -> None:
        spec = {"tracks": {str(t): r for t, r in DEFAULT_TRACK_ROLES.items()}}
        default = render_pattern(CORE_ONLY, cache_dir=tmp_path / "a")
        explicit = render_pattern(CORE_ONLY, spec, cache_dir=tmp_path / "b")
        assert default.sha256 == explicit.sha256
        assert default.path.read_bytes() == explicit.path.read_bytes()

    def test_generated_banks_never_use_aux_tracks_and_render_unchanged(
        self, tmp_path: Path
    ) -> None:
        for doc in generate_pattern_bank(5, 3, ["jungle"], groove_intensity=1.0):
            assert all(track.index < 4 for track in doc.tracks)
            spec = {"tracks": {str(t): r for t, r in DEFAULT_TRACK_ROLES.items()}}
            assert (
                render_pattern(doc, cache_dir=tmp_path).sha256
                == render_pattern(doc, spec, cache_dir=tmp_path).sha256
            )

    def test_synthetic_kit_default_and_chain_preview_stay_four_tracks(self) -> None:
        assert sorted(synthetic_kit(None)) == [0, 1, 2, 3]
        assert len(chain_hits()) == 4

    def test_explicit_kit_spec_is_not_widened(self) -> None:
        assert sorted(synthetic_kit({"tracks": {"0": "kick", "5": "shaker"}})) == [0, 5]

    def test_click_kit_cli_voices_are_unchanged(self) -> None:
        assert sorted(audition_cli._click_voices(seed=1, gain=0.2)) == [0, 1, 2]


class TestSyntheticKitRendering:
    def test_default_render_voices_all_eight_tracks(self) -> None:
        kit = synthetic_kit(None, default_roles=FULL_TRACK_ROLES)
        assert sorted(kit) == list(range(8))
        for track, voice in kit.items():
            assert float(np.abs(voice).max()) > 0.2, track

    @pytest.mark.parametrize("track", AUX_TRACKS)
    def test_aux_track_alone_is_audible_in_a_rendered_file(
        self, track: int, tmp_path: Path
    ) -> None:
        document = _doc({track: ((1, 127), (9, 127))})
        result = render_pattern(document, cache_dir=tmp_path)
        assert result.peak > 0.05
        assert result.rms > 0.002

    def test_populating_aux_tracks_changes_and_adds_to_the_render(self, tmp_path: Path) -> None:
        core = render_pattern(CORE_ONLY, cache_dir=tmp_path)
        full = render_pattern(WITH_AUX, cache_dir=tmp_path)
        assert core.sha256 != full.sha256
        assert full.rms > core.rms

    def test_each_aux_track_adds_its_own_voice_at_its_own_step(self) -> None:
        kit = synthetic_kit(None, default_roles=FULL_TRACK_ROLES)
        core = render_pattern_audio(CORE_ONLY, kit)
        full = render_pattern_audio(WITH_AUX, kit)
        step = step_duration_s(WITH_AUX.bpm_hint) * SAMPLE_RATE
        diff = full[: core.shape[0]] - core
        for track, (position, _vel) in {4: (2, 0), 5: (4, 0), 6: (6, 0), 7: (8, 0)}.items():
            onset = int(round((position - 1) * step))
            window = diff[onset : onset + 2000]
            assert float(np.abs(window).max()) > 0.01, track
        before_first_aux = diff[: int(round(1 * step)) - 1]
        assert not np.any(before_first_aux)

    def test_custom_roles_reach_tracks_four_to_seven(self, tmp_path: Path) -> None:
        document = _doc({6: ((1, 127),)})
        kit = {"tracks": {"6": "kick"}, "seed": 4}
        audible = render_pattern(document, kit, cache_dir=tmp_path)
        silent = render_pattern(document, {"tracks": {"0": "kick"}}, cache_dir=tmp_path)
        assert audible.peak > 0.05
        assert silent.peak == 0.0

    def test_aux_voices_follow_family_and_seed(self, tmp_path: Path) -> None:
        document = _doc({4: ((1, 127),), 7: ((5, 127),)})
        shas = {
            render_pattern(document, {"family": family, "seed": seed}, cache_dir=tmp_path).sha256
            for family in ("bright-clean", "dark-lofi")
            for seed in (0, 1)
        }
        assert len(shas) == 4

    def test_aux_render_is_deterministic(self, tmp_path: Path) -> None:
        first = render_pattern(WITH_AUX, cache_dir=tmp_path / "a")
        second = render_pattern(WITH_AUX, cache_dir=tmp_path / "b")
        assert first.sha256 == second.sha256
        assert first.path.read_bytes() == second.path.read_bytes()

    def test_aux_voices_are_level_matched_with_core_voices(self) -> None:
        kit = synthetic_kit({"family": "bright-clean"}, default_roles=FULL_TRACK_ROLES)
        peaks = {t: float(np.abs(v).max()) for t, v in kit.items()}
        # Every full-level voice peaks near full scale; ghost_snare is the one
        # deliberately soft voice.
        for track in (0, 1, 2, 3, 4, 5, 6):
            assert peaks[track] > 0.75, track
        assert 0.2 < peaks[7] < 0.5

    def test_a_b_level_match_holds_with_aux_tracks_populated(self) -> None:
        kit = synthetic_kit(None, default_roles=FULL_TRACK_ROLES)
        quiet = render_pattern_audio(CORE_ONLY, kit)
        busy = render_pattern_audio(WITH_AUX, kit)
        matched = level_match(quiet, busy, SAMPLE_RATE)
        assert integrated_loudness(matched.a, SAMPLE_RATE) == pytest.approx(
            integrated_loudness(matched.b, SAMPLE_RATE), abs=0.1
        )

    def test_pattern_session_export_voices_aux_tracks(self, tmp_path: Path) -> None:
        pair = PatternPair(CORE_ONLY, WITH_AUX, 140.0)
        session = build_pattern_session([pair], 1, root=tmp_path / "s")
        wavs = export_pattern_session_wavs(session)
        assert len(wavs) == len(session.trials)
        first = session.trials[0]
        by_label = {
            label: (tmp_path / "s" / session.session_id / "wav" / f"pair_{first.index:02d}_{label}.wav")
            for label in ("1", "2")
        }
        assert all(path.is_file() for path in by_label.values())
        assert by_label["1"].read_bytes() != by_label["2"].read_bytes()


def _write_sample(pool: Path, name: str, frequency: float, *, rate: int = SAMPLE_RATE) -> str:
    frames = np.arange(int(rate * 0.1))
    wave = (np.sin(2 * np.pi * frequency * frames / rate) * 0.5 * 32767).astype("<i2")
    path = pool / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_wav(wave[:, None], rate, 16))
    return name


def _entry(pool: Path, role: str, frequency: float, **kwargs: object) -> KitEntry:
    name = _write_sample(pool, f"{role}.wav", frequency, **kwargs)  # type: ignore[arg-type]
    return KitEntry(hashlib.sha256(role.encode()).hexdigest(), name)


def _kit(pool: Path, *, variants: tuple[str, ...] = (), core: tuple[str, ...] = CORE_ROLES) -> Kit:
    return Kit(
        style="jungle",
        seed=1,
        core={role: _entry(pool, role, 200.0 + 100 * i) for i, role in enumerate(core)},
        variants={
            role: _entry(pool, role, 900.0 + 100 * i) for i, role in enumerate(variants)
        },
        config_hash="cfg",
        index_hash="idx",
        cache_version=CACHE_VERSION,
        calibration_version=CALIBRATION_VERSION,
    )


class TestFileBackedKits:
    def test_kit_track_entries_prefers_variants_then_mirrors_core(self, tmp_path: Path) -> None:
        kit = _kit(tmp_path, variants=("alt_snare", "second_perc"))
        entries = kit_track_entries(kit)
        assert sorted(entries) == list(range(8))
        assert entries[0] is kit.core["kick"]
        assert entries[3] is kit.core["perc"]
        assert entries[5] is kit.variants["alt_snare"]
        assert entries[7] is kit.variants["second_perc"]
        assert entries[4] is kit.core["kick"]
        assert entries[6] is kit.core["hat"]

    def test_kit_track_entries_skips_tracks_the_kit_cannot_voice(self, tmp_path: Path) -> None:
        kit = _kit(tmp_path, core=("kick", "snare", "hat"), variants=("alt_hat",))
        entries = kit_track_entries(kit)
        assert sorted(entries) == [0, 1, 2, 4, 5, 6]
        assert entries[6] is kit.variants["alt_hat"]

    def test_load_kit_voices_reads_all_eight_tracks(self, tmp_path: Path) -> None:
        kit = _kit(tmp_path, variants=("alt_kick", "alt_snare", "alt_hat", "second_perc"))
        voices = load_kit_voices(kit, tmp_path)
        assert sorted(voices) == list(range(8))
        assert not np.array_equal(voices[0], voices[4])
        for voice in voices.values():
            assert float(np.abs(voice).max()) > 0.4

    def test_aux_tracks_mirror_core_samples_without_variants(self, tmp_path: Path) -> None:
        voices = load_kit_voices(_kit(tmp_path), tmp_path)
        for aux in AUX_TRACKS:
            assert np.array_equal(voices[aux], voices[aux - 4])
        assert voices[4] is voices[0]

    def test_track_selection(self, tmp_path: Path) -> None:
        kit = _kit(tmp_path)
        assert sorted(load_kit_voices(kit, tmp_path, CORE_TRACKS)) == [0, 1, 2, 3]
        assert sorted(load_kit_voices(kit, tmp_path, (6, 2, 6))) == [2, 6]
        assert load_kit_voices(kit, tmp_path, ()) == {}

    @pytest.mark.parametrize("track", [-1, 8])
    def test_load_rejects_unknown_tracks(self, tmp_path: Path, track: int) -> None:
        with pytest.raises(ValueError, match="track must be 0 to 7"):
            load_kit_voices(_kit(tmp_path), tmp_path, (track,))

    def test_a_kit_without_perc_leaves_tracks_three_and_seven_silent(
        self, tmp_path: Path
    ) -> None:
        kit = _kit(tmp_path, core=("kick", "snare", "hat"))
        assert sorted(load_kit_voices(kit, tmp_path)) == [0, 1, 2, 4, 5, 6]

    def test_other_sample_rates_are_resampled_to_44100(self, tmp_path: Path) -> None:
        kit = _kit(tmp_path)
        _write_sample(tmp_path, "kick.wav", 220.0, rate=48000)
        voices = load_kit_voices(kit, tmp_path)
        assert voices[0].shape[0] == pytest.approx(0.1 * SAMPLE_RATE, abs=4)
        assert voices[4] is voices[0]

    def test_pool_file_missing_is_an_error(self, tmp_path: Path) -> None:
        kit = _kit(tmp_path)
        (tmp_path / "kick.wav").unlink()
        with pytest.raises(FileNotFoundError):
            load_kit_voices(kit, tmp_path)

    def test_file_backed_aux_tracks_render_audibly(self, tmp_path: Path) -> None:
        kit = _kit(tmp_path, variants=("alt_kick", "alt_snare", "alt_hat", "second_perc"))
        voices = load_kit_voices(kit, tmp_path)
        core = render_pattern_audio(CORE_ONLY, voices)
        full = render_pattern_audio(WITH_AUX, voices)
        assert float(np.sqrt(np.mean(full**2))) > float(np.sqrt(np.mean(core**2)))
        step = step_duration_s(WITH_AUX.bpm_hint) * SAMPLE_RATE
        for position in (2, 4, 6, 8):
            onset = int(round((position - 1) * step))
            diff = full[onset : onset + 4000] - core[onset : onset + 4000]
            assert float(np.abs(diff).max()) > 0.1, position

    def test_file_backed_aux_matches_the_core_track_it_mirrors(self, tmp_path: Path) -> None:
        voices = load_kit_voices(_kit(tmp_path), tmp_path)
        on_core = render_pattern_audio(_doc({1: ((3, 100),)}), voices)
        on_aux = render_pattern_audio(_doc({5: ((3, 100),)}), voices)
        assert on_core.tobytes() == on_aux.tobytes()

    def test_file_backed_kit_without_aux_hits_is_unchanged_by_loading_aux(
        self, tmp_path: Path
    ) -> None:
        kit = _kit(tmp_path, variants=("alt_kick", "second_perc"))
        core_only = load_kit_voices(kit, tmp_path, CORE_TRACKS)
        everything = load_kit_voices(kit, tmp_path)
        assert (
            render_pattern_audio(CORE_ONLY, core_only).tobytes()
            == render_pattern_audio(CORE_ONLY, everything).tobytes()
        )

    def test_file_backed_a_b_level_match_with_aux_tracks(self, tmp_path: Path) -> None:
        voices = load_kit_voices(
            _kit(tmp_path, variants=("alt_kick", "alt_snare", "alt_hat", "second_perc")),
            tmp_path,
        )
        a = render_pattern_audio(CORE_ONLY, voices)
        b = render_pattern_audio(WITH_AUX, voices)
        matched = level_match(a, b, SAMPLE_RATE)
        assert integrated_loudness(matched.a, SAMPLE_RATE) == pytest.approx(
            integrated_loudness(matched.b, SAMPLE_RATE), abs=0.1
        )

    def test_cli_kit_loader_stays_on_core_tracks(
        self, tmp_path: Path
    ) -> None:
        kit = _kit(tmp_path, variants=("alt_kick",))
        (tmp_path / "alt_kick.wav").unlink()
        assert sorted(audition_cli._load_kit_voices(kit, tmp_path)) == [0, 1, 2, 3]
