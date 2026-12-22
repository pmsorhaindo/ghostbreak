"""FILL audition and stored-kit voices in the pattern renderer (#149, #150)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from audio_factory import sine, write_pcm_wav
from ghostbreak.audition.pattern_render import (
    FULL_TRACK_ROLES,
    render_pattern,
    render_pattern_audio,
    synthetic_kit,
)
from ghostbreak.generator import generate_bank
from ghostbreak.generator.variations import generate_family
from ghostbreak.kits.stored import (
    StoredKitError,
    StoredKitNotFound,
    find_stored_kit,
    load_stored_kit,
)
from ghostbreak.model.pattern_doc import PatternDocument, Step, Track


def _doc(*steps: Step, length: int = 64) -> PatternDocument:
    return PatternDocument("house", 120, (Track(0, steps),), length=length)


class TestFillRender:
    KIT = {0: np.ones(200)}

    def _onsets(self, doc: PatternDocument, **options) -> list[int]:
        """Steps that sound in the first loop. At 120 BPM a step is 0.125 s."""

        audio = render_pattern_audio(doc, self.KIT, **options)[:, 0]
        return [
            step
            for step in range(1, doc.length + 1)
            if audio[int(round((step - 1) * 5512.5)) + 10] != 0
        ]

    def test_fill_swaps_trigs(self) -> None:
        doc = _doc(
            Step(1, 127, 0),
            Step(5, 127, 1, trig_condition="FILL"),
            Step(9, 127, 2, trig_condition="!FILL"),
            Step(50, 127, 3, trig_condition="FILL"),
            Step(60, 127, 4, trig_condition="!FILL"),
        )
        assert self._onsets(doc) == [1, 9, 60]
        assert self._onsets(doc, fill_active=True) == [1, 5, 50]
        assert self._onsets(doc, fill_last_bar=True) == [1, 9, 50]
        assert self._onsets(doc, fill_active=True, fill_last_bar=True) == [1, 5, 50]

    def test_last_bar_follows_the_scale_and_length(self) -> None:
        steps = tuple(
            Step(step, 127, i, trig_condition="FILL") for i, step in enumerate((48, 49, 56, 57, 60, 61))
        )
        doc = _doc(*steps)

        def first(document: PatternDocument, scale: str) -> int:
            audio = render_pattern_audio(document, self.KIT, scale=scale, fill_last_bar=True)[:, 0]
            width = {"1X": 5512.5, "1/2X": 11025, "1/4X": 22050}[scale]
            return int(round(np.flatnonzero(audio)[0] / width)) + 1

        assert [first(doc, scale) for scale in ("1X", "1/2X", "1/4X")] == [49, 57, 61]
        short = _doc(Step(16, 127, 0, trig_condition="FILL"), Step(17, 127, 1, trig_condition="FILL"), length=20)
        assert first(short, "1X") == 17

    def test_other_conditions_always_play(self) -> None:
        doc = _doc(Step(1, 127, 0, trig_condition="50%"), Step(5, 127, 1, trig_condition="1:2"))
        assert self._onsets(doc) == self._onsets(doc, fill_active=True) == [1, 5]

    def test_unconditional_documents_ignore_fill(self, tmp_path: Path) -> None:
        doc = PatternDocument.from_break(generate_bank(1, count=1)[0])
        renders = {
            render_pattern(doc, cache_dir=tmp_path, fill_active=fill).sha256 for fill in (False, True)
        }
        assert len(renders) == 1

    def test_generated_family_sounds_different_in_fill_mode(self, tmp_path: Path) -> None:
        for doc in generate_family("dnb", seed=2).patterns:
            normal, last, full = (
                render_pattern(doc, cache_dir=tmp_path, **options)
                for options in ({}, {"fill_last_bar": True}, {"fill_active": True})
            )
            assert normal.sha256 != full.sha256
            assert last.sha256 == full.sha256  # the fills live in bar 4
            assert full.to_dict()["fill_active"] is True and full.kit_id is None

    @pytest.mark.parametrize("options", [{"fill_active": 1}, {"fill_last_bar": "yes"}])
    def test_flags_must_be_booleans(self, options: dict) -> None:
        with pytest.raises(TypeError):
            render_pattern_audio(_doc(Step(1, 1, 0)), self.KIT, **options)


def _wav(path: Path, frequency: float, rate: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_pcm_wav(path, (sine(rate, frequency, 0.05, 0.5) * 32767).astype(np.int16), rate)


def _stored_kit(app_data: Path, kit_id: str = "k1", roles: tuple[str, ...] = ("kick", "snare", "hat", "perc")) -> Path:
    folder = app_data / "kits" / kit_id
    for index, role in enumerate(roles):
        _wav(folder / "samples" / f"{role}.wav", 100.0 * (index + 1))
    (folder / "kit.json").write_text(
        json.dumps({"name": "Kit One", "samples": {role: {"path": f"samples/{role}.wav"} for role in roles}})
    )
    return folder


class TestStoredKitRender:
    def test_real_samples_replace_the_synth(self, tmp_path: Path) -> None:
        folder = _stored_kit(tmp_path)
        doc = generate_family("house", seed=1).patterns[1]
        real = render_pattern(doc, cache_dir=tmp_path / "c", kit_dir=folder)
        synth = render_pattern(doc, cache_dir=tmp_path / "c")
        assert real.kit_id == "k1" and real.sha256 != synth.sha256
        assert real.peak > 0
        expected = render_pattern_audio(doc, load_stored_kit(folder).voices())
        assert real.frames == expected.shape[0]
        filled = render_pattern(doc, cache_dir=tmp_path / "c", kit_dir=folder, fill_active=True)
        assert filled.sha256 != real.sha256
        with pytest.raises(ValueError, match="either kit or kit_dir"):
            render_pattern(doc, {"seed": 1}, cache_dir=tmp_path / "c", kit_dir=folder)

    def test_synthetic_fallback_is_unchanged(self, tmp_path: Path) -> None:
        doc = PatternDocument.from_break(generate_bank(3, count=1)[0])
        audio = render_pattern_audio(doc, synthetic_kit(default_roles=FULL_TRACK_ROLES))
        assert render_pattern(doc, cache_dir=tmp_path).frames == audio.shape[0]

    def test_aux_tracks_fall_back_and_missing_perc_is_silent(self, tmp_path: Path) -> None:
        kit = load_stored_kit(_stored_kit(tmp_path, roles=("kick", "snare", "hat", "alt_snare")))
        tracks = {track: path.stem for track, path in kit.track_files().items()}
        assert tracks == {0: "kick", 1: "snare", 2: "hat", 4: "kick", 5: "alt_snare", 6: "hat"}

    def test_other_rates_are_resampled(self, tmp_path: Path) -> None:
        folder = _stored_kit(tmp_path)
        _wav(folder / "samples" / "kick.wav", 100, rate=48000)
        assert load_stored_kit(folder).voices()[0].shape[0] == 2205

    def test_a_folder_without_a_manifest_is_read_by_name(self, tmp_path: Path) -> None:
        folder = _stored_kit(tmp_path)
        expected = load_stored_kit(folder).files
        (folder / "kit.json").unlink()
        assert load_stored_kit(folder).files == expected

    def test_unsafe_or_broken_kits_are_refused(self, tmp_path: Path) -> None:
        folder = _stored_kit(tmp_path)
        _wav(tmp_path / "outside.wav", 50)
        good = {role: {"path": f"samples/{role}.wav"} for role in ("kick", "snare", "hat")}
        for roles in (
            {**good, "kick": {"path": "../../outside.wav"}},
            {**good, "kick": {"path": str(tmp_path / "outside.wav")}},
            {**good, "kick": {"path": "samples/gone.wav"}},
            {"kick": {"path": "samples/kick.wav"}},
        ):
            (folder / "kit.json").write_text(json.dumps({"samples": roles}))
            with pytest.raises(StoredKitError) as caught:
                load_stored_kit(folder)
            assert str(tmp_path) not in str(caught.value)
        (folder / "samples" / "link.wav").symlink_to(tmp_path / "outside.wav")
        (folder / "kit.json").write_text(json.dumps({"samples": {**good, "kick": {"path": "samples/link.wav"}}}))
        with pytest.raises(StoredKitError, match="outside"):
            load_stored_kit(folder)
        for kit_id in ("..", "a/b", "", 3):
            with pytest.raises(StoredKitError):
                find_stored_kit(tmp_path, kit_id)
        with pytest.raises(StoredKitNotFound):
            find_stored_kit(tmp_path, "nope")
        (tmp_path / "kits" / "alias").symlink_to(folder, target_is_directory=True)
        with pytest.raises(StoredKitNotFound):
            find_stored_kit(tmp_path, "alias")
