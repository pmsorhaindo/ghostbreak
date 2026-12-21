"""F5-G: recipe naming, ProcessingRecord provenance, KitFlags.recipe, planner slots (#105).

The regression tests pin what must not move: pool file names and bytes of the
flag importer, the shape of a plain ``ProcessingRecord``, the manifest bytes
(and so ``kit_id``) of a kit without recipes, and the plan ids of default
layouts. The digests below were taken on ``main`` before this change.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from audio_factory import write_pcm_wav
from ghostbreak.kits.manifest import Kit, KitEntry, KitFlags, kit_id, load_kit, save_kit
from ghostbreak.project import kitbanks
from ghostbreak.project.kitbanks import KitBankPlan, check_pre_import_budgets
from ghostbreak.project.kitlayout import (
    HitSpec,
    KitBudget,
    KitSpec,
    LayoutError,
    LayoutPlan,
    SlotBudgetReport,
    compare_layouts,
    format_report,
    kit_spec_from_manifest,
    plan_layout,
)
from ghostbreak.samples import Recipe, RecipeError
from ghostbreak.samples.pool import import_samples
from ghostbreak.samples.process import (
    DspProcessingRecord,
    ProcessingRecord,
    display_key,
)
from ghostbreak.samples.recipe import (
    DEFAULT_NAME,
    FoldMonoOp,
    GainPeakOp,
    GateTailOp,
    HighpassOp,
    LeadingSilenceOp,
    LowpassOp,
    PadLeadingOp,
    PitchResampleOp,
    ShortNamesOp,
    TransientShapeOp,
    TrimTailOp,
)
from ghostbreak.rpc import RpcServer
from ghostbreak.rpc.errors import INVALID_PARAMS
from recipe_regression_cases import FLAG_SETS, build_sources
from test_rpc import _call, _error, _request

RATE = 44100
ONE = "one-slot-per-hit"
CHAIN = "chain"

PLAIN_RECORD_KEYS = {field.name for field in dataclasses.fields(ProcessingRecord)}


def _wav(path: Path, frames: int = 4410, channels: int = 1) -> Path:
    t = np.arange(frames) / RATE
    tone = (8000 * np.sin(2 * np.pi * 220.0 * t) * np.exp(-t * 6.0)).astype(np.int16)
    data = np.repeat(tone[:, None], channels, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_pcm_wav(path, data, RATE)
    return path


def _pool(tmp_path: Path, name: str = "set") -> Path:
    return tmp_path / name / "AUDIO"


HPF_GAIN = Recipe((HighpassOp(120.0), GainPeakOp(-6.0)))
PITCH_UP = Recipe((PitchResampleOp(12.0),))
PITCH_DOWN = Recipe((PitchResampleOp(-12.0),))
PITCH_DOWN_2OCT = Recipe((PitchResampleOp(-24.0),))
PAD_10MS = Recipe((PadLeadingOp(ms=10.0),))
TRIM = Recipe.from_flags(trim_tail=True)


# --- naming -------------------------------------------------------------------


class TestNaming:
    def test_empty_recipe_is_default(self) -> None:
        empty = Recipe()
        assert empty.name == DEFAULT_NAME == "default"
        assert empty.slug == "default"
        assert empty.pool_tag is None
        assert not empty.uses_dsp
        canonical = '{"ops":[],"schema":"ghostbreak.recipe","version":1}'
        assert empty.to_json() == canonical
        assert empty.fingerprint == hashlib.sha256(canonical.encode()).hexdigest()

    def test_flag_recipes_match_flag_defaults(self) -> None:
        assert Recipe.from_flags() == Recipe()
        assert Recipe.from_flags().fingerprint == Recipe().fingerprint
        assert Recipe.from_flags(trim_tail=False, fold_mono=False).name == "default"

    def test_name_is_readable_and_canonical(self) -> None:
        assert HPF_GAIN.name == "hpf(cutoff_hz=120,order=2)+gain_peak(target_db=-6)"
        assert TRIM.name == "trim_tail"
        assert Recipe.from_flags(
            report_leading_silence=True, trim_leading=True, fold_mono=True
        ).name == "leading_silence(trim=true)+fold_mono"
        assert PadLeadingOp(frames=441).frames == 441
        assert Recipe((PadLeadingOp(frames=441),)).name == "pad_leading(frames=441)"
        assert Recipe((PadLeadingOp(ms=2.5),)).name == "pad_leading(ms=2.5)"

    def test_equal_recipes_share_name_fingerprint_and_slug(self) -> None:
        ints = Recipe((HighpassOp(120), GainPeakOp(-6)))
        floats = Recipe((HighpassOp(120.0), GainPeakOp(-6.0)))
        parsed = Recipe.from_json(floats.to_json())
        loaded = Recipe.from_dict(json.loads(floats.to_json()))
        for other in (ints, parsed, loaded):
            assert other == floats
            assert other.name == floats.name
            assert other.fingerprint == floats.fingerprint
            assert other.slug == floats.slug

    def test_negative_zero_is_zero(self) -> None:
        assert Recipe((PitchResampleOp(-0.0),)) == Recipe((PitchResampleOp(0.0),))
        assert Recipe((PitchResampleOp(-0.0),)).name == "pitch_resample(semitones=0)"
        assert (
            Recipe((PitchResampleOp(-0.0),)).fingerprint
            == Recipe((PitchResampleOp(0.0),)).fingerprint
        )

    def test_fingerprint_is_sha256_of_canonical_json(self) -> None:
        assert HPF_GAIN.fingerprint == hashlib.sha256(HPF_GAIN.to_json().encode()).hexdigest()
        assert re.fullmatch(r"[0-9a-f]{64}", HPF_GAIN.fingerprint)
        assert HPF_GAIN.short_fingerprint == HPF_GAIN.fingerprint[:8]

    def test_distinct_recipes_never_share_a_name_fingerprint_or_slug(self) -> None:
        recipes = [
            Recipe(),
            TRIM,
            Recipe.from_flags(fold_mono=True),
            Recipe.from_flags(report_leading_silence=True),
            Recipe.from_flags(report_leading_silence=True, trim_leading=True),
            Recipe.from_flags(short_names=True),
            Recipe.from_flags(trim_tail=True, short_names=True),
            Recipe((HighpassOp(120.0),)),
            Recipe((HighpassOp(120.5),)),
            Recipe((HighpassOp(120.0, order=3),)),
            Recipe((LowpassOp(8000.0),)),
            Recipe((HighpassOp(120.0), LowpassOp(8000.0))),
            Recipe((HighpassOp(120.0), LowpassOp(8001.0))),
            PITCH_UP,
            PITCH_DOWN,
            Recipe((PitchResampleOp(12.5),)),
            Recipe((PitchResampleOp(0.0),)),
            Recipe((TransientShapeOp(attack_db=3.0),)),
            Recipe((TransientShapeOp(sustain_db=3.0),)),
            Recipe((TransientShapeOp(attack_db=3.0, slow_ms=60.0),)),
            Recipe((GateTailOp(),)),
            Recipe((GateTailOp(threshold_db=-50.0),)),
            Recipe((GainPeakOp(-6.0),)),
            Recipe((GainPeakOp(-6.1),)),
            HPF_GAIN,
            Recipe((PadLeadingOp(frames=441),)),
            Recipe((PadLeadingOp(frames=442),)),
            PAD_10MS,
            Recipe((PadLeadingOp(ms=10.5),)),
            Recipe((TrimTailOp(), PitchResampleOp(12.0))),
            Recipe((FoldMonoOp(), PitchResampleOp(12.0), PadLeadingOp(frames=1))),
            Recipe((LeadingSilenceOp(trim=True), PitchResampleOp(12.0))),
        ]
        names = [recipe.name for recipe in recipes]
        fingerprints = [recipe.fingerprint for recipe in recipes]
        slugs = [recipe.slug for recipe in recipes]
        assert len(set(names)) == len(set(fingerprints)) == len(set(slugs)) == len(recipes)

    def test_slug_is_file_safe_and_bounded(self) -> None:
        long = Recipe(
            (
                TrimTailOp(),
                FoldMonoOp(),
                PitchResampleOp(2.0),
                HighpassOp(60.0),
                LowpassOp(9000.0),
                GainPeakOp(-1.0),
                PadLeadingOp(frames=4),
            )
        )
        assert long.slug == f"trim_tail-fold_mono-pitch_resample-plus4-{long.short_fingerprint}"
        for recipe in (HPF_GAIN, PITCH_UP, PAD_10MS, long, TRIM):
            assert re.fullmatch(r"[a-z0-9_-]+", recipe.slug)
            assert len(recipe.slug) <= 60
            assert recipe.slug.endswith(recipe.short_fingerprint)

    def test_pool_tag_only_for_dsp_recipes(self) -> None:
        assert HPF_GAIN.pool_tag == HPF_GAIN.slug
        assert HPF_GAIN.uses_dsp
        for flag_recipe in (
            Recipe(),
            TRIM,
            Recipe.from_flags(
                trim_tail=True,
                fold_mono=True,
                report_leading_silence=True,
                trim_leading=True,
                short_names=True,
            ),
        ):
            assert flag_recipe.pool_tag is None
            assert not flag_recipe.uses_dsp

    def test_with_short_names_is_idempotent_and_last(self) -> None:
        once = HPF_GAIN.with_short_names()
        assert once.short_names
        assert once.ops[-1] == ShortNamesOp()
        assert once.with_short_names() is once
        assert once.fingerprint != HPF_GAIN.fingerprint


# --- output shape -------------------------------------------------------------


class TestOutputShape:
    def test_default_and_length_preserving_ops_are_exact(self) -> None:
        for recipe in (Recipe(), HPF_GAIN, Recipe((GateTailOp(),))):
            shape = recipe.output_shape(1000, 2)
            assert (shape.frames, shape.channels, shape.exact) == (1000, 2, True)

    def test_pitch_changes_length_like_the_dsp_op(self) -> None:
        from ghostbreak.samples import dsp

        for semitones in (12.0, -12.0, 7.0, -3.5, 24.0, -24.0, 0.0):
            audio = np.zeros((1001, 1))
            audio[0, 0] = 1.0
            expected = dsp.pitch_resample(audio, semitones).frames_out
            shape = Recipe((PitchResampleOp(semitones),)).output_shape(1001, 1)
            assert shape.frames == expected
            assert shape.exact

    def test_pad_adds_frames_after_pitch(self) -> None:
        recipe = Recipe((PitchResampleOp(12.0), PadLeadingOp(frames=100)))
        assert recipe.output_shape(1000, 1).frames == 600
        assert PAD_10MS.output_shape(1000, 1).frames == 1000 + 441

    @pytest.mark.parametrize(
        ("recipe", "channels", "exact"),
        [
            (TRIM, 1, False),
            (Recipe.from_flags(report_leading_silence=True, trim_leading=True), 1, False),
            (Recipe.from_flags(report_leading_silence=True), 1, True),
            (Recipe.from_flags(fold_mono=True), 2, False),
            (Recipe.from_flags(fold_mono=True), 1, True),
            (Recipe.from_flags(short_names=True), 2, True),
        ],
    )
    def test_trims_and_folds_make_it_a_bound(
        self, recipe: Recipe, channels: int, exact: bool
    ) -> None:
        shape = recipe.output_shape(5000, channels)
        assert (shape.frames, shape.channels, shape.exact) == (5000, channels, exact)

    def test_fold_mono_bounds_channels_never_frames(self) -> None:
        fold = Recipe.from_flags(fold_mono=True)
        stereo = fold.output_shape(1000, 2)
        assert (stereo.frames, stereo.frames_exact, stereo.channels_exact) == (1000, True, False)
        assert not stereo.exact
        mono = fold.output_shape(1000, 1)
        assert (mono.frames_exact, mono.channels_exact, mono.exact) == (True, True, True)
        trimmed = Recipe((TrimTailOp(), FoldMonoOp())).output_shape(1000, 2)
        assert (trimmed.frames_exact, trimmed.channels_exact) == (False, False)
        piped = Recipe((FoldMonoOp(), PitchResampleOp(12.0), PadLeadingOp(frames=10)))
        shape = piped.output_shape(1000, 2)
        assert shape.frames == 510 and shape.frames_exact and not shape.channels_exact

    def test_bound_holds_for_a_real_import(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "hit.wav", frames=22050, channels=2)
        recipe = Recipe((TrimTailOp(), PitchResampleOp(-5.0), PadLeadingOp(frames=50)))
        result = import_samples([source], _pool(tmp_path), recipe=recipe)
        shape = recipe.output_shape(22050, 2)
        assert not shape.exact
        assert result.samples[0].frames <= shape.frames

    def test_exact_shape_matches_a_real_import(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "hit.wav", frames=22050, channels=2)
        recipe = Recipe((PitchResampleOp(7.0), HighpassOp(100.0), PadLeadingOp(frames=33)))
        result = import_samples([source], _pool(tmp_path), recipe=recipe)
        assert recipe.output_shape(22050, 2).exact
        assert result.samples[0].frames == recipe.output_shape(22050, 2).frames

    @pytest.mark.parametrize("frames", [0, -1, 1.5, True, None])
    def test_bad_frames_rejected(self, frames: object) -> None:
        with pytest.raises(RecipeError, match="frames"):
            Recipe().output_shape(frames, 1)  # type: ignore[arg-type]

    @pytest.mark.parametrize("channels", [0, 3, 2.0, True])
    def test_bad_channels_rejected(self, channels: object) -> None:
        with pytest.raises(RecipeError, match="channels"):
            Recipe().output_shape(10, channels)  # type: ignore[arg-type]


# --- pool file names ----------------------------------------------------------


class TestPoolNames:
    def _names(self, pool: Path) -> list[str]:
        return sorted(path.name for path in pool.iterdir())

    def test_default_and_flag_imports_keep_existing_names(self, tmp_path: Path) -> None:
        sources = build_sources(tmp_path / "src")
        for flag_name, flags in FLAG_SETS.items():
            pool = _pool(tmp_path, flag_name.replace("/", "_"))
            by_flags = import_samples(sources, pool, dither_seed=0, **flags)
            for sample, source in zip(by_flags.samples, sources, strict=True):
                if not flags.get("short_names"):
                    assert sample.pool_path.stem == source.stem
            via_recipe = import_samples(
                sources,
                _pool(tmp_path, "r_" + flag_name.replace("/", "_")),
                recipe=Recipe.from_flags(**flags),
                dither_seed=0,
            )
            assert [s.pool_path.name for s in via_recipe.samples] == [
                s.pool_path.name for s in by_flags.samples
            ]
            assert [s.pool_path.read_bytes() for s in via_recipe.samples] == [
                s.pool_path.read_bytes() for s in by_flags.samples
            ]

    def test_empty_recipe_and_no_recipe_are_byte_identical(self, tmp_path: Path) -> None:
        sources = build_sources(tmp_path / "src")
        plain = import_samples(sources, _pool(tmp_path, "plain"), dither_seed=3)
        empty = import_samples(
            sources, _pool(tmp_path, "empty"), recipe=Recipe(), dither_seed=3
        )
        assert [s.pool_path.name for s in plain.samples] == [s.pool_path.name for s in empty.samples]
        for left, right in zip(plain.samples, empty.samples, strict=True):
            assert left.pool_path.read_bytes() == right.pool_path.read_bytes()
            assert left.processing == right.processing
            assert type(left.processing) is ProcessingRecord

    def test_dsp_recipe_tags_the_file_name(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        result = import_samples([source], _pool(tmp_path), recipe=HPF_GAIN)
        assert result.samples[0].pool_path.name == f"kick-{HPF_GAIN.slug}.wav"
        assert result.samples[0].project_path == f"../AUDIO/kick-{HPF_GAIN.slug}.wav"

    def test_aiff_container_keeps_its_extension(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        result = import_samples([source], _pool(tmp_path), recipe=PITCH_UP, container="aiff")
        assert result.samples[0].pool_path.name == f"kick-{PITCH_UP.slug}.aiff"

    def test_two_recipes_over_one_source_never_collide(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        pool = _pool(tmp_path)
        recipes = [HPF_GAIN, PITCH_UP, PITCH_DOWN, PAD_10MS]
        for recipe in recipes:
            import_samples([source], pool, recipe=recipe)
        import_samples([source], pool)
        names = self._names(pool)
        assert len(names) == len(set(names)) == 5
        assert "kick.wav" in names
        assert {f"kick-{recipe.slug}.wav" for recipe in recipes} <= set(names)
        assert not any(re.search(r"-\d+\.wav$", name) for name in names)

    def test_names_do_not_depend_on_import_order(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        forward, backward = _pool(tmp_path, "fwd"), _pool(tmp_path, "bwd")
        for recipe in (HPF_GAIN, PITCH_UP):
            import_samples([source], forward, recipe=recipe)
        for recipe in (PITCH_UP, HPF_GAIN):
            import_samples([source], backward, recipe=recipe)
        assert self._names(forward) == self._names(backward)

    def test_names_are_stable_across_runs_and_json_round_trip(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        first = import_samples([source], _pool(tmp_path, "a"), recipe=HPF_GAIN)
        second = import_samples(
            [source], _pool(tmp_path, "b"), recipe=Recipe.from_json(HPF_GAIN.to_json())
        )
        assert first.samples[0].pool_path.name == second.samples[0].pool_path.name

    def test_same_recipe_twice_lands_on_the_same_file(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        pool = _pool(tmp_path)
        first = import_samples([source], pool, recipe=PITCH_UP, dither_seed=0)
        name = first.samples[0].pool_path.name
        data = first.samples[0].pool_path.read_bytes()
        second = import_samples([source], pool, recipe=PITCH_UP, dither_seed=0)
        assert second.samples[0].pool_path.name == name == f"kick-{PITCH_UP.slug}.wav"
        assert self._names(pool) == [name]
        assert second.samples[0].pool_path.read_bytes() == data

    def test_same_recipe_twice_in_one_batch_numbers_the_repeat(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        pool = _pool(tmp_path)
        import_samples([source, source], pool, recipe=PITCH_UP)
        assert self._names(pool) == sorted(
            [f"kick-{PITCH_UP.slug}.wav", f"kick-{PITCH_UP.slug}-2.wav"]
        )

    def test_short_names_keep_their_stems_and_unique_display_keys(self, tmp_path: Path) -> None:
        sources = [
            _wav(tmp_path / "src" / "alpha_kick_one.wav"),
            _wav(tmp_path / "src" / "alpha_kick_two.wav"),
            _wav(tmp_path / "src" / "alpha_snare_one.wav"),
        ]
        recipe = Recipe((HighpassOp(120.0), ShortNamesOp()))
        result = import_samples(sources, _pool(tmp_path), recipe=recipe)
        stems = [sample.pool_path.stem for sample in result.samples]
        assert all(HPF_GAIN.short_fingerprint not in stem for stem in stems)
        assert all(recipe.short_fingerprint not in stem for stem in stems)
        keys = [display_key(stem) for stem in stems]
        assert len(set(keys)) == len(keys)
        assert [s.processing.display_key for s in result.samples] == keys
        flags_only = import_samples(
            sources, _pool(tmp_path, "flags"), short_names=True
        )
        assert stems == [s.pool_path.stem for s in flags_only.samples]

    def test_byte_copy_and_repack_paths_are_never_tagged(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        no_op_recipe = Recipe((ShortNamesOp(),))
        result = import_samples([source], _pool(tmp_path), recipe=no_op_recipe)
        assert result.samples[0].byte_copied
        assert not result.samples[0].processing.recipe_fingerprint

    def test_recipe_and_flags_together_still_refused(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        with pytest.raises(ValueError, match="either recipe or"):
            import_samples([source], _pool(tmp_path), recipe=HPF_GAIN, trim_tail=True)


# --- ProcessingRecord provenance ----------------------------------------------


class TestProcessingRecordProvenance:
    def _record(self, tmp_path: Path, recipe: Recipe = HPF_GAIN) -> DspProcessingRecord:
        source = _wav(tmp_path / "src" / "kick.wav")
        sample = import_samples([source], _pool(tmp_path), recipe=recipe).samples[0]
        assert isinstance(sample.processing, DspProcessingRecord)
        return sample.processing

    def test_dsp_import_records_which_recipe_made_it(self, tmp_path: Path) -> None:
        record = self._record(tmp_path)
        assert record.recipe_name == HPF_GAIN.name
        assert record.recipe_fingerprint == HPF_GAIN.fingerprint
        assert record.recipe_json == HPF_GAIN.to_json()
        assert record.source_name == "kick.wav"
        assert record.hpf and record.gain_peak
        assert Recipe.from_record(record) == HPF_GAIN

    def test_plain_records_have_no_provenance_and_keep_their_shape(self, tmp_path: Path) -> None:
        sources = build_sources(tmp_path / "src")
        for index, flags in enumerate(FLAG_SETS.values()):
            result = import_samples(sources, _pool(tmp_path, f"f{index}"), **flags)
            for sample in result.samples:
                record = sample.processing
                assert type(record) is ProcessingRecord
                assert set(dataclasses.asdict(record)) == PLAIN_RECORD_KEYS
                assert record.recipe_name is None
                assert record.recipe_fingerprint is None
                assert record.recipe_json is None
                assert Recipe.from_record(record) is None

    def test_plain_default_record_equals_a_bare_one(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        sample = import_samples([source], _pool(tmp_path)).samples[0]
        assert sample.processing == ProcessingRecord(source_name="kick.wav")
        assert ProcessingRecord().to_dict() == dataclasses.asdict(ProcessingRecord())
        assert set(ProcessingRecord().to_dict()) == PLAIN_RECORD_KEYS

    def test_provenance_fields_live_only_on_the_dsp_record(self) -> None:
        plain = {field.name for field in dataclasses.fields(ProcessingRecord)}
        dsp = {field.name for field in dataclasses.fields(DspProcessingRecord)}
        provenance = {"recipe_name", "recipe_fingerprint", "recipe_json"}
        assert not provenance & plain
        assert provenance <= dsp
        assert plain <= dsp

    def test_dsp_record_round_trips_through_json(self, tmp_path: Path) -> None:
        record = self._record(tmp_path)
        document = json.loads(json.dumps(record.to_dict(), sort_keys=True))
        loaded = ProcessingRecord.from_dict(document)
        assert type(loaded) is DspProcessingRecord
        assert loaded == record
        assert Recipe.from_record(loaded) == HPF_GAIN

    def test_every_dsp_op_record_round_trips(self, tmp_path: Path) -> None:
        recipe = Recipe(
            (
                LeadingSilenceOp(trim=False),
                PitchResampleOp(5.0),
                HighpassOp(80.0),
                LowpassOp(12000.0),
                TransientShapeOp(attack_db=2.0, sustain_db=-1.0),
                GateTailOp(),
                GainPeakOp(-3.0),
                PadLeadingOp(frames=20),
                ShortNamesOp(),
            )
        )
        record = self._record(tmp_path, recipe)
        loaded = ProcessingRecord.from_dict(json.loads(json.dumps(record.to_dict())))
        assert loaded == record
        assert Recipe.from_record(loaded) == recipe

    @pytest.mark.parametrize("flags", list(FLAG_SETS.values()))
    def test_plain_record_round_trips_through_json(self, flags: dict, tmp_path: Path) -> None:
        sources = build_sources(tmp_path / "src")
        result = import_samples(sources, _pool(tmp_path), **flags)
        for sample in result.samples:
            document = json.loads(json.dumps(sample.processing.to_dict()))
            loaded = ProcessingRecord.from_dict(document)
            assert type(loaded) is ProcessingRecord
            assert loaded == sample.processing

    def test_record_from_before_provenance_still_loads(self) -> None:
        old = DspProcessingRecord(source_name="x.wav", hpf=True, hpf_cutoff_hz=90.0, hpf_order=2)
        document = old.to_dict()
        for key in ("recipe_name", "recipe_fingerprint", "recipe_json"):
            del document[key]
        loaded = ProcessingRecord.from_dict(document)
        assert loaded == old
        assert loaded.recipe_fingerprint is None
        assert Recipe.from_record(loaded) is None

    def test_from_dict_is_strict(self) -> None:
        good = DspProcessingRecord(source_name="x.wav").to_dict()
        with pytest.raises(ValueError, match="unknown key"):
            ProcessingRecord.from_dict({**good, "surprise": 1})
        with pytest.raises(ValueError, match="unknown key"):
            ProcessingRecord.from_dict({"surprise": 1})
        missing = dict(good)
        del missing["hpf"]
        with pytest.raises(ValueError, match="missing key"):
            ProcessingRecord.from_dict(missing)
        with pytest.raises(ValueError, match="JSON object"):
            ProcessingRecord.from_dict([])  # type: ignore[arg-type]
        assert ProcessingRecord.from_dict({}) == ProcessingRecord()

    def test_from_record_catches_a_tampered_record(self, tmp_path: Path) -> None:
        record = self._record(tmp_path)
        other = PITCH_UP
        for changes, match in (
            ({"recipe_fingerprint": other.fingerprint}, "fingerprint"),
            ({"recipe_name": other.name}, "name"),
            ({"recipe_json": other.to_json()}, "fingerprint"),
            ({"recipe_json": json.dumps(json.loads(HPF_GAIN.to_json()), indent=1)}, "canonical"),
            ({"recipe_json": "{"}, "invalid recipe JSON"),
            ({"recipe_json": None}, "partial"),
            ({"recipe_name": None, "recipe_fingerprint": None}, "partial"),
        ):
            with pytest.raises(RecipeError, match=match):
                Recipe.from_record(dataclasses.replace(record, **changes))

    def test_provenance_tells_two_recipes_apart(self, tmp_path: Path) -> None:
        source = _wav(tmp_path / "src" / "kick.wav")
        pool = _pool(tmp_path)
        records = [
            import_samples([source], pool, recipe=recipe).samples[0].processing
            for recipe in (HPF_GAIN, PITCH_UP)
        ]
        assert records[0].recipe_fingerprint != records[1].recipe_fingerprint
        assert records[0].recipe_name != records[1].recipe_name


# --- KitFlags.recipe ----------------------------------------------------------

KIT_ID_WITHOUT_RECIPES = "008cdb327ae366a00192c529652a6591ae4aca4ccff166868b18bb8fff79f9a9"


def _entry(path: str, **flags: object) -> KitEntry:
    return KitEntry(sha256="a" * 64, relative_path=path, flags=KitFlags(**flags))


def _kit(**overrides: object) -> Kit:
    values: dict = dict(
        style="s",
        seed=1,
        core={
            "kick": _entry("k.wav", trim=True),
            "snare": _entry("s.wav", fold=True, short_name="snr"),
            "hat": _entry("h.wav"),
        },
        variants={"alt_snare": _entry("s2.wav")},
        config_hash="c",
        index_hash="i",
        cache_version=1,
        calibration_version=1,
    )
    values.update(overrides)
    return Kit(**values)


class TestKitFlagsRecipe:
    def test_default_flags_have_no_recipe_and_serialise_as_before(self) -> None:
        flags = KitFlags()
        assert flags.recipe is None
        assert flags.to_json() == {}
        assert KitFlags(trim=True, fold=False, short_name="x").to_json() == {
            "trim": True,
            "fold": False,
            "short_name": "x",
        }
        assert KitFlags.from_json({}) == flags
        assert KitFlags.from_json(None) == flags

    def test_kit_without_recipes_keeps_its_manifest_bytes_and_id(self) -> None:
        kit = _kit()
        assert kit_id(kit) == KIT_ID_WITHOUT_RECIPES
        assert b"recipe" not in kit.canonical_bytes()

    def test_empty_recipe_is_the_default(self) -> None:
        flags = KitFlags(recipe=Recipe())
        assert flags.recipe is None
        assert flags == KitFlags()
        assert flags.to_json() == {}

    def test_recipe_round_trips_through_flags_entry_and_kit(self) -> None:
        flags = KitFlags(short_name="kk", recipe=HPF_GAIN)
        document = json.loads(json.dumps(flags.to_json()))
        assert document["recipe"] == HPF_GAIN.to_dict()
        assert KitFlags.from_json(document) == flags
        kit = _kit(core={**_kit().core, "kick": KitEntry("b" * 64, "k.wav", flags)})
        loaded = Kit.from_json(json.loads(kit.canonical_bytes()))
        assert loaded == kit
        assert loaded.core["kick"].flags.recipe == HPF_GAIN
        assert loaded.canonical_bytes() == kit.canonical_bytes()

    def test_recipe_changes_kit_id_only_when_present(self) -> None:
        plain = _kit()
        processed = _kit(core={**plain.core, "hat": _entry("h.wav", recipe=PITCH_UP)})
        other = _kit(core={**plain.core, "hat": _entry("h.wav", recipe=PITCH_DOWN)})
        assert len({kit_id(plain), kit_id(processed), kit_id(other)}) == 3

    def test_save_and_load_kit_with_recipes(self, tmp_path: Path) -> None:
        kit = _kit(core={**_kit().core, "hat": _entry("h.wav", recipe=HPF_GAIN)})
        save_kit(kit, "demo", root=tmp_path)
        assert load_kit("demo", root=tmp_path) == kit

    def test_recipe_cannot_be_combined_with_trim_or_fold(self) -> None:
        for flags in ({"trim": True}, {"fold": True}, {"trim": True, "fold": True}):
            with pytest.raises(ValueError, match="cannot be combined"):
                KitFlags(recipe=HPF_GAIN, **flags)
        assert KitFlags(recipe=HPF_GAIN, trim=False, fold=False).recipe == HPF_GAIN
        with pytest.raises(ValueError, match="cannot be combined"):
            KitFlags.from_json({"trim": True, "recipe": HPF_GAIN.to_dict()})

    def test_bad_recipes_are_refused(self) -> None:
        with pytest.raises(ValueError, match="must be a Recipe"):
            KitFlags(recipe=HPF_GAIN.to_dict())  # type: ignore[arg-type]
        for raw, match in (
            ({"recipe": "hpf"}, "valid recipe"),
            ({"recipe": []}, "valid recipe"),
            ({"recipe": {"schema": "ghostbreak.recipe", "version": 2, "ops": []}}, "version"),
            (
                {"recipe": {"schema": "ghostbreak.recipe", "version": 1, "ops": [{"op": "nope"}]}},
                "unknown op",
            ),
            ({"recipe": {**HPF_GAIN.to_dict(), "extra": 1}}, "unknown key"),
        ):
            with pytest.raises(ValueError, match=match):
                KitFlags.from_json(raw)
        assert KitFlags.from_json({"recipe": None}) == KitFlags()
        with pytest.raises(ValueError, match="unknown kit flag keys"):
            KitFlags.from_json({"recipes": {}})

    def test_effective_recipe(self) -> None:
        assert KitFlags().effective_recipe() == Recipe()
        assert KitFlags(trim=True).effective_recipe() == Recipe.from_flags(trim_tail=True)
        assert KitFlags(trim=True, fold=True).effective_recipe() == Recipe.from_flags(
            trim_tail=True, fold_mono=True
        )
        assert KitFlags(trim=False, fold=False, short_name="x").effective_recipe() == Recipe()
        assert KitFlags(recipe=HPF_GAIN).effective_recipe() is HPF_GAIN

    def test_pad_leading_is_off_by_default(self) -> None:
        for flags in (KitFlags(), KitFlags(trim=True, fold=True), KitFlags(short_name="x")):
            assert flags.effective_recipe().get("pad_leading") is None
        assert KitFlags().recipe is None
        with pytest.raises(TypeError):
            Recipe.from_flags(pad_leading=True)  # type: ignore[call-arg]

    def test_flags_are_hashable_and_comparable(self) -> None:
        assert KitFlags(recipe=HPF_GAIN) == KitFlags(recipe=Recipe.from_json(HPF_GAIN.to_json()))
        assert hash(KitFlags(recipe=HPF_GAIN)) == hash(KitFlags(recipe=HPF_GAIN))
        assert KitFlags(recipe=HPF_GAIN) != KitFlags(recipe=PITCH_UP)


class TestKitImportPlumbing:
    def _plan(self, *paths: str) -> list[KitBankPlan]:
        defaults = tuple(Path(path) for path in paths)
        return [KitBankPlan(defaults, {}, 1, len(defaults))]

    def _pool_of(self, tmp_path: Path) -> Path:
        source = tmp_path / "source"
        _wav(source / "kick" / "alpha_kick_one.wav")
        _wav(source / "snare" / "alpha_snare_one.wav")
        return source

    def test_import_sharded_without_recipe_is_unchanged(self, tmp_path: Path) -> None:
        source = self._pool_of(tmp_path)
        plan = self._plan("kick/alpha_kick_one.wav", "snare/alpha_snare_one.wav")
        legacy, _ = kitbanks._import_sharded(plan, source, _pool(tmp_path, "a"), short_names=True)
        explicit, _ = kitbanks._import_sharded(
            plan, source, _pool(tmp_path, "b"), short_names=True, recipe=None
        )
        assert [s.pool_path.name for s in legacy] == [s.pool_path.name for s in explicit]
        assert [s.pool_path.read_bytes() for s in legacy] == [
            s.pool_path.read_bytes() for s in explicit
        ]
        assert [type(s.processing) for s in explicit] == [ProcessingRecord] * 2
        assert all(not s.processing.short_names for s in explicit)

    def test_import_sharded_without_short_names_tags_dsp_recipes(self, tmp_path: Path) -> None:
        source = self._pool_of(tmp_path)
        plan = self._plan("kick/alpha_kick_one.wav", "snare/alpha_snare_one.wav")
        copies, slots = kitbanks._import_sharded(
            plan, source, _pool(tmp_path), short_names=False, recipe=HPF_GAIN
        )
        assert [s.pool_path.name for s in copies] == [
            f"alpha_kick_one-{HPF_GAIN.slug}.wav",
            f"alpha_snare_one-{HPF_GAIN.slug}.wav",
        ]
        assert sorted(slots.values()) == [1, 2]
        assert all(s.processing.recipe_fingerprint == HPF_GAIN.fingerprint for s in copies)

    def test_import_sharded_with_short_names_keeps_display_keys(self, tmp_path: Path) -> None:
        source = self._pool_of(tmp_path)
        plan = self._plan("kick/alpha_kick_one.wav", "snare/alpha_snare_one.wav")
        plain, _ = kitbanks._import_sharded(plan, source, _pool(tmp_path, "p"), short_names=True)
        processed, _ = kitbanks._import_sharded(
            plan, source, _pool(tmp_path, "q"), short_names=True, recipe=HPF_GAIN
        )
        assert [s.pool_path.name for s in processed] == [s.pool_path.name for s in plain]
        assert all(s.processing.short_names for s in processed)
        assert all(s.processing.recipe_fingerprint for s in processed)
        keys = [s.processing.display_key for s in processed]
        assert len(set(keys)) == 2

    def test_import_sources_recipe_is_optional(self, tmp_path: Path) -> None:
        from ghostbreak.samples.selection import _import_sources

        source = self._pool_of(tmp_path)
        plain = _import_sources([Path("kick/alpha_kick_one.wav")], source, _pool(tmp_path, "p"))
        explicit = _import_sources(
            [Path("kick/alpha_kick_one.wav")], source, _pool(tmp_path, "q"), None
        )
        assert plain[0].pool_path.name == explicit[0].pool_path.name == "alpha_kick_one.wav"
        assert plain[0].pool_path.read_bytes() == explicit[0].pool_path.read_bytes()
        tagged = _import_sources(
            [Path("kick/alpha_kick_one.wav")], source, _pool(tmp_path, "r"), PITCH_UP
        )
        assert tagged[0].pool_path.name == f"alpha_kick_one-{PITCH_UP.slug}.wav"
        assert tagged[0].frames == 2205

    def test_estimate_imported_size_follows_the_recipe(self, tmp_path: Path) -> None:
        path = _wav(tmp_path / "hit.wav", frames=4410, channels=2)
        assert kitbanks._estimate_imported_size(path) == (4410, 2)
        assert kitbanks._estimate_imported_size(path, None) == (4410, 2)
        assert kitbanks._estimate_imported_size(path, Recipe()) == (4410, 2)
        assert kitbanks._estimate_imported_size(path, PITCH_UP) == (2205, 2)
        assert kitbanks._estimate_imported_size(path, PITCH_DOWN) == (8820, 2)
        assert kitbanks._estimate_imported_size(path, PAD_10MS) == (4410 + 441, 2)
        assert kitbanks._estimate_imported_size(path, TRIM) == (4410, 2)

    def test_pre_import_ram_check_counts_the_recipe(self, tmp_path: Path) -> None:
        big = tmp_path / "big.wav"
        write_pcm_wav(big, np.zeros((3_000_000, 2), dtype=np.int16), RATE)
        kitbanks._check_budgets_for_pool([Path("big.wav")], tmp_path, budget_mb=64.0)
        with pytest.raises(ValueError, match="Flex RAM"):
            kitbanks._check_budgets_for_pool(
                [Path("big.wav")], tmp_path, budget_mb=64.0, recipe=PITCH_DOWN_2OCT
            )
        shorter = kitbanks._check_budgets_for_pool(
            [Path("big.wav")], tmp_path, budget_mb=64.0, recipe=PITCH_UP
        )
        plain = check_pre_import_budgets(1, [(3_000_000, 2)])
        assert shorter.bytes_24bit == plain.bytes_24bit // 2


# --- planner slot accounting --------------------------------------------------

PLAN_ID_ONE = "f7bb6f9b7767610c3da26870fed465e2691e98a6db45a5094b107ac31c70e37c"
PLAN_ID_CHAIN = "30a1d082cfee689b636c7c946ca791e4396101b17f21475ec5290f10bdffa736"
COMPARISON_SHA = "6989730e621ab9cd864e3b7a2e110850b721974803c6da3dfdc8a709181407eb"


def _default_spec() -> KitSpec:
    return KitSpec(
        name="k",
        hits=(
            HitSpec("a", 1000, roles=("kick",)),
            HitSpec("b", 2000, channels=1, roles=("snare",)),
            HitSpec("c", 3000, bits=24, roles=("hat",), path="c.wav"),
        ),
    )


def recipe_hit(
    hit_id: str,
    recipe: Recipe,
    source_frames: int,
    *,
    frames: int | None = None,
    channels: int = 2,
    roles: tuple[str, ...] = (),
    path: str | None = None,
) -> HitSpec:
    expected = recipe.output_shape(source_frames, channels).frames
    return HitSpec(
        hit_id=hit_id,
        frames=expected if frames is None else frames,
        channels=channels,
        roles=roles,
        path=path,
        recipe=recipe.to_json(),
        source_frames=source_frames,
    )


class TestDefaultPlansUnchanged:
    def test_plan_ids_match_main(self) -> None:
        spec = _default_spec()
        assert plan_layout([spec], layout=ONE, guard_frames=8).plan_id() == PLAN_ID_ONE
        assert plan_layout([spec], layout=CHAIN, guard_frames=8).plan_id() == PLAN_ID_CHAIN
        comparison = compare_layouts([spec])
        assert hashlib.sha256(comparison.canonical_bytes()).hexdigest() == COMPARISON_SHA

    def test_default_json_has_no_recipe_keys(self) -> None:
        plan = plan_layout([_default_spec()], layout=CHAIN)
        text = plan.canonical_bytes().decode()
        assert "recipe" not in text and "source_frames" not in text
        document = plan.to_json()
        assert set(document["kits"][0]["hits"][0]) == {
            "hit_id", "frames", "channels", "sample_rate", "bits", "roles", "path",
        }
        assert "recipe_hit_count" not in document["budget"]
        assert "recipe_hits" not in document["budget"]["kits"][0]
        assert LayoutPlan.from_json(document) == plan

    def test_default_plan_has_no_recipe_issues_or_report_line(self) -> None:
        plan = plan_layout([_default_spec()])
        assert plan.budget.recipe_hit_count == 0
        assert plan.budget.kits[0].recipe_hits == 0
        assert not [i for i in plan.issues if i.code.startswith("recipe")]
        assert "recipe" not in format_report(plan)

    def test_legacy_documents_without_the_new_fields_still_load(self) -> None:
        document = plan_layout([_default_spec()]).to_json()
        assert LayoutPlan.from_json(json.loads(json.dumps(document))).plan_id() == (
            plan_layout([_default_spec()]).plan_id()
        )
        report = document["budget"]
        assert SlotBudgetReport.from_json(
            {k: v for k, v in report.items() if k != "recipe_hit_count"}
        ).recipe_hit_count == 0
        assert KitBudget.from_json(report["kits"][0]).recipe_hits == 0

    def test_explicit_zero_defaults_are_omitted(self) -> None:
        explicit = HitSpec("a", 1000, roles=("kick",), recipe=None, source_frames=None)
        assert explicit.to_json() == HitSpec("a", 1000, roles=("kick",)).to_json()


class TestRecipeHitSpec:
    def test_exact_recipe_fixes_frames(self) -> None:
        half = recipe_hit("a", PITCH_UP, 1000)
        assert half.frames == 500
        assert half.parsed_recipe == PITCH_UP
        assert not half.frames_are_bound
        padded = recipe_hit("b", PAD_10MS, 1000)
        assert padded.frames == 1441

    def test_exact_recipe_rejects_the_wrong_size(self) -> None:
        for frames in (1000, 499, 501):
            with pytest.raises(LayoutError, match="exactly 500"):
                recipe_hit("a", PITCH_UP, 1000, frames=frames)

    def test_trim_recipes_allow_anything_up_to_the_bound(self) -> None:
        for frames in (1, 700, 1000):
            hit = recipe_hit("a", TRIM, 1000, frames=frames)
            assert hit.frames_are_bound
        with pytest.raises(LayoutError, match="at most 1000"):
            recipe_hit("a", TRIM, 1000, frames=1001)

    @pytest.mark.parametrize("channels", [1, 2])
    @pytest.mark.parametrize("frames", [1, 500, 999, 1001])
    def test_fold_only_hit_must_keep_the_source_frame_count(
        self, channels: int, frames: int
    ) -> None:
        fold = Recipe.from_flags(fold_mono=True)
        with pytest.raises(LayoutError, match="exactly 1000"):
            HitSpec("s", frames, channels=channels, recipe=fold.to_json(), source_frames=1000)

    def test_fold_only_hit_accepts_the_source_frame_count(self) -> None:
        fold = Recipe.from_flags(fold_mono=True)
        stereo = recipe_hit("s", fold, 1000, channels=2)
        mono = recipe_hit("m", fold, 1000, channels=1)
        assert stereo.frames == mono.frames == 1000
        assert not stereo.frames_are_bound and not mono.frames_are_bound
        assert stereo.size_is_bound and not mono.size_is_bound

    def test_fold_with_pitch_or_pad_requires_the_processed_frame_count(self) -> None:
        recipe = Recipe((FoldMonoOp(), PitchResampleOp(12.0), PadLeadingOp(frames=10)))
        assert recipe_hit("a", recipe, 1000).frames == 510
        for frames in (1, 500, 509, 511, 1000):
            with pytest.raises(LayoutError, match="exactly 510"):
                HitSpec("a", frames, recipe=recipe.to_json(), source_frames=1000)

    def test_fold_with_a_trim_is_still_a_frame_bound(self) -> None:
        recipe = Recipe((TrimTailOp(), FoldMonoOp()))
        assert recipe_hit("a", recipe, 1000, frames=300).frames_are_bound
        with pytest.raises(LayoutError, match="at most 1000"):
            recipe_hit("a", recipe, 1000, frames=1001)

    def test_recipe_and_source_frames_come_together(self) -> None:
        with pytest.raises(LayoutError, match="together"):
            HitSpec("a", 10, recipe=PITCH_UP.to_json())
        with pytest.raises(LayoutError, match="together"):
            HitSpec("a", 10, source_frames=10)

    @pytest.mark.parametrize(
        ("recipe", "match"),
        [
            (Recipe().to_json(), "non-empty"),
            (json.dumps(PITCH_UP.to_dict(), indent=2), "canonical"),
            ("{", "invalid recipe"),
            ('{"schema":"ghostbreak.recipe","version":1,"ops":[{"op":"nope"}]}', "invalid recipe"),
            (PITCH_UP.to_dict(), "canonical recipe JSON"),
        ],
    )
    def test_bad_recipe_documents_rejected(self, recipe: object, match: str) -> None:
        with pytest.raises(LayoutError, match=match):
            HitSpec("a", 500, recipe=recipe, source_frames=1000)  # type: ignore[arg-type]

    def test_bad_source_frames_rejected(self) -> None:
        for value in (0, -3, 1.5, True):
            with pytest.raises(LayoutError, match="source_frames"):
                HitSpec("a", 500, recipe=PITCH_UP.to_json(), source_frames=value)  # type: ignore[arg-type]

    def test_json_round_trip_keeps_recipe_fields(self) -> None:
        hit = recipe_hit("a#x", HPF_GAIN, 1000, roles=("kick",), path="a")
        document = hit.to_json()
        assert document["recipe"] == HPF_GAIN.to_json()
        assert document["source_frames"] == 1000
        assert HitSpec.from_json(json.loads(json.dumps(document))) == hit


class TestRecipeSlotAccounting:
    def _variant_kit(self) -> KitSpec:
        return KitSpec(
            name="variants",
            hits=(
                HitSpec("kick.wav", 1000, roles=("kick",), path="kick.wav"),
                recipe_hit("kick.wav#up", PITCH_UP, 1000, roles=("alt_kick",), path="kick.wav"),
                recipe_hit("kick.wav#pad", PAD_10MS, 1000, roles=("second_perc",), path="kick.wav"),
                HitSpec("snare.wav", 2000, roles=("snare",), path="snare.wav"),
            ),
        )

    def test_each_recipe_variant_takes_its_own_slot(self) -> None:
        plan = plan_layout([self._variant_kit()])
        assert plan.budget.slots_used == 4
        assert plan.budget.hit_count == 4
        assert [slot.frames for slot in plan.slots] == [1000, 500, 1441, 2000]
        assert plan.budget.recipe_hit_count == 2
        assert plan.budget.kits[0].recipe_hits == 2

    def test_ram_counts_the_processed_sizes(self) -> None:
        plan = plan_layout([self._variant_kit()])
        frames = 1000 + 500 + 1441 + 2000
        assert plan.budget.total_frames == frames
        assert plan.budget.ram.bytes_16bit == frames * 2 * 2
        assert plan.budget.ram.bytes_24bit == frames * 2 * 3
        plain = plan_layout(
            [
                KitSpec(
                    "variants",
                    (
                        HitSpec("kick.wav", 1000, roles=("kick",), path="kick.wav"),
                        HitSpec("snare.wav", 2000, roles=("snare",), path="snare.wav"),
                    ),
                )
            ]
        )
        extra = plan.budget.ram.bytes_16bit - plain.budget.ram.bytes_16bit
        assert extra == (500 + 1441) * 2 * 2
        assert plain.budget.slots_used == 2

    def test_pitch_down_costs_more_ram_and_pitch_up_less(self) -> None:
        def ram(recipe: Recipe | None) -> int:
            hit = (
                HitSpec("a", 10_000, roles=("kick",))
                if recipe is None
                else recipe_hit("a", recipe, 10_000, roles=("kick",))
            )
            return plan_layout([KitSpec("k", (hit,))]).budget.ram.bytes_16bit

        assert ram(PITCH_UP) < ram(None) < ram(PITCH_DOWN)
        assert ram(PITCH_UP) * 2 == ram(None)
        assert ram(PITCH_DOWN) == ram(None) * 2

    def test_mono_hits_use_one_channel_of_ram(self) -> None:
        hit = recipe_hit("a", PAD_10MS, 1000, channels=1, roles=("kick",))
        plan = plan_layout([KitSpec("k", (hit,))])
        assert plan.budget.ram.bytes_16bit == 1441 * 2
        assert plan.budget.ram.bytes_24bit == 1441 * 3

    def test_variants_push_a_kit_over_the_slot_limit(self) -> None:
        plain = tuple(HitSpec(f"s{i}", 100, path=f"s{i}") for i in range(100))
        extra = tuple(
            recipe_hit(f"s{i}#up", PITCH_UP, 100, path=f"s{i}") for i in range(30)
        )
        fits = plan_layout([KitSpec("k", plain)])
        over = plan_layout([KitSpec("k", plain + extra)])
        assert fits.budget.fits_slots
        assert over.budget.slots_used == 130 and over.budget.slots_over == 2
        assert not over.budget.fits_slots
        assert "slots-exceeded" in [issue.code for issue in over.errors]

    def test_recipe_ram_can_exceed_the_budget_on_its_own(self) -> None:
        source = 6_000_000
        plain = plan_layout([KitSpec("k", (HitSpec("a", source, roles=("kick",)),))])
        slow = plan_layout(
            [KitSpec("k", (recipe_hit("a", PITCH_DOWN, source, roles=("kick",)),))]
        )
        assert plain.ok
        assert not slow.ok
        assert "ram-exceeded" in [issue.code for issue in slow.errors]

    def test_notes_name_variants_and_bounds(self) -> None:
        kit = KitSpec(
            "k",
            (
                HitSpec("a", 1000, roles=("kick",), path="a"),
                recipe_hit("a#up", PITCH_UP, 1000, path="a"),
                recipe_hit("a#trim", TRIM, 1000, frames=800, path="a"),
                recipe_hit("b#fold", Recipe.from_flags(fold_mono=True), 500, path="b"),
            ),
        )
        plan = plan_layout([kit])
        issues = {issue.code: issue for issue in plan.issues}
        assert issues["recipe-variants"].severity == "info"
        assert "1 source(s)" in issues["recipe-variants"].message
        assert "2 more than one slot per source" in issues["recipe-variants"].message
        assert issues["recipe-size-bound"].severity == "info"
        assert "2 hit(s)" in issues["recipe-size-bound"].message
        assert plan.ok

    def test_fold_only_recipe_cannot_undercount_ram(self) -> None:
        fold = Recipe.from_flags(fold_mono=True)
        source = 100_000
        plain = plan_layout([KitSpec("k", (HitSpec("a", source, roles=("kick",)),))])
        folded = plan_layout([KitSpec("k", (recipe_hit("a", fold, source, roles=("kick",)),))])
        assert folded.budget.ram == plain.budget.ram
        assert folded.slots[0].frames == source
        with pytest.raises(LayoutError, match="exactly"):
            recipe_hit("a", fold, source, frames=1, roles=("kick",))

    def test_fold_tamper_is_rejected_by_plan_and_rpc_documents(self) -> None:
        fold = Recipe.from_flags(fold_mono=True)
        kit = KitSpec("k", (recipe_hit("a", fold, 1000, roles=("kick",)),))
        document = plan_layout([kit]).to_json()
        document["kits"][0]["hits"][0]["frames"] = 1
        with pytest.raises(LayoutError, match="exactly 1000"):
            LayoutPlan.from_json(document)

    def test_exact_recipes_alone_add_no_notes(self) -> None:
        plan = plan_layout(
            [KitSpec("k", (recipe_hit("a", HPF_GAIN, 1000, roles=("kick",), path="a"),))]
        )
        assert [issue.code for issue in plan.issues] == []
        assert plan.budget.recipe_hit_count == 1

    def test_chain_layout_packs_variants_and_keeps_sizes(self) -> None:
        kit = self._variant_kit()
        chain = plan_layout([kit], layout=CHAIN, guard_frames=10)
        assert chain.budget.slots_used == 1
        assert chain.slots[0].frames == 1000 + 500 + 1441 + 2000 + 3 * 10
        assert [p.end - p.start for p in chain.slots[0].placements] == [1000, 500, 1441, 2000]
        assert chain.budget.recipe_hit_count == 2
        comparison = compare_layouts([kit], guard_frames=10)
        assert comparison.slots_saved == 3

    def test_plan_with_recipes_round_trips_and_has_its_own_id(self) -> None:
        kit = self._variant_kit()
        plan = plan_layout([kit], layout=CHAIN)
        document = json.loads(json.dumps(plan.to_json()))
        assert document["budget"]["recipe_hit_count"] == 2
        assert document["budget"]["kits"][0]["recipe_hits"] == 2
        assert LayoutPlan.from_json(document) == plan
        assert plan.plan_id() == LayoutPlan.from_json(document).plan_id()
        other = plan_layout(
            [KitSpec(kit.name, (*kit.hits[:2], recipe_hit("kick.wav#pad", PITCH_DOWN, 1000, path="kick.wav"), kit.hits[3]))],
            layout=CHAIN,
        )
        assert other.plan_id() != plan.plan_id()

    def test_tampered_recipe_plan_is_rejected(self) -> None:
        document = plan_layout([self._variant_kit()]).to_json()
        document["budget"]["recipe_hit_count"] = 0
        with pytest.raises(LayoutError, match="does not match"):
            LayoutPlan.from_json(document)
        document = plan_layout([self._variant_kit()]).to_json()
        document["kits"][0]["hits"][1]["frames"] = 1
        with pytest.raises(LayoutError, match="exactly"):
            LayoutPlan.from_json(document)

    def test_report_mentions_recipe_hits_only_when_present(self) -> None:
        text = format_report(plan_layout([self._variant_kit()]))
        assert "recipe-processed hits 2" in text
        assert "[recipe-variants]" in text

    def test_rpc_style_round_trip_of_kit_specs(self) -> None:
        kit = self._variant_kit()
        assert KitSpec.from_json(json.loads(json.dumps(kit.to_json()))) == kit


class TestKitSpecFromManifest:
    def _pool(self, root: Path) -> None:
        _wav(root / "kick" / "a.wav", frames=4410, channels=1)
        _wav(root / "snare" / "a.wav", frames=8820, channels=2)
        _wav(root / "hat" / "a.wav", frames=2205, channels=1)

    def _kit(self, **entries: KitEntry) -> Kit:
        core = {
            "kick": KitEntry("1" * 64, "kick/a.wav"),
            "snare": KitEntry("2" * 64, "snare/a.wav"),
            "hat": KitEntry("3" * 64, "hat/a.wav"),
        }
        core.update({k: v for k, v in entries.items() if k in core})
        variants = {k: v for k, v in entries.items() if k not in core}
        return Kit("s", 1, core, variants, "c", "i", 1, 1)

    def test_kit_without_recipes_is_unchanged(self, tmp_path: Path) -> None:
        self._pool(tmp_path)
        spec = kit_spec_from_manifest(self._kit(), tmp_path, name="p")
        assert spec.hits == (
            HitSpec("kick/a.wav", 4410, 1, RATE, 16, ("kick",), "kick/a.wav"),
            HitSpec("snare/a.wav", 8820, 2, RATE, 16, ("snare",), "snare/a.wav"),
            HitSpec("hat/a.wav", 2205, 1, RATE, 16, ("hat",), "hat/a.wav"),
        )
        assert all(hit.recipe is None for hit in spec.hits)
        assert plan_layout([spec]).budget.recipe_hit_count == 0

    def test_default_flags_without_recipe_do_not_change_the_plan(self, tmp_path: Path) -> None:
        self._pool(tmp_path)
        bare = kit_spec_from_manifest(self._kit(), tmp_path, name="p")
        flagged = kit_spec_from_manifest(
            self._kit(
                kick=KitEntry("1" * 64, "kick/a.wav", KitFlags(trim=True, short_name="kick")),
                snare=KitEntry("2" * 64, "snare/a.wav", KitFlags(fold=True)),
            ),
            tmp_path,
            name="p",
        )
        assert flagged == bare
        assert plan_layout([flagged]).plan_id() == plan_layout([bare]).plan_id()

    def test_recipe_entries_are_planned_at_their_processed_size(self, tmp_path: Path) -> None:
        self._pool(tmp_path)
        kit = self._kit(
            kick=KitEntry("1" * 64, "kick/a.wav", KitFlags(recipe=PITCH_UP)),
            snare=KitEntry("2" * 64, "snare/a.wav", KitFlags(recipe=PAD_10MS)),
        )
        spec = kit_spec_from_manifest(kit, tmp_path, name="p")
        kick, snare, hat = spec.hits
        assert (kick.hit_id, kick.frames, kick.source_frames) == (
            f"kick/a.wav#{PITCH_UP.slug}",
            2205,
            4410,
        )
        assert kick.path == "kick/a.wav" and kick.recipe == PITCH_UP.to_json()
        assert (snare.frames, snare.source_frames, snare.channels) == (8820 + 441, 8820, 2)
        assert hat.recipe is None and hat.hit_id == "hat/a.wav"
        plan = plan_layout([spec])
        assert plan.budget.recipe_hit_count == 2
        assert plan.budget.total_frames == 2205 + 9261 + 2205

    def test_same_path_with_different_recipes_is_separate_hits(self, tmp_path: Path) -> None:
        self._pool(tmp_path)
        kit = self._kit(
            alt_kick=KitEntry("4" * 64, "kick/a.wav", KitFlags(recipe=PITCH_UP)),
            second_perc=KitEntry("5" * 64, "kick/a.wav", KitFlags(recipe=PITCH_DOWN)),
        )
        spec = kit_spec_from_manifest(kit, tmp_path, variants=True)
        ids = [hit.hit_id for hit in spec.hits]
        assert ids == [
            "kick/a.wav",
            "snare/a.wav",
            "hat/a.wav",
            f"kick/a.wav#{PITCH_UP.slug}",
            f"kick/a.wav#{PITCH_DOWN.slug}",
        ]
        assert len(set(ids)) == 5
        plan = plan_layout([spec])
        assert plan.budget.slots_used == 5
        assert "recipe-variants" in [issue.code for issue in plan.issues]

    def test_same_path_and_recipe_on_two_roles_is_one_hit(self, tmp_path: Path) -> None:
        self._pool(tmp_path)
        flags = KitFlags(recipe=PITCH_UP)
        kit = self._kit(
            alt_kick=KitEntry("4" * 64, "kick/a.wav", flags),
            second_perc=KitEntry("5" * 64, "kick/a.wav", KitFlags(recipe=Recipe.from_json(PITCH_UP.to_json()))),
        )
        spec = kit_spec_from_manifest(kit, tmp_path, variants=True)
        processed = [hit for hit in spec.hits if hit.recipe is not None]
        assert len(processed) == 1
        assert processed[0].roles == ("alt_kick", "second_perc")
        assert [hit.hit_id for hit in spec.hits if hit.recipe is None] == [
            "kick/a.wav",
            "snare/a.wav",
            "hat/a.wav",
        ]

    def test_trim_recipe_is_flagged_as_an_upper_bound(self, tmp_path: Path) -> None:
        self._pool(tmp_path)
        kit = self._kit(snare=KitEntry("2" * 64, "snare/a.wav", KitFlags(recipe=TRIM)))
        spec = kit_spec_from_manifest(kit, tmp_path)
        snare = spec.hits[1]
        assert snare.frames == 8820 and snare.frames_are_bound
        assert "recipe-size-bound" in [issue.code for issue in plan_layout([spec]).issues]

    def test_resampled_sources_use_post_import_frames(self, tmp_path: Path) -> None:
        path = tmp_path / "kick" / "a.wav"
        path.parent.mkdir(parents=True)
        write_pcm_wav(path, np.ones((4800, 1), dtype=np.int16), 48000)
        _wav(tmp_path / "snare" / "a.wav")
        _wav(tmp_path / "hat" / "a.wav")
        kit = self._kit(kick=KitEntry("1" * 64, "kick/a.wav", KitFlags(recipe=PITCH_UP)))
        kick = kit_spec_from_manifest(kit, tmp_path).hits[0]
        assert kick.source_frames == 4410
        assert kick.frames == 2205

    def test_manifest_plan_matches_a_real_import_of_the_recipe(self, tmp_path: Path) -> None:
        self._pool(tmp_path / "src")
        recipe = Recipe((PitchResampleOp(-7.0), PadLeadingOp(frames=25)))
        kit = self._kit(snare=KitEntry("2" * 64, "snare/a.wav", KitFlags(recipe=recipe)))
        spec = kit_spec_from_manifest(kit, tmp_path / "src")
        planned = spec.hits[1]
        imported = import_samples(
            [tmp_path / "src" / "snare" / "a.wav"], _pool(tmp_path), recipe=recipe
        ).samples[0]
        assert (planned.frames, planned.channels) == (imported.frames, imported.channels)


class TestRpcKitLayout:
    """``kit.layout`` takes the optional recipe fields and stays the same without them."""

    @pytest.fixture()
    def server(self, tmp_path: Path) -> RpcServer:
        return RpcServer(cache_dir=tmp_path / "cache")

    def _kit(self) -> dict:
        return KitSpec(
            "k",
            (
                HitSpec("kick.wav", 1000, roles=("kick",), path="kick.wav"),
                recipe_hit("kick.wav#up", PITCH_UP, 1000, roles=("alt_kick",), path="kick.wav"),
            ),
        ).to_json()

    def test_recipe_hits_are_planned_over_rpc(self, server: RpcServer) -> None:
        response = _call(server, _request("kit.layout", {"kits": [self._kit()]}))
        result = response["result"]
        assert result["budget"]["slots_used"] == 2
        assert result["budget"]["recipe_hit_count"] == 1
        assert [slot["frames"] for slot in result["slots"]] == [1000, 500]
        assert "recipe-variants" in [issue["code"] for issue in result["issues"]]
        assert LayoutPlan.from_json(result).plan_id() == plan_layout(
            [KitSpec.from_json(self._kit())]
        ).plan_id()

    def test_default_hits_need_no_new_keys_and_echo_none(self, server: RpcServer) -> None:
        plain = _default_spec().to_json()
        response = _call(server, _request("kit.layout", {"kits": [plain]}))
        result = response["result"]
        assert "recipe" not in json.dumps(result)
        assert result == plan_layout([_default_spec()]).to_json()

    def test_fold_only_undercount_is_invalid_params(self, server: RpcServer) -> None:
        fold = Recipe.from_flags(fold_mono=True)
        kit = KitSpec("k", (recipe_hit("a", fold, 1000, roles=("kick",)),)).to_json()
        assert _call(server, _request("kit.layout", {"kits": [kit]}))["result"]["slots"][0]["frames"] == 1000
        kit["hits"][0]["frames"] = 1
        assert _error(_call(server, _request("kit.layout", {"kits": [kit]}))) == INVALID_PARAMS

    @pytest.mark.parametrize(
        "mutation",
        [
            {"frames": 499},
            {"frames": 501},
            {"source_frames": None},
            {"recipe": None},
            {"recipe": "{}"},
            {"recipe": PITCH_UP.to_dict()},
            {"source_frames": 0},
        ],
    )
    def test_bad_recipe_hits_are_invalid_params(
        self, server: RpcServer, mutation: dict
    ) -> None:
        kit = self._kit()
        kit["hits"][1] = {**kit["hits"][1], **mutation}
        assert _error(_call(server, _request("kit.layout", {"kits": [kit]}))) == INVALID_PARAMS
