"""F5-C: versioned sample-processing recipes (#105).

The regression class replays the importer flags through ``Recipe`` and checks
the pool bytes against digests recorded from the importer before recipes
existed. The rest covers validation and serialisation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.samples import Recipe
from ghostbreak.samples.pool import import_samples
from ghostbreak.samples.recipe import (
    SCHEMA,
    VERSION,
    FoldMonoOp,
    LeadingSilenceOp,
    RecipeError,
    ShortNamesOp,
    TrimTailOp,
)

from recipe_regression_cases import (
    FLAG_SETS,
    IMPORT_SETTINGS,
    build_sources,
    case_names,
    run_case,
)

GOLDEN = json.loads(
    Path(__file__).with_name("sample_recipe_golden.json").read_text(encoding="utf-8")
)


def _pool(tmp_path: Path) -> Path:
    return tmp_path / "set" / "AUDIO"


# --- byte-identical regression -------------------------------------------------


def test_golden_covers_every_case() -> None:
    assert sorted(GOLDEN) == sorted(case_names())


@pytest.mark.parametrize("case", case_names())
def test_flags_match_pre_recipe_importer_bytes(case: str, tmp_path: Path) -> None:
    """Flags now run through a Recipe; output equals the pre-recipe importer's."""

    got = run_case(case, tmp_path)
    assert got["files"] == GOLDEN[case]["files"]
    assert got["records"] == GOLDEN[case]["records"]


@pytest.mark.parametrize("case", case_names())
def test_explicit_recipe_matches_flags_byte_for_byte(case: str, tmp_path: Path) -> None:
    flag_name, setting_name = case.split("/")
    sources = build_sources(tmp_path / "src")
    settings = IMPORT_SETTINGS[setting_name]
    recipe = Recipe.from_flags(**FLAG_SETS[flag_name])

    by_flags = import_samples(
        sources, _pool(tmp_path / "flags"), **FLAG_SETS[flag_name], **settings
    )
    by_recipe = import_samples(
        sources, _pool(tmp_path / "recipe"), recipe=recipe, **settings
    )
    by_json = import_samples(
        sources,
        _pool(tmp_path / "json"),
        recipe=Recipe.from_json(recipe.to_json()),
        **settings,
    )

    for other in (by_recipe, by_json):
        assert [s.pool_path.name for s in other.samples] == [
            s.pool_path.name for s in by_flags.samples
        ]
        for left, right in zip(by_flags.samples, other.samples, strict=True):
            assert left.pool_path.read_bytes() == right.pool_path.read_bytes()
            assert left.processing == right.processing
            assert left.byte_copied == right.byte_copied
            assert left.gain == right.gain


def test_empty_recipe_is_default_import(tmp_path: Path) -> None:
    sources = build_sources(tmp_path / "src")
    default = import_samples(sources, _pool(tmp_path / "a"), dither_seed=0)
    empty = import_samples(
        sources, _pool(tmp_path / "b"), dither_seed=0, recipe=Recipe()
    )
    for left, right in zip(default.samples, empty.samples, strict=True):
        assert left.pool_path.read_bytes() == right.pool_path.read_bytes()
        assert left.processing == right.processing


def test_native_wav_is_still_byte_copied_with_report_only_recipe(tmp_path: Path) -> None:
    sources = build_sources(tmp_path / "src")
    kick = sources[0]
    recipe = Recipe((LeadingSilenceOp(), ShortNamesOp()))
    assert not recipe.mutates_audio
    result = import_samples([kick], _pool(tmp_path), recipe=recipe)
    sample = result.samples[0]
    assert sample.byte_copied
    assert sample.pool_path.read_bytes() == kick.read_bytes()
    assert sample.processing.report_leading_silence
    assert sample.processing.short_names


def test_recipe_and_flags_together_are_refused(tmp_path: Path) -> None:
    sources = build_sources(tmp_path / "src")
    with pytest.raises(ValueError, match="either recipe or"):
        import_samples(
            sources, _pool(tmp_path), recipe=Recipe(), trim_tail=True
        )
    assert not _pool(tmp_path).exists()


def test_recipe_must_be_a_recipe(tmp_path: Path) -> None:
    sources = build_sources(tmp_path / "src")
    with pytest.raises(TypeError):
        import_samples(sources, _pool(tmp_path), recipe={"ops": []})  # type: ignore[arg-type]


def test_trim_leading_without_report_still_refused(tmp_path: Path) -> None:
    sources = build_sources(tmp_path / "src")
    with pytest.raises(ValueError, match="trim_leading requires report_leading_silence"):
        import_samples(sources, _pool(tmp_path), trim_leading=True)


def test_apply_is_pure_audio_in_audio_out() -> None:
    t = np.arange(22050) / 44100.0
    audio = 0.5 * np.exp(-t / 0.03) * np.sin(2 * np.pi * 100.0 * t)
    before = audio.copy()
    out, record = Recipe((TrimTailOp(),)).apply(
        audio.reshape(-1, 1), source_name="x.wav", pool_name="x.wav"
    )
    assert np.array_equal(audio, before)
    assert out.shape[0] == record.trim_frame
    assert record.trim_tail and record.source_name == "x.wav"


# --- flag mapping --------------------------------------------------------------


def test_from_flags_maps_each_flag_to_one_op_in_pipeline_order() -> None:
    recipe = Recipe.from_flags(
        short_names=True,
        fold_mono=True,
        trim_tail=True,
        report_leading_silence=True,
        trim_leading=True,
    )
    assert recipe.ops == (
        LeadingSilenceOp(trim=True),
        TrimTailOp(),
        FoldMonoOp(),
        ShortNamesOp(),
    )
    assert Recipe.from_flags() == Recipe()
    assert Recipe.from_flags(report_leading_silence=True).ops == (LeadingSilenceOp(),)


def test_from_flags_trim_leading_requires_report() -> None:
    with pytest.raises(RecipeError, match="trim_leading requires report_leading_silence"):
        Recipe.from_flags(trim_leading=True)


def test_mutates_audio_only_for_ops_that_rewrite_samples() -> None:
    assert not Recipe().mutates_audio
    assert not Recipe((LeadingSilenceOp(), ShortNamesOp())).mutates_audio
    assert Recipe((LeadingSilenceOp(trim=True),)).mutates_audio
    assert Recipe((TrimTailOp(),)).mutates_audio
    assert Recipe((FoldMonoOp(),)).mutates_audio


# --- validation ----------------------------------------------------------------


def _doc(*ops: dict) -> dict:
    return {"schema": SCHEMA, "version": VERSION, "ops": list(ops)}


def test_valid_document_parses() -> None:
    recipe = Recipe.from_dict(
        _doc({"op": "leading_silence", "trim": True}, {"op": "trim_tail"})
    )
    assert recipe.ops == (LeadingSilenceOp(trim=True), TrimTailOp())


def test_leading_silence_trim_defaults_to_false() -> None:
    assert Recipe.from_dict(_doc({"op": "leading_silence"})).ops == (LeadingSilenceOp(),)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ([], "JSON object"),
        ({"version": 1, "ops": []}, "missing key"),
        ({"schema": SCHEMA, "ops": []}, "missing key"),
        ({"schema": SCHEMA, "version": 1}, "missing key"),
        ({**_doc(), "extra": 1}, "unknown key"),
        ({**_doc(), "schema": "other"}, "schema must be"),
        ({**_doc(), "version": 2}, "unsupported recipe version"),
        ({**_doc(), "version": 0}, "unsupported recipe version"),
        ({**_doc(), "version": "1"}, "integer"),
        ({**_doc(), "version": True}, "integer"),
        ({**_doc(), "version": 1.0}, "integer"),
        ({**_doc(), "ops": {"op": "trim_tail"}}, "ops must be a list"),
        (_doc("trim_tail"), "must be a JSON object"),
        (_doc({}), "string 'op' name"),
        (_doc({"op": 3}), "string 'op' name"),
        (_doc({"op": "transient_shaper"}), "unknown op 'transient_shaper'"),
        (_doc({"op": "pitch_resampler"}), "unknown op 'pitch_resampler'"),
        (_doc({"op": "trim_tail", "fade_ms": 5}), "unknown parameter"),
        (_doc({"op": "fold_mono", "threshold": 0.9}), "unknown parameter"),
        (_doc({"op": "leading_silence", "trim": 1}), "must be a boolean"),
        (_doc({"op": "leading_silence", "trim": "yes"}), "must be a boolean"),
        (_doc({"op": "leading_silence", "trim": None}), "must be a boolean"),
        (_doc({"op": "trim_tail"}, {"op": "trim_tail"}), "duplicate op"),
        (_doc({"op": "trim_tail"}, {"op": "leading_silence"}), "out of order"),
        (_doc({"op": "short_names"}, {"op": "fold_mono"}), "out of order"),
    ],
)
def test_invalid_documents_are_refused(document: object, message: str) -> None:
    with pytest.raises(RecipeError, match=message):
        Recipe.from_dict(document)  # type: ignore[arg-type]


def test_recipe_error_is_a_value_error() -> None:
    assert issubclass(RecipeError, ValueError)


def test_constructor_validates_too() -> None:
    with pytest.raises(RecipeError, match="duplicate"):
        Recipe((TrimTailOp(), TrimTailOp()))
    with pytest.raises(RecipeError, match="out of order"):
        Recipe((FoldMonoOp(), TrimTailOp()))
    with pytest.raises(RecipeError, match="not a recipe op"):
        Recipe(("trim_tail",))  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="not a recipe op"):
        Recipe((object(),))  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="sequence"):
        Recipe("trim_tail")  # type: ignore[arg-type]
    with pytest.raises(RecipeError, match="boolean"):
        LeadingSilenceOp(trim=1)  # type: ignore[arg-type]


def test_constructor_accepts_a_list_and_freezes_it() -> None:
    recipe = Recipe([TrimTailOp(), FoldMonoOp()])  # type: ignore[arg-type]
    assert isinstance(recipe.ops, tuple)
    with pytest.raises(AttributeError):
        recipe.ops = ()  # type: ignore[misc]


# --- serialisation -------------------------------------------------------------


def test_canonical_json_is_stable() -> None:
    recipe = Recipe.from_flags(
        report_leading_silence=True, trim_leading=True, trim_tail=True
    )
    assert recipe.to_json() == (
        '{"ops":[{"op":"leading_silence","trim":true},{"op":"trim_tail"}],'
        '"schema":"ghostbreak.recipe","version":1}'
    )
    assert Recipe().to_json() == '{"ops":[],"schema":"ghostbreak.recipe","version":1}'


def test_json_roundtrip_for_every_flag_combination() -> None:
    for bits in range(32):
        recipe = Recipe.from_flags(
            trim_tail=bool(bits & 1),
            fold_mono=bool(bits & 2),
            report_leading_silence=bool(bits & 4),
            trim_leading=bool(bits & 8) and bool(bits & 4),
            short_names=bool(bits & 16),
        )
        assert Recipe.from_json(recipe.to_json()) == recipe
        assert Recipe.from_dict(recipe.to_dict()) == recipe
        assert Recipe.from_json(recipe.to_json()).to_json() == recipe.to_json()


def test_from_json_ignores_whitespace_and_key_order() -> None:
    text = """
    {
      "version": 1,
      "ops": [ {"trim": false, "op": "leading_silence"}, {"op": "short_names"} ],
      "schema": "ghostbreak.recipe"
    }
    """
    recipe = Recipe.from_json(text)
    assert recipe == Recipe((LeadingSilenceOp(), ShortNamesOp()))
    assert recipe.to_json() == Recipe.from_json(recipe.to_json()).to_json()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "invalid recipe JSON"),
        ("{", "invalid recipe JSON"),
        ("[]", "JSON object"),
        ('{"schema":"ghostbreak.recipe","schema":"x","version":1,"ops":[]}', "duplicate key"),
        (
            '{"schema":"ghostbreak.recipe","version":1,'
            '"ops":[{"op":"trim_tail","op":"fold_mono"}]}',
            "duplicate key",
        ),
    ],
)
def test_from_json_refuses_bad_text(text: str, message: str) -> None:
    with pytest.raises(RecipeError, match=message):
        Recipe.from_json(text)


def test_load_reads_a_recipe_file(tmp_path: Path) -> None:
    recipe = Recipe.from_flags(trim_tail=True, short_names=True)
    path = tmp_path / "recipe.json"
    path.write_text(recipe.to_json(), encoding="utf-8")
    assert Recipe.load(path) == recipe


def test_to_dict_is_json_serialisable_and_versioned() -> None:
    document = Recipe.from_flags(fold_mono=True).to_dict()
    assert document == {
        "schema": "ghostbreak.recipe",
        "version": 1,
        "ops": [{"op": "fold_mono"}],
    }
    assert json.loads(json.dumps(document)) == document
