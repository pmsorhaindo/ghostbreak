"""PatternDocument v1: round trips, identity and the exported JSON Schema."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

from ghostbreak.generator import STYLES, Break, generate_bank, groove_offsets
from ghostbreak.model import pattern_doc
from ghostbreak.model.pattern_doc import (
    SCHEMA_ID,
    Groove,
    PatternDocument,
    Provenance,
    Step,
    Track,
)
from ghostbreak.project.breakbeat import Hit, four_bar_break
from ghostbreak.project.card import _break_bank

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "pattern-document.v1.json"
SLOTS = {0: 1, 1: 2, 2: 3, 3: 4}

# Writer output for generate_bank(7, count=4) at 172 BPM, captured before the
# model package existed. Changing it means the writer changed.
GOLDEN_BANK_WITH_GROOVE = "1cf66f4c7d9f7a977bcd39f30c5c7a86032dcb60d84cc57a67870ae86d3ed2e6"
GOLDEN_BANK_NO_GROOVE = "2771c7dbce81059f11adf50c69652f192070eabc05d95c02ce74749d8858607c"


def _bank(seed: int = 7, count: int = 4) -> list[Break]:
    return generate_bank(seed, count=count)


def _offsets(patterns: list[Break], seed: int = 7) -> list[dict[tuple[int, int], int]]:
    return [
        groove_offsets(p, seed=seed, intensity=1.0, pattern_index=i)
        for i, p in enumerate(patterns)
    ]


def micro_has_offsets(micro: list[dict[tuple[int, int], int]]) -> bool:
    return any(offsets for offsets in micro)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _doc() -> PatternDocument:
    brk = _bank()[0]
    return PatternDocument.from_break(
        brk,
        groove_offsets(brk, seed=7, intensity=1.0),
        groove=Groove("generated", seed=7, intensity=1.0, pattern_index=0),
        provenance=Provenance("generate_bank", seed=7),
        meta={"name": "first"},
    )


class TestRoundTrip:
    @pytest.mark.parametrize("seed", range(6))
    def test_generated_breaks_are_lossless(self, seed: int) -> None:
        for brk in generate_bank(seed, count=16):
            assert PatternDocument.from_break(brk).to_break() == brk

    def test_every_style_is_covered(self) -> None:
        breaks = generate_bank(3, count=8)
        assert {b.style for b in breaks} == set(STYLES)
        for brk in breaks:
            assert PatternDocument.from_break(brk).to_break() == brk

    def test_survives_json(self) -> None:
        for brk in _bank(count=16):
            text = PatternDocument.from_break(brk).to_json()
            assert PatternDocument.from_json(text).to_break() == brk

    def test_milestone_break_keeps_its_track_major_order(self) -> None:
        brk = Break("DnB", 165, four_bar_break())
        assert list(brk.hits) != sorted(brk.hits, key=lambda h: (h.step, h.track))
        assert PatternDocument.from_break(brk).to_break() == brk

    def test_order_and_duplicate_hits_survive(self) -> None:
        hits = (Hit(2, 9, 50), Hit(0, 1, 100), Hit(0, 1, 90), Hit(2, 9, 20))
        brk = Break("house", 124, hits)
        assert PatternDocument.from_break(brk).to_break().hits == hits

    def test_empty_break(self) -> None:
        brk = Break("house", 124, ())
        assert PatternDocument.from_break(brk).to_break() == brk

    def test_offsets_come_back_out(self) -> None:
        brk = _bank()[1]
        offsets = groove_offsets(brk, seed=3, intensity=1.0, pattern_index=1)
        assert offsets
        doc = PatternDocument.from_break(brk, offsets)
        assert doc.offsets() == offsets
        assert PatternDocument.from_json(doc.to_json()).offsets() == offsets

    def test_offsets_are_checked(self) -> None:
        brk = _bank()[0]
        with pytest.raises(ValueError, match="no hit"):
            PatternDocument.from_break(brk, {(7, 1): 1})
        hit = brk.hits[0]
        with pytest.raises(ValueError):
            PatternDocument.from_break(brk, {(hit.track, hit.step): 24})

    def test_groove_source_follows_offsets(self) -> None:
        brk = _bank()[0]
        assert PatternDocument.from_break(brk).groove == Groove("none")
        offsets = groove_offsets(brk, seed=1)
        assert PatternDocument.from_break(brk, offsets).groove.source == "explicit"

    def test_to_break_refuses_to_drop_data(self) -> None:
        brk = _bank()[0]
        doc = PatternDocument.from_break(brk)
        first = doc.tracks[0].steps[0]
        for change in (
            {"trig_count": 2},
            {"sample_lock": 5},
            {"slice": 3},
            {"locks": {"filter": 10}},
        ):
            track = replace(doc.tracks[0], steps=(replace(first, **change),) + doc.tracks[0].steps[1:])
            with pytest.raises(ValueError, match="cannot hold"):
                replace(doc, tracks=(track,) + doc.tracks[1:]).to_break()

    def test_to_break_needs_64_steps(self) -> None:
        with pytest.raises(ValueError, match="64 steps"):
            replace(PatternDocument.from_break(Break("x", 1, (Hit(0, 1, 9),))), length=32).to_break()

    def test_from_break_rejects_other_types(self) -> None:
        with pytest.raises(TypeError):
            PatternDocument.from_break("nope")  # type: ignore[arg-type]


class TestGrooveTemplateId:
    def test_generated_documents_record_the_style_template_and_round_trip(self) -> None:
        from ghostbreak.generator import get_template
        from ghostbreak.model.generate import generate_pattern_bank

        docs = generate_pattern_bank(7, 8, groove_intensity=0.5)
        for doc in docs:
            assert doc.groove.template_id == get_template(doc.style).id
            payload = json.loads(doc.to_json())
            assert payload["groove"]["template_id"] == doc.style
            _validator().validate(payload)
            assert PatternDocument.from_json(doc.to_json()) == doc
        plain = generate_pattern_bank(7, 2)
        assert all(d.groove.template_id is None for d in plain)
        assert all("template_id" not in json.loads(d.to_json())["groove"] for d in plain)

    def test_template_id_is_part_of_identity_but_absent_ids_are_unchanged(self) -> None:
        base = _doc()
        assert base.groove.template_id is None
        tagged = replace(base, groove=Groove("generated", seed=1, template_id="house"))
        other = replace(base, groove=Groove("generated", seed=1, template_id="jungle"))
        assert len({tagged.id, other.id}) == 2
        assert PatternDocument.from_json(tagged.to_json()) == tagged

    def test_schema_accepts_null_and_rejects_empty_template_id(self) -> None:
        payload = json.loads(_doc().to_json())
        for value in ("house", None):
            payload["groove"]["template_id"] = value
            _validator().validate(payload)
        payload["groove"]["template_id"] = ""
        with pytest.raises(ValidationError):
            _validator().validate(payload)


class TestWriterOutput:
    def test_unchanged_golden_bytes(self) -> None:
        patterns = _bank()
        hits = [p.hits for p in patterns]
        micro = _offsets(patterns)
        assert micro_has_offsets(micro)
        opted_in = _break_bank(172, hits, SLOTS, micro=micro, micro_timing=True)
        assert _sha(opted_in) == GOLDEN_BANK_WITH_GROOVE
        plain = _break_bank(172, hits, SLOTS)
        assert _sha(plain) == GOLDEN_BANK_NO_GROOVE
        gated_off = _break_bank(172, hits, SLOTS, micro=micro)
        assert gated_off == plain

    @pytest.mark.parametrize("micro_timing", [False, True])
    def test_bank_from_documents_is_byte_identical(self, micro_timing: bool) -> None:
        patterns = _bank()
        micro = _offsets(patterns)
        original = _break_bank(
            172, [p.hits for p in patterns], SLOTS, micro=micro, micro_timing=micro_timing
        )

        docs = [
            PatternDocument.from_json(PatternDocument.from_break(p, m).to_json())
            for p, m in zip(patterns, micro)
        ]
        rebuilt = _break_bank(
            172,
            [d.to_break().hits for d in docs],
            SLOTS,
            micro=[d.offsets() for d in docs],
            micro_timing=micro_timing,
        )
        assert rebuilt == original
        golden = GOLDEN_BANK_WITH_GROOVE if micro_timing else GOLDEN_BANK_NO_GROOVE
        assert _sha(rebuilt) == golden

    def test_milestone_break_bank_is_byte_identical(self) -> None:
        brk = Break("jungle", 165, four_bar_break())
        doc = PatternDocument.from_json(PatternDocument.from_break(brk).to_json())
        slots = {0: 1, 1: 2, 2: 3}
        assert _break_bank(165, [doc.to_break().hits], slots) == _break_bank(
            165, [brk.hits], slots
        )

    def test_writer_modules_do_not_import_the_model(self) -> None:
        src = Path(pattern_doc.__file__).parents[1]
        for path in (src / "project").glob("*.py"):
            assert "ghostbreak.model" not in path.read_text(encoding="utf-8"), path.name


class TestIdentity:
    def test_id_is_sha256_of_canonical_json_without_id_and_meta(self) -> None:
        doc = _doc()
        payload = doc.to_dict()
        payload.pop("id")
        payload.pop("meta")
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        assert doc.id == hashlib.sha256(text.encode()).hexdigest()
        assert doc.canonical_json() == text
        assert len(doc.id) == 64

    def test_stable_across_serialisation(self) -> None:
        doc = _doc()
        for text in (doc.to_json(), doc.to_json(indent=2)):
            again = PatternDocument.from_json(text)
            assert again == doc
            assert again.id == doc.id
            assert PatternDocument.from_json(again.to_json()).id == doc.id
        assert PatternDocument.from_dict(json.loads(doc.to_json())).id == doc.id

    def test_serialisation_is_deterministic(self) -> None:
        assert _doc().to_json() == _doc().to_json()
        assert _doc().to_json(indent=2) == _doc().to_json(indent=2)

    def test_stable_across_processes_golden(self) -> None:
        # Pins the canonical form so every consumer hashes the same text.
        brk = Break("house", 124, (Hit(0, 1, 120), Hit(1, 5, 100)))
        doc = PatternDocument.from_break(brk)
        assert doc.canonical_json() == (
            '{"bpm_hint":124,"groove":{"intensity":null,"pattern_index":null,'
            '"seed":null,"source":"none"},"length":64,"provenance":{"generator":null,'
            '"parent_id":null,"seed":null},"schema":"ghostbreak.pattern/1",'
            '"style":"house","tracks":[{"index":0,"name":"kick","steps":[{"locks":{},'
            '"micro_ticks":0,"sample_lock":null,"seq":0,"slice":null,"step":1,'
            '"trig_count":1,"velocity":120}]},{"index":1,"name":"snare","steps":'
            '[{"locks":{},"micro_ticks":0,"sample_lock":null,"seq":1,"slice":null,'
            '"step":5,"trig_count":1,"velocity":100}]}]}'
        )
        assert doc.id == hashlib.sha256(doc.canonical_json().encode()).hexdigest()

    def test_ignores_meta(self) -> None:
        doc = _doc()
        for meta in ({}, {"name": "other"}, {"nested": {"a": [1, 2.5, None]}, "n": 1}):
            changed = replace(doc, meta=meta)
            assert changed.meta != doc.meta or meta == doc.meta
            assert changed.id == doc.id
            assert changed.to_dict()["id"] == doc.id
            assert PatternDocument.from_json(changed.to_json()).id == doc.id

    @pytest.mark.parametrize(
        "change",
        [
            lambda d: replace(d, style="house"),
            lambda d: replace(d, bpm_hint=d.bpm_hint + 1),
            lambda d: replace(d, groove=Groove("none")),
            lambda d: replace(d, provenance=Provenance("generate_bank", seed=8)),
            lambda d: replace(d, provenance=Provenance(parent_id="0" * 64)),
        ],
    )
    def test_changes_with_content(self, change) -> None:
        assert change(_doc()).id != _doc().id

    def test_changes_with_step_content(self) -> None:
        doc = _doc()
        first = doc.tracks[0].steps[0]
        for changed in (
            replace(first, velocity=(first.velocity + 1) % 128),
            replace(first, micro_ticks=first.micro_ticks + 1),
            replace(first, slice=2),
            replace(first, sample_lock=9),
            replace(first, trig_count=3),
            replace(first, locks={"x": 1}),
        ):
            track = replace(doc.tracks[0], steps=(changed,) + doc.tracks[0].steps[1:])
            assert replace(doc, tracks=(track,) + doc.tracks[1:]).id != doc.id

    def test_integral_floats_hash_like_integers(self) -> None:
        a = replace(_doc(), groove=Groove("generated", seed=7, intensity=1.0))
        b = replace(_doc(), groove=Groove("generated", seed=7, intensity=1))
        assert a.id == b.id
        assert '"intensity":1,' in a.to_json()

    def test_non_integral_float_survives(self) -> None:
        doc = replace(_doc(), groove=Groove("generated", seed=1, intensity=0.35))
        assert PatternDocument.from_json(doc.to_json()).groove.intensity == 0.35

    def test_distinct_breaks_have_distinct_ids(self) -> None:
        ids = {PatternDocument.from_break(b).id for b in generate_bank(5, count=16)}
        assert len(ids) == 16

    def test_stored_id_must_match(self) -> None:
        data = _doc().to_dict()
        data["id"] = "f" * 64
        with pytest.raises(ValueError, match="id does not match"):
            PatternDocument.from_dict(data)
        data["id"] = _doc().id
        data["style"] = "house"
        with pytest.raises(ValueError, match="id does not match"):
            PatternDocument.from_dict(data)

    def test_id_is_optional_on_input(self) -> None:
        data = _doc().to_dict()
        del data["id"]
        assert PatternDocument.from_dict(data).id == _doc().id


class TestModel:
    def test_frozen(self) -> None:
        doc = _doc()
        with pytest.raises(FrozenInstanceError):
            doc.style = "x"  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            doc.tracks[0].index = 5  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            doc.tracks[0].steps[0].velocity = 1  # type: ignore[misc]

    def test_meta_is_copied(self) -> None:
        meta = {"a": [1]}
        doc = replace(_doc(), meta=meta)
        meta["a"].append(2)
        assert doc.meta == {"a": [1]}

    def test_dict_round_trip(self) -> None:
        doc = _doc()
        assert PatternDocument.from_dict(doc.to_dict()) == doc
        assert doc.to_dict()["schema"] == SCHEMA_ID == "ghostbreak.pattern/1"

    def test_component_round_trips(self) -> None:
        step = Step(3, 90, 0, micro_ticks=-4, trig_count=2, sample_lock=7, slice=5, locks={"a": 1})
        assert Step.from_dict(step.to_dict()) == step
        track = Track(2, (step,), "hat")
        assert Track.from_dict(track.to_dict()) == track
        groove = Groove("generated", 1, 0.5, 3, "jungle")
        assert Groove.from_dict(groove.to_dict()) == groove
        assert groove.to_dict()["template_id"] == "jungle"
        assert "template_id" not in Groove("generated", 1, 0.5, 3).to_dict()
        prov = Provenance("g", 4, "a" * 64)
        assert Provenance.from_dict(prov.to_dict()) == prov

    def test_full_step_fields_round_trip_through_json(self) -> None:
        step = Step(3, 90, 0, micro_ticks=-4, trig_count=2, sample_lock=7, slice=5, locks={"a": 1})
        doc = PatternDocument("DnB", 172, (Track(0, (step,)),))
        assert PatternDocument.from_json(doc.to_json()) == doc

    @pytest.mark.parametrize(
        "make",
        [
            lambda: Step(0, 1, 0),
            lambda: Step(65, 1, 0),
            lambda: Step(1, 128, 0),
            lambda: Step(1, -1, 0),
            lambda: Step(1, 1, 0, micro_ticks=24),
            lambda: Step(1, 1, 0, micro_ticks=-24),
            lambda: Step(1, 1, 0, trig_count=0),
            lambda: Step(1, 1, 0, trig_count=9),
            lambda: Step(1, 1, 0, sample_lock=0),
            lambda: Step(1, 1, 0, sample_lock=129),
            lambda: Step(1, 1, 0, slice=0),
            lambda: Step(1, 1, 0, locks={"x": 128}),
            lambda: Step(1, 1, 0, locks={"": 1}),
            lambda: Track(8, ()),
            lambda: Track(-1, ()),
            lambda: Groove("sometimes"),
            lambda: Groove(intensity=1.5),
            lambda: Groove(template_id=""),
            lambda: Provenance(parent_id="XYZ"),
            lambda: PatternDocument("x", 0, ()),
            lambda: PatternDocument("x", 120, (), length=65),
            lambda: PatternDocument("x", 120, (Track(1, ()), Track(1, ()))),
            lambda: PatternDocument("x", 120, (Track(2, ()), Track(1, ()))),
            lambda: PatternDocument("x", 120, (Track(0, (Step(1, 1, 1),)),)),
            lambda: PatternDocument("x", 120, (Track(0, (Step(40, 1, 0),)),), length=32),
            lambda: PatternDocument("x", 120, (), meta={"a": float("nan")}),
        ],
    )
    def test_rejects_invalid_values(self, make) -> None:
        with pytest.raises(ValueError):
            make()

    @pytest.mark.parametrize(
        "make",
        [
            lambda: Step(True, 1, 0),
            lambda: Step(1, 1.0, 0),  # type: ignore[arg-type]
            lambda: Step(1, 1, 0, locks=[1]),  # type: ignore[arg-type]
            lambda: PatternDocument(1, 120, ()),  # type: ignore[arg-type]
            lambda: PatternDocument("x", 120, "abc"),  # type: ignore[arg-type]
            lambda: PatternDocument("x", 120, (), meta={1: 2}),
            lambda: PatternDocument("x", 120, (), meta={"a": object()}),
            lambda: Groove(seed=1.5),  # type: ignore[arg-type]
            lambda: Groove(template_id=3),  # type: ignore[arg-type]
        ],
    )
    def test_rejects_wrong_types(self, make) -> None:
        with pytest.raises(TypeError):
            make()

    def test_from_dict_rejects_bad_payloads(self) -> None:
        good = _doc().to_dict()
        for key, value in (
            ("schema", "ghostbreak.pattern/2"),
            ("extra", 1),
        ):
            bad = {**good, key: value}
            with pytest.raises(ValueError):
                PatternDocument.from_dict(bad)
        missing = {k: v for k, v in good.items() if k != "tracks"}
        with pytest.raises(ValueError, match="missing"):
            PatternDocument.from_dict(missing)

    def test_from_json_rejects_garbage(self) -> None:
        with pytest.raises(ValueError):
            PatternDocument.from_json("{")
        with pytest.raises(ValueError):
            PatternDocument.from_json('{"schema": NaN}')
        with pytest.raises(TypeError):
            PatternDocument.from_json("[]")


class TestHardening:
    def test_locks_and_meta_are_read_only(self) -> None:
        step = Step(1, 1, 0, locks={"x": 1})
        before = PatternDocument("a", 1, (Track(0, (step,)),)).id
        with pytest.raises(TypeError):
            step.locks["x"] = 2  # type: ignore[index]
        with pytest.raises(TypeError):
            _doc().meta["name"] = "other"  # type: ignore[index]
        assert PatternDocument("a", 1, (Track(0, (step,)),)).id == before

    def test_conflicting_offsets_raise(self) -> None:
        doc = PatternDocument(
            "a", 1, (Track(0, (Step(1, 9, 0, micro_ticks=2), Step(1, 8, 1, micro_ticks=3))),)
        )
        with pytest.raises(ValueError, match="conflicting"):
            doc.offsets()

    def test_agreeing_duplicate_offsets_are_fine(self) -> None:
        doc = PatternDocument(
            "a", 1, (Track(0, (Step(1, 9, 0, micro_ticks=2), Step(1, 8, 1, micro_ticks=2))),)
        )
        assert doc.offsets() == {(0, 1): 2}

    def test_schema_documents_the_rules_it_cannot_express(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text())
        assert "Consumers that only run JSON Schema" in schema["description"]
        payload = json.loads(_doc().to_json())
        payload["tracks"][0]["steps"][0]["seq"] = 999
        _validator().validate(payload)
        with pytest.raises(ValueError):
            PatternDocument.from_dict(payload)


class TestSchema:
    def test_committed_schema_is_fresh(self) -> None:
        assert SCHEMA_PATH.is_file()
        assert pattern_doc.schema_is_current(SCHEMA_PATH)
        assert SCHEMA_PATH.read_bytes() == pattern_doc.schema_text().encode()
        assert json.loads(SCHEMA_PATH.read_text()) == pattern_doc.pattern_json_schema()

    def test_default_path_is_the_committed_file(self) -> None:
        assert pattern_doc.DEFAULT_SCHEMA_PATH == SCHEMA_PATH

    def test_export_is_deterministic_and_detects_drift(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "schema.json"
        assert not pattern_doc.schema_is_current(target)
        assert pattern_doc.export_schema(target) == target
        first = target.read_bytes()
        assert first == SCHEMA_PATH.read_bytes()
        assert first.endswith(b"\n") and b"\r" not in first
        pattern_doc.export_schema(target)
        assert target.read_bytes() == first
        assert pattern_doc.schema_is_current(target)
        target.write_bytes(first.replace(b"PatternDocument v1", b"Stale"))
        assert not pattern_doc.schema_is_current(target)

    def test_cli_check_and_write(self, tmp_path: Path, capsys) -> None:
        assert pattern_doc.main(["--check"]) == 0
        target = tmp_path / "s.json"
        assert pattern_doc.main(["--check", "--path", str(target)]) == 1
        assert "stale" in capsys.readouterr().err
        assert pattern_doc.main(["--path", str(target)]) == 0
        assert pattern_doc.main(["--check", "--path", str(target)]) == 0

    def test_schema_is_a_valid_draft_2020_12_document(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text())
        Draft202012Validator.check_schema(schema)
        assert schema["properties"]["schema"] == {"const": SCHEMA_ID}

    def test_serialised_documents_validate(self) -> None:
        validator = _validator()
        for brk in generate_bank(2, count=16):
            offsets = groove_offsets(brk, seed=2, intensity=0.5)
            doc = PatternDocument.from_break(brk, offsets, meta={"note": "x", "n": [1]})
            validator.validate(json.loads(doc.to_json()))
            validator.validate(json.loads(doc.to_json(indent=2)))
        validator.validate(json.loads(_doc().to_json()))
        validator.validate(json.loads(PatternDocument.from_break(Break("x", 1, ())).to_json()))

    def test_rich_document_validates(self) -> None:
        step = Step(3, 90, 0, micro_ticks=-4, trig_count=2, sample_lock=7, slice=5, locks={"a": 1})
        doc = PatternDocument(
            "DnB",
            172,
            (Track(0, (step,), "kick"),),
            groove=Groove("generated", 1, 0.35, 0),
            provenance=Provenance("g", 4, "a" * 64),
            meta={"x": 1},
        )
        _validator().validate(json.loads(doc.to_json()))

    def test_minimal_input_validates_and_loads(self) -> None:
        payload = {"schema": SCHEMA_ID, "style": "x", "bpm_hint": 120, "tracks": []}
        _validator().validate(payload)
        assert PatternDocument.from_dict(payload).tracks == ()

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda d: d.update(schema="ghostbreak.pattern/2"),
            lambda d: d.pop("tracks"),
            lambda d: d.update(extra=1),
            lambda d: d.update(id="XYZ"),
            lambda d: d.update(bpm_hint=0),
            lambda d: d.update(length=65),
            lambda d: d["tracks"][0].update(index=8),
            lambda d: d["tracks"][0].update(extra=1),
            lambda d: d["tracks"][0]["steps"][0].update(velocity=128),
            lambda d: d["tracks"][0]["steps"][0].update(step=0),
            lambda d: d["tracks"][0]["steps"][0].update(micro_ticks=24),
            lambda d: d["tracks"][0]["steps"][0].update(trig_count=9),
            lambda d: d["tracks"][0]["steps"][0].update(sample_lock=129),
            lambda d: d["tracks"][0]["steps"][0].update(slice=0),
            lambda d: d["tracks"][0]["steps"][0].update(locks={"a": 200}),
            lambda d: d["tracks"][0]["steps"][0].pop("seq"),
            lambda d: d["groove"].update(source="other"),
            lambda d: d["groove"].update(intensity=2),
            lambda d: d["provenance"].update(parent_id="abc"),
            lambda d: d.update(meta=[]),
        ],
    )
    def test_schema_and_loader_both_reject_schema_level_violations(self, mutate) -> None:
        payload = copy.deepcopy(json.loads(_doc().to_json()))
        mutate(payload)
        with pytest.raises(ValidationError):
            _validator().validate(payload)
        with pytest.raises((ValueError, TypeError)):
            PatternDocument.from_dict(payload)
