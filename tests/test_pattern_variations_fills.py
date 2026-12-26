"""Trig conditions, native fills and variation families (#149)."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from ghostbreak.generator import generate_bank
from ghostbreak.generator.fills import FILL_BAR, FILLS, GENRE_FILLS, add_fill
from ghostbreak.generator.variations import (
    FEELS,
    GENRES,
    PROGRESSIONS,
    STYLE_BY_GENRE,
    generate_family,
    resolve_genre,
)
from ghostbreak.model.pattern_doc import PatternDocument, Step, Track, pattern_json_schema
from ghostbreak.patterns.features import pattern_feature_dict

# Ids computed on main before trig_condition existed.
LEGACY_IDS = json.loads(
    (Path(__file__).parent / "fixtures" / "pattern_ids_before_trig_condition.json").read_text()
)
ALL_FEELS = [(genre, sub) for genre, subs in FEELS.items() for sub in subs]


def _doc(*steps: Step, track: int = 0, length: int = 64) -> PatternDocument:
    return PatternDocument("house", 120, (Track(track, steps),), length=length)


def _trigs(doc: PatternDocument) -> dict[tuple[int, int], Step]:
    return {(track.index, step.step): step for track in doc.tracks for step in track.steps}


def _playing(doc: PatternDocument, fill: bool = False) -> set[tuple[int, int]]:
    return {key for key, step in _trigs(doc).items() if step.plays(fill=fill)}


class TestTrigCondition:
    def test_existing_documents_keep_their_ids(self) -> None:
        for seed, expected in LEGACY_IDS.items():
            docs = [PatternDocument.from_break(b) for b in generate_bank(int(seed), count=4)]
            assert [doc.id for doc in docs] == expected
            assert all("trig_condition" not in doc.canonical_json() for doc in docs)

    def test_unset_and_null_are_the_same_document(self) -> None:
        plain = _doc(Step(1, 100, 0))
        data = plain.to_dict()
        data["tracks"][0]["steps"][0]["trig_condition"] = None
        assert PatternDocument.from_dict(data) == plain

    @pytest.mark.parametrize(
        "token",
        ["FILL", "!FILL", "PRE", "!PRE", "NEI", "!NEI", "1ST", "!1ST", "1%", "50%", "99%", "1:2", "4:7", "8:8"],
    )
    def test_condition_round_trips_and_changes_the_id(self, token: str) -> None:
        doc = _doc(Step(1, 100, 0, trig_condition=token))
        assert PatternDocument.from_json(doc.to_json()) == doc
        assert doc.id != _doc(Step(1, 100, 0)).id
        Draft202012Validator(pattern_json_schema()).validate(doc.to_dict())

    @pytest.mark.parametrize(
        "token", ["", "fill", "FILL ", "FILL\n", "!!FILL", "!50%", "0%", "100%", "3:2", "1:1", "1:9", "2ND"]
    )
    def test_unknown_tokens_are_rejected(self, token: str) -> None:
        with pytest.raises(ValueError, match="trig_condition"):
            Step(1, 100, 0, trig_condition=token)

    def test_non_string_is_a_type_error(self) -> None:
        with pytest.raises(TypeError):
            Step(1, 100, 0, trig_condition=True)  # type: ignore[arg-type]

    def test_a_break_refuses_to_drop_it(self) -> None:
        with pytest.raises(ValueError, match="cannot hold trig_condition"):
            _doc(Step(1, 100, 0, trig_condition="FILL")).to_break()

    def test_features_describe_the_pattern_outside_fill_mode(self) -> None:
        plain = _doc(Step(1, 100, 0), Step(9, 90, 1))
        filled = _doc(
            Step(1, 100, 0), Step(9, 90, 1, trig_condition="!FILL"), Step(11, 120, 2, trig_condition="FILL")
        )
        assert pattern_feature_dict(filled) == pattern_feature_dict(plain)


class TestFills:
    @pytest.mark.parametrize("kind", sorted(FILLS))
    @pytest.mark.parametrize("seed", range(5))
    def test_fill_swaps_without_touching_other_hits(self, kind: str, seed: int) -> None:
        base = {(h.track, h.step): h.velocity for h in generate_bank(seed, count=1)[0].hits}
        hits, conditions = add_fill(base, kind, random.Random(seed))
        assert {"FILL", "!FILL"} <= set(conditions.values())
        added = {key for key, value in conditions.items() if value == "FILL"}
        assert {key: v for key, v in hits.items() if key not in added} == base
        assert not added & set(base)
        assert all(step >= FILL_BAR for _, step in conditions)

    def test_a_sparse_bar_still_has_something_to_swap(self) -> None:
        for kind in FILLS:
            _, conditions = add_fill({(1, 61): 100}, kind, random.Random(0))
            assert conditions[1, 61] == "!FILL"

    def test_kick_dropout_without_late_kicks_keeps_its_hat_build(self) -> None:
        # No kick in bar 4, so the kick mute finds nothing and another hit must drop out.
        base = {(0, 1): 110, (2, 51): 80, (2, 59): 80, (2, 63): 80, (3, 58): 70, (1, 61): 100}
        hits, conditions = add_fill(base, "kick-dropout", random.Random(0))
        in_fill = {step for track, step in hits if track == 2 and conditions.get((2, step)) != "!FILL"}
        assert set(range(57, 65)) <= in_fill
        assert "!FILL" in conditions.values()

    def test_fill_that_needs_every_late_hit_makes_room_earlier_in_the_bar(self) -> None:
        base = {(2, 59): 80, (2, 63): 80, (3, 52): 70}
        _, conditions = add_fill(base, "kick-dropout", random.Random(0))
        assert {key for key, value in conditions.items() if value == "!FILL"} == {(3, 52)}

    def test_unknown_kind(self) -> None:
        with pytest.raises(ValueError, match="fill must be"):
            add_fill({}, "nope", random.Random(0))


class TestFamilies:
    @pytest.mark.parametrize("genre,subgenre", ALL_FEELS)
    @pytest.mark.parametrize("count", [2, 4, 8])
    def test_every_member_is_a_playable_bank_pattern(
        self, genre: str, subgenre: str | None, count: int
    ) -> None:
        for seed in range(4):
            family = generate_family(genre, subgenre=subgenre, seed=seed, count=count)
            rhythms = set()
            for doc in family.patterns:
                assert (doc.style, doc.bpm_hint, doc.length) == (STYLE_BY_GENRE[genre], family.bpm, 64)
                trigs = _trigs(doc)
                assert len(trigs) == sum(len(track.steps) for track in doc.tracks)
                assert {"FILL", "!FILL"} <= {s.trig_condition for s in trigs.values()}
                for fill in (False, True):
                    assert {0, 1, 2} <= {track for track, _ in _playing(doc, fill)}
                rhythms.add(frozenset(_playing(doc)))
            assert len(rhythms) == count

    @pytest.mark.parametrize(
        "genre,subgenre", [feel for feel in ALL_FEELS if feel[0] in ("techno", "house")]
    )
    @pytest.mark.parametrize("count", [7, 8])
    def test_breakdown_hat_build_has_no_holes_in_fill_mode(
        self, genre: str, subgenre: str | None, count: int
    ) -> None:
        for seed in range(8):
            family = generate_family(genre, subgenre=subgenre, seed=seed, count=count)
            doc = next(d for d in family.patterns if d.meta["variation_role"] == "breakdown")
            assert doc.meta["fill"] == "kick-dropout"
            assert {(2, step) for step in range(57, 65)} <= _playing(doc, fill=True)
            assert "!FILL" in {step.trig_condition for step in _trigs(doc).values()}

    def test_naming_and_order(self) -> None:
        family = generate_family("jungle", subgenre="darkside", seed=5, name="NIGHT")
        metas = [doc.meta for doc in family.patterns]
        assert [m["name"] for m in metas] == ["NIGHT_A", "NIGHT_B", "NIGHT_C", "NIGHT_D"]
        assert [m["bank_order_hint"] for m in metas] == [0, 1, 2, 3]
        assert [m["variation_role"] for m in metas] == ["stripped", "core", "busy", "turnaround"]
        assert {m["family_id"] for m in metas} == {family.family_id}
        assert {(m["genre"], m["subgenre"]) for m in metas} == {("jungle", "darkside")}

    @pytest.mark.parametrize("genre", GENRES)
    def test_members_share_a_groove_and_progress(self, genre: str) -> None:
        family = generate_family(genre, seed=11, count=5)
        by_role = {doc.meta["variation_role"]: _playing(doc) for doc in family.patterns}
        assert by_role["stripped"] < by_role["core"] < by_role["percussive"] < by_role["busy"]
        first_bars = {key for key in by_role["core"] if key[1] < FILL_BAR}
        assert first_bars == {key for key in by_role["turnaround"] if key[1] < FILL_BAR}
        core = next(doc for doc in family.patterns if doc.meta["variation_role"] == "core")
        assert core.provenance.parent_id is None
        assert all(
            doc.provenance.parent_id == core.id for doc in family.patterns if doc is not core
        )

    def test_deterministic_and_distinct(self) -> None:
        first = generate_family("techno", seed=3)
        assert generate_family("techno", seed=3) == first
        ids = {doc.id for doc in first.patterns}
        for other in (
            generate_family("techno", seed=4),
            generate_family("techno", seed=3, name="OTHER"),
            generate_family("techno", seed=3, count=5),
        ):
            assert other.family_id != first.family_id
            assert not ids & {doc.id for doc in other.patterns}

    def test_groove_and_tempo_options(self) -> None:
        family = generate_family("house", seed=1, bpm=126, groove_intensity=1.0)
        assert family.bpm == 126
        assert all(doc.offsets() for doc in family.patterns)
        assert {doc.groove.template_id for doc in family.patterns} == {"house"}

    def test_genre_names(self) -> None:
        assert resolve_genre("DnB", "Jump-Up") == ("dnb", "jump_up")
        assert resolve_genre("groovier techno") == ("techno", None)
        assert resolve_genre("Drum and Bass") == ("dnb", None)
        assert set(GENRE_FILLS) == set(GENRES)
        assert all(len(roles) == n and roles[-1] == "turnaround" for n, roles in PROGRESSIONS.items())

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"genre": "polka"},
            {"genre": "dnb", "subgenre": "deep"},
            {"genre": "dnb", "count": 1},
            {"genre": "dnb", "count": 9},
            {"genre": "dnb", "seed": -1},
            {"genre": "dnb", "bpm": 10},
            {"genre": "dnb", "name": "../up"},
            {"genre": "dnb", "groove_intensity": 2},
            {"genre": "dnb", "groove_intensity": float("nan")},
        ],
    )
    def test_bad_arguments(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            generate_family(**kwargs)


def test_canonical_json_is_what_the_id_hashes() -> None:
    doc = generate_family("dnb", seed=0).patterns[0]
    assert '"trig_condition":"!FILL"' in doc.canonical_json()
    assert doc.id == hashlib.sha256(doc.canonical_json().encode()).hexdigest()
    assert replace(doc, meta={}).id == doc.id
