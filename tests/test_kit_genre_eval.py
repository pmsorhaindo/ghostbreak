"""Genre-fit evaluation, kit ratings and learned generation (#148)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghostbreak.appdata import UnsafePath
from ghostbreak.kits import evaluate
from ghostbreak.kits.evaluate import (
    RatedKit,
    compare_genres,
    evaluate_kit,
    feature_vector,
    latest_ratings,
    learn_genre,
    load_preference,
    rate_kit,
    scan_ratings,
    score_progress,
)
from ghostbreak.kits.manifest import CORE_ROLES
from ghostbreak.kits.preferences import default_prior, feature_keys, preference_score
from ghostbreak.kits.solve import _rows_feature_vector, style_fit_score
from ghostbreak.kits.store import delete_kit, generate_kits, list_kits
from ghostbreak.kits.subgenres import all_targets, resolve_target
from ghostbreak.samples.features import CALIBRATION_FIELDS
from ghostbreak.samples.sources import (
    SampleSource,
    load_calibration,
    save_sources,
    scan_sources,
)
from kit_library import VOICE_FOLDERS, family_of, scanned, snapshot, write_voice

# Library anchors at 0.25 / 0.5 / 0.75 for every descriptor, so a raw value of
# 0.3 is the 30th percentile. Descriptors are unit-free here.
CALIBRATION = {
    "calibration_version": 1,
    "roles": {
        role: {name: {"p25": 0.25, "p50": 0.5, "p75": 0.75} for name in CALIBRATION_FIELDS}
        for role in CORE_ROLES
    },
}


def _row(percentiles: dict[str, float], default: float = 50.0) -> dict[str, Any]:
    timbre, envelope = {}, {}
    for name in CALIBRATION_FIELDS:
        block = envelope if name.startswith("decay_") else timbre
        block[name] = percentiles.get(name, default) / 100.0
    return {"timbre": timbre, "envelope": envelope}


def _ideal(target, position: float = 0.5) -> dict[str, dict[str, Any]]:
    """A kit in the middle of every one of ``target``'s ranges."""

    return {
        role: _row(
            {
                name: spec["lo"] + position * (spec["hi"] - spec["lo"])
                for name, spec in fields.items()
            }
        )
        for role, fields in target.preset.targets.items()
    }


def _opposite(target) -> dict[str, dict[str, Any]]:
    return {
        role: _row(
            {
                name: 0.0 if spec["lo"] + spec["hi"] > 100 else 100.0
                for name, spec in fields.items()
            }
        )
        for role, fields in target.preset.targets.items()
    }


class TestEvaluate:
    @pytest.mark.parametrize("target", all_targets(), ids=lambda target: target.key)
    def test_ideal_kit_beats_opposite(self, target) -> None:
        good = evaluate_kit(_ideal(target), target, CALIBRATION)
        bad = evaluate_kit(_opposite(target), target, CALIBRATION)
        assert good.components["role_fit"] == 100.0
        assert good.score > bad.score + 25
        assert 0 <= bad.score < good.score <= 100
        assert not [text for text in good.warnings if "library percentile" in text]
        assert [text for text in bad.warnings if "library percentile" in text]

    @pytest.mark.parametrize("target", all_targets(), ids=lambda target: target.key)
    def test_ideal_kit_scores_best_on_its_own_target(self, target) -> None:
        ranked = compare_genres(_ideal(target), CALIBRATION)
        assert len(ranked) == len(all_targets())
        scores = [entry["score"] for entry in ranked]
        assert scores == sorted(scores, reverse=True)
        own = next(
            entry
            for entry in ranked
            if (entry["genre"], entry["subgenre"]) == (target.genre, target.subgenre)
        )
        assert own["score"] == scores[0]
        # Neighbours with overlapping ranges may tie (minimal techno and minimal
        # house), but a target must not be indistinguishable from many.
        tied = [e for e in ranked if e["subgenre"] and e["score"] == own["score"] and e is not own]
        assert len(tied) <= 2, tied

    def test_is_deterministic_json_and_order_free(self) -> None:
        target = resolve_target("jungle", "darkside")
        rows = _ideal(target, 0.9)
        first = evaluate_kit(rows, target, CALIBRATION).to_dict()
        shuffled = dict(reversed(list(rows.items())))
        assert evaluate_kit(shuffled, target, CALIBRATION).to_dict() == first
        assert json.loads(json.dumps(first, allow_nan=False)) == first
        assert set(first["components"]) == {
            "role_fit", "spectral_balance", "envelope_punch", "cohesion", "masking",
        }  # fmt: skip

    def test_warning_says_what_is_wrong(self) -> None:
        target = resolve_target("dnb", "neurofunk")
        rows = _ideal(target)
        rows["snare"]["envelope"]["decay_20db_s"] = 0.95
        fit = evaluate_kit(rows, target, CALIBRATION)
        (warning,) = [text for text in fit.warnings if text.startswith("snare")]
        assert warning == (
            "snare: decay is longer than Neurofunk wants (library percentile 95, target 5–35)"
        )
        assert fit.roles["snare"]["score"] < fit.roles["kick"]["score"] == 100.0
        assert fit.components["envelope_punch"] < fit.components["spectral_balance"]
        assert "kick: sits well in the Neurofunk range" in fit.strengths

    def test_masking_and_cohesion_move_their_components(self) -> None:
        target = resolve_target("house")
        clean = _ideal(target)
        for role in ("snare", "perc"):
            clean[role]["timbre"].update(band_sub=0.0, band_body=0.0)
        muddy = json.loads(json.dumps(clean))
        muddy["snare"]["timbre"]["band_sub"] = 0.6
        muddy["perc"]["timbre"].update(band_sub=0.7, band_body=0.5)
        a, b = (evaluate_kit(rows, target, CALIBRATION) for rows in (clean, muddy))
        assert b.components["masking"] < a.components["masking"]
        assert any("below 90 Hz" in text for text in b.warnings)
        assert any("share the low end" in text for text in b.warnings)

        mixed = json.loads(json.dumps(clean))
        for index, role in enumerate(CORE_ROLES):
            mixed[role]["timbre"]["rolloff_95_hz"] = 0.5
            mixed[role]["envelope"]["tail_to_floor_s"] = [0.01, 1.0, 0.01, 3.0][index]
        c = evaluate_kit(mixed, target, CALIBRATION)
        assert c.components["cohesion"] < a.components["cohesion"]

    def test_partial_kits(self) -> None:
        target = resolve_target("house")
        rows = _ideal(target)
        del rows["perc"]
        fit = evaluate_kit(rows, target, CALIBRATION)
        assert "perc" not in fit.roles
        assert "perc: this kit has no percussion" in fit.warnings
        rows["hat"] = {"timbre": {}, "envelope": {}}
        fit = evaluate_kit(rows, target, CALIBRATION)
        assert fit.roles["hat"]["score"] is None
        for bad in ({}, {"open_hat": rows["kick"]}, {**rows, "cowbell": rows["kick"]}):
            with pytest.raises(ValueError):
                evaluate_kit(bad, target, CALIBRATION)
        with pytest.raises(ValueError, match="calibration"):
            evaluate_kit(rows, target, {"roles": {}})

    def test_variant_roles_count_less_than_core(self) -> None:
        target = resolve_target("house")
        ideal, wrong = _ideal(target), _opposite(target)
        core = evaluate_kit({**ideal, "kick": wrong["kick"]}, target, CALIBRATION)
        variant = evaluate_kit({**ideal, "alt_kick": wrong["kick"]}, target, CALIBRATION)
        assert core.components["role_fit"] < variant.components["role_fit"] < 100.0


TARGET = resolve_target("dnb", "liquid")


def _kit(name: str, level: float, target=TARGET) -> RatedKit:
    """A kit whose hats sit at library percentile ``level`` in brightness."""

    rows = _ideal(target)
    rows["hat"]["timbre"]["spectral_centroid_hz"] = level / 100.0
    return RatedKit(name, rows, target, 50.0)


# The floors are in Hz, dB and seconds; these unit-free descriptors have none.
@pytest.fixture()
def unit_scales(monkeypatch):
    monkeypatch.setattr(evaluate, "_SCALE_FLOORS", {n: 0.02 for n in CALIBRATION_FIELDS})


class TestRatings:
    def test_record_has_descriptors_and_no_paths(self, tmp_path) -> None:
        kit = _kit("a" * 64, 80)
        rate_kit(tmp_path, kit, TARGET, stars=5, context={"pattern_seed": 3, "tempo": 174})
        rate_kit(tmp_path, kit, TARGET, thumbs="down", against=_kit("b" * 64, 20), outcome="other")
        records, corrupt = scan_ratings(tmp_path)
        assert corrupt == 0
        assert [record["stars"] for record in records] == [5, None]
        assert records[0]["features"] == feature_vector(kit.rows)
        assert len(records[0]["features"]) == len(feature_keys())
        assert records[0]["context"] == {"pattern_seed": 3, "tempo": 174}
        assert records[1]["pair"]["outcome"] == "other"
        text = (tmp_path / "kit-learning/ratings.jsonl").read_text()
        assert "/" not in text
        assert latest_ratings(records)["a" * 64]["thumbs"] == "down"

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"stars": 0},
            {"stars": 6},
            {"stars": True},
            {"stars": 3, "thumbs": "up"},
            {"thumbs": "sideways"},
            {"outcome": "this"},
            {"against": _kit("b", 1)},
            {"against": _kit("b", 1), "outcome": "win"},
            {"against": _kit("a", 1), "outcome": "this"},
            {"stars": 3, "context": {"path": "x"}},
            {"stars": 3, "context": {"pattern_id": "a/b"}},
            {"stars": 3, "context": {"tempo": -1}},
        ],
    )
    def test_bad_ratings_are_not_written(self, tmp_path, options) -> None:
        with pytest.raises(ValueError):
            rate_kit(tmp_path, _kit("a", 50), TARGET, **options)
        assert list(tmp_path.iterdir()) == []

    def test_damaged_lines_are_counted_and_isolated(self, tmp_path) -> None:
        rate_kit(tmp_path, _kit("a", 50), TARGET, stars=4)
        path = tmp_path / "kit-learning/ratings.jsonl"
        good = path.read_text()
        wrong = json.loads(good)
        wrong["features"] = [1.0]
        with path.open("a") as handle:
            handle.write(json.dumps(wrong) + "\n[]\n" + good[:40])  # last write cut short
        rate_kit(tmp_path, _kit("b", 50), TARGET, stars=2)
        records, corrupt = scan_ratings(tmp_path)
        assert [record["kit_id"] for record in records] == ["a", "b"]
        assert corrupt == 3

    @pytest.mark.parametrize(
        "change",
        [
            {"genre": []},
            {"genre": {}},
            {"genre": "polka"},
            {"subgenre": []},
            {"subgenre": "deep"},
            {"subgenre": ...},
            {"generated_genre": ["dnb"]},
            {"generated_genre": ...},
            {"generated_subgenre": {}},
            {"fit_score": float("nan")},
            {"fit_score": float("inf")},
            {"fit_score": 10**400},
            {"fit_score": 100.5},
            {"fit_score": -1},
            {"fit_score": True},
            {"fit_score": "50"},
            {"fit_score": None},
            {"revision": -1},
            {"revision": 1.5},
            {"revision": True},
            {"stars": []},
            {"stars": True},
            {"stars": 4.0},
            {"stars": None},  # rates nothing
            {"thumbs": []},
            {"thumbs": "up"},  # as well as stars
            {"kit_id": 5},
            {"timestamp": None},
            {"context": []},
            {"features": {}},
            {"features": [10**400] * len(feature_keys())},
            {"pair": []},
            {"pair": {"kit_id": "b", "outcome": [], "features": []}},
        ],
        ids=repr,
    )
    def test_malformed_records_never_raise(self, tmp_path, change) -> None:
        rate_kit(tmp_path, _kit("a", 50), TARGET, stars=4)
        path = tmp_path / "kit-learning/ratings.jsonl"
        record = json.loads(path.read_text())
        assert evaluate._valid_record(record)
        record.update(change)
        record = {key: value for key, value in record.items() if value is not ...}
        assert evaluate._valid_record(record) is False
        with path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        rate_kit(tmp_path, _kit("b", 50), TARGET, stars=2)
        records, corrupt = scan_ratings(tmp_path)
        assert ([item["kit_id"] for item in records], corrupt) == (["a", "b"], 1)

    def test_deeply_nested_line_is_corrupt(self, tmp_path) -> None:
        rate_kit(tmp_path, _kit("a", 50), TARGET, stars=4)
        with (tmp_path / "kit-learning/ratings.jsonl").open("a") as handle:
            handle.write("[" * 200_000 + "\n")
        assert scan_ratings(tmp_path)[1] == 1

    @pytest.mark.parametrize(
        "name", ["synthetic.aiff", "Synthetic Kick.WAV", "hit.AiF", "a.aifc", "b.wave", "c.wav (1)"]
    )
    def test_audio_filenames_are_not_context(self, tmp_path, name) -> None:
        with pytest.raises(ValueError, match="pattern_id"):
            rate_kit(tmp_path, _kit("a", 50), TARGET, stars=3, context={"pattern_id": name})
        assert list(tmp_path.iterdir()) == []

    def test_ordinary_pattern_ids_are_kept(self, tmp_path) -> None:
        for name in ("dnb-174-003", "v1.2", "take.waves"):
            record = rate_kit(tmp_path, _kit("a", 50), TARGET, stars=3, context={"pattern_id": name})
            assert record["context"]["pattern_id"] == name

    def test_files_are_owner_only(self, tmp_path) -> None:
        folder = tmp_path / "app" / "kit-learning"
        folder.mkdir(parents=True)
        folder.chmod(0o755)
        (folder / "ratings.jsonl").touch(0o644)
        old = os.umask(0o022)
        try:
            rate_kit(tmp_path / "app", _kit("a", 50), TARGET, stars=4)
            learn_genre(tmp_path / "app", "dnb", CALIBRATION)
            rate_kit(tmp_path / "fresh", _kit("a", 50), TARGET, stars=4)
        finally:
            os.umask(old)
        for path in (folder, *folder.iterdir(), *(tmp_path / "fresh").rglob("*")):
            assert path.stat().st_mode & 0o077 == 0, path
        assert (tmp_path / "fresh").stat().st_mode & 0o077 == 0

    def test_linked_learning_folder_is_refused(self, tmp_path) -> None:
        app, outside = tmp_path / "app", tmp_path / "outside"
        rate_kit(outside, _kit("a", 50), TARGET, stars=4)
        learn_genre(outside, "dnb", CALIBRATION)
        app.mkdir()
        (app / "kit-learning").symlink_to(outside / "kit-learning")
        before = snapshot(outside)
        for call in (
            lambda: rate_kit(app, _kit("b", 50), TARGET, stars=4),
            lambda: scan_ratings(app),
            lambda: learn_genre(app, "dnb", CALIBRATION),
            lambda: load_preference(app, TARGET),
        ):
            with pytest.raises(UnsafePath):
                call()
        assert snapshot(outside) == before

    def test_linked_learning_files_are_refused(self, tmp_path) -> None:
        rate_kit(tmp_path, _kit("a", 50), TARGET, stars=4)
        learn_genre(tmp_path, "dnb", CALIBRATION)
        folder, outside = tmp_path / "kit-learning", tmp_path / "outside"
        outside.mkdir()
        for name in ("ratings.jsonl", "weights-dnb.json"):
            (folder / name).rename(outside / name)
            (folder / name).symlink_to(outside / name)
        before = snapshot(outside)
        with pytest.raises(UnsafePath):
            rate_kit(tmp_path, _kit("b", 50), TARGET, stars=4)
        with pytest.raises(UnsafePath):
            scan_ratings(tmp_path)
        with pytest.raises(UnsafePath):
            load_preference(tmp_path, TARGET)
        assert snapshot(outside) == before


@pytest.mark.usefixtures("unit_scales")
class TestLearn:
    def _rate_bright_hats(self, app: Path, target=TARGET) -> None:
        for index, level in enumerate((90, 85, 80, 20, 15, 10)):
            kit = _kit(f"k{target.key}{index}", level)
            rate_kit(app, kit, target, stars=5 if level > 50 else 1)

    def test_nothing_to_learn(self, tmp_path) -> None:
        assert learn_genre(tmp_path, "dnb", CALIBRATION) is None
        assert load_preference(tmp_path, TARGET) is None
        assert list(tmp_path.iterdir()) == []

    def test_ratings_move_the_right_weight(self, tmp_path) -> None:
        self._rate_bright_hats(tmp_path)
        result = learn_genre(tmp_path, "dnb", CALIBRATION)
        assert (result["revision"], result["changed"], result["ratings"]) == (1, True, 6)
        assert [fit["subgenre"] for fit in result["fits"]] == [None, "liquid"]
        for fit in result["fits"]:
            assert fit["top_weights"][0]["feature"] == "hat.spectral_centroid_hz"
            assert fit["top_weights"][0]["weight"] > 0
        learned = load_preference(tmp_path, TARGET)
        assert learned.subgenre == "liquid"
        bright, dull = _kit("x", 95).rows, _kit("y", 5).rows
        assert learned.probability(bright, CALIBRATION) > 0.6
        assert learned.probability(dull, CALIBRATION) < 0.4

    def test_one_rating_is_enough_to_lean(self, tmp_path) -> None:
        liked = _kit("a", 95)
        rate_kit(tmp_path, liked, TARGET, thumbs="up")
        learn_genre(tmp_path, "dnb", CALIBRATION)
        assert load_preference(tmp_path, TARGET).probability(liked.rows, CALIBRATION) > 0.5

    def test_pairs_teach_without_stars(self, tmp_path) -> None:
        a, b = _kit("a", 90), _kit("b", 10)
        rate_kit(tmp_path, a, TARGET, against=b, outcome="other")
        rate_kit(tmp_path, b, TARGET, against=a, outcome="this")
        learn_genre(tmp_path, "dnb", CALIBRATION)
        learned = load_preference(tmp_path, TARGET)
        assert learned.probability(b.rows, CALIBRATION) > learned.probability(a.rows, CALIBRATION)

    def test_re_rating_replaces(self, tmp_path) -> None:
        kit = _kit("a", 95)
        for stars in (1, 1, 5):
            rate_kit(tmp_path, kit, TARGET, stars=stars)
        result = learn_genre(tmp_path, "dnb", CALIBRATION)
        assert result["fits"][0]["sample_count"] == 1
        assert load_preference(tmp_path, TARGET).probability(kit.rows, CALIBRATION) > 0.5

    def test_revision_only_moves_with_new_evidence(self, tmp_path) -> None:
        self._rate_bright_hats(tmp_path)
        learn_genre(tmp_path, "dnb", CALIBRATION)
        before = (tmp_path / "kit-learning/weights-dnb.json").read_bytes()
        again = learn_genre(tmp_path, "dnb", CALIBRATION)
        assert (again["revision"], again["changed"]) == (1, False)
        assert (tmp_path / "kit-learning/weights-dnb.json").read_bytes() == before
        rate_kit(tmp_path, _kit("new", 60), TARGET, stars=5)
        assert learn_genre(tmp_path, "dnb", CALIBRATION)["revision"] == 2

    def test_genres_are_separate_and_siblings_share(self, tmp_path) -> None:
        self._rate_bright_hats(tmp_path)
        learn_genre(tmp_path, "dnb", CALIBRATION)
        assert load_preference(tmp_path, resolve_target("house", "deep")) is None
        sibling = load_preference(tmp_path, resolve_target("dnb", "roller"))
        assert sibling.subgenre is None
        assert sibling.probability(_kit("x", 95).rows, CALIBRATION) > 0.5

    def test_subgenre_can_disagree_with_its_genre(self, tmp_path) -> None:
        for sub in ("roller", "jump_up", "neurofunk"):
            self._rate_bright_hats(tmp_path, resolve_target("dnb", sub))
        for index, level in enumerate((90, 85, 80, 78, 22, 20, 15, 10) * 2):
            target = resolve_target("dnb", "minimal_deep")
            rate_kit(tmp_path, _kit(f"m{index}", level), target, stars=1 if level > 50 else 5)
        learn_genre(tmp_path, "dnb", CALIBRATION)
        bright = _kit("x", 95).rows
        roller = load_preference(tmp_path, resolve_target("dnb", "roller"))
        deep = load_preference(tmp_path, resolve_target("dnb", "minimal_deep"))
        assert roller.probability(bright, CALIBRATION) > 0.5
        assert deep.probability(bright, CALIBRATION) < 0.5

    def test_rescan_does_not_change_the_preference(self, tmp_path) -> None:
        self._rate_bright_hats(tmp_path)
        learn_genre(tmp_path, "dnb", CALIBRATION)
        learned = load_preference(tmp_path, TARGET)
        wider = json.loads(json.dumps(CALIBRATION))
        for fields in wider["roles"].values():
            for anchors in fields.values():
                anchors["p75"] = 1.75
        vector = _rows_feature_vector(_kit("x", 95).rows)
        scores = [
            preference_score(vector, learned.weights_for(cal), calibration=cal)
            for cal in (CALIBRATION, wider)
        ]
        assert scores[0] == pytest.approx(scores[1])

    def test_outliers_and_flat_libraries_stay_finite(self, tmp_path) -> None:
        flat = json.loads(json.dumps(CALIBRATION))
        for fields in flat["roles"].values():
            for anchors in fields.values():
                anchors.update(p25=0.5, p75=0.5)
        rate_kit(tmp_path, _kit("a", 10**6), TARGET, stars=5)
        rate_kit(tmp_path, _kit("b", 0), TARGET, stars=1)
        learn_genre(tmp_path, "dnb", flat)
        learned = load_preference(tmp_path, TARGET)
        assert np.all(np.isfinite(learned.weights))
        assert all(np.isfinite(value) for value in learned.weights_for(flat).values())

    def test_corrupt_weights_are_an_error(self, tmp_path) -> None:
        path = tmp_path / "kit-learning/weights-dnb.json"
        path.parent.mkdir()
        path.write_text("{}")
        with pytest.raises(ValueError):
            load_preference(tmp_path, TARGET)


def test_progress_counts_deleted_kits() -> None:
    def record(kit_id, revision, stars, fit):
        return {"genre": "dnb", "generated_genre": "dnb", "kit_id": kit_id,
                "revision": revision, "fit_score": fit,
                "stars": stars, "thumbs": None}  # fmt: skip

    progress = score_progress(
        [record("gone", 0, 2, 60.0), record("gone", 0, 1, 60.0), record("kept", 1, 5, 80.0)],
        [
            {"kit_id": "kept", "genre": "dnb", "revision": 1, "fit_score": 80.0},
            {"kit_id": "unrated", "genre": "dnb", "revision": 1, "fit_score": 70.0},
        ],
    )
    assert progress == {
        "dnb": [
            {"revision": 0, "kits": 1, "mean_fit": 60.0, "rated": 1, "mean_stars": 1.0},
            {"revision": 1, "kits": 2, "mean_fit": 75.0, "rated": 1, "mean_stars": 5.0},
        ]
    }


@pytest.mark.parametrize("again", [None, 5])
@pytest.mark.parametrize("deleted", [False, True])
def test_progress_separates_revisions_of_one_kit_id(tmp_path, deleted, again) -> None:
    """The same samples picked again after learning are a new generation."""

    root, app = tmp_path / "library", tmp_path / "app"
    for voice in ("kick", "snare", "closed_hat", "rim"):  # one choice, so one kit id
        write_voice(root / VOICE_FOLDERS[voice] / f"{voice}.wav", voice, 0, "bright-clean")
    save_sources([SampleSource(root, "L")], app)
    scan_sources(app)

    (first,) = generate_kits(app, "techno", "minimal").kits
    rate_kit(app, first.rated(), first.target, stars=2)
    assert learn_genre(app, "techno", load_calibration(app))["revision"] == 1
    delete_kit(app, first.id)
    (second,) = generate_kits(app, "techno", "minimal").kits
    assert (second.id, first.revision, second.revision) == (first.id, 0, 1)
    if again is not None:
        rate_kit(app, second.rated(), second.target, stars=again)
    if deleted:
        delete_kit(app, second.id)
    stored = [
        {"kit_id": k.id, "genre": k.target.genre, "revision": k.revision, "fit_score": k.fit_score}
        for k in list_kits(app)[0]
    ]

    def entry(kit, stars):
        return {
            "revision": kit.revision, "kits": 1, "mean_fit": round(kit.fit_score, 1),
            "rated": int(stars is not None), "mean_stars": stars,
        }  # fmt: skip

    expected = [entry(first, 2.0)]
    if again is not None or not deleted:  # an unrated deleted kit leaves no trace
        expected.append(entry(second, again))
    assert score_progress(scan_ratings(app)[0], stored) == {"techno": expected}


@pytest.mark.parametrize("deleted", [False, True])
def test_cross_genre_rating_keeps_its_provenance(tmp_path, deleted) -> None:
    """A House kit rated for DnB teaches DnB but is House's progress."""

    app, _, _ = scanned(tmp_path, 2)
    (kit,) = generate_kits(app, "house", "deep").kits
    dnb = resolve_target("dnb", "liquid")
    record = rate_kit(app, kit.rated(), dnb, stars=5)
    assert (record["genre"], record["subgenre"]) == ("dnb", "liquid")
    assert (record["generated_genre"], record["generated_subgenre"]) == ("house", "deep")
    assert record["fit_score"] == kit.fit_score

    if deleted:
        delete_kit(app, kit.id)
    stored = [
        {"kit_id": k.id, "genre": k.target.genre, "revision": k.revision, "fit_score": k.fit_score}
        for k in list_kits(app)[0]
    ]
    assert len(stored) == (0 if deleted else 1)
    entry = {"revision": 0, "kits": 1, "mean_fit": round(kit.fit_score, 1)}
    assert score_progress(scan_ratings(app)[0], stored) == {
        "house": [{**entry, "rated": 0, "mean_stars": None}]
    }
    rate_kit(app, kit.rated(), kit.target, stars=2)
    assert score_progress(scan_ratings(app)[0], stored) == {
        "house": [{**entry, "rated": 1, "mean_stars": 2.0}]
    }
    assert learn_genre(app, "dnb", load_calibration(app))["ratings"] == 1


def _flat(value: float) -> dict[str, Any]:
    flat = json.loads(json.dumps(CALIBRATION))
    for fields in flat["roles"].values():
        for anchors in fields.values():
            anchors.update(p25=value, p50=value, p75=value)
    return flat


def test_flat_calibration_is_neutral() -> None:
    """With no spread, every kit ranks as one at the median of a real library."""

    rows = {role: _row({}) for role in CORE_ROLES}
    for target in all_targets():
        flat = evaluate_kit(rows, target, _flat(0.5))
        median = evaluate_kit(rows, target, CALIBRATION)
        assert flat.to_dict() == median.to_dict()
        for role in flat.roles.values():
            assert {field["percentile"] for field in role["fields"].values()} == {50.0}
    assert compare_genres(rows, _flat(0.5)) == compare_genres(rows, CALIBRATION)
    # Nor does a value away from the only anchor count as high or low.
    fit = evaluate_kit({role: _row({}, 90) for role in CORE_ROLES}, TARGET, _flat(0.5))
    assert {f["percentile"] for r in fit.roles.values() for f in r["fields"].values()} == {50.0}


def test_one_sample_per_role(tmp_path) -> None:
    root = tmp_path / "library"
    for voice in ("kick", "snare", "closed_hat", "rim"):
        write_voice(root / VOICE_FOLDERS[voice] / f"{voice}.wav", voice, 0, "bright-clean")
    app = tmp_path / "app"
    save_sources([SampleSource(root, "L")], app)
    assert scan_sources(app).one_shots == dict.fromkeys(CORE_ROLES, 1)
    calibration = load_calibration(app)

    (kit,) = generate_kits(app, "techno", "minimal").kits
    fit = kit.document["evaluation"]
    core = [fit["roles"][role] for role in CORE_ROLES]
    assert {field["percentile"] for role in core for field in role["fields"].values()} == {50.0}

    def neutral(target) -> float:
        fits = [
            [1 - max(spec["lo"] - 50, 50 - spec["hi"], 0) / 50 for spec in fields.values()]
            for fields in target.preset.targets.values()
        ]
        return 100 * sum(sum(role) / len(role) for role in fits) / len(fits)

    rows = {role: kit.rows[role] for role in CORE_ROLES}
    for target in all_targets():
        evaluated = evaluate_kit(rows, target, calibration)
        assert evaluated.components["role_fit"] == pytest.approx(neutral(target), abs=0.1)
        for role in CORE_ROLES:  # generation ranks candidates by the same rule
            assert style_fit_score(rows[role], role, target.preset, calibration) == pytest.approx(
                evaluated.roles[role]["score"] / 100, abs=0.001
            )
    ranked = compare_genres(rows, calibration)
    by_key = {(t.genre, t.subgenre): neutral(t) for t in all_targets()}
    order = [by_key[entry["genre"], entry["subgenre"]] for entry in ranked]
    assert all(a >= b - 0.3 for a, b in zip(order, order[1:]))  # scores are rounded
    assert all(np.isfinite(entry["score"]) for entry in ranked)


@pytest.mark.parametrize("liked", ["dark-lofi", "bright-clean"])
def test_ratings_shift_later_generation(tmp_path, liked) -> None:
    """End to end on audio: like one production family, get more of it."""

    app, _, _ = scanned(tmp_path, 5)
    genre, subgenre = "techno", "minimal"

    def sample(seeds) -> tuple[float, float, set[str]]:
        kits = [generate_kits(app, genre, subgenre, seed=seed).kits[0] for seed in seeds]
        families = [
            family_of(kit.document["samples"][role]["source"]["path"])
            for kit in kits
            for role in CORE_ROLES
        ]
        fit = sum(kit.fit_score for kit in kits) / len(kits)
        return families.count(liked) / len(families), fit, {kit.id for kit in kits}

    held_out = range(100, 108)
    before, fit_before, ids = sample(held_out)
    for kit_id in ids:  # so the same seeds are generated afresh afterwards
        delete_kit(app, kit_id)

    # Training kits come from both families: vary the target, not the rating rule.
    for seed in range(4):
        for source in (("techno", "minimal"), ("techno", "hypnotic_dub"), ("jungle", None)):
            for kit in generate_kits(app, *source, seed=seed, count=3).kits:
                families = [
                    family_of(kit.document["samples"][role]["source"]["path"])
                    for role in CORE_ROLES
                ]
                stars = 1 + families.count(liked)
                rate_kit(app, kit.rated(), resolve_target(genre, subgenre), stars=stars)
    result = learn_genre(app, genre, load_calibration(app))
    assert result["revision"] == 1

    after, fit_after, ids = sample(held_out)
    assert after >= before
    if before < 0.5:  # room to improve: the folklore preset prefers the other family
        assert after > before + 0.25
    # Ratings tilt the choice without giving up the genre or all variety.
    assert fit_after > fit_before - 5
    assert len(ids) > 1
    revisions = {kit.revision for kit in list_kits(app)[0]}
    assert revisions == {0, 1}


def test_no_preference_means_zero_weights(tmp_path) -> None:
    app, _, _ = scanned(tmp_path, 1)
    (kit,) = generate_kits(app, "house").kits
    assert kit.document["learned"] is None
    assert kit.document["scores"]["preference"] == 0.0
    assert set(default_prior().values()) == {0.0}
