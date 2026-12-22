"""Pattern ratings schema, store, AuditionPair and BT fit for #104 F1-C (synthetic only)."""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.audition import ratings as kit_ratings
from ghostbreak.kits import preferences as kit_prefs
from ghostbreak.learning import bt
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import PatternDocument, Step, Track
from ghostbreak.patterns import ratings as pr
from ghostbreak.patterns.features import (
    PATTERN_CALIBRATION_VERSION,
    PATTERN_FEATURE_KEYS,
    PATTERN_FEATURE_SCHEMA_VERSION,
    PATTERN_FEATURE_SPACE,
    pattern_scales,
    standardised_pattern_difference,
    synthetic_corpus,
)
from ghostbreak.patterns.ratings import (
    AuditionPair,
    PatternRatingError,
    PatternRatingLogError,
    PatternRatingStore,
    append_pattern_rating,
    fit_pattern_preferences,
    observations_from_pairs,
    observations_from_records,
    read_pattern_ratings,
    scan_pattern_ratings,
    validate_pattern_rating,
)

TS = "2026-12-21T12:00:00+00:00"


def _doc(hits: dict[int, list[tuple[int, int]]], *, style: str = "test") -> PatternDocument:
    seq = 0
    tracks = []
    for index in sorted(hits):
        steps = []
        for step, velocity in hits[index]:
            steps.append(Step(step, velocity, seq))
            seq += 1
        tracks.append(Track(index, tuple(steps)))
    return PatternDocument(style, 120, tuple(tracks), length=16)


@pytest.fixture(scope="module")
def sparse() -> PatternDocument:
    return _doc({0: [(1, 110)], 1: [(5, 100), (13, 100)]})


@pytest.fixture(scope="module")
def busy() -> PatternDocument:
    return _doc(
        {
            0: [(1, 110), (7, 90), (11, 100)],
            1: [(5, 100), (8, 40), (13, 100)],
            2: [(s, 70) for s in range(1, 17, 2)],
        }
    )


def _pair(a: PatternDocument, b: PatternDocument, vote: str = "1", **kw) -> AuditionPair:
    kw.setdefault("timestamp", TS)
    return AuditionPair(a, b, vote, **kw)


# --- schema ----------------------------------------------------------------


def test_record_round_trips_through_validator_and_json(sparse, busy) -> None:
    pair = _pair(sparse, busy, "2", tags=("great", "stiff"), notes="the 4/4 one")
    record = pair.to_record()
    valid = validate_pattern_rating(record)
    assert valid["schema"] == pr.RATING_SCHEMA
    assert valid["space"] == "pattern"
    assert valid["pattern_a_id"] == sparse.id and valid["pattern_b_id"] == busy.id
    assert valid["feature_schema_version"] == PATTERN_FEATURE_SCHEMA_VERSION
    assert valid["calibration_version"] == PATTERN_CALIBRATION_VERSION
    assert validate_pattern_rating(valid) == valid
    assert validate_pattern_rating(json.loads(json.dumps(valid))) == valid

    back = AuditionPair.from_record(valid)
    assert back == pair
    assert back.pattern_a.id == sparse.id
    assert back.to_record() == valid


def test_snapshot_drops_meta_but_keeps_identity(sparse) -> None:
    named = replace(sparse, meta={"name": "secret name"})
    assert named.id == sparse.id
    snap = pr.snapshot_of(named)
    assert snap["meta"] == {}
    assert PatternDocument.from_dict(snap).id == sparse.id
    record = _pair(named, _doc({0: [(1, 100)]})).to_record()
    assert "secret name" not in json.dumps(record)


def test_optional_notes_default_to_none(sparse, busy) -> None:
    record = _pair(sparse, busy).to_record()
    del record["notes"]
    assert validate_pattern_rating(record)["notes"] is None


def test_outcome_resolves_play_order(sparse, busy) -> None:
    assert _pair(sparse, busy, "1").outcome == 1
    assert _pair(sparse, busy, "2").outcome == -1
    swapped = (busy.id, sparse.id)
    assert _pair(sparse, busy, "1", play_order=swapped).outcome == -1
    assert _pair(sparse, busy, "2", play_order=swapped).outcome == 1
    assert _pair(sparse, busy, "t").outcome == 0
    with pytest.raises(PatternRatingError, match="no outcome"):
        _ = _pair(sparse, busy, "x").outcome


@pytest.fixture
def good(sparse, busy) -> dict:
    return _pair(sparse, busy, "1").to_record()


def _bad(good: dict, **changes) -> dict:
    record = copy.deepcopy(good)
    for key, value in changes.items():
        if value is _DELETE:
            del record[key]
        else:
            record[key] = value
    return record


_DELETE = object()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"vote": "3"}, "vote must be one of"),
        ({"vote": 1}, "vote must be one of"),
        ({"vote": None}, "vote must be one of"),
        ({"space": "kit"}, "expected 'pattern'"),
        ({"space": _DELETE}, "expected 'pattern'"),
        ({"schema": "ghostbreak.pattern-rating/2"}, "unsupported schema"),
        ({"schema": _DELETE}, "missing"),
        ({"session_id": ""}, "session_id"),
        ({"session_id": "a/b"}, "path-like"),
        ({"timestamp": "yesterday"}, "ISO-8601"),
        ({"timestamp": "2026-12-21T12:00:00"}, "UTC offset"),
        ({"timestamp": 5}, "timestamp"),
        ({"pattern_a_id": "abc"}, "64-digit"),
        ({"pattern_a_id": "A" * 64}, "64-digit"),
        ({"pattern_b_id": "f" * 64}, "does not hash"),
        ({"play_order": "ab"}, "sequence"),
        ({"play_order": ["a"]}, "exactly two"),
        ({"play_order": ["0" * 64, "1" * 64]}, "some order"),
        ({"tags": "great"}, "sequence"),
        ({"tags": ["nonsense"]}, "unknown tag"),
        ({"tags": [3]}, "tags must be strings"),
        ({"notes": 3}, "notes"),
        ({"notes": "x" * (pr.MAX_NOTES_LENGTH + 1)}, "at most"),
        ({"feature_schema_version": -1}, "non-negative"),
        ({"feature_schema_version": True}, "integer"),
        ({"calibration_version": 1.0}, "integer"),
        ({"calibration_version": _DELETE}, "missing"),
        ({"surprise": 1}, "unknown keys"),
        ({"pattern_a": "nope"}, "PatternDocument object"),
        ({"pattern_a": {"schema": "ghostbreak.pattern/1"}}, "not a valid PatternDocument"),
    ],
)
def test_validator_rejects_malformed(good, changes, message) -> None:
    with pytest.raises(PatternRatingError, match=message):
        validate_pattern_rating(_bad(good, **changes))
    assert issubclass(PatternRatingError, ValueError)


def test_validator_rejects_non_mapping() -> None:
    with pytest.raises(PatternRatingError, match="mapping"):
        validate_pattern_rating([])  # type: ignore[arg-type]


def test_validator_rejects_identical_patterns(sparse) -> None:
    with pytest.raises(PatternRatingError, match="must differ"):
        _pair(sparse, sparse)


def test_validator_rejects_tampered_snapshot(good) -> None:
    tampered = copy.deepcopy(good)
    tampered["pattern_a"]["tracks"][0]["steps"][0]["velocity"] = 1
    tampered["pattern_a"].pop("id")
    with pytest.raises(PatternRatingError, match="does not hash"):
        validate_pattern_rating(tampered)
    tampered = copy.deepcopy(good)
    tampered["pattern_a"]["tracks"][0]["steps"][0]["velocity"] = 1
    with pytest.raises(PatternRatingError, match="not a valid PatternDocument"):
        validate_pattern_rating(tampered)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_validator_rejects_non_finite(good, bad) -> None:
    for where in ("calibration_version", "notes"):
        with pytest.raises(PatternRatingError, match="NaN or infinity"):
            validate_pattern_rating(_bad(good, **{where: bad}))
    record = copy.deepcopy(good)
    record["pattern_a"]["groove"]["intensity"] = bad
    with pytest.raises(PatternRatingError, match="NaN or infinity"):
        validate_pattern_rating(record)


def test_validator_rejects_path_like_in_snapshot(sparse, busy) -> None:
    leaky = replace(sparse, style="/srv/me/secret")
    with pytest.raises(PatternRatingError, match="path-like"):
        _pair(leaky, busy)


def test_audition_pair_rejects_bad_construction(sparse, busy) -> None:
    with pytest.raises(PatternRatingError, match="PatternDocument"):
        AuditionPair({}, busy)  # type: ignore[arg-type]
    with pytest.raises(PatternRatingError, match="vote"):
        _pair(sparse, busy, "q")
    with pytest.raises(PatternRatingError, match="play_order"):
        _pair(sparse, busy, play_order=(sparse.id, "0" * 64))


# --- store -----------------------------------------------------------------


def test_default_log_is_separate_from_kit_log() -> None:
    assert pr.PATTERN_RATINGS_FILE != kit_ratings.RATINGS_FILE
    assert pr.PATTERN_RATINGS_FILE.parent == kit_ratings.RATINGS_FILE.parent
    with pytest.raises(PatternRatingError, match="kit ratings log"):
        append_pattern_rating({}, path=kit_ratings.RATINGS_FILE)
    with pytest.raises(PatternRatingError, match="kit ratings log"):
        read_pattern_ratings(kit_ratings.RATINGS_FILE)


def test_store_appends_and_reloads_in_order(tmp_path, sparse, busy) -> None:
    store = PatternRatingStore(tmp_path / "ratings" / "pattern-ab.jsonl")
    assert store.load() == []
    assert not store.path.exists()

    first = _pair(sparse, busy, "1", session_id="s1", tags=("great",))
    second = _pair(busy, sparse, "t", session_id="s2", notes="same")
    assert store.append(first) == store.path
    store.append(second.to_record())

    lines = store.path.read_text(encoding="ascii").splitlines()
    assert len(lines) == 2
    assert all(json.loads(line)["space"] == "pattern" for line in lines)
    assert store.pairs() == [first, second]
    assert [r["session_id"] for r in store.load()] == ["s1", "s2"]


def test_store_is_append_only(tmp_path, sparse, busy) -> None:
    path = tmp_path / "log.jsonl"
    append_pattern_rating(_pair(sparse, busy, session_id="s1"), path=path)
    before = path.read_bytes()
    append_pattern_rating(_pair(busy, sparse, session_id="s2"), path=path)
    after = path.read_bytes()
    assert after.startswith(before)
    assert len(after) > len(before)
    assert after.endswith(b"\n") and b"\n\n" not in after


def test_append_validates_before_writing(tmp_path, good) -> None:
    path = tmp_path / "log.jsonl"
    with pytest.raises(PatternRatingError):
        append_pattern_rating(_bad(good, vote="9"), path=path)
    assert not path.exists()


def test_append_refuses_symlink(tmp_path, sparse, busy) -> None:
    target = tmp_path / "real.jsonl"
    target.write_text("")
    link = tmp_path / "link.jsonl"
    link.symlink_to(target)
    with pytest.raises(PatternRatingError, match="symlink"):
        append_pattern_rating(_pair(sparse, busy), path=link)
    assert target.read_text() == ""


def test_corrupt_lines_raise_with_line_number_or_skip(tmp_path, sparse, busy) -> None:
    path = tmp_path / "log.jsonl"
    append_pattern_rating(_pair(sparse, busy, session_id="s1"), path=path)
    with path.open("a", encoding="ascii") as handle:
        handle.write("{not json\n\n")
        handle.write(json.dumps({"space": "pattern"}) + "\n")
        handle.write('{"x": NaN}\n')
    with path.open("ab") as handle:
        handle.write(b"\xff\xfe\n")
    append_pattern_rating(_pair(busy, sparse, session_id="s2"), path=path)

    scan = scan_pattern_ratings(path)
    assert [r["session_id"] for r in scan.records] == ["s1", "s2"]
    assert [e.line_no for e in scan.errors] == [2, 4, 5, 6]
    assert "invalid JSON" in scan.errors[0].message
    assert "missing" in scan.errors[1].message
    assert "NaN" in scan.errors[2].message
    assert "UTF-8" in scan.errors[3].message
    assert str(scan.errors[0]).startswith("line 2:")

    with pytest.raises(PatternRatingLogError, match=r"log\.jsonl: line 2: .*\(\+3 more\)"):
        read_pattern_ratings(path)
    skipped = read_pattern_ratings(path, skip_corrupt=True)
    assert [r["session_id"] for r in skipped] == ["s1", "s2"]


def test_torn_final_line_is_isolated_by_next_append(tmp_path, sparse, busy) -> None:
    path = tmp_path / "log.jsonl"
    append_pattern_rating(_pair(sparse, busy, session_id="s1"), path=path)
    with path.open("ab") as handle:
        handle.write(b'{"space":"pattern","sess')
    append_pattern_rating(_pair(busy, sparse, session_id="s2"), path=path)

    scan = scan_pattern_ratings(path)
    assert [r["session_id"] for r in scan.records] == ["s1", "s2"]
    assert [e.line_no for e in scan.errors] == [2]


def test_kit_records_are_refused_by_pattern_store(tmp_path) -> None:
    kit_record = {
        "session_id": "s",
        "timestamp": TS,
        "style": "x",
        "vote": "1",
    }
    path = tmp_path / "mixed.jsonl"
    path.write_text(json.dumps(kit_record) + "\n", encoding="ascii")
    scan = scan_pattern_ratings(path)
    assert scan.records == ()
    assert "expected 'pattern'" in scan.errors[0].message
    with pytest.raises(PatternRatingError, match="expected 'pattern'"):
        append_pattern_rating(kit_record, path=tmp_path / "out.jsonl")


def test_pattern_records_are_refused_by_kit_validator(sparse, busy) -> None:
    with pytest.raises(ValueError, match="missing|unknown keys"):
        kit_ratings.validate_rating(_pair(sparse, busy).to_record())


# --- observations ----------------------------------------------------------


def test_pair_to_observation_uses_standardised_difference(sparse, busy) -> None:
    pair = _pair(sparse, busy, "2")
    obs = pair.to_observation()
    assert isinstance(obs, bt.Observation)
    assert obs.vote == "2" and obs.outcome == -1
    assert obs.item_a_id == sparse.id and obs.item_b_id == busy.id
    assert obs.pair_key == frozenset({sparse.id, busy.id})
    np.testing.assert_array_equal(obs.delta, standardised_pattern_difference(sparse, busy))
    assert obs.delta.shape == (len(PATTERN_FEATURE_KEYS),)
    assert np.any(obs.delta)

    custom = np.full(len(PATTERN_FEATURE_KEYS), 2.0)
    half = pair.to_observation(custom)
    assert half is not None
    np.testing.assert_allclose(
        half.delta,
        (standardised_pattern_difference(sparse, busy, np.ones_like(custom))) / 2.0,
    )


def test_tie_and_skip_observations(sparse, busy) -> None:
    tie = _pair(sparse, busy, "t").to_observation()
    assert tie is not None and tie.vote == "t" and tie.outcome == 0
    assert _pair(sparse, busy, "x").to_observation() is None
    pairs = [_pair(sparse, busy, "1"), _pair(sparse, busy, "x"), _pair(busy, sparse, "t")]
    observations, skipped = observations_from_pairs(pairs)
    assert len(observations) == 2 and skipped == 1
    from_records, skipped_records = observations_from_records(p.to_record() for p in pairs)
    assert skipped_records == 1
    for left, right in zip(observations, from_records, strict=True):
        np.testing.assert_array_equal(left.delta, right.delta)
        assert (left.vote, left.outcome) == (right.vote, right.outcome)


def test_observation_is_antisymmetric_under_swap(sparse, busy) -> None:
    forward = _pair(sparse, busy, "1").to_observation()
    backward = _pair(busy, sparse, "2").to_observation()
    assert forward is not None and backward is not None
    np.testing.assert_allclose(forward.delta, -backward.delta)
    assert forward.outcome == -backward.outcome == 1


# --- end-to-end learning ---------------------------------------------------

TRUE_WEIGHTS = {
    "density.overall": 1.5,
    "ghost.fraction": 1.0,
    "accent.velocity_mean": -1.0,
}


def _synthetic_pairs(n: int, seed: int) -> tuple[list[AuditionPair], np.ndarray]:
    """Noise-free votes from a hidden linear taste over standardised features."""

    rng = random.Random(seed)
    corpus = list(synthetic_corpus())
    scales = pattern_scales()
    w = PATTERN_FEATURE_SPACE.prior_vector(
        {key: TRUE_WEIGHTS.get(key, 0.0) for key in PATTERN_FEATURE_KEYS}
    )
    pairs: list[AuditionPair] = []
    while len(pairs) < n:
        a, b = rng.sample(corpus, 2)
        if a.id == b.id:
            continue
        score = float(w @ standardised_pattern_difference(a, b, scales))
        if abs(score) < 0.4:
            continue
        pairs.append(_pair(a, b, "1" if score > 0 else "2", session_id=f"synthetic-{seed}"))
    return pairs, w


def test_fit_recovers_synthetic_preferences_end_to_end(tmp_path) -> None:
    train, w_true = _synthetic_pairs(240, seed=1)
    store = PatternRatingStore(tmp_path / "pattern-ab.jsonl")
    for pair in train:
        store.append(pair)

    model = fit_pattern_preferences(store)
    assert isinstance(model, pr.PatternPreferences)
    assert model.space == "pattern"
    assert model.sample_count == 240 and model.rejected_count == 0
    assert model.held_out_accuracy is not None and model.held_out_accuracy > 0.9

    w_fit = PATTERN_FEATURE_SPACE.prior_vector(model.weights)
    cosine = float(w_fit @ w_true / (np.linalg.norm(w_fit) * np.linalg.norm(w_true)))
    assert cosine > 0.7
    assert w_fit[PATTERN_FEATURE_KEYS.index("density.overall")] > 0
    assert w_fit[PATTERN_FEATURE_KEYS.index("accent.velocity_mean")] < 0

    fresh, _ = _synthetic_pairs(120, seed=2)
    correct = 0
    for pair in fresh:
        p = model.probability_a_preferred(pair.pattern_a, pair.pattern_b)
        correct += (p > 0.5) == (pair.outcome > 0)
    assert correct / len(fresh) > 0.9


def test_fit_accepts_path_pairs_and_records_equivalently(tmp_path) -> None:
    pairs, _ = _synthetic_pairs(40, seed=3)
    path = tmp_path / "log.jsonl"
    for pair in pairs:
        append_pattern_rating(pair, path=path)
    kwargs = {"lambda_grid": (0.1, 1.0), "n_folds": 3}
    from_path = fit_pattern_preferences(path, **kwargs)
    from_pairs = fit_pattern_preferences(pairs, **kwargs)
    from_records = fit_pattern_preferences((p.to_record() for p in pairs), **kwargs)
    assert from_path == from_pairs == from_records


def test_fit_counts_skips_and_handles_ties_and_consistency(sparse, busy) -> None:
    pairs = [
        _pair(sparse, busy, "1"),
        _pair(busy, sparse, "2"),  # same winner as the first vote: agrees
        _pair(sparse, busy, "x"),
        _pair(sparse, busy, "t"),
    ]
    model = fit_pattern_preferences(pairs, lambda_grid=(1.0,), n_folds=2)
    assert model.sample_count == 3 and model.rejected_count == 1
    # three repeats against the first vote: win(sparse) agree, skip no, tie no
    assert model.consistency == pytest.approx(1 / 3)
    assert math.isfinite(model.lambda_)


def test_fit_without_ratings_returns_prior(tmp_path) -> None:
    empty = fit_pattern_preferences(tmp_path / "missing.jsonl")
    assert empty.sample_count == 0
    assert empty.weights == PATTERN_FEATURE_SPACE.default_prior()
    assert empty.consistency is None and empty.held_out_accuracy is None
    prior = {key: 0.5 for key in PATTERN_FEATURE_KEYS}
    assert fit_pattern_preferences([], prior).weights == prior


def test_degenerate_pairs_warn(sparse) -> None:
    same_shape = _doc({0: [(1, 110)], 1: [(5, 100), (13, 100)]}, style="other")
    assert same_shape.id != sparse.id
    model = fit_pattern_preferences([_pair(sparse, same_shape, "1")])
    assert model.warnings == (pr.DEGENERATE_FEATURES_WARNING,)
    assert all(w == 0.0 for w in model.weights.values())


def test_pattern_preferences_document_is_valid_pattern_weights() -> None:
    pairs, _ = _synthetic_pairs(30, seed=4)
    model = fit_pattern_preferences(pairs, lambda_grid=(1.0,), n_folds=3)
    payload = model.to_json()
    assert payload["space"] == "pattern"
    assert set(payload["weights"]) == set(PATTERN_FEATURE_KEYS)
    assert bt.validate_weights_payload(payload, PATTERN_FEATURE_SPACE) == payload
    with pytest.raises(ValueError, match="expected 'kit'"):
        bt.validate_weights_payload(payload, kit_prefs.kit_space())


def test_probability_is_calibrated_to_score(sparse, busy) -> None:
    model = fit_pattern_preferences(
        [_pair(sparse, busy, "1")] * 6,
        lambda_grid=(0.01,),
        n_folds=2,
    )
    p = model.probability_a_preferred(sparse, busy)
    assert p > 0.5
    assert model.probability_a_preferred(busy, sparse) == pytest.approx(1 - p)
    with pytest.raises(ValueError, match="difference length"):
        model.score([1.0, 2.0])


def test_generated_bank_pairs_round_trip_through_store(tmp_path) -> None:
    bank = generate_pattern_bank(7, 6, groove_seed=7, groove_intensity=0.5)
    store = PatternRatingStore(tmp_path / "log.jsonl")
    pairs = [_pair(bank[i], bank[i + 1], "1" if i % 2 else "2") for i in range(5)]
    for pair in pairs:
        store.append(pair)
    # Snapshots drop meta (here the bank record), which is not part of a pattern's id.
    assert all(doc.meta for doc in bank)
    assert store.pairs() == [
        replace(pair, pattern_a=replace(pair.pattern_a, meta={}),
                pattern_b=replace(pair.pattern_b, meta={}))
        for pair in pairs
    ]


# --- kit regression --------------------------------------------------------


def test_kit_space_and_log_are_unchanged_by_pattern_module() -> None:
    assert kit_prefs.kit_space().name == "kit"
    assert kit_prefs.kit_space().dim == 52
    assert kit_ratings.RATINGS_FILE == Path("data/private/ratings/kit-ab.jsonl")
    assert kit_prefs.WEIGHTS_FILE == Path("data/private/kit-weights.json")
    assert PATTERN_FEATURE_SPACE.name == "pattern"
    legacy = {
        "weights": kit_prefs.default_prior(),
        "sample_count": 0,
        "held_out_accuracy": None,
        "consistency": None,
        "rejected_count": 0,
        "lambda": 1.0,
        "log_version": 1,
        "calibration_version": 1,
        "prior_version": 1,
        "feature_schema_version": 1,
    }
    assert kit_prefs.validate_weights_payload(legacy)["space"] == "kit"


def test_kit_fit_on_pattern_log_is_a_clear_error(tmp_path, sparse, busy) -> None:
    path = tmp_path / "pattern.jsonl"
    append_pattern_rating(_pair(sparse, busy), path=path)
    with pytest.raises(ValueError, match="at line 1"):
        kit_prefs.fit(path)
