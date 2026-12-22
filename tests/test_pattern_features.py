"""Pattern feature extraction and calibration for #104 F1-B (synthetic only)."""

from __future__ import annotations

import json
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from ghostbreak.learning import bt
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import PatternDocument, Step, Track
from ghostbreak.patterns import features as pf
from ghostbreak.patterns.features import (
    PATTERN_FEATURE_KEYS,
    PATTERN_FEATURE_SPACE,
    compute_calibration,
    default_calibration,
    pattern_feature_dict,
    pattern_feature_vector,
    pattern_scales,
    standardised_pattern_difference,
    synthetic_corpus,
)

DIM = len(PATTERN_FEATURE_KEYS)


def _doc(
    hits: dict[int, list[tuple]],
    *,
    length: int = 16,
) -> PatternDocument:
    """Build a doc from ``{track: [(step, velocity[, micro_ticks[, trig_count]])]}``."""

    seq = 0
    tracks = []
    for index in sorted(hits):
        steps = []
        for item in hits[index]:
            step, velocity, *rest = item
            steps.append(
                Step(
                    step,
                    velocity,
                    seq,
                    micro_ticks=rest[0] if rest else 0,
                    trig_count=rest[1] if len(rest) > 1 else 1,
                )
            )
            seq += 1
        tracks.append(Track(index, tuple(steps)))
    return PatternDocument("test", 120, tuple(tracks), length=length)


def _feat(doc: PatternDocument, key: str) -> float:
    return pattern_feature_dict(doc)[key]


BASIC = {
    0: [(1, 120), (9, 110)],
    1: [(5, 120), (13, 120)],
    2: [(1, 80), (3, 80), (5, 80), (7, 80)],
}


# --- space and determinism ---------------------------------------------


def test_feature_space_is_a_bt_space_with_unique_keys() -> None:
    assert isinstance(PATTERN_FEATURE_SPACE, bt.FeatureSpace)
    assert PATTERN_FEATURE_SPACE.name == "pattern"
    assert PATTERN_FEATURE_SPACE.keys == PATTERN_FEATURE_KEYS
    assert len(set(PATTERN_FEATURE_KEYS)) == DIM == PATTERN_FEATURE_SPACE.dim
    assert all("." in key for key in PATTERN_FEATURE_KEYS)


def test_vector_matches_dict_in_key_order() -> None:
    doc = _doc(BASIC)
    vec = pattern_feature_vector(doc)
    assert vec.shape == (DIM,)
    assert vec.dtype == np.float64
    feats = pattern_feature_dict(doc)
    assert list(feats) == list(PATTERN_FEATURE_KEYS)
    assert vec.tolist() == [feats[key] for key in PATTERN_FEATURE_KEYS]


def test_vectors_are_deterministic_and_finite_across_the_corpus() -> None:
    for doc in synthetic_corpus()[::7]:
        first = pattern_feature_vector(doc)
        assert np.array_equal(first, pattern_feature_vector(doc))
        assert np.all(np.isfinite(first))


def test_extraction_is_pure_of_meta_style_tempo_and_identity() -> None:
    base = _doc(BASIC)
    other = replace(base, style="other", bpm_hint=90, meta={"name": "x"})
    assert np.array_equal(pattern_feature_vector(base), pattern_feature_vector(other))


def test_rebuilding_from_json_gives_the_same_vector() -> None:
    doc = generate_pattern_bank(3, 4, groove_intensity=1.0)[2]
    again = PatternDocument.from_json(doc.to_json())
    assert np.array_equal(pattern_feature_vector(doc), pattern_feature_vector(again))


def test_extraction_does_not_touch_files(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_open(*args: object, **kwargs: object) -> None:
        raise AssertionError("feature extraction must not open files")

    monkeypatch.setattr("builtins.open", _no_open)
    pattern_feature_vector(_doc(BASIC))


def test_rejects_non_documents() -> None:
    with pytest.raises(TypeError):
        pattern_feature_vector({"tracks": []})  # type: ignore[arg-type]


def test_empty_and_silent_documents_are_all_zero() -> None:
    empty = PatternDocument("test", 120, ())
    silent = _doc({0: [(1, 0), (5, 0)]})
    for doc in (empty, silent):
        assert not pattern_feature_vector(doc).any()


# --- individual feature values -----------------------------------------


def test_density_features() -> None:
    feats = pattern_feature_dict(_doc(BASIC))
    assert feats["density.overall"] == pytest.approx(8 / 16)
    assert feats["density.occupancy"] == pytest.approx(6 / 16)  # steps 1 and 5 shared
    assert feats["density.kick"] == pytest.approx(2 / 16)
    assert feats["density.snare"] == pytest.approx(2 / 16)
    assert feats["density.hat"] == pytest.approx(4 / 16)
    assert feats["density.perc"] == 0.0
    assert feats["density.aux"] == 0.0
    assert feats["density.active_tracks"] == pytest.approx(3 / 8)
    assert feats["density.retrig_fraction"] == 0.0


def test_density_is_normalised_by_length() -> None:
    one_bar = _doc({0: [(1, 100), (9, 100)]}, length=16)
    two_bars = _doc({0: [(1, 100), (9, 100), (17, 100), (25, 100)]}, length=32)
    for key in ("density.overall", "density.kick", "sync.lhl_per_bar"):
        assert _feat(one_bar, key) == pytest.approx(_feat(two_bars, key))


def test_aux_tracks_count_towards_overall_but_have_no_role() -> None:
    feats = pattern_feature_dict(_doc({4: [(1, 100), (2, 100)], 7: [(3, 100)]}))
    assert feats["density.aux"] == pytest.approx(3 / 16)
    assert feats["density.overall"] == pytest.approx(3 / 16)
    assert feats["density.kick"] == feats["density.snare"] == 0.0


def test_retrig_fraction() -> None:
    doc = _doc({0: [(1, 100, 0, 3), (5, 100), (9, 100, 0, 2), (13, 100)]})
    assert _feat(doc, "density.retrig_fraction") == pytest.approx(0.5)
    assert _feat(doc, "density.overall") == pytest.approx(4 / 16)


def test_velocity_zero_trigs_are_ignored() -> None:
    with_silent = _doc({0: [(1, 100), (5, 0), (9, 100)]})
    without = _doc({0: [(1, 100), (9, 100)]})
    assert np.array_equal(pattern_feature_vector(with_silent), pattern_feature_vector(without))


def test_on_beat_pattern_has_no_syncopation() -> None:
    doc = _doc({0: [(1, 100), (5, 100), (9, 100), (13, 100)]})
    feats = pattern_feature_dict(doc)
    assert feats["sync.lhl_per_bar"] == 0.0
    assert feats["sync.offbeat_fraction"] == 0.0
    assert feats["sync.sixteenth_fraction"] == 0.0
    assert feats["sync.kick_offbeat"] == 0.0


def test_lhl_value_for_known_figures() -> None:
    # Onset at pos 3 (weight -4); next stronger position 4 (-2) is a rest: +2.
    assert _feat(_doc({0: [(4, 100)]}), "sync.lhl_per_bar") == pytest.approx(2.0)
    # Onset at pos 7 (-4) into the rest at pos 8 (-1): +3.
    assert _feat(_doc({0: [(8, 100)]}), "sync.lhl_per_bar") == pytest.approx(3.0)
    # Sounding the stronger position removes that syncopation. Pos 4 (-2) still
    # sees a rest on the half bar (-1): +1.
    assert _feat(_doc({0: [(4, 100), (5, 100)]}), "sync.lhl_per_bar") == pytest.approx(1.0)
    # Tracks combine: a hat on pos 8 fills that rest, leaving only pos 8 (-1)
    # into the rest on the bar start (0): +1.
    assert _feat(_doc({0: [(8, 100)], 2: [(9, 100)]}), "sync.lhl_per_bar") == pytest.approx(
        1.0
    )


def test_steady_sixteenths_are_not_syncopated() -> None:
    assert _feat(_doc({2: [(s, 80) for s in range(1, 17)]}), "sync.lhl_per_bar") == 0.0


def test_snare_backbeat_adherence() -> None:
    on = _doc({1: [(5, 120), (13, 120)]})
    off = _doc({1: [(5, 120), (12, 120)]})
    assert _feat(on, "sync.snare_off_backbeat") == 0.0
    assert _feat(off, "sync.snare_off_backbeat") == pytest.approx(0.5)
    assert _feat(_doc({0: [(1, 100)]}), "sync.snare_off_backbeat") == 0.0


def test_accent_features() -> None:
    doc = _doc({0: [(1, 127), (2, 27)]})
    feats = pattern_feature_dict(doc)
    assert feats["accent.velocity_mean"] == pytest.approx(77 / 127)
    assert feats["accent.velocity_range"] == pytest.approx(100 / 127)
    assert feats["accent.velocity_std"] == pytest.approx(50 / 127)
    assert feats["accent.downbeat_contrast"] == pytest.approx(100 / 127)
    assert feats["accent.strong_fraction"] == pytest.approx(0.5)


def test_downbeat_contrast_is_zero_when_one_side_is_empty() -> None:
    assert _feat(_doc({0: [(1, 100), (5, 50)]}), "accent.downbeat_contrast") == 0.0
    assert _feat(_doc({0: [(2, 100), (4, 50)]}), "accent.downbeat_contrast") == 0.0


def test_ghost_features() -> None:
    doc = _doc({1: [(5, 120), (8, 40), (10, 50), (13, 120)], 2: [(1, 44)]}, length=16)
    feats = pattern_feature_dict(doc)
    assert feats["ghost.fraction"] == pytest.approx(3 / 5)
    assert feats["ghost.snare_per_bar"] == pytest.approx(2.0)
    assert feats["ghost.snare_fraction"] == pytest.approx(0.5)


def test_groove_features() -> None:
    # Even steps late by 23, odd steps early by 23.
    doc = _doc({2: [(1, 80, -23), (2, 80, 23), (3, 80, -23), (4, 80, 23)]})
    feats = pattern_feature_dict(doc)
    assert feats["groove.micro_rms"] == pytest.approx(1.0)
    assert feats["groove.micro_mean"] == pytest.approx(0.0)
    assert feats["groove.micro_nonzero_fraction"] == 1.0
    assert feats["groove.swing"] == pytest.approx(2.0)
    straight = pattern_feature_dict(_doc({2: [(1, 80), (2, 80)]}))
    assert straight["groove.micro_rms"] == 0.0
    assert straight["groove.swing"] == 0.0


def test_position_entropy_bounds() -> None:
    single = _doc({0: [(1, 100), (17, 100)]}, length=32)
    uniform = _doc({0: [(i, 100) for i in range(1, 17)]})
    assert _feat(single, "rhythm.position_entropy") == pytest.approx(0.0)
    assert _feat(uniform, "rhythm.position_entropy") == pytest.approx(1.0)


def test_bar_repetition() -> None:
    same = _doc({0: [(1, 100), (9, 100), (17, 100), (25, 100)]}, length=32)
    different = _doc({0: [(1, 100), (9, 100), (17, 100), (30, 100)]}, length=32)
    assert _feat(same, "rhythm.bar_repetition") == 1.0
    assert _feat(different, "rhythm.bar_repetition") == pytest.approx(1 / 3)
    assert _feat(_doc(BASIC), "rhythm.bar_repetition") == 1.0


def test_kick_snare_overlap_and_bar_end() -> None:
    doc = _doc({0: [(1, 100), (5, 100)], 1: [(5, 100), (13, 100)]})
    assert _feat(doc, "rhythm.kick_snare_overlap") == pytest.approx(1 / 3)
    assert _feat(doc, "rhythm.bar_end_fraction") == pytest.approx(1 / 4)


# --- monotonicity / invariants -----------------------------------------


def _bank(seed: int = 5) -> list[PatternDocument]:
    return generate_pattern_bank(seed, 16)


def _add_hits(doc: PatternDocument, track: int, steps: list[int], velocity: int) -> PatternDocument:
    existing = {t.index: list(t.steps) for t in doc.tracks}
    seq = sum(len(v) for v in existing.values())
    for step in steps:
        existing.setdefault(track, []).append(Step(step, velocity, seq))
        seq += 1
    flat = sorted(
        ((t, s) for t, lst in existing.items() for s in lst), key=lambda ts: ts[1].seq
    )
    renum: dict[int, list[Step]] = {}
    for new_seq, (t, s) in enumerate(flat):
        renum.setdefault(t, []).append(replace(s, seq=new_seq))
    return replace(
        doc, tracks=tuple(Track(i, tuple(v)) for i, v in sorted(renum.items()))
    )


def test_adding_hits_raises_density() -> None:
    for doc in _bank()[:8]:
        extra = [s for s in range(1, 65) if s % 2 == 0]
        denser = _add_hits(doc, 3, extra, 70)
        assert _feat(denser, "density.overall") > _feat(doc, "density.overall")
        assert _feat(denser, "density.perc") >= _feat(doc, "density.perc")
        assert _feat(denser, "density.occupancy") >= _feat(doc, "density.occupancy")


def test_moving_hits_off_the_beat_raises_syncopation() -> None:
    straight = _doc({0: [(1, 100), (5, 100), (9, 100), (13, 100)]})
    for shift in (1, 2, 3):
        moved = _doc({0: [(1, 100), (5, 100), (9 - shift, 100), (13, 100)]})
        assert _feat(moved, "sync.lhl_per_bar") > _feat(straight, "sync.lhl_per_bar")
        assert _feat(moved, "sync.offbeat_fraction") > _feat(
            straight, "sync.offbeat_fraction"
        )
        assert _feat(moved, "sync.kick_offbeat") > _feat(straight, "sync.kick_offbeat")


def test_syncopated_generated_patterns_outscore_straight_ones() -> None:
    straight = _doc({0: [(s, 110) for s in range(1, 65, 4)]}, length=64)
    shifted = _doc({0: [(s, 110) for s in range(4, 65, 4)]}, length=64)
    assert _feat(shifted, "sync.lhl_per_bar") > _feat(straight, "sync.lhl_per_bar")


def test_quieter_hits_raise_ghost_fraction_and_lower_velocity() -> None:
    loud = _doc({1: [(5, 120), (8, 120), (10, 120), (13, 120)]})
    ghosty = _doc({1: [(5, 120), (8, 40), (10, 40), (13, 120)]})
    assert _feat(ghosty, "ghost.fraction") > _feat(loud, "ghost.fraction")
    assert _feat(ghosty, "ghost.snare_per_bar") > _feat(loud, "ghost.snare_per_bar")
    assert _feat(ghosty, "accent.velocity_mean") < _feat(loud, "accent.velocity_mean")
    assert _feat(ghosty, "accent.velocity_std") > _feat(loud, "accent.velocity_std")


def test_flattening_velocity_removes_accent_features() -> None:
    for doc in _bank()[:8]:
        flat = replace(
            doc,
            tracks=tuple(
                Track(
                    t.index,
                    tuple(replace(s, velocity=100) for s in t.steps),
                )
                for t in doc.tracks
            ),
        )
        assert _feat(flat, "accent.velocity_std") == pytest.approx(0.0, abs=1e-12)
        assert _feat(flat, "accent.velocity_range") == pytest.approx(0.0, abs=1e-12)
        assert _feat(flat, "ghost.fraction") == 0.0
        assert _feat(doc, "accent.velocity_std") > _feat(flat, "accent.velocity_std")


def test_groovier_patterns_move_groove_features() -> None:
    for seed in (0, 1, 2):
        plain = generate_pattern_bank(seed, 8, groove_intensity=0.0)
        mid = generate_pattern_bank(seed, 8, groove_intensity=0.4)
        full = generate_pattern_bank(seed, 8, groove_intensity=1.0)
        for p, m, f in zip(plain, mid, full):
            # Same trigs, only micro-timing differs.
            assert _feat(p, "density.overall") == _feat(f, "density.overall")
            assert _feat(p, "groove.micro_rms") == 0.0
            assert _feat(p, "groove.micro_nonzero_fraction") == 0.0
            assert _feat(m, "groove.micro_rms") > 0.0
            assert _feat(f, "groove.micro_rms") >= _feat(m, "groove.micro_rms")
            assert _feat(f, "groove.micro_nonzero_fraction") >= _feat(
                m, "groove.micro_nonzero_fraction"
            )
            assert _feat(f, "groove.swing") > _feat(p, "groove.swing")


def test_micro_mean_sign_follows_push_and_pull() -> None:
    late = _doc({2: [(1, 80, 5), (3, 80, 5)]})
    early = _doc({2: [(1, 80, -5), (3, 80, -5)]})
    assert _feat(late, "groove.micro_mean") > 0 > _feat(early, "groove.micro_mean")


def test_repeating_a_bar_raises_repetition() -> None:
    bar = [(1, 100), (6, 100), (11, 100)]
    repeated = _doc({0: bar + [(s + 16, v) for s, v in bar]}, length=32)
    varied = _doc({0: bar + [(s + 16 + (3 if i else 0), v) for i, (s, v) in enumerate(bar)]}, length=32)
    assert _feat(repeated, "rhythm.bar_repetition") > _feat(varied, "rhythm.bar_repetition")


def test_vector_is_invariant_to_track_object_order_of_equal_content() -> None:
    doc = _doc(BASIC)
    again = _doc(dict(reversed(list(BASIC.items()))))
    assert np.array_equal(pattern_feature_vector(doc), pattern_feature_vector(again))


# --- corpus and calibration --------------------------------------------


def test_corpus_is_deterministic_and_synthetic() -> None:
    corpus = synthetic_corpus()
    assert len(corpus) == 768
    pf.synthetic_corpus.cache_clear()
    try:
        again = pf.synthetic_corpus()
    finally:
        pf.synthetic_corpus.cache_clear()
    assert [d.id for d in again] == [d.id for d in corpus]
    # Generated patterns record only their place in the bank; nothing is named.
    assert all(set(d.meta) <= {"bank_generation"} for d in corpus)
    assert {d.provenance.generator for d in corpus} <= {"generate_bank", None}
    assert len({d.id for d in corpus}) > 600


def test_corpus_exercises_every_feature() -> None:
    matrix = np.stack([pattern_feature_vector(d) for d in synthetic_corpus()])
    for index, key in enumerate(PATTERN_FEATURE_KEYS):
        assert np.ptp(matrix[:, index]) > 0, f"{key} is constant over the corpus"


def test_calibration_scales_are_positive_finite_and_ordered() -> None:
    cal = compute_calibration()
    scales = pattern_scales()
    assert scales.shape == (DIM,)
    assert np.all(np.isfinite(scales))
    assert np.all(scales > 0)
    assert list(cal["features"]) == list(PATTERN_FEATURE_KEYS)
    assert cal["space"] == "pattern"
    assert cal["corpus_size"] == len(synthetic_corpus())
    for key, entry in cal["features"].items():
        assert entry["p25"] <= entry["p50"] <= entry["p75"]
        assert entry["iqr"] == pytest.approx(entry["p75"] - entry["p25"])
        assert entry["scale"] > 0 and math.isfinite(entry["scale"])
        if entry["iqr"] > 1e-8:
            assert entry["scale"] == pytest.approx(entry["iqr"]), key
    assert np.array_equal(scales, pattern_scales(cal))


def test_calibration_is_deterministic_and_json_ready() -> None:
    first = compute_calibration()
    assert json.loads(json.dumps(first)) == first
    assert first == compute_calibration()
    assert first == default_calibration()


def test_default_calibration_returns_independent_copies() -> None:
    cal = default_calibration()
    cal["features"]["density.overall"]["scale"] = 123.0
    assert default_calibration()["features"]["density.overall"]["scale"] != 123.0
    assert pattern_scales()[0] != 123.0


def test_constant_features_fall_back_instead_of_exploding() -> None:
    docs = [_doc(BASIC), _doc(BASIC)]
    cal = compute_calibration(docs)
    assert cal["features"]["density.overall"]["scale"] == 1.0
    assert np.all(pattern_scales(cal) > 0)


def test_zero_iqr_with_spread_falls_back_to_std() -> None:
    # NumPy interpolates percentiles linearly, so with only 4 samples the 75th
    # percentile lands between the last two values and the IQR is non-zero.
    # Five copies of the majority value keep Q1 == Q3 while the outlier gives spread.
    docs = [_doc({0: [(1, 100)]})] * 5 + [_doc({0: [(1, 100), (5, 100)]})]
    values = [1 / 16] * 5 + [2 / 16]
    entry = compute_calibration(docs)["features"]["density.kick"]
    assert entry["iqr"] == 0.0
    assert float(np.std(values)) > 0.0
    assert entry["scale"] == pytest.approx(float(np.std(values)))
    assert entry["scale"] > 1e-8


def test_standardised_difference_rejects_bad_scales() -> None:
    a, b = _bank()[:2]
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        scales = np.ones(DIM)
        scales[0] = bad
        with pytest.raises(ValueError, match="positive and finite"):
            standardised_pattern_difference(a, b, scales)


def test_calibration_needs_documents() -> None:
    with pytest.raises(ValueError):
        compute_calibration([])


def test_pattern_scales_validates_the_mapping() -> None:
    with pytest.raises(ValueError):
        pattern_scales({})
    cal = default_calibration()
    cal["features"]["density.kick"]["scale"] = 0.0
    with pytest.raises(ValueError):
        pattern_scales(cal)
    cal = default_calibration()
    del cal["features"]["density.kick"]
    with pytest.raises(ValueError):
        pattern_scales(cal)


def test_standardised_difference_uses_scales() -> None:
    a, b = _bank()[:2]
    delta = standardised_pattern_difference(a, b)
    expected = (pattern_feature_vector(a) - pattern_feature_vector(b)) / pattern_scales()
    assert np.allclose(delta, expected)
    assert np.array_equal(standardised_pattern_difference(a, a), np.zeros(DIM))
    assert np.allclose(standardised_pattern_difference(b, a), -delta)
    with pytest.raises(ValueError):
        standardised_pattern_difference(a, b, np.ones(3))


def test_corpus_differences_stay_in_a_sane_range() -> None:
    scales = pattern_scales()
    docs = synthetic_corpus()[::11]
    vecs = np.stack([pattern_feature_vector(d) for d in docs])
    spread = (vecs.max(axis=0) - vecs.min(axis=0)) / scales
    assert np.all(spread < 100)


# --- learning.bt compatibility -----------------------------------------


def _observations(true_w: np.ndarray, n: int, seed: int) -> list[bt.Observation]:
    rng = random.Random(seed)
    docs = list(synthetic_corpus())
    out = []
    for _ in range(n):
        a, b = rng.sample(docs, 2)
        delta = standardised_pattern_difference(a, b)
        outcome = 1 if float(delta @ true_w) >= 0 else -1
        out.append(
            bt.Observation(
                delta, "1" if outcome > 0 else "2", outcome, a.id, b.id
            )
        )
    return out


def test_fit_on_the_pattern_space_recovers_a_planted_preference() -> None:
    true_w = np.zeros(DIM)
    key_index = {k: i for i, k in enumerate(PATTERN_FEATURE_KEYS)}
    true_w[key_index["ghost.snare_per_bar"]] = 2.0
    true_w[key_index["sync.lhl_per_bar"]] = 1.5
    true_w[key_index["density.hat"]] = -1.5
    result = bt.fit(_observations(true_w, 300, seed=1), PATTERN_FEATURE_SPACE)
    assert set(result.weights) == set(PATTERN_FEATURE_KEYS)
    assert not result.degenerate
    assert result.held_out_accuracy is not None and result.held_out_accuracy > 0.85
    w = result.weights
    assert w["ghost.snare_per_bar"] > 0
    assert w["sync.lhl_per_bar"] > 0
    assert w["density.hat"] < 0
    assert all(math.isfinite(v) for v in w.values())
    again = bt.fit(_observations(true_w, 300, seed=1), PATTERN_FEATURE_SPACE)
    assert again.weights == result.weights


def test_fit_without_observations_returns_the_prior() -> None:
    result = bt.fit([], PATTERN_FEATURE_SPACE)
    assert result.weights == PATTERN_FEATURE_SPACE.default_prior()
    assert result.sample_count == 0


def test_weights_document_round_trips_in_the_pattern_space(tmp_path) -> None:
    true_w = np.zeros(DIM)
    true_w[PATTERN_FEATURE_KEYS.index("density.overall")] = 1.0
    fitted = bt.fit(_observations(true_w, 60, seed=2), PATTERN_FEATURE_SPACE)
    result = bt.FitResult(
        weights=fitted.weights,
        sample_count=fitted.sample_count,
        held_out_accuracy=fitted.held_out_accuracy,
        consistency=None,
        rejected_count=0,
        lambda_=fitted.lambda_,
        log_version=1,
        calibration_version=pf.PATTERN_CALIBRATION_VERSION,
        prior_version=1,
        feature_schema_version=pf.PATTERN_FEATURE_SCHEMA_VERSION,
        space=PATTERN_FEATURE_SPACE.name,
    )
    path = bt.save_weights(result, PATTERN_FEATURE_SPACE, tmp_path / "pattern-weights.json")
    assert bt.load_weights(path, PATTERN_FEATURE_SPACE) == dict(fitted.weights)
    kit_like = bt.FeatureSpace("kit", PATTERN_FEATURE_KEYS)
    with pytest.raises(ValueError, match="space"):
        bt.load_weights(path, kit_like)
