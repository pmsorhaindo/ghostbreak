"""Synthetic-only Bradley–Terry preference weight tests for #84."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ghostbreak.audition.features import feature_keys
from ghostbreak.audition.ratings import is_path_like
from ghostbreak.kits import build_kits, load_preset
from ghostbreak.kits.preferences import (
    DEGENERATE_FEATURES_WARNING,
    FEATURE_SCHEMA_VERSION,
    FitResult,
    PreferencesSchemaError,
    WEIGHTS_FILE,
    default_prior,
    fit,
    load_weights,
    log_sigmoid,
    main as learn_main,
    preference_score,
    prior_vector,
    save_weights,
    standardisation_scales,
    standardise_difference,
    tie_log_likelihood,
    validate_weights_payload,
    weights_from_vector,
)
from ghostbreak.kits.solve import score_partial
from ghostbreak.project.breakbeat import Hit
from ghostbreak.samples.features import CALIBRATION_VERSION, compute_calibration

from test_kit_solve import _synthetic_pool, _wide_breaks


def _calibration() -> dict[str, Any]:
    """Synthetic frozen calibration with unit IQRs for every feature key."""

    roles: dict[str, dict[str, dict[str, float]]] = {}
    for key in feature_keys():
        role, _, field = key.partition(".")
        roles.setdefault(role, {})[field] = {
            "p25": 0.0,
            "p50": 0.5,
            "p75": 1.0,
        }
    return {
        "calibration_version": CALIBRATION_VERSION,
        "cache_version": 1,
        "roles": roles,
    }


def _base_record(
    *,
    kit_a: str,
    kit_b: str,
    vote: str,
    delta: list[float],
    play_order: list[str] | None = None,
    calibration_version: int = CALIBRATION_VERSION,
) -> dict[str, Any]:
    return {
        "session_id": "s1",
        "timestamp": "2026-12-17T00:00:00Z",
        "style": "jungle",
        "bpm": 165.0,
        "pattern_seed": 1,
        "bars": 4,
        "scale": "1X",
        "kit_a_id": kit_a,
        "kit_b_id": kit_b,
        "play_order": play_order or [kit_a, kit_b],
        "vote": vote,
        "tags": [],
        "render_version": 1,
        "lufs_target": -14.0,
        "cache_version": 1,
        "calibration_version": calibration_version,
        "feature_difference": delta,
    }


def _write_log(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return path


def test_empty_log_returns_exact_prior(tmp_path: Path) -> None:
    log_path = tmp_path / "empty.jsonl"
    log_path.write_text("", encoding="utf-8")
    prior = default_prior()
    result = fit(log_path, prior, calibration=_calibration())
    assert result.sample_count == 0
    assert result.weights == prior
    assert prior_vector(result.weights).tolist() == prior_vector(prior).tolist()


def test_few_votes_stay_close_to_prior(tmp_path: Path) -> None:
    dim = len(feature_keys())
    prior = default_prior()
    # Two noisy votes — CV should prefer strong shrinkage toward w0.
    records = []
    rng = np.random.default_rng(0)
    for index in range(2):
        delta = rng.normal(0.0, 1.0, size=dim).tolist()
        records.append(
            _base_record(
                kit_a=f"{index:064x}",
                kit_b=f"{(index + 10):064x}",
                vote="1",
                delta=delta,
            )
        )
    log_path = _write_log(tmp_path / "few.jsonl", records)
    result = fit(log_path, prior, calibration=_calibration())
    w = prior_vector(result.weights)
    w0 = prior_vector(prior)
    assert float(np.linalg.norm(w - w0)) < 0.35
    assert result.lambda_ >= 1.0


def test_simulated_rater_recovers_w_star(tmp_path: Path) -> None:
    """60 votes from known w* + logistic noise → cosine > 0.85, accuracy > 0.8."""

    keys = feature_keys()
    dim = len(keys)
    rng = np.random.default_rng(39)
    # Sparse, high-SNR true preference on a few coordinates.
    w_star = np.zeros(dim, dtype=np.float64)
    active = (0, 1, 2, 3, 4, 5)
    signs = (3.0, -3.0, 2.5, -2.5, 2.0, -2.0)
    for index, value in zip(active, signs, strict=True):
        w_star[index] = value

    scales = standardisation_scales(_calibration())
    records: list[dict[str, Any]] = []
    for index in range(60):
        # Logistic noise around a sparse linear rater. Inactive coordinates
        # stay near zero so ridge can recover the support of w*.
        delta_raw = np.zeros(dim, dtype=np.float64)
        delta_raw[list(active)] = rng.normal(0.0, 1.0, size=len(active))
        delta_std = delta_raw / scales
        score = float(np.dot(w_star, delta_std))
        p = 1.0 / (1.0 + math.exp(-score))
        vote = "1" if rng.random() < p else "2"
        kit_a = f"{index:064x}"
        kit_b = f"{(index + 1000):064x}"
        records.append(
            _base_record(
                kit_a=kit_a,
                kit_b=kit_b,
                vote=vote,
                delta=delta_raw.tolist(),
                play_order=[kit_a, kit_b],
            )
        )

    log_path = _write_log(tmp_path / "sim.jsonl", records)
    result = fit(log_path, default_prior(), calibration=_calibration())
    w_hat = prior_vector(result.weights)
    cosine = float(
        np.dot(w_hat, w_star)
        / (np.linalg.norm(w_hat) * np.linalg.norm(w_star) + 1e-15)
    )
    assert cosine > 0.85, (cosine, result.lambda_, result.held_out_accuracy)
    assert result.held_out_accuracy is not None
    assert result.held_out_accuracy > 0.8, result.held_out_accuracy


def test_tie_log_likelihood_hand_computed(tmp_path: Path) -> None:
    """A tie contributes 0.5·[log σ(s) + log σ(−s)]; checked on a 2-vote log."""

    dim = len(feature_keys())
    delta = np.zeros(dim, dtype=np.float64)
    delta[0] = 2.0  # unit IQR → standardised Δ[0] = 2
    s = 1.5
    hand = 0.5 * (float(log_sigmoid(s)) + float(log_sigmoid(-s)))
    assert tie_log_likelihood(s) == pytest.approx(hand)
    # Softmax identity: 0.5·[log σ(s)+log σ(−s)] = −log(2 cosh(s/2)) − log…;
    # for s=1.5 the numeric hand value is fixed.
    assert hand == pytest.approx(
        0.5 * (math.log(1 / (1 + math.exp(-s))) + math.log(1 / (1 + math.exp(s))))
    )

    w = np.zeros(dim, dtype=np.float64)
    w[0] = 0.75
    assert float(np.dot(w, delta)) == pytest.approx(s)
    assert tie_log_likelihood(float(np.dot(w, delta))) == pytest.approx(hand)

    kit_a = "a" * 64
    kit_b = "b" * 64
    records = [
        _base_record(
            kit_a=kit_a,
            kit_b=kit_b,
            vote="1",
            delta=[0.0] * dim,
            play_order=[kit_a, kit_b],
        ),
        _base_record(
            kit_a=kit_a,
            kit_b=kit_b,
            vote="t",
            delta=delta.tolist(),
            play_order=[kit_a, kit_b],
        ),
    ]
    log_path = _write_log(tmp_path / "ties.jsonl", records)
    # Strong shrinkage to the hand-chosen prior keeps s at 1.5; the tie term
    # on that fitted score must match the hand-computed value.
    prior = weights_from_vector(w)
    result = fit(log_path, prior, calibration=_calibration(), lambda_grid=(1e6,))
    w_fit = prior_vector(result.weights)
    score_fit = float(np.dot(w_fit, delta))
    assert score_fit == pytest.approx(s, abs=1e-4)
    assert tie_log_likelihood(score_fit) == pytest.approx(hand, abs=1e-4)
    assert result.sample_count == 2


def test_reject_both_excluded_and_counted(tmp_path: Path) -> None:
    dim = len(feature_keys())
    kit_a = "a" * 64
    kit_b = "b" * 64
    kit_c = "c" * 64
    records = [
        _base_record(
            kit_a=kit_a,
            kit_b=kit_b,
            vote="1",
            delta=[0.5] + [0.0] * (dim - 1),
        ),
        _base_record(
            kit_a=kit_a,
            kit_b=kit_c,
            vote="x",
            delta=[0.1] + [0.0] * (dim - 1),
        ),
        _base_record(
            kit_a=kit_b,
            kit_b=kit_c,
            vote="x",
            delta=[-0.2] + [0.0] * (dim - 1),
        ),
    ]
    log_path = _write_log(tmp_path / "reject.jsonl", records)
    result = fit(log_path, default_prior(), calibration=_calibration())
    assert result.rejected_count == 2
    assert result.sample_count == 1


def test_repeat_pairs_consistency_ratio(tmp_path: Path) -> None:
    dim = len(feature_keys())
    zero = [0.0] * dim
    # Pair (a,b) appears three times: two agree with the first, one disagrees.
    # Pair (c,d) appears once → not a repeat.
    a, b, c, d = "a" * 64, "b" * 64, "c" * 64, "d" * 64
    records = [
        _base_record(kit_a=a, kit_b=b, vote="1", delta=zero, play_order=[a, b]),
        _base_record(kit_a=a, kit_b=b, vote="1", delta=zero, play_order=[a, b]),
        _base_record(kit_a=a, kit_b=b, vote="2", delta=zero, play_order=[a, b]),
        _base_record(kit_a=c, kit_b=d, vote="1", delta=zero, play_order=[c, d]),
    ]
    log_path = _write_log(tmp_path / "consistency.jsonl", records)
    result = fit(log_path, default_prior(), calibration=_calibration())
    # Two repeats after the first: one agrees, one disagrees → 1/2.
    assert result.consistency == pytest.approx(0.5)


def test_output_json_has_no_path_like_strings(tmp_path: Path) -> None:
    dim = len(feature_keys())
    records = [
        _base_record(
            kit_a="a" * 64,
            kit_b="b" * 64,
            vote="1",
            delta=[0.25] + [0.0] * (dim - 1),
        )
    ]
    log_path = _write_log(tmp_path / "out.jsonl", records)
    result = fit(log_path, default_prior(), calibration=_calibration())
    out = tmp_path / "kit-weights.json"
    save_weights(result, out)
    payload = json.loads(out.read_text(encoding="utf-8"))
    validate_weights_payload(payload)

    def scan(value: object) -> None:
        if isinstance(value, str):
            assert not is_path_like(value), value
            assert "/" not in value and "\\" not in value
            return
        if isinstance(value, dict):
            for key, item in value.items():
                scan(key)
                scan(item)
            return
        if isinstance(value, list):
            for item in value:
                scan(item)

    scan(payload)
    assert set(payload["weights"]) == set(feature_keys())
    assert payload["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert isinstance(payload["sample_count"], int)
    assert "held_out_accuracy" in payload
    assert "consistency" in payload


def test_schema_version_mismatch_is_reported(tmp_path: Path) -> None:
    dim = len(feature_keys())
    # Wrong calibration_version in the log.
    records = [
        _base_record(
            kit_a="a" * 64,
            kit_b="b" * 64,
            vote="1",
            delta=[0.0] * dim,
            calibration_version=CALIBRATION_VERSION + 99,
        )
    ]
    log_path = _write_log(tmp_path / "mismatch.jsonl", records)
    with pytest.raises(PreferencesSchemaError, match="feature schema mismatch"):
        fit(log_path, default_prior(), calibration=_calibration())

    # Wrong feature_difference length.
    bad = _base_record(
        kit_a="a" * 64,
        kit_b="b" * 64,
        vote="1",
        delta=[0.0] * (dim - 1),
    )
    # Bypass validate_rating length check by writing raw JSONL.
    raw_path = tmp_path / "bad_len.jsonl"
    raw_path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(PreferencesSchemaError, match="feature schema mismatch"):
        fit(raw_path, default_prior(), calibration=_calibration())


def test_fit_is_deterministic(tmp_path: Path) -> None:
    dim = len(feature_keys())
    rng = np.random.default_rng(7)
    records = [
        _base_record(
            kit_a=f"{i:064x}",
            kit_b=f"{(i + 50):064x}",
            vote="1" if i % 2 == 0 else "2",
            delta=rng.normal(0.0, 1.0, size=dim).tolist(),
        )
        for i in range(20)
    ]
    log_path = _write_log(tmp_path / "det.jsonl", records)
    a = fit(log_path, default_prior(), calibration=_calibration())
    b = fit(log_path, default_prior(), calibration=_calibration())
    assert prior_vector(a.weights).tolist() == prior_vector(b.weights).tolist()
    assert a.lambda_ == b.lambda_
    assert a.held_out_accuracy == b.held_out_accuracy


def test_solve_picks_up_weights_file_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preset = load_preset("jungle")
    breaks = _wide_breaks(style="jungle", bpm=165)
    rows = _synthetic_pool()
    cal = compute_calibration(rows)

    # Absent file → folklore-only score (no preference detail).
    monkeypatch.chdir(tmp_path)
    assert load_weights() is None
    baseline = build_kits(breaks, rows, preset, n=1, seed=39, calibration=cal)
    assert "preference" not in baseline[0].scores.details

    # Present file with a non-zero weight on kick centroid → preference term.
    weights = default_prior()
    weights["kick.spectral_centroid_hz"] = 5.0
    result = FitResult(
        weights=weights,
        sample_count=10,
        held_out_accuracy=0.9,
        consistency=1.0,
        rejected_count=0,
        lambda_=0.1,
        log_version=1,
        calibration_version=CALIBRATION_VERSION,
        prior_version=1,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
    )
    weights_path = tmp_path / "data" / "private" / "kit-weights.json"
    save_weights(result, weights_path)
    assert weights_path.as_posix().endswith("data/private/kit-weights.json")

    loaded = build_kits(
        breaks,
        rows,
        preset,
        n=1,
        seed=39,
        calibration=cal,
        preference_weights_path=weights_path,
    )
    assert "preference" in loaded[0].scores.details

    # Explicit path that is missing still falls back cleanly.
    missing = tmp_path / "missing-weights.json"
    fallback = build_kits(
        breaks,
        rows,
        preset,
        n=1,
        seed=39,
        calibration=cal,
        preference_weights_path=missing,
    )
    assert "preference" not in fallback[0].scores.details
    assert fallback[0].scores.total == pytest.approx(baseline[0].scores.total)

    # score_partial with explicit weights adds preference.
    assignment = {
        role: next(row for row in rows if row["class"] == role)
        for role in ("kick", "snare", "hat", "perc")
    }
    folklore = score_partial(
        assignment, preset=preset, calibration=cal, features=rows
    )
    with_pref = score_partial(
        assignment,
        preset=preset,
        calibration=cal,
        features=rows,
        preference_weights=weights,
    )
    assert with_pref.total != pytest.approx(folklore.total)
    assert "preference" in with_pref.details


def test_cli_writes_private_weights(tmp_path: Path) -> None:
    dim = len(feature_keys())
    log_path = _write_log(
        tmp_path / "cli.jsonl",
        [
            _base_record(
                kit_a="a" * 64,
                kit_b="b" * 64,
                vote="1",
                delta=[0.3] + [0.0] * (dim - 1),
            )
        ],
    )
    out = tmp_path / "data" / "private" / "kit-weights.json"
    cal_path = tmp_path / "calibration.json"
    cal_path.write_text(json.dumps(_calibration()), encoding="utf-8")
    code = learn_main(
        ["--log", str(log_path), "--output", str(out), "--calibration", str(cal_path)]
    )
    assert code == 0
    assert out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    validate_weights_payload(payload)


def test_all_zero_feature_differences_warn(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dim = len(feature_keys())
    log_path = _write_log(
        tmp_path / "zeros.jsonl",
        [
            _base_record(kit_a="a" * 64, kit_b="b" * 64, vote="1", delta=[0.0] * dim),
            _base_record(kit_a="a" * 64, kit_b="c" * 64, vote="2", delta=[0.0] * dim),
        ],
    )
    result = fit(log_path, calibration=_calibration())
    assert DEGENERATE_FEATURES_WARNING in result.warnings
    assert all(value == 0.0 for value in result.weights.values())

    cal_path = tmp_path / "calibration.json"
    cal_path.write_text(json.dumps(_calibration()), encoding="utf-8")
    out = tmp_path / "data" / "private" / "kit-weights.json"
    code = learn_main(
        ["--log", str(log_path), "--output", str(out), "--calibration", str(cal_path)]
    )
    assert code == 0
    assert "all zeros" in capsys.readouterr().err


def test_some_nonzero_feature_difference_does_not_warn(tmp_path: Path) -> None:
    dim = len(feature_keys())
    log_path = _write_log(
        tmp_path / "mixed.jsonl",
        [
            _base_record(kit_a="a" * 64, kit_b="b" * 64, vote="1", delta=[0.0] * dim),
            _base_record(
                kit_a="a" * 64, kit_b="c" * 64, vote="2", delta=[0.3] + [0.0] * (dim - 1)
            ),
        ],
    )
    result = fit(log_path, calibration=_calibration())
    assert DEGENERATE_FEATURES_WARNING not in result.warnings


def test_standardise_difference_uses_calibration_iqr() -> None:
    cal = _calibration()
    scales = standardisation_scales(cal)
    assert scales.shape == (len(feature_keys()),)
    assert float(scales[0]) == pytest.approx(1.0)
    delta = [2.0] + [0.0] * (len(feature_keys()) - 1)
    z = standardise_difference(delta, scales)
    assert float(z[0]) == pytest.approx(2.0)


def test_default_weights_file_constant() -> None:
    assert WEIGHTS_FILE.as_posix() == "data/private/kit-weights.json"


def test_kit_weights_record_space_and_load_legacy_without_it(tmp_path: Path) -> None:
    result = FitResult(
        weights=default_prior(),
        sample_count=0,
        held_out_accuracy=None,
        consistency=None,
        rejected_count=0,
        lambda_=1.0,
        log_version=1,
        calibration_version=CALIBRATION_VERSION,
        prior_version=1,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
    )
    out = save_weights(result, tmp_path / "kit-weights.json")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["space"] == "kit"

    del payload["space"]
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(payload), encoding="utf-8")
    assert load_weights(legacy) == default_prior()
    assert validate_weights_payload(payload)["space"] == "kit"
