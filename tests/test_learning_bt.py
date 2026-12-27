"""Unit tests for the shared Bradley–Terry core (#104 F1-A)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from ghostbreak.learning import bt
from ghostbreak.learning.bt import FeatureSpace, FitResult, Observation

KEYS = ("a.x", "a.y", "b.z")


def _space(name: str = "toy") -> FeatureSpace:
    return FeatureSpace(name, KEYS)


def _result(space: str = "toy", **overrides: object) -> FitResult:
    fields: dict[str, object] = {
        "weights": {"a.x": 0.5, "a.y": -1.0, "b.z": 0.0},
        "sample_count": 4,
        "held_out_accuracy": 0.75,
        "consistency": None,
        "rejected_count": 1,
        "lambda_": 0.1,
        "log_version": 1,
        "calibration_version": 1,
        "prior_version": 1,
        "feature_schema_version": 1,
        "space": space,
    }
    fields.update(overrides)
    return FitResult(**fields)  # type: ignore[arg-type]


def _obs(delta: list[float], outcome: int, a: str = "p", b: str = "q") -> Observation:
    vote = "t" if outcome == 0 else ("1" if outcome > 0 else "2")
    return Observation(
        delta=np.asarray(delta, dtype=np.float64),
        vote=vote,
        outcome=outcome,
        item_a_id=a,
        item_b_id=b,
    )


# --- FeatureSpace ---------------------------------------------------------


def test_feature_space_basics() -> None:
    space = FeatureSpace("toy", ["a.x", "a.y"])  # type: ignore[arg-type]
    assert space.keys == ("a.x", "a.y")
    assert space.dim == 2
    assert space.default_prior() == {"a.x": 0.0, "a.y": 0.0}


def test_feature_space_rejects_bad_definitions() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        FeatureSpace("", KEYS)
    with pytest.raises(ValueError, match="unique"):
        FeatureSpace("toy", ("a", "a"))


def test_prior_vector_accepts_mapping_and_sequence() -> None:
    space = _space()
    from_map = space.prior_vector({"b.z": 3.0, "a.x": 1.0, "a.y": 2.0})
    assert from_map.tolist() == [1.0, 2.0, 3.0]
    assert space.prior_vector([1, 2, 3]).tolist() == [1.0, 2.0, 3.0]


def test_prior_vector_rejects_bad_input() -> None:
    space = _space()
    with pytest.raises(ValueError, match="prior missing keys"):
        space.prior_vector({"a.x": 1.0})
    with pytest.raises(ValueError, match="prior length 2"):
        space.prior_vector([1.0, 2.0])
    with pytest.raises(TypeError):
        space.prior_vector("abc")  # type: ignore[arg-type]


def test_weights_from_vector_round_trip() -> None:
    space = _space()
    weights = space.weights_from_vector(np.array([1.0, -2.0, 0.5]))
    assert weights == {"a.x": 1.0, "a.y": -2.0, "b.z": 0.5}
    assert space.prior_vector(weights).tolist() == [1.0, -2.0, 0.5]
    with pytest.raises(ValueError, match="weight vector length 2"):
        space.weights_from_vector([1.0, 2.0])


# --- Observation ----------------------------------------------------------


def test_observation_pair_key_is_order_free() -> None:
    forward = _obs([1.0, 0.0, 0.0], 1, a="p", b="q")
    backward = _obs([-1.0, 0.0, 0.0], -1, a="q", b="p")
    assert forward.pair_key == backward.pair_key == frozenset({"p", "q"})


def test_observation_is_frozen() -> None:
    obs = _obs([1.0, 0.0, 0.0], 1)
    with pytest.raises(AttributeError):
        obs.outcome = -1  # type: ignore[misc]


# --- likelihood helpers ---------------------------------------------------


def test_log_sigmoid_is_stable_and_tie_is_symmetric() -> None:
    assert float(bt.log_sigmoid(0.0)) == pytest.approx(math.log(0.5))
    assert float(bt.log_sigmoid(-800.0)) == pytest.approx(-800.0)
    assert float(bt.log_sigmoid(800.0)) == pytest.approx(0.0, abs=1e-12)
    assert bt.tie_log_likelihood(2.5) == pytest.approx(bt.tie_log_likelihood(-2.5))
    assert bt.tie_log_likelihood(0.0) == pytest.approx(math.log(0.5))


# --- fit ------------------------------------------------------------------


def test_fit_without_observations_returns_prior() -> None:
    space = _space()
    prior = {"a.x": 0.25, "a.y": -0.5, "b.z": 1.0}
    out = bt.fit([], space, prior, lambda_grid=(0.5, 5.0))
    assert out.weights == prior
    assert out.sample_count == 0
    assert out.held_out_accuracy is None
    assert out.lambda_ == 0.5
    assert out.degenerate is False


def test_fit_defaults_to_zero_prior_and_empty_grid_lambda() -> None:
    out = bt.fit([], _space(), lambda_grid=())
    assert out.weights == _space().default_prior()
    assert out.lambda_ == 1.0


def test_fit_learns_direction_of_preference() -> None:
    space = _space()
    observations = [
        _obs([1.0, 0.0, 0.0], 1),
        _obs([-1.0, 0.0, 0.0], -1),
        _obs([2.0, 0.5, 0.0], 1),
        _obs([-2.0, -0.5, 0.0], -1),
        _obs([0.0, 1.0, 0.0], 1),
        _obs([0.0, -1.0, 0.0], -1),
    ]
    out = bt.fit(observations, space)
    assert out.sample_count == 6
    assert out.degenerate is False
    assert out.weights["a.x"] > 0.0
    assert out.weights["a.y"] > 0.0
    assert abs(out.weights["b.z"]) < 1e-9
    assert out.held_out_accuracy == 1.0


def test_fit_is_deterministic_and_respects_prior_when_votes_are_ties() -> None:
    space = _space()
    observations = [_obs([1.0, 1.0, 1.0], 0), _obs([-1.0, 0.5, 0.0], 0)]
    first = bt.fit(observations, space)
    second = bt.fit(observations, space)
    assert first == second
    # Ties are symmetric in the score, so the zero prior is already optimal.
    assert all(abs(v) < 1e-6 for v in first.weights.values())


def test_fit_flags_all_zero_deltas_as_degenerate() -> None:
    zeros = [_obs([0.0, 0.0, 0.0], 1), _obs([0.0, 0.0, 0.0], -1)]
    out = bt.fit(zeros, _space())
    assert out.degenerate is True
    assert all(v == 0.0 for v in out.weights.values())


def test_larger_lambda_shrinks_toward_prior() -> None:
    space = _space()
    observations = [_obs([1.0, 0.0, 0.0], 1), _obs([-1.0, 0.0, 0.0], -1)] * 3
    loose = bt.fit(observations, space, lambda_grid=(1e-3,))
    tight = bt.fit(observations, space, lambda_grid=(1e3,))
    assert abs(tight.weights["a.x"]) < abs(loose.weights["a.x"])


def _votes(rows: int, dim: int, seed: int) -> list[Observation]:
    """Seeded noisy votes with ties, zero features and a "t" vote with an outcome."""

    rng = np.random.default_rng(seed)
    taste = rng.normal(size=dim)
    votes = []
    for index in range(rows):
        delta = np.clip(rng.normal(size=dim), -4.0, 4.0)
        delta[rng.random(dim) < 0.1] = 0.0
        outcome = 1 if rng.random() < 1.0 / (1.0 + math.exp(-delta @ taste)) else -1
        if index % 9 == 4:
            votes.append(Observation(delta, "t", outcome))
        else:
            votes.append(_obs(list(delta), 0 if index % 9 == 7 else outcome))
    return votes


def _reference_likelihood(w, votes, w0, lam) -> tuple[float, np.ndarray]:
    """Likelihood and gradient one vote at a time, straight from the model."""

    total = 0.0
    slope_sum = np.zeros_like(w)
    scores = np.stack([vote.delta for vote in votes]) @ w
    for vote, score in zip(votes, scores, strict=True):
        p = float(expit(score))
        if vote.vote == "t" or vote.outcome == 0:
            total += bt.tie_log_likelihood(float(score))
            slope_sum += (0.5 - p) * vote.delta
        elif vote.outcome > 0:
            total += float(bt.log_sigmoid(score))
            slope_sum += (1.0 - p) * vote.delta
        else:
            total += float(bt.log_sigmoid(-score))
            slope_sum += -p * vote.delta
    value = -total + 0.5 * lam * float(np.sum((w - w0) ** 2))
    return value, -slope_sum + lam * (w - w0)


@pytest.mark.parametrize("dim", (1, 3, 30))
@pytest.mark.parametrize("rows", (1, 2, 9, 200))
def test_likelihood_matches_the_per_vote_model(rows: int, dim: int) -> None:
    votes = _votes(rows, dim, seed=rows + dim)
    deltas = np.stack([vote.delta for vote in votes])
    outcomes = np.asarray([0 if v.vote == "t" else v.outcome for v in votes])
    rng = np.random.default_rng(dim)
    w0 = rng.normal(size=dim)
    for scale in (0.0, 1.0, 300.0):
        w = scale * rng.normal(size=dim)
        value, gradient = _reference_likelihood(w, votes, w0, 0.1)
        assert bt._neg_log_likelihood(w, deltas, outcomes, w0, 0.1) == pytest.approx(
            value, rel=1e-12
        )
        np.testing.assert_allclose(
            bt._neg_log_likelihood_grad(w, deltas, outcomes, w0, 0.1),
            gradient,
            rtol=1e-9,
            atol=1e-12,
        )


def test_a_tie_vote_ignores_its_outcome() -> None:
    space = _space()
    votes = _votes(40, 3, seed=5)
    as_ties = [
        Observation(v.delta, v.vote, 0 if v.vote == "t" else v.outcome) for v in votes
    ]
    assert any(v.vote == "t" and v.outcome != 0 for v in votes)
    assert bt.fit(votes, space) == bt.fit(as_ties, space)


def test_fit_work_does_not_grow_per_vote(monkeypatch: pytest.MonkeyPatch) -> None:
    """The likelihood is evaluated on arrays, not one Python call per vote."""

    calls = {"sigmoid": 0, "likelihood": 0}
    sigmoid, likelihood = bt.log_sigmoid, bt._neg_log_likelihood

    def counting_sigmoid(x):
        calls["sigmoid"] += 1
        return sigmoid(x)

    def counting_likelihood(*args, **kwargs):
        calls["likelihood"] += 1
        return likelihood(*args, **kwargs)

    monkeypatch.setattr(bt, "log_sigmoid", counting_sigmoid)
    monkeypatch.setattr(bt, "_neg_log_likelihood", counting_likelihood)
    bt.fit(_votes(300, 3, seed=2), _space())
    assert 0 < calls["sigmoid"] <= 3 * calls["likelihood"]


# --- weights save / load / validate --------------------------------------


def test_to_json_includes_space_and_round_trips(tmp_path: Path) -> None:
    space = _space()
    result = _result()
    payload = result.to_json(space)
    assert payload["space"] == "toy"
    assert set(payload["weights"]) == set(KEYS)

    out = tmp_path / "toy-weights.json"
    assert bt.save_weights(result, space, out) == out
    assert json.loads(out.read_text(encoding="utf-8")) == payload
    assert out.read_text(encoding="utf-8").endswith("}\n")

    assert bt.load_weights(out, space) == dict(result.weights)
    loaded = bt.load_fit_result(out, space)
    assert loaded == result


def test_load_absent_file_returns_none(tmp_path: Path) -> None:
    assert bt.load_weights(tmp_path / "nope.json", _space()) is None
    assert bt.load_fit_result(tmp_path / "nope.json", _space()) is None


def test_missing_space_loads_as_kit() -> None:
    kit = FeatureSpace("kit", KEYS)
    payload = _result("kit").to_json(kit)
    del payload["space"]
    validated = bt.validate_weights_payload(payload, kit)
    assert validated["space"] == "kit"
    assert bt.LEGACY_SPACE == "kit"


def test_legacy_file_without_space_loads_cleanly(tmp_path: Path) -> None:
    kit = FeatureSpace("kit", KEYS)
    payload = _result("kit").to_json(kit)
    del payload["space"]
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert bt.load_weights(path, kit) == {"a.x": 0.5, "a.y": -1.0, "b.z": 0.0}
    loaded = bt.load_fit_result(path, kit)
    assert loaded is not None
    assert loaded.space == "kit"


def test_legacy_file_is_rejected_for_other_spaces(tmp_path: Path) -> None:
    kit = FeatureSpace("kit", KEYS)
    payload = _result("kit").to_json(kit)
    del payload["space"]
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="space 'kit', expected 'pattern'"):
        bt.load_weights(path, FeatureSpace("pattern", KEYS))


def test_space_mismatch_is_rejected() -> None:
    payload = _result("toy").to_json(_space())
    with pytest.raises(ValueError, match="expected 'other'"):
        bt.validate_weights_payload(payload, _space("other"))
    payload["space"] = ""
    with pytest.raises(ValueError, match="space must be a non-empty string"):
        bt.validate_weights_payload(payload, _space())


def test_validate_rejects_malformed_documents() -> None:
    space = _space()
    good = _result().to_json(space)

    with pytest.raises(ValueError, match="toy weights must be a JSON object"):
        bt.validate_weights_payload([], space)  # type: ignore[arg-type]

    missing = {k: v for k, v in good.items() if k != "lambda"}
    with pytest.raises(ValueError, match="toy weights missing"):
        bt.validate_weights_payload(missing, space)

    with pytest.raises(ValueError, match="unknown keys"):
        bt.validate_weights_payload({**good, "extra": 1}, space)

    with pytest.raises(ValueError, match="weights must be an object"):
        bt.validate_weights_payload({**good, "weights": [1, 2, 3]}, space)

    with pytest.raises(ValueError, match="weights missing keys"):
        bt.validate_weights_payload(
            {**good, "weights": {"a.x": 0.0, "a.y": 0.0}}, space
        )

    with pytest.raises(ValueError, match="weights has unknown keys"):
        bt.validate_weights_payload(
            {**good, "weights": {**good["weights"], "c.w": 0.0}}, space
        )


def test_validate_rejects_bad_values() -> None:
    space = _space()
    good = _result().to_json(space)

    def with_weight(value: object) -> dict[str, object]:
        return {**good, "weights": {**good["weights"], "a.x": value}}

    with pytest.raises(ValueError, match="must be numeric"):
        bt.validate_weights_payload(with_weight("1"), space)
    with pytest.raises(ValueError, match="must be numeric"):
        bt.validate_weights_payload(with_weight(True), space)
    with pytest.raises(ValueError, match="must be finite"):
        bt.validate_weights_payload(with_weight(float("nan")), space)
    with pytest.raises(ValueError, match="must be finite"):
        bt.validate_weights_payload({**good, "held_out_accuracy": math.inf}, space)
    with pytest.raises(ValueError, match="number or null"):
        bt.validate_weights_payload({**good, "consistency": "high"}, space)
    with pytest.raises(TypeError, match="sample_count must be an integer"):
        bt.validate_weights_payload({**good, "sample_count": 1.5}, space)
    with pytest.raises(ValueError, match="non-negative"):
        bt.validate_weights_payload({**good, "rejected_count": -1}, space)
    with pytest.raises(ValueError, match="lambda must be a non-negative"):
        bt.validate_weights_payload({**good, "lambda": -1.0}, space)
    with pytest.raises(ValueError, match="lambda must be a number"):
        bt.validate_weights_payload({**good, "lambda": None}, space)


def test_validate_rejects_path_like_strings() -> None:
    space = FeatureSpace("toy", ("a.x", "a.y", "b/z"))
    good = {
        "weights": {"a.x": 0.0, "a.y": 0.0, "b/z": 0.0},
        "sample_count": 0,
        "held_out_accuracy": None,
        "consistency": None,
        "rejected_count": 0,
        "lambda": 1.0,
        "log_version": 1,
        "calibration_version": 1,
        "prior_version": 1,
        "feature_schema_version": 1,
        "space": "toy",
    }
    with pytest.raises(ValueError, match="path-like string rejected"):
        bt.validate_weights_payload(good, space)


def test_to_json_validates_before_returning() -> None:
    with pytest.raises(KeyError):
        _result(weights={"a.x": 1.0}).to_json(_space())
    with pytest.raises(ValueError, match="must be finite"):
        _result(weights={"a.x": math.nan, "a.y": 0.0, "b.z": 0.0}).to_json(_space())


def test_save_weights_path_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    space = _space()
    result = _result()

    with pytest.raises(ValueError, match="must live under data/private/"):
        bt.save_weights(result, space, Path("elsewhere/toy-weights.json"))
    with pytest.raises(ValueError, match="must not contain"):
        bt.save_weights(result, space, Path("data/private/../toy-weights.json"))

    monkeypatch.chdir(tmp_path)
    relative = Path("data/private/toy-weights.json")
    assert bt.save_weights(result, space, relative) == relative
    assert (tmp_path / relative).is_file()

    target = tmp_path / "linked.json"
    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    target.symlink_to(real)
    with pytest.raises(ValueError, match="through a symlink"):
        bt.save_weights(result, space, target)
