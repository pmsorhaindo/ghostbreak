"""Shared Bradley–Terry core for private A/B preference weights (#84, #104).

Model: ``P(A ≻ B) = σ(wᵀ (φ(A) − φ(B)))`` on standardised feature
differences. Fit with L-BFGS-B and L2 shrinkage toward a prior ``w0``; the
shrinkage strength is chosen by cross-validation.

This module knows nothing about kits or patterns. A :class:`FeatureSpace`
names the ordered feature keys, callers turn their own rating logs into
:class:`Observation` rows, and the weights document records which space it
belongs to via a ``"space"`` field. Documents written before that field
existed load as :data:`LEGACY_SPACE` (``"kit"``).

Weights stay under ``data/private/`` (gitignored); see #36 before ever
committing or publishing them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ghostbreak.audition.ratings import is_path_like

# Weights documents written before the ``"space"`` field existed were kit-only.
LEGACY_SPACE = "kit"

# Small λ grid for shrinkage CV (deterministic order).
LAMBDA_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3)
CV_FOLDS = 5

PRIVATE_DIR = "data/private/"


@dataclass(frozen=True)
class FeatureSpace:
    """A named, ordered set of feature keys that weights are defined over."""

    name: str
    keys: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("feature space name must be non-empty")
        object.__setattr__(self, "keys", tuple(self.keys))
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("feature space keys must be unique")

    @property
    def dim(self) -> int:
        return len(self.keys)

    def default_prior(self) -> dict[str, float]:
        """Return the zero prior ``w0`` (ridge toward no feature preference)."""

        return {key: 0.0 for key in self.keys}

    def prior_vector(
        self, prior: Mapping[str, float] | Sequence[float]
    ) -> np.ndarray:
        """Coerce a prior mapping or sequence into a dense vector over ``keys``."""

        keys = self.keys
        if isinstance(prior, Mapping):
            missing = [key for key in keys if key not in prior]
            if missing:
                raise ValueError(f"prior missing keys: {missing[:5]}")
            return np.asarray([float(prior[key]) for key in keys], dtype=np.float64)
        if isinstance(prior, Sequence) and not isinstance(prior, (str, bytes)):
            if len(prior) != len(keys):
                raise ValueError(
                    f"prior length {len(prior)} != feature dimension {len(keys)}"
                )
            return np.asarray([float(x) for x in prior], dtype=np.float64)
        raise TypeError("prior must be a mapping or a sequence of floats")

    def weights_from_vector(
        self, vector: np.ndarray | Sequence[float]
    ) -> dict[str, float]:
        """Map a dense weight vector onto ``keys``."""

        keys = self.keys
        arr = np.asarray(vector, dtype=np.float64).reshape(-1)
        if arr.shape[0] != len(keys):
            raise ValueError(
                f"weight vector length {arr.shape[0]} != feature dimension {len(keys)}"
            )
        return {key: float(arr[index]) for index, key in enumerate(keys)}


@dataclass(frozen=True)
class Observation:
    """One vote usable for the likelihood."""

    delta: np.ndarray  # standardised φA − φB
    vote: str  # "1", "2", or "t"
    # +1 means item A preferred, -1 item B, 0 tie (after resolving play_order).
    outcome: int
    item_a_id: str = ""
    item_b_id: str = ""

    @property
    def pair_key(self) -> frozenset[str]:
        return frozenset((self.item_a_id, self.item_b_id))


@dataclass(frozen=True)
class BTFit:
    """Raw output of :func:`fit` before any document metadata is attached."""

    weights: dict[str, float]
    lambda_: float
    held_out_accuracy: float | None
    sample_count: int
    degenerate: bool


@dataclass(frozen=True)
class FitResult:
    """Deterministic fit output (also the on-disk weights payload)."""

    weights: Mapping[str, float]
    sample_count: int
    held_out_accuracy: float | None
    consistency: float | None
    rejected_count: int
    lambda_: float
    log_version: int
    calibration_version: int
    prior_version: int
    feature_schema_version: int
    warnings: tuple[str, ...] = ()
    space: str = LEGACY_SPACE

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", dict(self.weights))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def to_json(self, space: FeatureSpace) -> dict[str, Any]:
        """Return the private weights document (no paths, no audio)."""

        payload = {
            "calibration_version": int(self.calibration_version),
            "consistency": self.consistency,
            "feature_schema_version": int(self.feature_schema_version),
            "held_out_accuracy": self.held_out_accuracy,
            "lambda": float(self.lambda_),
            "log_version": int(self.log_version),
            "prior_version": int(self.prior_version),
            "rejected_count": int(self.rejected_count),
            "sample_count": int(self.sample_count),
            "space": self.space,
            "weights": {key: float(self.weights[key]) for key in space.keys},
        }
        validate_weights_payload(payload, space)
        return payload


def log_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable ``log σ(x)``."""

    x_arr = np.asarray(x, dtype=np.float64)
    # log(expit(x)) = -softplus(-x)
    return -np.logaddexp(0.0, -x_arr)


def tie_log_likelihood(score: float) -> float:
    """Tie contribution: ``0.5 * [log σ(s) + log σ(−s)]``."""

    return float(0.5 * (log_sigmoid(score) + log_sigmoid(-score)))


def fit(
    observations: Sequence[Observation],
    space: FeatureSpace,
    prior: Mapping[str, float] | Sequence[float] | None = None,
    *,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
    n_folds: int = CV_FOLDS,
) -> BTFit:
    """Fit regularised Bradley–Terry weights from standardised observations.

    No observations returns exactly ``w0``.
    """

    w0 = space.prior_vector(space.default_prior() if prior is None else prior)

    if not observations:
        return BTFit(
            weights=space.weights_from_vector(w0),
            lambda_=float(lambda_grid[0]) if lambda_grid else 1.0,
            held_out_accuracy=None,
            sample_count=0,
            degenerate=False,
        )

    degenerate = not any(np.any(obs.delta) for obs in observations)

    deltas = np.stack([obs.delta for obs in observations], axis=0)
    outcomes = np.asarray([obs.outcome for obs in observations], dtype=np.int8)
    votes = [obs.vote for obs in observations]

    best_lambda, held_out = _select_lambda(
        deltas, outcomes, votes, w0, lambda_grid=lambda_grid, n_folds=n_folds
    )
    weights = _fit_weights(deltas, outcomes, votes, w0, float(best_lambda))

    return BTFit(
        weights=space.weights_from_vector(weights),
        lambda_=float(best_lambda),
        held_out_accuracy=held_out,
        sample_count=len(observations),
        degenerate=degenerate,
    )


def save_weights(result: FitResult, space: FeatureSpace, path: Path | str) -> Path:
    """Write a weights document under ``data/private/`` (no paths/audio)."""

    target = Path(path)
    _assert_private_weights_path(target, space)
    if target.is_symlink():
        raise ValueError(f"refusing to write {space.name} weights through a symlink")
    payload = result.to_json(space)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    target.write_text(text, encoding="utf-8")
    return target


def load_weights(path: Path | str, space: FeatureSpace) -> dict[str, float] | None:
    """Load weights for ``space``, or ``None`` if the file is absent."""

    target = Path(path)
    if not target.exists():
        return None
    payload = json.loads(target.read_text(encoding="utf-8"))
    validated = validate_weights_payload(payload, space)
    return dict(validated["weights"])


def load_fit_result(path: Path | str, space: FeatureSpace) -> FitResult | None:
    """Load a full :class:`FitResult` for ``space``, or ``None`` if absent."""

    target = Path(path)
    if not target.exists():
        return None
    payload = validate_weights_payload(
        json.loads(target.read_text(encoding="utf-8")), space
    )
    return FitResult(
        weights=payload["weights"],
        sample_count=int(payload["sample_count"]),
        held_out_accuracy=(
            None
            if payload["held_out_accuracy"] is None
            else float(payload["held_out_accuracy"])
        ),
        consistency=(
            None if payload["consistency"] is None else float(payload["consistency"])
        ),
        rejected_count=int(payload["rejected_count"]),
        lambda_=float(payload["lambda"]),
        log_version=int(payload["log_version"]),
        calibration_version=int(payload["calibration_version"]),
        prior_version=int(payload["prior_version"]),
        feature_schema_version=int(payload["feature_schema_version"]),
        space=str(payload["space"]),
    )


_REQUIRED_FIELDS = frozenset(
    {
        "weights",
        "sample_count",
        "held_out_accuracy",
        "consistency",
        "rejected_count",
        "lambda",
        "log_version",
        "calibration_version",
        "prior_version",
        "feature_schema_version",
    }
)


def validate_weights_payload(
    payload: Mapping[str, Any], space: FeatureSpace
) -> dict[str, Any]:
    """Validate a weights document for ``space`` and reject path-like strings.

    A missing ``"space"`` is read as :data:`LEGACY_SPACE`; the returned
    document always carries it.
    """

    label = f"{space.name} weights"
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    missing = sorted(_REQUIRED_FIELDS - set(payload))
    if missing:
        raise ValueError(f"{label} missing {missing}")
    unknown = sorted(set(payload) - _REQUIRED_FIELDS - {"space"})
    if unknown:
        raise ValueError(f"{label} has unknown keys: {unknown}")

    doc_space = payload.get("space", LEGACY_SPACE)
    if not isinstance(doc_space, str) or not doc_space:
        raise ValueError("space must be a non-empty string")
    if doc_space != space.name:
        raise ValueError(
            f"weights are for space {doc_space!r}, expected {space.name!r}"
        )

    weights_raw = payload["weights"]
    if not isinstance(weights_raw, Mapping):
        raise ValueError("weights must be an object")
    keys = space.keys
    missing_w = [key for key in keys if key not in weights_raw]
    if missing_w:
        raise ValueError(f"weights missing keys: {missing_w[:5]}")
    extra_w = sorted(set(weights_raw) - set(keys))
    if extra_w:
        raise ValueError(f"weights has unknown keys: {extra_w[:5]}")
    weights: dict[str, float] = {}
    for key in keys:
        value = weights_raw[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"weight {key!r} must be numeric")
        if not math.isfinite(float(value)):
            raise ValueError(f"weight {key!r} must be finite")
        weights[key] = float(value)

    def _opt_float(name: str) -> float | None:
        value = payload[name]
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number or null")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        return number

    def _nonneg_int(name: str) -> int:
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
        return value

    def _pos_float(name: str) -> float:
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{name} must be a non-negative finite number")
        return number

    out = {
        "weights": weights,
        "space": doc_space,
        "sample_count": _nonneg_int("sample_count"),
        "held_out_accuracy": _opt_float("held_out_accuracy"),
        "consistency": _opt_float("consistency"),
        "rejected_count": _nonneg_int("rejected_count"),
        "lambda": _pos_float("lambda"),
        "log_version": _nonneg_int("log_version"),
        "calibration_version": _nonneg_int("calibration_version"),
        "prior_version": _nonneg_int("prior_version"),
        "feature_schema_version": _nonneg_int("feature_schema_version"),
    }
    _reject_path_like(out, where=f"{space.name}-weights")
    return out


def _select_lambda(
    deltas: np.ndarray,
    outcomes: np.ndarray,
    votes: Sequence[str],
    w0: np.ndarray,
    *,
    lambda_grid: Sequence[float],
    n_folds: int,
) -> tuple[float, float]:
    n = deltas.shape[0]
    if n == 0:
        return float(lambda_grid[0]), 0.0
    folds = max(1, min(int(n_folds), n))
    # Deterministic fold ids from row index (no RNG).
    fold_ids = np.arange(n, dtype=np.int64) % folds

    best_lambda = float(lambda_grid[0])
    best_ll = -math.inf
    best_acc = 0.0
    for lam in lambda_grid:
        fold_lls: list[float] = []
        fold_accs: list[float] = []
        for fold in range(folds):
            test_mask = fold_ids == fold
            train_mask = ~test_mask
            if not np.any(train_mask) or not np.any(test_mask):
                continue
            train_votes = [votes[i] for i, flag in enumerate(train_mask) if flag]
            test_votes = [votes[i] for i, flag in enumerate(test_mask) if flag]
            w = _fit_weights(
                deltas[train_mask],
                outcomes[train_mask],
                train_votes,
                w0,
                float(lam),
            )
            # Held-out log-likelihood without the ridge term (predictive).
            fold_lls.append(
                -_neg_log_likelihood(
                    w,
                    deltas[test_mask],
                    outcomes[test_mask],
                    test_votes,
                    w0,
                    lam=0.0,
                )
            )
            fold_accs.append(
                _accuracy(
                    deltas[test_mask],
                    outcomes[test_mask],
                    test_votes,
                    w,
                )
            )
        mean_ll = float(np.mean(fold_lls)) if fold_lls else -math.inf
        mean_acc = float(np.mean(fold_accs)) if fold_accs else 0.0
        # Prefer higher held-out likelihood; ties → larger λ (more shrinkage).
        key = (mean_ll, float(lam))
        best_key = (best_ll, best_lambda)
        if key > best_key:
            best_ll = mean_ll
            best_lambda = float(lam)
            best_acc = mean_acc
    return best_lambda, best_acc


def _fit_weights(
    deltas: np.ndarray,
    outcomes: np.ndarray,
    votes: Sequence[str],
    w0: np.ndarray,
    lam: float,
) -> np.ndarray:
    """L-BFGS-B minimisation of negative BT log-likelihood + L2(w − w0)."""

    def objective(w: np.ndarray) -> float:
        return _neg_log_likelihood(w, deltas, outcomes, votes, w0, lam)

    def gradient(w: np.ndarray) -> np.ndarray:
        return _neg_log_likelihood_grad(w, deltas, outcomes, votes, w0, lam)

    result = minimize(
        objective,
        x0=np.array(w0, dtype=np.float64, copy=True),
        method="L-BFGS-B",
        jac=gradient,
        options={"ftol": 1e-12, "gtol": 1e-10, "maxiter": 500},
    )
    if not result.success and result.status not in {0, 1}:
        # Still return the best vector found; L-BFGS-B may stop on FTOL.
        pass
    return np.asarray(result.x, dtype=np.float64)


def _neg_log_likelihood(
    w: np.ndarray,
    deltas: np.ndarray,
    outcomes: np.ndarray,
    votes: Sequence[str],
    w0: np.ndarray,
    lam: float,
) -> float:
    scores = deltas @ w
    ll = 0.0
    for score, outcome, vote in zip(scores, outcomes, votes, strict=True):
        if vote == "t" or outcome == 0:
            ll += tie_log_likelihood(float(score))
        elif outcome > 0:
            ll += float(log_sigmoid(score))
        else:
            ll += float(log_sigmoid(-score))
    ridge = 0.5 * float(lam) * float(np.sum((w - w0) ** 2))
    return -ll + ridge


def _neg_log_likelihood_grad(
    w: np.ndarray,
    deltas: np.ndarray,
    outcomes: np.ndarray,
    votes: Sequence[str],
    w0: np.ndarray,
    lam: float,
) -> np.ndarray:
    scores = deltas @ w
    grad_ll = np.zeros_like(w)
    for delta, score, outcome, vote in zip(
        deltas, scores, outcomes, votes, strict=True
    ):
        if vote == "t" or outcome == 0:
            # d/ds 0.5 (log σ(s) + log σ(-s)) = 0.5 ((1 - σ(s)) - σ(s))
            #                                 = 0.5 - σ(s)
            weight = 0.5 - float(expit(score))
        elif outcome > 0:
            # d logσ(s)/ds = 1 - σ(s)
            weight = 1.0 - float(expit(score))
        else:
            # d logσ(-s)/ds = -σ(s)
            weight = -float(expit(score))
        grad_ll += weight * delta
    return -grad_ll + lam * (w - w0)


def _accuracy(
    deltas: np.ndarray,
    outcomes: np.ndarray,
    votes: Sequence[str],
    w: np.ndarray,
) -> float:
    """Held-out accuracy on decisive (non-tie) votes."""

    scores = deltas @ w
    correct = 0
    total = 0
    for score, outcome, vote in zip(scores, outcomes, votes, strict=True):
        if vote == "t" or outcome == 0:
            continue
        total += 1
        predicted = 1 if score >= 0.0 else -1
        if predicted == int(outcome):
            correct += 1
    if total == 0:
        return 0.0
    return correct / total


def _assert_private_weights_path(path: Path, space: FeatureSpace) -> None:
    """Require relative outputs under ``data/private/``; absolute paths are ok (tests)."""

    if path.is_absolute():
        return
    if ".." in path.parts:
        raise ValueError(f"{space.name} weights path must not contain '..': {path}")
    if path.as_posix().startswith(PRIVATE_DIR):
        return
    raise ValueError(f"{space.name} weights must live under {PRIVATE_DIR} (got {path})")


def _reject_path_like(value: object, *, where: str) -> None:
    if isinstance(value, str):
        if is_path_like(value):
            raise ValueError(f"path-like string rejected in {where}: {value!r}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _reject_path_like(key, where=f"{where}.key")
            _reject_path_like(item, where=f"{where}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            _reject_path_like(item, where=f"{where}[{index}]")


__all__ = [
    "CV_FOLDS",
    "LAMBDA_GRID",
    "LEGACY_SPACE",
    "BTFit",
    "FeatureSpace",
    "FitResult",
    "Observation",
    "fit",
    "load_fit_result",
    "load_weights",
    "log_sigmoid",
    "save_weights",
    "tie_log_likelihood",
    "validate_weights_payload",
]
