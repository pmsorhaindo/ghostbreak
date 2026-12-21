"""Private Bradley–Terry kit-scoring weights from blind A/B votes (#84).

Model: ``P(A ≻ B) = σ(wᵀ (φ(A) − φ(B)))`` on standardised feature
differences from the #80 ratings log. Fit with L-BFGS-B and L2 shrinkage
toward a prior ``w0``; choose the shrinkage strength by cross-validation.

Weights stay under ``data/private/`` (gitignored). Whether Splice terms reach
a handful of scoring weights is open under #36 — until then, never commit or
publish them.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ghostbreak.audition.features import feature_keys
from ghostbreak.audition.ratings import RATINGS_FILE, is_path_like, validate_rating
from ghostbreak.samples.features import CALIBRATION_VERSION, DEFAULT_CALIBRATION

WEIGHTS_FILE = Path("data/private/kit-weights.json")

# Bump when ``feature_keys()`` layout changes, or the ratings log schema for
# preference fitting changes in a way that invalidates old difference vectors.
FEATURE_SCHEMA_VERSION = 1
LOG_VERSION = 1
PRIOR_VERSION = 1

# Small λ grid for shrinkage CV (deterministic order).
LAMBDA_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3)
CV_FOLDS = 5
_IQR_FLOOR = 1e-8


DEGENERATE_FEATURES_WARNING = (
    "every logged feature_difference is all zeros, so the votes carry no kit "
    "information and the weights stay at the prior; the ratings were likely "
    "logged without a descriptor cache (re-run ghostbreak-audition with "
    "--features pointing at sample-features.json)"
)


class PreferencesSchemaError(ValueError):
    """Log feature schema or calibration version does not match the expected one."""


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

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", dict(self.weights))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def to_json(self) -> dict[str, Any]:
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
            "weights": {key: float(self.weights[key]) for key in feature_keys()},
        }
        validate_weights_payload(payload)
        return payload


@dataclass(frozen=True)
class _Observation:
    """One vote usable for the likelihood (``x`` excluded)."""

    delta: np.ndarray  # standardised φA − φB
    vote: str  # "1", "2", or "t"
    # +1 means kit A preferred, -1 kit B, 0 tie (after resolving play_order).
    outcome: int
    kit_a_id: str
    kit_b_id: str
    pair_key: frozenset[str]


def default_prior() -> dict[str, float]:
    """Return the zero prior ``w0`` (ridge toward no feature preference)."""

    return {key: 0.0 for key in feature_keys()}


def prior_vector(prior: Mapping[str, float] | Sequence[float]) -> np.ndarray:
    """Coerce a prior mapping or sequence into a dense vector over ``feature_keys``."""

    keys = feature_keys()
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


def weights_from_vector(vector: np.ndarray | Sequence[float]) -> dict[str, float]:
    """Map a dense weight vector onto ``feature_keys`` names."""

    keys = feature_keys()
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.shape[0] != len(keys):
        raise ValueError(
            f"weight vector length {arr.shape[0]} != feature dimension {len(keys)}"
        )
    return {key: float(arr[index]) for index, key in enumerate(keys)}


def standardisation_scales(
    calibration: Mapping[str, Any] | None,
) -> np.ndarray:
    """Per-feature IQR scales from frozen #77 calibration percentiles.

    Scale for ``role.field`` is ``max(p75 − p25, floor)``. Missing anchors
    use 1.0 so the corresponding difference is left unscaled.
    """

    keys = feature_keys()
    scales = np.ones(len(keys), dtype=np.float64)
    roles = {}
    if calibration is not None:
        raw_roles = calibration.get("roles", {})
        if isinstance(raw_roles, Mapping):
            roles = raw_roles
    for index, key in enumerate(keys):
        role, _, field_name = key.partition(".")
        anchors = roles.get(role, {}).get(field_name)
        if not isinstance(anchors, Mapping):
            continue
        if "p25" in anchors and "p75" in anchors:
            iqr = float(anchors["p75"]) - float(anchors["p25"])
            scales[index] = max(abs(iqr), _IQR_FLOOR)
    return scales


def standardise_difference(
    delta: Sequence[float],
    scales: np.ndarray,
) -> np.ndarray:
    """Return ``(φA − φB) / scale`` with frozen calibration scales."""

    arr = np.asarray(delta, dtype=np.float64).reshape(-1)
    if arr.shape[0] != scales.shape[0]:
        raise PreferencesSchemaError(
            f"feature schema mismatch: difference length {arr.shape[0]} "
            f"!= expected {scales.shape[0]} (feature_schema_version "
            f"{FEATURE_SCHEMA_VERSION})"
        )
    return arr / scales


def log_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable ``log σ(x)``."""

    x_arr = np.asarray(x, dtype=np.float64)
    # log(expit(x)) = -softplus(-x)
    return -np.logaddexp(0.0, -x_arr)


def tie_log_likelihood(score: float) -> float:
    """Tie contribution: ``0.5 * [log σ(s) + log σ(−s)]``."""

    return float(0.5 * (log_sigmoid(score) + log_sigmoid(-score)))


def fit(
    log_path: Path | str,
    prior: Mapping[str, float] | Sequence[float] | None = None,
    *,
    calibration: Mapping[str, Any] | Path | None = None,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
    n_folds: int = CV_FOLDS,
    expected_calibration_version: int = CALIBRATION_VERSION,
    expected_feature_schema_version: int = FEATURE_SCHEMA_VERSION,
) -> FitResult:
    """Fit regularised Bradley–Terry weights from a ratings JSONL log.

    An empty log returns exactly ``w0``. Schema / calibration mismatches are
    reported via :class:`PreferencesSchemaError` rather than silently refit.
    """

    w0 = prior_vector(default_prior() if prior is None else prior)
    cal = _resolve_calibration(calibration)
    cal_version = int(cal.get("calibration_version", CALIBRATION_VERSION)) if cal else (
        expected_calibration_version
    )
    scales = standardisation_scales(cal)
    records = _read_log(Path(log_path))
    warnings: list[str] = []

    if not records:
        return FitResult(
            weights=weights_from_vector(w0),
            sample_count=0,
            held_out_accuracy=None,
            consistency=None,
            rejected_count=0,
            lambda_=float(lambda_grid[0]) if lambda_grid else 1.0,
            log_version=LOG_VERSION,
            calibration_version=cal_version,
            prior_version=PRIOR_VERSION,
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            warnings=tuple(warnings),
        )

    _report_schema_mismatches(
        records,
        expected_calibration_version=expected_calibration_version,
        expected_feature_schema_version=expected_feature_schema_version,
        expected_dim=len(feature_keys()),
    )

    observations, rejected_count = _observations_from_records(records, scales)
    consistency = _rater_consistency(records)

    if not observations:
        return FitResult(
            weights=weights_from_vector(w0),
            sample_count=0,
            held_out_accuracy=None,
            consistency=consistency,
            rejected_count=rejected_count,
            lambda_=float(lambda_grid[0]) if lambda_grid else 1.0,
            log_version=LOG_VERSION,
            calibration_version=cal_version,
            prior_version=PRIOR_VERSION,
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            warnings=tuple(warnings),
        )

    if not any(np.any(obs.delta) for obs in observations):
        warnings.append(DEGENERATE_FEATURES_WARNING)

    deltas = np.stack([obs.delta for obs in observations], axis=0)
    outcomes = np.asarray([obs.outcome for obs in observations], dtype=np.int8)
    votes = [obs.vote for obs in observations]

    best_lambda, held_out = _select_lambda(
        deltas, outcomes, votes, w0, lambda_grid=lambda_grid, n_folds=n_folds
    )
    weights = _fit_weights(deltas, outcomes, votes, w0, float(best_lambda))

    return FitResult(
        weights=weights_from_vector(weights),
        sample_count=len(observations),
        held_out_accuracy=held_out,
        consistency=consistency,
        rejected_count=rejected_count,
        lambda_=float(best_lambda),
        log_version=LOG_VERSION,
        calibration_version=cal_version,
        prior_version=PRIOR_VERSION,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        warnings=tuple(warnings),
    )


def save_weights(
    result: FitResult,
    path: Path | None = None,
) -> Path:
    """Write ``kit-weights.json`` under ``data/private/`` (no paths/audio)."""

    target = WEIGHTS_FILE if path is None else Path(path)
    _assert_private_weights_path(target)
    if target.is_symlink():
        raise ValueError("refusing to write kit weights through a symlink")
    payload = result.to_json()
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    target.write_text(text, encoding="utf-8")
    return target


def load_weights(path: Path | None = None) -> dict[str, float] | None:
    """Load preference weights from ``kit-weights.json``, or ``None`` if absent."""

    target = WEIGHTS_FILE if path is None else Path(path)
    if not target.exists():
        return None
    payload = json.loads(target.read_text(encoding="utf-8"))
    validated = validate_weights_payload(payload)
    return dict(validated["weights"])


def load_fit_result(path: Path | None = None) -> FitResult | None:
    """Load a full :class:`FitResult` from disk, or ``None`` if absent."""

    target = WEIGHTS_FILE if path is None else Path(path)
    if not target.exists():
        return None
    payload = validate_weights_payload(
        json.loads(target.read_text(encoding="utf-8"))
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
    )


def validate_weights_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a weights document and reject path-like strings."""

    if not isinstance(payload, Mapping):
        raise ValueError("kit weights must be a JSON object")
    required = {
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
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"kit weights missing {missing}")
    unknown = sorted(set(payload) - required)
    if unknown:
        raise ValueError(f"kit weights has unknown keys: {unknown}")

    weights_raw = payload["weights"]
    if not isinstance(weights_raw, Mapping):
        raise ValueError("weights must be an object")
    keys = feature_keys()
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
    _reject_path_like(out, where="kit-weights")
    return out


def preference_score(
    feature_vector: Sequence[float],
    weights: Mapping[str, float] | Sequence[float],
    *,
    calibration: Mapping[str, Any] | None = None,
) -> float:
    """Return ``wᵀ z`` for a (possibly partial) kit feature vector."""

    scales = standardisation_scales(calibration)
    z = standardise_difference(feature_vector, scales)
    w = prior_vector(weights)
    return float(np.dot(w, z))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: ``ghostbreak-learn``."""

    parser = argparse.ArgumentParser(
        prog="ghostbreak-learn",
        description=(
            "Fit private Bradley–Terry kit-scoring weights from "
            "data/private/ratings/kit-ab.jsonl (#84)."
        ),
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=RATINGS_FILE,
        help=f"ratings JSONL (default {RATINGS_FILE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=WEIGHTS_FILE,
        help=f"weights JSON (default {WEIGHTS_FILE})",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION,
        help=f"frozen calibration JSON (default {DEFAULT_CALIBRATION})",
    )
    parser.add_argument(
        "--prior",
        type=Path,
        default=None,
        help="optional JSON object of prior weights (default: zeros)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    prior: Mapping[str, float] | None = None
    if args.prior is not None:
        raw = json.loads(args.prior.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("prior file must be a JSON object")
        if "weights" in raw and isinstance(raw["weights"], Mapping):
            prior = {str(k): float(v) for k, v in raw["weights"].items()}
        else:
            prior = {str(k): float(v) for k, v in raw.items()}

    try:
        result = fit(args.log, prior, calibration=args.calibration)
    except PreferencesSchemaError as exc:
        print(f"schema mismatch: {exc}", file=sys.stderr)
        return 2

    path = save_weights(result, args.output)
    accuracy = (
        "n/a" if result.held_out_accuracy is None else f"{result.held_out_accuracy:.3f}"
    )
    consistency = (
        "n/a" if result.consistency is None else f"{result.consistency:.3f}"
    )
    print(
        f"wrote {path} samples={result.sample_count} "
        f"rejected={result.rejected_count} held_out_accuracy={accuracy} "
        f"consistency={consistency} lambda={result.lambda_:.4g}"
    )
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _resolve_calibration(
    calibration: Mapping[str, Any] | Path | None,
) -> dict[str, Any] | None:
    if calibration is None:
        return _load_calibration_json(DEFAULT_CALIBRATION)
    if isinstance(calibration, Mapping):
        return dict(calibration)
    path = Path(calibration)
    if not path.exists():
        return None
    return _load_calibration_json(path)


def _load_calibration_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "roles" not in payload:
        raise ValueError("calibration must be a JSON object with roles")
    return payload


def _read_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at line {line_no}: {exc}") from exc
        try:
            records.append(validate_rating(raw))
        except ValueError as exc:
            message = str(exc)
            if "feature_difference" in message:
                raise PreferencesSchemaError(
                    f"feature schema mismatch at line {line_no}: {exc}"
                ) from exc
            raise ValueError(f"invalid rating at line {line_no}: {exc}") from exc
    return records


def _report_schema_mismatches(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_calibration_version: int,
    expected_feature_schema_version: int,
    expected_dim: int,
) -> None:
    for index, record in enumerate(records):
        diff = record.get("feature_difference")
        if not isinstance(diff, Sequence) or isinstance(diff, (str, bytes)):
            raise PreferencesSchemaError(
                f"feature schema mismatch at record {index}: "
                "feature_difference is not a sequence"
            )
        if len(diff) != expected_dim:
            raise PreferencesSchemaError(
                f"feature schema mismatch at record {index}: "
                f"difference length {len(diff)} != expected {expected_dim} "
                f"(feature_schema_version {expected_feature_schema_version})"
            )
        schema_ver = record.get("feature_schema_version")
        if schema_ver is not None and int(schema_ver) != expected_feature_schema_version:
            raise PreferencesSchemaError(
                f"feature schema mismatch at record {index}: "
                f"log feature_schema_version {schema_ver} != "
                f"expected {expected_feature_schema_version}"
            )
        cal_ver = int(record["calibration_version"])
        if cal_ver != expected_calibration_version:
            raise PreferencesSchemaError(
                f"feature schema mismatch at record {index}: "
                f"calibration_version {cal_ver} != expected "
                f"{expected_calibration_version}"
            )


def _observations_from_records(
    records: Sequence[Mapping[str, Any]],
    scales: np.ndarray,
) -> tuple[list[_Observation], int]:
    observations: list[_Observation] = []
    rejected = 0
    for record in records:
        vote = str(record["vote"])
        if vote == "x":
            rejected += 1
            continue
        delta = standardise_difference(record["feature_difference"], scales)
        kit_a = str(record["kit_a_id"])
        kit_b = str(record["kit_b_id"])
        play_order = list(record["play_order"])
        outcome = _vote_outcome(vote, kit_a=kit_a, kit_b=kit_b, play_order=play_order)
        observations.append(
            _Observation(
                delta=delta,
                vote=vote,
                outcome=outcome,
                kit_a_id=kit_a,
                kit_b_id=kit_b,
                pair_key=frozenset((kit_a, kit_b)),
            )
        )
    return observations, rejected


def _vote_outcome(
    vote: str,
    *,
    kit_a: str,
    kit_b: str,
    play_order: Sequence[str],
) -> int:
    """Map a vote to +1 (A preferred), -1 (B preferred), or 0 (tie)."""

    if vote == "t":
        return 0
    if vote not in {"1", "2"}:
        raise ValueError(f"unexpected vote {vote!r}")
    if len(play_order) != 2:
        raise ValueError("play_order must list two kit ids")
    winner = play_order[0] if vote == "1" else play_order[1]
    if winner == kit_a:
        return 1
    if winner == kit_b:
        return -1
    raise ValueError("play_order kits do not match kit_a_id / kit_b_id")


def _rater_consistency(records: Sequence[Mapping[str, Any]]) -> float | None:
    """Agreeing repeats ÷ repeats over pairs that appear more than once."""

    by_pair: dict[frozenset[str], list[str]] = {}
    for record in records:
        key = frozenset((str(record["kit_a_id"]), str(record["kit_b_id"])))
        outcome = _canonical_outcome(record)
        by_pair.setdefault(key, []).append(outcome)

    repeats = 0
    agreeing = 0
    for outcomes in by_pair.values():
        if len(outcomes) < 2:
            continue
        reference = outcomes[0]
        for later in outcomes[1:]:
            repeats += 1
            if later == reference:
                agreeing += 1
    if repeats == 0:
        return None
    return agreeing / repeats


def _canonical_outcome(record: Mapping[str, Any]) -> str:
    vote = str(record["vote"])
    if vote in {"t", "x"}:
        return vote
    play_order = list(record["play_order"])
    winner = play_order[0] if vote == "1" else play_order[1]
    return f"win:{winner}"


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
            # d/ds 0.5 (log σ(s) + log σ(-s)) = 0.5 (σ(-s) - σ(s)) = 0.5 - σ(s)
            # Wait: σ'(via logσ): d logσ(s)/ds = σ(-s) = 1-σ(s)
            # d logσ(-s)/ds = -σ(s)
            # so d/ds 0.5(...) = 0.5 ((1-σ(s)) - σ(s)) = 0.5 - σ(s)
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


def _assert_private_weights_path(path: Path) -> None:
    """Require relative outputs under ``data/private/``; absolute paths are ok (tests)."""

    if path.is_absolute():
        return
    if ".." in path.parts:
        raise ValueError(f"kit weights path must not contain '..': {path}")
    normalised = path.as_posix()
    if normalised == "data/private/kit-weights.json" or normalised.startswith(
        "data/private/"
    ):
        return
    raise ValueError(
        "kit weights must live under data/private/ "
        f"(got {path})"
    )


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
    "FEATURE_SCHEMA_VERSION",
    "LAMBDA_GRID",
    "LOG_VERSION",
    "PRIOR_VERSION",
    "PreferencesSchemaError",
    "WEIGHTS_FILE",
    "FitResult",
    "default_prior",
    "fit",
    "load_fit_result",
    "load_weights",
    "log_sigmoid",
    "main",
    "preference_score",
    "prior_vector",
    "save_weights",
    "standardisation_scales",
    "standardise_difference",
    "tie_log_likelihood",
    "validate_weights_payload",
    "weights_from_vector",
]
