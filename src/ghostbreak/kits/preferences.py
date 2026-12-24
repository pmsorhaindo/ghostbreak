"""Private Bradley–Terry kit-scoring weights from blind A/B votes (#84).

Thin kit adapter over :mod:`ghostbreak.learning.bt` (#104): this module owns
the kit feature space, the #80 ratings-log reader, calibration scales and the
``ghostbreak-learn`` CLI; the likelihood, fit and weights document live in
the shared core.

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
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ghostbreak.audition.features import feature_keys
from ghostbreak.audition.ratings import RATINGS_FILE, validate_rating
from ghostbreak.learning import bt
from ghostbreak.learning.bt import log_sigmoid, tie_log_likelihood
from ghostbreak.samples.features import CALIBRATION_VERSION, DEFAULT_CALIBRATION

WEIGHTS_FILE = Path("data/private/kit-weights.json")

# Bump when ``feature_keys()`` layout changes, or the ratings log schema for
# preference fitting changes in a way that invalidates old difference vectors.
FEATURE_SCHEMA_VERSION = 1
LOG_VERSION = 1
PRIOR_VERSION = 1

LAMBDA_GRID = bt.LAMBDA_GRID
CV_FOLDS = bt.CV_FOLDS
_IQR_FLOOR = 1e-8


DEGENERATE_FEATURES_WARNING = (
    "every logged feature_difference is all zeros, so the votes carry no kit "
    "information and the weights stay at the prior; the ratings were likely "
    "logged without a descriptor cache (re-run ghostbreak-audition with "
    "--features pointing at sample-features.json)"
)


class PreferencesSchemaError(ValueError):
    """Log feature schema or calibration version does not match the expected one."""


KIT_SPACE_NAME = "kit"
_PATTERN_RATINGS_DEFAULT = "data/private/ratings/pattern-ab.jsonl"
_PATTERN_WEIGHTS_DEFAULT = "data/private/pattern-weights.json"


def kit_space() -> bt.FeatureSpace:
    """Return the kit :class:`~ghostbreak.learning.bt.FeatureSpace`."""

    return bt.FeatureSpace(KIT_SPACE_NAME, tuple(feature_keys()))


@dataclass(frozen=True)
class FitResult(bt.FitResult):
    """Kit-space fit output (also the on-disk weights payload)."""

    space: str = KIT_SPACE_NAME

    def to_json(  # type: ignore[override]
        self, space: bt.FeatureSpace | None = None
    ) -> dict[str, Any]:
        """Return the private weights document (no paths, no audio)."""

        return super().to_json(kit_space() if space is None else space)


def default_prior() -> dict[str, float]:
    """Return the zero prior ``w0`` (ridge toward no feature preference)."""

    return kit_space().default_prior()


def prior_vector(prior: Mapping[str, float] | Sequence[float]) -> np.ndarray:
    """Coerce a prior mapping or sequence into a dense vector over ``feature_keys``."""

    return kit_space().prior_vector(prior)


def weights_from_vector(vector: np.ndarray | Sequence[float]) -> dict[str, float]:
    """Map a dense weight vector onto ``feature_keys`` names."""

    return kit_space().weights_from_vector(vector)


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

    space = kit_space()
    w0 = space.prior_vector(space.default_prior() if prior is None else prior)
    cal = _resolve_calibration(calibration)
    cal_version = int(cal.get("calibration_version", CALIBRATION_VERSION)) if cal else (
        expected_calibration_version
    )
    scales = standardisation_scales(cal)
    records = _read_log(Path(log_path))
    warnings: list[str] = []

    def _result(
        weights: Mapping[str, float],
        *,
        sample_count: int,
        held_out_accuracy: float | None,
        consistency: float | None,
        rejected_count: int,
        lambda_: float,
    ) -> FitResult:
        return FitResult(
            weights=weights,
            sample_count=sample_count,
            held_out_accuracy=held_out_accuracy,
            consistency=consistency,
            rejected_count=rejected_count,
            lambda_=lambda_,
            log_version=LOG_VERSION,
            calibration_version=cal_version,
            prior_version=PRIOR_VERSION,
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            warnings=tuple(warnings),
        )

    if not records:
        return _result(
            space.weights_from_vector(w0),
            sample_count=0,
            held_out_accuracy=None,
            consistency=None,
            rejected_count=0,
            lambda_=float(lambda_grid[0]) if lambda_grid else 1.0,
        )

    _report_schema_mismatches(
        records,
        expected_calibration_version=expected_calibration_version,
        expected_feature_schema_version=expected_feature_schema_version,
        expected_dim=space.dim,
    )

    observations, rejected_count = _observations_from_records(records, scales)
    consistency = _rater_consistency(records)

    fitted = bt.fit(observations, space, prior, lambda_grid=lambda_grid, n_folds=n_folds)
    if fitted.degenerate:
        warnings.append(DEGENERATE_FEATURES_WARNING)

    return _result(
        fitted.weights,
        sample_count=fitted.sample_count,
        held_out_accuracy=fitted.held_out_accuracy,
        consistency=consistency,
        rejected_count=rejected_count,
        lambda_=fitted.lambda_,
    )


def save_weights(
    result: FitResult,
    path: Path | None = None,
) -> Path:
    """Write ``kit-weights.json`` under ``data/private/`` (no paths/audio)."""

    return bt.save_weights(
        result, kit_space(), WEIGHTS_FILE if path is None else Path(path)
    )


def load_weights(path: Path | None = None) -> dict[str, float] | None:
    """Load preference weights from ``kit-weights.json``, or ``None`` if absent."""

    return bt.load_weights(WEIGHTS_FILE if path is None else Path(path), kit_space())


def load_fit_result(path: Path | None = None) -> FitResult | None:
    """Load a full :class:`FitResult` from disk, or ``None`` if absent."""

    loaded = bt.load_fit_result(
        WEIGHTS_FILE if path is None else Path(path), kit_space()
    )
    if loaded is None:
        return None
    return FitResult(
        weights=loaded.weights,
        sample_count=loaded.sample_count,
        held_out_accuracy=loaded.held_out_accuracy,
        consistency=loaded.consistency,
        rejected_count=loaded.rejected_count,
        lambda_=loaded.lambda_,
        log_version=loaded.log_version,
        calibration_version=loaded.calibration_version,
        prior_version=loaded.prior_version,
        feature_schema_version=loaded.feature_schema_version,
    )


def validate_weights_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a kit weights document and reject path-like strings."""

    return bt.validate_weights_payload(payload, kit_space())


def preference_score(
    feature_vector: Sequence[float],
    weights: Mapping[str, float] | Sequence[float],
    *,
    calibration: Mapping[str, Any] | None = None,
) -> float:
    """Return ``wᵀ z`` for a (possibly partial) kit feature vector."""

    return preference_scorer(weights, calibration=calibration)(feature_vector)


def preference_scorer(
    weights: Mapping[str, float] | Sequence[float],
    *,
    calibration: Mapping[str, Any] | None = None,
) -> Callable[[Sequence[float]], float]:
    """:func:`preference_score` for many vectors, coercing weights and scales once."""

    scales = standardisation_scales(calibration)
    w = prior_vector(weights)
    return lambda feature_vector: float(
        np.dot(w, standardise_difference(feature_vector, scales))
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: ``ghostbreak-learn``."""

    parser = argparse.ArgumentParser(
        prog="ghostbreak-learn",
        description=(
            "Fit private Bradley–Terry kit-scoring weights from "
            "data/private/ratings/kit-ab.jsonl (#84); with --space pattern, "
            "pattern-scoring weights from data/private/ratings/pattern-ab.jsonl "
            "(#104)."
        ),
    )
    parser.add_argument(
        "--space",
        choices=(KIT_SPACE_NAME, "pattern"),
        default=KIT_SPACE_NAME,
        help="preference space to fit (default kit)",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help=f"ratings JSONL (default {RATINGS_FILE}; pattern: {_PATTERN_RATINGS_DEFAULT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"weights JSON (default {WEIGHTS_FILE}; pattern: {_PATTERN_WEIGHTS_DEFAULT})",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help=f"frozen calibration JSON, kit only (default {DEFAULT_CALIBRATION})",
    )
    parser.add_argument(
        "--prior",
        type=Path,
        default=None,
        help="optional JSON object of prior weights (default: zeros)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="pattern only: weights to list per sign (default 5)",
    )
    parser.add_argument(
        "--skip-corrupt",
        action="store_true",
        help="pattern only: ignore corrupt log lines instead of failing",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.space == "pattern":
        if args.calibration is not None:
            parser.error("--calibration is only used with --space kit")
        if args.top is not None and args.top < 1:
            parser.error("--top must be at least 1")
        from ghostbreak.patterns.learn import DEFAULT_TOP, run

        return run(
            log=args.log,
            output=args.output,
            prior_path=args.prior,
            top=DEFAULT_TOP if args.top is None else args.top,
            skip_corrupt=args.skip_corrupt,
        )
    if args.top is not None:
        parser.error("--top is only used with --space pattern")
    if args.skip_corrupt:
        parser.error("--skip-corrupt is only used with --space pattern")
    if args.log is None:
        args.log = RATINGS_FILE
    if args.output is None:
        args.output = WEIGHTS_FILE
    if args.calibration is None:
        args.calibration = DEFAULT_CALIBRATION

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
) -> tuple[list[bt.Observation], int]:
    observations: list[bt.Observation] = []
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
            bt.Observation(
                delta=delta,
                vote=vote,
                outcome=outcome,
                item_a_id=kit_a,
                item_b_id=kit_b,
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
    "kit_space",
    "load_fit_result",
    "load_weights",
    "log_sigmoid",
    "main",
    "preference_score",
    "preference_scorer",
    "prior_vector",
    "save_weights",
    "standardisation_scales",
    "standardise_difference",
    "tie_log_likelihood",
    "validate_weights_payload",
    "weights_from_vector",
]
