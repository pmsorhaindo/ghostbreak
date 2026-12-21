"""``ghostbreak-learn --space pattern`` — pattern preference fit (#104 F1-D).

Reads the pattern ratings store, fits :class:`PatternPreferences` through
:func:`ghostbreak.learning.bt.fit` (via ``fit_pattern_preferences``), writes
the weights document to ``data/private/pattern-weights.json`` and prints the
strongest learned weights and the fit diagnostics. The kit side of the same
command lives in :mod:`ghostbreak.kits.preferences` and is untouched.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

from ghostbreak.learning import bt
from ghostbreak.patterns.features import PATTERN_FEATURE_SPACE
from ghostbreak.patterns.ratings import (
    PATTERN_RATINGS_FILE,
    PatternPreferences,
    PatternRatingError,
    fit_pattern_preferences,
    scan_pattern_ratings,
)

PATTERN_WEIGHTS_FILE = Path("data/private/pattern-weights.json")
DEFAULT_TOP = 5

NO_RATINGS_WARNING = (
    "no usable ratings; the weights written are the prior (skips and corrupt "
    "lines are not fitted)"
)


def save_pattern_weights(result: PatternPreferences, path: Path | str | None = None) -> Path:
    """Write the pattern weights document under ``data/private/``."""

    return bt.save_weights(
        result,
        PATTERN_FEATURE_SPACE,
        PATTERN_WEIGHTS_FILE if path is None else Path(path),
    )


def load_pattern_fit(path: Path | str | None = None) -> PatternPreferences | None:
    """Load a saved :class:`PatternPreferences`, or ``None`` if absent."""

    loaded = bt.load_fit_result(
        PATTERN_WEIGHTS_FILE if path is None else Path(path), PATTERN_FEATURE_SPACE
    )
    if loaded is None:
        return None
    if loaded.space != PATTERN_FEATURE_SPACE.name:
        raise ValueError(
            f"weights are for space {loaded.space!r}, expected "
            f"{PATTERN_FEATURE_SPACE.name!r}"
        )
    return PatternPreferences(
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


def top_weights(
    weights: Mapping[str, float], count: int
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Return ``(positive, negative)``: the ``count`` largest of each sign.

    Positive weights are sorted high to low and negative weights most negative
    first; zero weights appear in neither. Ties break by feature key.
    """

    positive = sorted(
        (item for item in weights.items() if item[1] > 0),
        key=lambda item: (-item[1], item[0]),
    )
    negative = sorted(
        (item for item in weights.items() if item[1] < 0),
        key=lambda item: (item[1], item[0]),
    )
    return positive[:count], negative[:count]


def run(
    *,
    log: Path | None,
    output: Path | None,
    prior_path: Path | None,
    top: int,
    skip_corrupt: bool,
) -> int:
    """Fit from ``log`` and save to ``output``; return the process exit code."""

    log_path = PATTERN_RATINGS_FILE if log is None else log
    try:
        prior = _read_prior(prior_path)
        scan = scan_pattern_ratings(log_path)
        if scan.errors and not skip_corrupt:
            first = scan.errors[0]
            extra = f" (+{len(scan.errors) - 1} more)" if len(scan.errors) > 1 else ""
            raise PatternRatingError(
                f"{log_path}: {first}{extra}; fix the log or pass --skip-corrupt"
            )
        result = fit_pattern_preferences(list(scan.records), prior)
        path = save_pattern_weights(result, output)
    except (ValueError, OSError) as exc:
        print(f"ghostbreak-learn: {exc}", file=sys.stderr)
        return 2

    _report(result, path, log_path, scan.records, len(scan.errors), top)
    return 0


def _report(
    result: PatternPreferences,
    path: Path,
    log_path: Path,
    records: tuple[dict, ...],
    corrupt: int,
    top: int,
) -> None:
    accuracy = (
        "n/a" if result.held_out_accuracy is None else f"{result.held_out_accuracy:.3f}"
    )
    consistency = "n/a" if result.consistency is None else f"{result.consistency:.3f}"
    ties = sum(1 for record in records if record["vote"] == "t")
    print(
        f"wrote {path} space=pattern samples={result.sample_count} "
        f"rejected={result.rejected_count} held_out_accuracy={accuracy} "
        f"consistency={consistency} lambda={result.lambda_:.4g}"
    )
    print(
        f"ratings: {len(records)} read from {log_path}, "
        f"{result.sample_count} fitted ({ties} ties), "
        f"{result.rejected_count} skipped, {corrupt} corrupt lines ignored"
    )
    positive, negative = top_weights(result.weights, top)
    for title, rows in (
        ("top positive weights", positive),
        ("top negative weights", negative),
    ):
        print(f"{title}:")
        if not rows:
            print("  (none)")
        for key, value in rows:
            print(f"  {key:<32} {value:+.6f}")
    warnings = list(result.warnings)
    if not records:
        warnings.insert(0, NO_RATINGS_WARNING)
    if corrupt:
        warnings.append(f"{corrupt} corrupt line(s) in {log_path} were ignored")
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)


def _read_prior(path: Path | None) -> Mapping[str, float] | None:
    if path is None:
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("prior file must be a JSON object")
    if "weights" in raw and isinstance(raw["weights"], Mapping):
        raw = raw["weights"]
    return {str(key): float(value) for key, value in raw.items()}


__all__ = [
    "DEFAULT_TOP",
    "PATTERN_WEIGHTS_FILE",
    "load_pattern_fit",
    "run",
    "save_pattern_weights",
    "top_weights",
]
