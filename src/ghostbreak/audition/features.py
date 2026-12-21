"""Kit feature vectors for the private A/B ratings log (#80).

The difference ``φA − φB`` feeds later Bradley–Terry fitting (#84). Vectors
use the #77 calibration descriptor fields per core role when a features-by-
sha256 map is provided; otherwise zeros (still schema-valid, no paths).
Rows may be flat (``{field: value}``) or the nested ``timbre`` / ``envelope``
layout written to ``sample-features.json`` by ``ghostbreak-features``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ghostbreak.kits.manifest import CORE_ROLES, Kit
from ghostbreak.samples.features import DEFAULT_FEATURES
from ghostbreak.samples.features import _load_features as _load_feature_rows

# Ordered fields mirrored from the #77 calibration set.
FEATURE_FIELDS: tuple[str, ...] = (
    "spectral_centroid_hz",
    "rolloff_95_hz",
    "bandwidth_ceiling_hz",
    "band_sub",
    "band_body",
    "band_mid",
    "band_air",
    "flatness_attack",
    "flatness_body",
    "early_crest_db",
    "hit_loudness_db",
    "decay_20db_s",
    "decay_40db_s",
)


def feature_keys() -> tuple[str, ...]:
    """Return ``role.field`` keys in stable order (kick…perc × fields)."""

    return tuple(f"{role}.{field}" for role in CORE_ROLES for field in FEATURE_FIELDS)


_NESTED_GROUPS: dict[str, str] = {
    "decay_20db_s": "envelope",
    "decay_40db_s": "envelope",
}


def _field_value(row: Mapping[str, Any], field: str) -> Any:
    """Read ``field`` from a flat row, or from its nested ``timbre``/``envelope`` group."""

    if field in row:
        return row[field]
    group = row.get(_NESTED_GROUPS.get(field, "timbre"))
    if isinstance(group, Mapping):
        return group.get(field)
    return None


def load_features_by_sha(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load the #77 descriptor cache keyed by sample sha256.

    Raises ``ValueError`` when the file is missing: logging kit ratings without
    descriptors would record all-zero feature differences.
    """

    target = DEFAULT_FEATURES if path is None else Path(path)
    if not target.is_file():
        raise ValueError(
            f"feature cache not found: {target} (run ghostbreak-features, "
            "or pass --features); without it logged feature differences are all zeros"
        )
    return _load_feature_rows(target)


def kit_feature_vector(
    kit: Kit,
    features_by_sha: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[float]:
    """Return a dense feature vector for ``kit`` (zeros when unknown)."""

    cache = features_by_sha or {}
    values: list[float] = []
    for role in CORE_ROLES:
        entry = kit.core.get(role)
        row: Mapping[str, Any] = {}
        if entry is not None:
            row = cache.get(entry.sha256, {})
        for field in FEATURE_FIELDS:
            raw = _field_value(row, field)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                values.append(0.0)
            else:
                values.append(float(raw))
    return values


def feature_difference(
    kit_a: Kit,
    kit_b: Kit,
    features_by_sha: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[float]:
    """Return ``φA − φB`` for the ratings log."""

    a = kit_feature_vector(kit_a, features_by_sha)
    b = kit_feature_vector(kit_b, features_by_sha)
    return [x - y for x, y in zip(a, b, strict=True)]


def validate_feature_difference(values: Sequence[object]) -> list[float]:
    """Coerce and check a feature-difference vector."""

    expected = len(feature_keys())
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError("feature_difference must be a sequence of numbers")
    if len(values) != expected:
        raise ValueError(
            f"feature_difference must have length {expected}, got {len(values)}"
        )
    out: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("feature_difference entries must be numbers")
        out.append(float(item))
    return out
