"""Kit feature vectors for the private A/B ratings log (#80).

The difference ``φA − φB`` feeds later Bradley–Terry fitting (#84). Vectors
use the #77 calibration descriptor fields per core role when a features-by-
sha256 map is provided; otherwise zeros (still schema-valid, no paths).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ghostbreak.kits.manifest import CORE_ROLES, Kit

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
            raw = row.get(field)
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
