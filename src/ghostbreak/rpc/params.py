"""Small param-validation helpers shared by the RPC method handlers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ghostbreak.audition.ratings import is_private_name
from ghostbreak.rpc.errors import invalid_params


def take(params: Mapping[str, Any], required: set[str], optional: set[str]) -> None:
    """Reject missing and unknown param names (both are ``-32602``)."""

    missing = required - set(params)
    if missing:
        raise invalid_params(f"missing params {sorted(missing)}")
    unknown = set(params) - required - optional
    if unknown:
        # A misplaced value may be a private path.
        names = sorted({"<redacted>" if is_private_name(name) else name for name in unknown})
        raise invalid_params(f"unknown params {names}")


def integer(
    params: Mapping[str, Any],
    name: str,
    default: int | None,
    low: int | None = None,
    high: int | None = None,
) -> int | None:
    if name not in params:
        return default
    value = params[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise invalid_params(f"{name} must be an integer")
    if (low is not None and value < low) or (high is not None and value > high):
        raise invalid_params(f"{name} must be {_range(low, high)}")
    return value


def boolean(params: Mapping[str, Any], name: str, default: bool) -> bool:
    value = params.get(name, default)
    if not isinstance(value, bool):
        raise invalid_params(f"{name} must be a boolean")
    return value


def number(
    params: Mapping[str, Any],
    name: str,
    default: float | None,
    low: float | None = None,
    high: float | None = None,
    *,
    exclusive_low: bool = False,
) -> float | None:
    if name not in params:
        return default
    value = params[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise invalid_params(f"{name} must be a number")
    try:
        numeric = float(value)
    except OverflowError:
        raise invalid_params(f"{name} is out of range") from None
    if not math.isfinite(numeric):
        raise invalid_params(f"{name} must be finite")
    if low is not None and (numeric <= low if exclusive_low else numeric < low):
        raise invalid_params(f"{name} must be {_range(low, high, exclusive_low)}")
    if high is not None and numeric > high:
        raise invalid_params(f"{name} must be {_range(low, high, exclusive_low)}")
    return numeric


def text(params: Mapping[str, Any], name: str, default: str | None) -> str | None:
    if name not in params:
        return default
    value = params[name]
    if not isinstance(value, str) or not value:
        raise invalid_params(f"{name} must be a non-empty string")
    return value


def mapping(params: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    """Return the object at ``name``, ``None`` when absent or ``null``."""

    value = params.get(name)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise invalid_params(f"{name} must be an object or null")
    return value


def _range(low: float | None, high: float | None, exclusive_low: bool = False) -> str:
    left = "above" if exclusive_low else "at least"
    if low is not None and high is not None:
        return f"{low} to {high}" if not exclusive_low else f"above {low} and at most {high}"
    if low is not None:
        return f"{left} {low}"
    return f"at most {high}"
