"""Folklore style presets for kit scoring (#78).

JSON files ship in the package. They hold percentile targets, weights, the
decay-gate factor ``k`` and the ghost-snare policy — never sample data.
Targets are tagged ``"source": "folklore"`` until ratings replace them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Mapping

from ghostbreak.generator.patterns import STYLES as GENERATOR_STYLES

STYLES = GENERATOR_STYLES  # DnB, jungle, house, groovier techno

_PACKAGE = "ghostbreak.kits.folklore"
_STYLE_FILES = {
    "DnB": "dnb.json",
    "jungle": "jungle.json",
    "house": "house.json",
    "groovier techno": "groovier_techno.json",
}


@dataclass(frozen=True)
class StylePreset:
    """One folklore style preset loaded from package JSON."""

    style: str
    targets: Mapping[str, Mapping[str, Mapping[str, Any]]]
    weights: Mapping[str, float]
    k: float
    ghost_snare_policy: str

    def to_json(self) -> dict[str, Any]:
        return {
            "ghost_snare_policy": self.ghost_snare_policy,
            "k": self.k,
            "style": self.style,
            "targets": {
                role: {
                    field: dict(sorted(spec.items()))
                    for field, spec in sorted(fields.items())
                }
                for role, fields in sorted(self.targets.items())
            },
            "weights": dict(sorted(self.weights.items())),
        }


def load_preset(style: str) -> StylePreset:
    """Load one shipped folklore preset by generator style name."""

    if style not in _STYLE_FILES:
        raise ValueError(f"unknown style preset {style!r}; expected one of {STYLES}")
    payload = _read_style_json(style)
    return _parse_preset(payload, expected_style=style)


def load_presets() -> dict[str, StylePreset]:
    """Load all four shipped folklore presets."""

    return {style: load_preset(style) for style in STYLES}


def _read_style_json(style: str) -> dict[str, Any]:
    filename = _STYLE_FILES[style]
    path = resources.files(_PACKAGE).joinpath(filename)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"preset {filename} must be a JSON object")
    return payload


def _parse_preset(raw: Mapping[str, Any], *, expected_style: str) -> StylePreset:
    required = {"style", "targets", "weights", "k", "ghost_snare_policy"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"preset missing {sorted(missing)}")
    style = raw["style"]
    if style != expected_style:
        raise ValueError(f"preset style {style!r} does not match {expected_style!r}")
    k = raw["k"]
    if isinstance(k, bool) or not isinstance(k, (int, float)) or float(k) <= 0:
        raise ValueError("preset k must be a positive number")
    policy = raw["ghost_snare_policy"]
    if not isinstance(policy, str) or not policy:
        raise ValueError("ghost_snare_policy must be a non-empty string")
    weights = _parse_weights(raw["weights"])
    targets = _parse_targets(raw["targets"])
    return StylePreset(
        style=style,
        targets=targets,
        weights=weights,
        k=float(k),
        ghost_snare_policy=policy,
    )


def _parse_weights(raw: object) -> dict[str, float]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("preset weights must be a non-empty object")
    weights: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ValueError("weight keys must be strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"weight {key!r} must be a number")
        weights[key] = float(value)
    return weights


def _parse_targets(
    raw: object,
) -> dict[str, dict[str, dict[str, Any]]]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("preset targets must be a non-empty object")
    targets: dict[str, dict[str, dict[str, Any]]] = {}
    for role, fields in raw.items():
        if not isinstance(role, str):
            raise ValueError("target roles must be strings")
        if not isinstance(fields, dict) or not fields:
            raise ValueError(f"targets for {role!r} must be a non-empty object")
        parsed_fields: dict[str, dict[str, Any]] = {}
        for field, spec in fields.items():
            if not isinstance(field, str):
                raise ValueError("target field names must be strings")
            if not isinstance(spec, dict):
                raise ValueError(f"target {role}.{field} must be an object")
            if spec.get("source") != "folklore":
                raise ValueError(
                    f"target {role}.{field} must carry \"source\": \"folklore\""
                )
            lo = spec.get("lo")
            hi = spec.get("hi")
            if (
                isinstance(lo, bool)
                or isinstance(hi, bool)
                or not isinstance(lo, (int, float))
                or not isinstance(hi, (int, float))
            ):
                raise ValueError(f"target {role}.{field} needs numeric lo/hi")
            if not 0.0 <= float(lo) <= float(hi) <= 100.0:
                raise ValueError(
                    f"target {role}.{field} lo/hi must be percentiles in [0, 100]"
                )
            parsed_fields[field] = {
                "hi": float(hi),
                "lo": float(lo),
                "source": "folklore",
            }
        targets[role] = parsed_fields
    return targets


def preset_path(style: str) -> Path:
    """Return the on-disk package path for ``style`` (for tests/docs)."""

    if style not in _STYLE_FILES:
        raise ValueError(f"unknown style preset {style!r}")
    return Path(str(resources.files(_PACKAGE).joinpath(_STYLE_FILES[style])))
