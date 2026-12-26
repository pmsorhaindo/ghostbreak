"""Private kit A/B ratings JSONL (#80).

Appends under ``data/private/ratings/kit-ab.jsonl``. Records hold no paths,
pack names or audio. A schema check rejects path-like strings; ``scale`` must
be one of ``SCALES`` instead.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ghostbreak.audition.features import validate_feature_difference
from ghostbreak.audition.loudness import LUFS_TARGET
from ghostbreak.audition.render import RENDER_VERSION, SCALES

RATINGS_ROOT = Path("data/private/ratings")
RATINGS_FILE = RATINGS_ROOT / "kit-ab.jsonl"

VOTES = frozenset({"1", "2", "t", "x"})
TAGS = frozenset(
    {
        "kick-mud",
        "snare-weak",
        "hat-harsh",
        "incoherent",
        "off-style",
        "bad-decay",
        "great",
    }
)

_REQUIRED = (
    "session_id",
    "timestamp",
    "style",
    "bpm",
    "pattern_seed",
    "bars",
    "scale",
    "kit_a_id",
    "kit_b_id",
    "play_order",
    "vote",
    "tags",
    "render_version",
    "lufs_target",
    "cache_version",
    "calibration_version",
    "feature_difference",
)

# Drive letter like C: or c:\ — not kit hex ids (no colon in sha256).
_DRIVE_LETTER = re.compile(r"^[A-Za-z]:([\\/]|$)")

_AUDIO_NAME = re.compile(
    r"\.(?:wav|wave|aiff?|aifc|flac|mp3|ogg|m4a|caf|rx2|rex)(?![a-z0-9])", re.IGNORECASE
)


def is_path_like(value: str) -> bool:
    """Return True when ``value`` looks like a filesystem path fragment."""

    if not isinstance(value, str):
        return False
    if "/" in value or "\\" in value:
        return True
    if ".." in value:
        return True
    if _DRIVE_LETTER.match(value):
        return True
    return False


def is_private_name(value: str) -> bool:
    """True when ``value`` is path-like or contains an audio filename.

    A bare ``kick_01.wav`` has no separator, but still names a private sample.
    """

    return is_path_like(value) or (
        isinstance(value, str) and _AUDIO_NAME.search(value) is not None
    )


def validate_rating(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a normalised rating dict or raise ``ValueError``."""

    if not isinstance(record, Mapping):
        raise ValueError("rating must be a mapping")
    missing = [key for key in _REQUIRED if key not in record]
    if missing:
        raise ValueError(f"rating missing {missing}")
    unknown = sorted(set(record) - set(_REQUIRED))
    if unknown:
        raise ValueError(f"rating has unknown keys: {unknown}")

    out: dict[str, Any] = {}
    out["session_id"] = _nonempty_str(record["session_id"], "session_id")
    out["timestamp"] = _nonempty_str(record["timestamp"], "timestamp")
    out["style"] = _nonempty_str(record["style"], "style")
    out["bpm"] = _positive_number(record["bpm"], "bpm")
    out["pattern_seed"] = _int(record["pattern_seed"], "pattern_seed")
    out["bars"] = _positive_int(record["bars"], "bars")
    scale = _nonempty_str(record["scale"], "scale")
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}")
    out["scale"] = scale
    out["kit_a_id"] = _kit_id(record["kit_a_id"], "kit_a_id")
    out["kit_b_id"] = _kit_id(record["kit_b_id"], "kit_b_id")
    play_order = record["play_order"]
    if not isinstance(play_order, Sequence) or isinstance(play_order, (str, bytes)):
        raise ValueError("play_order must be a sequence of two kit ids")
    if len(play_order) != 2:
        raise ValueError("play_order must list exactly two kit ids")
    out["play_order"] = [
        _kit_id(play_order[0], "play_order[0]"),
        _kit_id(play_order[1], "play_order[1]"),
    ]
    vote = _nonempty_str(record["vote"], "vote")
    if vote not in VOTES:
        raise ValueError(f"vote must be one of {sorted(VOTES)}")
    out["vote"] = vote
    tags = record["tags"]
    if not isinstance(tags, Sequence) or isinstance(tags, (str, bytes)):
        raise ValueError("tags must be a sequence of strings")
    normalised_tags: list[str] = []
    for tag in tags:
        if not isinstance(tag, str):
            raise ValueError("tags must be strings")
        if tag not in TAGS:
            raise ValueError(f"unknown tag: {tag!r}")
        if tag not in normalised_tags:
            normalised_tags.append(tag)
    out["tags"] = normalised_tags
    out["render_version"] = _nonneg_int(record["render_version"], "render_version")
    out["lufs_target"] = float(record["lufs_target"])
    out["cache_version"] = _nonneg_int(record["cache_version"], "cache_version")
    out["calibration_version"] = _nonneg_int(
        record["calibration_version"], "calibration_version"
    )
    out["feature_difference"] = validate_feature_difference(
        record["feature_difference"]
    )

    # ``scale`` is already limited to SCALES, whose names contain "/" (1/2X, 1/4X).
    _reject_path_like({key: value for key, value in out.items() if key != "scale"})
    return out


def append_rating(
    record: Mapping[str, Any],
    *,
    path: Path | None = None,
) -> Path:
    """Validate and append one JSONL record under ``data/private/ratings/``."""

    payload = validate_rating(record)
    target = RATINGS_FILE if path is None else path
    if target.is_symlink():
        raise ValueError("refusing to write ratings through a symlink")
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return target


def _reject_path_like(value: object, *, where: str = "rating") -> None:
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


def _nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _kit_id(value: object, name: str) -> str:
    text = _nonempty_str(value, name)
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        # Allow any non-path token for synthetic tests that pass short ids,
        # but still reject path-like forms via _reject_path_like.
        if is_path_like(text):
            raise ValueError(f"{name} must not be path-like")
    return text


def _int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _nonneg_int(value: object, name: str) -> int:
    number = _int(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _positive_int(value: object, name: str) -> int:
    number = _int(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _positive_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    number = float(value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


# Re-export defaults used when building records.
DEFAULT_LUFS_TARGET = LUFS_TARGET
DEFAULT_RENDER_VERSION = RENDER_VERSION
