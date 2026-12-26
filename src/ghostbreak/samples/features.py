"""Private SHA-256 descriptor cache, one-shot gate and kit sub-roles (#77).

Reads an existing #34 index, decodes sources into memory (SciPy resample when
needed), and writes ``data/private/sample-features.json``. Source files are
never modified. Summaries print counts only — never private paths.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from ghostbreak.envelope import EnvelopeMeasures, measure_envelope
from ghostbreak.onset import list_onsets
from ghostbreak.pitch import PitchEstimate, estimate_pitch
from ghostbreak.samples.audio import AudioData, UnsupportedAudio, read_audio
from ghostbreak.samples.manifest import sha256_file
from ghostbreak.samples.resample import TARGET_RATE, UnsupportedRate, resample_to_44100
from ghostbreak.timbre import TimbreDescriptors, measure_timbre

DEFAULT_INDEX = Path("data/private/sample-index.json")
DEFAULT_FEATURES = Path("data/private/sample-features.json")
DEFAULT_SUBROLES = Path("data/private/sample-subroles.json")
DEFAULT_CALIBRATION = Path("data/private/feature-calibration.json")

# Bump to force a full re-measure of every cached row.
CACHE_VERSION = 1
CALIBRATION_VERSION = 1

# One-shot gate defaults (configurable via CLI).
DEFAULT_MAX_DURATION_S = 2.0
DEFAULT_CYMBAL_MAX_DURATION_S = 3.0
DEFAULT_FLAM_WINDOW_S = 0.040

# Generic ``hat`` acoustic split on −20 dB decay.
_HAT_CLOSED_MAX_DECAY_S = 0.150

_LOOP_CUES = frozenset({"loop", "loops", "looping"})
_CYMBAL_CUES = frozenset(
    {"cymbal", "cymbals", "crash", "crashes", "ride", "rides", "china", "splash"}
)
_OPEN_HAT_CUES = frozenset({"oh", "ohh", "open", "openhat", "openhats"})
_CLOSED_HAT_CUES = frozenset({"ch", "chh", "closed", "closedhat", "closedhats"})
_PERC_SUBROLES = {
    "clap": frozenset({"clap", "claps"}),
    "rim": frozenset({"rim", "rims", "rimshot", "rimshots"}),
    "shaker": frozenset({"shaker", "shakers"}),
    "tom": frozenset({"tom", "toms"}),
}
_SUBROLE_CLASS = {
    "closed_hat": "hat",
    "open_hat": "hat",
    "clap": "perc",
    "rim": "perc",
    "shaker": "perc",
    "tom": "perc",
}
_SUBROLES = tuple(_SUBROLE_CLASS)
_CORE_CLASSES = ("kick", "snare", "hat", "perc", "other")
# Single ordered source for the #77 calibration, #80 ratings and #84 preference fields.
CALIBRATION_FIELDS: tuple[str, ...] = (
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
_PERCENTILES = (25, 50, 75)

# Hooks tests can wrap to count descriptor work.
_measure_timbre: Callable[..., TimbreDescriptors] = measure_timbre
_measure_envelope: Callable[..., EnvelopeMeasures] = measure_envelope
_estimate_pitch: Callable[..., PitchEstimate] = estimate_pitch
_list_onsets: Callable[..., list[float]] = list_onsets


@dataclass(frozen=True)
class OneShotGate:
    """Configurable one-shot acceptance thresholds."""

    max_duration_s: float = DEFAULT_MAX_DURATION_S
    cymbal_max_duration_s: float = DEFAULT_CYMBAL_MAX_DURATION_S
    flam_window_s: float = DEFAULT_FLAM_WINDOW_S


def _tokens(name: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]+", name.casefold()))


def _path_tokens(relative: str, pool_name: str) -> set[str]:
    path = Path(relative)
    tokens: set[str] = set()
    for part in (*path.parts[:-1], path.stem, pool_name):
        tokens |= _tokens(part)
    return tokens


def _has_loop_cue(relative: str, pool_name: str) -> bool:
    return bool(_path_tokens(relative, pool_name) & _LOOP_CUES)


def _is_cymbal(relative: str, pool_name: str) -> bool:
    return bool(_path_tokens(relative, pool_name) & _CYMBAL_CUES)


def _cue_subrole(relative: str, pool_name: str, sample_class: str) -> tuple[str, str] | None:
    """Return ``(subrole, source)`` from folder then filename cues, if any."""

    path = Path(relative)
    folder_parts = (*reversed(path.parts[:-1]), pool_name)
    for folder in folder_parts:
        if label := _subrole_from_tokens(_tokens(folder), sample_class):
            return label, "folder"
    if label := _subrole_from_tokens(_tokens(path.stem), sample_class):
        return label, "filename"
    return None


def _subrole_from_tokens(tokens: set[str], sample_class: str) -> str | None:
    if sample_class == "hat":
        open_hit = bool(tokens & _OPEN_HAT_CUES)
        closed_hit = bool(tokens & _CLOSED_HAT_CUES)
        if open_hit and not closed_hit:
            return "open_hat"
        if closed_hit and not open_hit:
            return "closed_hat"
        return None
    if sample_class == "perc":
        matches = [
            role for role, cues in _PERC_SUBROLES.items() if tokens & cues
        ]
        return matches[0] if len(matches) == 1 else None
    return None


def _acoustic_hat_subrole(envelope: EnvelopeMeasures) -> str | None:
    decay = envelope.decay_20db_s
    if decay is None or not envelope.valid:
        return None
    if decay <= _HAT_CLOSED_MAX_DECAY_S:
        return "closed_hat"
    return "open_hat"


def _load_subrole_overrides(path: Path) -> dict[str, str]:
    labels = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(labels, dict):
        raise ValueError("sub-role overrides must be a JSON object mapping paths to labels")
    for key, label in labels.items():
        if not isinstance(key, str) or not isinstance(label, str):
            raise ValueError("sub-role overrides must map strings to strings")
        if label not in _SUBROLE_CLASS:
            raise ValueError(
                f"invalid sub-role for {key!r}, expected one of {_SUBROLES}"
            )
    return labels


def _check_subrole_class(subrole: str, sample_class: str, *, where: str) -> None:
    expected = _SUBROLE_CLASS[subrole]
    if sample_class != expected:
        raise ValueError(
            f"sub-role {subrole!r} requires class {expected!r}, "
            f"got {sample_class!r} ({where})"
        )


def _json_float(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return float(value)


def _timbre_dict(timbre: TimbreDescriptors) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for item in fields(timbre):
        if item.name == "undefined":
            continue
        payload[item.name] = _json_float(getattr(timbre, item.name))
    payload["undefined"] = dict(timbre.undefined)
    return payload


def _envelope_dict(envelope: EnvelopeMeasures) -> dict[str, Any]:
    payload = asdict(envelope)
    payload["flags"] = list(envelope.flags)
    payload["valid"] = envelope.valid
    for key, value in list(payload.items()):
        if isinstance(value, float):
            payload[key] = _json_float(value)
    return payload


def _pitch_dict(pitch: PitchEstimate | None) -> dict[str, Any] | None:
    if pitch is None:
        return None
    payload = asdict(pitch)
    for key, value in list(payload.items()):
        if isinstance(value, float):
            payload[key] = _json_float(value)
    return payload


def _mono_for_onset(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim == 2:
        return audio.mean(axis=1)
    return audio


def _duration_limit(relative: str, pool_name: str, gate: OneShotGate) -> float:
    if _is_cymbal(relative, pool_name):
        return gate.cymbal_max_duration_s
    return gate.max_duration_s


def _pitch_instrument(sample_class: str) -> str | None:
    if sample_class == "kick":
        return "kick"
    return "snare" if sample_class in {"snare", "tom", "perc"} else None


def _measured_for(
    relative: str, pool_name: str, sample_class: str, gate: OneShotGate
) -> str:
    """Everything besides the audio that the cached verdict and pitch depend on.

    Holds the effective values, so a plain rename or an option that does not
    apply to the file keeps its row. Text, because JSON has no ``inf`` limit.
    """

    return (
        f"max_duration={float(_duration_limit(relative, pool_name, gate))}"
        f" flam_window={float(gate.flam_window_s)}"
        f" loop_cue={_has_loop_cue(relative, pool_name)}"
        f" pitch={_pitch_instrument(sample_class)}"
    )


def _onset_clusters(times: list[float], flam_window_s: float) -> list[list[float]]:
    if not times:
        return []
    ordered = sorted(times)
    clusters: list[list[float]] = [[ordered[0]]]
    for time in ordered[1:]:
        if time - clusters[-1][0] <= flam_window_s:
            clusters[-1].append(time)
        else:
            clusters.append([time])
    return clusters


def evaluate_one_shot(
    samples: np.ndarray,
    sample_rate: int,
    *,
    relative: str,
    pool_name: str,
    envelope: EnvelopeMeasures,
    gate: OneShotGate = OneShotGate(),
) -> tuple[bool, str | None]:
    """Return ``(one_shot, reason)``. Reason is set only on rejection."""

    duration = len(np.asarray(samples)) / float(sample_rate)
    if duration > _duration_limit(relative, pool_name, gate):
        return False, "duration"
    if _has_loop_cue(relative, pool_name):
        return False, "loop_cue"

    mono = _mono_for_onset(samples)
    if sample_rate != TARGET_RATE:
        mono = resample_to_44100(mono, sample_rate)
    onsets = _list_onsets(mono)
    if not onsets:
        return False, "no_onset"
    if len(_onset_clusters(onsets, gate.flam_window_s)) > 1:
        return False, "multi_onset"
    if not envelope.valid:
        reason = envelope.flags[0] if envelope.flags else "envelope_invalid"
        return False, reason
    return True, None


def resolve_subrole(
    *,
    relative: str,
    pool_name: str,
    sample_class: str,
    envelope: EnvelopeMeasures,
    overrides: Mapping[str, str],
) -> tuple[str | None, str]:
    """Override beats cue, which beats acoustic fallback for a generic hat."""

    if relative in overrides:
        subrole = overrides[relative]
        _check_subrole_class(subrole, sample_class, where=f"override {relative!r}")
        return subrole, "override"

    cued = _cue_subrole(relative, pool_name, sample_class)
    if cued is not None:
        subrole, source = cued
        _check_subrole_class(subrole, sample_class, where=f"{source} cue")
        return subrole, source

    if sample_class == "hat":
        acoustic = _acoustic_hat_subrole(envelope)
        if acoustic is not None:
            return acoustic, "acoustic"
    return None, "none"


def _prepare_audio(path: Path) -> tuple[np.ndarray, int]:
    """Decode ``path`` and resample to 44.1 kHz when needed for analysis."""

    return _to_analysis_rate(read_audio(path))


def _to_analysis_rate(data: AudioData) -> tuple[np.ndarray, int]:
    samples = data.samples
    rate = int(data.info.sample_rate)
    if rate != TARGET_RATE:
        samples = resample_to_44100(samples, rate)
        rate = TARGET_RATE
    return samples, rate


def _describe_row(
    samples: np.ndarray,
    sample_rate: int,
    *,
    sample_class: str,
) -> tuple[TimbreDescriptors, EnvelopeMeasures, PitchEstimate | None]:
    timbre = _measure_timbre(samples, sample_rate)
    envelope = _measure_envelope(samples, sample_rate)
    pitch = None
    instrument = _pitch_instrument(sample_class)
    if instrument is not None:
        mono = _mono_for_onset(samples)
        pitch = _estimate_pitch(mono, sample_rate, instrument=instrument)
    return timbre, envelope, pitch


def _build_feature_row(
    *,
    digest: str,
    relative: str,
    sample_class: str,
    samples: np.ndarray,
    sample_rate: int,
    pool_name: str,
    overrides: Mapping[str, str],
    gate: OneShotGate,
) -> dict[str, Any]:
    timbre, envelope, pitch = _describe_row(
        samples, sample_rate, sample_class=sample_class
    )
    one_shot, reason = evaluate_one_shot(
        samples,
        sample_rate,
        relative=relative,
        pool_name=pool_name,
        envelope=envelope,
        gate=gate,
    )
    subrole, subrole_source = resolve_subrole(
        relative=relative,
        pool_name=pool_name,
        sample_class=sample_class,
        envelope=envelope,
        overrides=overrides,
    )
    return {
        "sha256": digest,
        "path": relative,
        "class": sample_class,
        "timbre": _timbre_dict(timbre),
        "envelope": _envelope_dict(envelope),
        "pitch": _pitch_dict(pitch),
        "one_shot": one_shot,
        "one_shot_reason": reason,
        "subrole": subrole,
        "subrole_source": subrole_source,
        "cache_version": CACHE_VERSION,
    }


def _load_index(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("index must be a JSON array")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("index rows must be objects")
        for key in ("path", "class", "sha256"):
            if key not in row:
                raise ValueError(f"index row missing {key!r}")
    return rows


def _load_features(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        rows = payload["rows"]
    else:
        raise ValueError("features must be a JSON array or an object with rows")
    by_hash: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or "sha256" not in row:
            raise ValueError("feature rows need a sha256")
        by_hash[str(row["sha256"])] = row
    return by_hash


def load_features(path: Path) -> dict[str, dict[str, Any]]:
    """Load a descriptor cache keyed by sample sha256 (empty when absent)."""

    return _load_features(path)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    )
    try:
        with temporary:
            json.dump(payload, temporary, indent=2, ensure_ascii=False, allow_nan=False)
            temporary.write("\n")
        Path(temporary.name).replace(path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def _representative_index_rows(
    index_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One index row per sha256, preferring the lexicographically first path."""

    best: dict[str, dict[str, Any]] = {}
    for row in index_rows:
        digest = str(row["sha256"])
        previous = best.get(digest)
        if previous is None or str(row["path"]) < str(previous["path"]):
            best[digest] = row
    return [best[digest] for digest in sorted(best)]


def _calibration_value(row: dict[str, Any], field: str) -> float | None:
    if field in {"decay_20db_s", "decay_40db_s"}:
        value = row.get("envelope", {}).get(field)
    else:
        value = row.get("timbre", {}).get(field)
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _percentile(values: list[float], percent: int) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (percent / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def compute_calibration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Frozen per-role descriptor percentiles for kit scoring."""

    roles: dict[str, dict[str, dict[str, float]]] = {}
    for sample_class in _CORE_CLASSES:
        class_rows = [
            row
            for row in rows
            if row.get("class") == sample_class and row.get("one_shot")
        ]
        if not class_rows:
            continue
        field_stats: dict[str, dict[str, float]] = {}
        for field in CALIBRATION_FIELDS:
            values = [
                value
                for row in class_rows
                if (value := _calibration_value(row, field)) is not None
            ]
            if len(values) < 1:
                continue
            field_stats[field] = {
                f"p{percent}": _percentile(values, percent) for percent in _PERCENTILES
            }
        if field_stats:
            roles[sample_class] = field_stats
    return {
        "calibration_version": CALIBRATION_VERSION,
        "cache_version": CACHE_VERSION,
        "roles": roles,
    }


def _load_calibration(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "roles" not in payload:
        raise ValueError("calibration must be a JSON object with roles")
    return payload


def build_features(
    pool: Path,
    index_rows: list[dict[str, Any]],
    *,
    previous: Mapping[str, dict[str, Any]] | None = None,
    overrides: Mapping[str, str] | None = None,
    gate: OneShotGate = OneShotGate(),
) -> tuple[list[dict[str, Any]], Counter[str], list[str]]:
    """Measure or reuse descriptors for each unique index sha256.

    Returns ``(rows, reject_counts, skip_messages)``. Skip messages are
    counts-safe (no private paths); they name only a reason and a count key.
    """

    previous = dict(previous or {})
    overrides = dict(overrides or {})
    unused = overrides.keys() - {str(row["path"]) for row in index_rows}
    if unused:
        raise ValueError(f"sub-role override path missing from index: {min(unused)!r}")

    rows: list[dict[str, Any]] = []
    rejects: Counter[str] = Counter()
    skips: Counter[str] = Counter()
    for row in _representative_index_rows(index_rows):
        digest = str(row["sha256"])
        relative = str(row["path"])
        sample_class = str(row["class"])
        measured_for = _measured_for(relative, pool.name, sample_class, gate)
        cached = previous.get(digest)
        if (
            cached is not None
            and cached.get("cache_version") == CACHE_VERSION
            and cached.get("sha256") == digest
            and cached.get("measured_for") == measured_for
        ):
            # Re-resolve sub-roles so override/cue changes apply without remasure.
            envelope = EnvelopeMeasures(
                flags=tuple(cached.get("envelope", {}).get("flags", ())),
                decay_20db_s=cached.get("envelope", {}).get("decay_20db_s"),
            )
            # Prefer stored envelope.valid when present; flags alone decide validity.
            subrole, subrole_source = resolve_subrole(
                relative=relative,
                pool_name=pool.name,
                sample_class=sample_class,
                envelope=envelope,
                overrides=overrides,
            )
            reused = dict(cached)
            reused["path"] = relative
            reused["class"] = sample_class
            reused["subrole"] = subrole
            reused["subrole_source"] = subrole_source
            rows.append(reused)
            if not reused.get("one_shot"):
                rejects[str(reused.get("one_shot_reason") or "rejected")] += 1
            continue

        source = pool / relative
        try:
            if not source.is_file() or source.is_symlink():
                raise UnsupportedAudio("missing or not a regular file")
            if sha256_file(source) != digest:
                raise UnsupportedAudio("sha256 mismatch against index")
            samples, rate = _prepare_audio(source)
        except (OSError, UnsupportedAudio, UnsupportedRate, ValueError) as exc:
            skips[type(exc).__name__] += 1
            # Keep going; unreadable sources are not fatal.
            _ = exc
            continue

        feature = _build_feature_row(
            digest=digest,
            relative=relative,
            sample_class=sample_class,
            samples=samples,
            sample_rate=rate,
            pool_name=pool.name,
            overrides=overrides,
            gate=gate,
        )
        feature["measured_for"] = measured_for
        rows.append(feature)
        if not feature["one_shot"]:
            rejects[str(feature["one_shot_reason"] or "rejected")] += 1

    skip_messages = [f"{reason}={count}" for reason, count in sorted(skips.items())]
    return rows, rejects, skip_messages


def _report(
    rows: list[dict[str, Any]],
    rejects: Counter[str],
    skip_messages: list[str],
) -> None:
    one_shots = sum(1 for row in rows if row.get("one_shot"))
    print(f"rows={len(rows)} one_shots={one_shots}")
    if rejects:
        print(
            "rejects "
            + " ".join(f"{reason}={rejects[reason]}" for reason in sorted(rejects))
        )
    subroles = Counter(
        str(row["subrole"]) for row in rows if row.get("subrole") is not None
    )
    if subroles:
        print(
            "subroles "
            + " ".join(f"{label}={subroles[label]}" for label in sorted(subroles))
        )
    if skip_messages:
        print("skipped " + " ".join(skip_messages))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ghostbreak-features",
        description="Build a private one-shot descriptor cache from an index.",
    )
    parser.add_argument("pool", type=Path, help="directory of one-shots (read-only)")
    parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX,
        help=f"index JSON (default {DEFAULT_INDEX})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_FEATURES,
        help=f"features JSON (default {DEFAULT_FEATURES})",
    )
    parser.add_argument(
        "--subrole-overrides",
        type=Path,
        help=f"sub-role JSON (default {DEFAULT_SUBROLES} if present)",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION,
        help=f"calibration JSON (default {DEFAULT_CALIBRATION})",
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="recompute frozen per-role calibration percentiles",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=DEFAULT_MAX_DURATION_S,
        help=f"one-shot duration limit in seconds (default {DEFAULT_MAX_DURATION_S})",
    )
    parser.add_argument(
        "--cymbal-max-duration",
        type=float,
        default=DEFAULT_CYMBAL_MAX_DURATION_S,
        help=(
            "cymbal duration limit in seconds "
            f"(default {DEFAULT_CYMBAL_MAX_DURATION_S})"
        ),
    )
    parser.add_argument(
        "--flam-window",
        type=float,
        default=DEFAULT_FLAM_WINDOW_S,
        help=f"flam grouping window in seconds (default {DEFAULT_FLAM_WINDOW_S})",
    )
    args = parser.parse_args(argv)

    try:
        pool = args.pool.resolve()
        if not pool.is_dir():
            raise ValueError(f"pool is not a directory: {pool}")
        index_path = args.index
        if not index_path.is_file():
            raise ValueError(f"index not found: {index_path}")
        output = args.output.parent.resolve() / args.output.name
        if output.suffix.casefold() != ".json" or output.is_symlink():
            raise ValueError("output must be a .json file, never a symlink")
        if output.is_relative_to(pool):
            raise ValueError("output must be outside the source pool")

        labels = args.subrole_overrides or DEFAULT_SUBROLES
        overrides = (
            _load_subrole_overrides(labels)
            if args.subrole_overrides or labels.exists()
            else {}
        )
        index_rows = _load_index(index_path)
        previous = _load_features(output)
        gate = OneShotGate(
            max_duration_s=float(args.max_duration),
            cymbal_max_duration_s=float(args.cymbal_max_duration),
            flam_window_s=float(args.flam_window),
        )
        rows, rejects, skip_messages = build_features(
            pool,
            index_rows,
            previous=previous,
            overrides=overrides,
            gate=gate,
        )
        rows.sort(key=lambda row: str(row["sha256"]))
        _write_json(output, rows)

        calibration_path = args.calibration.parent.resolve() / args.calibration.name
        existing = _load_calibration(calibration_path)
        if args.recalibrate or existing is None:
            _write_json(calibration_path, compute_calibration(rows))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ghostbreak-features: {exc}", file=sys.stderr)
        return 2

    _report(rows, rejects, skip_messages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
