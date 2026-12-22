"""Deterministic musical features of a PatternDocument for the pattern space (#104 F1-B).

``pattern_feature_vector(doc)`` maps a :class:`~ghostbreak.model.pattern_doc.PatternDocument`
to a fixed-order vector over :data:`PATTERN_FEATURE_SPACE`, the
:class:`~ghostbreak.learning.bt.FeatureSpace` that ``learning.bt.fit`` consumes.
Features describe the pattern as it plays outside FILL mode, so FILL trigs are
left out and !FILL trigs count. They are pure functions of the trigs: no audio, no files, no
randomness, and no ``meta``, ``style`` or ``bpm_hint`` (so a rating cannot
leak private names or learn a style label). See docs/pattern-features.md.

Scales come from a fully synthetic corpus built from the seeded generator, so
they need no private data. Like ``kits/preferences.py`` they are the IQR
(``p75 - p25``) per feature; unlike the kit calibration they are computed in
process and cached rather than read from ``data/private/``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np

from ghostbreak.learning.bt import FeatureSpace
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import (
    MAX_MICRO_TICKS,
    MAX_VELOCITY,
    PatternDocument,
    Step,
    Track,
)

SPACE_NAME = "pattern"

# Bump when ``PATTERN_FEATURE_KEYS`` or any feature definition changes.
PATTERN_FEATURE_SCHEMA_VERSION = 1
# Bump when the synthetic corpus or the scale rule changes.
PATTERN_CALIBRATION_VERSION = 1

STEPS_PER_BAR = 16
STEPS_PER_BEAT = 4
GHOST_VELOCITY_MAX = 60
STRONG_VELOCITY_MIN = 100
BACKBEAT_POSITIONS = (4, 12)
AUX_TRACK_MIN = 4

_KICK, _SNARE, _HAT, _PERC = range(4)

# Metrical weights per sixteenth position in a bar: higher is stronger.
_METRICAL_WEIGHT = tuple(
    0 if p == 0 else -1 if p == 8 else -2 if p % 4 == 0 else -3 if p % 2 == 0 else -4
    for p in range(STEPS_PER_BAR)
)

PATTERN_FEATURE_KEYS: tuple[str, ...] = (
    "density.overall",
    "density.occupancy",
    "density.kick",
    "density.snare",
    "density.hat",
    "density.perc",
    "density.aux",
    "density.active_tracks",
    "density.retrig_fraction",
    "sync.lhl_per_bar",
    "sync.offbeat_fraction",
    "sync.sixteenth_fraction",
    "sync.kick_offbeat",
    "sync.snare_off_backbeat",
    "accent.velocity_mean",
    "accent.velocity_std",
    "accent.velocity_range",
    "accent.downbeat_contrast",
    "accent.strong_fraction",
    "ghost.fraction",
    "ghost.snare_per_bar",
    "ghost.snare_fraction",
    "groove.micro_rms",
    "groove.micro_mean",
    "groove.micro_nonzero_fraction",
    "groove.swing",
    "rhythm.position_entropy",
    "rhythm.bar_repetition",
    "rhythm.kick_snare_overlap",
    "rhythm.bar_end_fraction",
)

PATTERN_FEATURE_SPACE = FeatureSpace(SPACE_NAME, PATTERN_FEATURE_KEYS)

_SCALE_FLOOR = 1e-8


def pattern_feature_dict(doc: PatternDocument) -> dict[str, float]:
    """Return every feature of ``doc`` by key, all finite floats.

    A document with no audible trig (none, or all velocity 0) is all zeros.
    """

    if not isinstance(doc, PatternDocument):
        raise TypeError("doc must be a PatternDocument")
    trigs = _active_trigs(doc)
    if not trigs:
        return {key: 0.0 for key in PATTERN_FEATURE_KEYS}

    length = doc.length
    bars = length / STEPS_PER_BAR
    total = len(trigs)
    velocities = np.asarray([step.velocity for _, step in trigs], dtype=np.float64)
    vel = velocities / MAX_VELOCITY
    positions = [(step.step - 1) % STEPS_PER_BAR for _, step in trigs]
    on_beat = np.asarray([p % STEPS_PER_BEAT == 0 for p in positions])
    micro = np.asarray([step.micro_ticks for _, step in trigs], dtype=np.float64)
    micro_norm = micro / MAX_MICRO_TICKS

    def role_trigs(track: int) -> list[tuple[int, Step]]:
        return [(t, s) for t, s in trigs if t == track]

    kicks, snares = role_trigs(_KICK), role_trigs(_SNARE)
    aux = [(t, s) for t, s in trigs if t >= AUX_TRACK_MIN]
    active_tracks = {t for t, _ in trigs}
    occupied = {(s.step) for _, s in trigs}
    ghost_snares = [s for _, s in snares if s.velocity <= GHOST_VELOCITY_MAX]
    even = np.asarray([step.step % 2 == 0 for _, step in trigs])

    feats: dict[str, float] = {
        "density.overall": total / length,
        "density.occupancy": len(occupied) / length,
        "density.kick": len(kicks) / length,
        "density.snare": len(snares) / length,
        "density.hat": len(role_trigs(_HAT)) / length,
        "density.perc": len(role_trigs(_PERC)) / length,
        "density.aux": len(aux) / length,
        "density.active_tracks": len(active_tracks) / (AUX_TRACK_MIN * 2),
        "density.retrig_fraction": _fraction(s.trig_count > 1 for _, s in trigs),
        "sync.lhl_per_bar": _lhl_syncopation(trigs) / bars,
        "sync.offbeat_fraction": float(np.mean(~on_beat)),
        "sync.sixteenth_fraction": _fraction(p % 2 == 1 for p in positions),
        "sync.kick_offbeat": _fraction(
            (s.step - 1) % STEPS_PER_BEAT != 0 for _, s in kicks
        ),
        "sync.snare_off_backbeat": _fraction(
            (s.step - 1) % STEPS_PER_BAR not in BACKBEAT_POSITIONS for _, s in snares
        ),
        "accent.velocity_mean": float(np.mean(vel)),
        "accent.velocity_std": float(np.std(vel)),
        "accent.velocity_range": float(np.max(vel) - np.min(vel)),
        "accent.downbeat_contrast": _contrast(vel, on_beat),
        "accent.strong_fraction": float(np.mean(velocities >= STRONG_VELOCITY_MIN)),
        "ghost.fraction": float(np.mean(velocities <= GHOST_VELOCITY_MAX)),
        "ghost.snare_per_bar": len(ghost_snares) / bars,
        "ghost.snare_fraction": len(ghost_snares) / len(snares) if snares else 0.0,
        "groove.micro_rms": float(np.sqrt(np.mean(micro_norm**2))),
        "groove.micro_mean": float(np.mean(micro_norm)),
        "groove.micro_nonzero_fraction": float(np.mean(micro != 0)),
        "groove.swing": _swing(micro_norm, even),
        "rhythm.position_entropy": _position_entropy(positions),
        "rhythm.bar_repetition": _bar_repetition(trigs, length),
        "rhythm.kick_snare_overlap": _overlap(kicks, snares),
        "rhythm.bar_end_fraction": _fraction(
            p >= STEPS_PER_BAR - STEPS_PER_BEAT for p in positions
        ),
    }
    return {key: float(feats[key]) for key in PATTERN_FEATURE_KEYS}


def pattern_feature_vector(doc: PatternDocument) -> np.ndarray:
    """Return the feature vector of ``doc`` in :data:`PATTERN_FEATURE_KEYS` order."""

    feats = pattern_feature_dict(doc)
    return np.asarray([feats[key] for key in PATTERN_FEATURE_KEYS], dtype=np.float64)


def _active_trigs(doc: PatternDocument) -> list[tuple[int, Step]]:
    return [
        (track.index, step)
        for track in doc.tracks
        for step in track.steps
        if step.velocity > 0 and step.plays()
    ]


def _fraction(flags: Iterable[bool]) -> float:
    values = list(flags)
    return sum(values) / len(values) if values else 0.0


def _contrast(vel: np.ndarray, on_beat: np.ndarray) -> float:
    if not on_beat.any() or on_beat.all():
        return 0.0
    return float(np.mean(vel[on_beat]) - np.mean(vel[~on_beat]))


def _swing(micro_norm: np.ndarray, even: np.ndarray) -> float:
    if not even.any() or even.all():
        return 0.0
    return float(np.mean(micro_norm[even]) - np.mean(micro_norm[~even]))


def _lhl_syncopation(trigs: Sequence[tuple[int, Step]]) -> float:
    """Longuet-Higgins and Lee style syncopation of the combined rhythm.

    Per bar, take the union of onset positions over all tracks. For each onset
    find the next position, cyclic in the bar, with a higher metrical weight;
    if that position is a rest, add the weight difference.
    """

    onsets: dict[int, set[int]] = {}
    for _, step in trigs:
        bar, pos = divmod(step.step - 1, STEPS_PER_BAR)
        onsets.setdefault(bar, set()).add(pos)
    total = 0
    for positions in onsets.values():
        for p in positions:
            for offset in range(1, STEPS_PER_BAR + 1):
                q = (p + offset) % STEPS_PER_BAR
                if _METRICAL_WEIGHT[q] > _METRICAL_WEIGHT[p]:
                    if q not in positions:
                        total += _METRICAL_WEIGHT[q] - _METRICAL_WEIGHT[p]
                    break
    return float(total)


def _position_entropy(positions: Sequence[int]) -> float:
    counts = np.bincount(positions, minlength=STEPS_PER_BAR).astype(np.float64)
    probs = counts[counts > 0] / counts.sum()
    return float(-np.sum(probs * np.log(probs)) / math.log(STEPS_PER_BAR))


def _bar_repetition(trigs: Sequence[tuple[int, Step]], length: int) -> float:
    n_bars = -(-length // STEPS_PER_BAR)
    if n_bars < 2:
        return 1.0
    per_bar: list[set[tuple[int, int]]] = [set() for _ in range(n_bars)]
    for track, step in trigs:
        bar, pos = divmod(step.step - 1, STEPS_PER_BAR)
        per_bar[bar].add((track, pos))
    scores = []
    for first, second in zip(per_bar, per_bar[1:]):
        union = first | second
        scores.append(len(first & second) / len(union) if union else 1.0)
    return float(np.mean(scores))


def _overlap(kicks: Sequence[tuple[int, Step]], snares: Sequence[tuple[int, Step]]) -> float:
    k = {s.step for _, s in kicks}
    n = {s.step for _, s in snares}
    union = k | n
    return len(k & n) / len(union) if union else 0.0


# --- Synthetic-corpus calibration ---------------------------------------

CORPUS_SEEDS = tuple(range(8))
CORPUS_GROOVE_INTENSITIES = (0.0, 0.5, 1.0)


@lru_cache(maxsize=1)
def synthetic_corpus() -> tuple[PatternDocument, ...]:
    """Return the fixed synthetic corpus used for calibration.

    Generated banks (all four styles, three groove intensities, eight seeds)
    plus one seeded mutation of every generated pattern. The mutations thin
    hits, perturb velocities, add retrigs and move percussion and some hats
    onto the auxiliary tracks so every feature varies somewhere in the corpus.
    """

    docs: list[PatternDocument] = []
    for seed in CORPUS_SEEDS:
        for intensity in CORPUS_GROOVE_INTENSITIES:
            bank = generate_pattern_bank(
                seed, 16, groove_seed=seed, groove_intensity=intensity
            )
            docs.extend(bank)
            docs.extend(
                _mutate(doc, f"pattern-corpus:{seed}:{intensity}:{index}", index)
                for index, doc in enumerate(bank)
            )
    return tuple(docs)


def _mutate(doc: PatternDocument, rng_key: str, index: int) -> PatternDocument:
    rng = random.Random(rng_key)
    aux_track = AUX_TRACK_MIN + index % AUX_TRACK_MIN
    split_hats = index % 3 == 0
    retrig_rate = rng.choice((0.0, 0.1, 0.25))
    survivors: list[tuple[int, Step]] = []
    for track in doc.tracks:
        for step in track.steps:
            if rng.random() < 0.15:
                continue
            velocity = max(1, min(MAX_VELOCITY, step.velocity + rng.randint(-20, 20)))
            trig_count = rng.randint(2, 4) if rng.random() < retrig_rate else 1
            target = track.index
            if track.index == _PERC and index % 2:
                target = aux_track
            elif track.index == _HAT and split_hats and step.step % 4 == 3:
                target = AUX_TRACK_MIN + (index + 1) % AUX_TRACK_MIN
            survivors.append(
                (target, replace(step, velocity=velocity, trig_count=trig_count))
            )
    survivors.sort(key=lambda pair: pair[1].seq)
    by_track: dict[int, list[Step]] = {}
    for seq, (target, step) in enumerate(survivors):
        by_track.setdefault(target, []).append(replace(step, seq=seq))
    tracks = tuple(Track(i, tuple(steps)) for i, steps in sorted(by_track.items()))
    return PatternDocument(
        style=doc.style,
        bpm_hint=doc.bpm_hint,
        tracks=tracks,
        length=doc.length,
        groove=doc.groove,
        provenance=doc.provenance,
    )


def compute_calibration(
    docs: Iterable[PatternDocument] | None = None,
) -> dict[str, Any]:
    """Return per-feature percentiles and IQR scales over ``docs``.

    Defaults to :func:`synthetic_corpus`. The result is a JSON-ready mapping.
    ``scale`` is the IQR; where the IQR is not above the floor the corpus
    standard deviation is used instead, and where that is also not above the
    floor the scale is 1.0 (differences stay unscaled).
    """

    corpus = tuple(synthetic_corpus() if docs is None else docs)
    if not corpus:
        raise ValueError("calibration needs at least one document")
    matrix = np.stack([pattern_feature_vector(doc) for doc in corpus], axis=0)
    features: dict[str, dict[str, float]] = {}
    for index, key in enumerate(PATTERN_FEATURE_KEYS):
        column = matrix[:, index]
        p25, p50, p75 = (float(v) for v in np.percentile(column, (25, 50, 75)))
        iqr = p75 - p25
        std = float(np.std(column))
        if iqr > _SCALE_FLOOR:
            scale = iqr
        elif std > _SCALE_FLOOR:
            scale = std
        else:
            scale = 1.0
        features[key] = {
            "p25": p25,
            "p50": p50,
            "p75": p75,
            "iqr": iqr,
            "scale": float(scale),
        }
    return {
        "space": SPACE_NAME,
        "calibration_version": PATTERN_CALIBRATION_VERSION,
        "feature_schema_version": PATTERN_FEATURE_SCHEMA_VERSION,
        "corpus_size": len(corpus),
        "features": features,
    }


@lru_cache(maxsize=1)
def _default_calibration() -> dict[str, Any]:
    return compute_calibration()


def default_calibration() -> dict[str, Any]:
    """Return a copy of the cached calibration over the synthetic corpus."""

    cal = _default_calibration()
    return {**cal, "features": {k: dict(v) for k, v in cal["features"].items()}}


def pattern_scales(calibration: Mapping[str, Any] | None = None) -> np.ndarray:
    """Return per-feature standardisation scales in :data:`PATTERN_FEATURE_KEYS` order.

    Without ``calibration`` the synthetic-corpus scales are used.
    """

    cal = _default_calibration() if calibration is None else calibration
    features = cal.get("features") if isinstance(cal, Mapping) else None
    if not isinstance(features, Mapping):
        raise ValueError("calibration must have a 'features' object")
    scales = np.empty(len(PATTERN_FEATURE_KEYS), dtype=np.float64)
    for index, key in enumerate(PATTERN_FEATURE_KEYS):
        entry = features.get(key)
        if not isinstance(entry, Mapping) or "scale" not in entry:
            raise ValueError(f"calibration is missing a scale for {key!r}")
        scale = float(entry["scale"])
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"calibration scale for {key!r} must be positive and finite")
        scales[index] = scale
    return scales


def standardised_pattern_difference(
    doc_a: PatternDocument,
    doc_b: PatternDocument,
    scales: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``(φA − φB) / scale``, the ``delta`` of a ``learning.bt.Observation``."""

    scale = pattern_scales() if scales is None else np.asarray(scales, dtype=np.float64)
    if scale.shape != (len(PATTERN_FEATURE_KEYS),):
        raise ValueError(
            f"scales length {scale.shape} != feature dimension {len(PATTERN_FEATURE_KEYS)}"
        )
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("scales must be positive and finite")
    return (pattern_feature_vector(doc_a) - pattern_feature_vector(doc_b)) / scale


__all__ = [
    "PATTERN_CALIBRATION_VERSION",
    "PATTERN_FEATURE_KEYS",
    "PATTERN_FEATURE_SCHEMA_VERSION",
    "PATTERN_FEATURE_SPACE",
    "SPACE_NAME",
    "compute_calibration",
    "default_calibration",
    "pattern_feature_dict",
    "pattern_feature_vector",
    "pattern_scales",
    "standardised_pattern_difference",
    "synthetic_corpus",
]
