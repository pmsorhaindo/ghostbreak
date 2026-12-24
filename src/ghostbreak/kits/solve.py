"""Seeded conditional kit search over the descriptor cache (#79).

Pure scoring helpers first, then a beam search (width 8) that picks kick,
snare, hat and perc in order, with optional variant roles last. Diversity
across ``n`` kits uses MMR (α 0.35). ``select_samples`` and ``plan_variants``
are untouched; this path is opt-in.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ghostbreak.generator.patterns import Break
from ghostbreak.kits.manifest import (
    CORE_ROLES,
    VARIANT_ROLES,
    Kit,
    KitEntry,
)
from ghostbreak.kits.presets import StylePreset
from ghostbreak.project.breakbeat import Hit
from ghostbreak.samples.features import (
    CALIBRATION_FIELDS,
    CALIBRATION_VERSION,
    CACHE_VERSION,
    compute_calibration,
)

# #84 preference vector fields: shared with audition.features via samples.features.
_PREFERENCE_FIELDS: tuple[str, ...] = CALIBRATION_FIELDS

BEAM_WIDTH = 8
MMR_ALPHA = 0.35
NEAR_TIE_EPS = 1e-9

# Track indices match the generator: kick, snare, hat, perc.
_ROLE_TRACK = {"kick": 0, "snare": 1, "hat": 2, "perc": 3}
_CORE_ORDER = ("kick", "snare", "hat", "perc")

# Shared production signature (kit-pipeline §1). Stereo width uses side/mid.
_SIGNATURE_FIELDS = (
    ("timbre", "bandwidth_ceiling_hz"),
    ("envelope", "noise_floor_db"),
    ("envelope", "tail_to_floor_s"),
    ("timbre", "early_crest_db"),
    ("timbre", "side_mid_ratio_db"),
)

# Variant role → (sample class, optional required subrole).
_VARIANT_SPEC: dict[str, tuple[str, str | None]] = {
    "ghost_snare": ("snare", None),
    "alt_snare": ("snare", None),
    "open_hat": ("hat", "open_hat"),
    "alt_hat": ("hat", None),
    "alt_kick": ("kick", None),
    "second_perc": ("perc", None),
}


@dataclass(frozen=True)
class KitScores:
    """Component scores for one assembled kit.

    ``total`` is ``style_fit + λc·cohesion + λp·pack_bonus − λm·masking``
    with the preset weights. ``details`` holds named sub-terms (for example
    a distractor's masking reason) so listening notes can explain a score.
    """

    total: float
    style_fit: float
    cohesion: float
    pack_bonus: float
    masking: float
    details: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "details", dict(self.details))


@dataclass(frozen=True)
class BuiltKit:
    """A :class:`Kit` plus the score breakdown that produced it."""

    kit: Kit
    scores: KitScores
    signature: tuple[float, ...] = ()


@dataclass(frozen=True)
class BuildKitsResult:
    """Kits from :func:`build_kits`, with forced kick/snare reuse reported."""

    kits: tuple[BuiltKit, ...]
    forced_reuse: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "forced_reuse",
            {role: tuple(sha) for role, sha in self.forced_reuse.items()},
        )

    def __iter__(self):
        return iter(self.kits)

    def __len__(self) -> int:
        return len(self.kits)

    def __getitem__(self, index: int) -> BuiltKit:
        return self.kits[index]


@dataclass(frozen=True)
class GateCounts:
    """How many candidates a role lost to each gate."""

    role: str
    pool: int
    one_shot: int
    decay: int
    surviving: int

    def as_dict(self) -> dict[str, int]:
        return {
            "pool": self.pool,
            "one_shot": self.one_shot,
            "decay": self.decay,
            "surviving": self.surviving,
        }


def step_length_s(bpm: int | float) -> float:
    """Duration of one 16th-note step at 1X (15/BPM seconds)."""

    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or float(bpm) <= 0:
        raise ValueError("bpm must be a positive number")
    return 15.0 / float(bpm)


def min_same_track_gap_steps(pattern: Break, role: str) -> int | None:
    """Minimum gap in steps between consecutive hits of ``role`` on one pattern.

    Returns ``None`` when the track has fewer than two hits (no gap to gate).
    """

    track = _ROLE_TRACK.get(role)
    if track is None:
        raise ValueError(f"unknown core role for gap: {role!r}")
    steps = sorted(hit.step for hit in pattern.hits if hit.track == track)
    if len(steps) < 2:
        return None
    gaps = [b - a for a, b in zip(steps, steps[1:]) if b > a]
    return min(gaps) if gaps else None


def min_same_track_gap_s(pattern: Break, role: str) -> float | None:
    """Minimum same-track gap in seconds at the pattern's 1X step length."""

    steps = min_same_track_gap_steps(pattern, role)
    if steps is None:
        return None
    return steps * step_length_s(pattern.bpm_hint)


def passes_decay_gate(
    row: Mapping[str, Any],
    breaks: Sequence[Break],
    role: str,
    *,
    k: float,
) -> bool:
    """True when ``decay_−20dB ≤ k × min_same_track_gap`` for every break."""

    decay = _envelope_field(row, "decay_20db_s")
    if decay is None:
        return False
    for pattern in breaks:
        gap = min_same_track_gap_s(pattern, role)
        if gap is None:
            continue
        if decay > k * gap:
            return False
    return True


def pack_folder(relative_path: str) -> str:
    """Parent folder of a pool-relative path (``.`` for a top-level file)."""

    parent = Path(relative_path).parent
    if str(parent) in {"", "."}:
        return "."
    return parent.as_posix()


def value_to_percentile(
    value: float,
    anchors: Mapping[str, float],
) -> float | None:
    """Map a raw descriptor onto [0, 100] using frozen p25/p50/p75 anchors.

    Anchors with the same raw value count as one, at the tied percentile
    nearest 50, so the library median is always the 50th percentile. When all
    anchors tie the library has no spread to measure against, and every value
    is a neutral 50.
    """

    points: list[tuple[float, float]] = []
    for label, pct in (("p25", 25.0), ("p50", 50.0), ("p75", 75.0)):
        if label not in anchors:
            continue
        points.append((float(anchors[label]), pct))
    if not points:
        return None
    points.sort(key=lambda item: item[0])
    # Collapse identical raw values so interpolation stays well-defined.
    collapsed: list[tuple[float, float]] = []
    for raw, pct in points:
        # Relative tolerance: interpolating equal samples can differ in the last bit.
        if collapsed and math.isclose(raw, collapsed[-1][0], rel_tol=1e-9, abs_tol=1e-15):
            nearest = min(collapsed[-1][1], pct, key=lambda tied: abs(tied - 50.0))
            collapsed[-1] = (collapsed[-1][0], nearest)
        else:
            collapsed.append((raw, pct))
    if len(collapsed) == 1:
        return 50.0
    if value <= collapsed[0][0]:
        x0, y0 = collapsed[0]
        x1, y1 = collapsed[1]
        return _clamp_pct(_lerp(value, x0, y0, x1, y1))
    if value >= collapsed[-1][0]:
        x0, y0 = collapsed[-2]
        x1, y1 = collapsed[-1]
        return _clamp_pct(_lerp(value, x0, y0, x1, y1))
    for (x0, y0), (x1, y1) in zip(collapsed, collapsed[1:]):
        if x0 <= value <= x1:
            return _clamp_pct(_lerp(value, x0, y0, x1, y1))
    return None


def style_fit_score(
    row: Mapping[str, Any],
    role: str,
    preset: StylePreset,
    calibration: Mapping[str, Any],
) -> float:
    """Average fit of within-role percentiles to the preset's folklore targets."""

    targets = preset.targets.get(role)
    if not targets:
        return 0.0
    roles = calibration.get("roles", {})
    role_cal = roles.get(role, {})
    scores: list[float] = []
    for field_name, spec in targets.items():
        raw = _descriptor_value(row, field_name)
        if raw is None:
            continue
        anchors = role_cal.get(field_name)
        if not anchors:
            continue
        pct = value_to_percentile(raw, anchors)
        if pct is None:
            continue
        lo = float(spec["lo"])
        hi = float(spec["hi"])
        if lo <= pct <= hi:
            scores.append(1.0)
        else:
            distance = lo - pct if pct < lo else pct - hi
            scores.append(max(0.0, 1.0 - distance / 50.0))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def cohesion_score(
    rows_by_role: Mapping[str, Mapping[str, Any]],
    calibration: Mapping[str, Any],
) -> tuple[float, dict[str, float]]:
    """Negative spread of signature features and centroid percentiles."""

    details: dict[str, float] = {}
    signature_spreads: list[float] = []
    for section, name in _SIGNATURE_FIELDS:
        values = [
            value
            for role, row in rows_by_role.items()
            if (value := _nested_field(row, section, name)) is not None
        ]
        if len(values) >= 2:
            spread = _population_std(values)
            details[f"spread_{name}"] = spread
            signature_spreads.append(spread)

    centroid_pcts: list[float] = []
    roles = calibration.get("roles", {})
    for role, row in rows_by_role.items():
        raw = _timbre_field(row, "spectral_centroid_hz")
        anchors = roles.get(role, {}).get("spectral_centroid_hz")
        if raw is None or not anchors:
            continue
        pct = value_to_percentile(raw, anchors)
        if pct is not None:
            centroid_pcts.append(pct)
    centroid_spread = _population_std(centroid_pcts) if len(centroid_pcts) >= 2 else 0.0
    details["spread_centroid_percentile"] = centroid_spread

    # Normalise Hz/dB spreads roughly onto a [0, ~1] penalty scale.
    sig_penalty = 0.0
    if signature_spreads:
        # Relative spread: std / (abs(mean) + eps), averaged.
        relative: list[float] = []
        for section, name in _SIGNATURE_FIELDS:
            values = [
                value
                for role, row in rows_by_role.items()
                if (value := _nested_field(row, section, name)) is not None
            ]
            if len(values) < 2:
                continue
            mean = sum(values) / len(values)
            relative.append(_population_std(values) / (abs(mean) + 1e-9))
        sig_penalty = sum(relative) / len(relative) if relative else 0.0
    cohesion = -(sig_penalty + centroid_spread / 100.0)
    details["cohesion"] = cohesion
    return cohesion, details


def pack_bonus_score(
    rows_by_role: Mapping[str, Mapping[str, Any]],
    features: Sequence[Mapping[str, Any]],
) -> tuple[float, dict[str, float]]:
    """Share of kit roles in one pack folder × that folder's completeness / 4."""

    folders = [pack_folder(str(row["path"])) for row in rows_by_role.values()]
    return _pack_bonus(folders, _pack_completeness(features) if folders else {})


def _pack_completeness(features: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Pack folder → share of the four core roles it can supply."""

    roles: dict[str, set[str]] = {}
    for row in features:
        found = roles.setdefault(pack_folder(str(row["path"])), set())
        sample_class = str(row.get("class", ""))
        if sample_class in CORE_ROLES:
            found.add(sample_class)
    return {folder: len(found) / 4.0 for folder, found in roles.items()}


def _pack_bonus(
    folders: Sequence[str], completeness_by_folder: Mapping[str, float]
) -> tuple[float, dict[str, float]]:
    if not folders:
        return 0.0, {"pack_share": 0.0, "pack_completeness": 0.0}
    best_folder, best_count = max(
        Counter(folders).items(), key=lambda item: (item[1], item[0])
    )
    share = best_count / len(folders)
    completeness = completeness_by_folder.get(best_folder, 0.0)
    bonus = share * completeness
    return bonus, {
        "pack_share": share,
        "pack_completeness": completeness,
        "pack_bonus": bonus,
    }


def masking_score(
    rows_by_role: Mapping[str, Mapping[str, Any]],
) -> tuple[float, dict[str, float]]:
    """Band-overlap and sub-90 Hz penalties (higher is worse)."""

    details: dict[str, float] = {}
    total = 0.0

    kick = rows_by_role.get("kick")
    perc = rows_by_role.get("perc")
    if kick is not None and perc is not None:
        # Kick/perc overlap on sub + body (energy-share products, summed).
        kick_perc = 0.0
        for band in ("band_sub", "band_body"):
            a = _timbre_field(kick, band)
            b = _timbre_field(perc, band)
            if a is not None and b is not None:
                kick_perc += a * b
        details["masking_kick_perc"] = kick_perc
        total += kick_perc

    snare = rows_by_role.get("snare")
    if snare is not None:
        sub = _timbre_field(snare, "band_sub")
        if sub is not None:
            details["masking_snare_sub"] = sub
            total += sub

        if perc is not None:
            mid_a = _timbre_field(snare, "band_mid")
            mid_b = _timbre_field(perc, "band_mid")
            mid_overlap = 0.0
            if mid_a is not None and mid_b is not None:
                mid_overlap = mid_a * mid_b
            subrole = perc.get("subrole")
            key = (
                "masking_snare_clap_mid"
                if subrole == "clap"
                else "masking_snare_perc_mid"
            )
            details[key] = mid_overlap
            total += mid_overlap

    details["masking"] = total
    return total, details


def score_partial(
    rows_by_role: Mapping[str, Mapping[str, Any]],
    *,
    preset: StylePreset,
    calibration: Mapping[str, Any],
    features: Sequence[Mapping[str, Any]],
    preference_weights: Mapping[str, float] | None = None,
) -> KitScores:
    """Score an incomplete or complete role assignment.

    Folklore preset weights always form the base score. When private
    Bradley–Terry weights from #84 are supplied (or loaded by
    :func:`build_kits` from ``data/private/kit-weights.json``), their
    linear preference term ``wᵀz`` is added. With no weights file, behaviour
    matches the folklore prior exactly.
    """

    return _KitScorer(
        preset=preset,
        calibration=calibration,
        features=features,
        preference_weights=preference_weights,
    ).score(rows_by_role)


class _KitScorer:
    """:func:`score_partial` with the parts that don't depend on the kit done once.

    A beam search scores thousands of partial kits against one library, preset
    and calibration. The pack index and preference scales are built up front,
    and each row's folder and style fit are kept after first use.
    """

    def __init__(
        self,
        *,
        preset: StylePreset,
        calibration: Mapping[str, Any],
        features: Sequence[Mapping[str, Any]],
        preference_weights: Mapping[str, float] | None = None,
    ) -> None:
        self._preset = preset
        self._calibration = calibration
        self._completeness = _pack_completeness(features)
        # (row identity, style role) → (row, folder, style fit). Holding the row
        # keeps its identity from being reused while the scorer lives.
        self._rows: dict[tuple[int, str], tuple[Mapping[str, Any], str, float]] = {}
        self._preference: Callable[[Sequence[float]], float] | None = None
        if preference_weights is not None:
            # Local import keeps the folklore path free of the preferences module
            # when no weights file exists.
            from ghostbreak.kits.preferences import preference_scorer

            self._preference = preference_scorer(
                preference_weights, calibration=calibration
            )

    def _row(self, role: str, row: Mapping[str, Any]) -> tuple[str, float]:
        style_role = _style_role(role)
        key = (id(row), style_role)
        known = self._rows.get(key)
        if known is None:
            fit = 0.0
            if role in CORE_ROLES or role in VARIANT_ROLES:
                fit = style_fit_score(row, style_role, self._preset, self._calibration)
            known = (row, pack_folder(str(row["path"])), fit)
            self._rows[key] = known
        return known[1], known[2]

    def score(self, rows_by_role: Mapping[str, Mapping[str, Any]]) -> KitScores:
        style = 0.0
        folders: list[str] = []
        for role, row in rows_by_role.items():
            folder, fit = self._row(role, row)
            folders.append(folder)
            style += fit

        cohesion, cohesion_details = cohesion_score(rows_by_role, self._calibration)
        pack, pack_details = _pack_bonus(folders, self._completeness)
        masking, masking_details = masking_score(rows_by_role)

        weights = self._preset.weights
        total = (
            weights.get("style_fit", 1.0) * style
            + weights.get("cohesion", 1.0) * cohesion
            + weights.get("pack_bonus", 1.0) * pack
            - weights.get("masking", 1.0) * masking
        )
        details = {**cohesion_details, **pack_details, **masking_details}
        if self._preference is not None:
            pref = self._preference(_rows_feature_vector(rows_by_role))
            details["preference"] = pref
            total = total + pref
        return KitScores(
            total=total,
            style_fit=style,
            cohesion=cohesion,
            pack_bonus=pack,
            masking=masking,
            details=details,
        )


def kit_signature_vector(
    rows_by_role: Mapping[str, Mapping[str, Any]],
) -> tuple[float, ...]:
    """Mean signature features across assigned core roles (diversity space)."""

    means: list[float] = []
    for section, name in _SIGNATURE_FIELDS:
        values = [
            value
            for role in _CORE_ORDER
            if (row := rows_by_role.get(role)) is not None
            if (value := _nested_field(row, section, name)) is not None
        ]
        means.append(sum(values) / len(values) if values else 0.0)
    # Append mean centroid Hz for extra separation between families.
    centroids = [
        value
        for role in _CORE_ORDER
        if (row := rows_by_role.get(role)) is not None
        if (value := _timbre_field(row, "spectral_centroid_hz")) is not None
    ]
    means.append(sum(centroids) / len(centroids) if centroids else 0.0)
    return tuple(means)


def mmr_select(
    candidates: Sequence[BuiltKit],
    n: int,
    *,
    alpha: float = MMR_ALPHA,
    used_kick_snare: Mapping[str, set[str]] | None = None,
) -> tuple[list[BuiltKit], dict[str, list[str]]]:
    """Greedy MMR over kit signature vectors; avoid kick/snare reuse when possible.

    Returns the selected kits and a ``forced_reuse`` map of role → sha256 list
    for kick/snare hashes that had to be reused.
    """

    if n < 0:
        raise ValueError("n must be non-negative")
    if not candidates:
        return [], {"kick": [], "snare": []}

    remaining = list(candidates)
    selected: list[BuiltKit] = []
    used = {
        "kick": set(used_kick_snare.get("kick", set()) if used_kick_snare else ()),
        "snare": set(used_kick_snare.get("snare", set()) if used_kick_snare else ()),
    }
    forced: dict[str, list[str]] = {"kick": [], "snare": []}

    while len(selected) < n and remaining:
        # Prefer candidates that avoid reusing a kick or snare while that role
        # still has an unused hash in the remaining pool. Roles are independent:
        # exhausting kicks must not drop the snare-freshness constraint.
        preferred = [
            index
            for index, candidate in enumerate(remaining)
            if _avoids_unnecessary_reuse(candidate, used, remaining)
        ]
        pool_indexes = preferred or list(range(len(remaining)))
        best_index = None
        best_key: tuple[float, str] | None = None
        for index in pool_indexes:
            candidate = remaining[index]
            relevance = candidate.scores.total
            if not selected:
                diversity_pen = 0.0
            else:
                diversity_pen = max(
                    _signature_similarity(candidate.signature, other.signature)
                    for other in selected
                )
            mmr = alpha * relevance - (1.0 - alpha) * diversity_pen
            key = (mmr, candidate.kit.core["kick"].sha256)
            if best_key is None or key > best_key:
                best_key = key
                best_index = index

        assert best_index is not None
        chosen = remaining.pop(best_index)
        for role in ("kick", "snare"):
            digest = chosen.kit.core[role].sha256
            if digest in used[role]:
                forced[role].append(digest)
            used[role].add(digest)
        selected.append(chosen)

    return selected, forced


def build_kits(
    breaks: Sequence[Break],
    features: Sequence[Mapping[str, Any]],
    preset: StylePreset,
    n: int,
    seed: int,
    *,
    calibration: Mapping[str, Any] | None = None,
    preference_weights: Mapping[str, float] | None = None,
    preference_weights_path: Path | None = None,
) -> BuildKitsResult:
    """Build ``n`` cohesive kits with a seeded beam search over ``features``.

    Candidates are filtered to ``one_shot`` rows and the per-pattern decay
    gate. Core roles are filled in order kick → snare → hat → perc; variant
    roles are attempted last and omitted when none survive. An empty surviving
    core role (including perc) raises ``ValueError`` naming the role and gate
    counts; only missing variant candidates leave a core-only kit.

    When ``preference_weights`` is omitted, loads ``data/private/kit-weights.json``
    if present (#84); otherwise scoring uses the folklore preset weights only.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if not breaks:
        raise ValueError("breaks must be a non-empty sequence")
    if preset.ghost_snare_policy != "same_snare_low_vol":
        # Only the default policy is implemented; others wait on ratings (#84).
        raise ValueError(
            f"unsupported ghost_snare_policy {preset.ghost_snare_policy!r}"
        )

    cal = dict(calibration) if calibration is not None else compute_calibration(
        [dict(row) for row in features if row.get("one_shot")]
    )
    pref_weights = preference_weights
    if pref_weights is None:
        from ghostbreak.kits.preferences import load_weights

        pref_weights = load_weights(preference_weights_path)
    rng = random.Random(seed)
    config_hash = _config_hash(preset, cal)
    index_hash = _index_hash(features)

    pools, gate_counts = _gated_pools(features, breaks, preset.k)
    # Core roles (including perc) must have survivors; only variants may be absent.
    for role in _CORE_ORDER:
        if not pools.get(role):
            counts = gate_counts[role]
            raise ValueError(
                f"no surviving candidates for role {role!r}: "
                f"pool={counts.pool}, one_shot_rejected={counts.one_shot}, "
                f"decay_rejected={counts.decay}"
            )

    scorer = _KitScorer(
        preset=preset,
        calibration=cal,
        features=features,
        preference_weights=pref_weights,
    )
    beam: list[dict[str, Mapping[str, Any]]] = [{}]
    for role in _CORE_ORDER:
        candidates = pools[role]
        beam = _expand_beam(
            beam,
            role,
            candidates,
            scorer=scorer,
            rng=rng,
        )

    # Variant roles last; missing candidates leave a core-only kit.
    for role in VARIANT_ROLES:
        if role == "ghost_snare" and preset.ghost_snare_policy == "same_snare_low_vol":
            continue
        candidates = _variant_candidates(role, pools, features, breaks, preset.k)
        if not candidates:
            continue
        beam = _expand_beam(
            beam,
            role,
            candidates,
            scorer=scorer,
            rng=rng,
        )

    built: list[BuiltKit] = []
    for assignment in beam:
        scores = scorer.score(assignment)
        kit = _assignment_to_kit(
            assignment,
            style=preset.style,
            seed=seed,
            config_hash=config_hash,
            index_hash=index_hash,
            cache_version=CACHE_VERSION,
            calibration_version=int(
                cal.get("calibration_version", CALIBRATION_VERSION)
            ),
        )
        built.append(
            BuiltKit(
                kit=kit,
                scores=scores,
                signature=kit_signature_vector(assignment),
            )
        )

    # Rank the beam for diversity input: score desc, kick sha asc.
    built.sort(
        key=lambda item: (
            -item.scores.total,
            item.kit.core["kick"].sha256,
            item.kit.core["snare"].sha256,
        )
    )
    selected, forced = mmr_select(built, n, alpha=MMR_ALPHA)
    if len(selected) < n:
        # Not enough distinct beam leaves; allow reuse from the same beam by
        # repeating MMR without the uniqueness preference.
        extra, extra_forced = mmr_select(
            built,
            n - len(selected),
            alpha=MMR_ALPHA,
            used_kick_snare={
                "kick": {kit.kit.core["kick"].sha256 for kit in selected},
                "snare": {kit.kit.core["snare"].sha256 for kit in selected},
            },
        )
        for role in ("kick", "snare"):
            forced[role].extend(extra_forced[role])
        selected.extend(extra)

    return BuildKitsResult(
        kits=tuple(selected[:n]),
        forced_reuse={
            role: tuple(forced.get(role, ()))
            for role in ("kick", "snare")
            if forced.get(role)
        },
    )


def _expand_beam(
    beam: Sequence[Mapping[str, Mapping[str, Any]]],
    role: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    scorer: _KitScorer,
    rng: random.Random,
) -> list[dict[str, Mapping[str, Any]]]:
    scored: list[tuple[float, str, dict[str, Mapping[str, Any]]]] = []
    for partial in beam:
        used = {str(row["sha256"]) for row in partial.values()}
        for row in candidates:
            digest = str(row["sha256"])
            if digest in used:
                continue
            nxt = dict(partial)
            nxt[role] = row
            scored.append((scorer.score(nxt).total, digest, nxt))

    if not scored:
        # Every candidate collided with an earlier role's sha; keep the beam.
        return [dict(partial) for partial in beam]

    scored.sort(key=lambda item: (-item[0], item[1]))
    return _sample_near_ties(scored, BEAM_WIDTH, rng)


def _sample_near_ties(
    scored: Sequence[tuple[float, str, dict[str, Mapping[str, Any]]]],
    width: int,
    rng: random.Random,
) -> list[dict[str, Mapping[str, Any]]]:
    """Keep up to ``width`` entries; shuffle near-tied score groups with ``rng``."""

    if len(scored) <= width:
        # Still shuffle near-tied prefixes so seed sensitivity shows up.
        groups = _near_tie_groups(scored)
        ordered: list[tuple[float, str, dict[str, Mapping[str, Any]]]] = []
        for group in groups:
            shuffled = list(group)
            rng.shuffle(shuffled)
            # Within a tie group, restore sha256 ascending after the shuffle
            # only when scores are not near-tied? Issue: near-ties are sampled.
            # Keep the shuffled order for true ties; for the overall sort we
            # already had (score desc, sha asc). Sampling replaces that order.
            ordered.extend(shuffled)
        return [item[2] for item in ordered[:width]]

    # Take a window of candidates that could fill the beam, sampling ties.
    groups = _near_tie_groups(scored)
    chosen: list[dict[str, Mapping[str, Any]]] = []
    for group in groups:
        if len(chosen) >= width:
            break
        need = width - len(chosen)
        pool = list(group)
        if len(pool) <= need:
            rng.shuffle(pool)
            chosen.extend(item[2] for item in pool)
        else:
            chosen.extend(item[2] for item in rng.sample(pool, need))
    return chosen


def _near_tie_groups(
    scored: Sequence[tuple[float, str, dict[str, Mapping[str, Any]]]],
) -> list[list[tuple[float, str, dict[str, Mapping[str, Any]]]]]:
    if not scored:
        return []
    groups: list[list[tuple[float, str, dict[str, Mapping[str, Any]]]]] = []
    current = [scored[0]]
    for item in scored[1:]:
        if abs(item[0] - current[0][0]) <= NEAR_TIE_EPS:
            current.append(item)
        else:
            groups.append(current)
            current = [item]
    groups.append(current)
    return groups


def _gated_pools(
    features: Sequence[Mapping[str, Any]],
    breaks: Sequence[Break],
    k: float,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, GateCounts]]:
    pools: dict[str, list[dict[str, Any]]] = {role: [] for role in CORE_ROLES}
    counts: dict[str, GateCounts] = {}
    for role in CORE_ROLES:
        class_rows = [dict(row) for row in features if row.get("class") == role]
        one_shot_pass = [row for row in class_rows if row.get("one_shot")]
        surviving = [
            row
            for row in one_shot_pass
            if passes_decay_gate(row, breaks, role, k=k)
        ]
        # Deterministic candidate order: sha256 ascending.
        surviving.sort(key=lambda row: str(row["sha256"]))
        pools[role] = surviving
        counts[role] = GateCounts(
            role=role,
            pool=len(class_rows),
            one_shot=len(class_rows) - len(one_shot_pass),
            decay=len(one_shot_pass) - len(surviving),
            surviving=len(surviving),
        )
    return pools, counts


def _variant_candidates(
    role: str,
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
    features: Sequence[Mapping[str, Any]],
    breaks: Sequence[Break],
    k: float,
) -> list[dict[str, Any]]:
    spec = _VARIANT_SPEC.get(role)
    if spec is None:
        return []
    sample_class, required_subrole = spec
    # Prefer already-gated core pool, then re-filter the class from features.
    base = [dict(row) for row in pools.get(sample_class, ())]
    if required_subrole is not None:
        base = [row for row in base if row.get("subrole") == required_subrole]
    if not base and required_subrole is not None:
        base = [
            dict(row)
            for row in features
            if row.get("class") == sample_class
            and row.get("one_shot")
            and row.get("subrole") == required_subrole
            and passes_decay_gate(row, breaks, sample_class, k=k)
        ]
    base.sort(key=lambda row: str(row["sha256"]))
    return base


def _assignment_to_kit(
    assignment: Mapping[str, Mapping[str, Any]],
    *,
    style: str,
    seed: int,
    config_hash: str,
    index_hash: str,
    cache_version: int,
    calibration_version: int,
) -> Kit:
    core = {
        role: KitEntry(str(row["sha256"]), str(row["path"]))
        for role, row in assignment.items()
        if role in CORE_ROLES
    }
    variants = {
        role: KitEntry(str(row["sha256"]), str(row["path"]))
        for role, row in assignment.items()
        if role in VARIANT_ROLES
    }
    return Kit(
        style=style,
        seed=seed,
        core=core,
        variants=variants,
        config_hash=config_hash,
        index_hash=index_hash,
        cache_version=cache_version,
        calibration_version=calibration_version,
    )


def _avoids_unnecessary_reuse(
    candidate: BuiltKit,
    used: Mapping[str, set[str]],
    remaining: Sequence[BuiltKit],
) -> bool:
    """False when ``candidate`` reuses a kick/snare that still has a fresh option."""

    for role in ("kick", "snare"):
        digest = candidate.kit.core[role].sha256
        if digest not in used[role]:
            continue
        if any(other.kit.core[role].sha256 not in used[role] for other in remaining):
            return False
    return True


def _signature_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    # Cosine similarity on equal-length vectors; pad the shorter with zeros.
    length = max(len(a), len(b))
    va = list(a) + [0.0] * (length - len(a))
    vb = list(b) + [0.0] * (length - len(b))
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return dot / (na * nb)


def _style_role(role: str) -> str:
    if role in CORE_ROLES:
        return role
    mapping = {
        "ghost_snare": "snare",
        "alt_snare": "snare",
        "open_hat": "hat",
        "alt_hat": "hat",
        "alt_kick": "kick",
        "second_perc": "perc",
    }
    return mapping.get(role, role)


def _config_hash(preset: StylePreset, calibration: Mapping[str, Any]) -> str:
    payload = {
        "beam_width": BEAM_WIDTH,
        "calibration_version": calibration.get("calibration_version"),
        "mmr_alpha": MMR_ALPHA,
        "preset": preset.to_json(),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _index_hash(features: Sequence[Mapping[str, Any]]) -> str:
    digests = sorted({str(row["sha256"]) for row in features if "sha256" in row})
    blob = "\n".join(digests).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _descriptor_value(row: Mapping[str, Any], field_name: str) -> float | None:
    if field_name in {"decay_20db_s", "decay_40db_s", "noise_floor_db", "tail_to_floor_s"}:
        return _envelope_field(row, field_name)
    return _timbre_field(row, field_name)


def _rows_feature_vector(
    rows_by_role: Mapping[str, Mapping[str, Any]],
) -> list[float]:
    """Dense φ vector for assigned roles (zeros for missing), #80/#84 order."""

    values: list[float] = []
    for role in _CORE_ORDER:
        row = rows_by_role.get(role)
        for field_name in _PREFERENCE_FIELDS:
            if row is None:
                values.append(0.0)
                continue
            raw = _descriptor_value(row, field_name)
            values.append(0.0 if raw is None else float(raw))
    return values


def _timbre_field(row: Mapping[str, Any], name: str) -> float | None:
    return _nested_field(row, "timbre", name)


def _envelope_field(row: Mapping[str, Any], name: str) -> float | None:
    return _nested_field(row, "envelope", name)


def _nested_field(row: Mapping[str, Any], section: str, name: str) -> float | None:
    block = row.get(section)
    if not isinstance(block, Mapping) or name not in block:
        return None
    value = block[name]
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _population_std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _lerp(x: float, x0: float, y0: float, x1: float, y1: float) -> float:
    if abs(x1 - x0) < 1e-15:
        return y0
    t = (x - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def _clamp_pct(value: float) -> float:
    return max(0.0, min(100.0, value))


__all__ = [
    "BEAM_WIDTH",
    "MMR_ALPHA",
    "BuildKitsResult",
    "BuiltKit",
    "GateCounts",
    "KitScores",
    "build_kits",
    "cohesion_score",
    "kit_signature_vector",
    "masking_score",
    "min_same_track_gap_s",
    "min_same_track_gap_steps",
    "mmr_select",
    "pack_bonus_score",
    "pack_folder",
    "passes_decay_gate",
    "score_partial",
    "step_length_s",
    "style_fit_score",
    "value_to_percentile",
]
