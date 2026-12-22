"""Genre fit of a kit, and learning from kit ratings (#148).

**Evaluation.** :func:`evaluate_kit` scores a kit's descriptors against any
genre or subgenre. Each role's descriptors become percentiles of the user's
library and are compared with the target's folklore ranges, as in
:func:`ghostbreak.kits.solve.style_fit_score`; cohesion and masking are the
solver's own terms mapped onto 0–100. The result is deterministic and says in
words why a kit fits or does not.

**Learning.** :func:`rate_kit` appends stars, thumbs and A/B outcomes to
``<app_data>/kit-learning/ratings.jsonl``. Records hold descriptors, not paths,
so a rating outlives its kit. :func:`learn_genre` turns them into Bradley–Terry
observations and fits them with :mod:`ghostbreak.learning.bt` in the
:mod:`ghostbreak.kits.preferences` feature space: one fit per genre, shrunk
toward zero, then one per rated subgenre, shrunk toward its genre. Generation
adds the resulting preference term to the folklore score.

Ratings and weights are private and stay in app-data (see #36).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ghostbreak.appdata import (
    is_finite_number,
    open_folder,
    parse_json,
    resolve_app_data,
)
from ghostbreak.audition.ratings import is_private_name
from ghostbreak.kits.manifest import ALL_ROLES, CORE_ROLES, role_class
from ghostbreak.kits.preferences import (
    FEATURE_SCHEMA_VERSION,
    PRIOR_VERSION,
    FitResult,
    kit_space,
    standardisation_scales,
    validate_weights_payload,
)
from ghostbreak.kits.solve import (
    _descriptor_value,
    cohesion_score,
    masking_score,
    value_to_percentile,
)
from ghostbreak.kits.subgenres import SUBGENRES, GenreTarget, all_targets, resolve_target
from ghostbreak.learning import bt
from ghostbreak.samples.features import CALIBRATION_VERSION

# ---------------------------------------------------------------------------
# Genre fit
# ---------------------------------------------------------------------------

# Role fit is the only genre-specific part, so it carries most of the score. The
# shares are the same for every target: with the presets' own cohesion and
# masking weights, a kit could score best on a genre it fits worse.
ROLE_FIT_SHARE = 0.7
COHESION_SHARE = 0.15
MASKING_SHARE = 0.15
VARIANT_ROLE_WEIGHT = 0.5
_STRONG = 80.0
_WEAK = 50.0
_MISS = 0.7  # a descriptor below this fit earns a warning
_MAX_WARNINGS = 8

# descriptor → (noun, word when below the range, word when above it)
_WORDS = {
    "spectral_centroid_hz": ("tone", "darker", "brighter"),
    "rolloff_95_hz": ("top end", "more rolled off", "more extended"),
    "bandwidth_ceiling_hz": ("bandwidth", "narrower", "wider"),
    "band_sub": ("sub energy", "lighter", "heavier"),
    "band_body": ("low-mid body", "thinner", "fuller"),
    "band_mid": ("midrange", "more recessed", "more forward"),
    "band_air": ("air", "duller", "airier"),
    "flatness_attack": ("attack noise", "more tonal", "noisier"),
    "flatness_body": ("body noise", "more tonal", "noisier"),
    "early_crest_db": ("attack", "softer", "punchier"),
    "hit_loudness_db": ("level", "quieter", "louder"),
    "decay_20db_s": ("decay", "shorter", "longer"),
    "decay_40db_s": ("tail", "shorter", "longer"),
}
_ENVELOPE_FIELDS = frozenset({"early_crest_db", "decay_20db_s", "decay_40db_s"})

Rows = Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class GenreFit:
    """How well one kit fits one target. Every score is 0–100, higher is better."""

    target: GenreTarget
    score: float
    components: Mapping[str, float | None]
    roles: Mapping[str, Mapping[str, Any]]
    strengths: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "genre": self.target.genre,
            "subgenre": self.target.subgenre,
            "label": self.target.label,
            "score": self.score,
            "components": dict(self.components),
            "roles": {role: dict(entry) for role, entry in self.roles.items()},
            "strengths": list(self.strengths),
            "warnings": list(self.warnings),
        }


def evaluate_kit(rows: Rows, target: GenreTarget, calibration: Mapping[str, Any]) -> GenreFit:
    """Score ``rows`` (kit role → descriptor row) against ``target``.

    ``score`` is 70% role fit, 15% cohesion and 15% freedom from masking, so
    scores of one kit against different targets differ only by role fit.
    ``components.masking`` is clarity: 100 means nothing masks.
    """

    if unknown := set(rows) - ALL_ROLES:
        raise ValueError(f"unknown kit roles {sorted(unknown)}")
    if not any(role in CORE_ROLES for role in rows):
        raise ValueError("a kit needs at least one core role to evaluate")

    roles: dict[str, dict[str, Any]] = {}
    strengths: list[str] = []
    misses: list[tuple[float, str]] = []
    weighted: list[tuple[float, float]] = []
    groups: dict[str, list[float]] = {"spectral_balance": [], "envelope_punch": []}
    for role in _ordered(rows):
        fields = _role_fields(rows[role], role_class(role), target, calibration)
        if not fields:
            roles[role] = {"score": None, "fields": {}}
            misses.append((0.0, f"{role}: no descriptors to compare"))
            continue
        fit = _mean([entry["fit"] for entry in fields.values()])
        roles[role] = {"score": _pct(fit), "fields": fields}
        weighted.append((fit, 1.0 if role in CORE_ROLES else VARIANT_ROLE_WEIGHT))
        for name, entry in fields.items():
            if role in CORE_ROLES:
                group = "envelope_punch" if name in _ENVELOPE_FIELDS else "spectral_balance"
                groups[group].append(entry["fit"])
            if entry["fit"] < _MISS:
                misses.append((entry["fit"], _miss_text(role, name, entry, target)))
        if 100.0 * fit >= _STRONG:
            strengths.append(f"{role}: sits well in the {target.label} range")
    if not weighted:
        raise ValueError("the kit has no descriptors that this library calibration covers")

    role_fit = sum(fit * weight for fit, weight in weighted) / sum(w for _, w in weighted)
    core = {role: rows[role] for role in CORE_ROLES if role in rows}
    cohesion = math.exp(cohesion_score(core, calibration)[0])
    masking_total, masking_terms = masking_score(core)
    clarity = math.exp(-masking_total)

    score = ROLE_FIT_SHARE * role_fit + COHESION_SHARE * cohesion + MASKING_SHARE * clarity

    misses.sort()
    warnings = [text for _fit, text in misses[:_MAX_WARNINGS]]
    if "perc" not in rows:
        warnings.append("perc: this kit has no percussion")
    if 100.0 * cohesion >= _STRONG:
        strengths.append("cohesion: the hits sound like one kit")
    elif 100.0 * cohesion < _WEAK:
        warnings.append("cohesion: bandwidth, noise floor or tails differ a lot between hits")
    if 100.0 * clarity >= _STRONG:
        strengths.append("masking: kick, snare and percussion leave each other room")
    if masking_terms.get("masking_kick_perc", 0.0) > 0.25:
        warnings.append("masking: kick and percussion share the low end")
    if masking_terms.get("masking_snare_sub", 0.0) > 0.15:
        warnings.append("masking: the snare carries energy below 90 Hz, under the kick")
    snare_perc = masking_terms.get("masking_snare_clap_mid") or masking_terms.get(
        "masking_snare_perc_mid", 0.0
    )
    if snare_perc > 0.25:
        warnings.append("masking: snare and percussion compete in the midrange")
    return GenreFit(
        target=target,
        score=_pct(score),
        components={
            "role_fit": _pct(role_fit),
            **{name: _pct(_mean(fits)) if fits else None for name, fits in groups.items()},
            "cohesion": _pct(cohesion),
            "masking": _pct(clarity),
        },
        roles=roles,
        strengths=tuple(strengths),
        warnings=tuple(warnings),
    )


def compare_genres(
    rows: Rows,
    calibration: Mapping[str, Any],
    targets: Iterable[GenreTarget] | None = None,
) -> list[dict[str, Any]]:
    """Genre-fit score per target, best first. A subgenre wins a tie with a parent."""

    scored = [
        evaluate_kit(rows, target, calibration)
        for target in (all_targets() if targets is None else targets)
    ]
    scored.sort(key=lambda fit: (-fit.score, fit.target.subgenre is None))
    return [
        {
            "genre": fit.target.genre,
            "subgenre": fit.target.subgenre,
            "label": fit.target.label,
            "score": fit.score,
        }
        for fit in scored
    ]


def _role_fields(
    row: Mapping[str, Any],
    sample_class: str,
    target: GenreTarget,
    calibration: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    anchors = calibration.get("roles", {}).get(sample_class, {})
    fields: dict[str, dict[str, float]] = {}
    for name, spec in target.preset.targets.get(sample_class, {}).items():
        raw = _descriptor_value(row, name)
        if raw is None or not anchors.get(name):
            continue
        percentile = value_to_percentile(raw, anchors[name])
        if percentile is None:
            continue
        low, high = float(spec["lo"]), float(spec["hi"])
        distance = max(low - percentile, percentile - high, 0.0)
        fields[name] = {
            "value": raw,
            "percentile": round(percentile, 1),
            "lo": low,
            "hi": high,
            "fit": round(max(0.0, 1.0 - distance / 50.0), 4),
        }
    return fields


def _miss_text(
    role: str, name: str, entry: Mapping[str, float], target: GenreTarget
) -> str:
    noun, below, above = _WORDS[name]
    word = below if entry["percentile"] < entry["lo"] else above
    return (
        f"{role}: {noun} is {word} than {target.label} wants "
        f"(library percentile {entry['percentile']:.0f}, "
        f"target {entry['lo']:.0f}–{entry['hi']:.0f})"
    )


def _ordered(rows: Rows) -> list[str]:
    return [role for role in CORE_ROLES if role in rows] + sorted(set(rows) - set(CORE_ROLES))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _pct(value: float) -> float:
    return round(100.0 * value, 1)


# ---------------------------------------------------------------------------
# Ratings
# ---------------------------------------------------------------------------

RATING_SCHEMA = "ghostbreak.kit-rating"
WEIGHTS_SCHEMA = "ghostbreak.kit-genre-weights"
SCHEMA_VERSION = 1
LEARNING_FOLDER = "kit-learning"
RATINGS_FILE = "ratings.jsonl"

STARS = (1, 2, 3, 4, 5)
NEUTRAL_STARS = 3
THUMBS = {"up": 4, "down": 2}
OUTCOMES = {"this": 1, "other": -1, "tie": 0}
_CONTEXT_KEYS = frozenset({"pattern_id", "pattern_seed", "tempo"})
_RECORD_KEYS = frozenset(
    {
        "timestamp", "genre", "subgenre", "kit_id", "stars", "thumbs", "features", "pair",
        "context", "generated_genre", "generated_subgenre", "fit_score", "revision",
    }
)  # fmt: skip


@dataclass(frozen=True)
class RatedKit:
    """What a rating needs to know about a kit.

    ``generated_for``, ``fit_score`` and ``revision`` describe how the kit was
    made. The genre it is rated for can be another one.
    """

    kit_id: str
    rows: Rows
    generated_for: GenreTarget
    fit_score: float
    revision: int = 0


def rate_kit(
    app_data: str | Path | None,
    kit: RatedKit,
    target: GenreTarget,
    *,
    stars: int | None = None,
    thumbs: str | None = None,
    against: RatedKit | None = None,
    outcome: str | None = None,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one rating and return the stored record.

    Give ``stars`` (1–5) or ``thumbs`` (``up`` / ``down``), an A/B ``outcome``
    (``this``, ``other`` or ``tie``) with the kit it was heard ``against``, or
    both. A later star or thumb rating of the same kit for the same target
    replaces the earlier one when learning.
    """

    if stars is not None and thumbs is not None:
        raise ValueError("give stars or thumbs, not both")
    if stars is not None and (isinstance(stars, bool) or stars not in STARS):
        raise ValueError("stars must be an integer from 1 to 5")
    if thumbs is not None and thumbs not in THUMBS:
        raise ValueError(f"thumbs must be one of {sorted(THUMBS)}")
    if (against is None) != (outcome is None):
        raise ValueError("an A/B rating needs both the other kit and an outcome")
    if outcome is not None and outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {sorted(OUTCOMES)}")
    if stars is None and thumbs is None and outcome is None:
        raise ValueError("give stars, thumbs or an A/B outcome")
    if against is not None and against.kit_id == kit.kit_id:
        raise ValueError("a kit cannot be compared with itself")

    record = {
        "schema": RATING_SCHEMA,
        "version": SCHEMA_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "genre": target.genre,
        "subgenre": target.subgenre,
        "kit_id": kit.kit_id,
        "stars": stars,
        "thumbs": thumbs,
        # How the kit was made, which need not match the rated target above.
        "generated_genre": kit.generated_for.genre,
        "generated_subgenre": kit.generated_for.subgenre,
        "fit_score": kit.fit_score,
        "revision": kit.revision,
        "features": feature_vector(kit.rows),
        "pair": None
        if against is None
        else {
            "kit_id": against.kit_id,
            "outcome": outcome,
            "features": feature_vector(against.rows),
        },
        "context": _check_context(context),
    }
    line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with open_folder(resolve_app_data(app_data), LEARNING_FOLDER, create=True) as folder:
        folder.append_line(RATINGS_FILE, line)
    return record


def scan_ratings(app_data: str | Path | None = None) -> tuple[list[dict[str, Any]], int]:
    """Readable rating records in order, and how many lines were unreadable."""

    try:
        with open_folder(resolve_app_data(app_data), LEARNING_FOLDER) as folder:
            lines = folder.read(RATINGS_FILE).decode("utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return [], 0
    records: list[dict[str, Any]] = []
    corrupt = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            record = parse_json(line)
        except ValueError:
            record = None
        if _valid_record(record):
            records.append(record)
        else:
            corrupt += 1
    return records, corrupt


def latest_ratings(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Kit id → its newest star or thumb rating."""

    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        if _stars(record) is not None:
            latest[record["kit_id"]] = {
                name: record[name]
                for name in ("stars", "thumbs", "genre", "subgenre", "timestamp")
            }
    return latest


def feature_vector(rows: Rows) -> list[float | None]:
    """Core-role descriptors in ``feature_keys`` order; ``None`` when unmeasured."""

    vector: list[float | None] = []
    for key in kit_space().keys:
        role, _, name = key.partition(".")
        vector.append(_descriptor_value(rows[role], name) if role in rows else None)
    return vector


def _check_context(context: Mapping[str, Any] | None) -> dict[str, Any]:
    if context is None:
        return {}
    if not isinstance(context, Mapping) or set(context) - _CONTEXT_KEYS:
        raise ValueError(f"context may only have {sorted(_CONTEXT_KEYS)}")
    for name, value in context.items():
        if name == "pattern_id":
            valid = (
                isinstance(value, str)
                and 0 < len(value) <= 128
                and not is_private_name(value)
            )
        elif name == "pattern_seed":
            valid = isinstance(value, int) and not isinstance(value, bool)
        else:
            valid = is_finite_number(value) and value > 0
        if not valid:
            raise ValueError(f"context.{name} is not valid")
    return dict(context)


def _valid_record(record: Any) -> bool:
    """True for a complete record. Any other JSON value is false, never an error."""

    if (
        not isinstance(record, dict)
        or record.get("schema") != RATING_SCHEMA
        or record.get("version") != SCHEMA_VERSION
        or record.get("feature_schema_version") != FEATURE_SCHEMA_VERSION
        or not _RECORD_KEYS <= set(record)
        or not isinstance(record["kit_id"], str)
        or not isinstance(record["timestamp"], str)
        or not isinstance(record["context"], dict)
        or not _valid_target(record["genre"], record["subgenre"])
        or not _valid_target(record["generated_genre"], record["generated_subgenre"])
        or not _valid_vector(record["features"])
        or not is_score(record["fit_score"])
        or not is_revision(record["revision"])
    ):
        return False
    stars, thumbs, pair = record["stars"], record["thumbs"], record["pair"]
    if stars is not None and (type(stars) is not int or stars not in STARS):
        return False
    if thumbs is not None and (not isinstance(thumbs, str) or thumbs not in THUMBS):
        return False
    if pair is None:
        return (stars is None) != (thumbs is None)
    return (
        (stars is None or thumbs is None)
        and isinstance(pair, dict)
        and isinstance(pair.get("kit_id"), str)
        and isinstance(pair.get("outcome"), str)
        and pair["outcome"] in OUTCOMES
        and _valid_vector(pair.get("features"))
    )


def _valid_target(genre: Any, subgenre: Any) -> bool:
    return (
        isinstance(genre, str)
        and genre in SUBGENRES
        and (subgenre is None or (isinstance(subgenre, str) and subgenre in SUBGENRES[genre]))
    )


def is_score(value: Any) -> bool:
    return is_finite_number(value) and 0 <= value <= 100


def is_revision(value: Any) -> bool:
    return type(value) is int and value >= 0


def _valid_vector(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == kit_space().dim
        and all(item is None or is_finite_number(item) for item in value)
    )


def _stars(record: Mapping[str, Any]) -> int | None:
    if record["stars"] is not None:
        return record["stars"]
    return None if record["thumbs"] is None else THUMBS[record["thumbs"]]


# ---------------------------------------------------------------------------
# Learning
# ---------------------------------------------------------------------------

# Stronger shrinkage than bt.LAMBDA_GRID: a few star ratings should tilt the
# folklore score, not drown it.
LAMBDA_GRID = (1.0, 3.0, 10.0, 30.0, 100.0)

# Each rated kit is compared with at most this many earlier ones, so the
# number of observations grows linearly with the ratings.
MAX_STAR_PAIRS = 8

# Smallest difference worth one standard unit. Library percentiles alone can
# make an inaudible spread (sub energy in hats) look decisive.
_SCALE_FLOORS = {
    "spectral_centroid_hz": 50.0,
    "rolloff_95_hz": 200.0,
    "bandwidth_ceiling_hz": 200.0,
    "early_crest_db": 0.5,
    "hit_loudness_db": 0.5,
    "decay_20db_s": 0.01,
    "decay_40db_s": 0.01,
}
_DEFAULT_SCALE_FLOOR = 0.02  # band shares and flatness, both 0–1
_MAX_DELTA = 4.0


@dataclass(frozen=True)
class LearnedPreference:
    """Fitted weights for one target, with the scales they were fitted on."""

    genre: str
    subgenre: str | None
    revision: int
    weights: np.ndarray
    scales: np.ndarray

    def weights_for(self, calibration: Mapping[str, Any]) -> dict[str, float]:
        """Weights for :func:`~ghostbreak.kits.solve.score_partial`.

        That function standardises with the current calibration's scales, so
        the same preference is re-expressed in those units. A rescan therefore
        does not change what was learned.
        """

        rescaled = self.weights * standardisation_scales(calibration) / self.scales
        return kit_space().weights_from_vector(rescaled)

    def probability(self, rows: Rows, calibration: Mapping[str, Any]) -> float:
        """Predicted chance that this kit beats a library-median kit."""

        delta = _delta(feature_vector(rows), _median_vector(calibration), self.scales)
        return round(float(1.0 / (1.0 + np.exp(-float(self.weights @ delta)))), 4)

    def describe(self) -> dict[str, Any]:
        return {"genre": self.genre, "subgenre": self.subgenre, "revision": self.revision}


def load_preference(
    app_data: str | Path | None, target: GenreTarget
) -> LearnedPreference | None:
    """Learned weights for ``target``, else for its genre, else ``None``."""

    state = _load_state(app_data, target.genre)
    if state is None:
        return None
    subgenre = target.subgenre if target.subgenre in state["fits"] else None
    payload = validate_weights_payload(state["fits"][subgenre or ""])
    return LearnedPreference(
        genre=target.genre,
        subgenre=subgenre,
        revision=state["revision"],
        weights=kit_space().prior_vector(payload["weights"]),
        scales=np.asarray(state["scales"], dtype=np.float64),
    )


def learn_genre(
    app_data: str | Path | None, genre: str, calibration: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Refit ``genre`` and its rated subgenres. ``None`` when it has no ratings.

    The revision only goes up when the weights change, so repeating a fit
    without new ratings is a no-op.
    """

    genre = resolve_target(genre).genre
    records = [record for record in scan_ratings(app_data)[0] if record["genre"] == genre]
    if not records:
        return None
    scales = _fit_scales(calibration)
    space = kit_space()
    fits: dict[str, dict[str, Any]] = {}
    fits[""] = _fit(records, calibration, scales, None)
    prior = space.prior_vector(fits[""]["weights"])
    for subgenre in SUBGENRES[genre]:
        chosen = [record for record in records if record["subgenre"] == subgenre]
        if chosen:
            fits[subgenre] = _fit(chosen, calibration, scales, prior)

    previous = _load_state(app_data, genre)
    changed = (
        previous is None
        or previous["fits"] != fits
        or previous["scales"] != scales.tolist()
    )
    if changed:
        revision = 1 if previous is None else previous["revision"] + 1
        document = {
            "schema": WEIGHTS_SCHEMA,
            "version": SCHEMA_VERSION,
            "genre": genre,
            "revision": revision,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scales": scales.tolist(),
            "fits": fits,
        }
        with open_folder(resolve_app_data(app_data), LEARNING_FOLDER, create=True) as folder:
            folder.write_json(_weights_file(genre), document)
    else:
        revision = previous["revision"]
    return {
        "genre": genre,
        "revision": revision,
        "changed": changed,
        "ratings": len(records),
        "fits": [
            {
                "subgenre": name or None,
                "sample_count": payload["sample_count"],
                "held_out_accuracy": payload["held_out_accuracy"],
                "lambda": payload["lambda"],
                "top_weights": _top_weights(payload["weights"]),
            }
            for name, payload in fits.items()
        ],
    }


def score_progress(
    records: Iterable[Mapping[str, Any]], kits: Iterable[Mapping[str, Any]] = ()
) -> dict[str, list[dict[str, Any]]]:
    """Per genre, mean fit and rating of the kits made at each learning revision.

    A kit counts under the genre it was generated for, with the fit it had
    there. Stars given to it for another genre teach that genre, but say
    nothing about how well this one generates, so they are left out here.
    ``kits`` are stored kits as ``{kit_id, genre, revision, fit_score}``; rated
    kits that have since been deleted are still counted from their ratings.
    The same kit made again at a later revision counts once under each.
    Revision 0 is folklore only.
    """

    known: dict[tuple[str, str, int], dict[str, Any]] = {}
    for record in records:
        entry = known.setdefault(
            (record["generated_genre"], record["kit_id"], record["revision"]),
            {"fit": record["fit_score"], "stars": None},
        )
        stars = _stars(record)
        if stars is not None and record["genre"] == record["generated_genre"]:
            entry["stars"] = stars
    for kit in kits:
        key = (kit["genre"], kit["kit_id"], kit["revision"])
        known.setdefault(key, {"stars": None})["fit"] = kit["fit_score"]

    grouped: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for (genre, _kit_id, revision), entry in known.items():
        grouped.setdefault(genre, {}).setdefault(revision, []).append(entry)
    progress: dict[str, list[dict[str, Any]]] = {}
    for genre in sorted(grouped):
        progress[genre] = []
        for revision, entries in sorted(grouped[genre].items()):
            stars = [entry["stars"] for entry in entries if entry["stars"] is not None]
            progress[genre].append(
                {
                    "revision": revision,
                    "kits": len(entries),
                    "mean_fit": round(_mean([entry["fit"] for entry in entries]), 1),
                    "rated": len(stars),
                    "mean_stars": round(_mean(stars), 2) if stars else None,
                }
            )
    return progress


def _fit(
    records: Sequence[Mapping[str, Any]],
    calibration: Mapping[str, Any],
    scales: np.ndarray,
    prior: np.ndarray | None,
) -> dict[str, Any]:
    fitted = bt.fit(
        _observations(records, calibration, scales),
        kit_space(),
        None if prior is None else prior.tolist(),
        lambda_grid=LAMBDA_GRID,
    )
    return FitResult(
        weights=fitted.weights,
        sample_count=fitted.sample_count,
        held_out_accuracy=fitted.held_out_accuracy,
        consistency=None,
        rejected_count=0,
        lambda_=fitted.lambda_,
        log_version=SCHEMA_VERSION,
        calibration_version=int(calibration.get("calibration_version", CALIBRATION_VERSION)),
        prior_version=PRIOR_VERSION,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
    ).to_json()


def _observations(
    records: Sequence[Mapping[str, Any]],
    calibration: Mapping[str, Any],
    scales: np.ndarray,
) -> list[bt.Observation]:
    """A/B outcomes, plus what the star ratings imply.

    Each rated kit is compared with a library-median kit (above three stars
    wins, below loses), so one rating already counts, and with recently rated
    kits that got a different number of stars.
    """

    observations: list[bt.Observation] = []

    def add(a: Sequence[Any], b: Sequence[Any], sign: int, a_id: str, b_id: str) -> None:
        vote = {1: "1", -1: "2", 0: "t"}[sign]
        observations.append(bt.Observation(_delta(a, b, scales), vote, sign, a_id, b_id))

    latest: dict[tuple[str, str | None], Mapping[str, Any]] = {}
    for record in records:
        if pair := record["pair"]:
            add(
                record["features"],
                pair["features"],
                OUTCOMES[pair["outcome"]],
                record["kit_id"],
                pair["kit_id"],
            )
        if _stars(record) is not None:
            key = (record["kit_id"], record["subgenre"])
            latest.pop(key, None)
            latest[key] = record

    median = _median_vector(calibration)
    rated = list(latest.values())
    for index, record in enumerate(rated):
        stars = _stars(record)
        sign = (stars > NEUTRAL_STARS) - (stars < NEUTRAL_STARS)
        add(record["features"], median, sign, record["kit_id"], "median")
        for other in rated[max(0, index - MAX_STAR_PAIRS) : index]:
            other_stars = _stars(other)
            # Stars given for different subgenres are not comparable.
            if other_stars == stars or other["subgenre"] != record["subgenre"]:
                continue
            add(
                record["features"],
                other["features"],
                1 if stars > other_stars else -1,
                record["kit_id"],
                other["kit_id"],
            )
    return observations


def _delta(a: Sequence[Any], b: Sequence[Any], scales: np.ndarray) -> np.ndarray:
    """Standardised ``a − b``: 0 where either is unmeasured, outliers clipped."""

    raw = np.asarray(
        [0.0 if x is None or y is None else x - y for x, y in zip(a, b, strict=True)]
    )
    return np.clip(raw / scales, -_MAX_DELTA, _MAX_DELTA)


def _fit_scales(calibration: Mapping[str, Any]) -> np.ndarray:
    floors = [
        _SCALE_FLOORS.get(key.partition(".")[2], _DEFAULT_SCALE_FLOOR)
        for key in kit_space().keys
    ]
    return np.maximum(standardisation_scales(calibration), floors)


def _median_vector(calibration: Mapping[str, Any]) -> list[float | None]:
    roles = calibration.get("roles", {})
    vector: list[float | None] = []
    for key in kit_space().keys:
        role, _, name = key.partition(".")
        vector.append(roles.get(role, {}).get(name, {}).get("p50"))
    return vector


def _top_weights(weights: Mapping[str, float], count: int = 5) -> list[dict[str, Any]]:
    ranked = sorted(weights.items(), key=lambda item: (-abs(item[1]), item[0]))
    return [{"feature": key, "weight": value} for key, value in ranked[:count] if value]


def _weights_file(genre: str) -> str:
    return f"weights-{genre}.json"


def _load_state(app_data: str | Path | None, genre: str) -> dict[str, Any] | None:
    name = _weights_file(genre)
    try:
        with open_folder(resolve_app_data(app_data), LEARNING_FOLDER) as folder:
            state = parse_json(folder.read(name))
    except FileNotFoundError:
        return None
    if (
        not isinstance(state, dict)
        or state.get("schema") != WEIGHTS_SCHEMA
        or state.get("version") != SCHEMA_VERSION
        or not is_revision(state.get("revision"))
        or not isinstance(state.get("fits"), dict)
        or "" not in state["fits"]
        or not isinstance(state.get("scales"), list)
        or len(state["scales"]) != kit_space().dim
        or not all(is_finite_number(scale) and scale > 0 for scale in state["scales"])
    ):
        raise ValueError(f"{name} is not a kit weights document")
    return state


__all__ = [
    "GenreFit",
    "LearnedPreference",
    "RatedKit",
    "compare_genres",
    "evaluate_kit",
    "feature_vector",
    "is_revision",
    "is_score",
    "latest_ratings",
    "learn_genre",
    "load_preference",
    "rate_kit",
    "scan_ratings",
    "score_progress",
]
