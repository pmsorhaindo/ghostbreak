"""Handlers for ``rating.*``, ``prefs.*`` and ``generate.candidates`` (#104 F1-H).

These wrap the pattern rating and learning loop that the CLIs already drive:

* ``rating.pair`` / ``rating.vote`` run one blind, level-matched A/B trial
  (:func:`~ghostbreak.audition.pattern_session.render_matched_pair`) and append
  the vote to the pattern ratings store through
  :class:`~ghostbreak.patterns.ratings.AuditionPair`.
* ``rating.list`` / ``rating.summary`` read that store.
* ``prefs.fit`` / ``prefs.get`` / ``prefs.reload`` fit and read
  :class:`~ghostbreak.patterns.ratings.PatternPreferences`.
* ``generate.candidates`` makes seeded candidate documents and ranks them with
  the current preferences when there are any.

The ratings log and the weights file are server settings (``--ratings`` and
``--weights``), never params, and are never returned. Nothing here touches a
binary ``.ot``, bank, marker or p-lock writer.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter, OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ghostbreak.audition.pattern_render import PatternRender, render_pattern
from ghostbreak.audition.pattern_session import (
    MAX_PAIRS,
    PatternPair,
    generate_candidate_pairs,
    render_matched_pair,
)
from ghostbreak.audition.ratings import VOTES, is_path_like
from ghostbreak.audition.render import SCALES
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.patterns.features import PATTERN_FEATURE_SPACE, SPACE_NAME
from ghostbreak.patterns.learn import (
    PATTERN_WEIGHTS_FILE,
    load_pattern_fit,
    save_pattern_weights,
    top_weights,
)
from ghostbreak.patterns.ratings import (
    PATTERN_RATINGS_FILE,
    TAGS,
    AuditionPair,
    PatternPreferences,
    PatternRatingError,
    RatingScan,
    append_pattern_rating,
    fit_pattern_preferences,
    scan_pattern_ratings,
)
from ghostbreak.rpc import params as p
from ghostbreak.rpc.errors import (
    RATINGS_LOG_CORRUPT,
    STORE_ERROR,
    TRIAL_ALREADY_RATED,
    TRIAL_NOT_FOUND,
    RpcError,
    invalid_params,
)
from ghostbreak.rpc.groove_params import parse_groove

if TYPE_CHECKING:
    from ghostbreak.rpc.methods import Context

MAX_TRIALS = 256
MAX_SESSION_ID = 64
DEFAULT_SESSION_ID = "rpc"
DEFAULT_PAIRS = 4
DEFAULT_STYLE = "jungle"
DEFAULT_GROOVE_INTENSITY = 0.5
LIST_LIMIT_DEFAULT = 50
LIST_LIMIT_MAX = 500
TOP_DEFAULT = 5
TOP_MAX = 64
CORRUPT_LINES_SHOWN = 20
CANDIDATES_DEFAULT = 8
MAX_BLIND_SEED = 2**63 - 1

_SEED_ONLY = ("pairs", "index", "style", "groove_intensity", "active")


@dataclass
class Trial:
    """One presented blind pair waiting for its vote."""

    trial_id: str
    pattern_a: PatternDocument
    pattern_b: PatternDocument
    play_order: tuple[str, str]
    session_id: str
    voted: bool = False


@dataclass
class LearningState:
    """Server-side memory for open trials and the current preferences."""

    trials: OrderedDict[str, Trial] = field(default_factory=OrderedDict)
    preferences: PatternPreferences | None = None
    source: str | None = None

    def add_trial(self, trial: Trial) -> None:
        self.trials.pop(trial.trial_id, None)
        self.trials[trial.trial_id] = trial
        while len(self.trials) > MAX_TRIALS:
            self.trials.popitem(last=False)


# ---------------------------------------------------------------------------
# rating.pair / rating.vote
# ---------------------------------------------------------------------------


def rating_pair(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(
        params,
        set(),
        {
            "seed",
            "pattern_a",
            "pattern_b",
            *_SEED_ONLY,
            "tempo",
            "scale",
            "kit",
            "blind_seed",
            "session_id",
        },
    )
    session_id = _session_id(params)
    scale = _scale(params)
    tempo = p.number(params, "tempo", None, 0, exclusive_low=True)
    blind_seed = p.integer(params, "blind_seed", None, 0, MAX_BLIND_SEED)
    kit = p.mapping(params, "kit")

    if "seed" in params:
        if "pattern_a" in params or "pattern_b" in params:
            raise invalid_params("give either seed or pattern_a and pattern_b, not both")
        seed = p.integer(params, "seed", None)
        pairs = p.integer(params, "pairs", DEFAULT_PAIRS, 1, MAX_PAIRS)
        index = p.integer(params, "index", 0, 0, MAX_PAIRS - 1)
        if index >= pairs:
            raise invalid_params("index must be below pairs")
        style = p.text(params, "style", DEFAULT_STYLE)
        intensity = p.number(params, "groove_intensity", DEFAULT_GROOVE_INTENSITY, 0, 1)
        active = p.boolean(params, "active", False)
        model = _current_preferences(ctx)[0] if active else None
        pair = generate_candidate_pairs(
            seed,
            pairs,
            style=style,
            groove_intensity=intensity,
            bpm=tempo,
            scale=scale,
            active=active,
            model=model,
        )[index]
        pattern_a, pattern_b = pair.pattern_a, pair.pattern_b
        played_tempo = pair.tempo
        source: dict[str, Any] = {
            "mode": "seed",
            "seed": seed,
            "pairs": pairs,
            "index": index,
            "style": style,
            "groove_intensity": intensity,
        }
        if active:
            source["active"] = True
    else:
        if missing := {"pattern_a", "pattern_b"} - set(params):
            raise invalid_params(f"missing params {sorted(missing)} (or give seed)")
        if used := [name for name in _SEED_ONLY if name in params]:
            raise invalid_params(f"{used} only apply with seed")
        pattern_a = PatternDocument.from_dict(params["pattern_a"])
        pattern_b = PatternDocument.from_dict(params["pattern_b"])
        PatternPair(pattern_a, pattern_b, 1.0, scale)
        played_tempo = float(pattern_a.bpm_hint) if tempo is None else tempo
        source = {"mode": "patterns"}

    # Build a probe record now so a pair that could never be stored fails here,
    # not after the listener has voted.
    AuditionPair(pattern_a, pattern_b, session_id=session_id)

    if blind_seed is None:
        blind_seed = random.SystemRandom().getrandbits(32)
    swap = bool(random.Random(blind_seed).getrandbits(1))
    first, second = (pattern_b, pattern_a) if swap else (pattern_a, pattern_b)

    matched = render_matched_pair(
        first, second, kit, tempo=played_tempo, scale=scale, cache_dir=ctx.cache_dir
    )
    digest = hashlib.sha256(f"{first.id}:{second.id}:{session_id}".encode()).hexdigest()
    trial = Trial(digest[:32], pattern_a, pattern_b, (first.id, second.id), session_id)
    ctx.learning.add_trial(trial)
    return {
        "trial_id": trial.trial_id,
        "session_id": session_id,
        "blind": True,
        "source": source,
        "tempo": played_tempo,
        "scale": scale,
        "first": _side(matched.a, "1"),
        "second": _side(matched.b, "2"),
        "lufs": {
            "first": matched.lufs_a,
            "second": matched.lufs_b,
            "target": matched.lufs_target,
        },
        "votes": sorted(VOTES),
        "tags": sorted(TAGS),
    }


def rating_vote(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"trial_id", "vote"}, {"tags", "notes"})
    trial_id = params["trial_id"]
    if not isinstance(trial_id, str):
        raise invalid_params("trial_id must be a string")
    vote = params["vote"]
    if not isinstance(vote, str) or vote not in VOTES:
        raise invalid_params(f"vote must be one of {sorted(VOTES)}")
    tags = params.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise invalid_params("tags must be a list of strings")
    notes = params.get("notes")
    if notes is not None and not isinstance(notes, str):
        raise invalid_params("notes must be a string or null")

    trial = ctx.learning.trials.get(trial_id)
    if trial is None:
        raise RpcError(
            TRIAL_NOT_FOUND,
            data={"detail": "unknown or expired trial_id; call rating.pair again"},
        )
    if trial.voted:
        raise RpcError(
            TRIAL_ALREADY_RATED,
            data={"detail": "this trial already has a vote; call rating.pair for a new one"},
        )
    rated = AuditionPair(
        trial.pattern_a,
        trial.pattern_b,
        vote=vote,
        play_order=trial.play_order,
        session_id=trial.session_id,
        tags=tuple(tags),
        notes=notes,
    )
    try:
        append_pattern_rating(rated, path=_ratings_path(ctx))
    except (PatternRatingError, OSError):
        raise _store_error("the ratings log could not be written") from None
    trial.voted = True

    record = rated.to_record()
    first_id, second_id = trial.play_order
    winner = {"1": first_id, "2": second_id}.get(vote)
    return {
        "recorded": True,
        "trial_id": trial.trial_id,
        "session_id": trial.session_id,
        "timestamp": record["timestamp"],
        "vote": vote,
        "tags": record["tags"],
        "notes": record["notes"],
        "revealed": {"1": first_id, "2": second_id},
        "pattern_a_id": trial.pattern_a.id,
        "pattern_b_id": trial.pattern_b.id,
        "winner_id": winner,
    }


# ---------------------------------------------------------------------------
# rating.list / rating.summary
# ---------------------------------------------------------------------------


def rating_list(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), {"limit", "offset", "newest_first", "include_patterns"})
    limit = p.integer(params, "limit", LIST_LIMIT_DEFAULT, 1, LIST_LIMIT_MAX)
    offset = p.integer(params, "offset", 0, 0)
    newest_first = p.boolean(params, "newest_first", True)
    include = p.boolean(params, "include_patterns", False)
    scan = _scan(ctx)

    indexed = list(enumerate(scan.records))
    if newest_first:
        indexed.reverse()
    page = indexed[offset : offset + limit]
    records = []
    for index, record in page:
        item = {
            "index": index,
            "session_id": record["session_id"],
            "timestamp": record["timestamp"],
            "pattern_a_id": record["pattern_a_id"],
            "pattern_b_id": record["pattern_b_id"],
            "play_order": list(record["play_order"]),
            "vote": record["vote"],
            "tags": list(record["tags"]),
            "notes": record["notes"],
        }
        if include:
            item["pattern_a"] = record["pattern_a"]
            item["pattern_b"] = record["pattern_b"]
        records.append(item)
    return {
        "total": len(scan.records),
        "offset": offset,
        "limit": limit,
        "returned": len(records),
        "newest_first": newest_first,
        "corrupt_count": len(scan.errors),
        "records": records,
    }


def rating_summary(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), set())
    scan = _scan(ctx)
    records = scan.records
    votes = Counter(record["vote"] for record in records)
    tags = Counter(tag for record in records for tag in record["tags"])
    patterns = {
        record[key] for record in records for key in ("pattern_a_id", "pattern_b_id")
    }
    stamps = sorted((datetime.fromisoformat(r["timestamp"]), r["timestamp"]) for r in records)
    return {
        "total": len(records),
        "votes": {vote: votes.get(vote, 0) for vote in sorted(VOTES)},
        "fitted": len(records) - votes.get("x", 0),
        "ties": votes.get("t", 0),
        "skipped": votes.get("x", 0),
        "tags": {tag: tags.get(tag, 0) for tag in sorted(TAGS)},
        "patterns": len(patterns),
        "sessions": len({record["session_id"] for record in records}),
        "first_timestamp": stamps[0][1] if stamps else None,
        "last_timestamp": stamps[-1][1] if stamps else None,
        "corrupt_count": len(scan.errors),
        "corrupt_lines": [error.line_no for error in scan.errors[:CORRUPT_LINES_SHOWN]],
    }


# ---------------------------------------------------------------------------
# prefs.*
# ---------------------------------------------------------------------------


def prefs_fit(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), {"top", "skip_corrupt", "save", "prior"})
    top = p.integer(params, "top", TOP_DEFAULT, 1, TOP_MAX)
    skip_corrupt = p.boolean(params, "skip_corrupt", False)
    save = p.boolean(params, "save", True)
    prior = _prior(params.get("prior"))
    scan = _scan(ctx)
    if scan.errors and not skip_corrupt:
        first = scan.errors[0]
        extra = f" (+{len(scan.errors) - 1} more)" if len(scan.errors) > 1 else ""
        raise RpcError(
            RATINGS_LOG_CORRUPT,
            data={
                "detail": f"{first}{extra}; fix the log or pass skip_corrupt",
                "corrupt_count": len(scan.errors),
                "corrupt_lines": [e.line_no for e in scan.errors[:CORRUPT_LINES_SHOWN]],
            },
        )

    model = fit_pattern_preferences(list(scan.records), prior)
    warnings = list(model.warnings)
    saved = False
    if model.sample_count == 0:
        warnings.insert(0, "no usable ratings; the weights are the prior and were not saved")
    elif save:
        try:
            save_pattern_weights(model, ctx.weights_path)
        except (ValueError, OSError):
            raise _store_error("the weights file could not be written") from None
        saved = True
    ctx.learning.preferences = model
    ctx.learning.source = "fit"

    ties = sum(1 for record in scan.records if record["vote"] == "t")
    result = _preferences_payload(model, "fit", top)
    result["warnings"] = warnings
    result["saved"] = saved
    result["counts"] = {
        "read": len(scan.records),
        "fitted": model.sample_count,
        "ties": ties,
        "skipped": model.rejected_count,
        "corrupt": len(scan.errors),
    }
    return result


def prefs_get(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), {"top"})
    top = p.integer(params, "top", TOP_DEFAULT, 1, TOP_MAX)
    model, source = _current_preferences(ctx)
    return _preferences_payload(model, source, top)


def prefs_reload(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), {"top"})
    top = p.integer(params, "top", TOP_DEFAULT, 1, TOP_MAX)
    model = _load_weights(ctx)
    ctx.learning.preferences = model
    ctx.learning.source = None if model is None else "disk"
    return _preferences_payload(model, "disk", top)


# ---------------------------------------------------------------------------
# generate.candidates
# ---------------------------------------------------------------------------


def generate_candidates(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), {"seed", "count", "styles", "groove", "rank", "preview"})
    seed = p.integer(params, "seed", 0)
    count = p.integer(params, "count", CANDIDATES_DEFAULT)
    rank = p.boolean(params, "rank", True)
    groove = p.mapping(params, "groove") or {}
    choice = parse_groove(groove, DEFAULT_GROOVE_INTENSITY)
    preview = p.mapping(params, "preview")
    if preview is not None:
        p.take(preview, set(), {"kit", "tempo", "scale"})
    documents = generate_pattern_bank(
        seed,
        count,
        params.get("styles"),
        groove_seed=choice.seed,
        groove_intensity=choice.intensity,
        groove_template=choice.template,
    )

    warnings: list[str] = []
    model, source = None, None
    if rank:
        try:
            model, source = _current_preferences(ctx)
        except RpcError:
            warnings.append("the weights file could not be read; candidates are unranked")
    ranked = model is not None and any(model.weights.values())

    order = list(range(len(documents)))
    scores: list[float | None] = [None] * len(documents)
    ranks: list[int | None] = [None] * len(documents)
    if ranked:
        assert model is not None
        scores = [model.utility(doc) for doc in documents]
        order.sort(key=lambda i: (-scores[i], i))
        for position, i in enumerate(order, 1):
            ranks[i] = position

    candidates = []
    for i in order:
        doc = documents[i]
        candidate: dict[str, Any] = {
            "index": i,
            "rank": ranks[i],
            "score": scores[i],
            "pattern_id": doc.id,
            "pattern": doc.to_dict(),
            "preview": None,
        }
        if preview is not None:
            candidate["preview"] = render_pattern(
                doc,
                preview.get("kit"),
                tempo=preview.get("tempo"),
                scale=preview.get("scale", "1X"),
                cache_dir=ctx.cache_dir,
            ).to_dict()
        candidates.append(candidate)
    return {
        "seed": seed,
        "count": len(candidates),
        "ranked": ranked,
        "preferences": {
            "available": ranked,
            "source": source if ranked else None,
            "sample_count": model.sample_count if ranked and model else None,
        },
        "warnings": warnings,
        "candidates": candidates,
    }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _ratings_path(ctx: Context) -> Path:
    return PATTERN_RATINGS_FILE if ctx.ratings_path is None else ctx.ratings_path


def _weights_path(ctx: Context) -> Path:
    return PATTERN_WEIGHTS_FILE if ctx.weights_path is None else ctx.weights_path


def _store_error(detail: str) -> RpcError:
    return RpcError(STORE_ERROR, data={"detail": detail})


def _scan(ctx: Context) -> RatingScan:
    try:
        return scan_pattern_ratings(_ratings_path(ctx))
    except (PatternRatingError, OSError):
        raise _store_error("the ratings log could not be read") from None


def _load_weights(ctx: Context) -> PatternPreferences | None:
    try:
        return load_pattern_fit(_weights_path(ctx))
    except (ValueError, OSError):
        raise _store_error("the weights file could not be read") from None


def _current_preferences(ctx: Context) -> tuple[PatternPreferences | None, str | None]:
    state = ctx.learning
    if state.preferences is not None:
        return state.preferences, state.source
    model = _load_weights(ctx)
    if model is not None:
        state.preferences, state.source = model, "disk"
    return model, state.source


def _preferences_payload(
    model: PatternPreferences | None, source: str | None, top: int
) -> dict[str, Any]:
    if model is None:
        return {"available": False, "source": None, "space": SPACE_NAME}
    positive, negative = top_weights(model.weights, top)
    document = model.to_json()
    return {
        "available": True,
        "source": source,
        "space": SPACE_NAME,
        "weights": document["weights"],
        "top_positive": [{"feature": k, "weight": v} for k, v in positive],
        "top_negative": [{"feature": k, "weight": v} for k, v in negative],
        "sample_count": document["sample_count"],
        "rejected_count": document["rejected_count"],
        "held_out_accuracy": document["held_out_accuracy"],
        "consistency": document["consistency"],
        "lambda": document["lambda"],
        "log_version": document["log_version"],
        "calibration_version": document["calibration_version"],
        "prior_version": document["prior_version"],
        "feature_schema_version": document["feature_schema_version"],
        "warnings": list(model.warnings),
    }


def _prior(value: Any) -> dict[str, float] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise invalid_params("prior must be an object of feature weights or null")
    prior: dict[str, float] = {}
    for key, weight in value.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise invalid_params("prior weights must be numbers")
        prior[str(key)] = float(weight)
    unknown = sorted(set(prior) - set(PATTERN_FEATURE_SPACE.keys))
    if unknown:
        raise invalid_params(f"prior has unknown features {unknown[:5]}")
    return prior


def _session_id(params: Mapping[str, Any]) -> str:
    value = p.text(params, "session_id", DEFAULT_SESSION_ID)
    assert value is not None
    if len(value) > MAX_SESSION_ID or is_path_like(value):
        raise invalid_params(
            f"session_id must be a plain token of at most {MAX_SESSION_ID} characters"
        )
    return value


def _scale(params: Mapping[str, Any]) -> str:
    scale = params.get("scale", "1X")
    if not isinstance(scale, str) or scale not in SCALES:
        raise invalid_params(f"scale must be one of {list(SCALES)}")
    return scale


def _side(render: PatternRender, label: str) -> dict[str, Any]:
    return {
        "label": label,
        "path": str(render.path),
        "sha256": render.sha256,
        "frames": render.frames,
        "sample_rate": render.sample_rate,
        "channels": render.channels,
        "bit_depth": render.bit_depth,
        "duration_s": render.duration_s,
        "rms": render.rms,
        "peak": render.peak,
        "render_version": render.render_version,
    }


__all__ = [
    "LearningState",
    "Trial",
    "generate_candidates",
    "prefs_fit",
    "prefs_get",
    "prefs_reload",
    "rating_list",
    "rating_pair",
    "rating_summary",
    "rating_vote",
]
