"""Handlers for ``kits.*``: sample sources, stored kits and kit learning (#147, #148).

Thin JSON adapters over :mod:`ghostbreak.samples.sources`,
:mod:`ghostbreak.kits.store` and :mod:`ghostbreak.kits.evaluate`. Everything
is read from and written to the app-data folder, a server setting
(``--app-data``) that is never a param. Source samples are only read. Nothing
here reaches a ``.ot``, bank, marker or p-lock writer.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from functools import wraps
from typing import TYPE_CHECKING, Any

from ghostbreak.appdata import UnsafePath
from ghostbreak.kits import evaluate, store
from ghostbreak.kits.subgenres import GENRES, GenreTarget, all_targets, genre_tree, resolve_target
from ghostbreak.rpc import params as p
from ghostbreak.rpc.errors import KIT_NOT_FOUND, STORE_ERROR, RpcError, invalid_params
from ghostbreak.samples import sources

if TYPE_CHECKING:
    from ghostbreak.rpc.methods import Context

COMPARE = ("none", "genre", "all")
LIST_LIMIT_DEFAULT = 100
LIST_LIMIT_MAX = 500

_Handler = Callable[[Mapping[str, Any], "Context"], dict[str, Any]]


def _store_errors(handler: _Handler) -> _Handler:
    """Name kit and file failures without echoing a private path."""

    @wraps(handler)
    def wrapped(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
        try:
            return handler(params, ctx)
        except store.KitNotFound as exc:
            raise RpcError(KIT_NOT_FOUND, data={"detail": str(exc)}) from None
        except (store.StaleLibrary, UnsafePath) as exc:
            raise RpcError(STORE_ERROR, data={"detail": str(exc)}) from None
        except OSError:
            raise RpcError(
                STORE_ERROR, data={"detail": "the app-data folder could not be read or written"}
            ) from None

    return wrapped


def kits_genres(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    del ctx
    p.take(params, set(), set())
    return {"genres": genre_tree()}


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


@_store_errors
def sources_list(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), set())
    return _sources(sources.load_sources(ctx.app_data))


@_store_errors
def sources_set(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"roots"}, set())
    roots = params["roots"]
    if not isinstance(roots, list):
        raise invalid_params("roots must be a list")
    return _sources(
        sources.save_sources([sources.parse_source(raw) for raw in roots], ctx.app_data)
    )


@_store_errors
def sources_scan(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), {"limit"})
    limit = p.integer(params, "limit", sources.DEFAULT_SCAN_LIMIT, 1, sources.MAX_SCAN_LIMIT)
    return sources.scan_sources(ctx.app_data, limit=limit).to_dict()


def _sources(configured: list[sources.SampleSource]) -> dict[str, Any]:
    known = {source.path for source in configured}
    return {
        "roots": [source.describe() for source in configured],
        "suggested": [
            source.describe()
            for source in sources.discover_sources()
            if source.path not in known
        ],
    }


# ---------------------------------------------------------------------------
# Kits
# ---------------------------------------------------------------------------


@_store_errors
def kits_generate(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"genre"}, {"subgenre", "seed", "count", "name", "tempo"})
    target = _target(params)
    result = store.generate_kits(
        ctx.app_data,
        target.genre,
        target.subgenre,
        seed=p.integer(params, "seed", 0),
        count=p.integer(params, "count", 1, 1, store.MAX_KITS),
        name=p.text(params, "name", None),
        tempo=p.number(params, "tempo", None, 0, exclusive_low=True),
    )
    ratings = _ratings(ctx)
    return {
        "requested": result.requested,
        "count": len(result.kits),
        "kits": [
            {
                **_detail(kit, ratings),
                "existing": kit.id in result.existing,
                "repaired": kit.id in result.repaired,
            }
            for kit in result.kits
        ],
        "relaxed_gates": dict(result.relaxed_gates),
    }


@_store_errors
def kits_list(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), {"genre", "subgenre", "limit", "offset"})
    limit = p.integer(params, "limit", LIST_LIMIT_DEFAULT, 1, LIST_LIMIT_MAX)
    offset = p.integer(params, "offset", 0, 0)
    target = _target(params) if "genre" in params or "subgenre" in params else None
    kits, unreadable = store.list_kits(ctx.app_data)
    if target is not None:
        kits = [
            kit
            for kit in kits
            if kit.target.genre == target.genre
            and target.subgenre in (None, kit.target.subgenre)
        ]
    ratings = _ratings(ctx)
    return {
        "total": len(kits),
        "offset": offset,
        "limit": limit,
        "kits": [_summary(kit, ratings) for kit in kits[offset : offset + limit]],
        "unreadable": unreadable,
    }


@_store_errors
def kits_get(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"kit_id"}, set())
    kit = store.get_kit(ctx.app_data, params["kit_id"])
    damaged = kit.damaged_roles()
    return {**_detail(kit, _ratings(ctx), damaged), "damaged_roles": damaged}


@_store_errors
def kits_delete(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"kit_id"}, set())
    store.delete_kit(ctx.app_data, params["kit_id"])
    return {"deleted": True, "kit_id": params["kit_id"]}


@_store_errors
def kits_evaluate(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"kit_id"}, {"genre", "subgenre", "compare"})
    compare = params.get("compare", "genre")
    if compare not in COMPARE:
        raise invalid_params(f"compare must be one of {list(COMPARE)}")
    kit = store.get_kit(ctx.app_data, params["kit_id"])
    target = _target(params, kit)
    calibration = store.calibration_for(ctx.app_data, kit)
    fit = evaluate.evaluate_kit(kit.rows, target, calibration)
    learned = evaluate.load_preference(ctx.app_data, target)
    result: dict[str, Any] = {
        "kit_id": kit.id,
        "evaluation": fit.to_dict(),
        "preference": None
        if learned is None
        else {
            **learned.describe(),
            "probability": learned.probability(kit.rows, calibration),
        },
    }
    if compare != "none":
        targets = all_targets(target.genre if compare == "genre" else None)
        result["comparison"] = evaluate.compare_genres(kit.rows, calibration, targets)
    return result


# ---------------------------------------------------------------------------
# Ratings and learning
# ---------------------------------------------------------------------------


@_store_errors
def kits_rate(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(
        params,
        {"kit_id"},
        {"stars", "thumbs", "against", "outcome", "genre", "subgenre", "context"},
    )
    kit = store.get_kit(ctx.app_data, params["kit_id"])
    target = _target(params, kit)
    against = None
    if "against" in params:
        against = store.get_kit(ctx.app_data, params["against"]).rated()
    record = evaluate.rate_kit(
        ctx.app_data,
        kit.rated(),
        target,
        stars=p.integer(params, "stars", None, 1, 5),
        thumbs=p.text(params, "thumbs", None),
        against=against,
        outcome=p.text(params, "outcome", None),
        context=p.mapping(params, "context"),
    )
    return {
        "recorded": True,
        **{
            name: record[name]
            for name in ("kit_id", "genre", "subgenre", "stars", "thumbs", "timestamp", "context")
        },
        "against": None if against is None else against.kit_id,
        "outcome": params.get("outcome"),
    }


@_store_errors
def kits_learn(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), {"genre"})
    genres = [_target(params).genre] if "genre" in params else list(GENRES)
    records, corrupt = evaluate.scan_ratings(ctx.app_data)
    updated = []
    if any(record["genre"] in genres for record in records):
        calibration = sources.load_calibration(ctx.app_data)
        if calibration is None:
            raise invalid_params("scan the sample sources before learning")
        updated = [
            result
            for genre in genres
            if (result := evaluate.learn_genre(ctx.app_data, genre, calibration)) is not None
        ]
    progress = evaluate.score_progress(
        records,
        (
            {
                "kit_id": kit.id,
                "genre": kit.target.genre,
                "revision": kit.revision,
                "fit_score": kit.fit_score,
            }
            for kit in store.list_kits(ctx.app_data)[0]
        ),
    )
    return {
        "updated": updated,
        "ratings_total": len(records),
        "corrupt_count": corrupt,
        "progress": {genre: progress[genre] for genre in genres if genre in progress},
    }


def _target(params: Mapping[str, Any], kit: store.StoredKit | None = None) -> GenreTarget:
    """The requested target. Without a genre, the kit's own genre (and subgenre)."""

    genre = p.text(params, "genre", None)
    subgenre = None
    if params.get("subgenre") is not None:
        subgenre = p.text(params, "subgenre", None)
    if genre is not None:
        return resolve_target(genre, subgenre)
    if kit is None:
        raise invalid_params("subgenre needs a genre")
    return kit.target if "subgenre" not in params else resolve_target(kit.target.genre, subgenre)


def _ratings(ctx: Context) -> dict[str, dict[str, Any]]:
    return evaluate.latest_ratings(evaluate.scan_ratings(ctx.app_data)[0])


def _summary(kit: store.StoredKit, ratings: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kit_id": kit.id,
        "name": kit.name,
        "genre": kit.target.genre,
        "subgenre": kit.target.subgenre,
        "label": kit.target.label,
        "seed": kit.document["seed"],
        "created_at": kit.document["created_at"],
        "score": kit.fit_score,
        "revision": kit.revision,
        "roles": sorted(kit.document["samples"]),
        "rating": ratings.get(kit.id),
    }


def _detail(
    kit: store.StoredKit, ratings: Mapping[str, Any], damaged: Collection[str] = ()
) -> dict[str, Any]:
    """Everything about a kit. A damaged role gets no path: it must not be played."""

    paths = kit.sample_paths()
    return {
        **_summary(kit, ratings),
        "folder": str(kit.folder),
        "samples": {
            role: {
                **{name: value for name, value in sample.items() if name != "descriptors"},
                "relative_path": sample["path"],
                "path": None if role in damaged else str(paths[role]),
            }
            for role, sample in kit.document["samples"].items()
        },
        "manifest": kit.document["manifest"],
        "scores": kit.document["scores"],
        "evaluation": kit.document["evaluation"],
        "pad_leading": kit.document["pad_leading"],
    }
