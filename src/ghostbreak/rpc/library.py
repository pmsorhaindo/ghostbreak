"""Handlers for ``patterns.*``, ``combo.*`` and ``banks.*`` (#149, #150).

The library lives under one app-data folder, a server setting (``--app-data``)
that no param names and no result returns. Patterns, families and kits are
addressed by id. ``banks.build`` creates a new set inside the test card, which
is a server setting too (``--test-card``). Its ``card`` param can only pick a
folder within that one.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ghostbreak.appdata import resolve_app_data
from ghostbreak.audition.pattern_render import render_pattern
from ghostbreak.audition.ratings import is_private_name
from ghostbreak.contained import LinkedPathError
from ghostbreak.generator.variations import DEFAULT_VARIATIONS, generate_family, resolve_genre
from ghostbreak.kits.stored import StoredKit, StoredKitNotFound, find_stored_kit
from ghostbreak.model.generate import groove_document
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.patterns.combo_ratings import (
    TARGETS,
    RatingKey,
    RatingStats,
    append_combo_ratings,
    make_rating,
    ranked,
    rating_stats,
    scan_combo_ratings,
)
from ghostbreak.patterns.store import (
    PatternNotFound,
    PatternStore,
    StoredFamily,
    StoredPattern,
)
from ghostbreak.project.card import CardWriteError
from ghostbreak.project.custom_bank import (
    BANK_SLOTS,
    BankEntry,
    CustomBankPlan,
    plan_custom_bank,
    write_custom_bank,
)
from ghostbreak.project.kitbanks import DEFAULT_FLEX_RAM_MB
from ghostbreak.project.preflight import Report
from ghostbreak.rpc import params as p
from ghostbreak.rpc.errors import (
    KIT_NOT_FOUND,
    PATTERN_NOT_FOUND,
    STORE_ERROR,
    RpcError,
    invalid_params,
)
from ghostbreak.rpc.groove_params import parse_groove

if TYPE_CHECKING:
    from ghostbreak.rpc.methods import Context

RENDER_PARAMS = {"kit", "kit_id", "tempo", "scale", "fill_active", "fill_last_bar"}
_PLAN_PARAMS = {"kit_id", "groove", "bpm", "micro_timing", "flex_ram_budget_mb"}
_SORTS = ("newest", "name", "rating")


@contextmanager
def _library_errors() -> Iterator[None]:
    """Turn missing items and disk failures into RPC errors without a path."""

    try:
        yield
    except PatternNotFound as exc:
        raise RpcError(PATTERN_NOT_FOUND, data={"detail": str(exc)}) from None
    except StoredKitNotFound as exc:
        raise RpcError(KIT_NOT_FOUND, data={"detail": str(exc)}) from None
    except LinkedPathError as exc:
        raise RpcError(STORE_ERROR, data={"detail": str(exc)}) from None
    except OSError:
        raise RpcError(
            STORE_ERROR, data={"detail": "the library could not be read or written"}
        ) from None


def _app_data(ctx: Context) -> Path:
    return resolve_app_data(ctx.app_data)


def _store(ctx: Context) -> PatternStore:
    return PatternStore(_app_data(ctx))


# ---------------------------------------------------------------------------
# patterns.*
# ---------------------------------------------------------------------------


def render(document: PatternDocument, params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    """Render ``document`` with the :data:`RENDER_PARAMS` in ``params``."""

    kit_dir = None
    if params.get("kit_id") is not None:
        if params.get("kit") is not None:
            raise invalid_params("give either kit or kit_id, not both")
        with _library_errors():
            kit_dir = find_stored_kit(_app_data(ctx), params["kit_id"]).folder
    return render_pattern(
        document,
        params.get("kit"),
        tempo=params.get("tempo"),
        scale=params.get("scale", "1X"),
        cache_dir=ctx.cache_dir,
        kit_dir=kit_dir,
        fill_active=p.boolean(params, "fill_active", False),
        fill_last_bar=p.boolean(params, "fill_last_bar", False),
    ).to_dict()


def patterns_generate_family(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(
        params,
        {"genre"},
        {"subgenre", "seed", "count", "name", "bpm", "groove_intensity", "groove_template",
         "save"},
    )
    save = p.boolean(params, "save", True)
    groove = parse_groove(
        {
            name: params[f"groove_{name}"]
            for name in ("intensity", "template")
            if f"groove_{name}" in params
        },
        0.0,
    )
    family = generate_family(
        params["genre"],
        subgenre=params.get("subgenre"),
        seed=params.get("seed", 0),
        count=params.get("count", DEFAULT_VARIATIONS),
        name=params.get("name"),
        bpm=params.get("bpm"),
        groove_intensity=groove.intensity,
        groove_template=groove.template,
    )
    if save:
        with _library_errors():
            _store(ctx).save(family.patterns)
    return {
        "saved": save,
        "family": family.to_dict(),
        "patterns": [doc.to_dict() for doc in family.patterns],
    }


def patterns_list(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(
        params,
        set(),
        {"group", "genre", "subgenre", "family_id", "kit_id", "min_rating", "sort"},
    )
    group = params.get("group", "family")
    if group not in ("family", "flat"):
        raise invalid_params("group must be 'family' or 'flat'")
    sort = params.get("sort", "newest")
    if sort not in _SORTS:
        raise invalid_params(f"sort must be one of {list(_SORTS)}")
    genre, subgenre = None, None
    if "genre" in params:
        genre, subgenre = resolve_genre(params["genre"], params.get("subgenre"))
    elif "subgenre" in params:
        raise invalid_params("subgenre needs genre")
    family_id = p.text(params, "family_id", None)
    kit_id = p.text(params, "kit_id", None)
    min_rating = p.number(params, "min_rating", None, 1, 5)

    with _library_errors():
        listing = _store(ctx).list()
        stats = rating_stats(scan_combo_ratings(_app_data(ctx)).records)

    def score(pattern: StoredPattern) -> RatingStats | None:
        # With a kit chosen, "rating" means how the pattern works on that kit.
        if kit_id is not None:
            return stats.get(("combo", pattern.pattern_id, kit_id))
        return stats.get(("pattern", pattern.pattern_id, None))

    def wanted(pattern: StoredPattern) -> bool:
        details = pattern.summary()
        rated = score(pattern)
        return (
            (genre is None or details["genre"] == genre)
            and (subgenre is None or details["subgenre"] == subgenre)
            and (family_id is None or pattern.family_id == family_id)
            and (min_rating is None or (rated is not None and rated.mean >= min_rating))
        )

    def item(pattern: StoredPattern) -> dict[str, Any]:
        return {
            **pattern.summary(),
            "rating": _stats(stats, ("pattern", pattern.pattern_id, None)),
            "combo_rating": None
            if kit_id is None
            else _stats(stats, ("combo", pattern.pattern_id, kit_id)),
        }

    def ordered(rows: list[Any], name: Any, rating: Any) -> list[Any]:
        if sort == "name":
            return sorted(rows, key=name)
        if sort == "rating":
            return sorted(rows, key=lambda row: (rating(row) is None, -(rating(row) or 0)))
        return rows

    def mean(pattern: StoredPattern) -> float | None:
        rated = score(pattern)
        return None if rated is None else rated.mean

    def family_mean(family: StoredFamily) -> float | None:
        means = [value for value in map(mean, family.patterns) if value is not None]
        return sum(means) / len(means) if means else None

    chosen = tuple(pattern for pattern in listing.patterns if wanted(pattern))
    result: dict[str, Any] = {
        "group": group,
        "total": len(chosen),
        "unreadable": list(listing.unreadable),
    }
    if group == "flat":
        rows = ordered(list(chosen), lambda row: row.name.casefold(), mean)
        result["patterns"] = [item(row) for row in rows]
        return result
    families = ordered(
        list(type(listing)(chosen).families()),
        lambda row: row.summary()["name"].casefold(),
        family_mean,
    )
    loose = ordered(
        [row for row in chosen if row.family_id is None], lambda row: row.name.casefold(), mean
    )
    result["families"] = [
        {
            **family.summary(),
            "mean_rating": family_mean(family),
            "patterns": [item(row) for row in family.patterns],
        }
        for family in families
    ]
    result["ungrouped"] = [item(row) for row in loose]
    return result


def patterns_get(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"pattern_id"}, set())
    with _library_errors():
        stored = _store(ctx).load(params["pattern_id"])
        stats = rating_stats(scan_combo_ratings(_app_data(ctx)).records)
    return {
        **stored.summary(),
        "pattern": stored.document.to_dict(),
        "rating": _stats(stats, ("pattern", stored.pattern_id, None)),
    }


def patterns_delete(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), {"pattern_id", "family_id"})
    if len(params) != 1:
        raise invalid_params("give either pattern_id or family_id")
    with _library_errors():
        if "family_id" in params:
            deleted = _store(ctx).delete_family(p.text(params, "family_id", None) or "")
        else:
            _store(ctx).delete(params["pattern_id"])
            deleted = (params["pattern_id"],)
    return {"deleted": list(deleted), "count": len(deleted)}


def patterns_audition(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"pattern_id"}, RENDER_PARAMS)
    with _library_errors():
        stored = _store(ctx).load(params["pattern_id"])
    return {"name": stored.name, **render(stored.document, params, ctx)}


# ---------------------------------------------------------------------------
# combo.*
# ---------------------------------------------------------------------------


def combo_rate(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    names = {target: f"{target}_rating" for target in TARGETS}
    p.take(params, set(), {"pattern_id", "kit_id", "notes", *names.values()})
    given = [target for target, name in names.items() if params.get(name) is not None]
    if not given:
        raise invalid_params(f"give at least one of {list(names.values())}")
    pattern_id, kit_id = params.get("pattern_id"), params.get("kit_id")
    if pattern_id is None and ("pattern" in given or "combo" in given):
        raise invalid_params("pattern_rating and combo_rating need pattern_id")
    if kit_id is None and ("kit" in given or "combo" in given):
        raise invalid_params("kit_rating and combo_rating need kit_id")
    with _library_errors():
        # Refuse ids that name nothing, so a typo cannot create a rating.
        if pattern_id is not None:
            _store(ctx).load(pattern_id)
        if kit_id is not None:
            find_stored_kit(_app_data(ctx), kit_id)
        records = [
            make_rating(
                target,
                params[names[target]],
                pattern_id=None if target == "kit" else pattern_id,
                kit_id=None if target == "pattern" else kit_id,
                notes=params.get("notes"),
            )
            for target in given
        ]
        append_combo_ratings(records, _app_data(ctx))
        stats = rating_stats(scan_combo_ratings(_app_data(ctx)).records)
    return {"recorded": len(records), **_current(stats, pattern_id, kit_id)}


def combo_ratings(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, set(), {"pattern_id", "kit_id"})
    pattern_id = p.text(params, "pattern_id", None)
    kit_id = p.text(params, "kit_id", None)
    with _library_errors():
        scan = scan_combo_ratings(_app_data(ctx))
    stats = rating_stats(scan.records)
    # Naming a pattern or kit narrows every list to the targets that involve it.
    stats_shown = {
        key: value
        for key, value in stats.items()
        if (pattern_id is None or key[1] in (None, pattern_id))
        and (kit_id is None or key[2] in (None, kit_id))
        and not (key[0] == "kit" and pattern_id is not None and kit_id is None)
        and not (key[0] == "pattern" and kit_id is not None and pattern_id is None)
    }
    return {
        "total": sum(value.count for value in stats_shown.values()),
        "corrupt_count": len(scan.errors),
        "patterns": ranked(stats_shown, "pattern"),
        "kits": ranked(stats_shown, "kit"),
        "combos": ranked(stats_shown, "combo"),
    }


def _stats(stats: Mapping[RatingKey, RatingStats], key: RatingKey) -> dict[str, Any] | None:
    found = stats.get(key)
    return None if found is None else found.to_dict()


def _current(
    stats: Mapping[RatingKey, RatingStats], pattern_id: str | None, kit_id: str | None
) -> dict[str, Any]:
    return {
        "pattern_id": pattern_id,
        "kit_id": kit_id,
        "pattern": _stats(stats, ("pattern", pattern_id, None)),
        "kit": _stats(stats, ("kit", None, kit_id)),
        "combo": _stats(stats, ("combo", pattern_id, kit_id)),
    }


# ---------------------------------------------------------------------------
# banks.*
# ---------------------------------------------------------------------------


def banks_preview_plan(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"slots"}, _PLAN_PARAMS)
    return _plan(params, ctx).to_dict()


def banks_build(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"slots", "set_name", "project_name"}, _PLAN_PARAMS | {"card", "os_version"})
    card = _card(params, ctx)
    options = {}
    if "os_version" in params:
        options["os_version"] = p.text(params, "os_version", None)
    plan = _plan(params, ctx)
    try:
        result = write_custom_bank(
            plan, card, params["set_name"], params["project_name"], **options
        )
    except CardWriteError as exc:
        raise invalid_params(str(exc)) from None
    except OSError:
        raise RpcError(STORE_ERROR, data={"detail": "the set could not be written"}) from None
    return {
        "built": True,
        "set_dir": str(result.written.set_dir),
        "project_dir": str(result.written.project_dir),
        "samples": len(result.written.samples),
        "bank_checksum": result.written.bank_checksums[0],
        "preflight": _preflight(result.report),
        "plan": plan.to_dict(),
    }


def _card(params: Mapping[str, Any], ctx: Context) -> Path:
    """The resolved destination, which must be within the server's test card.

    Folders beside the test card hold real backups (README), so a path or link
    that leads there is refused before anything is listed or written.
    """

    root = ctx.test_card
    if root is None:
        raise invalid_params("banks.build needs the server's --test-card setting")
    card = Path(p.text(params, "card", None) or root).resolve()
    if not card.is_relative_to(root):
        raise invalid_params("card must be within the server's test card folder")
    if card.is_relative_to(_app_data(ctx)):
        raise invalid_params("card must be outside the library folder")
    if not card.is_dir():
        raise invalid_params("the card folder does not exist")
    return card


def _preflight(report: Report) -> dict[str, Any]:
    """The checks a build can run. Comparing the parent folder stays manual."""

    return {
        "passed": report.passed,
        "listing": "failed" if report.listing else "passed",
        "project": "failed" if report.project else "passed",
        "parent": "pending",
        "files": len(report.hashes),
    }


def _plan(params: Mapping[str, Any], ctx: Context) -> CustomBankPlan:
    raw = params["slots"]
    if not isinstance(raw, list) or not raw:
        raise invalid_params("slots must be a non-empty list")
    too_many = f"a bank holds at most {BANK_SLOTS} patterns"
    if len(raw) > BANK_SLOTS:
        raise invalid_params(too_many)
    store = _store(ctx)
    kits: dict[Any, StoredKit] = {}
    entries: list[BankEntry] = []
    # Checked once, even when every slot gives its own.
    bank_groove = p.mapping(params, "groove")
    bank_choice = None if bank_groove is None else parse_groove(bank_groove, None)
    with _library_errors():
        for index, slot in enumerate(raw):
            if not isinstance(slot, Mapping):
                raise invalid_params("each slot must be an object")
            p.take(slot, set(), {"pattern_id", "family_id", "kit_id", "groove"})
            if ("pattern_id" in slot) == ("family_id" in slot):
                raise invalid_params("each slot needs either pattern_id or family_id")
            kit_id = slot.get("kit_id", params.get("kit_id"))
            if not isinstance(kit_id, str):
                raise invalid_params("each slot needs a kit_id, or give one for the bank")
            if kit_id not in kits:
                kits[kit_id] = find_stored_kit(_app_data(ctx), kit_id)
            if "family_id" in slot:
                patterns = store.family(p.text(slot, "family_id", None) or "").patterns
            else:
                patterns = (store.load(slot["pattern_id"]),)
            # Each selection still to come adds at least one more pattern.
            if len(entries) + len(patterns) + len(raw) - index - 1 > BANK_SLOTS:
                raise invalid_params(too_many)
            choice = bank_choice
            if "groove" in slot:
                groove = p.mapping(slot, "groove")
                choice = None if groove is None else parse_groove(groove, None)
            for item in patterns:
                document = item.document
                if choice is not None:
                    try:
                        document = groove_document(
                            document, choice.template, intensity=choice.intensity,
                            seed=choice.seed,
                        )
                    except (TypeError, ValueError) as exc:
                        detail = "the pattern cannot be grooved" if is_private_name(str(exc)) else exc
                        raise invalid_params(f"slots[{index}]: {detail}") from None
                entries.append(BankEntry(document, kits[kit_id], item.pattern_id))
    return plan_custom_bank(
        entries,
        bpm=params.get("bpm"),
        micro_timing=p.boolean(params, "micro_timing", False),
        flex_ram_budget_mb=params.get("flex_ram_budget_mb", DEFAULT_FLEX_RAM_MB),
    )
