"""Handlers for ``reference.analyze`` and ``groove.*`` (#108, F2-H).

``reference.analyze`` measures loops and returns anonymous numbers. It writes
nothing: ``groove.save`` stores a returned profile with the learned templates in
``data/private/groove/templates.json``, the file ``ghostbreak-groove-mine``
writes. No param or result names that file.

Source paths are params only. They reach no result, stored profile, error or log
record, and a template id that repeats a source name is refused.

A pattern given inline to ``groove.apply`` or ``groove.match_kits`` may hold no
path or audio file name anywhere, keys included, and no error repeats one. A
kit's samples are never named either.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ghostbreak.audition.ratings import is_private_name
from ghostbreak.generator import STYLES
from ghostbreak.groove import (
    SUBGENRES,
    GrooveProfile,
    audio_files,
    build_profiles,
    find_profile,
    mine_loops,
    style_profiles,
    write_pool,
)
from ghostbreak.groove.match import KitAudioError, rank_kits
from ghostbreak.groove.mining import (
    DEFAULT_MIN_FIT,
    EXTENSIONS,
    MINE_KINDS,
    MinedLoop,
    SourceNameError,
    check_anonymous,
    profile_ids,
    source_names,
)
from ghostbreak.groove.templates import (
    _check_id,
    check_learned_id,
    private_pool_path,
    profile_from_dict,
    profile_to_dict,
)
from ghostbreak.kits.stored import StoredKit, StoredKitError, StoredKitNotFound, check_kit_id
from ghostbreak.model.generate import groove_document
from ghostbreak.model.pattern_doc import SCHEMA_ID, PatternDocument
from ghostbreak.patterns.store import PatternNotFound
from ghostbreak.rpc import library
from ghostbreak.rpc import params as p
from ghostbreak.rpc.errors import KIT_NOT_FOUND, STORE_ERROR, RpcError, invalid_params
from ghostbreak.rpc.groove_params import learned_profiles, parse_groove, profile_named

if TYPE_CHECKING:
    from ghostbreak.rpc.methods import Context

DEFAULT_ID = "reference"
MAX_PATHS = 64
DEFAULT_LOOPS = 64
MAX_LOOPS = 512
MAX_MATCH_KITS = 16
# These tie a pattern to its place in a family, which a grooved copy has left.
_FAMILY_META = (
    "family_id", "family_name", "variation_label", "variation_role", "bank_order_hint",
)
_PRIVATE = "the pattern holds a path or audio file name; remove it and try again"
_MAX_DETAIL = 500


# ---------------------------------------------------------------------------
# reference.analyze
# ---------------------------------------------------------------------------


def reference_analyze(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    del ctx
    p.take(params, {"paths"}, {"id", "kind", "style", "bpm", "min_fit", "limit"})
    template_id = params.get("id", DEFAULT_ID)
    check_learned_id(template_id)
    for derived in profile_ids(template_id):
        _check_id(derived)
    kind = params.get("kind", "auto")
    if kind not in MINE_KINDS:
        raise invalid_params(f"kind must be one of {list(MINE_KINDS)}")
    style = params.get("style")
    if style is not None and style not in STYLES:
        raise invalid_params(f"style must be one of {list(STYLES)}")
    bpm = p.number(params, "bpm", None, 30, 300)
    min_fit = p.number(params, "min_fit", DEFAULT_MIN_FIT, 0, 1)
    limit = p.integer(params, "limit", DEFAULT_LOOPS, 1, MAX_LOOPS)
    assert min_fit is not None and limit is not None

    try:
        supplied, sources = _source_paths(params["paths"])
        files = list(islice(audio_files(sources), limit + 1))
        if len(files) > limit:
            raise invalid_params(f"more than {limit} audio files; raise limit or choose fewer")
        names = source_names([*supplied, *sources, *files])
        check_anonymous(profile_ids(template_id), names)
        found, skipped = mine_loops(files, kind=kind, bpm=bpm, min_fit=min_fit)
        profiles = build_profiles(template_id, found, style, sources=names)
    except OSError:
        raise RpcError(STORE_ERROR, data={"detail": "a source could not be read"}) from None
    except SourceNameError as exc:
        raise invalid_params(str(exc)) from None
    return {
        "profiles": [_detail(profile, "analyzed") for profile in profiles],
        "loops": [_loop(name, loop) for name, loops in found.items() for loop in loops],
        "skipped": dict(sorted(skipped.items())),
    }


def _source_paths(raw: Any) -> tuple[list[Path], list[Path]]:
    """The given paths as given and resolved. No message repeats one."""

    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_PATHS:
        raise invalid_params(f"paths must be a list of 1 to {MAX_PATHS} files or folders")
    given, found = [], []
    for index, value in enumerate(raw):
        if not isinstance(value, str) or "\0" in value or not Path(value).is_absolute():
            raise invalid_params(f"paths[{index}] must be an absolute path")
        try:
            path = Path(value).resolve()
        except RuntimeError:  # A symlink loop, before Python 3.13.
            raise invalid_params(f"paths[{index}] does not exist") from None
        if path.is_file():
            if path.suffix.casefold() not in EXTENSIONS:
                raise invalid_params(f"paths[{index}] is not a WAV or AIFF file")
        elif not path.is_dir():
            raise invalid_params(f"paths[{index}] does not exist")
        given.append(Path(value))
        found.append(path)
    return given, found


def _loop(kind: str, mined: MinedLoop) -> dict[str, Any]:
    loop, texture = mined
    return {
        "kind": kind,
        "bpm": _r(loop.bpm),
        "bars": loop.bars,
        "hits": len(loop.events),
        "fit": _r(loop.fit),
        "dense": loop.dense,
        "swing_ticks": _r(loop.swing_ticks),
        "swing_density": _r(loop.swing_density),
        "ghost_drag": _r(loop.ghost_drag),
        "texture": {name: _r(value) for name, value in asdict(texture).items()},
    }


def _r(value: float | None) -> float | None:
    return None if value is None else round(float(value), 3)


# ---------------------------------------------------------------------------
# groove.*
# ---------------------------------------------------------------------------


def groove_list(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    del ctx
    p.take(params, set(), {"style"})
    style = params.get("style")
    if style is not None and style not in STYLES:
        raise invalid_params(f"style must be one of {list(STYLES)}")
    try:
        learned, readable = learned_profiles(), True
    except RpcError:  # The built-ins do not depend on the file.
        learned, readable = {}, False
    built_in = {**style_profiles(), **SUBGENRES}
    # A learned template under a built-in id is never used (find_profile), so not listed.
    rows = {**built_in, **{k: v for k, v in learned.items() if k not in built_in}}
    return {
        "learned_readable": readable,
        "templates": [
            _summary(profile, _source(profile, learned))
            for profile in rows.values()
            if style is None or profile.style == style
        ],
    }


def groove_get(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    del ctx
    p.take(params, {"template"}, set())
    pool = learned_profiles()  # One read, so the source matches the profile.
    profile = find_profile(params["template"], pool)
    return _detail(profile, _source(profile, pool))


def groove_save(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    del ctx
    p.take(params, {"profile"}, {"replace"})
    overwrite = p.boolean(params, "replace", False)
    try:
        profile = profile_from_dict(params["profile"])
    except TypeError:
        raise invalid_params("the profile has a missing or mistyped field") from None
    if profile.origin != "mined":
        raise invalid_params("only a mined profile can be saved")
    if profile.id in SUBGENRES or profile.id in STYLES:
        raise invalid_params("a built-in template has this id; choose another")
    pool = learned_profiles()
    replaced = profile.id in pool
    if replaced and not overwrite:
        raise invalid_params("a learned template has this id; pass replace to overwrite it")
    _write({**pool, profile.id: profile})
    return {"saved": True, "replaced": replaced, **_summary(profile, "learned")}


def groove_delete(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    del ctx
    p.take(params, {"template"}, set())
    template_id = params["template"]
    _check_id(template_id)
    pool = learned_profiles()
    if template_id not in pool:
        raise invalid_params("no learned template has this id")
    del pool[template_id]
    _write(pool)
    return {"deleted": True, "template": template_id}


def groove_apply(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    """Return a grooved copy and, with ``save``, add it to the library.

    Intensity 0 changes nothing, so nothing is copied or written whatever
    ``save`` says: ``grooved`` and ``saved`` are false and the pattern comes
    back as given. A saved copy never replaces a record already in the
    library. That record is returned instead, its metadata untouched.
    """

    p.take(params, {"groove"}, {"pattern", "pattern_id", "save"})
    save = p.boolean(params, "save", False)
    document = _document(params, ctx)
    choice = parse_groove(p.mapping(params, "groove") or {}, None)
    try:
        grooved = groove_document(
            document, choice.template, intensity=choice.intensity, seed=choice.seed
        )
    except (TypeError, ValueError) as exc:
        raise _invalid(exc) from None
    if grooved is document:
        return {"saved": False, "grooved": False, "pattern": document.to_dict()}
    meta = {key: value for key, value in document.meta.items() if key not in _FAMILY_META}
    if isinstance(meta.get("name"), str):
        meta["name"] = f"{meta['name']} ({grooved.groove.template_id})"
    grooved = replace(grooved, meta=meta)
    _check_document(grooved)
    if save:
        with library._library_errors():
            store = library._store(ctx)
            try:
                existing = store.load(grooved.id).document
            except PatternNotFound:
                store.save([grooved])
            else:
                # Metadata is not part of a pattern's id, so the stored copy may
                # hold what the new one does not. It is refused, never changed.
                _check_document(existing)
                grooved = existing
    return {"saved": save, "grooved": True, "pattern": grooved.to_dict()}


def groove_match_kits(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"template", "kit_ids"}, {"pattern", "pattern_id", "tempo"})
    kit_ids = params["kit_ids"]
    if not isinstance(kit_ids, list) or not 1 <= len(kit_ids) <= MAX_MATCH_KITS:
        raise invalid_params(f"kit_ids must be a list of 1 to {MAX_MATCH_KITS} kit ids")
    tempo = p.number(params, "tempo", None, 0, exclusive_low=True)
    profile = profile_named(params["template"])
    if profile.texture is None:
        raise invalid_params("this template has no texture; only mined templates do")
    document = _document(params, ctx)
    kits = [_kit(ctx, index, kit_id) for index, kit_id in enumerate(kit_ids)]
    try:
        ranked = rank_kits(profile.texture, document, kits, tempo=tempo)
    except KitAudioError as exc:
        raise RpcError(
            STORE_ERROR,
            data={"detail": f"kit_ids[{exc.index}]: a sample could not be read or decoded"},
        ) from None
    except OSError:
        raise RpcError(STORE_ERROR, data={"detail": "a kit could not be read"}) from None
    except (TypeError, ValueError) as exc:
        raise _invalid(exc) from None
    return {
        "template": profile.id,
        "kits": [
            {"kit_id": kit.kit_id, "name": _kit_name(kit), "distance": _r(distance)}
            for kit, distance in ranked
        ],
    }


def _kit(ctx: Context, index: int, kit_id: Any) -> StoredKit:
    """Load one kit. No message names a sample, however the kit is broken."""

    try:
        check_kit_id(kit_id)
    except StoredKitError:
        raise invalid_params(f"kit_ids[{index}] must be letters, digits, '-' and '_'") from None
    try:
        return library.find_stored_kit(library._app_data(ctx), kit_id)
    except StoredKitNotFound:
        raise RpcError(KIT_NOT_FOUND, data={"detail": f"no stored kit {kit_id}"}) from None
    except (StoredKitError, OSError):
        raise RpcError(
            STORE_ERROR, data={"detail": f"kit_ids[{index}]: the kit could not be read"}
        ) from None


def _kit_name(kit: StoredKit) -> str:
    """The kit's display name, or its id when the name is a path or file name."""

    return kit.kit_id if is_private_name(kit.name) else kit.name


def _document(params: Mapping[str, Any], ctx: Context) -> PatternDocument:
    """The pattern to work on, refused if it holds a path or audio file name."""

    if ("pattern" in params) == ("pattern_id" in params):
        raise invalid_params("give either pattern or pattern_id")
    if "pattern" in params:
        raw = params["pattern"]
        _check_private(_without_schema(raw))
        try:
            document = PatternDocument.from_dict(raw)
        except (TypeError, ValueError, KeyError, RecursionError) as exc:
            raise _invalid(exc) from None
    else:
        with library._library_errors():
            document = library._store(ctx).load(params["pattern_id"]).document
    _check_document(document)
    return document


def _without_schema(raw: Any) -> Any:
    """``raw`` without its schema identifier, the one known value with a slash."""

    if isinstance(raw, Mapping) and raw.get("schema") == SCHEMA_ID:
        return {key: value for key, value in raw.items() if key != "schema"}
    return raw


def _check_document(document: PatternDocument) -> None:
    _check_private(_without_schema(document.to_dict()))


def _check_private(value: Any) -> None:
    """Refuse any key or string, at any depth, that is a path or audio file name.

    Style, track names, provenance, groove ids and all of ``meta`` are free-form,
    so every string is checked. The message says only that one was found.
    """

    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if is_private_name(item):
                raise invalid_params(_PRIVATE)
        elif isinstance(item, Mapping):
            for key, child in item.items():
                pending.extend((str(key), child))
        elif isinstance(item, (list, tuple)):
            pending.extend(item)


def _invalid(exc: BaseException) -> RpcError:
    """An invalid-params error whose detail repeats no path or file name."""

    text = str(exc) or type(exc).__name__
    if is_private_name(text):
        return invalid_params("the pattern or groove is not valid")
    return invalid_params(text[:_MAX_DETAIL])


def _write(pool: Mapping[str, GrooveProfile]) -> None:
    try:
        write_pool(private_pool_path(), pool.values())
    except (OSError, ValueError):
        raise RpcError(
            STORE_ERROR, data={"detail": "the learned groove templates could not be written"}
        ) from None


def _source(profile: GrooveProfile, learned: Mapping[str, GrooveProfile]) -> str:
    if learned.get(profile.id) is profile:
        return "learned"
    return "subgenre" if profile.id in SUBGENRES else "style"


def _summary(profile: GrooveProfile, source: str) -> dict[str, Any]:
    return {
        "id": profile.id,
        "source": source,
        "origin": profile.origin,
        "kind": profile.kind,
        "style": profile.style,
        "bpm": profile.bpm,
        "loops": profile.loops,
        "hits": profile.hits,
        "swing": profile.template.swing,
        "has_feel": profile.template.feel is not None,
        "has_texture": profile.texture is not None,
        "shareable": profile.shareable,
    }


def _detail(profile: GrooveProfile, source: str) -> dict[str, Any]:
    return {**_summary(profile, source), "profile": profile_to_dict(profile)}
