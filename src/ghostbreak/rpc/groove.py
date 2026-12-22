"""Handlers for ``reference.analyze`` and ``groove.*`` (#108, F2-H).

``reference.analyze`` measures loops and returns anonymous numbers. It writes
nothing: ``groove.save`` stores a returned profile with the learned templates in
``data/private/groove/templates.json``, the file ``ghostbreak-groove-mine``
writes. No param or result names that file.

Source paths are params only. They reach no result, stored profile, error or log
record, and a template id that repeats a source name is refused.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ghostbreak.generator import STYLES
from ghostbreak.groove import (
    SUBGENRES,
    GrooveProfile,
    audio_files,
    build_profiles,
    mine_loops,
    style_profiles,
    write_pool,
)
from ghostbreak.groove.match import rank_kits
from ghostbreak.groove.mining import DEFAULT_MIN_FIT, EXTENSIONS, MINE_KINDS, MinedLoop
from ghostbreak.groove.templates import (
    _check_id,
    private_pool_path,
    profile_from_dict,
    profile_to_dict,
)
from ghostbreak.model.generate import groove_document
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.rpc import library
from ghostbreak.rpc import params as p
from ghostbreak.rpc.errors import STORE_ERROR, RpcError, invalid_params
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


# ---------------------------------------------------------------------------
# reference.analyze
# ---------------------------------------------------------------------------


def reference_analyze(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    del ctx
    p.take(params, {"paths"}, {"id", "kind", "style", "bpm", "min_fit", "limit"})
    template_id = params.get("id", DEFAULT_ID)
    _check_id(template_id)
    _check_id(f"{template_id}-toploop")  # The longest name build_profiles gives.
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
        sources = _source_paths(params["paths"])
        files = list(islice(audio_files(sources), limit + 1))
        if len(files) > limit:
            raise invalid_params(f"more than {limit} audio files; raise limit or choose fewer")
        _check_anonymous(template_id, [*sources, *files])
        found, skipped = mine_loops(files, kind=kind, bpm=bpm, min_fit=min_fit)
    except OSError:
        raise RpcError(STORE_ERROR, data={"detail": "a source could not be read"}) from None
    profiles = build_profiles(template_id, found, style)
    return {
        "profiles": [_detail(profile, "analyzed") for profile in profiles],
        "loops": [_loop(name, loop) for name, loops in found.items() for loop in loops],
        "skipped": dict(sorted(skipped.items())),
    }


def _source_paths(raw: Any) -> list[Path]:
    """Resolve the given paths. No message repeats one."""

    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_PATHS:
        raise invalid_params(f"paths must be a list of 1 to {MAX_PATHS} files or folders")
    found = []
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
        found.append(path)
    return found


def _check_anonymous(template_id: str, paths: Iterable[Path]) -> None:
    """Refuse an id that is a source's own file, folder or pack name."""

    def plain(text: str) -> str:
        return "".join(filter(str.isalnum, text.casefold()))

    wanted = plain(template_id)
    if any(wanted in map(plain, (*path.parts, path.stem)) for path in paths):
        raise invalid_params("id repeats the name of a source; choose one that does not")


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
    rows = {**style_profiles(), **SUBGENRES, **learned}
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
    profile = profile_named(params["template"])
    return _detail(profile, _source(profile, learned_profiles()))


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
    p.take(params, {"groove"}, {"pattern", "pattern_id", "save"})
    save = p.boolean(params, "save", False)
    document = _document(params, ctx)
    choice = parse_groove(p.mapping(params, "groove") or {}, None)
    grooved = groove_document(
        document, choice.template, intensity=choice.intensity, seed=choice.seed
    )
    if grooved is not document:
        meta = {key: value for key, value in document.meta.items() if key not in _FAMILY_META}
        if isinstance(meta.get("name"), str):
            meta["name"] = f"{meta['name']} ({grooved.groove.template_id})"
        grooved = replace(grooved, meta=meta)
    if save:
        with library._library_errors():
            library._store(ctx).save([grooved])
    return {"saved": save, "pattern": grooved.to_dict()}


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
    with library._library_errors():
        kits = [library.find_stored_kit(library._app_data(ctx), kit_id) for kit_id in kit_ids]
        ranked = rank_kits(profile.texture, document, kits, tempo=tempo)
    return {
        "template": profile.id,
        "kits": [
            {"kit_id": kit.kit_id, "name": kit.name, "distance": _r(distance)}
            for kit, distance in ranked
        ],
    }


def _document(params: Mapping[str, Any], ctx: Context) -> PatternDocument:
    if ("pattern" in params) == ("pattern_id" in params):
        raise invalid_params("give either pattern or pattern_id")
    if "pattern" in params:
        return PatternDocument.from_dict(params["pattern"])
    with library._library_errors():
        return library._store(ctx).load(params["pattern_id"]).document


def _write(pool: Mapping[str, GrooveProfile]) -> None:
    try:
        write_pool(private_pool_path(), pool.values())
    except (OSError, ValueError):
        raise RpcError(
            STORE_ERROR, data={"detail": "the learned groove templates could not be written"}
        ) from None


def _source(profile: GrooveProfile, learned: Mapping[str, GrooveProfile]) -> str:
    if profile.id in learned:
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
