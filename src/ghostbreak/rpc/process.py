"""Handlers for ``process.preview`` and ``process.commit`` (#105, F5-H).

Thin JSON adapters over
:func:`~ghostbreak.samples.recipe_preview.preview_recipe` and
:func:`~ghostbreak.samples.recipe_preview.commit_recipe`. Audio bytes never
cross the pipe; preview answers with a cache path, commit with a pool path.
Neither method writes ``.ot``, banks, markers or p-locks. ``pad_leading``
stays opt-in (see ``docs/padding-policy.md``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ghostbreak.rpc import params as p
from ghostbreak.rpc.errors import invalid_params
from ghostbreak.samples.recipe import RecipeError
from ghostbreak.samples.recipe_preview import commit_recipe, preview_recipe

if TYPE_CHECKING:
    from ghostbreak.rpc.methods import Context

_PREVIEW_OPTIONAL = {"recipe", "bit_depth"}
_COMMIT_OPTIONAL = {"recipe", "bit_depth", "container", "dither_seed"}


def process_preview(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    p.take(params, {"source"}, _PREVIEW_OPTIONAL)
    bit_depth = p.integer(params, "bit_depth", None, 16, 24)
    try:
        result = preview_recipe(
            params["source"],
            params.get("recipe"),
            cache_dir=ctx.cache_dir,
            bit_depth=24 if bit_depth is None else bit_depth,
        )
    except RecipeError as exc:
        raise invalid_params(str(exc)) from exc
    return result.to_dict()


def process_commit(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    del ctx  # commit writes to audio_pool, not the studio cache
    p.take(params, {"source", "audio_pool"}, _COMMIT_OPTIONAL)
    audio_pool = params["audio_pool"]
    if not isinstance(audio_pool, str) or not audio_pool:
        raise invalid_params("audio_pool must be a non-empty string")
    bit_depth = p.integer(params, "bit_depth", None, 16, 24)
    container = params.get("container", "wav")
    if container not in ("wav", "aiff"):
        raise invalid_params("container must be 'wav' or 'aiff'")
    dither_seed = p.integer(params, "dither_seed", None, 0)
    try:
        result = commit_recipe(
            params["source"],
            audio_pool,
            params.get("recipe"),
            bit_depth=bit_depth,
            container=container,
            dither_seed=dither_seed,
        )
    except RecipeError as exc:
        raise invalid_params(str(exc)) from exc
    return result.to_dict()
