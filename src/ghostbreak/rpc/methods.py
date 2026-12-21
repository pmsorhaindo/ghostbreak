"""RPC method table. Each method calls one public Python function.

========================  ==============================================
RPC method                Python function
========================  ==============================================
``pattern.render``        ``ghostbreak.audition.pattern_render.render_pattern``
``generate.bank``         ``ghostbreak.model.generate.generate_pattern_bank``
``locks.registry``        ``ghostbreak.project.lockregistry.lock_registry``
========================  ==============================================

Handlers only convert JSON params to arguments and results back to JSON.
Audio is never returned. ``pattern.render`` answers with the cache path.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ghostbreak.audition.pattern_render import render_pattern
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.project.lockregistry import lock_registry
from ghostbreak.rpc.errors import invalid_params


@dataclass(frozen=True)
class Context:
    """Server settings handlers may use. Never put these in a log record."""

    cache_dir: Path | None = None


Handler = Callable[[Mapping[str, Any], Context], Any]


@dataclass(frozen=True)
class Method:
    name: str
    target: Callable[..., Any]
    handler: Handler


def _take(params: Mapping[str, Any], required: set[str], optional: set[str]) -> None:
    missing = required - set(params)
    if missing:
        raise invalid_params(f"missing params {sorted(missing)}")
    unknown = set(params) - required - optional
    if unknown:
        raise invalid_params(f"unknown params {sorted(unknown)}")


def _pattern_render(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    _take(params, {"pattern"}, {"kit", "tempo", "scale"})
    document = PatternDocument.from_dict(params["pattern"])
    result = render_pattern(
        document,
        params.get("kit"),
        tempo=params.get("tempo"),
        scale=params.get("scale", "1X"),
        cache_dir=ctx.cache_dir,
    )
    return result.to_dict()


def _generate_bank(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    _take(params, set(), {"seed", "count", "styles", "groove"})
    groove = params.get("groove")
    if groove is None:
        groove = {}
    if not isinstance(groove, Mapping):
        raise invalid_params("groove must be an object or null")
    _take(groove, set(), {"seed", "intensity"})
    documents = generate_pattern_bank(
        params.get("seed", 0),
        params.get("count", 16),
        params.get("styles"),
        groove_seed=groove.get("seed"),
        groove_intensity=groove.get("intensity", 0.0),
    )
    return {"count": len(documents), "patterns": [doc.to_dict() for doc in documents]}


def _locks_registry(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    _take(params, set(), set())
    return lock_registry()


METHODS: dict[str, Method] = {
    method.name: method
    for method in (
        Method("pattern.render", render_pattern, _pattern_render),
        Method("generate.bank", generate_pattern_bank, _generate_bank),
        Method("locks.registry", lock_registry, _locks_registry),
    )
}
