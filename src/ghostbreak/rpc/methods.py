"""RPC method table. Each method calls one public Python function.

========================  ==============================================
RPC method                Python function
========================  ==============================================
``pattern.render``        ``ghostbreak.audition.pattern_render.render_pattern``
``generate.bank``         ``ghostbreak.model.generate.generate_pattern_bank``
``locks.registry``        ``ghostbreak.project.lockregistry.lock_registry``
``kit.layout``            ``ghostbreak.project.kitlayout.plan_layout``
``kit.chain_preview``     ``ghostbreak.audition.chain_preview.render_chain_preview``
========================  ==============================================

Handlers only convert JSON params to arguments and results back to JSON.
Audio is never returned. ``pattern.render`` and ``kit.chain_preview`` answer
with the cache path. ``kit.layout`` is plan only and ``kit.chain_preview``
writes only its cached WAV: neither touches ``.ot``, ``markers.work`` or kit
banks.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ghostbreak.audition.chain_preview import render_chain_preview
from ghostbreak.audition.pattern_render import render_pattern
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.project.kitbanks import LAYOUTS
from ghostbreak.project.kitlayout import (
    DEFAULT_LAYOUT,
    KitSpec,
    compare_layouts,
    plan_layout,
)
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


LAYOUT_COMPARE = "compare"
_ABSOLUTE_PATH = re.compile(r"^(?:[/\\]|[A-Za-z]:)")
_OPTION_NAMES = ("slot_type", "guard_frames", "max_slices")
_BUDGET_NAMES = ("flex_ram_budget_mb", "flex_ram_margin")


def _kit_layout(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    _take(
        params,
        {"kits"},
        {"layout", *_OPTION_NAMES, *_BUDGET_NAMES},
    )
    layout = params.get("layout", DEFAULT_LAYOUT)
    if not isinstance(layout, str) or layout not in (*LAYOUTS, LAYOUT_COMPARE):
        raise invalid_params(f"layout must be one of {[*LAYOUTS, LAYOUT_COMPARE]}")
    raw_kits = params["kits"]
    if not isinstance(raw_kits, list):
        raise invalid_params("kits must be a list of kit objects")
    for raw in raw_kits:
        _reject_absolute_paths(raw)
    kits = [KitSpec.from_json(raw) for raw in raw_kits]
    options = {name: params[name] for name in (*_OPTION_NAMES, *_BUDGET_NAMES) if name in params}
    for name in _BUDGET_NAMES:
        if name in options and (
            isinstance(options[name], bool) or not isinstance(options[name], (int, float))
        ):
            raise invalid_params(f"{name} must be a number")
    if layout == LAYOUT_COMPARE:
        return compare_layouts(kits, **options).to_json()
    return plan_layout(kits, layout=layout, **options).to_json()


def _reject_absolute_paths(raw: Any) -> None:
    """Hit ids and paths are names inside a sample pool, never filesystem locations."""

    if not isinstance(raw, Mapping) or not isinstance(raw.get("hits"), list):
        return
    for hit in raw["hits"]:
        if not isinstance(hit, Mapping):
            continue
        for key in ("hit_id", "path"):
            value = hit.get(key)
            if isinstance(value, str) and (
                _ABSOLUTE_PATH.match(value) or ".." in value.replace("\\", "/").split("/")
            ):
                raise invalid_params(
                    f"hit {key} must be a relative name inside the sample pool"
                )


def _kit_chain_preview(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    _take(params, set(), {"kit", "bits", "guard_frames", "zero_cross_window"})
    options = {
        name: params[name] for name in ("bits", "guard_frames", "zero_cross_window") if name in params
    }
    return render_chain_preview(params.get("kit"), cache_dir=ctx.cache_dir, **options).to_dict()


METHODS: dict[str, Method] = {
    method.name: method
    for method in (
        Method("pattern.render", render_pattern, _pattern_render),
        Method("generate.bank", generate_pattern_bank, _generate_bank),
        Method("locks.registry", lock_registry, _locks_registry),
        Method("kit.layout", plan_layout, _kit_layout),
        Method("kit.chain_preview", render_chain_preview, _kit_chain_preview),
    )
}
