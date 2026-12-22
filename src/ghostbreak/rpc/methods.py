"""RPC method table. Each method calls one public Python function.

========================  ==============================================
RPC method                Python function
========================  ==============================================
``pattern.render``        ``ghostbreak.audition.pattern_render.render_pattern``
``generate.bank``         ``ghostbreak.model.generate.generate_pattern_bank``
``locks.registry``        ``ghostbreak.project.lockregistry.lock_registry``
``export.project``        ``ghostbreak.project.export.export_project``
``preflight.run``         ``ghostbreak.project.preflight.check_set``
``kit.layout``            ``ghostbreak.project.kitlayout.plan_layout``
``kit.chain_preview``     ``ghostbreak.audition.chain_preview.render_chain_preview``
``rating.pair``           ``ghostbreak.audition.pattern_session.render_matched_pair``
``rating.vote``           ``ghostbreak.patterns.ratings.append_pattern_rating``
``rating.list``           ``ghostbreak.patterns.ratings.scan_pattern_ratings``
``rating.summary``        ``ghostbreak.patterns.ratings.scan_pattern_ratings``
``prefs.fit``             ``ghostbreak.patterns.ratings.fit_pattern_preferences``
``prefs.get``             ``ghostbreak.patterns.learn.load_pattern_fit``
``prefs.reload``          ``ghostbreak.patterns.learn.load_pattern_fit``
``generate.candidates``   ``ghostbreak.model.generate.generate_pattern_bank``
``process.preview``       ``ghostbreak.samples.recipe_preview.preview_recipe``
``process.commit``        ``ghostbreak.samples.recipe_preview.commit_recipe``
``kits.genres``           ``ghostbreak.kits.subgenres.genre_tree``
``kits.sources.list``     ``ghostbreak.samples.sources.load_sources``
``kits.sources.set``      ``ghostbreak.samples.sources.save_sources``
``kits.sources.scan``     ``ghostbreak.samples.sources.scan_sources``
``kits.generate``         ``ghostbreak.kits.store.generate_kits``
``kits.list``             ``ghostbreak.kits.store.list_kits``
``kits.get``              ``ghostbreak.kits.store.get_kit``
``kits.delete``           ``ghostbreak.kits.store.delete_kit``
``kits.evaluate``         ``ghostbreak.kits.evaluate.evaluate_kit``
``kits.rate``             ``ghostbreak.kits.evaluate.rate_kit``
``kits.learn``            ``ghostbreak.kits.evaluate.learn_genre``
``patterns.*``            ``ghostbreak.patterns.store.PatternStore`` and
                          ``ghostbreak.generator.variations.generate_family``
``combo.rate``            ``ghostbreak.patterns.combo_ratings.append_combo_ratings``
``combo.ratings``         ``ghostbreak.patterns.combo_ratings.scan_combo_ratings``
``banks.preview_plan``    ``ghostbreak.project.custom_bank.plan_custom_bank``
``banks.build``           ``ghostbreak.project.custom_bank.write_custom_bank``
``reference.analyze``     ``ghostbreak.groove.mining.mine_loops``
``groove.list``           ``ghostbreak.groove.templates.read_private_pool``
``groove.get``            ``ghostbreak.groove.templates.find_profile``
``groove.save``           ``ghostbreak.groove.templates.write_pool``
``groove.delete``         ``ghostbreak.groove.templates.write_pool``
``groove.apply``          ``ghostbreak.model.generate.groove_document``
``groove.match_kits``     ``ghostbreak.groove.match.rank_kits``
========================  ==============================================

Handlers only convert JSON params to arguments and results back to JSON.
Audio is never returned. ``pattern.render``, ``kit.chain_preview`` and
``process.preview`` answer with the cache path. ``kit.layout`` is plan only
and ``kit.chain_preview`` / ``process.preview`` write only their cached WAV:
neither touches ``.ot``, ``markers.work`` or kit banks.

``rating.*``, ``prefs.*`` and ``generate.candidates`` are the pattern rating
and learning loop (#104, F1-H). The ratings log and weights file are server
settings, not params. They append votes and write the weights JSON only; none
of them reaches a ``.ot``, bank, marker or p-lock writer.

``process.preview`` / ``process.commit`` are Frontier 5's recipe audition and
import (#105, F5-H). Preview is cache-only; commit writes one processed pool
file through ``import_samples``. ``pad_leading`` stays opt-in.

``kits.*`` generate, store, evaluate and rate kits (#147, #148). They write only
below the app-data folder, which is a server setting, and read source samples
without changing them.

``patterns.*``, ``combo.*`` and ``banks.*`` are the pattern library (#149,
#150). Patterns, kits and ratings live under the server's app-data folder and
are named by id. ``banks.build`` is the one method that writes Octatrack files:
a new set within the server's test card (``--test-card``), never an existing one.

``reference.analyze`` and ``groove.*`` measure loops and manage groove templates
(#108, F2-H). Loops are only read, and no result, stored template or log record
names one. ``groove.save`` and ``groove.delete`` write the learned templates
under ``data/private/`` only.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ghostbreak.audition.chain_preview import render_chain_preview
from ghostbreak.audition.pattern_render import render_pattern
from ghostbreak.audition.pattern_session import render_matched_pair
from ghostbreak.generator.variations import generate_family
from ghostbreak.groove.match import rank_kits
from ghostbreak.groove.mining import mine_loops
from ghostbreak.groove.templates import find_profile, read_private_pool, write_pool
from ghostbreak.model.generate import generate_pattern_bank, groove_document
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.project.custom_bank import plan_custom_bank, write_custom_bank
from ghostbreak.project.export import export_project
from ghostbreak.project.kitbanks import LAYOUTS
from ghostbreak.project.kitlayout import (
    DEFAULT_LAYOUT,
    KitSpec,
    compare_layouts,
    plan_layout,
)
from ghostbreak.project.preflight import check_set
from ghostbreak.patterns.combo_ratings import append_combo_ratings, scan_combo_ratings
from ghostbreak.patterns.learn import load_pattern_fit
from ghostbreak.patterns.ratings import (
    append_pattern_rating,
    fit_pattern_preferences,
    scan_pattern_ratings,
)
from ghostbreak.patterns.store import PatternStore
from ghostbreak.kits.evaluate import evaluate_kit, learn_genre, rate_kit
from ghostbreak.kits.store import delete_kit, generate_kits, get_kit, list_kits
from ghostbreak.kits.subgenres import genre_tree
from ghostbreak.project.lockregistry import lock_registry
from ghostbreak.rpc import (
    export_preflight,
    groove as groove_rpc,
    kits as kits_rpc,
    library,
    pattern_learning,
    process as process_rpc,
)
from ghostbreak.rpc.errors import invalid_params
from ghostbreak.rpc.groove_params import parse_groove
from ghostbreak.rpc.params import take
from ghostbreak.samples.recipe_preview import commit_recipe, preview_recipe
from ghostbreak.samples.sources import load_sources, save_sources, scan_sources


@dataclass(frozen=True)
class Context:
    """Server settings handlers may use. Never put these in a log record."""

    cache_dir: Path | None = None
    ratings_path: Path | None = None
    weights_path: Path | None = None
    app_data: Path | None = None
    test_card: Path | None = None
    learning: pattern_learning.LearningState = field(
        default_factory=pattern_learning.LearningState, compare=False, repr=False
    )


Handler = Callable[[Mapping[str, Any], Context], Any]


@dataclass(frozen=True)
class Method:
    name: str
    target: Callable[..., Any]
    handler: Handler


_take = take


def _pattern_render(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    _take(params, {"pattern"}, library.RENDER_PARAMS)
    return library.render(PatternDocument.from_dict(params["pattern"]), params, ctx)


def _generate_bank(params: Mapping[str, Any], ctx: Context) -> dict[str, Any]:
    _take(params, set(), {"seed", "count", "styles", "groove"})
    groove = params.get("groove")
    if groove is None:
        groove = {}
    if not isinstance(groove, Mapping):
        raise invalid_params("groove must be an object or null")
    choice = parse_groove(groove, 0.0)
    documents = generate_pattern_bank(
        params.get("seed", 0),
        params.get("count", 16),
        params.get("styles"),
        groove_seed=choice.seed,
        groove_intensity=choice.intensity,
        groove_template=choice.template,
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
        Method("export.project", export_project, export_preflight.export_project_rpc),
        Method("preflight.run", check_set, export_preflight.preflight_run_rpc),
        Method("kit.layout", plan_layout, _kit_layout),
        Method("kit.chain_preview", render_chain_preview, _kit_chain_preview),
        Method("rating.pair", render_matched_pair, pattern_learning.rating_pair),
        Method("rating.vote", append_pattern_rating, pattern_learning.rating_vote),
        Method("rating.list", scan_pattern_ratings, pattern_learning.rating_list),
        Method("rating.summary", scan_pattern_ratings, pattern_learning.rating_summary),
        Method("prefs.fit", fit_pattern_preferences, pattern_learning.prefs_fit),
        Method("prefs.get", load_pattern_fit, pattern_learning.prefs_get),
        Method("prefs.reload", load_pattern_fit, pattern_learning.prefs_reload),
        Method(
            "generate.candidates", generate_pattern_bank, pattern_learning.generate_candidates
        ),
        Method("process.preview", preview_recipe, process_rpc.process_preview),
        Method("process.commit", commit_recipe, process_rpc.process_commit),
        Method("kits.genres", genre_tree, kits_rpc.kits_genres),
        Method("kits.sources.list", load_sources, kits_rpc.sources_list),
        Method("kits.sources.set", save_sources, kits_rpc.sources_set),
        Method("kits.sources.scan", scan_sources, kits_rpc.sources_scan),
        Method("kits.generate", generate_kits, kits_rpc.kits_generate),
        Method("kits.list", list_kits, kits_rpc.kits_list),
        Method("kits.get", get_kit, kits_rpc.kits_get),
        Method("kits.delete", delete_kit, kits_rpc.kits_delete),
        Method("kits.evaluate", evaluate_kit, kits_rpc.kits_evaluate),
        Method("kits.rate", rate_kit, kits_rpc.kits_rate),
        Method("kits.learn", learn_genre, kits_rpc.kits_learn),
        Method("patterns.generate_family", generate_family, library.patterns_generate_family),
        Method("patterns.list", PatternStore.list, library.patterns_list),
        Method("patterns.get", PatternStore.load, library.patterns_get),
        Method("patterns.delete", PatternStore.delete, library.patterns_delete),
        Method("patterns.audition", render_pattern, library.patterns_audition),
        Method("combo.rate", append_combo_ratings, library.combo_rate),
        Method("combo.ratings", scan_combo_ratings, library.combo_ratings),
        Method("banks.preview_plan", plan_custom_bank, library.banks_preview_plan),
        Method("banks.build", write_custom_bank, library.banks_build),
        Method("reference.analyze", mine_loops, groove_rpc.reference_analyze),
        Method("groove.list", read_private_pool, groove_rpc.groove_list),
        Method("groove.get", find_profile, groove_rpc.groove_get),
        Method("groove.save", write_pool, groove_rpc.groove_save),
        Method("groove.delete", write_pool, groove_rpc.groove_delete),
        Method("groove.apply", groove_document, groove_rpc.groove_apply),
        Method("groove.match_kits", rank_kits, groove_rpc.groove_match_kits),
    )
}
