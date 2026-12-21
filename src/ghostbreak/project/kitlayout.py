"""Plan ``layout="chain"`` against one slot per hit, and report slot budgets (#106, F3-C).

Read-only planning. Nothing here writes a WAV, ``.ot``, ``markers.work``, a
kit bank or any other file, and nothing here is wired into
:func:`ghostbreak.project.kitbanks.write_kit_banks`: ``"one-slot-per-hit"``
stays the v0.1 default and the only layout the writers accept. The slice marker
encoding is unverified on hardware (#110, scenarios A17-A19), so a chain plan
is an estimate of what a later writer would need. See
``docs/research/slice-chains.md`` and ``docs/kit-layout.md``.

A plan takes :class:`KitSpec` objects, one per kit bank, each listing the
distinct hits the kit imports (post-import frames, channels, sample rate and
bit depth). Under ``"one-slot-per-hit"`` every hit takes a slot, which mirrors
:func:`ghostbreak.project.kitbanks.plan_kit_banks`: banks take disjoint slot
ranges and a kit's repeated hit shares one slot. Under ``"chain"`` a kit's
hits are grouped by ``(sample_rate, bits, channels)`` because one chain WAV has
one format (:func:`ghostbreak.samples.chain.build_chain`). Each group is then
cut into chains of at most ``max_slices`` (64) slices, each chain taking one
slot. Slice offsets in a plan are the ones ``build_chain`` produces for the
same frame counts and ``guard_frames``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, ClassVar

from ghostbreak.kits.manifest import ALL_ROLES, CORE_ROLES, Kit, KitEntry, kit_id
from ghostbreak.project.kitbanks import (
    DEFAULT_FLEX_RAM_MB,
    FLEX_RAM_MARGIN,
    LAYOUT_CHAIN,
    LAYOUT_ONE_SLOT_PER_HIT,
    LAYOUTS,
    MAX_FLEX_SLOTS,
    MAX_KITS,
    FlexRamEstimate,
    _estimate_imported_size,
    estimate_flex_ram,
)
from ghostbreak.samples.audio import probe
from ghostbreak.samples.chain import MAX_FRAME_OFFSET, MAX_SLICES
from ghostbreak.samples.recipe import Recipe, RecipeError
from ghostbreak.samples.resample import TARGET_RATE

DEFAULT_LAYOUT = LAYOUT_ONE_SLOT_PER_HIT
SLOT_TYPES = ("flex", "static")
PLAN_SCHEMA = "ghostbreak.kit-layout"
COMPARISON_SCHEMA = "ghostbreak.kit-layout-comparison"
PLAN_VERSION = 1
WAV_HEADER_BYTES = 44
SEVERITIES = ("info", "warning", "error")

_PCM_BITS = (16, 24)
_REQUIRED_CORE = frozenset(("kick", "snare", "hat"))


class LayoutError(ValueError):
    """A layout plan input or document is invalid."""


@dataclass(frozen=True)
class HitSpec:
    """One distinct hit as it will exist after import.

    ``frames`` is the frame count of the imported file (a stereo frame counts
    once). ``roles`` lists the kit roles that use the hit; a hit used for two
    roles still takes one slot.

    ``recipe`` (F5-G) is the canonical JSON of the non-empty
    :class:`~ghostbreak.samples.recipe.Recipe` the hit is imported with, and
    ``source_frames`` the 44.1 kHz frames before it ran; give both or neither.
    The same source under two recipes is two hits, so two slots, and needs two
    ``hit_id`` values (:func:`kit_spec_from_manifest` adds the recipe slug).
    ``frames`` is then the size the recipe leaves, or the most it can leave
    when a trim or mono fold makes it depend on the audio. Both are left out of
    the JSON when unset, so plans without recipes serialise as they always did.
    """

    _OPTIONAL: ClassVar[frozenset[str]] = frozenset(("recipe", "source_frames"))

    hit_id: str
    frames: int
    channels: int = 2
    sample_rate: int = TARGET_RATE
    bits: int = 16
    roles: tuple[str, ...] = ()
    path: str | None = None
    recipe: str | None = None
    source_frames: int | None = None

    def __post_init__(self) -> None:
        _require_text(self.hit_id, "hit_id")
        _require_int(self.frames, "frames", minimum=1)
        _require_int(self.sample_rate, "sample_rate", minimum=1)
        if _bad_int(self.channels) or self.channels not in (1, 2):
            raise LayoutError("channels must be 1 or 2")
        if _bad_int(self.bits) or self.bits not in _PCM_BITS:
            raise LayoutError("bits must be 16 or 24")
        roles = tuple(self.roles)
        object.__setattr__(self, "roles", roles)
        for role in roles:
            if not isinstance(role, str) or role not in ALL_ROLES:
                raise LayoutError(f"unknown kit role: {role!r}")
        if len(set(roles)) != len(roles):
            raise LayoutError("roles must not repeat")
        if self.path is not None and not isinstance(self.path, str):
            raise LayoutError("path must be a string or None")
        self._check_recipe()

    def _check_recipe(self) -> None:
        if self.recipe is None and self.source_frames is None:
            return
        if self.recipe is None or self.source_frames is None:
            raise LayoutError("recipe and source_frames must be given together")
        if not isinstance(self.recipe, str):
            raise LayoutError("recipe must be canonical recipe JSON or None")
        _require_int(self.source_frames, "source_frames", minimum=1)
        try:
            recipe = Recipe.from_json(self.recipe)
            shape = recipe.output_shape(self.source_frames, self.channels)
        except RecipeError as exc:
            raise LayoutError(f"hit {self.hit_id!r}: invalid recipe: {exc}") from exc
        if not recipe.ops or recipe.to_json() != self.recipe:
            raise LayoutError(
                f"hit {self.hit_id!r}: recipe must be non-empty canonical recipe JSON"
            )
        if self.frames > shape.frames or (
            shape.frames_exact and self.frames != shape.frames
        ):
            raise LayoutError(
                f"hit {self.hit_id!r}: {self.frames} frames do not fit recipe "
                f"{recipe.name!r} applied to {self.source_frames} frames "
                f"(expected {'exactly' if shape.frames_exact else 'at most'} {shape.frames})"
            )

    @property
    def parsed_recipe(self) -> Recipe | None:
        return None if self.recipe is None else Recipe.from_json(self.recipe)

    @property
    def frames_are_bound(self) -> bool:
        """True when ``frames`` is an upper bound, not the size the recipe leaves."""

        parsed = self.parsed_recipe
        return parsed is not None and not parsed.output_shape(
            self.source_frames, self.channels  # type: ignore[arg-type]
        ).frames_exact

    @property
    def size_is_bound(self) -> bool:
        """True when ``frames`` or ``channels``, so the RAM estimate, is an upper bound."""

        parsed = self.parsed_recipe
        return parsed is not None and not parsed.output_shape(
            self.source_frames, self.channels  # type: ignore[arg-type]
        ).exact

    @property
    def format_key(self) -> tuple[int, int, int]:
        return (self.sample_rate, self.bits, self.channels)

    def to_json(self) -> dict[str, Any]:
        return _dump(self)

    @classmethod
    def from_json(cls, raw: object) -> HitSpec:
        return _load(cls, raw, "hit")


@dataclass(frozen=True)
class KitSpec:
    """The distinct hits of one kit bank, in slot order.

    Order matters: it is the order of slots under ``"one-slot-per-hit"`` and
    of slices under ``"chain"``. :func:`kit_spec_from_manifest` uses the same
    order as :func:`ghostbreak.project.kitbanks.plan_kit_banks`: core roles,
    then variant roles sorted by name.
    """

    name: str
    hits: tuple[HitSpec, ...]

    def __post_init__(self) -> None:
        _require_text(self.name, "kit name")
        hits = tuple(self.hits)
        object.__setattr__(self, "hits", hits)
        if not hits:
            raise LayoutError("a kit needs at least one hit")
        if not all(isinstance(hit, HitSpec) for hit in hits):
            raise LayoutError("hits must be HitSpec objects")
        ids = [hit.hit_id for hit in hits]
        if len(set(ids)) != len(ids):
            raise LayoutError(f"kit {self.name!r}: hit_id values must be unique")

    @property
    def core_roles(self) -> frozenset[str]:
        return frozenset(
            role for hit in self.hits for role in hit.roles if role in CORE_ROLES
        )

    def to_json(self) -> dict[str, Any]:
        return _dump(self)

    @classmethod
    def from_json(cls, raw: object) -> KitSpec:
        return _load(cls, raw, "kit", {"hits": _sequence(HitSpec.from_json)})


@dataclass(frozen=True)
class LayoutIssue:
    """A warning or constraint the plan found. ``kit_index`` is ``None`` for the whole plan."""

    code: str
    severity: str
    message: str
    kit_index: int | None = None

    def __post_init__(self) -> None:
        _require_text(self.code, "code")
        _require_text(self.message, "message")
        if self.severity not in SEVERITIES:
            raise LayoutError(f"severity must be one of {SEVERITIES}")
        if self.kit_index is not None:
            _require_int(self.kit_index, "kit_index", minimum=0)

    def to_json(self) -> dict[str, Any]:
        return _dump(self)

    @classmethod
    def from_json(cls, raw: object) -> LayoutIssue:
        return _load(cls, raw, "issue")


@dataclass(frozen=True)
class SlicePlacement:
    """Where a hit sits in its chain. Offsets are frames, ``end`` is exclusive."""

    hit_id: str
    slice_index: int
    start: int
    end: int

    def to_json(self) -> dict[str, Any]:
        return _dump(self)

    @classmethod
    def from_json(cls, raw: object) -> SlicePlacement:
        return _load(cls, raw, "placement")


@dataclass(frozen=True)
class PlannedSlot:
    """One slot: a single hit, or a chain of ``slice_count`` hits.

    ``slot`` counts from 1 within ``slot_type``. ``frames`` includes guard
    silence. ``wav_bytes`` is the size of the 16- or 24-bit WAV (44-byte
    header), the figure ``ChainManifest.wav_bytes`` would hold. RAM fields are
    zero for Static slots, which stream from the card.
    """

    slot: int
    kit_index: int
    slot_type: str
    sample_rate: int
    channels: int
    bits: int
    hit_ids: tuple[str, ...]
    frames: int
    guard_frames: int
    wav_bytes: int
    ram_bytes_16bit: int
    ram_bytes_24bit: int
    placements: tuple[SlicePlacement, ...]

    @property
    def slice_count(self) -> int:
        return len(self.placements)

    def to_json(self) -> dict[str, Any]:
        return _dump(self)

    @classmethod
    def from_json(cls, raw: object) -> PlannedSlot:
        return _load(
            cls, raw, "slot", {"placements": _sequence(SlicePlacement.from_json)}
        )


@dataclass(frozen=True)
class RamBudget:
    """Estimated Flex RAM at both in-RAM depths against the usable budget."""

    bytes_16bit: int
    bytes_24bit: int
    budget_bytes: int
    margin: float
    usable_bytes: int
    fits_16bit: bool
    fits_24bit: bool

    @property
    def fits(self) -> bool:
        return self.fits_16bit and self.fits_24bit

    @classmethod
    def from_estimate(cls, estimate: FlexRamEstimate) -> RamBudget:
        usable = int(estimate.budget_bytes * (1.0 - estimate.margin))
        return cls(
            bytes_16bit=estimate.bytes_16bit,
            bytes_24bit=estimate.bytes_24bit,
            budget_bytes=estimate.budget_bytes,
            margin=estimate.margin,
            usable_bytes=usable,
            fits_16bit=estimate.bytes_16bit <= usable,
            fits_24bit=estimate.bytes_24bit <= usable,
        )

    def to_json(self) -> dict[str, Any]:
        return _dump(self)

    @classmethod
    def from_json(cls, raw: object) -> RamBudget:
        return _load(cls, raw, "ram budget")


@dataclass(frozen=True)
class KitBudget:
    """One kit's share of the plan. ``slot_start``/``slot_end`` are inclusive."""

    _OPTIONAL: ClassVar[frozenset[str]] = frozenset(("recipe_hits",))

    kit_index: int
    name: str
    hit_count: int
    slot_start: int
    slot_end: int
    slots: int
    chains: int
    frames: int
    ram_bytes_16bit: int
    ram_bytes_24bit: int
    recipe_hits: int = 0

    def to_json(self) -> dict[str, Any]:
        return _dump(self)

    @classmethod
    def from_json(cls, raw: object) -> KitBudget:
        return _load(cls, raw, "kit budget")


@dataclass(frozen=True)
class SlotBudgetReport:
    """Slot and RAM totals for one layout. JSON-serialisable.

    ``slots_used`` counts slots of ``slot_type``. ``chain_count`` and
    ``slices_per_chain`` are zero and empty for ``"one-slot-per-hit"``.
    ``total_frames`` is audio frames in all slots, guard silence included.
    ``recipe_hit_count`` counts hits imported with a recipe; the slots and RAM
    above already include them. It is left out of the JSON when zero.
    """

    _OPTIONAL: ClassVar[frozenset[str]] = frozenset(("recipe_hit_count",))

    layout: str
    slot_type: str
    slot_limit: int
    kit_count: int
    hit_count: int
    slots_used: int
    slots_over: int
    flex_slots_used: int
    static_slots_used: int
    flex_slots_free: int
    static_slots_free: int
    chain_count: int
    slices_per_chain: tuple[int, ...]
    max_slices: int
    total_frames: int
    guard_frames_total: int
    wav_bytes_total: int
    ram: RamBudget
    fits_slots: bool
    fits: bool
    kits: tuple[KitBudget, ...]
    recipe_hit_count: int = 0

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise LayoutError(f"layout must be one of {LAYOUTS}")
        if self.slot_type not in SLOT_TYPES:
            raise LayoutError(f"slot_type must be one of {SLOT_TYPES}")

    def to_json(self) -> dict[str, Any]:
        return _dump(self)

    @classmethod
    def from_json(cls, raw: object) -> SlotBudgetReport:
        return _load(
            cls,
            raw,
            "slot budget report",
            {
                "ram": RamBudget.from_json,
                "kits": _sequence(KitBudget.from_json),
            },
        )


@dataclass(frozen=True)
class LayoutPlan:
    """A layout plan: inputs, planned slots, issues and the budget report."""

    layout: str
    slot_type: str
    guard_frames: int
    max_slices: int
    flex_ram_budget_mb: float
    flex_ram_margin: float
    kits: tuple[KitSpec, ...]
    slots: tuple[PlannedSlot, ...]
    issues: tuple[LayoutIssue, ...]
    budget: SlotBudgetReport

    @property
    def ok(self) -> bool:
        """True when slots and RAM fit and no issue is an error."""

        return self.budget.fits and not self.errors

    @property
    def errors(self) -> tuple[LayoutIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[LayoutIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "warning")

    def slots_for_kit(self, kit_index: int) -> tuple[PlannedSlot, ...]:
        return tuple(slot for slot in self.slots if slot.kit_index == kit_index)

    def to_json(self) -> dict[str, Any]:
        document = _dump(self)
        document["schema"] = PLAN_SCHEMA
        document["version"] = PLAN_VERSION
        return document

    @classmethod
    def from_json(cls, raw: object) -> LayoutPlan:
        """Parse a plan and check it against a fresh plan of its own inputs."""

        document = _strip_header(raw, PLAN_SCHEMA, "layout plan")
        plan = _load(
            cls,
            document,
            "layout plan",
            {
                "kits": _sequence(KitSpec.from_json),
                "slots": _sequence(PlannedSlot.from_json),
                "issues": _sequence(LayoutIssue.from_json),
                "budget": SlotBudgetReport.from_json,
            },
        )
        fresh = plan_layout(
            plan.kits,
            layout=plan.layout,
            slot_type=plan.slot_type,
            guard_frames=plan.guard_frames,
            max_slices=plan.max_slices,
            flex_ram_budget_mb=plan.flex_ram_budget_mb,
            flex_ram_margin=plan.flex_ram_margin,
        )
        if fresh.to_json() != plan.to_json():
            raise LayoutError("layout plan does not match its own inputs")
        return plan

    def canonical_bytes(self) -> bytes:
        return _canonical(self.to_json())

    def plan_id(self) -> str:
        """``sha256`` of the canonical JSON."""

        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True)
class LayoutComparison:
    """Both layouts planned from the same inputs.

    ``slots_saved`` is one-slot-per-hit slots minus chain slots (negative when
    chains cost more). ``ram_delta_*`` is chain RAM minus one-slot RAM, which is
    guard silence only when the inputs are in one format.
    """

    one_slot_per_hit: LayoutPlan
    chain: LayoutPlan
    slots_saved: int
    ram_delta_16bit: int
    ram_delta_24bit: int

    def __post_init__(self) -> None:
        one, chain = self.one_slot_per_hit, self.chain
        if one.layout != LAYOUT_ONE_SLOT_PER_HIT or chain.layout != LAYOUT_CHAIN:
            raise LayoutError("comparison needs one plan of each layout")
        expected = (
            one.budget.slots_used - chain.budget.slots_used,
            chain.budget.ram.bytes_16bit - one.budget.ram.bytes_16bit,
            chain.budget.ram.bytes_24bit - one.budget.ram.bytes_24bit,
        )
        if (self.slots_saved, self.ram_delta_16bit, self.ram_delta_24bit) != expected:
            raise LayoutError("comparison deltas do not match the plans")

    def to_json(self) -> dict[str, Any]:
        document = _dump(self)
        document["one_slot_per_hit"] = self.one_slot_per_hit.to_json()
        document["chain"] = self.chain.to_json()
        document["schema"] = COMPARISON_SCHEMA
        document["version"] = PLAN_VERSION
        return document

    @classmethod
    def from_json(cls, raw: object) -> LayoutComparison:
        document = _strip_header(raw, COMPARISON_SCHEMA, "layout comparison")
        return _load(
            cls,
            document,
            "layout comparison",
            {
                "one_slot_per_hit": LayoutPlan.from_json,
                "chain": LayoutPlan.from_json,
            },
        )

    def canonical_bytes(self) -> bytes:
        return _canonical(self.to_json())


def plan_layout(
    kits: Sequence[KitSpec],
    *,
    layout: str = DEFAULT_LAYOUT,
    slot_type: str = "flex",
    guard_frames: int = 0,
    max_slices: int = MAX_SLICES,
    flex_ram_budget_mb: float = DEFAULT_FLEX_RAM_MB,
    flex_ram_margin: float = FLEX_RAM_MARGIN,
) -> LayoutPlan:
    """Plan ``layout`` for ``kits`` and report the slot and RAM budget.

    ``guard_frames`` (silent frames between slices) and ``max_slices`` (1 to
    64; lower it to reserve slices for padding variants) only affect
    ``"chain"``. Kits take disjoint slot ranges in order. A plan that does not
    fit is returned with error issues and ``fits=False`` rather than raising,
    so a report can show by how much. Invalid inputs raise ``LayoutError``.
    """

    if layout not in LAYOUTS:
        raise LayoutError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    if slot_type not in SLOT_TYPES:
        raise LayoutError(f"slot_type must be one of {SLOT_TYPES}, got {slot_type!r}")
    _require_int(guard_frames, "guard_frames", minimum=0)
    _require_int(max_slices, "max_slices", minimum=1, maximum=MAX_SLICES)
    kit_specs = tuple(kits)
    if not 1 <= len(kit_specs) <= MAX_KITS:
        raise LayoutError(f"a plan needs 1 to {MAX_KITS} kits, got {len(kit_specs)}")
    if not all(isinstance(kit, KitSpec) for kit in kit_specs):
        raise LayoutError("kits must be KitSpec objects")
    try:
        estimate_flex_ram((), budget_mb=flex_ram_budget_mb, margin=flex_ram_margin)
    except ValueError as exc:
        raise LayoutError(str(exc)) from exc

    issues: list[LayoutIssue] = []
    slots: list[PlannedSlot] = []
    kit_ranges: list[tuple[int, int]] = []
    for kit_index, kit in enumerate(kit_specs):
        first = len(slots) + 1
        if layout == LAYOUT_CHAIN:
            bins = _chain_bins(kit, kit_index, max_slices, issues)
        else:
            bins = [(hit,) for hit in kit.hits]
        for members in bins:
            slots.append(
                _planned_slot(
                    len(slots) + 1,
                    kit_index,
                    members,
                    slot_type=slot_type,
                    guard_frames=guard_frames if layout == LAYOUT_CHAIN else 0,
                    chained=layout == LAYOUT_CHAIN,
                )
            )
        kit_ranges.append((first, len(slots)))
        issues.extend(_kit_notes(kit, kit_index))
    issues.extend(_plan_notes(kit_specs, layout, slot_type))

    budget = _budget(
        kit_specs,
        slots,
        kit_ranges,
        layout=layout,
        slot_type=slot_type,
        max_slices=max_slices,
        flex_ram_budget_mb=flex_ram_budget_mb,
        flex_ram_margin=flex_ram_margin,
    )
    issues.extend(_budget_issues(budget))
    return LayoutPlan(
        layout=layout,
        slot_type=slot_type,
        guard_frames=guard_frames,
        max_slices=max_slices,
        flex_ram_budget_mb=flex_ram_budget_mb,
        flex_ram_margin=flex_ram_margin,
        kits=kit_specs,
        slots=tuple(slots),
        issues=tuple(issues),
        budget=budget,
    )


def compare_layouts(kits: Sequence[KitSpec], **options: Any) -> LayoutComparison:
    """Plan both layouts from the same inputs. ``options`` go to :func:`plan_layout`."""

    if "layout" in options:
        raise LayoutError("compare_layouts plans both layouts; omit layout")
    one = plan_layout(kits, layout=LAYOUT_ONE_SLOT_PER_HIT, **options)
    chain = plan_layout(kits, layout=LAYOUT_CHAIN, **options)
    return LayoutComparison(
        one_slot_per_hit=one,
        chain=chain,
        slots_saved=one.budget.slots_used - chain.budget.slots_used,
        ram_delta_16bit=chain.budget.ram.bytes_16bit - one.budget.ram.bytes_16bit,
        ram_delta_24bit=chain.budget.ram.bytes_24bit - one.budget.ram.bytes_24bit,
    )


def kit_spec_from_manifest(
    kit: Kit,
    source_pool: str | Path,
    *,
    variants: bool = False,
    name: str | None = None,
) -> KitSpec:
    """Describe a :class:`Kit` by probing its files' headers under ``source_pool``.

    Reads headers only. Frames and sample rate are the post-import ones (the
    importer resamples to 44.1 kHz); bit depth follows the importer's default
    (16-bit stays 16, wider or float becomes 24). Hits are ordered as in
    ``plan_kit_banks`` and a path shared by two roles is one hit.

    An entry whose ``flags.recipe`` is set is planned at the size that recipe
    leaves (:meth:`Recipe.output_shape`), and is a hit of its own: the same
    path under two different recipes, or with and without one, takes two slots.
    Entries without a recipe are planned exactly as before.
    """

    root = Path(source_pool).resolve()
    entries: list[tuple[str, KitEntry]] = [
        (role, kit.core[role]) for role in CORE_ROLES if role in kit.core
    ]
    if variants:
        entries.extend((role, entry) for role, entry in sorted(kit.variants.items()))
    # One hit per (source, recipe): a path shared by two roles is one hit only
    # when both import it the same way. Entries without a recipe key as None.
    roles_by_hit: dict[tuple[str, str | None], list[str]] = {}
    recipes: dict[tuple[str, str | None], Recipe | None] = {}
    for role, entry in entries:
        recipe = entry.flags.recipe
        key = (entry.relative_path, None if recipe is None else recipe.fingerprint)
        roles_by_hit.setdefault(key, []).append(role)
        recipes[key] = recipe

    hits: list[HitSpec] = []
    for key, roles in roles_by_hit.items():
        relative = key[0]
        recipe = recipes[key]
        source = root / relative
        if not source.resolve().is_relative_to(root):
            raise LayoutError("kit sample resolves outside the source pool")
        if not source.is_file():
            raise LayoutError(f"sample does not exist: {source}")
        info = probe(source)
        frames, channels = _estimate_imported_size(source)
        bits = 24 if info.sample_format == "float" or info.bits >= 24 else 16
        recipe_fields: dict[str, Any] = {}
        hit_id = relative
        if recipe is not None:
            recipe_fields = {"recipe": recipe.to_json(), "source_frames": frames}
            frames = recipe.output_shape(frames, channels).frames
            hit_id = f"{relative}#{recipe.slug}"
        hits.append(
            HitSpec(
                hit_id=hit_id,
                frames=frames,
                channels=channels,
                sample_rate=TARGET_RATE,
                bits=bits,
                roles=tuple(roles),
                path=relative,
                **recipe_fields,
            )
        )
    return KitSpec(name=name or kit_id(kit)[:12], hits=tuple(hits))


def format_report(plan: LayoutPlan) -> str:
    """A short text slot-budget report for one plan."""

    budget = plan.budget
    lines = [
        f"layout {budget.layout} ({budget.slot_type} slots)",
        f"  kits {budget.kit_count}, hits {budget.hit_count}",
        f"  {budget.slot_type} slots {budget.slots_used}/{budget.slot_limit}"
        + (f" (over by {budget.slots_over})" if budget.slots_over else ""),
    ]
    if budget.layout == LAYOUT_CHAIN:
        lines.append(
            f"  chains {budget.chain_count}, slices per chain "
            f"{list(budget.slices_per_chain)}"
        )
    if budget.recipe_hit_count:
        lines.append(f"  recipe-processed hits {budget.recipe_hit_count}")
    ram = budget.ram
    lines.append(
        f"  flex RAM 16-bit {ram.bytes_16bit} / 24-bit {ram.bytes_24bit} bytes "
        f"(usable {ram.usable_bytes})"
    )
    for kit in budget.kits:
        lines.append(
            f"  kit {kit.kit_index} {kit.name}: {kit.hit_count} hits, "
            f"slots {kit.slot_start}-{kit.slot_end}"
        )
    for issue in plan.issues:
        where = "" if issue.kit_index is None else f" kit {issue.kit_index}"
        lines.append(f"  {issue.severity}{where} [{issue.code}]: {issue.message}")
    return "\n".join(lines)


def _chain_bins(
    kit: KitSpec, kit_index: int, max_slices: int, issues: list[LayoutIssue]
) -> list[tuple[HitSpec, ...]]:
    groups: dict[tuple[int, int, int], list[HitSpec]] = {}
    for hit in kit.hits:
        groups.setdefault(hit.format_key, []).append(hit)
    if len(groups) > 1:
        described = "; ".join(
            f"{_format_label(key)} x{len(members)}" for key, members in groups.items()
        )
        issues.append(
            LayoutIssue(
                "mixed-format",
                "warning",
                f"kit {kit.name!r} has {len(groups)} sample formats ({described}); "
                f"a chain holds one format, so each format needs its own chain. "
                f"Convert to one format to share chains",
                kit_index,
            )
        )
    bins: list[tuple[HitSpec, ...]] = []
    for key, members in groups.items():
        chunks = [
            tuple(members[start : start + max_slices])
            for start in range(0, len(members), max_slices)
        ]
        if len(chunks) > 1:
            issues.append(
                LayoutIssue(
                    "chain-split",
                    "warning",
                    f"kit {kit.name!r}: {len(members)} {_format_label(key)} hits "
                    f"exceed {max_slices} slices and split across {len(chunks)} chains",
                    kit_index,
                )
            )
        bins.extend(chunks)
    return bins


def _planned_slot(
    slot: int,
    kit_index: int,
    members: tuple[HitSpec, ...],
    *,
    slot_type: str,
    guard_frames: int,
    chained: bool,
) -> PlannedSlot:
    first = members[0]
    channels = first.channels
    cursor = 0
    placements: list[SlicePlacement] = []
    for position, hit in enumerate(members):
        if position:
            cursor += guard_frames
        placements.append(
            SlicePlacement(
                hit_id=hit.hit_id,
                slice_index=position,
                start=cursor,
                end=cursor + hit.frames,
            )
        )
        cursor += hit.frames
    frames = cursor
    if frames > MAX_FRAME_OFFSET:
        raise LayoutError(f"a chain of {frames} frames exceeds the u32 marker range")
    guard_total = guard_frames * (len(members) - 1)
    if slot_type == "flex":
        ram = estimate_flex_ram([(frames, channels)])
        ram_16, ram_24 = ram.bytes_16bit, ram.bytes_24bit
    else:
        ram_16 = ram_24 = 0
    return PlannedSlot(
        slot=slot,
        kit_index=kit_index,
        slot_type=slot_type,
        sample_rate=first.sample_rate,
        channels=channels,
        bits=first.bits,
        hit_ids=tuple(hit.hit_id for hit in members),
        frames=frames,
        guard_frames=guard_total,
        wav_bytes=WAV_HEADER_BYTES + frames * channels * (first.bits // 8),
        ram_bytes_16bit=ram_16,
        ram_bytes_24bit=ram_24,
        placements=tuple(placements) if chained else (),
    )


def _kit_notes(kit: KitSpec, kit_index: int) -> list[LayoutIssue]:
    notes: list[LayoutIssue] = []
    off_rate = [hit.hit_id for hit in kit.hits if hit.sample_rate != TARGET_RATE]
    if off_rate:
        notes.append(
            LayoutIssue(
                "non-standard-rate",
                "warning",
                f"kit {kit.name!r}: {len(off_rate)} hit(s) are not {TARGET_RATE} Hz "
                f"({', '.join(off_rate[:3])}{', ...' if len(off_rate) > 3 else ''}); "
                f"the importer resamples to {TARGET_RATE} Hz, so plan with post-import frames",
                kit_index,
            )
        )
    notes.extend(_recipe_notes(kit, kit_index))
    core = kit.core_roles
    if _REQUIRED_CORE <= core and "perc" not in core:
        notes.append(
            LayoutIssue(
                "no-perc",
                "info",
                f"kit {kit.name!r} has 3 core hits and no perc: track 4 has no "
                f"default sample and its trigs are skipped",
                kit_index,
            )
        )
    return notes


def _recipe_notes(kit: KitSpec, kit_index: int) -> list[LayoutIssue]:
    processed = [hit for hit in kit.hits if hit.recipe is not None]
    if not processed:
        return []
    notes: list[LayoutIssue] = []
    by_source: dict[str, int] = {}
    for hit in kit.hits:
        key = hit.path if hit.path is not None else hit.hit_id
        by_source[key] = by_source.get(key, 0) + 1
    split = {source: count for source, count in by_source.items() if count > 1}
    if split:
        extra = sum(count - 1 for count in split.values())
        notes.append(
            LayoutIssue(
                "recipe-variants",
                "info",
                f"kit {kit.name!r}: {len(split)} source(s) are imported under more than "
                f"one recipe, so each variant takes its own slot ({extra} more than "
                f"one slot per source)",
                kit_index,
            )
        )
    bound = [hit.hit_id for hit in processed if hit.size_is_bound]
    if bound:
        notes.append(
            LayoutIssue(
                "recipe-size-bound",
                "info",
                f"kit {kit.name!r}: {len(bound)} hit(s) use a trim or mono fold whose "
                f"output size depends on the audio ({', '.join(bound[:3])}"
                f"{', ...' if len(bound) > 3 else ''}); they are planned at the "
                f"unprocessed size, so RAM is an upper bound",
                kit_index,
            )
        )
    return notes


def _plan_notes(
    kits: Sequence[KitSpec], layout: str, slot_type: str
) -> list[LayoutIssue]:
    notes: list[LayoutIssue] = []
    role_sets = {kit.core_roles for kit in kits if kit.core_roles}
    if len(role_sets) > 1:
        notes.append(
            LayoutIssue(
                "mixed-core-roles",
                "warning",
                "kits have different core roles; plan_kit_banks requires every "
                "kit to share the same core roles and would reject this set",
            )
        )
    if layout == LAYOUT_CHAIN:
        notes.append(
            LayoutIssue(
                "chain-unverified",
                "info",
                "plan only: the slice marker encoding, STRT locks and the Flex "
                "sample length limit are unverified on hardware (#110, A17-A19), "
                "so no writer accepts layout='chain'",
            )
        )
        if slot_type == "static":
            notes.append(
                LayoutIssue(
                    "static-slices-unverified",
                    "warning",
                    "slice playback from Static slots is unverified; plan Flex",
                )
            )
    return notes


def _budget(
    kits: Sequence[KitSpec],
    slots: Sequence[PlannedSlot],
    kit_ranges: Sequence[tuple[int, int]],
    *,
    layout: str,
    slot_type: str,
    max_slices: int,
    flex_ram_budget_mb: float,
    flex_ram_margin: float,
) -> SlotBudgetReport:
    used = len(slots)
    flex_used = used if slot_type == "flex" else 0
    static_used = used if slot_type == "static" else 0
    estimate = estimate_flex_ram(
        [(slot.frames, slot.channels) for slot in slots] if slot_type == "flex" else [],
        budget_mb=flex_ram_budget_mb,
        margin=flex_ram_margin,
    )
    chains = [slot for slot in slots if slot.placements]
    kit_budgets: list[KitBudget] = []
    for kit_index, (kit, (first, last)) in enumerate(zip(kits, kit_ranges, strict=True)):
        members = [slot for slot in slots if slot.kit_index == kit_index]
        kit_budgets.append(
            KitBudget(
                kit_index=kit_index,
                name=kit.name,
                hit_count=len(kit.hits),
                slot_start=first,
                slot_end=last,
                slots=len(members),
                chains=sum(1 for slot in members if slot.placements),
                frames=sum(slot.frames for slot in members),
                ram_bytes_16bit=sum(slot.ram_bytes_16bit for slot in members),
                ram_bytes_24bit=sum(slot.ram_bytes_24bit for slot in members),
                recipe_hits=sum(1 for hit in kit.hits if hit.recipe is not None),
            )
        )
    ram = RamBudget.from_estimate(estimate)
    fits_slots = used <= MAX_FLEX_SLOTS
    return SlotBudgetReport(
        layout=layout,
        slot_type=slot_type,
        slot_limit=MAX_FLEX_SLOTS,
        kit_count=len(kits),
        hit_count=sum(len(kit.hits) for kit in kits),
        slots_used=used,
        slots_over=max(0, used - MAX_FLEX_SLOTS),
        flex_slots_used=flex_used,
        static_slots_used=static_used,
        flex_slots_free=max(0, MAX_FLEX_SLOTS - flex_used),
        static_slots_free=max(0, MAX_FLEX_SLOTS - static_used),
        chain_count=len(chains),
        slices_per_chain=tuple(slot.slice_count for slot in chains),
        max_slices=max_slices,
        total_frames=sum(slot.frames for slot in slots),
        guard_frames_total=sum(slot.guard_frames for slot in slots),
        wav_bytes_total=sum(slot.wav_bytes for slot in slots),
        ram=ram,
        fits_slots=fits_slots,
        fits=fits_slots and ram.fits,
        kits=tuple(kit_budgets),
        recipe_hit_count=sum(budget.recipe_hits for budget in kit_budgets),
    )


def _budget_issues(budget: SlotBudgetReport) -> list[LayoutIssue]:
    found: list[LayoutIssue] = []
    if not budget.fits_slots:
        found.append(
            LayoutIssue(
                "slots-exceeded",
                "error",
                f"{budget.slots_used} {budget.slot_type} slots needed, "
                f"{budget.slot_limit} available (over by {budget.slots_over})",
            )
        )
    if not budget.ram.fits:
        ram = budget.ram
        found.append(
            LayoutIssue(
                "ram-exceeded",
                "error",
                f"estimated Flex RAM exceeds the usable {ram.usable_bytes} bytes "
                f"(16-bit {ram.bytes_16bit}, 24-bit {ram.bytes_24bit})",
            )
        )
    return found


def _format_label(key: tuple[int, int, int]) -> str:
    rate, bits, channels = key
    return f"{rate} Hz {bits}-bit {'stereo' if channels == 2 else 'mono'}"


def _dump(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        optional = getattr(type(value), "_OPTIONAL", frozenset())
        return {
            field.name: _dump(getattr(value, field.name))
            for field in fields(value)
            if field.name not in optional or getattr(value, field.name) != field.default
        }
    if isinstance(value, (tuple, list, frozenset)):
        return [_dump(item) for item in value]
    return value


def _load(
    cls: type,
    raw: object,
    what: str,
    nested: Mapping[str, Callable[[Any], Any]] | None = None,
) -> Any:
    if not isinstance(raw, dict):
        raise LayoutError(f"{what} must be a JSON object")
    names = {field.name for field in fields(cls)}
    optional = getattr(cls, "_OPTIONAL", frozenset())
    missing = names - set(raw) - optional
    extra = set(raw) - names
    if missing:
        raise LayoutError(f"{what} missing {sorted(missing)}")
    if extra:
        raise LayoutError(f"{what} has unknown fields {sorted(extra)}")
    convert = nested or {}
    kwargs: dict[str, Any] = {}
    for name in names:
        if name not in raw:
            continue
        value = raw[name]
        if name in convert:
            value = convert[name](value)
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[name] = value
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as exc:
        if isinstance(exc, LayoutError):
            raise
        raise LayoutError(f"invalid {what}: {exc}") from exc


def _sequence(convert: Callable[[Any], Any]) -> Callable[[Any], tuple[Any, ...]]:
    def load(value: object) -> tuple[Any, ...]:
        if not isinstance(value, list):
            raise LayoutError("expected a JSON list")
        return tuple(convert(item) for item in value)

    return load


def _strip_header(raw: object, schema: str, what: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise LayoutError(f"{what} must be a JSON object")
    if raw.get("schema") != schema:
        raise LayoutError(f"not a {schema} document")
    version = raw.get("version")
    if version != PLAN_VERSION or isinstance(version, bool):
        raise LayoutError(f"unsupported {what} version {version!r}")
    return {key: value for key, value in raw.items() if key not in ("schema", "version")}


def _canonical(document: Mapping[str, Any]) -> bytes:
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def _bad_int(value: object) -> bool:
    return isinstance(value, bool) or not isinstance(value, int)


def _require_int(
    value: object, name: str, *, minimum: int, maximum: int | None = None
) -> None:
    if _bad_int(value):
        raise LayoutError(f"{name} must be an integer")
    assert isinstance(value, int)
    if value < minimum:
        raise LayoutError(f"{name} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise LayoutError(f"{name} must be at most {maximum}, got {value}")


def _require_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise LayoutError(f"{name} must be a non-empty string")


__all__ = [
    "COMPARISON_SCHEMA",
    "DEFAULT_LAYOUT",
    "PLAN_SCHEMA",
    "SLOT_TYPES",
    "HitSpec",
    "KitBudget",
    "KitSpec",
    "LayoutComparison",
    "LayoutError",
    "LayoutIssue",
    "LayoutPlan",
    "PlannedSlot",
    "RamBudget",
    "SlicePlacement",
    "SlotBudgetReport",
    "compare_layouts",
    "format_report",
    "kit_spec_from_manifest",
    "plan_layout",
]
