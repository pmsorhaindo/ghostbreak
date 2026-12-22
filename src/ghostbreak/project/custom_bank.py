"""Build one Octatrack bank from chosen patterns and stored kits (#150).

:func:`plan_custom_bank` orders up to 16 pattern and kit pairs into slots A01 to
A16, keeps each variation family adjacent, and lists every problem without
writing anything. :func:`write_custom_bank` writes a plan that has no errors as
a new set, through the same writers as :mod:`ghostbreak.project.bankwrite`, and
runs preflight on the result.

What reaches the bank file is limited to bytes the project already writes:

* **Trig conditions are not written.** Their encoding awaits the #110 capture.
  A bank holds each pattern as it plays outside FILL mode: ``!FILL`` trigs become
  plain trigs and ``FILL`` trigs are left out, and the plan warns about both.
* **One kit is the Part default.** Other kits are reached by Flex sample locks
  (record index 31), because pattern-to-Part switching is unverified (#6).
* **Micro-timing is off** unless asked for (#19). With it on, an early trig on
  step 1 or a late one on step 64 blocks the plan, whatever made the pattern:
  neither is verified on hardware (docs/groove.md).
* **Nothing is padded.** Samples are imported without a recipe, so
  ``pad_leading`` stays off (docs/padding-policy.md).
"""

from __future__ import annotations

import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ghostbreak.audition.ratings import is_private_name
from ghostbreak.kits.stored import StoredKit
from ghostbreak.project.bank import LENGTH_64, seal_bank
from ghostbreak.project.bankwrite import MODWERK_OS_VERSION
from ghostbreak.project.breakbeat import Hit
from ghostbreak.project.card import CardWriteError, WrittenSet, _break_bank, _write_set
from ghostbreak.project.kitbanks import (
    DEFAULT_FLEX_RAM_MB,
    HARDWARE_PENDING_LOCKS,
    FlexRamEstimate,
    _estimate_imported_size,
    _import_named_batch,
    check_pre_import_budgets,
)
from ghostbreak.project.plocks import LockWrite, apply_locks
from ghostbreak.project.preflight import CONDITIONAL_TRIGS_PENDING, Expectations, Report, check_set
from ghostbreak.samples import ImportedSample
from ghostbreak.samples.process import short_names

BANK_SLOTS = 16
MIN_BPM = 30
MAX_BPM = 300
FILL = "FILL"
NOT_FILL = "!FILL"
_TRACK_NAMES = ("kick", "snare", "hat", "perc", "track 5", "track 6", "track 7", "track 8")


class CustomBankError(ValueError):
    """The plan cannot be written, or the written set failed preflight."""


class Pattern(Protocol):
    """The parts of a PatternDocument a bank needs.

    Writer modules do not import the document model, so it is taken by shape.
    """

    length: int
    bpm_hint: int
    groove: Any
    meta: Mapping[str, Any]
    tracks: Sequence[Any]

    @property
    def id(self) -> str: ...

    def offsets(self) -> dict[tuple[int, int], int]: ...


@dataclass(frozen=True)
class BankEntry:
    """One pattern and the kit it plays."""

    pattern: Pattern
    kit: StoredKit
    pattern_id: str | None = None
    """The library id, when ``pattern`` is a grooved copy of the stored one."""


@dataclass(frozen=True)
class PlanIssue:
    """``level`` is ``error`` (blocks the build), ``warning`` or ``info``."""

    level: str
    code: str
    message: str
    slots: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "code": self.code,
            "message": self.message,
            "slots": list(self.slots),
        }


@dataclass(frozen=True)
class _Source:
    """One WAV to import. Its Flex slot is its position in the plan, from 1."""

    kit: StoredKit
    path: Path


@dataclass(frozen=True)
class CustomBankPlan:
    """An ordered bank and what stands between it and the card."""

    entries: tuple[BankEntry, ...]
    bpm: int
    micro_timing: bool
    issues: tuple[PlanIssue, ...]
    sources: tuple[_Source, ...]
    flex_ram: FlexRamEstimate | None

    @property
    def ready(self) -> bool:
        return not any(issue.level == "error" for issue in self.issues)

    def to_dict(self) -> dict[str, Any]:
        slots = []
        for index, entry in enumerate(self.entries):
            meta = entry.pattern.meta
            steps = [step for _, step in _steps(entry.pattern)]
            conditions = Counter(step.trig_condition for step in steps)
            slots.append(
                {
                    "slot": slot_name(index),
                    "pattern_id": _library_id(entry),
                    "name": _text(meta.get("name")),
                    "family_id": _text(meta.get("family_id")),
                    "variation_label": _text(meta.get("variation_label")),
                    "bpm_hint": entry.pattern.bpm_hint,
                    "groove": _groove_summary(entry.pattern),
                    "kit_id": entry.kit.kit_id,
                    "kit_name": entry.kit.name,
                    "trigs_written": len(_bank_hits(entry)),
                    "fill_trigs": conditions[FILL],
                    "not_fill_trigs": conditions[NOT_FILL],
                }
            )
        ram = self.flex_ram
        return {
            "ready": self.ready,
            "bpm": self.bpm,
            "micro_timing": self.micro_timing,
            "pad_leading": False,
            "slots": slots,
            "flex_slots": [
                {"slot": number, "kit_id": source.kit.kit_id, "file": source.path.name}
                for number, source in enumerate(self.sources, 1)
            ],
            "flex_ram": None
            if ram is None
            else {
                "bytes_16bit": ram.bytes_16bit,
                "bytes_24bit": ram.bytes_24bit,
                "budget_bytes": ram.budget_bytes,
            },
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True)
class CustomBankResult:
    """A written set, the plan it came from and its preflight report.

    The report's listing and project checks passed. Its parent comparison is
    still to be done by hand, so ``report.passed`` is false.
    """

    plan: CustomBankPlan
    written: WrittenSet
    report: Report


def slot_name(index: int) -> str:
    return f"A{index + 1:02d}"


def arrange_entries(entries: Sequence[BankEntry]) -> tuple[BankEntry, ...]:
    """Bring families together, each at its first member's place, in family order.

    A family chosen on two kits stays one block: A to D on the first kit, then A
    to D on the second, whatever order they were chosen in. When every variation
    has one kit of its own, the family is a single pass in family order.
    """

    blocks: dict[object, list[BankEntry]] = {}
    for index, entry in enumerate(entries):
        family = entry.pattern.meta.get("family_id")
        key = family if isinstance(family, str) and family else index
        blocks.setdefault(key, []).append(entry)
    return tuple(entry for block in blocks.values() for entry in _family_passes(block))


def _family_passes(block: Sequence[BankEntry]) -> list[BankEntry]:
    """Order one family's entries so that no pass changes kit halfway."""

    kits: dict[str, set[str]] = {}
    kit_rank: dict[str, int] = {}
    for entry in block:
        kits.setdefault(_library_id(entry), set()).add(entry.kit.kit_id)
        kit_rank.setdefault(entry.kit.kit_id, len(kit_rank))
    by_kit = any(len(used) > 1 for used in kits.values())
    seen: Counter[tuple[str, str]] = Counter()
    keyed: list[tuple[tuple[int, int, int], BankEntry]] = []
    for entry in block:
        order = entry.pattern.meta.get("bank_order_hint")
        order = order if isinstance(order, int) else 0
        pair = (_library_id(entry), entry.kit.kit_id)
        rank = kit_rank[entry.kit.kit_id] if by_kit else 0
        keyed.append(((rank, seen[pair], order), entry))
        seen[pair] += 1
    return [entry for _, entry in sorted(keyed, key=lambda item: item[0])]


def _library_id(entry: BankEntry) -> str:
    """The stored pattern's id. A grooved copy's own id changes with the groove."""

    return entry.pattern_id or entry.pattern.id


def plan_custom_bank(
    entries: Sequence[BankEntry],
    *,
    bpm: int | None = None,
    micro_timing: bool = False,
    flex_ram_budget_mb: float = DEFAULT_FLEX_RAM_MB,
) -> CustomBankPlan:
    """Order ``entries`` and check them. Reads sample headers, writes nothing.

    ``bpm`` is the tempo of the whole bank and defaults to the first pattern's.
    """

    given = tuple(entries)
    if not 1 <= len(given) <= BANK_SLOTS:
        raise ValueError(f"a bank needs 1 to {BANK_SLOTS} patterns, got {len(given)}")
    if not isinstance(micro_timing, bool):
        raise TypeError("micro_timing must be a boolean")
    ordered = arrange_entries(given)
    if bpm is None:
        bpm = ordered[0].pattern.bpm_hint
    if isinstance(bpm, bool) or not isinstance(bpm, int):
        raise TypeError("bpm must be an integer")
    if not MIN_BPM <= bpm <= MAX_BPM:
        raise ValueError(f"bpm must be {MIN_BPM} to {MAX_BPM}")

    issues: list[PlanIssue] = []

    def report(level: str, code: str, message: str, slots: Sequence[str] = ()) -> None:
        issues.append(PlanIssue(level, code, message, tuple(slots)))

    def where(test) -> list[str]:
        return [slot_name(i) for i, entry in enumerate(ordered) if test(entry)]

    for index, entry in enumerate(ordered):
        for code, message in _blockers(entry):
            report("error", code, message, [slot_name(index)])
    if micro_timing:
        outward = where(lambda e: _outward_edges(e))
        if outward:
            report(
                "error",
                "micro-timing-edges",
                f"step 1 cannot play early and step {LENGTH_64} cannot play late; their "
                "encoding is unverified on hardware. Move those offsets or leave "
                "micro_timing off",
                outward,
            )

    conditional = where(
        lambda e: any(s.trig_condition in (FILL, NOT_FILL) for _, s in _steps(e.pattern))
    )
    if conditional:
        report(
            "warning",
            "fill-conditions-not-written",
            f"{CONDITIONAL_TRIGS_PENDING}. These patterns are written as they play outside "
            "FILL mode: !FILL trigs become plain trigs and FILL trigs are left out",
            conditional,
        )
    kits = {entry.kit.kit_id for entry in ordered}
    if len(kits) > 1:
        report("warning", "sample-locks-pending", HARDWARE_PENDING_LOCKS)
    timed = where(lambda e: any(s.micro_ticks for _, s in _steps(e.pattern)))
    if timed and micro_timing:
        report(
            "warning",
            "micro-timing-unverified",
            "micro-timing bytes are unverified on hardware (#19)",
            timed,
        )
    elif timed:
        report(
            "info",
            "micro-timing-not-written",
            "these patterns are written on the grid; pass micro_timing to keep their offsets",
            timed,
        )
    off_tempo = where(lambda e: e.pattern.bpm_hint != bpm)
    if off_tempo:
        report("info", "tempo", f"the whole bank plays at {bpm} BPM, not these patterns' own", off_tempo)
    silent = where(lambda e: _tracks(e.pattern) - set(e.kit.track_files()))
    if silent:
        report("info", "silent-tracks", "the kit has no sample for some tracks, so their trigs are left out", silent)
    if ordered != given:
        report("info", "families-grouped", "patterns were reordered to keep families adjacent")

    sources = _sources(ordered)
    ram = None
    try:
        ram = check_pre_import_budgets(
            len(sources),
            [_estimate_imported_size(source.path) for source in sources],
            budget_mb=flex_ram_budget_mb,
        )
    except (OSError, ValueError) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else "a kit sample could not be read"
        report("error", "samples", detail)
    for source in sources:
        if source.path.suffix.lower() not in (".wav", ".wave"):
            report("error", "samples", f"{source.path.name} is not a WAV file")
    return CustomBankPlan(ordered, bpm, micro_timing, tuple(issues), sources, ram)


def write_custom_bank(
    plan: CustomBankPlan,
    card_folder: str | Path,
    set_name: str,
    project_name: str,
    *,
    os_version: str = MODWERK_OS_VERSION,
) -> CustomBankResult:
    """Write ``plan`` to bank A of a new set in ``card_folder``, then preflight it.

    The card folder must exist and the set must not. Nothing outside the new
    set folder is written, and that folder is removed again if anything fails.
    Preflight's third point compares listings of the card's parent folder. This
    never looks there, so it stays a manual step (docs/full-bank-run-sheet.md).
    """

    if not plan.ready:
        details = "; ".join(i.message for i in plan.issues if i.level == "error")
        raise CustomBankError(f"the bank cannot be written: {details}")
    card = Path(card_folder).resolve()
    for source in plan.sources:
        if card.is_relative_to(source.kit.folder.parent):
            raise CardWriteError("the card folder must be outside the kit library")

    slot_of = {source.path: number for number, source in enumerate(plan.sources, 1)}
    defaults: dict[int, int] = {}
    for entry in plan.entries:
        for track, path in entry.kit.track_files().items():
            if path in slot_of:
                defaults.setdefault(track, slot_of[path])
    hits = [_bank_hits(entry) for entry in plan.entries]
    used = {hit.track for pattern in hits for hit in pattern}
    defaults = {track: slot for track, slot in defaults.items() if track in used}

    def prepare(audio_dir: Path) -> tuple[tuple[ImportedSample, ...], bytes]:
        micro = [_written_offsets(entry) for entry in plan.entries]
        bank = bytearray(
            _break_bank(plan.bpm, hits, defaults, micro=micro, micro_timing=plan.micro_timing)
        )
        for index, entry in enumerate(plan.entries):
            files = entry.kit.track_files()
            pattern_locks = [
                LockWrite(hit.track, hit.step, sample_lock=slot)
                for hit in hits[index]
                if (slot := slot_of[files[hit.track]]) != defaults[hit.track]
            ]
            if pattern_locks:
                apply_locks(bank, index, pattern_locks, include_velocity=False)
        seal_bank(bank)
        return _import(plan.sources, audio_dir), bytes(bank)

    written = _write_set(card_folder, set_name, project_name, plan.bpm, os_version, prepare)
    try:
        report = check_set(
            written.set_dir,
            expect=Expectations(patterns=len(plan.entries), bpm=plan.bpm, custom=True),
        )
        failures = report.listing + report.project
        if failures:
            raise CustomBankError(f"preflight failed: {'; '.join(failures[:5])}")
    except BaseException:
        shutil.rmtree(written.set_dir, ignore_errors=True)
        raise
    return CustomBankResult(plan, written, report)


def _steps(pattern: Pattern) -> list[tuple[int, Any]]:
    return [(track.index, step) for track in pattern.tracks for step in track.steps]


def _text(value: Any) -> str | None:
    """Free-form display metadata as the string it should be, or ``None``."""

    return value if isinstance(value, str) else None


def _groove_summary(pattern: Pattern) -> dict[str, Any] | None:
    groove = pattern.groove
    if groove.source == "none":
        return None
    # A stored pattern may predate the id rules, so a path-like id is never shown.
    template = None if is_private_name(groove.template_id) else groove.template_id
    return {"template": template, "intensity": groove.intensity, "seed": groove.seed}


def _written_offsets(entry: BankEntry) -> dict[tuple[int, int], int]:
    """The pattern's offsets on the trigs the bank will hold, and no others.

    Plan and writer both use this, so a trig left out of the bank (an unvoiced
    track, a FILL-only trig) can neither block a plan nor fail a build.
    """

    written = {(hit.track, hit.step) for hit in _bank_hits(entry)}
    return {key: ticks for key, ticks in entry.pattern.offsets().items() if key in written}


def _outward_edges(entry: BankEntry) -> bool:
    """Whether a written trig is early on step 1 or late on the last step.

    Generated grooves never do this, but a stored pattern can hold any offsets,
    so the plan checks what would reach the bank whatever made the pattern.
    """

    last = entry.pattern.length
    try:
        offsets = _written_offsets(entry)
    except ValueError:  # Stacked trigs that disagree, already a blocker.
        return False
    return any(
        (step == 1 and ticks < 0) or (step == last and ticks > 0)
        for (_, step), ticks in offsets.items()
    )


def _tracks(pattern: Pattern) -> set[int]:
    return {track for track, step in _steps(pattern) if step.plays()}


def _bank_hits(entry: BankEntry) -> tuple[Hit, ...]:
    """The trigs a bank can hold today: outside FILL mode, on tracks with a sample."""

    voiced = entry.kit.track_files()
    return tuple(
        Hit(track, step.step, step.velocity)
        for track, step in sorted(_steps(entry.pattern), key=lambda item: item[1].seq)
        if step.plays() and track in voiced
    )


def _blockers(entry: BankEntry) -> list[tuple[str, str]]:
    """What in a pattern would be lost or fail preflight if it were written."""

    pattern = entry.pattern
    found = []
    if pattern.length != LENGTH_64:
        found.append(("length", f"only {LENGTH_64}-step patterns can be written"))
    steps = _steps(pattern)
    if any(s.trig_count != 1 or s.sample_lock or s.slice or s.locks for _, s in steps):
        found.append(
            ("unsupported-trigs", "trig counts, sample locks, slices and parameter locks are not written")
        )
    others = sorted({s.trig_condition for _, s in steps} - {None, FILL, NOT_FILL})
    if others:
        # These have no single "off" state to fall back to, unlike FILL.
        found.append(
            ("unsupported-condition", f"{', '.join(others)} trigs have no safe equivalent; {CONDITIONAL_TRIGS_PENDING}")
        )
    if len({(track, step.step) for track, step in steps}) != len(steps):
        found.append(("stacked-trigs", "a track can hold only one trig per step"))
    missing = [_TRACK_NAMES[t] for t in range(3) if t not in {h.track for h in _bank_hits(entry)}]
    if missing:
        found.append(("missing-core-trigs", f"the pattern has no {', '.join(missing)} trig outside FILL mode"))
    return found


def _sources(entries: Sequence[BankEntry]) -> tuple[_Source, ...]:
    """The WAVs the bank plays, grouped by kit in first-use order."""

    kits: dict[str, StoredKit] = {}
    used: dict[str, set[int]] = {}
    for entry in entries:
        kits.setdefault(entry.kit.kit_id, entry.kit)
        used.setdefault(entry.kit.kit_id, set()).update(h.track for h in _bank_hits(entry))
    sources: dict[Path, _Source] = {}
    for kit_id, kit in kits.items():
        for track, path in kit.track_files().items():
            if track in used[kit_id]:
                sources.setdefault(path, _Source(kit, path))
    return tuple(sources.values())


def _import(sources: Sequence[_Source], audio_dir: Path) -> tuple[ImportedSample, ...]:
    """Import each kit into ``AUDIO/kitNN/`` in Flex slot order, without a recipe."""

    groups: dict[str, list[_Source]] = {}
    for source in sources:
        groups.setdefault(source.kit.kit_id, []).append(source)
    roles = {path: role for s in sources for role, path in reversed(s.kit.files.items())}
    stems = iter(
        short_names(
            [
                f"{roles[source.path]}_kit{number:02d}.wav"
                for number, group in enumerate(groups.values(), 1)
                for source in group
            ]
        )
    )
    samples: list[ImportedSample] = []
    for number, group in enumerate(groups.values(), 1):
        root = group[0].kit.folder
        samples.extend(
            _import_named_batch(
                [source.path.relative_to(root) for source in group],
                [next(stems) for _ in group],
                root,
                audio_dir / f"kit{number:02d}",
            )
        )
    return tuple(samples)
