"""Chain-layout planner and slot-budget report, plan only (#106 F3-C)."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from audio_factory import write_pcm_wav
from ghostbreak.generator import generate_bank
from ghostbreak.kits.manifest import Kit, KitEntry
from ghostbreak.project import kitlayout
from ghostbreak.project.kitbanks import plan_kit_banks, write_kit_banks
from ghostbreak.project.kitlayout import (
    DEFAULT_LAYOUT,
    HitSpec,
    KitSpec,
    LayoutComparison,
    LayoutError,
    LayoutPlan,
    SlotBudgetReport,
    compare_layouts,
    format_report,
    kit_spec_from_manifest,
    plan_layout,
)
from ghostbreak.samples.chain import ChainHit, build_chain

ONE = "one-slot-per-hit"
CHAIN = "chain"
CORE = ("kick", "snare", "hat", "perc")


def hit(hit_id: str, frames: int = 22050, *, roles: tuple[str, ...] = (), **kw) -> HitSpec:
    return HitSpec(hit_id=hit_id, frames=frames, roles=roles, **kw)


def core_kit(name: str = "k", *, perc: bool = True, frames: int = 1000, **kw) -> KitSpec:
    roles = CORE if perc else CORE[:3]
    return KitSpec(
        name=name,
        hits=tuple(hit(f"{name}/{role}", frames + i, roles=(role,), **kw) for i, role in enumerate(roles)),
    )


def big_kit(count: int, name: str = "big", *, frames: int = 100, **kw) -> KitSpec:
    return KitSpec(
        name=name, hits=tuple(hit(f"{name}/{i:03d}", frames + i, **kw) for i in range(count))
    )


class TestSingleKit:
    def test_default_layout_is_one_slot_per_hit(self) -> None:
        assert DEFAULT_LAYOUT == ONE
        assert inspect.signature(plan_layout).parameters["layout"].default == ONE
        assert inspect.signature(write_kit_banks).parameters["layout"].default == ONE
        plan = plan_layout([core_kit()])
        assert plan.layout == ONE

    def test_one_slot_per_hit_budget(self) -> None:
        plan = plan_layout([core_kit(frames=1000)])
        b = plan.budget
        assert (b.slots_used, b.flex_slots_used, b.static_slots_used) == (4, 4, 0)
        assert (b.flex_slots_free, b.static_slots_free, b.slots_over) == (124, 128, 0)
        assert b.chain_count == 0 and b.slices_per_chain == ()
        assert [slot.slot for slot in plan.slots] == [1, 2, 3, 4]
        assert all(slot.placements == () and slot.slice_count == 0 for slot in plan.slots)
        frames = [1000, 1001, 1002, 1003]
        assert [slot.frames for slot in plan.slots] == frames
        assert b.total_frames == sum(frames)
        assert b.ram.bytes_16bit == sum(frames) * 2 * 2
        assert b.ram.bytes_24bit == sum(frames) * 2 * 3
        assert plan.ok and not plan.errors

    def test_chain_budget_and_offsets(self) -> None:
        plan = plan_layout([core_kit(frames=1000)], layout=CHAIN, guard_frames=16)
        b = plan.budget
        assert (b.slots_used, b.chain_count, b.slices_per_chain) == (1, 1, (4,))
        (slot,) = plan.slots
        assert slot.hit_ids == ("k/kick", "k/snare", "k/hat", "k/perc")
        spans = [(p.start, p.end) for p in slot.placements]
        assert spans == [(0, 1000), (1016, 2017), (2033, 3035), (3051, 4054)]
        assert [p.slice_index for p in slot.placements] == [0, 1, 2, 3]
        assert slot.frames == 4054 and slot.guard_frames == 48
        assert b.guard_frames_total == 48
        assert b.ram.bytes_16bit == 4054 * 2 * 2
        assert b.ram.bytes_24bit == 4054 * 2 * 3

    def test_chain_only_adds_guard_ram(self) -> None:
        cmp = compare_layouts([core_kit(frames=1000)], guard_frames=16)
        assert cmp.slots_saved == 3
        assert cmp.ram_delta_16bit == 48 * 2 * 2
        assert cmp.ram_delta_24bit == 48 * 2 * 3
        zero = compare_layouts([core_kit(frames=1000)])
        assert zero.ram_delta_16bit == zero.ram_delta_24bit == 0

    def test_plan_matches_build_chain(self) -> None:
        lengths = [700, 1200, 333, 90]
        for guard in (0, 32):
            hits = [
                ChainHit(hit_id=f"h{i}", pcm=np.full((n, 2), 100 + i, dtype=np.int16))
                for i, n in enumerate(lengths)
            ]
            chain = build_chain(hits, guard_frames=guard)
            kit = KitSpec(
                name="k", hits=tuple(hit(f"h{i}", n) for i, n in enumerate(lengths))
            )
            plan = plan_layout([kit], layout=CHAIN, guard_frames=guard)
            (slot,) = plan.slots
            assert [(p.start, p.end) for p in slot.placements] == [
                (s.start, s.end) for s in chain.manifest.slices
            ]
            assert slot.frames == chain.manifest.total_frames
            assert slot.wav_bytes == chain.manifest.wav_bytes == len(chain.wav)

    def test_24_bit_and_mono_wav_bytes(self) -> None:
        kit = KitSpec(name="m", hits=(hit("a", 500, channels=1, bits=24),))
        (slot,) = plan_layout([kit]).slots
        assert slot.wav_bytes == 44 + 500 * 1 * 3
        assert (slot.ram_bytes_16bit, slot.ram_bytes_24bit) == (1000, 1500)

    def test_no_files_are_written(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        compare_layouts([core_kit(), core_kit("b")], guard_frames=8)
        assert list(tmp_path.iterdir()) == []

    def test_module_has_no_writer_dependencies(self) -> None:
        source = inspect.getsource(kitlayout)
        for banned in ("write_bytes", "write_text", "open(", "write_chain", "markers"):
            assert banned not in source.replace("markers.work", "").replace(
                "slice marker", ""
            ), banned


class TestMultiKit:
    def test_disjoint_ranges_one_slot_per_hit(self) -> None:
        kits = [core_kit("a"), core_kit("b", perc=False), core_kit("c")]
        plan = plan_layout(kits)
        ranges = [(k.slot_start, k.slot_end) for k in plan.budget.kits]
        assert ranges == [(1, 4), (5, 7), (8, 11)]
        assert plan.budget.slots_used == 11
        assert [s.kit_index for s in plan.slots] == [0] * 4 + [1] * 3 + [2] * 4
        assert plan.slots_for_kit(1)[0].slot == 5

    def test_chain_one_chain_per_kit(self) -> None:
        kits = [core_kit(name) for name in "abcd"]
        plan = plan_layout(kits, layout=CHAIN)
        assert plan.budget.slots_used == 4
        assert [(k.slot_start, k.slot_end, k.chains) for k in plan.budget.kits] == [
            (i, i, 1) for i in range(1, 5)
        ]
        # Kits never share a chain, even when hit ids repeat across kits.
        twin = [core_kit("a"), core_kit("a")]
        assert plan_layout(twin, layout=CHAIN).budget.slots_used == 2

    def test_slot_overflow_reports_instead_of_raising(self) -> None:
        kits = [big_kit(10, f"k{i}") for i in range(13)]
        one = plan_layout(kits)
        assert one.budget.slots_used == 130 and one.budget.slots_over == 2
        assert not one.budget.fits_slots and not one.ok
        assert [i.code for i in one.errors] == ["slots-exceeded"]
        chain = plan_layout(kits, layout=CHAIN)
        assert chain.budget.slots_used == 13 and chain.ok

    @pytest.mark.parametrize("perc", [True, False])
    def test_matches_plan_kit_banks_ranges(self, perc: bool) -> None:
        def entry(path: str) -> KitEntry:
            return KitEntry(sha256=hashlib.sha256(path.encode()).hexdigest(), relative_path=path)

        def manifest(tag: str, *, perc: bool, variants: dict[str, str]) -> Kit:
            core = {role: entry(f"{role}/{tag}.wav") for role in CORE[: 4 if perc else 3]}
            return Kit(
                style="jungle",
                seed=1,
                core=core,
                variants={role: entry(path) for role, path in variants.items()},
                config_hash="c",
                index_hash="i",
                cache_version=1,
                calibration_version=1,
            )

        kits = [
            manifest("a", perc=perc, variants={"ghost_snare": "snare/a2.wav", "alt_hat": "hat/a2.wav"}),
            manifest("b", perc=perc, variants={"ghost_snare": "snare/a2.wav"}),
            manifest("c", perc=perc, variants={}),
        ]
        for variants in (False, True):
            banks = plan_kit_banks(
                generate_bank(3, count=1), kit_manifests=kits, seed=3, kits=len(kits), variants=variants
            )
            specs = []
            for index, bank in enumerate(banks):
                specs.append(
                    KitSpec(
                        name=f"kit{index}",
                        hits=tuple(hit(str(path)) for path in bank.sources),
                    )
                )
            plan = plan_layout(specs)
            assert [(k.slot_start, k.slot_end) for k in plan.budget.kits] == [
                (b.slot_start, b.slot_end) for b in banks
            ]

    def test_too_many_kits_rejected(self) -> None:
        with pytest.raises(LayoutError, match="1 to 16 kits"):
            plan_layout([core_kit(str(i)) for i in range(17)])
        with pytest.raises(LayoutError, match="1 to 16 kits"):
            plan_layout([])

    def test_mismatched_core_roles_warn(self) -> None:
        plan = plan_layout([core_kit("a"), core_kit("b", perc=False)])
        assert "mixed-core-roles" in [i.code for i in plan.warnings]


class TestChainSplitting:
    def test_exactly_64_fits_one_chain(self) -> None:
        plan = plan_layout([big_kit(64)], layout=CHAIN)
        assert plan.budget.slices_per_chain == (64,)
        assert "chain-split" not in [i.code for i in plan.issues]

    def test_65_hits_split_into_two_chains(self) -> None:
        plan = plan_layout([big_kit(65)], layout=CHAIN)
        assert plan.budget.slots_used == 2
        assert plan.budget.slices_per_chain == (64, 1)
        split = [i for i in plan.issues if i.code == "chain-split"]
        assert len(split) == 1 and split[0].kit_index == 0 and split[0].severity == "warning"
        first, second = plan.slots
        assert first.hit_ids[0] == "big/000" and second.hit_ids == ("big/064",)
        assert second.placements[0].start == 0

    def test_150_hits_split_greedily_across_three_chains(self) -> None:
        plan = plan_layout([big_kit(150)], layout=CHAIN, guard_frames=4)
        assert plan.budget.slices_per_chain == (64, 64, 22)
        for slot in plan.slots:
            assert [p.slice_index for p in slot.placements] == list(range(slot.slice_count))
            assert all(
                nxt.start == prev.end + 4
                for prev, nxt in zip(slot.placements, slot.placements[1:])
            )
        seen = [h for slot in plan.slots for h in slot.hit_ids]
        assert seen == [h.hit_id for h in plan.kits[0].hits]

    def test_max_slices_reserves_room(self) -> None:
        plan = plan_layout([big_kit(40)], layout=CHAIN, max_slices=16)
        assert plan.budget.slices_per_chain == (16, 16, 8)
        assert plan.budget.max_slices == 16
        for bad in (0, 65, True, "8"):
            with pytest.raises(LayoutError, match="max_slices"):
                plan_layout([big_kit(2)], layout=CHAIN, max_slices=bad)

    def test_single_hit_kit_is_a_one_slice_chain(self) -> None:
        plan = plan_layout([KitSpec(name="s", hits=(hit("only", 10),))], layout=CHAIN)
        assert plan.budget.slices_per_chain == (1,)
        assert plan.slots[0].placements[0].end == 10

    def test_split_matches_build_chain_limit(self) -> None:
        # build_chain refuses a 65th hit, which is exactly where the planner cuts.
        plan = plan_layout([big_kit(65)], layout=CHAIN)
        assert max(plan.budget.slices_per_chain) == 64


class TestCoreRoles:
    def test_three_hit_kit_without_perc(self) -> None:
        for layout in (ONE, CHAIN):
            plan = plan_layout([core_kit(perc=False)], layout=layout)
            notes = [i for i in plan.issues if i.code == "no-perc"]
            assert len(notes) == 1 and notes[0].severity == "info"
            assert notes[0].kit_index == 0
            assert plan.ok
        assert plan_layout([core_kit(perc=False)]).budget.slots_used == 3
        assert plan_layout([core_kit(perc=False)], layout=CHAIN).slots[0].slice_count == 3

    def test_four_hit_kit_has_no_perc_note(self) -> None:
        plan = plan_layout([core_kit()])
        assert "no-perc" not in [i.code for i in plan.issues]

    def test_kit_without_roles_gets_no_perc_note(self) -> None:
        assert "no-perc" not in [i.code for i in plan_layout([big_kit(3)]).issues]

    def test_variants_do_not_count_as_perc(self) -> None:
        kit = KitSpec(
            name="v",
            hits=(
                hit("k", roles=("kick",)),
                hit("s", roles=("snare",)),
                hit("h", roles=("hat",)),
                hit("p", roles=("second_perc",)),
            ),
        )
        assert [i.code for i in plan_layout([kit]).issues] == ["no-perc"]

    def test_hit_shared_by_two_roles_takes_one_slot(self) -> None:
        kit = KitSpec(
            name="d",
            hits=(hit("x", roles=("kick", "alt_kick")), hit("y", roles=("snare",))),
        )
        assert plan_layout([kit]).budget.slots_used == 2
        with pytest.raises(LayoutError, match="unique"):
            KitSpec(name="d", hits=(hit("x"), hit("x")))


class TestFormats:
    def test_mixed_bit_depth_splits_chains(self) -> None:
        kit = KitSpec(
            name="m",
            hits=(
                hit("a", 100, bits=16),
                hit("b", 100, bits=24),
                hit("c", 100, bits=16),
                hit("d", 100, bits=24),
            ),
        )
        plan = plan_layout([kit], layout=CHAIN)
        assert plan.budget.slices_per_chain == (2, 2)
        assert [s.bits for s in plan.slots] == [16, 24]
        assert [s.hit_ids for s in plan.slots] == [("a", "c"), ("b", "d")]
        assert [s.wav_bytes for s in plan.slots] == [44 + 200 * 4, 44 + 200 * 6]
        mixed = [i for i in plan.issues if i.code == "mixed-format"]
        assert len(mixed) == 1 and "16-bit" in mixed[0].message and "24-bit" in mixed[0].message
        assert plan.ok

    def test_mixed_channels_split_chains(self) -> None:
        kit = KitSpec(
            name="m",
            hits=(hit("a", 100, channels=1), hit("b", 100, channels=2), hit("c", 50, channels=1)),
        )
        plan = plan_layout([kit], layout=CHAIN)
        assert [s.channels for s in plan.slots] == [1, 2]
        assert plan.slots[0].frames == 150
        assert plan.budget.ram.bytes_16bit == 150 * 1 * 2 + 100 * 2 * 2

    def test_mixed_sample_rates_split_and_warn(self) -> None:
        kit = KitSpec(
            name="m", hits=(hit("a", 100), hit("b", 100, sample_rate=48000), hit("c", 100))
        )
        plan = plan_layout([kit], layout=CHAIN)
        assert [s.sample_rate for s in plan.slots] == [44100, 48000]
        codes = [i.code for i in plan.warnings]
        assert codes.count("mixed-format") == 1 and codes.count("non-standard-rate") == 1
        # One slot per hit does not care about format, but still flags the rate.
        one = plan_layout([kit])
        assert one.budget.slots_used == 3
        assert [i.code for i in one.warnings] == ["non-standard-rate"]

    def test_single_format_kit_has_no_mixed_warning(self) -> None:
        plan = plan_layout([core_kit()], layout=CHAIN)
        assert "mixed-format" not in [i.code for i in plan.issues]

    def test_mixed_format_split_then_64_limit(self) -> None:
        hits = tuple(hit(f"a{i}", 10, bits=16) for i in range(70)) + tuple(
            hit(f"b{i}", 10, bits=24) for i in range(3)
        )
        plan = plan_layout([KitSpec(name="x", hits=hits)], layout=CHAIN)
        assert plan.budget.slices_per_chain == (64, 6, 3)
        assert [s.bits for s in plan.slots] == [16, 16, 24]

    def test_format_cost_of_mixed_kits_across_a_set(self) -> None:
        kits = [
            KitSpec(name="a", hits=(hit("a1"), hit("a2", bits=24))),
            KitSpec(name="b", hits=(hit("b1"), hit("b2"))),
        ]
        cmp = compare_layouts(kits)
        assert cmp.one_slot_per_hit.budget.slots_used == 4
        assert cmp.chain.budget.slots_used == 3
        assert cmp.slots_saved == 1


class TestSlotTypesAndRam:
    def test_static_slots_stream_without_ram(self) -> None:
        plan = plan_layout([core_kit()], slot_type="static")
        b = plan.budget
        assert (b.flex_slots_used, b.static_slots_used, b.static_slots_free) == (0, 4, 124)
        assert b.flex_slots_free == 128
        assert b.ram.bytes_16bit == b.ram.bytes_24bit == 0
        assert b.wav_bytes_total > 0 and plan.ok

    def test_static_chain_is_flagged(self) -> None:
        plan = plan_layout([core_kit()], layout=CHAIN, slot_type="static")
        assert "static-slices-unverified" in [i.code for i in plan.warnings]
        assert "static-slices-unverified" not in [
            i.code for i in plan_layout([core_kit()], slot_type="static").issues
        ]

    def test_chain_plans_note_unverified_encoding(self) -> None:
        chain = plan_layout([core_kit()], layout=CHAIN)
        one = plan_layout([core_kit()])
        assert "chain-unverified" in [i.code for i in chain.issues]
        assert "chain-unverified" not in [i.code for i in one.issues]

    def test_ram_exceeded_is_an_error_not_an_exception(self) -> None:
        # 64 MiB less 10% is 60,397,977 bytes; 40 s of 44.1 kHz stereo is 7 MB.
        kits = [big_kit(10, "long", frames=44100 * 40)]
        plan = plan_layout(kits)
        assert not plan.budget.ram.fits and not plan.ok
        assert plan.budget.fits_slots
        assert "ram-exceeded" in [i.code for i in plan.errors]
        assert plan.budget.ram.usable_bytes == 60_397_977
        assert plan_layout(kits, flex_ram_budget_mb=256).ok

    def test_24_bit_depth_can_be_the_only_overflow(self) -> None:
        # 15 M stereo frames: 60.0 MB at 16-bit fits, 90.0 MB at 24-bit does not.
        kit = KitSpec(name="x", hits=(hit("a", 15_000_000),))
        ram = plan_layout([kit]).budget.ram
        assert ram.fits_16bit and not ram.fits_24bit and not ram.fits

    def test_custom_budget_and_margin(self) -> None:
        plan = plan_layout([core_kit()], flex_ram_budget_mb=1, flex_ram_margin=0.5)
        assert plan.budget.ram.budget_bytes == 1024 * 1024
        assert plan.budget.ram.usable_bytes == 512 * 1024
        for options in ({"flex_ram_budget_mb": 0}, {"flex_ram_margin": 1.0}):
            with pytest.raises(LayoutError):
                plan_layout([core_kit()], **options)

    def test_worked_budget_from_the_research_note(self) -> None:
        # docs/research/slice-chains.md: 128 half-second stereo hits across 16 kits.
        kits = [
            KitSpec(name=f"k{i}", hits=tuple(hit(f"k{i}/{j}", 22050) for j in range(8)))
            for i in range(16)
        ]
        one = plan_layout(kits)
        assert one.budget.slots_used == 128 and one.ok
        assert one.budget.ram.bytes_16bit == 128 * 22050 * 4
        chain = plan_layout(kits, layout=CHAIN)
        assert chain.budget.slots_used == 16
        assert chain.budget.ram.bytes_16bit == one.budget.ram.bytes_16bit


class TestInputValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"hit_id": ""},
            {"frames": 0},
            {"frames": True},
            {"channels": 3},
            {"bits": 32},
            {"sample_rate": 0},
            {"roles": ("kazoo",)},
            {"roles": ("kick", "kick")},
            {"path": 3},
        ],
    )
    def test_bad_hit_spec(self, kwargs: dict) -> None:
        base = {"hit_id": "h", "frames": 10}
        with pytest.raises(LayoutError):
            HitSpec(**{**base, **kwargs})

    def test_bad_plan_arguments(self) -> None:
        kits = [core_kit()]
        with pytest.raises(LayoutError, match="layout"):
            plan_layout(kits, layout="bank")
        with pytest.raises(LayoutError, match="slot_type"):
            plan_layout(kits, slot_type="ram")
        with pytest.raises(LayoutError, match="guard_frames"):
            plan_layout(kits, layout=CHAIN, guard_frames=-1)
        with pytest.raises(LayoutError, match="KitSpec"):
            plan_layout(["nope"])
        with pytest.raises(LayoutError, match="at least one hit"):
            KitSpec(name="e", hits=())
        with pytest.raises(LayoutError, match="omit layout"):
            compare_layouts(kits, layout=CHAIN)

    def test_chain_longer_than_u32_markers_is_rejected(self) -> None:
        kit = KitSpec(name="x", hits=(hit("a", 0xFFFFFFFF), hit("b", 2)))
        with pytest.raises(LayoutError, match="u32"):
            plan_layout([kit], layout=CHAIN)

    def test_writers_reject_chain_layout(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="plan-only"):
            write_kit_banks(tmp_path, "s", "p", [], tmp_path, seed=1, layout=CHAIN)
        with pytest.raises(ValueError, match="layout must be"):
            write_kit_banks(tmp_path, "s", "p", [], tmp_path, seed=1, layout="grid")
        assert list(tmp_path.iterdir()) == []


def mixed_kits() -> list[KitSpec]:
    return [
        core_kit("a"),
        core_kit("b", perc=False),
        KitSpec(name="c", hits=(hit("c0", bits=24), hit("c1", sample_rate=48000), hit("c2"))),
        big_kit(70, "d"),
    ]


class TestJson:
    @pytest.mark.parametrize("layout", [ONE, CHAIN])
    @pytest.mark.parametrize("slot_type", ["flex", "static"])
    def test_plan_round_trip(self, layout: str, slot_type: str) -> None:
        plan = plan_layout(mixed_kits(), layout=layout, slot_type=slot_type, guard_frames=7)
        document = json.loads(json.dumps(plan.to_json()))
        again = LayoutPlan.from_json(document)
        assert again == plan
        assert again.to_json() == plan.to_json()
        assert again.canonical_bytes() == plan.canonical_bytes()
        assert again.plan_id() == plan.plan_id()

    def test_canonical_bytes_are_stable_and_ascii(self) -> None:
        plan = plan_layout([core_kit("kit-é")], layout=CHAIN)
        blob = plan.canonical_bytes()
        assert blob.isascii() and b"\\u00e9" in blob
        assert b'": ' not in blob and b'", ' not in blob
        assert json.loads(blob)["schema"] == "ghostbreak.kit-layout"
        assert plan_layout([core_kit("kit-é")], layout=CHAIN).plan_id() == plan.plan_id()
        assert plan_layout([core_kit("kit-é")], layout=CHAIN, guard_frames=1).plan_id() != plan.plan_id()

    def test_report_round_trip_alone(self) -> None:
        report = plan_layout(mixed_kits(), layout=CHAIN).budget
        again = SlotBudgetReport.from_json(json.loads(json.dumps(report.to_json())))
        assert again == report
        assert isinstance(again.slices_per_chain, tuple)
        assert again.ram.fits == report.ram.fits

    def test_comparison_round_trip(self) -> None:
        cmp = compare_layouts(mixed_kits(), guard_frames=3)
        again = LayoutComparison.from_json(json.loads(json.dumps(cmp.to_json())))
        assert again == cmp
        assert again.canonical_bytes() == cmp.canonical_bytes()
        assert again.slots_saved == cmp.slots_saved

    def test_overflowing_plan_round_trips(self) -> None:
        plan = plan_layout([big_kit(10, f"k{i}") for i in range(14)])
        assert not plan.ok
        assert LayoutPlan.from_json(json.loads(json.dumps(plan.to_json()))) == plan

    def test_document_is_pure_json_types(self) -> None:
        document = plan_layout(mixed_kits(), layout=CHAIN).to_json()

        def check(value: object) -> None:
            assert not isinstance(value, (tuple, set, frozenset))
            if isinstance(value, dict):
                assert all(isinstance(k, str) for k in value)
                for item in value.values():
                    check(item)
            elif isinstance(value, list):
                for item in value:
                    check(item)

        check(document)

    def test_tampered_documents_are_rejected(self) -> None:
        plan = plan_layout([core_kit()], layout=CHAIN, guard_frames=2)
        good = plan.to_json()

        def broken(mutate) -> dict:
            document = copy.deepcopy(good)
            mutate(document)
            return document

        cases = {
            "slot count": lambda d: d["budget"].update(slots_used=9),
            "placement": lambda d: d["slots"][0]["placements"][1].update(start=5),
            "issue": lambda d: d["issues"].pop(),
            "input": lambda d: d["kits"][0]["hits"][0].update(frames=7),
            "guard": lambda d: d.update(guard_frames=3),
        }
        for name, mutate in cases.items():
            with pytest.raises(LayoutError, match="own inputs|invalid"):
                LayoutPlan.from_json(broken(mutate))

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda d: d.update(schema="other"),
            lambda d: d.update(version=2),
            lambda d: d.update(version=True),
            lambda d: d.update(extra=1),
            lambda d: d.pop("budget"),
            lambda d: d.update(layout="bank"),
            lambda d: d.update(slots={}),
            lambda d: d["kits"][0]["hits"][0].update(bits="16"),
            lambda d: d["kits"][0].update(surprise=True),
        ],
    )
    def test_malformed_documents_raise_layout_error(self, mutate) -> None:
        document = copy.deepcopy(plan_layout([core_kit()]).to_json())
        mutate(document)
        with pytest.raises(LayoutError):
            LayoutPlan.from_json(document)

    def test_non_object_documents(self) -> None:
        for raw in (None, [], "plan", 3):
            with pytest.raises(LayoutError):
                LayoutPlan.from_json(raw)
            with pytest.raises(LayoutError):
                SlotBudgetReport.from_json(raw)
            with pytest.raises(LayoutError):
                LayoutComparison.from_json(raw)

    def test_comparison_deltas_must_match(self) -> None:
        document = compare_layouts([core_kit()]).to_json()
        document["slots_saved"] = 99
        with pytest.raises(LayoutError, match="deltas"):
            LayoutComparison.from_json(document)
        swapped = compare_layouts([core_kit()]).to_json()
        swapped["one_slot_per_hit"], swapped["chain"] = swapped["chain"], swapped["one_slot_per_hit"]
        with pytest.raises(LayoutError):
            LayoutComparison.from_json(swapped)


class TestManifestAdapter:
    def _pool(self, root: Path) -> Kit:
        entries = {}
        spec = {
            "kick": (441, 44100, np.int16, 1),
            "snare": (882, 44100, np.int16, 2),
            "hat": (480, 48000, np.int16, 1),
            "perc": (300, 44100, np.int32, 1),
        }
        for role, (frames, rate, dtype, channels) in spec.items():
            path = root / role / "a.wav"
            path.parent.mkdir(parents=True)
            data = np.ones((frames, channels), dtype=dtype) * 5
            write_pcm_wav(path, data, rate)
            entries[role] = KitEntry(sha256=hashlib.sha256(role.encode()).hexdigest(), relative_path=f"{role}/a.wav")
        extra = root / "snare" / "b.wav"
        write_pcm_wav(extra, np.ones(100, dtype=np.int16), 44100)
        return Kit(
            style="jungle",
            seed=1,
            core=entries,
            variants={
                "ghost_snare": KitEntry(sha256="e" * 64, relative_path="snare/b.wav"),
                "alt_kick": KitEntry(sha256="f" * 64, relative_path="kick/a.wav"),
            },
            config_hash="c",
            index_hash="i",
            cache_version=1,
            calibration_version=1,
        )

    def test_probes_post_import_format(self, tmp_path: Path) -> None:
        kit = self._pool(tmp_path)
        before = sorted(p.name for p in tmp_path.rglob("*"))
        spec = kit_spec_from_manifest(kit, tmp_path, name="probe")
        assert sorted(p.name for p in tmp_path.rglob("*")) == before
        assert [h.hit_id for h in spec.hits] == [f"{r}/a.wav" for r in CORE]
        kick, snare, hat, perc = spec.hits
        assert (kick.frames, kick.channels, kick.bits) == (441, 1, 16)
        assert (snare.frames, snare.channels) == (882, 2)
        assert hat.sample_rate == 44100 and hat.frames == round(480 * 44100 / 48000)
        assert perc.bits == 24
        assert spec.name == "probe"

    def test_variants_are_opt_in_and_paths_dedupe(self, tmp_path: Path) -> None:
        kit = self._pool(tmp_path)
        assert len(kit_spec_from_manifest(kit, tmp_path).hits) == 4
        spec = kit_spec_from_manifest(kit, tmp_path, variants=True)
        ids = [h.hit_id for h in spec.hits]
        assert ids == ["kick/a.wav", "snare/a.wav", "hat/a.wav", "perc/a.wav", "snare/b.wav"]
        assert spec.hits[0].roles == ("kick", "alt_kick")
        plan = plan_layout([spec], layout=CHAIN)
        assert plan.budget.slots_used == 3
        assert "mixed-format" in [i.code for i in plan.warnings]

    def test_missing_and_escaping_paths(self, tmp_path: Path) -> None:
        kit = self._pool(tmp_path)
        (tmp_path / "kick" / "a.wav").unlink()
        with pytest.raises(LayoutError, match="does not exist"):
            kit_spec_from_manifest(kit, tmp_path)
        outside = tmp_path / "pool"
        outside.mkdir()
        (tmp_path / "pool" / "x").mkdir()
        link = outside / "kick"
        link.symlink_to(tmp_path / "snare", target_is_directory=True)
        with pytest.raises(LayoutError, match="outside"):
            kit_spec_from_manifest(kit, outside)


class TestReportText:
    def test_format_report_lists_slots_chains_and_issues(self) -> None:
        plan = plan_layout([core_kit(perc=False), big_kit(65)], layout=CHAIN)
        text = format_report(plan)
        assert "layout chain (flex slots)" in text
        assert "flex slots 3/128" in text
        assert "slices per chain [3, 64, 1]" in text
        assert "[chain-split]" in text and "[no-perc]" in text
        over = format_report(plan_layout([big_kit(10, f"k{i}") for i in range(13)]))
        assert "over by 2" in over and "[slots-exceeded]" in over
