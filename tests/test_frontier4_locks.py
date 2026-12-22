"""Frontier 4 software tests (#107): F4-B, F4-C, F4-F and F4-H.

All fixtures and audio are synthetic. No samples or .work/.strd files are
committed; everything runs in pytest tmp_path.
"""

from __future__ import annotations

import builtins
import importlib
import io
import json
import logging
import os
import tempfile
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from audio_factory import sha256, write_pcm_wav
from ghostbreak.audition.pattern_render import render_pattern, render_pattern_audio
from ghostbreak.audition.ratings import is_path_like
from ghostbreak.audition.render import (
    LOCK_APPROXIMATION_NOTE,
    MAX_RETRIG_REPEATS,
    PREVIEW_ONLY_LOCK_KEYS,
    SAMPLE_RATE,
    ahr_envelope_approximate,
    apply_ahr_approximate,
    apply_ptch_approximate,
    ptch_to_semitones_approximate,
    render,
    retrig_offsets_approximate,
    rtim_to_steps_approximate,
    step_duration_s,
)
from ghostbreak.generator import generate_bank
from ghostbreak.generator.variants import plan_variants
from ghostbreak.kits.stored import load_stored_kit
from ghostbreak.model.pattern_doc import Groove, PatternDocument, Provenance, Step, Track
from ghostbreak.project import write_break
from ghostbreak.project.bank import (
    AMP_VOL_INDEX,
    PLOCK_BASE,
    assign_flex,
    new_bank,
    seal_bank,
    set_amp_volume_plock,
    set_four_bar_scale,
    set_pattern_scale,
    set_sample_trig,
    velocity_to_amp_vol,
)
from ghostbreak.project.bankwrite import write_bank
from ghostbreak.project.breakbeat import Hit, four_bar_break
from ghostbreak.project.card import _break_bank
from ghostbreak.project.custom_bank import (
    BankEntry,
    plan_custom_bank,
    write_custom_bank,
)
from ghostbreak.project.export import export_project
from ghostbreak.project.kitbanks import plan_kit_banks, write_kit_banks
from ghostbreak.project.lockbank import write_lock_bank
from ghostbreak.project.lockregistry import (
    DEFAULT_ALLOWED_LOCKS,
    RENDERER_PREVIEW_LOCKS,
    lock_registry,
    resolve_allowed_locks,
)
from ghostbreak.project.lockspec import INFERRED, KNOWN, SAMPLE_LOCK_INDEX, UNKNOWN
from ghostbreak.project.microtiming import set_micro_offset
from ghostbreak.project.plocks import LockWrite, apply_locks, get_plock
from ghostbreak.project.preflight import (
    Expectations,
    check_set,
    main as preflight_main,
    snapshot,
)
from ghostbreak.project.samplelocks import get_sample_lock, set_sample_lock
from ghostbreak.rpc import METHODS, RpcServer
from ghostbreak.rpc.errors import INVALID_PARAMS
from test_rpc import _call, _error, _request


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Break:
    hits: tuple[Hit, ...]
    steps: int = 16


def _sine(freq: float, frames: int, amp: float = 0.5) -> np.ndarray:
    t = np.arange(frames, dtype=np.float64) / SAMPLE_RATE
    return amp * np.sin(2.0 * np.pi * freq * t)


def _measured_hz(signal: np.ndarray) -> float:
    cut = len(signal) // 10
    middle = signal[cut : len(signal) - cut]
    rising = np.flatnonzero((middle[:-1] < 0.0) & (middle[1:] >= 0.0))
    assert rising.size > 5
    frac = -middle[rising] / (middle[rising + 1] - middle[rising])
    when = rising + frac
    return (rising.size - 1) * SAMPLE_RATE / (when[-1] - when[0])


def _click(gain: float = 1.0, length: int = 8) -> np.ndarray:
    buf = np.zeros(length, dtype=np.float64)
    buf[0] = gain
    return buf


def _onset_samples(audio: np.ndarray, threshold: float = 0.1) -> list[int]:
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    peaks = np.where(np.abs(mono) >= threshold)[0]
    if len(peaks) == 0:
        return []
    onsets = [int(peaks[0])]
    for sample in peaks[1:]:
        if sample > onsets[-1] + 2:
            onsets.append(int(sample))
    return onsets


def _pool_rows(tmp_path: Path, choices: int = 3) -> tuple[Path, list[dict[str, str]]]:
    pool = tmp_path / "pool"
    rows = []
    for i, label in enumerate(("kick", "snare", "hat", "perc")):
        for j in range(choices):
            path = pool / label / f"{j}" / "hit.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_pcm_wav(path, np.arange(480 + i * 10 + j, dtype=np.int16), 44100)
            rows.append({"class": label, "path": path.relative_to(pool).as_posix()})
    return pool, rows


def _doc_with_locks(
    step_locks: dict[tuple[int, int], dict[str, int]] | None = None,
    *,
    sample_locks: dict[tuple[int, int], int] | None = None,
    length: int = 64,
    bpm: int = 165,
) -> PatternDocument:
    """Build a valid PatternDocument with kick/snare/hat trigs and optional locks."""

    locks_map = step_locks or {}
    slock_map = sample_locks or {}
    raw_hits = {
        0: [1, 9, 17, 25] if length >= 32 else [1, 9],
        1: [5, 13, 21, 29] if length >= 32 else [5, 13],
        2: [1, 3, 5, 7, 9, 11, 13, 15],
    }
    seq = 0
    tracks = []
    for track_idx, steps_list in raw_hits.items():
        steps = []
        for s in steps_list:
            if s > length:
                continue
            steps.append(
                Step(
                    step=s,
                    velocity=110 if track_idx < 2 else 88,
                    seq=seq,
                    sample_lock=slock_map.get((track_idx, s)),
                    locks=locks_map.get((track_idx, s), {}),
                )
            )
            seq += 1
        tracks.append(Track(track_idx, tuple(steps), ("kick", "snare", "hat")[track_idx]))
    return PatternDocument(
        style="test",
        bpm_hint=bpm,
        tracks=tuple(tracks),
        length=length,
        groove=Groove("none"),
        provenance=Provenance(generator="test"),
    )


def _tree(root: Path) -> dict[Path, str]:
    return {p.relative_to(root): sha256(p) for p in root.rglob("*") if p.is_file()}


def _legacy_assemble_bank(
    bpm: int,
    patterns: list[tuple[Hit, ...]],
    track_slots: dict[int, int],
    *,
    micro: list[dict[tuple[int, int], int]] | None = None,
    sample_locks: list[list[tuple[int, int, int]]] | None = None,
) -> bytes:
    """Independent pre-F4 bank assembly using only low-level bank/samplelock primitives."""

    bank = new_bank(bpm, sealed=False)
    for pattern_idx, hits in enumerate(patterns):
        set_four_bar_scale(bank, pattern_idx)
        offsets = micro[pattern_idx] if micro is not None else {}
        for hit in hits:
            if hit.track not in track_slots:
                continue
            set_sample_trig(bank, pattern_idx, hit.track, hit.step)
            if ticks := offsets.get((hit.track, hit.step)):
                set_micro_offset(bank, pattern_idx, hit.track, hit.step, ticks)
            set_amp_volume_plock(
                bank, pattern_idx, hit.track, hit.step, velocity_to_amp_vol(hit.velocity)
            )
        if sample_locks is not None:
            for track, step, slot in sample_locks[pattern_idx]:
                set_sample_lock(bank, pattern_idx, track, step, slot)
    for track, slot in track_slots.items():
        assign_flex(bank, track, slot)
    seal_bank(bank)
    return bytes(bank)


def _stored_kit(app_data: Path, kit_id: str, seed_offset: int = 0) -> Any:
    folder = app_data / "kits" / kit_id
    (folder / "samples").mkdir(parents=True, exist_ok=True)
    roles = ("kick", "snare", "hat", "perc")
    for idx, role in enumerate(roles):
        write_pcm_wav(
            folder / "samples" / f"{role}.wav",
            np.arange(480 + seed_offset * 30 + idx * 7, dtype=np.int16),
            44100,
        )
    (folder / "kit.json").write_text(
        json.dumps(
            {
                "name": kit_id.upper(),
                "samples": {r: {"path": f"samples/{r}.wav"} for r in roles},
            }
        ),
        encoding="utf-8",
    )
    return load_stored_kit(folder)


# ---------------------------------------------------------------------------
# F4-B: Unified lock writer & byte-identical bank output
# ---------------------------------------------------------------------------


class TestUnifiedLockWriter:
    def test_resolve_allowed_locks_default_and_tokens(self) -> None:
        assert resolve_allowed_locks() == DEFAULT_ALLOWED_LOCKS == frozenset({15, 31})
        assert resolve_allowed_locks(KNOWN) == frozenset({31})
        assert resolve_allowed_locks("known") == frozenset({31})
        assert resolve_allowed_locks(INFERRED) == frozenset(range(17))
        assert resolve_allowed_locks(UNKNOWN) == frozenset(range(17, 31))
        assert resolve_allowed_locks(["vol", "sample_lock", "ptch", 14]) == frozenset(
            {0, 14, 15, 31}
        )
        assert resolve_allowed_locks(0) == frozenset({0})
        for bad in ("nope", -1, 32, ["vol", "bogus"]):
            with pytest.raises(ValueError):
                resolve_allowed_locks(bad)  # type: ignore[arg-type]
        for bad_type in (True, 1.5, [True]):
            with pytest.raises(TypeError):
                resolve_allowed_locks(bad_type)  # type: ignore[arg-type]

    def test_apply_locks_writes_pattern_document_vol_and_sample_lock_by_default(self) -> None:
        doc = _doc_with_locks(sample_locks={(1, 5): 2, (2, 3): 3})
        bank = new_bank(165, sealed=False)
        expected = bank.copy()
        for track in doc.tracks:
            for step in track.steps:
                set_sample_trig(bank, 0, track.index, step.step)
                set_sample_trig(expected, 0, track.index, step.step)
                set_amp_volume_plock(
                    expected, 0, track.index, step.step, velocity_to_amp_vol(step.velocity)
                )
                if step.sample_lock is not None:
                    set_sample_lock(expected, 0, track.index, step.step, step.sample_lock)

        result = apply_locks(bank, 0, doc)
        assert bank == expected
        assert result.indices == frozenset({AMP_VOL_INDEX, SAMPLE_LOCK_INDEX})
        assert result.preview_only_indices == frozenset({AMP_VOL_INDEX})
        assert get_sample_lock(bank, 0, 1, 5) == 2
        assert get_sample_lock(bank, 0, 2, 3) == 3

    def test_apply_locks_rejects_inferred_and_unknown_by_default_atomically(self) -> None:
        doc = _doc_with_locks({(0, 1): {"ptch": 72}, (1, 5): {"fx1_a": 40}})
        bank = new_bank(165, sealed=False)
        for track in doc.tracks:
            for step in track.steps:
                set_sample_trig(bank, 0, track.index, step.step)
        before = bank.copy()

        with pytest.raises(ValueError, match="ptch.*inferred.*preview-only"):
            apply_locks(bank, 0, doc)
        assert bank == before  # Atomic: no byte written on failure.

        with pytest.raises(ValueError, match="fx1_a.*unknown.*preview-only"):
            apply_locks(bank, 0, doc, allow=[KNOWN, INFERRED])
        assert bank == before

    def test_apply_locks_writes_inferred_and_unknown_when_allowed(self) -> None:
        doc = _doc_with_locks(
            {
                (0, 1): {"ptch": 76, "atk": 12, "hold": 16, "rel": 32},
                (1, 5): {"rtrg": 3, "rtim": 40, "fx1_a": 80},
                (2, 1): {"vol": 50},
            },
            sample_locks={(0, 9): 2},
        )
        bank = new_bank(165, sealed=False)
        for track in doc.tracks:
            for step in track.steps:
                set_sample_trig(bank, 0, track.index, step.step)

        result = apply_locks(bank, 0, doc, allow=[KNOWN, INFERRED, UNKNOWN])
        assert get_plock(bank, 0, 0, 1, 0) == 76
        assert get_plock(bank, 0, 0, 1, 12) == 12
        assert get_plock(bank, 0, 0, 1, 13) == 16
        assert get_plock(bank, 0, 0, 1, 14) == 32
        assert get_plock(bank, 0, 1, 5, 4) == 3
        assert get_plock(bank, 0, 1, 5, 5) == 40
        assert get_plock(bank, 0, 1, 5, 18) == 80
        assert get_plock(bank, 0, 2, 1, 15) == 50  # Explicit vol overrides velocity.
        assert get_sample_lock(bank, 0, 0, 9) == 2
        assert {0, 4, 5, 12, 13, 14, 15, 18, 31} == result.indices
        assert result.preview_only_indices == result.indices - {SAMPLE_LOCK_INDEX}

    def test_apply_locks_refuses_static_slot_and_sample_lock_in_locks_dict(self) -> None:
        bank = new_bank(165, sealed=False)
        set_sample_trig(bank, 0, 0, 1)
        before = bank.copy()

        with pytest.raises(ValueError, match="no writer support"):
            apply_locks(
                bank,
                0,
                [LockWrite(0, 1, locks={"static_slot": 1})],
                allow=[KNOWN, INFERRED, UNKNOWN],
            )
        with pytest.raises(ValueError, match="Step.sample_lock"):
            apply_locks(
                bank,
                0,
                [LockWrite(0, 1, locks={"sample_lock": 2})],
                allow=[KNOWN, INFERRED, UNKNOWN],
            )
        with pytest.raises(ValueError, match="unknown lock key"):
            apply_locks(bank, 0, [LockWrite(0, 1, locks={"bogus": 1})])
        assert bank == before

    def test_apply_locks_known_only_refuses_vol(self) -> None:
        bank = new_bank(165, sealed=False)
        set_sample_trig(bank, 0, 0, 1)
        with pytest.raises(ValueError, match="vol.*inferred.*preview-only"):
            apply_locks(bank, 0, [LockWrite(0, 1, velocity=100)], allow=KNOWN)
        result = apply_locks(
            bank, 0, [LockWrite(0, 1, sample_lock=3)], allow=KNOWN, include_velocity=False
        )
        assert result.written == 1
        assert result.preview_only_indices == frozenset()
        assert get_sample_lock(bank, 0, 0, 1) == 3

    def test_apply_locks_rejects_explicit_vol_above_64_atomically(self, tmp_path: Path) -> None:
        bank = new_bank(165, sealed=False)
        set_sample_trig(bank, 0, 0, 1)
        set_sample_trig(bank, 0, 0, 5)
        before = bank.copy()

        for bad_vol in (65, 96, 127):
            with pytest.raises(ValueError, match="lock 'vol' value must be 0 to 64"):
                apply_locks(
                    bank,
                    0,
                    [
                        LockWrite(0, 1, locks={"vol": 40}),
                        LockWrite(0, 5, locks={"vol": bad_vol}),
                    ],
                )
            assert bank == before  # Atomic: earlier valid lock not written either.

        # Boundary values 0 and 64 are accepted and pass preflight.
        result = apply_locks(
            bank,
            0,
            [
                LockWrite(0, 1, locks={"vol": 0}),
                LockWrite(0, 5, locks={"vol": 64}),
            ],
        )
        assert result.written == 2
        assert get_plock(bank, 0, 0, 1, AMP_VOL_INDEX) == 0
        assert get_plock(bank, 0, 0, 5, AMP_VOL_INDEX) == 64

        card = tmp_path / "card"
        card.mkdir()
        bad_doc = _doc_with_locks({(0, 1): {"vol": 65}})
        with pytest.raises(ValueError, match="lock 'vol' value must be 0 to 64"):
            export_project([bad_doc], card, "BADVOL", "PROJ")
        assert not (card / "BADVOL").exists()

    def test_bank_output_byte_identical_across_existing_writers(self, tmp_path: Path) -> None:
        """Pin byte-for-byte parity between unified writer and independent legacy assembly."""

        # 1. Milestone break bank (write_break and _break_bank) vs independent legacy assembly.
        hits = four_bar_break()
        legacy_milestone = _legacy_assemble_bank(165, [hits], {0: 1, 1: 2, 2: 3})
        assert _break_bank(165, [hits], {0: 1, 1: 2, 2: 3}) == legacy_milestone

        pool, rows = _pool_rows(tmp_path)
        card = tmp_path / "card"
        card.mkdir()

        s0 = pool / "kick/0/hit.wav"
        s1 = pool / "snare/0/hit.wav"
        s2 = pool / "hat/0/hit.wav"
        m1 = write_break(card, "M1", "BREAK", s0, s1, s2)
        assert (m1.project_dir / "bank01.work").read_bytes() == legacy_milestone

        # 2. Multi-pattern write_bank vs independent legacy assembly.
        bank_a = write_bank(card, "SETA", "BANK", rows, pool, seed=39, count=4)
        breaks_a = generate_bank(39, count=4)
        legacy_bank_a = _legacy_assemble_bank(
            165, [p.hits for p in breaks_a], {0: 1, 1: 2, 2: 3, 3: 4}
        )
        assert (bank_a.project_dir / "bank01.work").read_bytes() == legacy_bank_a

        # 3. Full lockbank vs independent legacy assembly (without calling _break_bank).
        with pytest.warns(UserWarning, match="hardware pending"):
            locked = write_lock_bank(card, "LOCKSET", "BANK", rows, pool, seed=103)
        breaks_lock = generate_bank(103)
        plan_lock = plan_variants(breaks_lock, rows, seed=103)
        lock_entries = [
            [
                (hit.track, hit.step, slot)
                for hit, slot in pat
                if slot != plan_lock.defaults[hit.track]
            ]
            for pat in plan_lock.patterns
        ]
        legacy_lock = _legacy_assemble_bank(
            165,
            [p.hits for p in breaks_lock],
            dict(enumerate(plan_lock.defaults)),
            sample_locks=lock_entries,
        )
        assert (locked.project_dir / "bank01.work").read_bytes() == legacy_lock

        # 4. Multi-kit variant banks (kits=2, variants=True) vs independent legacy assembly.
        with pytest.warns(UserWarning, match="hardware pending"):
            multi_kit = write_kit_banks(
                card, "MULTIKIT", "BANK", rows, pool, seed=39, count=4, kits=2, variants=True
            )
        kit_breaks = generate_bank(39, count=4)
        kit_plans = plan_kit_banks(kit_breaks, rows, seed=39, kits=2, variants=True)
        for bank_idx, kit_plan in enumerate(kit_plans):
            slot_of = {
                path: kit_plan.slot_start + offset
                for offset, path in enumerate(kit_plan.sources)
            }
            defaults = {
                track: slot_of[path] for track, path in enumerate(kit_plan.defaults)
            }
            bank_sample_locks: list[list[tuple[int, int, int]]] = []
            for brk in kit_breaks:
                hats = 0
                percs = 0
                pat_locks: list[tuple[int, int, int]] = []
                for hit in brk.hits:
                    if hit.track >= len(kit_plan.defaults):
                        continue
                    if hit.track == 2:
                        hats += 1
                    if hit.track == 3:
                        percs += 1
                    chosen = kit_plan.defaults[hit.track]
                    if hit.track == 1 and hit.velocity <= 54 and "ghost_snare" in kit_plan.variant_sources:
                        chosen = kit_plan.variant_sources["ghost_snare"]
                    elif hit.track == 2 and hats % 2 == 0 and "alt_hat" in kit_plan.variant_sources:
                        chosen = kit_plan.variant_sources["alt_hat"]
                    elif hit.track == 3 and percs % 2 == 0 and "second_perc" in kit_plan.variant_sources:
                        chosen = kit_plan.variant_sources["second_perc"]
                    locked_slot = slot_of[chosen]
                    if locked_slot != defaults[hit.track]:
                        pat_locks.append((hit.track, hit.step, locked_slot))
                bank_sample_locks.append(pat_locks)
            legacy_kit_bank = _legacy_assemble_bank(
                165,
                [p.hits for p in kit_breaks],
                defaults,
                sample_locks=bank_sample_locks,
            )
            actual = (multi_kit.project_dir / f"bank{bank_idx + 1:02d}.work").read_bytes()
            assert actual == legacy_kit_bank

        # 5. Multi-kit custom bank (write_custom_bank with sample locks + micro-timing)
        #    vs independent legacy assembly.
        app_data = tmp_path / "appdata"
        kit_one = _stored_kit(app_data, "kit-one", seed_offset=0)
        kit_two = _stored_kit(app_data, "kit-two", seed_offset=1)
        doc1 = PatternDocument.from_break(
            breaks_a[0],
            offsets={(0, breaks_a[0].hits[0].step): 3},
        )
        doc2 = PatternDocument.from_break(breaks_a[1])
        custom_plan = plan_custom_bank(
            [BankEntry(doc1, kit_one), BankEntry(doc2, kit_two)],
            bpm=165,
            micro_timing=True,
        )
        assert custom_plan.ready
        custom_res = write_custom_bank(custom_plan, card, "CUSTOMPARITY", "BANK")
        slot_of_custom = {
            src.path: slot for slot, src in enumerate(custom_plan.sources, start=1)
        }
        custom_hits = [
            tuple(
                Hit(t.index, s.step, s.velocity)
                for t in entry.pattern.tracks
                for s in t.steps
            )
            for entry in custom_plan.entries
        ]
        used_custom_tracks = {h.track for pat_hits in custom_hits for h in pat_hits}
        custom_defaults = {
            track: slot_of_custom[path]
            for track, path in kit_one.track_files().items()
            if path in slot_of_custom and track in used_custom_tracks
        }
        custom_slocks = [
            [
                (h.track, h.step, slot_of_custom[entry.kit.track_files()[h.track]])
                for h in pat_hits
                if slot_of_custom[entry.kit.track_files()[h.track]] != custom_defaults[h.track]
            ]
            for entry, pat_hits in zip(custom_plan.entries, custom_hits, strict=True)
        ]
        legacy_custom = _legacy_assemble_bank(
            165,
            custom_hits,
            custom_defaults,
            micro=[doc1.offsets(), doc2.offsets()],
            sample_locks=custom_slocks,
        )
        assert (custom_res.written.project_dir / "bank01.work").read_bytes() == legacy_custom


# ---------------------------------------------------------------------------
# F4-C: Registry-driven preflight._check_locks
# ---------------------------------------------------------------------------


class TestRegistryDrivenPreflight:
    def _write_custom_lock_set(
        self, tmp_path: Path, step_locks: dict[tuple[int, int], dict[str, int]], allow: Any
    ) -> tuple[Path, Path]:
        card = tmp_path / "card"
        card.mkdir()
        snapshot(card, card / "before.json")
        doc = _doc_with_locks(step_locks)
        exported = export_project([doc], card, "SET", "PROJ", allow_locks=allow)
        snapshot(card, card / "after.json")
        return card, exported.written.set_dir

    def test_default_preflight_rejects_inferred_and_unknown_locks(self, tmp_path: Path) -> None:
        card, set_dir = self._write_custom_lock_set(
            tmp_path,
            {(0, 1): {"ptch": 72, "rel": 30}},
            allow=["vol", "sample_lock", "ptch", "rel"],
        )

        default_report = check_set(
            set_dir,
            parent_listing_before=card / "before.json",
            parent_listing_after=card / "after.json",
            expect=Expectations(patterns=1, bpm=165, custom=True),
        )
        assert not default_report.passed
        assert any("unexpected additional p-lock" in err for err in default_report.project)
        assert any("ptch" in err and "preview-only" in err for err in default_report.project)

        opted_in = check_set(
            set_dir,
            parent_listing_before=card / "before.json",
            parent_listing_after=card / "after.json",
            expect=Expectations(
                patterns=1,
                bpm=165,
                custom=True,
                allowed_locks=["vol", "sample_lock", "ptch", "rel"],
            ),
        )
        assert opted_in.passed, opted_in.project
        assert opted_in.observed_locks == {0, 14, 15}
        assert opted_in.preview_only_locks == (0, 14, 15)

    def test_preflight_rejects_out_of_range_allowed_lock_value(self, tmp_path: Path) -> None:
        card, set_dir = self._write_custom_lock_set(
            tmp_path,
            {(0, 1): {"ptch": 72}},
            allow=["vol", "sample_lock", "ptch"],
        )
        bank_path = set_dir / "PROJ" / "bank01.work"
        data = bytearray(bank_path.read_bytes())
        # Write invalid raw value 128 (outside 0-127, not 0xFF) at index 0.
        data[22 + 8 + PLOCK_BASE + 0] = 128
        seal_bank(data)
        bank_path.write_bytes(data)

        report = check_set(
            set_dir,
            parent_listing_before=card / "before.json",
            parent_listing_after=card / "after.json",
            expect=Expectations(
                patterns=1, bpm=165, custom=True, allowed_locks=["vol", "sample_lock", "ptch"]
            ),
        )
        assert not report.passed
        assert any("outside 0–127" in err for err in report.project)

    def test_preflight_cli_allow_locks_option(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        card, set_dir = self._write_custom_lock_set(
            tmp_path,
            {(0, 1): {"ptch": 72, "rel": 30}},
            allow=["vol", "sample_lock", "ptch", "rel"],
        )
        base_args = [
            str(set_dir),
            "--parent-listing-before",
            str(card / "before.json"),
            "--parent-listing-after",
            str(card / "after.json"),
            "--custom",
        ]
        assert preflight_main(base_args) == 1
        assert "FAIL 2" in capsys.readouterr().out

        assert preflight_main([*base_args, "--allow-locks", "vol,sample_lock,ptch,rel"]) == 0
        assert "PASS 2" in capsys.readouterr().out

    def test_default_preflight_rejects_disallowed_locks_on_milestone_bank(
        self, tmp_path: Path
    ) -> None:
        pool, _ = _pool_rows(tmp_path, choices=1)
        card = tmp_path / "card"
        card.mkdir()
        snapshot(card, card / "before.json")
        written = write_break(
            card,
            "M1",
            "BREAK",
            pool / "kick/0/hit.wav",
            pool / "snare/0/hit.wav",
            pool / "hat/0/hit.wav",
        )
        snapshot(card, card / "after.json")

        # Inject inferred PTCH (index 0) and unknown FX1_A (index 18) on step 1, reseal.
        bank_path = written.project_dir / "bank01.work"
        data = bytearray(bank_path.read_bytes())
        data[22 + 8 + PLOCK_BASE + 0] = 72
        data[22 + 8 + PLOCK_BASE + 18] = 40
        seal_bank(data)
        bank_path.write_bytes(data)

        # Both default Expectations() and explicit [15, 31] must reject.
        for expect in (
            Expectations(),
            Expectations(allowed_locks=[15, 31]),
        ):
            report = check_set(
                written.set_dir,
                parent_listing_before=card / "before.json",
                parent_listing_after=card / "after.json",
                expect=expect,
            )
            assert not report.passed
            assert any("unexpected additional p-lock" in err and "ptch" in err for err in report.project)

        # Legacy non-generated bank without VOL locks still passes when no disallowed lock exists,
        # but fails if an unauthorized lock byte is present.
        bank = new_bank(124, sealed=False)
        set_pattern_scale(bank, 0, length=32)
        for track in range(3):
            assign_flex(bank, track, track + 1)
            set_sample_trig(bank, 0, track, 32)
        seal_bank(bank)
        card2 = tmp_path / "card2"
        card2.mkdir()
        snapshot(card2, card2 / "before.json")
        written2 = write_break(
            card2,
            "M2",
            "BREAK",
            pool / "kick/0/hit.wav",
            pool / "snare/0/hit.wav",
            pool / "hat/0/hit.wav",
            bpm=124,
        )
        (written2.project_dir / "bank01.work").write_bytes(bank)
        snapshot(card2, card2 / "after.json")
        ok = check_set(
            written2.set_dir,
            parent_listing_before=card2 / "before.json",
            parent_listing_after=card2 / "after.json",
            expect=Expectations(steps=32, bpm=124),
        )
        assert ok.passed, ok.project

        # Adding an unauthorized PTCH lock on step 32 must be rejected even without VOL.
        bank[22 + 8 + PLOCK_BASE + 31 * 32 + 0] = 72
        seal_bank(bank)
        (written2.project_dir / "bank01.work").write_bytes(bank)
        rejected = check_set(
            written2.set_dir,
            parent_listing_before=card2 / "before.json",
            parent_listing_after=card2 / "after.json",
            expect=Expectations(steps=32, bpm=124),
        )
        assert not rejected.passed
        assert any("ptch" in err for err in rejected.project)


# ---------------------------------------------------------------------------
# F4-F: Preview-only renderer approximations (PTCH, AHR, retrig)
# ---------------------------------------------------------------------------


class TestRendererLockApproximations:
    def test_ptch_approximation_identity_and_octave_shifts(self) -> None:
        assert ptch_to_semitones_approximate(64) == 0.0
        assert ptch_to_semitones_approximate(0) == pytest.approx(-12.0)
        assert ptch_to_semitones_approximate(127) == pytest.approx(12.0)

        tone = np.column_stack((_sine(440.0, SAMPLE_RATE // 2), _sine(440.0, SAMPLE_RATE // 2)))
        assert apply_ptch_approximate(tone, 64) is tone

        up = apply_ptch_approximate(tone, 127)
        assert up.shape[0] == tone.shape[0] // 2
        assert _measured_hz(up[:, 0]) == pytest.approx(880.0, rel=1e-3)

        down = apply_ptch_approximate(tone, 0)
        assert down.shape[0] == tone.shape[0] * 2
        assert _measured_hz(down[:, 0]) == pytest.approx(220.0, rel=1e-3)

    def test_ahr_envelope_approximation_behaviour(self) -> None:
        step_frames = step_duration_s(120.0) * SAMPLE_RATE
        frames = SAMPLE_RATE
        ones = np.ones((frames, 2), dtype=np.float64)

        # Default (atk=0, hold=127, rel=127) is exact identity.
        assert apply_ahr_approximate(ones, atk=0, hold=127, rel=127, step_frames=step_frames) is ones

        # Attack softens the onset monotonically from 0.
        atk_env = ahr_envelope_approximate(frames, atk=32, step_frames=step_frames)
        assert atk_env[0] == 0.0
        assert atk_env[10] < atk_env[500] < atk_env[-1] == 1.0

        # Locking REL alone (without HOLD) decays and trims the tail cleanly.
        short = apply_ahr_approximate(ones, rel=16, step_frames=step_frames)
        assert short.shape[0] < frames // 4
        assert short[0, 0] == pytest.approx(1.0)
        assert short[-1, 0] < 0.02

        # Adding HOLD sustains full level before release begins.
        held = apply_ahr_approximate(ones, hold=8, rel=16, step_frames=step_frames)
        assert held.shape[0] > short.shape[0]
        hold_frames = int(round((8 / 126.0) * 16.0 * step_frames))
        assert held[hold_frames - 1, 0] == pytest.approx(1.0)

    def test_retrig_approximation_timing_and_caps(self) -> None:
        step_frames = step_duration_s(120.0) * SAMPLE_RATE
        assert rtim_to_steps_approximate(79) == pytest.approx(1.0)
        assert rtim_to_steps_approximate(0) == pytest.approx(1.0 / 16.0)
        assert rtim_to_steps_approximate(127) == pytest.approx(8.0)

        assert retrig_offsets_approximate(rtrg=0, rtim=40, step_frames=step_frames) == (0,)
        offsets = retrig_offsets_approximate(rtrg=3, rtim=79, step_frames=step_frames)
        assert len(offsets) == 4
        assert offsets[1] == int(round(step_frames))
        # Bounded repeat cap.
        capped = retrig_offsets_approximate(rtrg=127, rtim=0, step_frames=step_frames)
        assert len(capped) == MAX_RETRIG_REPEATS + 1

        # In render(), retrigs emit extra clicks and stop before the next primary hit.
        brk = _Break(hits=(Hit(0, 1, 127), Hit(0, 3, 127)), steps=8)
        audio = render(
            brk,
            {0: _click(1.0)},
            120.0,
            locks={(0, 1): {"rtrg": 6, "rtim": 59}},  # ~0.5 step spacing; stopped by step 3
        )
        onsets = _onset_samples(audio)
        step3_onset = int(round(2 * step_frames))
        first_loop_before_step3 = [o for o in onsets if o < step3_onset]
        # Initial hit at 0 plus retrigs fitting strictly before step 3.
        assert len(first_loop_before_step3) >= 3
        assert step3_onset in onsets

    def test_retrig_cumulative_rounding_excludes_exact_boundary(self) -> None:
        # At 120 BPM, step_frames = 5512.5. Rounding interval first gave 2*5512 = 11024
        # instead of 11025, leaking an unintended hit 1 frame before step 3.
        step_frames = step_duration_s(120.0) * SAMPLE_RATE
        assert step_frames == pytest.approx(5512.5)
        assert retrig_offsets_approximate(rtrg=2, rtim=79, step_frames=step_frames) == (
            0,
            5512,
            11025,
        )

        # Primary hits on steps 1 and 3: retrig #2 lands on 11025 == step 3 onset and is excluded.
        brk = _Break(hits=(Hit(0, 1, 127), Hit(0, 3, 127)), steps=4)
        audio = render(
            brk,
            {0: _click(1.0)},
            120.0,
            locks={(0, 1): {"rtrg": 2, "rtim": 79}},
        )
        loop0 = [o for o in _onset_samples(audio) if o < int(round(4 * step_frames))]
        assert loop0 == [0, 5512, 11025]
        assert 11024 not in loop0

        # Odd-step parity: primary hits on steps 2 (5512) and 4 (16538) must exclude 16537/16538.
        brk_even = _Break(hits=(Hit(0, 2, 127), Hit(0, 4, 127)), steps=4)
        audio_even = render(
            brk_even,
            {0: _click(1.0)},
            120.0,
            locks={(0, 2): {"rtrg": 2, "rtim": 79}},
        )
        loop0_even = [o for o in _onset_samples(audio_even) if o < int(round(4 * step_frames))]
        assert loop0_even == [5512, 11025, 16538]
        assert 16537 not in loop0_even

        # 176 BPM, 32 steps, steps 22 & 23, rtrg=1 rtim=79 on step 22:
        # repeat lands mathematically on step 23 (82687.5 vs 82687.49999999999) and must not leak 82687.
        step_frames_176 = step_duration_s(176.0) * SAMPLE_RATE
        loop_frames_176 = int(round(32 * step_frames_176))
        brk_176 = _Break(hits=(Hit(0, 22, 127), Hit(0, 23, 127)), steps=32)
        audio_176 = render(
            brk_176,
            {0: _click(1.0)},
            176.0,
            locks={(0, 22): {"rtrg": 1, "rtim": 79}},
        )
        onsets_176 = _onset_samples(audio_176)
        loop0_176 = [o for o in onsets_176 if o < loop_frames_176]
        assert loop0_176 == [78929, 82688]
        assert 82687 not in loop0_176
        assert onsets_176 == [78929, 82688, loop_frames_176 + 78929, loop_frames_176 + 82688]

        # Same exact musical boundary at the end of a 22-step loop (step 22 + 1 step == loop end).
        loop_frames_22 = int(round(22 * step_frames_176))
        brk_end = _Break(hits=(Hit(0, 22, 127),), steps=22)
        audio_end = render(
            brk_end,
            {0: _click(1.0)},
            176.0,
            locks={(0, 22): {"rtrg": 1, "rtim": 79}},
        )
        onsets_end = _onset_samples(audio_end)
        assert onsets_end == [78929, loop_frames_22 + 78929]

    def test_unlocked_render_preserves_legacy_loop_relative_rounding(self) -> None:
        # 2-step pattern at 120 BPM has odd loop_frames = 11025 and step_frames = 5512.5.
        # Loop-relative rounding gives 5512 in loop 0 and 11025 + 5512 = 16537 in loop 1
        # (whereas absolute rounding would tie-to-even to 16538).
        brk = _Break(hits=(Hit(0, 2, 127),), steps=2)
        audio = render(brk, {0: _click(1.0)}, 120.0)
        assert _onset_samples(audio) == [5512, 16537]

    def test_oversized_repitched_voice_reused_and_prefix_resampled_exactly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        render_mod = importlib.import_module("ghostbreak.audition.render")

        # 60-second stereo voice with ptch=0 produces an 84,672,000-byte array (> 64 MiB cache).
        # 64 hits x 16 (1 primary + 15 retrigs) x 2 loops = 2,048 events must only repitch once.
        sixty_sec = np.zeros((60 * SAMPLE_RATE, 2), dtype=np.float64)
        hits_64 = tuple(Hit(0, s, 100) for s in range(1, 65))
        locks_64 = {(0, s): {"ptch": 0, "rtrg": 15, "rtim": 0} for s in range(1, 65)}

        calls = 0

        def _fake_ptch(voice: np.ndarray, ptch: int) -> np.ndarray:
            nonlocal calls
            calls += 1
            return np.zeros((voice.shape[0] * 2, 2), dtype=np.float64)

        monkeypatch.setattr(render_mod, "apply_ptch_approximate", _fake_ptch)
        out = render(_Break(hits=hits_64, steps=64), {0: sixty_sec}, 165.0, locks=locks_64)
        assert calls == 1
        assert out.shape[0] > 60 * SAMPLE_RATE

        # Audible-interval prefix resampling must be bit-identical to full-voice resampling
        # while only passing the needed input prefix to apply_ptch_approximate.
        monkeypatch.undo()
        two_sec = np.column_stack(
            (_sine(220.0, SAMPLE_RATE * 2, amp=0.5), _sine(330.0, SAMPLE_RATE * 2, amp=0.5))
        )
        full_repitched = apply_ptch_approximate(two_sec, 0)
        observed_in_lengths: list[int] = []
        orig_apply = render_mod.apply_ptch_approximate

        def _spy_ptch(voice: np.ndarray, ptch: int) -> np.ndarray:
            observed_in_lengths.append(int(voice.shape[0]))
            return orig_apply(voice, ptch)

        monkeypatch.setattr(render_mod, "apply_ptch_approximate", _spy_ptch)
        # Step 1 has ptch=0 and is cut by unlocked step 2, so only ~1 step + 2 ms fade is audible.
        brk_cut = _Break(hits=(Hit(0, 1, 127), Hit(0, 2, 127)), steps=4)
        rendered_prefix = render(
            brk_cut, {0: two_sec}, 120.0, locks={(0, 1): {"ptch": 0}}
        )
        assert len(observed_in_lengths) == 1
        assert observed_in_lengths[0] < two_sec.shape[0] // 10

        # Compare sample-for-sample against forcing full-voice resampling.
        monkeypatch.setattr(
            render_mod, "apply_ptch_approximate", lambda _v, _p: full_repitched
        )
        rendered_full = render(
            brk_cut, {0: two_sec}, 120.0, locks={(0, 1): {"ptch": 0}}
        )
        assert np.array_equal(rendered_prefix, rendered_full)

    def test_alternating_oversized_pitches_bound_repitch_calls_and_match_chronological(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        render_mod = importlib.import_module("ghostbreak.audition.render")

        # 47.5s voice at 120 BPM with 64 steps alternating PTCH 0 / PTCH 1:
        # previously ptch=0 (~63.93 MiB) + ptch=1 (~89 KiB) exceeded the 64 MiB
        # LRU budget and evicted each other on every alternating step (64 full
        # repitches across 2 loops). Grouping by pitch must repitch each distinct
        # pitch at most once regardless of event ordering.
        voice_47_5s = np.zeros((int(47.5 * SAMPLE_RATE), 2), dtype=np.float64)
        hits_64 = tuple(Hit(0, s, 110) for s in range(1, 65))
        locks_alt = {(0, s): {"ptch": s % 2} for s in range(1, 65)}

        calls_by_ptch: dict[int, int] = {}

        def _counting_ptch(voice: np.ndarray, ptch: int) -> np.ndarray:
            calls_by_ptch[ptch] = calls_by_ptch.get(ptch, 0) + 1
            out_frames = render_mod._ptch_output_frames(int(voice.shape[0]), ptch)
            return np.zeros((out_frames, 2), dtype=np.float64)

        monkeypatch.setattr(render_mod, "apply_ptch_approximate", _counting_ptch)
        out = render(
            _Break(hits=hits_64, steps=64), {0: voice_47_5s}, 120.0, locks=locks_alt
        )
        assert calls_by_ptch == {0: 1, 1: 1}
        assert out.shape[0] > voice_47_5s.shape[0]

        # Also verify two genuinely oversized (> 64 MiB each) alternating pitches
        # only repitch once per distinct pitch.
        calls_by_ptch.clear()
        voice_60s = np.zeros((60 * SAMPLE_RATE, 2), dtype=np.float64)
        locks_alt_retrigs = {
            (0, s): {"ptch": s % 2, "rtrg": 3, "rtim": 0} for s in range(1, 65)
        }
        render(
            _Break(hits=hits_64, steps=64),
            {0: voice_60s},
            120.0,
            locks=locks_alt_retrigs,
        )
        assert calls_by_ptch == {0: 1, 1: 1}

        # Verify bit-identical float64 output against an independent chronological
        # reference when multiple tracks overlap and alternating pitches overlap
        # inside 2 ms cut fade tails, including both normal tempo and ultra-tight
        # retrigs with 3+ simultaneous overlaps (exercising head_end >= tail_start).
        monkeypatch.undo()
        t_frames = SAMPLE_RATE // 2
        v0 = np.column_stack(
            (_sine(210.0, t_frames, amp=0.4), _sine(315.0, t_frames, amp=0.35))
        )
        v1 = np.column_stack(
            (_sine(430.0, t_frames, amp=0.3), _sine(520.0, t_frames, amp=0.25))
        )
        brk_overlap = _Break(
            hits=(
                Hit(0, 1, 120),
                Hit(0, 2, 115),
                Hit(0, 3, 110),
                Hit(0, 4, 105),
                Hit(1, 1, 120),
                Hit(1, 2, 112),
                Hit(1, 3, 118),
                Hit(1, 4, 108),
            ),
            steps=4,
        )
        locks_overlap = {
            (0, 1): {"ptch": 52, "atk": 12, "rel": 40},
            (0, 2): {"ptch": 76, "rel": 30},
            (0, 3): {"ptch": 52, "rtrg": 2, "rtim": 0},
            (0, 4): {"ptch": 76},
            (1, 1): {"ptch": 48},
            (1, 2): {"ptch": 80, "rtrg": 3, "rtim": 0},
            (1, 3): {"ptch": 48, "atk": 8, "hold": 4, "rel": 24},
            (1, 4): {"ptch": 64},
        }
        fade_n = max(1, int(round(render_mod.FADE_S * SAMPLE_RATE)))
        repitched_ref: dict[tuple[int, int | None], np.ndarray] = {}
        for trk, voice in ((0, v0), (1, v1)):
            repitched_ref[(trk, None)] = voice
            for p in (48, 52, 76, 80):
                repitched_ref[(trk, p)] = apply_ptch_approximate(voice, p)

        for test_tempo in (120.0, 960.0):
            grouped_out = render(
                brk_overlap, {0: v0, 1: v1}, test_tempo, locks=locks_overlap
            )

            # Build independent chronological reference mix using exact event order.
            step_frames = step_duration_s(test_tempo) * SAMPLE_RATE
            loop_frames = int(round(4 * step_frames))
            ref_mix = np.zeros_like(grouped_out)
            for trk in (0, 1):
                trk_events: list[
                    tuple[int, float, int | None, int | None, int | None, int | None]
                ] = []
                for loop in range(render_mod.LOOPS):
                    loop_origin = loop * loop_frames
                    loop_end = loop_origin + loop_frames
                    loop_end_ticks = (loop + 1) * 4 * 24
                    primaries: list[tuple[int, int, int, int, float, dict[str, int]]] = []
                    for h in brk_overlap.hits:
                        if h.track != trk:
                            continue
                        onset = loop_origin + int(round((h.step - 1) * step_frames))
                        p_ticks = (loop * 4 + (h.step - 1)) * 24
                        gain = render_mod.velocity_to_gain_approximate(h.velocity)
                        primaries.append(
                            (
                                onset,
                                p_ticks,
                                loop_end,
                                loop_end_ticks,
                                gain,
                                locks_overlap.get((trk, h.step), {}),
                            )
                        )
                    primaries.sort(key=lambda item: item[0])
                    for idx, (onset, p_ticks, l_end, l_end_ticks, gain, sl) in enumerate(
                        primaries
                    ):
                        ptch = sl.get("ptch")
                        if ptch == 64:
                            ptch = None
                        atk, hold, rel = sl.get("atk"), sl.get("hold"), sl.get("rel")
                        trk_events.append((onset, gain, ptch, atk, hold, rel))
                        if "rtrg" in sl or "rtim" in sl:
                            cands = render_mod._retrig_repeat_candidates(
                                loop_origin=loop_origin,
                                rel_step_base=int(round((onset - loop_origin) / step_frames)),
                                rel_ticks_base=0,
                                primary_ticks=p_ticks,
                                onset=onset,
                                rtrg=sl.get("rtrg"),
                                rtim=sl.get("rtim"),
                                step_frames=step_frames,
                                tick_frames=render_mod.tick_duration_s(test_tempo) * SAMPLE_RATE,
                                ticks_per_step=24,
                            )
                            if idx + 1 < len(primaries):
                                stop_onset = min(l_end, primaries[idx + 1][0])
                                stop_ticks = min(l_end_ticks, primaries[idx + 1][1])
                            else:
                                stop_onset = l_end
                                stop_ticks = l_end_ticks
                            for r_ticks, r_onset in cands:
                                if r_ticks >= stop_ticks or r_onset >= stop_onset:
                                    break
                                trk_events.append((r_onset, gain, ptch, atk, hold, rel))
                trk_events.sort(key=lambda item: item[0])
                for idx, (onset, gain, ptch, atk, hold, rel) in enumerate(trk_events):
                    base = repitched_ref[(trk, ptch)]
                    shaped = apply_ahr_approximate(
                        base, atk=atk, hold=hold, rel=rel, step_frames=step_frames
                    )
                    voice = shaped * gain
                    next_onset = trk_events[idx + 1][0] if idx + 1 < len(trk_events) else None
                    if next_onset is not None and next_onset < onset + voice.shape[0]:
                        cut = next_onset - onset
                        if cut <= 0:
                            continue
                        keep = min(voice.shape[0], cut + fade_n)
                        voice = voice[:keep].copy()
                        voice[cut:keep] *= np.linspace(1.0, 0.0, keep - cut, endpoint=True)[
                            :, None
                        ]
                    end = min(ref_mix.shape[0], onset + voice.shape[0])
                    ref_mix[onset:end] += voice[: end - onset]

            assert np.array_equal(grouped_out, ref_mix)

    def test_stacked_trigs_preserve_per_trig_lock_identity(self) -> None:
        # Earlier vol=0 trig on (0, 1) must not silence a subsequent unlocked trig at (0, 1).
        doc = PatternDocument(
            style="test",
            bpm_hint=120,
            length=4,
            tracks=(
                Track(
                    0,
                    (
                        Step(step=1, velocity=127, seq=0, locks={"vol": 0}),
                        Step(step=1, velocity=127, seq=1),
                    ),
                    "kick",
                ),
            ),
            groove=Groove("none"),
            provenance=Provenance(generator="test"),
        )
        audio = render_pattern_audio(doc, {0: _click(1.0)}, tempo=120.0)
        assert float(audio[0, 0]) == pytest.approx(1.0)

        # Reverse order: unlocked first, then vol=0 second -> later trig cuts and silences step 1.
        doc_silenced = PatternDocument(
            style="test",
            bpm_hint=120,
            length=4,
            tracks=(
                Track(
                    0,
                    (
                        Step(step=1, velocity=127, seq=0),
                        Step(step=1, velocity=127, seq=1, locks={"vol": 0}),
                    ),
                    "kick",
                ),
            ),
            groove=Groove("none"),
            provenance=Provenance(generator="test"),
        )
        silenced = render_pattern_audio(doc_silenced, {0: _click(1.0)}, tempo=120.0)
        assert float(np.max(np.abs(silenced))) == 0.0

    def test_ahr_processing_bounds_memory_for_long_stored_voice(self) -> None:
        # Chunked AHR mixing must match direct apply_ahr_approximate sample-for-sample
        # across chunk boundaries (> 65_536 frames).
        long_voice = np.column_stack(
            (_sine(220.0, SAMPLE_RATE * 2, amp=0.5), _sine(330.0, SAMPLE_RATE * 2, amp=0.5))
        )
        step_frames = step_duration_s(120.0) * SAMPLE_RATE
        brk_single = _Break(hits=(Hit(0, 1, 127),), steps=16)
        rendered = render(
            brk_single,
            {0: long_voice},
            120.0,
            locks={(0, 1): {"atk": 40, "hold": 10, "rel": 50}},
        )
        expected_tail = apply_ahr_approximate(
            long_voice, atk=40, hold=10, rel=50, step_frames=step_frames
        )
        loop_frames = int(round(16 * step_frames))
        np.testing.assert_allclose(
            rendered[loop_frames : loop_frames + expected_tail.shape[0]],
            expected_tail,
            atol=1e-12,
        )

        # Worst-case 60-second voice with 64 distinct attack-locked hits across 2 loops
        # must stay bounded well under 256 MB (previously ~5.4 GB).
        sixty_sec = np.ones((60 * SAMPLE_RATE, 2), dtype=np.float64) * 0.25
        hits_64 = tuple(Hit(0, s, 100) for s in range(1, 65))
        locks_64 = {(0, s): {"atk": s} for s in range(1, 65)}
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            out = render(_Break(hits=hits_64, steps=64), {0: sixty_sec}, 165.0, locks=locks_64)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert out.shape[0] > 60 * SAMPLE_RATE
        # Output mix itself is ~60 MB; peak traced allocation must stay well below 256 MB.
        assert peak < 256 * 1024 * 1024

    def test_unlocked_render_is_bit_identical_and_locked_is_flagged_preview_only(
        self, tmp_path: Path
    ) -> None:
        base_doc = _doc_with_locks(length=16, bpm=140)
        locked_doc = _doc_with_locks(
            {
                (0, 1): {"ptch": 76, "rel": 24},
                (1, 5): {"atk": 16, "hold": 8, "rel": 32},
                (2, 1): {"rtrg": 2, "rtim": 40, "fx1_a": 50},
            },
            length=16,
            bpm=140,
        )
        base_res = render_pattern(base_doc, cache_dir=tmp_path)
        assert base_res.preview_only is False
        assert "preview_only" not in base_res.to_dict()

        locked_res = render_pattern(locked_doc, cache_dir=tmp_path)
        assert locked_res.preview_only is True
        assert locked_res.sha256 != base_res.sha256
        payload = locked_res.to_dict()
        assert payload["preview_only"] is True
        assert payload["preview_only_locks"] == ["atk", "hold", "ptch", "rel", "rtim", "rtrg"]
        assert payload["ignored_locks"] == ["fx1_a"]
        assert payload["preview_only_note"] == LOCK_APPROXIMATION_NOTE
        assert "vol" in RENDERER_PREVIEW_LOCKS
        assert set(PREVIEW_ONLY_LOCK_KEYS) == set(RENDERER_PREVIEW_LOCKS)

        # Explicit VOL lock is also reported as a preview-only modeled lock.
        vol_doc = _doc_with_locks({(0, 1): {"vol": 40}}, length=16, bpm=140)
        vol_res = render_pattern(vol_doc, cache_dir=tmp_path)
        assert vol_res.preview_only is True
        assert vol_res.preview_only_locks == ("vol",)
        assert vol_res.ignored_locks == ()


# ---------------------------------------------------------------------------
# F4-H: RPC locks.registry, export.project, preflight.run
# ---------------------------------------------------------------------------


class TestFrontier4Rpc:
    def test_locks_registry_marks_inferred_and_unknown_preview_only(self, tmp_path: Path) -> None:
        server = RpcServer(cache_dir=tmp_path / "cache")
        result = _call(server, _request("locks.registry"))["result"]
        assert result == json.loads(json.dumps(lock_registry()))
        assert result["default_allowed"] == [15, 31]
        assert result["renderer_preview_locks"] == list(RENDERER_PREVIEW_LOCKS)
        for lock in result["locks"]:
            if lock["status"] == "known":
                assert lock["preview_only"] is False
                assert lock["index"] == SAMPLE_LOCK_INDEX
            else:
                assert lock["preview_only"] is True

    def test_rpc_targets_public_functions(self) -> None:
        assert METHODS["export.project"].target is export_project
        assert METHODS["preflight.run"].target is check_set

    def test_export_project_and_preflight_run_round_trip(self, tmp_path: Path) -> None:
        card = tmp_path / "card"
        card.mkdir()
        server = RpcServer(
            cache_dir=tmp_path / "cache",
            app_data=tmp_path / "appdata",
            test_card=card,
        )
        doc = _doc_with_locks({(0, 1): {"ptch": 76, "rel": 28}}, length=64, bpm=165)

        # Default allow_locks rejects inferred ptch/rel and creates no folder.
        rejected = _call(
            server,
            _request(
                "export.project",
                {
                    "patterns": [doc.to_dict()],
                    "set_name": "DENIED",
                    "project_name": "PROJ",
                },
            ),
        )
        assert _error(rejected) == INVALID_PARAMS
        assert "preview-only" in rejected["error"]["data"]["detail"]
        assert not (card / "DENIED").exists()

        # Opting in via allow_locks succeeds and marks preview_only locks clearly.
        snapshot(card, card / "before.json")
        exported = _call(
            server,
            _request(
                "export.project",
                {
                    "patterns": [doc.to_dict()],
                    "set_name": "LOCKED",
                    "project_name": "PROJ",
                    "allow_locks": ["vol", "sample_lock", "ptch", "rel"],
                },
            ),
        )["result"]
        snapshot(card, card / "after.json")
        assert exported["exported"] is True
        assert exported["preview_only"] is True
        assert exported["preview_only_locks"] == ["ptch", "rel", "vol"]
        assert any("preview-only" in w for w in exported["warnings"])
        assert exported["preflight"]["listing"] == "passed"
        assert exported["preflight"]["project"] == "passed"
        assert exported["preflight"]["parent"] == "pending"

        # preflight.run with default allow_locks fails on the ptch/rel bytes.
        default_pf = _call(
            server,
            _request(
                "preflight.run",
                {
                    "set_dir": exported["set_dir"],
                    "patterns": 1,
                    "bpm": 165,
                    "custom": True,
                },
            ),
        )["result"]
        assert default_pf["passed"] is False
        assert default_pf["listing_passed"] is True
        assert default_pf["project_passed"] is False
        assert default_pf["parent_passed"] is False
        assert any("unexpected additional p-lock" in e for e in default_pf["project"])

        # preflight.run with matching allow_locks and parent snapshots passes all 3 checks!
        passing_pf = _call(
            server,
            _request(
                "preflight.run",
                {
                    "set_name": "LOCKED",
                    "patterns": 1,
                    "bpm": 165,
                    "custom": True,
                    "allow_locks": ["vol", "sample_lock", "ptch", "rel"],
                    "parent_listing_before": str(card / "before.json"),
                    "parent_listing_after": str(card / "after.json"),
                },
            ),
        )["result"]
        assert passing_pf["passed"] is True
        assert passing_pf["listing_passed"] is True
        assert passing_pf["project_passed"] is True
        assert passing_pf["parent_passed"] is True
        assert passing_pf["preview_only_locks"] == ["ptch", "rel", "vol"]
        assert all(item["preview_only"] for item in passing_pf["observed_locks"])

    def test_rpc_enforces_test_card_boundaries_and_log_hygiene(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Without --test-card both methods refuse.
        bare = RpcServer(cache_dir=tmp_path / "cache")
        doc = _doc_with_locks(length=64, bpm=165)
        assert (
            _error(
                _call(
                    bare,
                    _request(
                        "export.project",
                        {"patterns": [doc.to_dict()], "set_name": "S", "project_name": "P"},
                    ),
                )
            )
            == INVALID_PARAMS
        )
        assert (
            _error(_call(bare, _request("preflight.run", {"set_name": "S"})))
            == INVALID_PARAMS
        )

        card = tmp_path / "card"
        card.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        server = RpcServer(cache_dir=tmp_path / "cache", test_card=card)

        with caplog.at_level(logging.DEBUG, logger="ghostbreak.rpc"):
            # Escape attempts rejected.
            assert (
                _error(
                    _call(
                        server,
                        _request(
                            "export.project",
                            {
                                "patterns": [doc.to_dict()],
                                "set_name": "S",
                                "project_name": "P",
                                "card": str(outside),
                            },
                        ),
                    )
                )
                == INVALID_PARAMS
            )
            assert (
                _error(_call(server, _request("preflight.run", {"set_dir": str(outside)})))
                == INVALID_PARAMS
            )
            # Valid export + preflight logs no host paths.
            ok = _call(
                server,
                _request(
                    "export.project",
                    {"patterns": [doc.to_dict()], "set_name": "SAFE", "project_name": "P"},
                ),
            )["result"]
            assert ok["preview_only"] is False
            pf = _call(
                server,
                _request(
                    "preflight.run",
                    {"set_dir": ok["set_dir"], "patterns": 1, "bpm": 165, "custom": True},
                ),
            )["result"]
            assert pf["listing_passed"] is True
            assert pf["project_passed"] is True

        for record in caplog.records:
            text = json.dumps([record.getMessage(), getattr(record, "rpc", {})])
            assert str(tmp_path) not in text
            assert not is_path_like(record.getMessage())

    def test_export_rejects_unsupported_pattern_semantics_and_warns_on_loss(
        self, tmp_path: Path
    ) -> None:
        card = tmp_path / "card"
        card.mkdir()
        base = _doc_with_locks(length=16, bpm=165)

        def _with_first_step(**changes: Any) -> PatternDocument:
            first_track = base.tracks[0]
            s0 = first_track.steps[0]
            updated = Step(
                step=changes.get("step", s0.step),
                velocity=changes.get("velocity", s0.velocity),
                seq=s0.seq,
                micro_ticks=changes.get("micro_ticks", s0.micro_ticks),
                trig_count=changes.get("trig_count", s0.trig_count),
                sample_lock=changes.get("sample_lock", s0.sample_lock),
                slice=changes.get("slice", s0.slice),
                locks=changes.get("locks", s0.locks),
                trig_condition=changes.get("trig_condition", s0.trig_condition),
            )
            new_tracks = (
                Track(first_track.index, (updated, *first_track.steps[1:]), first_track.name),
                *base.tracks[1:],
            )
            return PatternDocument(
                style=base.style,
                bpm_hint=base.bpm_hint,
                tracks=new_tracks,
                length=base.length,
                groove=base.groove,
                provenance=base.provenance,
            )

        # Rejects trig_count > 1, slice, probability/history conditions, and combinations.
        for label, bad_doc, match in (
            ("COMBINED", _with_first_step(trig_count=3, slice=4, trig_condition="25%"), "trig_count"),
            ("SLICE", _with_first_step(slice=4), "slice"),
            ("PROB", _with_first_step(trig_condition="25%"), "25%"),
            ("HIST", _with_first_step(trig_condition="1:2"), "1:2"),
        ):
            with pytest.raises(ValueError, match=match):
                export_project([bad_doc], card, label, "PROJ")
            assert not (card / label).exists()

        # FILL / !FILL flattening and omitted unvoiced tracks produce explicit warnings.
        fill_step = Step(step=16, velocity=100, seq=len(base.tracks[0].steps) + len(base.tracks[1].steps) + len(base.tracks[2].steps), trig_condition="FILL")
        unvoiced_step = Step(step=1, velocity=100, seq=fill_step.seq + 1)
        t0 = Track(0, (*base.tracks[0].steps, fill_step), "kick")
        t4 = Track(4, (unvoiced_step,), "aux")
        warn_doc = PatternDocument(
            style=base.style,
            bpm_hint=base.bpm_hint,
            tracks=(t0, base.tracks[1], base.tracks[2], t4),
            length=base.length,
            groove=base.groove,
            provenance=base.provenance,
        )
        exported = export_project(
            [warn_doc],
            card,
            "WARNSET",
            "PROJ",
            kit={"tracks": {"0": "kick", "1": "snare", "2": "closed_hat"}},
        )
        assert any("FILL" in w and "left out" in w for w in exported.warnings)
        assert any("T5" in w and "left out" in w for w in exported.warnings)

    def test_synthetic_export_writes_nothing_outside_card_boundary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        card = tmp_path / "card"
        card.mkdir()
        card_resolved = card.resolve()
        sys_tmp = tmp_path / "systmp"
        sys_tmp.mkdir()
        monkeypatch.setenv("TMPDIR", str(sys_tmp))

        def _forbid_temp(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("export_project must not create temporary files or directories")

        for attr in (
            "TemporaryDirectory",
            "mkdtemp",
            "mkstemp",
            "NamedTemporaryFile",
            "TemporaryFile",
            "SpooledTemporaryFile",
        ):
            monkeypatch.setattr(tempfile, attr, _forbid_temp)

        real_open = builtins.open
        real_io_open = io.open
        real_path_open = Path.open
        real_write_bytes = Path.write_bytes
        real_write_text = Path.write_text
        real_os_open = os.open
        real_mkdir = os.mkdir
        real_makedirs = os.makedirs
        write_open_flags = (
            os.O_WRONLY
            | os.O_RDWR
            | os.O_CREAT
            | os.O_APPEND
            | os.O_TRUNC
        )

        def _assert_inside_card(raw_path: Any, op: str) -> None:
            if isinstance(raw_path, int):
                return
            resolved = Path(os.fsdecode(raw_path)).resolve()
            assert resolved.is_relative_to(card_resolved), (
                f"{op} wrote outside card boundary: {resolved}"
            )

        def _guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if any(ch in mode for ch in ("w", "a", "x", "+")):
                _assert_inside_card(file, f"open({mode!r})")
            return real_open(file, mode, *args, **kwargs)

        def _guarded_io_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if any(ch in mode for ch in ("w", "a", "x", "+")):
                _assert_inside_card(file, f"io.open({mode!r})")
            return real_io_open(file, mode, *args, **kwargs)

        def _guarded_path_open(
            self: Path, mode: str = "r", *args: Any, **kwargs: Any
        ) -> Any:
            if any(ch in mode for ch in ("w", "a", "x", "+")):
                _assert_inside_card(self, f"Path.open({mode!r})")
            return real_path_open(self, mode, *args, **kwargs)

        def _guarded_write_bytes(self: Path, data: Any) -> int:
            _assert_inside_card(self, "Path.write_bytes")
            return real_write_bytes(self, data)

        def _guarded_write_text(
            self: Path, data: str, *args: Any, **kwargs: Any
        ) -> int:
            _assert_inside_card(self, "Path.write_text")
            return real_write_text(self, data, *args, **kwargs)

        def _guarded_os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            if flags & write_open_flags:
                _assert_inside_card(path, "os.open")
            return real_os_open(path, flags, *args, **kwargs)

        def _guarded_mkdir(path: Any, *args: Any, **kwargs: Any) -> None:
            _assert_inside_card(path, "os.mkdir")
            real_mkdir(path, *args, **kwargs)

        def _guarded_makedirs(path: Any, *args: Any, **kwargs: Any) -> None:
            _assert_inside_card(path, "os.makedirs")
            real_makedirs(path, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", _guarded_open)
        monkeypatch.setattr(io, "open", _guarded_io_open)
        monkeypatch.setattr(Path, "open", _guarded_path_open)
        monkeypatch.setattr(Path, "write_bytes", _guarded_write_bytes)
        monkeypatch.setattr(Path, "write_text", _guarded_write_text)
        monkeypatch.setattr(os, "open", _guarded_os_open)
        monkeypatch.setattr(os, "mkdir", _guarded_mkdir)
        monkeypatch.setattr(os, "makedirs", _guarded_makedirs)

        # Verify the containment guards themselves intercept out-of-card writes
        # via io.open, Path.open, Path.write_bytes, Path.write_text, os.open,
        # os.mkdir, and builtins.open.
        with pytest.raises(AssertionError, match="outside card boundary"):
            io.open(sys_tmp / "escape_io.bin", "wb")
        with pytest.raises(AssertionError, match="outside card boundary"):
            (sys_tmp / "escape_path_open.bin").open("wb")
        with pytest.raises(AssertionError, match="outside card boundary"):
            (sys_tmp / "escape_bytes.bin").write_bytes(b"x")
        with pytest.raises(AssertionError, match="outside card boundary"):
            (sys_tmp / "escape_text.txt").write_text("x", encoding="utf-8")
        with pytest.raises(AssertionError, match="outside card boundary"):
            os.open(os.fsencode(sys_tmp / "escape_os.bin"), os.O_CREAT | os.O_WRONLY)
        with pytest.raises(AssertionError, match="outside card boundary"):
            (sys_tmp / "escape_dir").mkdir()
        with pytest.raises(AssertionError, match="outside card boundary"):
            builtins.open(sys_tmp / "escape_open.bin", "wb")
        assert list(sys_tmp.iterdir()) == []

        # Failing validation must touch neither sys_tmp nor card.
        bad_doc = _doc_with_locks({(0, 1): {"ptch": 72}}, length=16, bpm=165)
        with pytest.raises(ValueError, match="preview-only"):
            export_project([bad_doc], card, "FAILSET", "PROJ")
        assert list(sys_tmp.iterdir()) == []
        assert list(card.iterdir()) == []

        # Valid synthetic export writes only inside card/OKSET and nothing in sys_tmp.
        good_doc = _doc_with_locks(length=16, bpm=165)
        exported = export_project([good_doc], card, "OKSET", "PROJ")
        assert list(sys_tmp.iterdir()) == []
        assert list(card.iterdir()) == [card / "OKSET"]
        assert exported.written.set_dir == card / "OKSET"

    def test_preflight_and_export_protect_nested_appdata_library(
        self, tmp_path: Path
    ) -> None:
        card = tmp_path / "card"
        card.mkdir()
        nested_app = card / "appdata"
        (nested_app / "kits" / "k1").mkdir(parents=True)
        (nested_app / "kits" / "k1" / "secret.json").write_text("{}", encoding="utf-8")
        (nested_app / "snap.json").write_text("{}", encoding="utf-8")

        server = RpcServer(
            cache_dir=tmp_path / "cache",
            app_data=nested_app,
            test_card=card,
        )
        doc = _doc_with_locks(length=16, bpm=165)
        ok_export = _call(
            server,
            _request(
                "export.project",
                {"patterns": [doc.to_dict()], "set_name": "VALIDSET", "project_name": "P"},
            ),
        )["result"]
        assert ok_export["exported"] is True

        # Direct set_dir to app_data or its subtree, set_name matching app_data,
        # and snapshot files inside app_data are all rejected.
        for bad_params in (
            {"set_dir": str(nested_app)},
            {"set_dir": str(nested_app / "kits")},
            {"set_name": "appdata"},
            {
                "set_name": "VALIDSET",
                "parent_listing_before": str(nested_app / "snap.json"),
            },
            {
                "set_name": "VALIDSET",
                "parent_listing_after": str(nested_app / "snap.json"),
            },
        ):
            resp = _call(server, _request("preflight.run", bad_params))
            assert _error(resp) == INVALID_PARAMS

        # A folder containing nested app_data is also rejected so inventory never walks into it.
        wrapper = card / "wrap"
        deep_app = wrapper / "lib"
        deep_app.mkdir(parents=True)
        server_deep = RpcServer(
            cache_dir=tmp_path / "cache",
            app_data=deep_app,
            test_card=card,
        )
        assert (
            _error(_call(server_deep, _request("preflight.run", {"set_dir": str(wrapper)})))
            == INVALID_PARAMS
        )
        assert (
            _error(_call(server_deep, _request("preflight.run", {"set_name": "wrap"})))
            == INVALID_PARAMS
        )

        # export.project targeting a not-yet-existing app_data folder is also refused.
        future_app = card / "future_lib"
        server_future = RpcServer(
            cache_dir=tmp_path / "cache",
            app_data=future_app,
            test_card=card,
        )
        assert (
            _error(
                _call(
                    server_future,
                    _request(
                        "export.project",
                        {
                            "patterns": [doc.to_dict()],
                            "set_name": "future_lib",
                            "project_name": "P",
                        },
                    ),
                )
            )
            == INVALID_PARAMS
        )

        # Sibling VALIDSET still works through both set_dir and set_name.
        for ok_params in (
            {"set_dir": ok_export["set_dir"], "patterns": 1, "steps": 16, "bpm": 165, "custom": True},
            {"set_name": "VALIDSET", "patterns": 1, "steps": 16, "bpm": 165, "custom": True},
        ):
            pf = _call(server, _request("preflight.run", ok_params))["result"]
            assert pf["listing_passed"] is True
            assert pf["project_passed"] is True

    def test_appdata_protection_blocks_case_variant_aliases(
        self, tmp_path: Path
    ) -> None:
        card = tmp_path / "card"
        card.mkdir()
        nested_app = card / "appdata"
        (nested_app / "kits").mkdir(parents=True)
        (nested_app / "snap.json").write_text("{}", encoding="utf-8")
        wrapper = card / "wrap"
        deep_app = wrapper / "lib"
        deep_app.mkdir(parents=True)

        server = RpcServer(
            cache_dir=tmp_path / "cache",
            app_data=nested_app,
            test_card=card,
        )
        server_deep = RpcServer(
            cache_dir=tmp_path / "cache",
            app_data=deep_app,
            test_card=card,
        )
        doc = _doc_with_locks(length=16, bpm=165)
        ok_export = _call(
            server,
            _request(
                "export.project",
                {"patterns": [doc.to_dict()], "set_name": "VALIDSET", "project_name": "P"},
            ),
        )["result"]
        assert ok_export["exported"] is True

        case_insensitive_fs = (card / "APPDATA").exists() and os.path.samefile(
            card / "APPDATA", nested_app
        )

        # Case-variant set_dir, set_name, snapshots, and export card/set_name must be rejected.
        for bad_preflight in (
            {"set_dir": str(card / "APPDATA")},
            {"set_dir": str(card / "APPDATA" / "kits")},
            {"set_name": "APPDATA"},
            {
                "set_name": "VALIDSET",
                "parent_listing_before": str(card / "APPDATA" / "snap.json"),
            },
            {
                "set_name": "VALIDSET",
                "parent_listing_after": str(card / "APPDATA" / "snap.json"),
            },
        ):
            resp = _call(server, _request("preflight.run", bad_preflight))
            assert _error(resp) == INVALID_PARAMS
            if case_insensitive_fs:
                assert "library folder" in resp["error"]["data"]["detail"]

        # Case-variant ancestor of nested app_data must be rejected too.
        for bad_wrap in (
            {"set_dir": str(card / "WRAP")},
            {"set_name": "WRAP"},
        ):
            resp = _call(server_deep, _request("preflight.run", bad_wrap))
            assert _error(resp) == INVALID_PARAMS
            if case_insensitive_fs:
                assert "library folder" in resp["error"]["data"]["detail"]

        # export.project with case-variant card or set_name targeting existing app_data.
        for bad_export in (
            {
                "patterns": [doc.to_dict()],
                "set_name": "INSIDE",
                "project_name": "P",
                "card": str(card / "APPDATA"),
            },
            {
                "patterns": [doc.to_dict()],
                "set_name": "INSIDE",
                "project_name": "P",
                "card": str(card / "APPDATA" / "kits"),
            },
            {
                "patterns": [doc.to_dict()],
                "set_name": "APPDATA",
                "project_name": "P",
            },
        ):
            resp = _call(server, _request("export.project", bad_export))
            assert _error(resp) == INVALID_PARAMS
            if case_insensitive_fs or bad_export["set_name"] == "APPDATA":
                assert "library folder" in resp["error"]["data"]["detail"]

        # Prospective (not-yet-existing) app_data and nested prospective app_data
        # must reject case-variant set_name destinations on all platforms.
        for future_app, target_name in (
            (card / "future_lib", "FUTURE_LIB"),
            (card / "future_wrap" / "lib", "FUTURE_WRAP"),
        ):
            server_future = RpcServer(
                cache_dir=tmp_path / "cache",
                app_data=future_app,
                test_card=card,
            )
            resp = _call(
                server_future,
                _request(
                    "export.project",
                    {
                        "patterns": [doc.to_dict()],
                        "set_name": target_name,
                        "project_name": "P",
                    },
                ),
            )
            assert _error(resp) == INVALID_PARAMS
            assert "library folder" in resp["error"]["data"]["detail"]
            assert not (card / target_name).exists()

    def test_preflight_run_preserves_multi_project_slots(self, tmp_path: Path) -> None:
        card = tmp_path / "card"
        card.mkdir()
        server = RpcServer(cache_dir=tmp_path / "cache", test_card=card)
        doc = _doc_with_locks(length=16, bpm=165)

        exp_a = export_project([doc], card, "MULTI", "PROJ_A")
        other_card = tmp_path / "other"
        other_card.mkdir()
        exp_b = export_project(
            [doc],
            other_card,
            "TMP",
            "PROJ_B",
            kit={"family": "dark-lofi", "seed": 2},
        )
        # Copy PROJ_B beside PROJ_A inside MULTI and rename its WAVs under AUDIO/kitb/.
        kitb_audio = exp_a.written.audio_dir / "kitb"
        kitb_audio.mkdir()
        text_b = (exp_b.written.project_dir / "project.work").read_bytes()
        for sample in exp_b.written.samples:
            dest = kitb_audio / sample.pool_path.name
            dest.write_bytes(sample.pool_path.read_bytes())
            text_b = text_b.replace(
                f"../AUDIO/{sample.pool_path.name}".encode("ascii"),
                f"../AUDIO/kitb/{sample.pool_path.name}".encode("ascii"),
            )
        proj_b_dir = exp_a.written.set_dir / "PROJ_B"
        proj_b_dir.mkdir()
        for src_file in exp_b.written.project_dir.iterdir():
            (proj_b_dir / src_file.name).write_bytes(src_file.read_bytes())
        (proj_b_dir / "project.work").write_bytes(text_b)

        pf = _call(
            server,
            _request(
                "preflight.run",
                {"set_name": "MULTI", "patterns": 1, "steps": 16, "bpm": 165, "custom": True},
            ),
        )["result"]
        assert pf["listing_passed"] is True
        assert pf["project_passed"] is True
        assert set(pf["project_slots"]) == {"PROJ_A", "PROJ_B"}
        assert pf["project_slots"]["PROJ_A"]["1"] == "../AUDIO/t1_voice.wav"
        assert pf["project_slots"]["PROJ_B"]["1"] == "../AUDIO/kitb/t1_voice.wav"

    @pytest.mark.parametrize("raw_budget", [10**500, 1e308])
    def test_oversized_numeric_budget_returns_invalid_params_before_fs_work(
        self, tmp_path: Path, raw_budget: Any
    ) -> None:
        # No test_card configured at all — proving numeric validation fails with -32602
        # before touching card/filesystem checks, and never raises -32603.
        server = RpcServer(cache_dir=tmp_path / "cache")
        doc = _doc_with_locks(length=16, bpm=165)
        resp = _call(
            server,
            _request(
                "export.project",
                {
                    "patterns": [doc.to_dict()],
                    "set_name": "BIG",
                    "project_name": "PROJ",
                    "flex_ram_budget_mb": raw_budget,
                },
            ),
        )
        assert _error(resp) == INVALID_PARAMS
        assert "out of range" in resp["error"]["data"]["detail"]
