"""Frontier 4 software tests (#107): F4-B, F4-C, F4-F and F4-H.

All fixtures and audio are synthetic. No samples or .work/.strd files are
committed; everything runs in pytest tmp_path.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from audio_factory import sha256, write_pcm_wav
from ghostbreak.audition.pattern_render import render_pattern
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
    set_sample_trig,
    velocity_to_amp_vol,
)
from ghostbreak.project.bankwrite import write_bank
from ghostbreak.project.breakbeat import Hit, four_bar_break
from ghostbreak.project.card import _break_bank
from ghostbreak.project.export import export_project
from ghostbreak.project.kitbanks import write_kit_banks
from ghostbreak.project.lockbank import write_lock_bank
from ghostbreak.project.lockregistry import (
    DEFAULT_ALLOWED_LOCKS,
    RENDERER_PREVIEW_LOCKS,
    lock_registry,
    resolve_allowed_locks,
)
from ghostbreak.project.lockspec import INFERRED, KNOWN, SAMPLE_LOCK_INDEX, UNKNOWN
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

    def test_bank_output_byte_identical_across_existing_writers(self, tmp_path: Path) -> None:
        """Pin byte-for-byte parity between unified writer and manual VOL/sample-lock layout."""

        # 1. Milestone break bank matches manual direct assembly byte-for-byte.
        hits = four_bar_break()
        got = _break_bank(165, [hits], {0: 1, 1: 2, 2: 3})
        manual = new_bank(165, sealed=False)
        set_four_bar_scale(manual, 0)
        for hit in hits:
            set_sample_trig(manual, 0, hit.track, hit.step)
            set_amp_volume_plock(
                manual, 0, hit.track, hit.step, velocity_to_amp_vol(hit.velocity)
            )
        for track, slot in ((0, 1), (1, 2), (2, 3)):
            assign_flex(manual, track, slot)
        seal_bank(manual)
        assert got == bytes(manual)

        # 2. Full lockbank matches manual _break_bank + set_sample_lock byte-for-byte.
        pool, rows = _pool_rows(tmp_path)
        card = tmp_path / "card"
        card.mkdir()
        with pytest.warns(UserWarning, match="hardware pending"):
            locked = write_lock_bank(card, "LOCKSET", "BANK", rows, pool, seed=103)
        breaks = generate_bank(103)
        plan = plan_variants(breaks, rows, seed=103)
        manual_lock = bytearray(
            _break_bank(165, (p.hits for p in breaks), dict(enumerate(plan.defaults)))
        )
        for p_idx, pat in enumerate(plan.patterns):
            for hit, slot in pat:
                if slot != plan.defaults[hit.track]:
                    set_sample_lock(manual_lock, p_idx, hit.track, hit.step, slot)
        seal_bank(manual_lock)
        assert (locked.project_dir / "bank01.work").read_bytes() == bytes(manual_lock)

        # 3. write_bank, write_break, and write_kit_banks stay deterministic and valid.
        bank_a = write_bank(card, "SETA", "BANK", rows, pool, seed=39, count=4)
        bank_b = write_kit_banks(card, "SETB", "BANK", rows, pool, seed=39, count=4, kits=1)
        assert _tree(bank_a.set_dir) == _tree(bank_b.set_dir)

        s0 = pool / "kick/0/hit.wav"
        s1 = pool / "snare/0/hit.wav"
        s2 = pool / "hat/0/hit.wav"
        m1 = write_break(card, "M1", "BREAK", s0, s1, s2)
        assert (m1.project_dir / "bank01.work").read_bytes() == bytes(manual)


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
        assert set(PREVIEW_ONLY_LOCK_KEYS) == set(RENDERER_PREVIEW_LOCKS)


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
