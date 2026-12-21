"""Micro-timing on generated patterns and synthetic temporary sets."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from audio_factory import write_pcm_wav
from ghostbreak.generator import STYLES, Break, GrooveTemplate, generate_bank, groove, groove_offsets
from ghostbreak.project import bank, preflight
from ghostbreak.project.bankwrite import write_bank
from ghostbreak.project.breakbeat import Hit
from ghostbreak.project.card import _break_bank
from ghostbreak.project.existing import write_existing
from ghostbreak.project.existing_format import fill_bank
from ghostbreak.project.kitbanks import main as banks_main, write_kit_banks
from ghostbreak.project.microtiming import get_micro_offset
from ghostbreak.project.roundtrip import diff_projects


def test_groove_leaves_rhythm_and_global_random_untouched() -> None:
    state = random.getstate()
    patterns = generate_bank(37)
    for index, pattern in enumerate(patterns):
        assert groove_offsets(pattern, seed=37, intensity=0) == {}
        offsets = groove_offsets(pattern, seed=37, pattern_index=index)
        assert offsets == groove_offsets(pattern, seed=37, pattern_index=index)
        assert offsets.keys() <= {(h.track, h.step) for h in pattern.hits}
        assert offsets and all(type(t) is int and 0 < abs(t) <= 23 for t in offsets.values())
        assert all(step != 1 or t > 0 for (_, step), t in offsets.items())
        assert all(step != 64 or t < 0 for (_, step), t in offsets.items())
        half = groove_offsets(pattern, seed=37, pattern_index=index, intensity=0.5)
        assert half == {key: round(t / 2) for key, t in offsets.items() if round(t / 2)}
    assert patterns == generate_bank(37)
    assert patterns[1].hits[2:5] == (Hit(2, 2, 44), Hit(2, 3, 92), Hit(3, 3, 74))
    assert random.getstate() == state


@pytest.mark.parametrize(("style", "swing", "snare", "hat", "perc"), [
    ("DnB", 2, 1, -1, 0),
    ("jungle", 5, 2, -1, 0),
    ("house", 3, 1, 0, 0),
    ("groovier techno", 4, 0, -1, 1),
])
def test_style_and_jitter(style, swing, snare, hat, perc) -> None:
    hits = tuple(Hit(track, step, 80) for step in range(2, 64) for track in range(4))
    pattern = Break(style, 165, hits)
    first = groove_offsets(pattern, seed=1)
    second = groove_offsets(pattern, seed=2)
    other_index = groove_offsets(pattern, seed=1, pattern_index=1)
    assert first != second and first != other_index
    for hit in hits:
        key = hit.track, hit.step
        base = (0, snare, hat, perc)[hit.track] + (swing if hit.step % 2 == 0 else 0)
        for offsets in (first, second, other_index):
            jitter = offsets.get(key, 0) - base
            if hit.track in (0, 1):
                assert jitter == 0
            else:
                assert -1 <= jitter <= 1


def test_seeded_hat_and_percussion_draw_order() -> None:
    hits = tuple(Hit(track, step, 80) for step in (2, 3, 4, 5) for track in (2, 3))
    pattern = Break("jungle", 165, hits)
    assert groove_offsets(pattern, seed=37, pattern_index=1) == {
        (2, 2): 3, (3, 2): 5,
        (2, 3): -1, (3, 3): -1,
        (2, 4): 3, (3, 4): 4,
        (2, 5): -1, (3, 5): -1,
    }


def test_extreme_profile_clamps_both_signs_after_scaling(monkeypatch) -> None:
    profile = GrooveTemplate("DnB", swing=30, push_pull=(0, -30, 0, 0))
    monkeypatch.setitem(groove.BUILTIN_TEMPLATES, "DnB", profile)
    pattern = Break("DnB", 172, (Hit(0, 2, 80), Hit(1, 3, 80)))
    assert groove_offsets(pattern, seed=37) == {(0, 2): 23, (1, 3): -23}
    assert groove_offsets(pattern, seed=37, intensity=0.5) == {(0, 2): 15, (1, 3): -15}


def test_builtin_templates_equal_the_documented_style_table() -> None:
    assert {t.id: (t.swing, t.push_pull, t.jitter) for t in groove.BUILTIN_TEMPLATES.values()} == {
        "DnB": (2, (0, 1, -1, 0), 1),
        "jungle": (5, (0, 2, -1, 0), 1),
        "house": (3, (0, 1, 0, 0), 1),
        "groovier techno": (4, (0, 0, -1, 1), 1),
    }
    assert tuple(groove.BUILTIN_TEMPLATES) == STYLES
    assert groove.get_template("jungle") is groove.BUILTIN_TEMPLATES["jungle"]
    with pytest.raises(ValueError, match="unknown groove template"):
        groove.get_template("swung")


def test_template_parameter_matches_the_style_default_and_overrides_it() -> None:
    for index, pattern in enumerate(generate_bank(37)):
        default = groove_offsets(pattern, seed=37, pattern_index=index, intensity=0.7)
        template = groove.get_template(pattern.style)
        assert default == groove_offsets(
            pattern, seed=37, pattern_index=index, intensity=0.7, template=template
        )
    hits = tuple(Hit(track, step, 80) for step in range(2, 10) for track in range(4))
    pattern = Break("house", 124, hits)
    jungle = groove.get_template("jungle")
    assert groove_offsets(pattern, seed=5, template=jungle) == groove_offsets(
        Break("jungle", 165, hits), seed=5
    )
    custom = GrooveTemplate("custom", swing=0, push_pull=(0, 0, 0, 0), jitter=0)
    assert groove_offsets(pattern, seed=5, template=custom) == {}
    assert groove_offsets(Break("unknown", 120, hits), seed=5, template=jungle)


def test_template_validation() -> None:
    pattern = Break("DnB", 172, (Hit(0, 2, 80),))
    with pytest.raises(TypeError, match="template"):
        groove_offsets(pattern, seed=1, template="DnB")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown style"):
        groove_offsets(Break("unknown", 120, (Hit(0, 2, 80),)), seed=1)
    for make, error in (
        (lambda: GrooveTemplate("", 1, (0, 0, 0, 0)), ValueError),
        (lambda: GrooveTemplate("x", 1, (0, 0, 0, 0), jitter=-1), ValueError),
        (lambda: GrooveTemplate("x", 1.5, (0, 0, 0, 0)), TypeError),  # type: ignore[arg-type]
        (lambda: GrooveTemplate("x", True, (0, 0, 0, 0)), TypeError),
        (lambda: GrooveTemplate("x", 1, (0, 0, 0)), TypeError),  # type: ignore[arg-type]
        (lambda: GrooveTemplate("x", 1, [0, 0, 0, 0]), TypeError),  # type: ignore[arg-type]
        (lambda: GrooveTemplate("x", 1, (0, 0, 0, 0.5)), TypeError),  # type: ignore[arg-type]
        (lambda: GrooveTemplate("x", 1, (0, 0, 0, 0), jitter=1.0), TypeError),  # type: ignore[arg-type]
    ):
        with pytest.raises(error):
            make()


def test_edges_clamp_only_outward_offsets_at_pattern_boundaries() -> None:
    def at(step: int, seed: int) -> dict:
        return groove_offsets(Break("DnB", 172, (Hit(1, step, 80), Hit(2, step, 80))), seed=seed)

    # Same jitter at the start of page 2 would push the first hat before step 1.
    assert any(at(17, seed).get((2, 17), 0) < 0 for seed in range(8))
    for seed in range(8):
        assert at(1, seed) == {(1, 1): 1}
        assert at(16, seed)[1, 16] == 3
        assert at(64, seed) == {}


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf"), -float("inf")])
def test_invalid_intensity(value) -> None:
    with pytest.raises(ValueError, match="intensity"):
        groove_offsets(Break("house", 124, ()), seed=1, intensity=value)


@pytest.mark.parametrize("field", ["seed", "intensity", "pattern_index"])
@pytest.mark.parametrize("value", [True, "1", None])
def test_invalid_types(field, value) -> None:
    with pytest.raises(TypeError, match=field):
        groove_offsets(Break("house", 124, ()), **{"seed": 1, field: value})


@pytest.fixture
def library(tmp_path: Path):
    card, pool = tmp_path / "card", tmp_path / "pool"
    card.mkdir()
    pool.mkdir()
    rows = []
    for i, label in enumerate(("kick", "snare", "hat", "perc")):
        name = f"{label}.wav"
        write_pcm_wav(pool / name, np.arange(240 + i, dtype=np.int16), 44100)
        rows.append({"class": label, "path": name})
    return card, pool, rows


def _read_offsets(data: bytearray, index: int) -> dict[tuple[int, int], int]:
    return {
        (track, step): ticks
        for track in range(8) for step in range(1, 65)
        if (ticks := get_micro_offset(data, index, track, step))
    }


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize(("options", "error"), [
    ({"groove": 7}, ValueError),
    ({"groove": float("nan")}, ValueError),
    ({"groove": True}, TypeError),
    ({"groove_seed": False}, TypeError),
])
def test_write_bank_validates_groove_before_writing(library, count, options, error) -> None:
    card, pool, rows = library
    with pytest.raises(error):
        write_bank(card, "BAD", "TEST", rows, pool, seed=37, count=count, **options)
    assert not (card / "BAD").exists()


@pytest.mark.parametrize(("count", "groove"), [(16, 0.0), (1, 1.0)])
def test_zero_groove_and_milestone_are_byte_identical(library, count, groove) -> None:
    card, pool, rows = library
    plain = write_bank(card, "PLAIN", "TEST", rows, pool, seed=37, count=count)
    other = write_bank(
        card, "OTHER", "TEST", rows, pool, seed=37, count=count, groove=groove, groove_seed=0,
        micro_timing=True,
    )

    def tree(root):
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    assert tree(plain.set_dir) == tree(other.set_dir)
    data = bytearray((plain.project_dir / "bank01.work").read_bytes())
    assert all(not _read_offsets(data, i) for i in range(count))


def test_groove_requires_explicit_micro_timing_opt_in(library) -> None:
    card, pool, rows = library
    with pytest.raises(ValueError, match="micro_timing=True"):
        write_bank(card, "OFF", "TEST", rows, pool, seed=37, groove=0.5)
    with pytest.raises(ValueError, match="micro_timing=True"):
        write_kit_banks(card, "OFF", "TEST", rows, pool, seed=37, kits=2, groove=0.5)
    with pytest.raises(TypeError):
        write_bank(card, "OFF", "TEST", rows, pool, seed=37, micro_timing=1)
    assert not (card / "OFF").exists()


def test_default_writers_emit_no_micro_timing(library) -> None:
    card, pool, rows = library
    default = write_bank(card, "DEFAULT", "TEST", rows, pool, seed=37)
    data = bytearray((default.project_dir / "bank01.work").read_bytes())
    assert all(not _read_offsets(data, i) for i in range(16))

    source = write_bank(card, "SOURCE", "TEST", rows, pool, seed=37)
    filled = write_existing(
        card, source.project_dir, "FILLED", rows, pool, banks=[1], patterns=[2, 7], seed=51
    )
    data = bytearray((filled.project_dir / "bank01.work").read_bytes())
    assert all(not _read_offsets(data, i) for i in range(16))


def test_break_bank_ignores_offsets_unless_opted_in() -> None:
    pattern = Break("DnB", 172, (Hit(0, 5, 80),))
    micro = [{(0, 5): 12}]
    off = _break_bank(120, [pattern.hits], {0: 1}, micro=micro)
    on = _break_bank(120, [pattern.hits], {0: 1}, micro=micro, micro_timing=True)
    assert get_micro_offset(bytearray(off), 0, 0, 5) == 0
    assert get_micro_offset(bytearray(on), 0, 0, 5) == 12
    assert off == _break_bank(120, [pattern.hits], {0: 1})


def test_fill_bank_gates_groove_behind_opt_in() -> None:
    original = bytes(_break_bank(120, [()], {0: 1}))
    (pattern,) = generate_bank(51, count=1)
    with pytest.raises(ValueError, match="micro_timing=True"):
        fill_bank(original, [1], [pattern], {0: 1}, groove=1.0, groove_seed=0)
    on = fill_bank(
        original, [1], [pattern], {0: 1}, groove=1.0, groove_seed=0, micro_timing=True
    )
    off = fill_bank(original, [1], [pattern], {0: 1})
    assert any(_read_offsets(bytearray(on), 0).values())
    assert not _read_offsets(bytearray(off), 0)


def test_banks_cli_groove_needs_micro_timing_flag(library, capsys) -> None:
    card, pool, rows = library
    index = card / "index.json"
    index.write_text(json.dumps(rows))
    base = [str(card), "--set", "CLI", "--project", "TEST", "--pool", str(pool),
            "--index", str(index), "--seed", "37", "--groove", "0.5"]
    assert banks_main(base) == 2
    assert "micro_timing=True" in capsys.readouterr().err
    assert not (card / "CLI").exists()

    assert banks_main([*base, "--micro-timing"]) == 0
    data = bytearray((card / "CLI" / "TEST" / "bank01.work").read_bytes())
    assert any(_read_offsets(data, i) for i in range(16))


@pytest.mark.parametrize(("tracks", "groove_seed"), [(3, 0), (4, None)])
def test_written_offsets_and_preflight(library, tracks, groove_seed) -> None:
    card, pool, rows = library
    plain = write_bank(card, "PLAIN", "TEST", rows[:tracks], pool, seed=37)
    before, after = card / "before.json", card / "after.json"
    preflight.snapshot(card, before)
    written = write_bank(
        card, "GROOVE", "TEST", rows[:tracks], pool, seed=37, groove=1.0, groove_seed=groove_seed,
        micro_timing=True,
    )
    preflight.snapshot(card, after)
    report = preflight.check_set(
        written.set_dir, expect=preflight.Expectations(patterns=16),
        parent_listing_before=before, parent_listing_after=after,
    )
    assert report.passed, report
    data = bytearray((written.project_dir / "bank01.work").read_bytes())
    timing_seed = 37 if groove_seed is None else groove_seed
    for i, pattern in enumerate(generate_bank(37)):
        offsets = groove_offsets(pattern, seed=timing_seed, pattern_index=i)
        assert _read_offsets(data, i) == {k: v for k, v in offsets.items() if k[0] < tracks}

    diff = diff_projects(plain.project_dir, written.project_dir)
    for run in diff["files"]["bank01.work"]["runs"]:
        assert "micro-timing" in run["field"] or run["field"] == "checksum"


def test_fill_only_changes_picked_patterns_and_checksum(library) -> None:
    card, pool, rows = library
    source = write_bank(card, "SOURCE", "TEST", rows, pool, seed=37)
    picked = [2, 7]
    filled = write_existing(
        card, source.project_dir, "FILLED", rows, pool, banks=[1], patterns=picked,
        seed=51, groove=0.5, groove_seed=0, micro_timing=True,
    )
    diff = diff_projects(source.project_dir, filled.project_dir)
    assert {name for name, f in diff["files"].items() if f["status"] != "identical"} == {
        "bank01.work"
    }
    assert diff["facts"]["bank01.work"]["saved"]["checksum"]["match"]
    original = (source.project_dir / "bank01.work").read_bytes()
    data = bytearray((filled.project_dir / "bank01.work").read_bytes())
    expected = bytearray(original)
    for number, pattern in zip(picked, generate_bank(51, count=2), strict=True):
        index = number - 1
        offsets = groove_offsets(pattern, seed=0, intensity=0.5, pattern_index=index)
        assert offsets and _read_offsets(data, index) == offsets
        start = bank.PATTERN_BASE + index * bank.PATTERN_SIZE
        region = slice(start, start + bank.PATTERN_SIZE)
        expected[region] = data[region]
    bank.seal_bank(expected)
    assert data == expected


def test_single_pattern_fill_uses_bank_seed_by_default(library) -> None:
    card, pool, rows = library
    source = write_bank(card, "SOURCE", "TEST", rows, pool, seed=37)
    filled = write_existing(
        card, source.project_dir, "FILLED", rows, pool, banks=[3], patterns=[5],
        seed=51, groove=1.0, micro_timing=True,
    )
    data = bytearray((filled.project_dir / "bank03.work").read_bytes())
    (pattern,) = generate_bank(53, count=1)
    assert _read_offsets(data, 4) == groove_offsets(pattern, seed=53, pattern_index=4)


def test_explicit_groove_seed_follows_bank_number_across_selections(library) -> None:
    card, pool, rows = library
    source = write_bank(card, "SOURCE", "TEST", rows, pool, seed=37)
    for dest, banks in (("BOTH", [3, 1]), ("ALONE", [3])):
        filled = write_existing(
            card, source.project_dir, dest, rows, pool, banks=banks, patterns=[5],
            seed=51, groove=1.0, groove_seed=37, micro_timing=True,
        )
        for number in banks:
            data = bytearray((filled.project_dir / f"bank{number:02}.work").read_bytes())
            (pattern,) = generate_bank(51 + number - 1, count=1)
            expected = groove_offsets(pattern, seed=37 + number - 1, pattern_index=4)
            assert _read_offsets(data, 4) == expected
