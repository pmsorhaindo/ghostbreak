"""Groove templates through generation, families, documents and every bank writer (#65, #108)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from audio_factory import write_pcm_wav
from ghostbreak.generator import (
    STYLES, Break, GrooveFeel, GrooveTemplate, apply_groove, generate_bank, get_template,
)
from ghostbreak.generator.variations import generate_family
from ghostbreak.groove import SUBGENRES, find_profile, find_template, style_profiles, write_pool
from ghostbreak.groove.templates import private_pool_path
from ghostbreak.model.generate import generate_pattern_bank, groove_document
from ghostbreak.model.pattern_doc import Groove, PatternDocument, Step, Track
from ghostbreak.project import bank as bank_format
from ghostbreak.project import preflight
from ghostbreak.project.bank import velocity_to_amp_vol
from ghostbreak.project.bankwrite import write_bank
from ghostbreak.project.card import _break_bank
from ghostbreak.project.existing import main as existing_main
from ghostbreak.project.existing import write_existing
from ghostbreak.project.existing_format import fill_bank
from ghostbreak.project.kitbanks import main as banks_main
from ghostbreak.project.kitbanks import write_kit_banks
from ghostbreak.project.microtiming import get_micro_offset
from ghostbreak.project.roundtrip import diff_projects
from ghostbreak.project.samplelocks import get_sample_lock

SLOTS = {0: 1, 1: 2, 2: 3, 3: 4}
JUNGLE = find_template("jungle-chopped")
EDGY = GrooveTemplate("edgy", 0, (0, 0, 0, 0), feel=GrooveFeel(
    offsets=((-23.0,) * 16, (23.0,) * 16, (-23.0,) * 16, (23.0,) * 16),
    spread=(12.0,) * 4, accents=((None,) * 16,) * 2 + ((0.0, -12.0) * 8,) * 2,
))
"""Pushes every hit to the ends of the range."""


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _ids(documents) -> str:
    return _digest("".join(doc.id for doc in documents).encode())


@pytest.fixture
def library(tmp_path: Path):
    card, pool = tmp_path / "card", tmp_path / "pool"
    card.mkdir()
    pool.mkdir()
    rows = []
    for i, label in enumerate(("kick", "snare", "hat", "perc")):
        for take in range(2):
            name = f"{label}{take}.wav"
            write_pcm_wav(pool / name, np.arange(240 + 9 * i + take, dtype=np.int16), 44100)
            rows.append({"class": label, "path": name})
    return card, pool, rows


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch) -> Path:
    """A fake checkout holding one learned template called ``my feel``."""

    folder = tmp_path / "checkout"
    (folder / ".git").mkdir(parents=True)
    monkeypatch.chdir(folder)
    base = SUBGENRES["jungle-chopped"]
    write_pool(private_pool_path(), [replace(
        base, template=replace(base.template, id="my feel"), origin="mined", basis=(), loops=5
    )])
    return folder


def _bank(project: Path, number: int = 1) -> bytearray:
    return bytearray((project / f"bank{number:02}.work").read_bytes())


def _written(data: bytearray, index: int) -> dict[tuple[int, int], tuple[int, int]]:
    """(track, step) to (amp VOL lock, ticks) for every trig of one pattern."""

    found = {}
    for track in range(4):
        base = bank_format._audio_offset(index, track)
        for step in range(1, 65):
            volume = data[base + bank_format.PLOCK_BASE + 32 * (step - 1)
                          + bank_format.AMP_VOL_INDEX]
            if volume != 255:
                found[track, step] = volume, get_micro_offset(data, index, track, step)
    return found


def _expected(pattern: Break, *, seed: int, index: int, template, intensity: float = 1.0):
    shaped, offsets = apply_groove(
        pattern, seed=seed, intensity=intensity, pattern_index=index, template=template
    )
    return {
        (h.track, h.step): (velocity_to_amp_vol(h.velocity), offsets.get((h.track, h.step), 0))
        for h in shaped.hits
    }


# Output recorded on main at efe456e, before templates reached the writers.


def test_default_output_is_what_it_was() -> None:
    patterns = generate_bank(37)
    assert _digest(repr(patterns).encode()) == "737b4d864b13a030"
    data = _break_bank(165, [p.hits for p in patterns], SLOTS)
    assert _digest(data) == "36c727b69de8d872"
    again = generate_bank(51, 2)
    for template in (None, JUNGLE):
        filled = fill_bank(data, [2, 7], again, SLOTS, groove_template=template)
        assert _digest(filled) == "137d2fb85037c8c5"
    filled = fill_bank(data, [2, 7], again, SLOTS, groove=0.5, groove_seed=3, micro_timing=True)
    assert _digest(filled) == "f65b95a371658933"


@pytest.mark.parametrize(("intensity", "bank", "family_id", "family"), [
    (0.0, "a5918ff2f8face58", "dnb-liquid-9-4961619fb0", "f3d383624474137d"),
    (0.5, "7a7046f0283ed0b8", "dnb-liquid-9-097d75f797", "e28bfffae7e51b45"),
])
def test_default_documents_are_what_they_were(intensity, bank, family_id, family) -> None:
    assert _ids(generate_pattern_bank(37, groove_intensity=intensity)) == bank
    made = generate_family("dnb", subgenre="liquid", seed=9, groove_intensity=intensity)
    assert (made.family_id, _ids(made.patterns)) == (family_id, family)


# Writers


@pytest.mark.parametrize("name", ["jungle-chopped", "techno-dub", "house"])
def test_write_bank_writes_the_template_and_passes_preflight(library, name) -> None:
    card, pool, rows = library
    before, after = card / "before.json", card / "after.json"
    preflight.snapshot(card, before)
    written = write_bank(card, "SET", "TEST", rows, pool, seed=37, groove=1.0, groove_seed=5,
                         groove_template=find_template(name), micro_timing=True)
    preflight.snapshot(card, after)
    report = preflight.check_set(
        written.set_dir, expect=preflight.Expectations(patterns=16),
        parent_listing_before=before, parent_listing_after=after,
    )
    assert report.passed, report
    data = _bank(written.project_dir)
    for index, pattern in enumerate(generate_bank(37)):
        assert _written(data, index) == _expected(
            pattern, seed=5, index=index, template=find_template(name)
        )


def test_the_most_extreme_template_stays_in_range_and_inside_the_pattern(library) -> None:
    card, pool, rows = library
    written = write_bank(card, "SET", "TEST", rows, pool, seed=37, groove=1.0,
                         groove_template=EDGY, micro_timing=True)
    data = _bank(written.project_dir)
    seen = set()
    for index in range(16):
        for (_, step), (_, ticks) in _written(data, index).items():
            seen.add(ticks)
            assert -23 <= ticks <= 23
            assert not (step == 1 and ticks < 0) and not (step == 64 and ticks > 0)
    assert {-23, 23} <= seen


def test_a_template_at_intensity_zero_changes_no_byte(library) -> None:
    card, pool, rows = library

    def tree(root: Path) -> dict[Path, bytes]:
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    plain = write_bank(card, "PLAIN", "TEST", rows, pool, seed=37)
    zero = write_bank(card, "ZERO", "TEST", rows, pool, seed=37, groove_template=JUNGLE)
    assert tree(plain.set_dir) == tree(zero.set_dir)
    options = {"banks": [1, 3], "patterns": [2, 7], "seed": 51}
    filled = write_existing(card, plain.project_dir, "FILL", rows, pool, **options)
    zero = write_existing(card, plain.project_dir, "FILLZERO", rows, pool, **options,
                          groove_template=JUNGLE)
    assert tree(filled.set_dir) == tree(zero.set_dir)
    kits = write_kit_banks(card, "KITS", "TEST", rows, pool, seed=37, kits=2)
    zero = write_kit_banks(card, "KITSZERO", "TEST", rows, pool, seed=37, kits=2,
                           groove_template=JUNGLE)
    assert tree(kits.set_dir) == tree(zero.set_dir)


def test_fill_changes_only_the_picked_patterns(library) -> None:
    card, pool, rows = library
    source = write_bank(card, "SOURCE", "TEST", rows, pool, seed=37)
    plain = write_existing(card, source.project_dir, "PLAIN", rows, pool, banks=[2],
                           patterns=[2, 7], seed=51)
    filled = write_existing(
        card, source.project_dir, "FILLED", rows, pool, banks=[2], patterns=[2, 7], seed=51,
        groove=0.8, groove_template=JUNGLE, micro_timing=True,
    )
    data = _bank(filled.project_dir, 2)
    for number, pattern in zip((2, 7), generate_bank(52, count=2), strict=True):
        assert _written(data, number - 1) == _expected(
            pattern, seed=52, index=number - 1, template=JUNGLE, intensity=0.8
        )
    # Against the same fill on the grid, only timing and level bytes differ.
    diff = diff_projects(plain.project_dir, filled.project_dir)
    changed = {name for name, item in diff["files"].items() if item["status"] != "identical"}
    assert changed == {"bank02.work"}
    expected = _bank(plain.project_dir, 2)
    for index in (1, 6):
        start = bank_format.PATTERN_BASE + index * bank_format.PATTERN_SIZE
        region = slice(start, start + bank_format.PATTERN_SIZE)
        expected[region] = data[region]
    bank_format.seal_bank(expected)
    assert data == expected


def test_a_grooved_fill_passes_preflight(library) -> None:
    card, pool, rows = library
    source = write_bank(card, "SOURCE", "TEST", rows, pool, seed=37)
    before, after = card / "before.json", card / "after.json"
    preflight.snapshot(card, before)
    # Preflight describes a set with one bank, so refill the bank it expects.
    filled = write_existing(card, source.project_dir, "FILLED", rows, pool, banks=[1],
                            patterns=[2, 7], seed=51, groove=1.0, groove_template=EDGY,
                            micro_timing=True)
    preflight.snapshot(card, after)
    report = preflight.check_set(
        filled.set_dir, expect=preflight.Expectations(patterns=16),
        parent_listing_before=before, parent_listing_after=after,
    )
    assert report.passed, report


@pytest.mark.filterwarnings("ignore:hardware pending")
def test_dynamics_do_not_change_which_samples_variants_lock(library) -> None:
    card, pool, rows = library
    # Drops backbeats under the ghost threshold and lifts ghosts over it.
    loud_ghosts = GrooveTemplate("inverted", 0, (0, 0, 0, 0), feel=GrooveFeel(
        accents=((None,) * 16, (-40.0,) * 16, (None,) * 16, (None,) * 16), ghost_level=0.0,
    ))
    options = {"seed": 37, "kits": 2, "variants": True}
    plain = write_kit_banks(card, "PLAIN", "TEST", rows, pool, **options)
    shaped = write_kit_banks(card, "SHAPED", "TEST", rows, pool, **options, groove=1.0,
                             groove_template=loud_ghosts, micro_timing=True)
    locked = 0
    for number in (1, 2):
        a, b = _bank(plain.project_dir, number), _bank(shaped.project_dir, number)
        for index in range(16):
            before, after = _written(a, index), _written(b, index)
            assert before.keys() == after.keys()
            for track, step in before:
                slot = get_sample_lock(a, index, track, step)
                locked += slot is not None
                assert slot == get_sample_lock(b, index, track, step)
        assert _written(a, 1) != _written(b, 1)
    assert locked


@pytest.mark.parametrize("count", [1, 2])
def test_writers_refuse_a_template_that_is_not_one(library, count) -> None:
    card, pool, rows = library
    for write in (write_bank, write_kit_banks):
        with pytest.raises(TypeError, match="groove_template"):
            write(card, "BAD", "TEST", rows, pool, seed=1, count=count,
                  groove_template="jungle-chopped")
    assert list(card.iterdir()) == []


def test_command_lines_take_built_in_and_learned_templates(library, checkout, capsys) -> None:
    card, pool, rows = library
    index = pool.parent / "index.json"
    index.write_text(json.dumps(rows))
    shared = ["--pool", str(pool), "--index", str(index), "--seed", "37"]
    groove = ["--groove", "1", "--groove-seed", "5", "--micro-timing", "--groove-template"]
    for name, template in (("NAMED", "jungle-chopped"), ("LEARNED", "my feel")):
        new = [str(card), "--set", name, "--project", "TEST", *shared]
        assert banks_main([*new, *groove, template]) == 0
        data = _bank(card / name / "TEST")
        for i, pattern in enumerate(generate_bank(37)):
            assert _written(data, i) == _expected(pattern, seed=5, index=i, template=JUNGLE)

    fill = [str(card), "--source", str(card / "NAMED" / "TEST"), "--banks", "2",
            "--patterns", "3", *shared]
    assert existing_main([*fill, "--dest-set", "FILL", *groove, "my feel"]) == 0
    (pattern,) = generate_bank(38, count=1)
    assert _written(_bank(card / "FILL" / "TEST", 2), 2) == _expected(
        pattern, seed=6, index=2, template=JUNGLE
    )
    assert banks_main([str(card), "--set", "NO", "--project", "TEST", *shared, *groove, "no"]) == 2
    assert existing_main([*fill, "--dest-set", "NO", *groove, "no"]) == 2
    assert existing_main([*fill, "--dest-set", "NO", "--groove", "1"]) == 2
    assert capsys.readouterr().err.count("unknown groove template") == 2
    assert not (card / "NO").exists()


# Families and documents


def test_family_template_shapes_every_member_and_names_the_family() -> None:
    plain = generate_family("jungle", seed=4)
    zero = generate_family("jungle", seed=4, groove_template=JUNGLE)
    assert zero == plain
    made = generate_family("jungle", seed=4, groove_intensity=0.7, groove_template=JUNGLE)
    assert made == generate_family("jungle", seed=4, groove_intensity=0.7, groove_template=JUNGLE)
    retuned = replace(JUNGLE, swing=JUNGLE.swing + 1)  # The same id, mined again.
    other = generate_family("jungle", seed=4, groove_intensity=0.7, groove_template=retuned)
    static = generate_family("jungle", seed=4, groove_intensity=0.7)
    assert len({made.family_id, other.family_id, static.family_id, plain.family_id}) == 4
    for before, after in zip(plain.patterns, made.patterns, strict=True):
        assert after.groove.template_id == "jungle-chopped" and after.offsets()
        assert [t.index for t in before.tracks] == [t.index for t in after.tracks]
        pairs = [(a, b) for s, t in zip(before.tracks, after.tracks) for a, b in zip(s.steps, t.steps)]
        assert all((a.step, a.trig_condition) == (b.step, b.trig_condition) for a, b in pairs)
        assert any(a.velocity != b.velocity for a, b in pairs)
    with pytest.raises(TypeError, match="groove_template"):
        generate_family("jungle", groove_template="jungle-chopped")  # type: ignore[arg-type]


@pytest.mark.parametrize("name", [*STYLES, *SUBGENRES])
def test_grooving_a_grid_family_equals_generating_it_grooved(name) -> None:
    template = find_template(name)
    genre = {"DnB": "dnb", "groovier techno": "techno"}
    style = find_profile(name).style
    genre = genre.get(style, style)
    plain = generate_family(genre, seed=12).patterns
    made = generate_family(genre, seed=12, groove_intensity=0.6, groove_template=template).patterns
    for before, after in zip(plain, made, strict=True):
        grooved = groove_document(before, template, intensity=0.6)
        assert (grooved.tracks, grooved.groove) == (after.tracks, after.groove)
        assert grooved.provenance.parent_id == before.id and grooved.meta == before.meta
        assert PatternDocument.from_dict(grooved.to_dict()) == grooved


def test_a_style_groove_can_be_replaced_but_dynamics_never_stack() -> None:
    plain, = generate_pattern_bank(3, 1, ["jungle"])
    static, = generate_pattern_bank(3, 1, ["jungle"], groove_intensity=0.5)
    assert groove_document(plain, JUNGLE, intensity=0) is plain
    want = groove_document(plain, JUNGLE, intensity=1)
    assert groove_document(static, JUNGLE, intensity=1).tracks == want.tracks
    default = groove_document(plain, intensity=0.5)
    assert (default.tracks, default.groove) == (static.tracks, static.groove)

    # A feel under a style's id would leave a document that looks untouched.
    impostor = replace(JUNGLE, id="jungle")
    for intensity in (0.05, 1):
        with pytest.raises(ValueError, match="style default's id"):
            groove_document(plain, impostor, intensity=intensity)
        with pytest.raises(ValueError, match="style default's id"):
            generate_pattern_bank(3, 1, ["jungle"], groove_intensity=intensity,
                                  groove_template=impostor)
    moved = replace(plain, groove=Groove("explicit"))
    for document in (want, moved, replace(want, groove=Groove())):
        with pytest.raises(ValueError, match="already has a groove"):
            groove_document(document, JUNGLE, intensity=1)


def test_grooving_keeps_what_a_break_cannot_hold() -> None:
    kick = Step(1, 100, 0, trig_count=2, trig_condition="50%")
    silent, aux = Step(3, 0, 2), Step(2, 90, 1, micro_ticks=0, locks={"pitch": 3})
    document = PatternDocument(
        "own style", 120, (Track(0, (kick, silent)), Track(6, (aux,), "shaker"))
    )
    late = GrooveTemplate("late", 0, (4, 0, 0, 0))
    grooved = groove_document(document, late, intensity=1)
    assert grooved.tracks[0].steps == (replace(kick, micro_ticks=4), silent)
    assert grooved.tracks[1] == document.tracks[1]
    with pytest.raises(ValueError, match="unknown groove template"):
        groove_document(document, intensity=1)
    with pytest.raises(ValueError, match="64-step"):
        groove_document(replace(document, length=32), late, intensity=1)
    with pytest.raises(ValueError, match="stacked"):
        stacked = Track(0, (kick, Step(1, 80, 2)))
        groove_document(replace(document, tracks=(stacked, document.tracks[1])), late, intensity=1)


def test_intensity_zero_is_checked_then_returns_early() -> None:
    document = PatternDocument("own style", 120, (Track(0, (Step(1, 100, 0),)),))
    assert groove_document(document, intensity=0) is document
    assert groove_document(replace(document, length=32), intensity=0.0) is not None
    for bad in (-0.1, 1.5, float("nan"), True, "1"):
        with pytest.raises((TypeError, ValueError)):
            groove_document(document, intensity=bad)
    with pytest.raises(TypeError):
        groove_document(document, intensity=0, seed="3")
    with pytest.raises(TypeError):
        groove_document(document, "jungle", intensity=0)  # type: ignore[arg-type]


def test_a_silent_step_beside_a_trig_is_stacked() -> None:
    late = GrooveTemplate("late", 0, (4, 0, 0, 0))
    for steps in ((Step(1, 100, 0), Step(1, 0, 1)), (Step(1, 0, 0), Step(1, 100, 1))):
        document = PatternDocument("own style", 120, (Track(0, steps),))
        with pytest.raises(ValueError, match="stacked"):
            groove_document(document, late, intensity=1)


def test_every_template_is_found_as_a_profile() -> None:
    assert tuple(style_profiles()) == STYLES
    for name in (*STYLES, *SUBGENRES):
        assert find_profile(name).template is find_template(name)
    assert find_profile("jungle").template is get_template("jungle")
    with pytest.raises(ValueError) as caught:
        find_template("/Volumes/Secret Pack/break.wav")
    assert "Secret" not in str(caught.value)
