"""Plan Flex samples from synthetic index rows and temporary WAVs."""

from __future__ import annotations

import json
import random
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ghostbreak.generator import generate_bank
from ghostbreak.samples.index import DEFAULT_INDEX, main
from ghostbreak.samples.manifest import build_manifest, verify_manifest
from ghostbreak.samples.selection import (
    assign_slots,
    import_break_samples,
    select_samples,
)

from audio_factory import sha256, write_float32_wav, write_pcm_wav

_CLASSES = ("kick", "snare", "hat", "perc")


def _rows(count: int = 1) -> list[dict[str, str]]:
    return [
        {"class": label, "path": f"{label}/{i}.wav"}
        for label in _CLASSES
        for i in range(count)
    ]


def test_seeded_choices_vary_by_break_index_and_ignore_row_order() -> None:
    pattern = generate_bank(38, count=1)[0]
    bank = [pattern] * 16
    rows = _rows(2)
    state = random.getstate()
    choices = select_samples(bank, rows, seed=38)
    assert choices == select_samples(bank, reversed(rows), seed=38)
    assert choices[:3] == select_samples(bank[:3], rows, seed=38)
    assert choices != select_samples(bank, rows, seed=39)
    assert random.getstate() == state
    # Two files in each of four classes give sixteen possible kits.
    assert len(set(choices)) == 16
    for paths in choices:
        assert tuple(p.parent.name for p in paths) == _CLASSES
    assert len(assign_slots(choices)) == 8


def test_flex_budget_and_reuse_at_the_limit() -> None:
    choices = select_samples(generate_bank(38), _rows(16), seed=38)
    assert list(assign_slots(choices).values()) == list(range(1, 65))

    paths = [Path(f"hit{i}.wav") for i in range(129)]
    slots = assign_slots([paths[:128], [paths[0], paths[127]]])
    assert slots[paths[0]] == 1
    assert slots[paths[127]] == 128
    with pytest.raises(ValueError, match="128 Flex"):
        assign_slots([paths])


def test_invalid_bank_seed_and_label() -> None:
    bank = generate_bank(38)
    for breaks in ([], bank + bank[:1]):
        with pytest.raises(ValueError, match="1 to 16"):
            select_samples(breaks, _rows(), seed=38)
    with pytest.raises(TypeError, match="seed"):
        select_samples(bank, _rows(), seed=True)
    with pytest.raises(ValueError, match="unknown sample class"):
        select_samples(bank, _rows() + [{"class": "typo", "path": "x.wav"}], seed=38)


@pytest.mark.parametrize("missing", _CLASSES[:3])
def test_required_classes_fail_before_import(tmp_path: Path, missing: str) -> None:
    rows = [row for row in _rows() if row["class"] != missing]
    output = tmp_path / "AUDIO"
    with pytest.raises(ValueError, match=missing):
        import_break_samples(generate_bank(1), rows, tmp_path / "pool", output, seed=1)
    assert not output.exists()


def test_omit_percussion_without_a_sample_or_without_hits() -> None:
    pattern = generate_bank(38, count=1)[0]
    assert any(h.track == 3 for h in pattern.hits)
    no_perc = replace(pattern, hits=tuple(h for h in pattern.hits if h.track != 3))
    rows = _rows()
    without_sample = rows[:3] + [{"class": "other", "path": "unknown.wav"}]
    expected = tuple(Path(row["path"]) for row in rows[:3])
    assert select_samples([pattern], without_sample, seed=0) == (expected,)
    assert select_samples([no_perc], rows, seed=0) == (expected,)


def test_import_indexed_bank_and_reuse_actual_pool_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "library"
    for i, label in enumerate((*_CLASSES, "unknown")):
        folder = root / label
        folder.mkdir(parents=True)
        path = folder / "hit.wav"
        if label == "kick":
            write_float32_wav(path, np.linspace(0, 0.1, 480), 48000)
        else:
            write_pcm_wav(path, np.arange(441, dtype=np.int16) + i, 44100)
        path.chmod(0o444)
    assert main([str(root)]) == 0
    rows = json.loads(DEFAULT_INDEX.read_text())
    manifest = build_manifest([root / row["path"] for row in rows])
    bank = generate_bank(38)
    output = tmp_path / "set" / "AUDIO"
    plan = import_break_samples(bank, rows, root, output, seed=38)
    assert len(plan.breaks) == 16
    assert len(plan.slots) == 4
    names = ["hit.wav", "hit-2.wav", "hit-3.wav", "hit-4.wav"]
    assert set(output.iterdir()) == {output / name for name in names}
    assert list(output.parent.iterdir()) == [output]
    for index, pattern in enumerate(plan.breaks):
        assert pattern.break_index == index
        assert len(pattern.tracks) == 4
        for track, item in enumerate(pattern.tracks):
            assert item.track == track
            assert item.slot == track + 1
            assert item.source == Path(_CLASSES[track]) / "hit.wav"
            assert item.imported is plan.slots[item.slot - 1]
            assert item.imported_name == names[track]
            assert item.imported.project_path == f"../AUDIO/{names[track]}"
            assert item.imported.source_sha256 == sha256(root / item.source)
    for copy in plan.slots:
        with wave.open(str(copy.pool_path), "rb") as wav:
            assert wav.getframerate() == copy.sample_rate == 44100
            assert wav.getnframes() == copy.frames == 441
    assert plan.slots[0].dither_applied
    assert all(copy.byte_copied for copy in plan.slots[1:])

    second = tmp_path / "second" / "AUDIO"
    import_break_samples(bank, reversed(rows), root, second, seed=38)
    for name in names:
        assert (output / name).read_bytes() == (second / name).read_bytes()
    verify_manifest(manifest)
    assert set(root.rglob("*.wav")) == {record.path for record in manifest}


def test_only_selected_paths_are_read_and_the_hat_reuses_its_slot(tmp_path: Path) -> None:
    bank = generate_bank(38, count=2)
    rows = [row for row in _rows(3) if row["class"] != "hat"]
    rows.append({"class": "hat", "path": "hat/only.wav"})
    root = tmp_path / "pool"
    choices = select_samples(bank, rows, seed=38)
    for relative in assign_slots(choices):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_pcm_wav(path, np.arange(32, dtype=np.int16), 44100)
    plan = import_break_samples(bank, rows, root, tmp_path / "AUDIO", seed=38)
    assert len(plan.slots) == 7
    assert [t.slot for t in plan.breaks[1].tracks] == [5, 6, 3, 7]


def test_refuse_source_pool_writes_and_escaping_paths(tmp_path: Path) -> None:
    bank = generate_bank(38)
    root = tmp_path / "pool"
    root.mkdir()
    with pytest.raises(ValueError, match="outside the source pool"):
        import_break_samples(bank, _rows(), root, root / "AUDIO", seed=38)
    assert not (root / "AUDIO").exists()

    (root / "link").symlink_to(tmp_path, target_is_directory=True)
    for path in ("../outside.wav", str(tmp_path / "outside.wav"), "link/outside.wav"):
        rows = _rows()
        rows[0]["path"] = path
        with pytest.raises(ValueError, match="source pool"):
            import_break_samples(bank, rows, root, tmp_path / "AUDIO", seed=38)
    assert not (tmp_path / "AUDIO").exists()
