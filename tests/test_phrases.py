"""Phrase rhythms, captured scale pairs and synthetic set checks for #66."""

import random
from pathlib import Path

import numpy as np
import pytest

from audio_factory import write_pcm_wav
from ghostbreak.generator import STYLES, PhraseBreak, generate_bank, generate_phrase_bank
from ghostbreak.project import preflight
from ghostbreak.project.bank import seal_bank
from ghostbreak.project.bankwrite import write_bank
from ghostbreak.project.breakbeat import Hit


def test_default_uses_original_generator() -> None:
    assert generate_phrase_bank(66) == generate_phrase_bank(66, bars=4) == generate_bank(66)


@pytest.mark.parametrize("bars", [8, 16])
@pytest.mark.parametrize("styles", [None, *([s] for s in STYLES)])
def test_distinct_seeded_rhythms(bars, styles) -> None:
    state = random.getstate()
    patterns = generate_phrase_bank(66, styles=styles, bars=bars)
    assert patterns == generate_phrase_bank(66, styles=styles, bars=bars)
    assert patterns != generate_phrase_bank(67, styles=styles, bars=bars)
    assert random.getstate() == state
    rhythms = set()
    for i, pattern in enumerate(patterns):
        assert isinstance(pattern, PhraseBreak)
        assert pattern.style == (styles[0] if styles else STYLES[i % 4])
        assert pattern.bars == bars and pattern.steps == 64
        positions = [(h.step, h.track) for h in pattern.hits]
        assert positions == sorted(set(positions))
        assert all(1 <= s <= 64 and 0 <= t <= 3 for s, t in positions)
        assert all(1 <= h.velocity <= 127 for h in pattern.hits)
        rhythms.add(tuple((s, t) for s, t in positions if t != 3))
    assert len(rhythms) == 16


@pytest.mark.parametrize(("bars", "width"), [(8, 8), (16, 4)])
def test_bar_grid_variation_and_turnarounds(bars, width) -> None:
    beats = (1, 3, 5, 7) if bars == 8 else (1, 2, 3, 4)
    for pattern in generate_phrase_bank(20, bars=bars):
        style = pattern.style
        accents = [h for h in pattern.hits if h.velocity == 127]
        assert accents == [Hit(1, 64, 127)]
        phrases = set()
        for start in range(0, 64, 4 * width):
            phrases.add(tuple(
                (h.step - start, h.track) for h in pattern.hits
                if start < h.step <= start + 4 * width and h.track < 3
            ))
        assert len(phrases) == bars // 4
        for bar in range(1, bars + 1):
            kick, snare, hat, perc = {}, {}, {}, {}
            for h in pattern.hits:
                step = h.step - (bar - 1) * width
                if 1 <= step <= width:
                    (kick, snare, hat, perc)[h.track][step] = h.velocity
            assert 1 in kick
            if style == "DnB":
                assert (6 if bars == 8 else 3) in kick
            elif style == "jungle":
                if bars == 8:
                    assert 4 in kick and (5 in kick or 6 in kick)
                else:
                    assert len(kick) == 2
            else:
                assert set(beats) <= kick.keys()
            if bars == 8:
                assert {2, 4, 6, 8} <= hat.keys()
                if bar % 4 == 0:
                    assert kick[8] == (112 if bar == 8 else 100)
                else:
                    assert kick.get(8, 0) < 100
            elif bar == 9:
                assert not hat
            elif bar < 15:
                assert len(hat) == 2

            if bar % 4:
                backbeat = {beats[3]} if style == "groovier techno" else {beats[1], beats[3]}
                assert {s for s, v in snare.items() if v > 100} == backbeat
                assert (8 if bars == 8 else 3) not in snare
            else:
                length = 4 if bar == bars else (3 if bars == 8 else 2)
                roll = [snare[s] for s in range(width - length + 1, width + 1)]
                assert all(a < b for a, b in zip(roll, roll[1:]))
                assert roll[-1] == (127 if bar == bars else 120)


@pytest.mark.parametrize("bars", [0, 2, 12, 32, 8.0, True])
def test_unsupported_bars(bars) -> None:
    with pytest.raises(ValueError, match="bars"):
        generate_phrase_bank(66, bars=bars)
    with pytest.raises(ValueError, match="bars"):
        preflight.Expectations(bars=bars)


def _write(tmp_path: Path, bars: int, count: int):
    card, pool = tmp_path / "card", tmp_path / "pool"
    card.mkdir()
    pool.mkdir()
    rows = []
    for i, label in enumerate(("kick", "snare", "hat", "perc")):
        path = pool / f"{label}.wav"
        write_pcm_wav(path, np.arange(240 + i, dtype=np.int16), 44100)
        rows.append({"class": label, "path": path.name})
    preflight.snapshot(card, card / "before.json")
    written = write_bank(
        card, "NEW", "BREAKS", rows, pool, seed=66, count=count, bars=bars, groove=0.0,
    )
    preflight.snapshot(card, card / "after.json")
    return written


@pytest.mark.parametrize(("bars", "scale"), [(8, 4), (16, 5)])
@pytest.mark.parametrize("count", [1, 16])
def test_all_trigs_locks_and_scale_bytes(tmp_path, bars, scale, count, capsys) -> None:
    written = _write(tmp_path, bars, count)
    assert b"OS_VERSION=R0178  MW 0.8.5\r\n" in written.project_file.read_bytes()
    data = (written.project_dir / "bank01.work").read_bytes()
    for i, pattern in enumerate(generate_phrase_bank(66, count, bars=bars)):
        base = 22 + i * 36_588
        assert data[base + 0x8EE0 : base + 0x8EE6] == bytes((0, 16, 2, 64, scale, 0))
        for track in range(8):
            audio = base + 8 + track * 2338
            midi = base + 18712 + track * 2233
            assert data[audio + 89 : audio + 91] == bytes((16, 2))
            assert data[audio + 2210 : audio + 2338] == bytes(128)
            assert data[midi + 49 : midi + 51] == bytes((16, 2))
            hits = {h.step: h.velocity for h in pattern.hits if h.track == track}
            mask = sum(1 << (step - 1) for step in hits)
            assert data[audio + 9 : audio + 17] == mask.to_bytes(8, "big")
            locks = bytearray(b"\xff" * (64 * 32))
            for step, velocity in hits.items():
                locks[(step - 1) * 32 + 15] = (velocity * 64 + 63) // 127
            assert data[audio + 98 : audio + 98 + len(locks)] == locks

    assert preflight.main([
        str(written.set_dir), "--patterns", str(count), "--bars", str(bars),
        "--parent-listing-before", str(written.card / "before.json"),
        "--parent-listing-after", str(written.card / "after.json"),
    ]) == 0
    assert f"A{count:02}  T2" in capsys.readouterr().out


def test_wrong_grid_or_last_lock_fails_preflight(tmp_path) -> None:
    written = _write(tmp_path, 8, 1)

    def errors(bars):
        report = preflight.check_set(
            written.set_dir, expect=preflight.Expectations(1, 64, 165, bars),
            parent_listing_before=written.card / "before.json",
            parent_listing_after=written.card / "after.json",
        )
        assert not report.passed and not report.parent
        return " ".join(report.project)

    assert "scale 0x05" in errors(16)
    assert "scale 0x02" in errors(4)
    with pytest.raises(ValueError, match="64 steps"):
        preflight.Expectations(1, 32, 165, 8)

    path = written.project_dir / "bank01.work"
    original = path.read_bytes()
    for offset, value, reason in [
        (0x8EE3, 32, "length 64"),
        (0x8EE4, 2, "scale 0x04"),
        (0x8EE5, 1, "Normal mode"),
        (0x8EE1, 64, "Normal mode"),
        (0x8EE2, 4, "Normal mode"),
        (8 + 89, 64, "track 1 expected length 16"),
        (18712 + 50, 4, "track 1 expected length 16"),
        (8 + 2338 + 98 + 63 * 32 + 15, 255, "step 64 missing amp VOL"),
    ]:
        data = bytearray(original)
        data[22 + offset] = value
        seal_bank(data)
        path.write_bytes(data)
        assert reason in errors(8)
