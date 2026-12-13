"""Synthetic banks only. No sample library or project folder is needed."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import pytest

from ghostbreak.generator import Break, generate_bank
from ghostbreak.project.bank import velocity_to_amp_vol
from ghostbreak.project.breakbeat import Hit

STYLES = ("DnB", "jungle", "house", "groovier techno")


def test_seed_repeats_without_using_global_random() -> None:
    state = random.getstate()
    bank = generate_bank(37)
    assert bank == generate_bank(37)
    assert bank != generate_bank(38)
    assert random.getstate() == state

    # Pin the complete ordered result across processes and platforms.
    data = json.dumps([asdict(p) for p in bank], sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(data.encode("ascii")).hexdigest() == (
        "e1a4a34d2ef97e264fcbc7477a0eb578693ffe54f9e35c13ea80323a62a50ca3"
    )


def test_default_bank_uses_writer_tracks_steps_and_velocities() -> None:
    bank = generate_bank(0)
    assert isinstance(bank, list)
    assert tuple(p.style for p in bank) == STYLES * 4
    for pattern in bank:
        assert isinstance(pattern, Break)
        assert pattern.steps == 64
        assert 30 <= pattern.bpm_hint <= 300
        positions = [(hit.step, hit.track) for hit in pattern.hits]
        assert positions == sorted(set(positions))
        for hit in pattern.hits:
            assert isinstance(hit, Hit)
            assert 0 <= hit.track <= 3
            assert 1 <= hit.step <= 64
            assert 1 <= hit.velocity <= 127
            assert 1 <= velocity_to_amp_vol(hit.velocity) <= 64


@pytest.mark.parametrize("style", (None, *STYLES))
def test_distinct_trigs_even_without_percussion(style: str | None) -> None:
    bank = generate_bank(42, styles=None if style is None else [style])
    assert len(bank) == 16
    phrases = set()
    for pattern in bank:
        pickups = [h.step for h in pattern.hits if h.track == 2 and h.step % 4 == 0]
        assert len(pickups) == 4
        assert pickups[2:] == [step + 32 for step in pickups[:2]]
        phrases.add(tuple(pickups[:2]))
    assert len(phrases) == 16


def test_custom_style_order_and_count() -> None:
    styles = ["house", "DnB"]
    bank = generate_bank(9, count=3, styles=styles)
    assert [p.style for p in bank] == ["house", "DnB", "house"]
    assert bank == generate_bank(9, 3, tuple(styles))


@pytest.mark.parametrize("style", STYLES)
def test_style_rules_in_each_bar(style: str) -> None:
    beats = {1, 5, 9, 13}
    for pattern in generate_bank(13, styles=[style]):
        assert pattern.style == style
        for bar in range(4):
            kick, snare, hat, perc = {}, {}, {}, {}
            for hit in pattern.hits:
                step = hit.step - bar * 16
                if 1 <= step <= 16:
                    (kick, snare, hat, perc)[hit.track][step] = hit.velocity

            if style == "DnB":
                assert {1, 11} <= kick.keys() <= {1, 3, 8, 11, 15}
                assert len(kick) <= 3
            elif style == "jungle":
                assert 1 in kick and len(kick) == 3
                assert len(kick.keys() & {7, 8}) == len(kick.keys() & {10, 11}) == 1
            elif style == "house":
                assert kick.keys() == beats
            else:
                assert beats <= kick.keys() <= beats | {8, 16}
                assert len(kick) <= 5

            accents = {step for step, velocity in snare.items() if velocity > 100}
            if style == "groovier techno":
                assert accents == {13}
            elif style == "jungle" and bar == 3:
                assert accents == {5, 12}
            else:
                assert accents == {5, 13}
            assert {s for s, v in snare.items() if v < 55} <= {4, 7, 10}
            if 16 in snare:
                assert bar in (1, 3)
                assert snare[15] < snare[16]
                if style == "jungle":
                    assert snare[14] < snare[15]

            assert len(hat.keys() & {4, 8, 12, 16}) == 1
            for beat in beats:
                if style == "house":
                    assert beat not in hat and beat + 2 in hat
                elif style == "DnB":
                    assert hat[beat] > hat[beat + 2]
                else:
                    assert hat[beat] < hat[beat + 2]
            assert perc.keys() <= {3, 6, 11, 14}


def test_invalid_inputs() -> None:
    with pytest.raises(TypeError, match="seed"):
        generate_bank(None)
    with pytest.raises(TypeError, match="count"):
        generate_bank(0, count=True)
    for count in (0, 17):
        with pytest.raises(ValueError, match="count"):
            generate_bank(0, count=count)
    for styles in ([], ["house", "unknown"]):
        with pytest.raises(ValueError, match="style"):
            generate_bank(0, styles=styles)
    with pytest.raises(TypeError, match="styles"):
        generate_bank(0, styles={"house", "jungle"})


def test_generating_a_bank_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    generate_bank(1)
    assert list(tmp_path.iterdir()) == []
