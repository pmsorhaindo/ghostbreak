"""Synthetic checks of the #19 candidate. No hardware captures."""

from fractions import Fraction

import pytest

from ghostbreak.project import bank
from ghostbreak.project.microtiming import (
    candidate_decode,
    candidate_encode,
    get_micro_offset,
    quantise_ticks,
    set_micro_offset,
    ticks_to_ms,
)


@pytest.mark.parametrize(
    "ticks, pair",
    [
        # Explicit pairs in the format notes, section 10.
        (-23, (20, 128)),
        (-1, (31, 128)),
        (1, (0, 128)),
        (23, (11, 128)),
        # Derived pairs for the cited ±1/32 notes and the first even offsets.
        (-12, (26, 0)),
        (12, (6, 0)),
        (-2, (31, 0)),
        (2, (1, 0)),
    ],
)
def test_candidate_pairs(ticks: int, pair: tuple[int, int]) -> None:
    assert candidate_encode(ticks) == pair
    assert candidate_decode(*pair) == ticks


def test_all_offsets_preserve_count_and_condition() -> None:
    data = bank.new_bank(sealed=False)
    pos = 22 + 8 + 2210
    for count in range(1, 9):
        data[pos : pos + 2] = bytes([(count - 1) * 32, 0x55])
        for ticks in range(-23, 24):
            # Split the six-bit value independently of the signed encoder.
            high, low = divmod(ticks % 64, 2)
            pair = candidate_encode(ticks)
            assert pair == (high, low * 128)
            assert candidate_decode(*pair) == ticks
            set_micro_offset(data, 0, 0, 1, ticks)
            assert data[pos] == (count - 1) * 32 + pair[0]
            assert data[pos + 1] == 0x55 + pair[1]
            assert get_micro_offset(data, 0, 0, 1) == ticks


def test_zero_leaves_on_grid_bank_unchanged() -> None:
    data = bank.new_bank(sealed=False)
    before = bytes(data)
    for step in range(1, 65):
        set_micro_offset(data, 0, 0, step, 0)
    assert data == before


def test_only_selected_pair_changes_until_caller_seals() -> None:
    data = bank.new_bank(165, sealed=False)
    bank.set_four_bar_scale(data, 15)
    bank.set_sample_trig(data, 15, 7, 64)
    bank.set_amp_volume_plock(data, 15, 7, 64, bank.velocity_to_amp_vol(90))
    old_sum = bank.seal_bank(data)
    expected = data.copy()
    pos = 22 + 15 * 36_588 + 8 + 7 * 2338 + 2210 + 126
    expected[pos : pos + 2] = bytes([20, 128])

    set_micro_offset(data, 15, 7, 64, -23)
    assert data == expected
    assert get_micro_offset(data, 15, 7, 64) == -23
    assert bank.seal_bank(data) != old_sum
    assert int.from_bytes(data[-2:], "big") == sum(data[20:-2]) & 0xFFFF


@pytest.mark.parametrize("ticks", [-24, 24])
def test_invalid_offset_does_not_change_bank(ticks: int) -> None:
    data = bank.new_bank(sealed=False)
    before = bytes(data)
    with pytest.raises(ValueError):
        set_micro_offset(data, 0, 0, 1, ticks)
    assert data == before
    with pytest.raises(ValueError):
        candidate_decode((ticks // 2) % 32, 0)


@pytest.mark.parametrize("address", [(16, 0, 1), (0, -1, 1), (0, 0, 0), (0, 0, 65)])
def test_record_bounds(address: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        set_micro_offset(bank.new_bank(sealed=False), *address, 1)


@pytest.mark.parametrize("bpm", [120, 140, 165, 170, 174])
def test_tick_duration_and_quantisation(bpm: int) -> None:
    assert ticks_to_ms(96, bpm) == pytest.approx(60_000 / bpm)
    for ticks in range(-23, 24):
        assert quantise_ticks(ticks_to_ms(ticks, bpm), bpm) == ticks
        assert quantise_ticks(Fraction(ticks, 384), bpm) == ticks


def test_nearest_tick_and_clamping() -> None:
    assert quantise_ticks(2.6, 120) == 0
    assert quantise_ticks(-2.7, 120) == -1
    assert quantise_ticks(Fraction(3, 768), 120) == 2
    assert quantise_ticks(Fraction(-5, 768), 120) == -2
    assert quantise_ticks(1000, 165) == 23
    assert quantise_ticks(Fraction(-1, 16), 165) == -23


@pytest.mark.parametrize("bpm", [0, -1, float("inf"), float("nan")])
def test_invalid_tempo(bpm: float) -> None:
    with pytest.raises(ValueError):
        quantise_ticks(0, bpm)
