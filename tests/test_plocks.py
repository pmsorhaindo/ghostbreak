"""Ordinary audio p-locks on synthetic banks."""

from __future__ import annotations

import pytest

from ghostbreak.project.bank import (
    new_bank,
    seal_bank,
    set_amp_volume_plock,
    set_sample_trig,
)
from ghostbreak.project.plocks import (
    clear_plock,
    get_plock,
    set_amp_release_plock,
    set_plock,
)


@pytest.mark.parametrize(("index", "value"), [(0, 0), (6, 42), (29, 127)])
def test_round_trip_changes_only_one_byte(index: int, value: int) -> None:
    bank = new_bank(sealed=False)
    set_sample_trig(bank, 15, 7, 64)
    before = bank.copy()
    assert get_plock(bank, 15, 7, 64, index) == 0xFF

    set_plock(bank, 15, 7, 64, index, value)
    assert get_plock(bank, 15, 7, 64, index) == value
    expected = before.copy()
    audio = 22 + 15 * 36_588 + 8 + 7 * 2_338
    expected[audio + 98 + 63 * 32 + index] = value
    assert bank == expected

    clear_plock(bank, 15, 7, 64, index)
    assert get_plock(bank, 15, 7, 64, index) == 0xFF
    assert bank == before


def test_release_preserves_volume_and_leaves_sealing_to_caller() -> None:
    bank = new_bank(sealed=False)
    set_sample_trig(bank, 0, 0, 1)
    set_amp_volume_plock(bank, 0, 0, 1, 64)
    seal_bank(bank)
    before = bank.copy()

    set_amp_release_plock(bank, 0, 0, 1, 32)
    expected = before.copy()
    expected[22 + 8 + 98 + 14] = 32
    assert bank == expected
    seal_bank(bank)
    assert bank[-2:] == (sum(expected[20:-2]) & 0xFFFF).to_bytes(2, "big")

    clear_plock(bank, 0, 0, 1, 14)
    assert bank[:-2] == before[:-2]
    seal_bank(bank)
    assert bank == before


def test_volume_matches_bank_writer_byte_for_byte() -> None:
    bank = new_bank(sealed=False)
    set_sample_trig(bank, 3, 2, 16)
    expected = bank.copy()
    set_amp_volume_plock(expected, 3, 2, 16, 93)
    set_plock(bank, 3, 2, 16, 15, 93)
    assert bank == expected


def test_requires_sample_trig_on_the_requested_step() -> None:
    bank = new_bank(sealed=False)
    set_sample_trig(bank, 0, 0, 1)
    set_sample_trig(bank, 0, 1, 2)
    before = bank.copy()
    with pytest.raises(ValueError, match="sample trig"):
        get_plock(bank, 0, 0, 2, 14)
    with pytest.raises(ValueError, match="sample trig"):
        set_plock(bank, 0, 0, 2, 14, 64)
    with pytest.raises(ValueError, match="sample trig"):
        set_amp_release_plock(bank, 0, 0, 2, 64)
    with pytest.raises(ValueError, match="sample trig"):
        clear_plock(bank, 0, 0, 2, 14)
    assert bank == before


@pytest.mark.parametrize("index", [-1, 30, 31, 32])
def test_refuses_sample_lock_and_out_of_record_indices(index: int) -> None:
    bank = new_bank(sealed=False)
    set_sample_trig(bank, 0, 0, 1)
    before = bank.copy()
    with pytest.raises(ValueError, match="index"):
        get_plock(bank, 0, 0, 1, index)
    with pytest.raises(ValueError, match="index"):
        set_plock(bank, 0, 0, 1, index, 0)
    with pytest.raises(ValueError, match="index"):
        clear_plock(bank, 0, 0, 1, index)
    assert bank == before


@pytest.mark.parametrize("value", [-1, 128, 0xFF])
def test_rejects_out_of_range_values(value: int) -> None:
    bank = new_bank(sealed=False)
    set_sample_trig(bank, 0, 0, 1)
    with pytest.raises(ValueError, match="value"):
        set_plock(bank, 0, 0, 1, 0, value)
    assert get_plock(bank, 0, 0, 1, 0) == 0xFF


@pytest.mark.parametrize("invalid", [True, 1.0, "1"])
def test_requires_integer_index_and_value(invalid) -> None:
    bank = new_bank(sealed=False)
    set_sample_trig(bank, 0, 0, 1)
    with pytest.raises(TypeError, match="index"):
        set_plock(bank, 0, 0, 1, invalid, 0)
    with pytest.raises(TypeError, match="value"):
        set_plock(bank, 0, 0, 1, 0, invalid)
