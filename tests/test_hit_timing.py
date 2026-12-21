"""Arithmetic checks for the hit-timing planner (#102). No hardware, no I/O."""

import math
from fractions import Fraction

import pytest

from ghostbreak.project.microtiming import quantise_ticks
from ghostbreak.samples.timing import (
    DEFAULT_SAMPLE_RATE,
    MAX_TICKS,
    HitTiming,
    plan_hit_timing,
    quantise_ticks_with_residual,
    tick_ms,
)

BPMS = [120, 140, 165, 174]
TICK_MS = {120: 625 / 120, 140: 625 / 140, 165: 625 / 165, 174: 625 / 174}


def ms(ticks: float, bpm: int) -> float:
    return ticks * TICK_MS[bpm]


@pytest.mark.parametrize(
    "bpm, expected",
    [(120, 5.2083), (140, 4.4643), (165, 3.7879), (174, 3.5920)],
)
def test_tick_ms_matches_research_table(bpm, expected):
    assert tick_ms(bpm) == pytest.approx(expected, abs=5e-5)
    assert tick_ms(bpm) == pytest.approx(60_000 / (bpm * 96))


@pytest.mark.parametrize("bpm", BPMS)
def test_whole_ticks_have_zero_residual(bpm):
    for ticks in range(-MAX_TICKS, MAX_TICKS + 1):
        got, residual = quantise_ticks_with_residual(Fraction(ticks, 384), bpm)
        assert got == ticks
        assert residual == 0.0


@pytest.mark.parametrize("bpm", BPMS)
def test_sixteenth_fractions_are_tempo_independent(bpm):
    assert quantise_ticks_with_residual(Fraction(1, 32), bpm) == (12, 0.0)
    assert quantise_ticks_with_residual(Fraction(-1, 32), bpm) == (-12, 0.0)
    assert quantise_ticks_with_residual(Fraction(1, 16), bpm)[0] == MAX_TICKS


@pytest.mark.parametrize("bpm", BPMS)
@pytest.mark.parametrize("ticks", range(-MAX_TICKS, MAX_TICKS + 1))
@pytest.mark.parametrize("frac", [-0.45, -0.25, 0.0, 0.1, 0.4, 0.49])
def test_sub_tick_residual_sign_and_size(bpm, ticks, frac):
    if abs(ticks + frac) > MAX_TICKS + 0.49:
        pytest.skip("outside range")
    got, residual = quantise_ticks_with_residual(ms(ticks + frac, bpm), bpm)
    assert got == ticks
    assert residual == pytest.approx(ms(frac, bpm), abs=1e-9)
    assert abs(residual) <= TICK_MS[bpm] / 2


@pytest.mark.parametrize("bpm", BPMS)
def test_known_values(bpm):
    got, residual = quantise_ticks_with_residual(ms(2.45, bpm), bpm)
    assert (got, residual) == (2, pytest.approx(ms(0.45, bpm)))
    got, residual = quantise_ticks_with_residual(ms(-2.45, bpm), bpm)
    assert (got, residual) == (-2, pytest.approx(ms(-0.45, bpm)))


def test_known_ms_at_120_bpm():
    ticks, residual = quantise_ticks_with_residual(12.5, 120)
    assert ticks == 2
    assert residual == pytest.approx(12.5 - 2 * 625 / 120)


@pytest.mark.parametrize("bpm", BPMS)
def test_clamps_at_23_with_sign_and_carries_excess(bpm):
    for sign in (1, -1):
        got, residual = quantise_ticks_with_residual(sign * ms(23, bpm), bpm)
        assert got == sign * 23
        assert residual == pytest.approx(0.0, abs=1e-9)
        for n in (24, 29, 48):
            got, residual = quantise_ticks_with_residual(sign * ms(n, bpm), bpm)
            assert got == sign * 23
            assert residual == pytest.approx(sign * ms(n - 23, bpm))
    assert quantise_ticks_with_residual(Fraction(2, 16), bpm)[0] == 23
    assert quantise_ticks_with_residual(Fraction(-2, 16), bpm)[0] == -23


@pytest.mark.parametrize("bpm", BPMS)
def test_ties_round_to_even_exactly(bpm):
    cases = [(1, 0), (3, 2), (5, 2), (-1, 0), (-3, -2), (-5, -2), (45, 22), (-45, -22)]
    for half_ticks, expected in cases:
        got, residual = quantise_ticks_with_residual(Fraction(half_ticks, 2 * 384), bpm)
        assert got == expected
        assert residual == pytest.approx((half_ticks / 2 - expected) * TICK_MS[bpm])


def test_float_millisecond_ties_round_to_even():
    # At 125 BPM a tick is exactly 5 ms, so 2.5 ms and 7.5 ms are exact ties.
    assert quantise_ticks_with_residual(2.5, 125) == (0, 2.5)
    assert quantise_ticks_with_residual(7.5, 125) == (2, -2.5)
    assert quantise_ticks_with_residual(-2.5, 125) == (0, -2.5)
    assert quantise_ticks_with_residual(-7.5, 125) == (-2, 2.5)


def test_range_boundary_rounding():
    # 22.5 ties down to 22 (even). 23.5 ties to 24 and so clamps. -22.5 ties to -22.
    assert quantise_ticks_with_residual(Fraction(45, 2 * 384), 120)[0] == 22
    assert quantise_ticks_with_residual(Fraction(47, 2 * 384), 120)[0] == 23
    assert quantise_ticks_with_residual(Fraction(-45, 2 * 384), 120)[0] == -22
    assert quantise_ticks_with_residual(Fraction(-47, 2 * 384), 120)[0] == -23
    just_under = Fraction(2349, 100 * 384)
    assert quantise_ticks_with_residual(just_under, 120)[0] == 23


@pytest.mark.parametrize("bpm", BPMS)
def test_agrees_with_existing_quantiser(bpm):
    for tenths in range(-300, 301, 7):
        target = ms(tenths / 10 + 0.013, bpm)
        assert quantise_ticks_with_residual(target, bpm)[0] == quantise_ticks(target, bpm)


def test_residual_identity_and_determinism():
    for bpm in BPMS:
        for target in (-130.0, -4.2, 0.0, 0.001, 3.3, 77.7, 130.0):
            first = quantise_ticks_with_residual(target, bpm)
            assert first == quantise_ticks_with_residual(target, bpm)
            ticks, residual = first
            assert target - ticks * TICK_MS[bpm] == pytest.approx(residual, abs=1e-9)


def test_int_and_float_targets_agree():
    assert quantise_ticks_with_residual(10, 120) == quantise_ticks_with_residual(10.0, 120)
    assert quantise_ticks_with_residual(0, 174) == (0, 0.0)


@pytest.mark.parametrize(
    "target, bpm, error",
    [
        (1.0, 0, ValueError),
        (1.0, -120, ValueError),
        (1.0, math.nan, ValueError),
        (1.0, math.inf, ValueError),
        (1.0, True, TypeError),
        (1.0, "120", TypeError),
        (math.nan, 120, ValueError),
        (math.inf, 120, ValueError),
        (True, 120, TypeError),
        ("1", 120, TypeError),
    ],
)
def test_quantise_rejects_bad_input(target, bpm, error):
    with pytest.raises(error):
        quantise_ticks_with_residual(target, bpm)


@pytest.mark.parametrize("bpm", BPMS)
def test_plan_default_is_nearest_tick_without_padding(bpm):
    plan = plan_hit_timing(ms(2.45, bpm), bpm)
    assert isinstance(plan, HitTiming)
    assert plan.ticks == 2
    assert plan.pad_frames == 0 and plan.pad_ms == 0.0
    assert plan.residual_ms == pytest.approx(ms(0.45, bpm))
    assert plan.clamped is False
    assert plan.bpm == bpm
    assert plan.tick_ms == pytest.approx(TICK_MS[bpm])
    assert plan.target_ms == pytest.approx(ms(2.45, bpm))


@pytest.mark.parametrize("bpm", BPMS)
def test_plan_pads_forward_when_trigger_lands_early(bpm):
    plan = plan_hit_timing(ms(2.45, bpm), bpm, allow_padding=True)
    assert plan.ticks == 2
    assert plan.pad_frames == round(ms(0.45, bpm) * DEFAULT_SAMPLE_RATE / 1000)
    assert plan.pad_ms == pytest.approx(ms(0.45, bpm), abs=0.5 * 1000 / DEFAULT_SAMPLE_RATE)
    assert abs(plan.residual_ms) <= 0.5 * 1000 / DEFAULT_SAMPLE_RATE + 1e-12


@pytest.mark.parametrize("bpm", BPMS)
def test_plan_triggers_one_tick_earlier_when_rounding_lands_late(bpm):
    plan = plan_hit_timing(ms(2.55, bpm), bpm, allow_padding=True)
    assert plan.ticks == 2  # rounds to 3, lands late, so back to 2
    assert plan.pad_frames == round(ms(0.55, bpm) * DEFAULT_SAMPLE_RATE / 1000)
    assert abs(plan.residual_ms) <= 0.5 * 1000 / DEFAULT_SAMPLE_RATE + 1e-12
    unpadded = plan_hit_timing(ms(2.55, bpm), bpm)
    assert unpadded.ticks == 3
    assert unpadded.residual_ms == pytest.approx(ms(-0.45, bpm))


@pytest.mark.parametrize("bpm", BPMS)
def test_plan_negative_targets(bpm):
    plan = plan_hit_timing(ms(-2.45, bpm), bpm)
    assert plan.ticks == -2
    assert plan.residual_ms == pytest.approx(ms(-0.45, bpm))
    padded = plan_hit_timing(ms(-2.45, bpm), bpm, allow_padding=True)
    assert padded.ticks == -3
    assert padded.pad_ms == pytest.approx(ms(0.55, bpm), abs=0.5 * 1000 / DEFAULT_SAMPLE_RATE)
    assert abs(padded.residual_ms) <= 0.5 * 1000 / DEFAULT_SAMPLE_RATE + 1e-12
    early = plan_hit_timing(ms(-2.6, bpm), bpm, allow_padding=True)
    assert early.ticks == -3 and early.pad_frames > 0


@pytest.mark.parametrize("bpm", BPMS)
def test_plan_padding_never_negative_and_total_is_target(bpm):
    for hundredths in range(-2300, 2301, 37):
        target = ms(hundredths / 100, bpm)
        plan = plan_hit_timing(target, bpm, allow_padding=True)
        assert plan.pad_frames >= 0
        assert -MAX_TICKS <= plan.ticks <= MAX_TICKS
        total = plan.ticks * TICK_MS[bpm] + plan.pad_ms + plan.residual_ms
        assert total == pytest.approx(target, abs=1e-9)
        assert abs(plan.residual_ms) <= 0.5 * 1000 / DEFAULT_SAMPLE_RATE + 1e-9 or plan.ticks == -MAX_TICKS


@pytest.mark.parametrize("bpm", BPMS)
def test_plan_clamps_and_never_pads_out_of_range(bpm):
    for sign in (1, -1):
        plan = plan_hit_timing(sign * ms(24.3, bpm), bpm, allow_padding=True)
        assert plan.ticks == sign * 23
        assert plan.clamped is True
        assert plan.pad_frames == 0 and plan.pad_ms == 0.0
        assert plan.residual_ms == pytest.approx(sign * ms(1.3, bpm))
        exact = plan_hit_timing(Fraction(sign * 23, 384), bpm, allow_padding=True)
        assert exact.ticks == sign * 23
        assert exact.clamped is False
        assert abs(exact.residual_ms) < 1e-9


@pytest.mark.parametrize("bpm", BPMS)
def test_plan_boundary_cannot_trigger_earlier_than_minus_23(bpm):
    plan = plan_hit_timing(ms(-22.8, bpm), bpm, allow_padding=True)
    assert plan.ticks == -23 and plan.clamped is False
    plan = plan_hit_timing(ms(-23.3, bpm), bpm, allow_padding=True)
    assert plan.ticks == -23
    assert plan.clamped is False
    assert plan.pad_frames == 0
    assert plan.residual_ms == pytest.approx(ms(-0.3, bpm))
    plan = plan_hit_timing(ms(23.3, bpm), bpm, allow_padding=True)
    assert plan.ticks == 23 and plan.pad_frames > 0 and plan.clamped is False
    assert plan_hit_timing(ms(23.6, bpm), bpm).clamped is True


@pytest.mark.parametrize("bpm", BPMS)
def test_pcenter_shifts_target_earlier(bpm):
    base = plan_hit_timing(ms(4, bpm), bpm)
    shifted = plan_hit_timing(ms(4, bpm), bpm, pcenter_ms=ms(2, bpm))
    assert base.ticks == 4 and base.residual_ms == pytest.approx(0.0, abs=1e-9)
    assert shifted.ticks == 2
    assert shifted.target_ms == pytest.approx(ms(2, bpm))
    assert plan_hit_timing(ms(1, bpm), bpm, pcenter_ms=ms(3, bpm)).ticks == -2


def test_plan_fraction_target_matches_ms_target():
    for bpm in BPMS:
        a = plan_hit_timing(Fraction(1, 32), bpm)
        assert a.ticks == 12 and a.residual_ms == 0.0 and a.clamped is False
        b = plan_hit_timing(7500 / bpm, bpm)
        assert b.ticks == 12


def test_plan_sample_rate_and_determinism():
    a = plan_hit_timing(10.0, 120, allow_padding=True, sample_rate=48_000)
    b = plan_hit_timing(10.0, 120, allow_padding=True, sample_rate=48_000)
    assert a == b
    assert a.pad_frames == round(a.pad_ms * 48)
    # 10 ms at 120 BPM: 1.92 ticks rounds to 2, lands late, so 1 tick plus padding.
    assert a.ticks == 1
    assert a.pad_ms == pytest.approx(10.0 - 625 / 120, abs=0.5 * 1000 / 48_000)


def test_plan_is_frozen():
    plan = plan_hit_timing(1.0, 120)
    with pytest.raises(AttributeError):
        plan.ticks = 3  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"sample_rate": 0}, ValueError),
        ({"sample_rate": -1}, ValueError),
        ({"sample_rate": 44100.0}, ValueError),
        ({"sample_rate": True}, ValueError),
        ({"pcenter_ms": math.nan}, ValueError),
        ({"pcenter_ms": "1"}, TypeError),
        ({"pcenter_ms": True}, TypeError),
    ],
)
def test_plan_rejects_bad_options(kwargs, error):
    with pytest.raises(error):
        plan_hit_timing(1.0, 120, **kwargs)


@pytest.mark.parametrize("bpm", [0, -1, math.nan, math.inf, True])
def test_plan_rejects_bad_bpm(bpm):
    with pytest.raises((TypeError, ValueError)):
        plan_hit_timing(1.0, bpm)
