"""Synthetic tests for the #79 kit beam-search solver."""

from __future__ import annotations

import random
from typing import Any

import pytest

from ghostbreak.audition.features import FEATURE_FIELDS, feature_keys
from ghostbreak.generator.patterns import Break
from ghostbreak.kits import build_kits, load_preset
from ghostbreak.kits import solve
from ghostbreak.kits.solve import (
    cohesion_score,
    kit_signature_vector,
    masking_score,
    min_same_track_gap_s,
    pack_bonus_score,
    passes_decay_gate,
    score_partial,
    step_length_s,
    style_fit_score,
    value_to_percentile,
)
from ghostbreak.project.breakbeat import Hit
from ghostbreak.samples import features as sample_features
from ghostbreak.samples.features import CALIBRATION_VERSION, CACHE_VERSION, compute_calibration


# ---------------------------------------------------------------------------
# Synthetic feature rows (dark-lofi / bright-clean families + distractors)
# ---------------------------------------------------------------------------

def _sha(tag: str) -> str:
    return tag.ljust(64, "0")[:64]


def _row(
    *,
    digest: str,
    path: str,
    sample_class: str,
    family: str,
    decay_20db_s: float = 0.08,
    band_sub: float | None = None,
    band_body: float | None = None,
    band_mid: float | None = None,
    band_air: float | None = None,
    one_shot: bool = True,
    subrole: str | None = None,
    signature_jitter: float = 0.0,
    **overrides: float,
) -> dict[str, Any]:
    """Build a cache-shaped row. Families differ on signature axes only."""

    if family == "dark-lofi":
        ceiling = 6200.0 + signature_jitter
        noise = -50.0 - signature_jitter / 1000.0
        tail = 0.05 + signature_jitter / 1e5
        crest = 8.0 + signature_jitter / 500.0
        side = -12.0 - signature_jitter / 200.0
        centroid = {
            "kick": 180.0,
            "snare": 1800.0,
            "hat": 4500.0,
            "perc": 2200.0,
        }[sample_class]
    elif family == "bright-clean":
        ceiling = 17500.0 + signature_jitter
        noise = -72.0 - signature_jitter / 1000.0
        tail = 0.005 + signature_jitter / 1e5
        crest = 14.0 + signature_jitter / 500.0
        side = -28.0 - signature_jitter / 200.0
        centroid = {
            "kick": 220.0,
            "snare": 3200.0,
            "hat": 9000.0,
            "perc": 4000.0,
        }[sample_class]
    else:
        raise ValueError(family)

    # Default band shares: kick heavy sub, snare mid, hat air, perc mid.
    defaults = {
        "kick": (0.55, 0.30, 0.12, 0.03),
        "snare": (0.05, 0.20, 0.50, 0.25),
        "hat": (0.01, 0.04, 0.25, 0.70),
        "perc": (0.08, 0.22, 0.45, 0.25),
    }[sample_class]
    sub, body, mid, air = defaults
    if band_sub is not None:
        sub = band_sub
    if band_body is not None:
        body = band_body
    if band_mid is not None:
        mid = band_mid
    if band_air is not None:
        air = band_air

    timbre = {
        "spectral_centroid_hz": overrides.get("spectral_centroid_hz", centroid),
        "rolloff_95_hz": ceiling * 0.9,
        "bandwidth_ceiling_hz": overrides.get("bandwidth_ceiling_hz", ceiling),
        "band_sub": sub,
        "band_body": body,
        "band_mid": mid,
        "band_air": air,
        "flatness_attack": 0.4,
        "flatness_body": 0.5,
        "early_crest_db": overrides.get("early_crest_db", crest),
        "hit_loudness_db": -18.0,
        "side_mid_ratio_db": overrides.get("side_mid_ratio_db", side),
        "lr_correlation": 0.95,
    }
    envelope = {
        "decay_20db_s": decay_20db_s,
        "decay_40db_s": decay_20db_s * 1.6,
        "noise_floor_db": overrides.get("noise_floor_db", noise),
        "tail_to_floor_s": overrides.get("tail_to_floor_s", tail),
        "flags": [],
        "valid": True,
    }
    return {
        "sha256": digest,
        "path": path,
        "class": sample_class,
        "timbre": timbre,
        "envelope": envelope,
        "pitch": None,
        "one_shot": one_shot,
        "one_shot_reason": None if one_shot else "duration",
        "subrole": subrole,
        "subrole_source": "none" if subrole is None else "filename",
        "cache_version": CACHE_VERSION,
    }


def _family_kit_rows(
    family: str,
    *,
    pack: str,
    seed_tag: str,
    signature_jitter: float = 0.0,
) -> list[dict[str, Any]]:
    roles = ("kick", "snare", "hat", "perc")
    rows = []
    for role in roles:
        tag = f"{seed_tag}-{family}-{role}"
        rows.append(
            _row(
                digest=_sha(tag),
                path=f"{pack}/{role}.wav",
                sample_class=role,
                family=family,
                signature_jitter=signature_jitter,
                subrole="clap" if role == "perc" and family == "bright-clean" else None,
            )
        )
    return rows


def _synthetic_pool() -> list[dict[str, Any]]:
    """Two complete families, plus distractors and a partial pack."""

    rows: list[dict[str, Any]] = []
    rows.extend(_family_kit_rows("dark-lofi", pack="packs/dark_complete", seed_tag="d1"))
    rows.extend(_family_kit_rows("bright-clean", pack="packs/bright_complete", seed_tag="b1"))
    # Second dark/bright sets so diversity and seed sensitivity have choices.
    rows.extend(
        _family_kit_rows(
            "dark-lofi", pack="packs/dark_b", seed_tag="d2", signature_jitter=400.0
        )
    )
    rows.extend(
        _family_kit_rows(
            "bright-clean", pack="packs/bright_b", seed_tag="b2", signature_jitter=800.0
        )
    )

    # Distractor: snare heavy below 90 Hz.
    rows.append(
        _row(
            digest=_sha("distractor-snare-sub"),
            path="packs/bright_complete/snare_boomy.wav",
            sample_class="snare",
            family="bright-clean",
            band_sub=0.55,
            band_body=0.20,
            band_mid=0.15,
            band_air=0.10,
            spectral_centroid_hz=900.0,
        )
    )
    # Distractor: long-tail hat (fails tight decay gates).
    rows.append(
        _row(
            digest=_sha("distractor-hat-long"),
            path="packs/bright_complete/hat_long.wav",
            sample_class="hat",
            family="bright-clean",
            decay_20db_s=0.35,
        )
    )
    # Partial pack: only a snare (for pack-bonus comparison).
    rows.append(
        _row(
            digest=_sha("partial-snare-only"),
            path="packs/snare_only/snare.wav",
            sample_class="snare",
            family="bright-clean",
        )
    )
    # Non one-shot should never enter a kit.
    rows.append(
        _row(
            digest=_sha("loop-kick"),
            path="packs/loops/kick_loop.wav",
            sample_class="kick",
            family="bright-clean",
            one_shot=False,
        )
    )
    return rows


def _calibration_for(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cal = compute_calibration(rows)
    assert cal["calibration_version"] == CALIBRATION_VERSION
    return cal


def _break_with_gaps(*, bpm: int, snare_steps: list[int], style: str = "DnB") -> Break:
    hits: list[Hit] = []
    # Keep other tracks sparse so only snare gaps matter for the gate test.
    hits.append(Hit(0, 1, 120))
    hits.append(Hit(2, 1, 80))
    hits.append(Hit(3, 3, 70))
    for step in snare_steps:
        hits.append(Hit(1, step, 110))
    return Break(style=style, bpm_hint=bpm, hits=tuple(sorted(hits, key=lambda h: (h.step, h.track))))


def _wide_breaks(style: str = "DnB", bpm: int = 172) -> list[Break]:
    """Patterns with large same-track gaps so ordinary decays pass."""

    return [
        Break(
            style=style,
            bpm_hint=bpm,
            hits=(
                Hit(0, 1, 120),
                Hit(0, 17, 110),
                Hit(0, 33, 110),
                Hit(0, 49, 110),
                Hit(1, 5, 120),
                Hit(1, 21, 110),
                Hit(1, 37, 110),
                Hit(1, 53, 110),
                Hit(2, 1, 90),
                Hit(2, 9, 80),
                Hit(2, 17, 80),
                Hit(2, 25, 80),
                Hit(2, 33, 80),
                Hit(2, 41, 80),
                Hit(2, 49, 80),
                Hit(2, 57, 80),
                Hit(3, 3, 70),
                Hit(3, 19, 70),
                Hit(3, 35, 70),
                Hit(3, 51, 70),
            ),
        )
    ]


# ---------------------------------------------------------------------------
# Pure scoring helpers
# ---------------------------------------------------------------------------

def test_step_length_and_decay_gate_at_172_bpm() -> None:
    assert step_length_s(172) == pytest.approx(15 / 172)
    k = 1.5
    snare_300 = _row(
        digest=_sha("snare-300"),
        path="x/snare.wav",
        sample_class="snare",
        family="bright-clean",
        decay_20db_s=0.300,
    )
    wide = _break_with_gaps(bpm=172, snare_steps=[5, 13])  # 8 steps apart
    tight = _break_with_gaps(bpm=172, snare_steps=[5, 7])  # 2 steps apart
    assert min_same_track_gap_s(wide, "snare") == pytest.approx(8 * 15 / 172)
    assert min_same_track_gap_s(tight, "snare") == pytest.approx(2 * 15 / 172)
    assert passes_decay_gate(snare_300, [wide], "snare", k=k)
    assert not passes_decay_gate(snare_300, [tight], "snare", k=k)


def test_value_to_percentile_and_style_fit() -> None:
    anchors = {"p25": 10.0, "p50": 20.0, "p75": 30.0}
    assert value_to_percentile(20.0, anchors) == pytest.approx(50.0)
    assert value_to_percentile(10.0, anchors) == pytest.approx(25.0)
    assert 0.0 <= value_to_percentile(5.0, anchors) <= 25.0

    # Tied anchors: the median stays at 50, whichever neighbour it ties with.
    low = {"p25": 10.0, "p50": 10.0, "p75": 30.0}
    high = {"p25": 10.0, "p50": 30.0, "p75": 30.0}
    assert value_to_percentile(10.0, low) == value_to_percentile(30.0, high) == 50.0
    assert value_to_percentile(30.0, low) == 75.0 and value_to_percentile(10.0, high) == 25.0
    assert value_to_percentile(20.0, high) == pytest.approx(37.5)
    # No spread at all, also when only rounding separates the anchors.
    for flat in ((10.0, 10.0, 10.0), (0.0, 0.0, 0.0), (10.0, 10.0, 10.0 + 2e-15)):
        tied = dict(zip(("p25", "p50", "p75"), flat, strict=True))
        for value in (0.0, 9.0, 10.0, 1e6):
            assert value_to_percentile(value, tied) == 50.0

    rows = _synthetic_pool()
    cal = _calibration_for(rows)
    preset = load_preset("DnB")
    dark_kick = next(r for r in rows if r["sha256"] == _sha("d1-dark-lofi-kick"))
    bright_kick = next(r for r in rows if r["sha256"] == _sha("b1-bright-clean-kick"))
    # Jungle folklore prefers lower bandwidth ceilings; dark should fit better.
    jungle = load_preset("jungle")
    assert style_fit_score(dark_kick, "kick", jungle, cal) >= style_fit_score(
        bright_kick, "kick", jungle, cal
    )
    _ = preset  # DnB loaded to ensure folklore JSON still parses in this path.


def test_matched_family_outscores_mixed_and_distractors() -> None:
    rows = _synthetic_pool()
    cal = _calibration_for(rows)
    preset = load_preset("jungle")

    def pick(tag: str) -> dict[str, Any]:
        return next(r for r in rows if r["sha256"] == _sha(tag))

    matched = {
        "kick": pick("d1-dark-lofi-kick"),
        "snare": pick("d1-dark-lofi-snare"),
        "hat": pick("d1-dark-lofi-hat"),
        "perc": pick("d1-dark-lofi-perc"),
    }
    mixed = {
        "kick": pick("d1-dark-lofi-kick"),
        "snare": pick("b1-bright-clean-snare"),
        "hat": pick("d1-dark-lofi-hat"),
        "perc": pick("b1-bright-clean-perc"),
    }
    matched_scores = score_partial(matched, preset=preset, calibration=cal, features=rows)
    mixed_scores = score_partial(mixed, preset=preset, calibration=cal, features=rows)
    assert matched_scores.total > mixed_scores.total
    assert matched_scores.cohesion > mixed_scores.cohesion

    # Boomy snare raises the sub-90 Hz masking term.
    boom = {
        "kick": pick("b1-bright-clean-kick"),
        "snare": pick("distractor-snare-sub"),
        "hat": pick("b1-bright-clean-hat"),
        "perc": pick("b1-bright-clean-perc"),
    }
    clean = {
        "kick": pick("b1-bright-clean-kick"),
        "snare": pick("b1-bright-clean-snare"),
        "hat": pick("b1-bright-clean-hat"),
        "perc": pick("b1-bright-clean-perc"),
    }
    boom_scores = score_partial(boom, preset=preset, calibration=cal, features=rows)
    clean_scores = score_partial(clean, preset=preset, calibration=cal, features=rows)
    assert boom_scores.masking > clean_scores.masking
    assert boom_scores.details["masking_snare_sub"] > clean_scores.details["masking_snare_sub"]
    assert clean_scores.total > boom_scores.total


def test_pack_bonus_complete_folder_outranks_snare_only() -> None:
    rows = _synthetic_pool()
    cal = _calibration_for(rows)
    preset = load_preset("DnB")

    def pick(tag: str) -> dict[str, Any]:
        return next(r for r in rows if r["sha256"] == _sha(tag))

    complete = {
        "kick": pick("b1-bright-clean-kick"),
        "snare": pick("b1-bright-clean-snare"),
        "hat": pick("b1-bright-clean-hat"),
        "perc": pick("b1-bright-clean-perc"),
    }
    # Same timbre family for the snare, but the snare comes from a 1-role folder
    # while the other roles stay in the complete pack — share drops and
    # completeness of the modal folder is lower when snare_only wins the mode.
    partial_snare = {
        "kick": pick("b1-bright-clean-kick"),
        "snare": pick("partial-snare-only"),
        "hat": pick("b1-bright-clean-hat"),
        "perc": pick("b1-bright-clean-perc"),
    }
    # Force equal style/cohesion/masking by comparing pack terms directly.
    complete_bonus, complete_details = pack_bonus_score(complete, rows)
    partial_bonus, partial_details = pack_bonus_score(partial_snare, rows)
    assert complete_bonus > partial_bonus
    assert complete_details["pack_completeness"] == pytest.approx(1.0)
    assert partial_details["pack_completeness"] < 1.0 or partial_details["pack_share"] < 1.0

    complete_scores = score_partial(complete, preset=preset, calibration=cal, features=rows)
    partial_scores = score_partial(
        partial_snare, preset=preset, calibration=cal, features=rows
    )
    assert complete_scores.pack_bonus > partial_scores.pack_bonus
    assert complete_scores.total > partial_scores.total


def test_masking_clap_uses_dedicated_detail_key() -> None:
    rows = _synthetic_pool()
    clap_kit = {
        "kick": next(r for r in rows if r["sha256"] == _sha("b1-bright-clean-kick")),
        "snare": next(r for r in rows if r["sha256"] == _sha("b1-bright-clean-snare")),
        "hat": next(r for r in rows if r["sha256"] == _sha("b1-bright-clean-hat")),
        "perc": next(r for r in rows if r["sha256"] == _sha("b1-bright-clean-perc")),
    }
    assert clap_kit["perc"]["subrole"] == "clap"
    _, details = masking_score(clap_kit)
    assert "masking_snare_clap_mid" in details
    assert "masking_snare_perc_mid" not in details


# ---------------------------------------------------------------------------
# Search / diversity / determinism
# ---------------------------------------------------------------------------

def test_build_kits_deterministic_and_row_shuffle_invariant() -> None:
    rows = _synthetic_pool()
    cal = _calibration_for(rows)
    breaks = _wide_breaks()
    preset = load_preset("jungle")
    seed = 39

    first = build_kits(breaks, rows, preset, n=2, seed=seed, calibration=cal)
    second = build_kits(breaks, rows, preset, n=2, seed=seed, calibration=cal)
    assert [built.kit for built in first] == [built.kit for built in second]
    assert [built.scores.total for built in first] == [
        built.scores.total for built in second
    ]

    shuffled = list(rows)
    rng = random.Random(7)
    rng.shuffle(shuffled)
    third = build_kits(breaks, shuffled, preset, n=2, seed=seed, calibration=cal)
    assert [built.kit for built in third] == [built.kit for built in first]


def test_different_seed_changes_a_choice_when_alternatives_exist() -> None:
    rows = _synthetic_pool()
    cal = _calibration_for(rows)
    breaks = _wide_breaks()
    preset = load_preset("jungle")
    a = build_kits(breaks, rows, preset, n=2, seed=1, calibration=cal)
    b = build_kits(breaks, rows, preset, n=2, seed=2, calibration=cal)
    ids_a = {(kit.kit.core["kick"].sha256, kit.kit.core["snare"].sha256) for kit in a}
    ids_b = {(kit.kit.core["kick"].sha256, kit.kit.core["snare"].sha256) for kit in b}
    assert ids_a != ids_b or [k.kit for k in a] != [k.kit for k in b]


def test_kits_do_not_mix_families() -> None:
    rows = _synthetic_pool()
    cal = _calibration_for(rows)
    breaks = _wide_breaks(style="jungle", bpm=165)
    preset = load_preset("jungle")
    result = build_kits(breaks, rows, preset, n=2, seed=11, calibration=cal)
    for built in result:
        ceilings = [
            built.kit.core[role].sha256
            for role in ("kick", "snare", "hat", "perc")
            if role in built.kit.core
        ]
        by_hash = {row["sha256"]: row for row in rows}
        family_ceilings = [
            by_hash[digest]["timbre"]["bandwidth_ceiling_hz"] for digest in ceilings
        ]
        # Dark ~6200, bright ~17500 — a mixed kit would span both.
        assert max(family_ceilings) - min(family_ceilings) < 2000.0


def test_long_tail_hat_rejected_by_decay_gate_reason() -> None:
    rows = _synthetic_pool()
    cal = _calibration_for(rows)
    # Tight hat gaps (~2 steps at 172 BPM → ~0.26 s with k=1.5).
    breaks = [
        Break(
            style="DnB",
            bpm_hint=172,
            hits=(
                Hit(0, 1, 120),
                Hit(0, 17, 110),
                Hit(1, 5, 120),
                Hit(1, 21, 110),
                Hit(2, 1, 90),
                Hit(2, 3, 80),
                Hit(2, 5, 80),
                Hit(2, 7, 80),
                Hit(3, 3, 70),
                Hit(3, 19, 70),
            ),
        )
    ]
    preset = load_preset("DnB")
    long_hat = next(r for r in rows if r["sha256"] == _sha("distractor-hat-long"))
    assert not passes_decay_gate(long_hat, breaks, "hat", k=preset.k)

    result = build_kits(breaks, rows, preset, n=1, seed=3, calibration=cal)
    chosen_hat = result.kits[0].kit.core["hat"].sha256
    assert chosen_hat != _sha("distractor-hat-long")


def test_no_variant_candidates_returns_core_only() -> None:
    # Pool with only one sample per core role and no open-hat / second-perc extras.
    rows = _family_kit_rows("bright-clean", pack="solo", seed_tag="solo")
    # Ensure no open_hat subrole exists.
    for row in rows:
        row["subrole"] = None
    cal = _calibration_for(rows)
    breaks = _wide_breaks()
    preset = load_preset("house")
    result = build_kits(breaks, rows, preset, n=1, seed=5, calibration=cal)
    assert len(result.kits) == 1
    assert result.kits[0].kit.variants == {}
    assert set(result.kits[0].kit.core) >= {"kick", "snare", "hat"}
    assert result.kits[0].scores.total == result.kits[0].scores.total  # exposed


def test_forced_reuse_reported_with_single_kick() -> None:
    rows = [
        _row(
            digest=_sha("only-kick"),
            path="one/kick.wav",
            sample_class="kick",
            family="bright-clean",
        ),
        _row(
            digest=_sha("snare-a"),
            path="one/snare_a.wav",
            sample_class="snare",
            family="bright-clean",
        ),
        _row(
            digest=_sha("snare-b"),
            path="one/snare_b.wav",
            sample_class="snare",
            family="bright-clean",
            spectral_centroid_hz=3500.0,
        ),
        _row(
            digest=_sha("hat-a"),
            path="one/hat_a.wav",
            sample_class="hat",
            family="bright-clean",
        ),
        _row(
            digest=_sha("hat-b"),
            path="one/hat_b.wav",
            sample_class="hat",
            family="bright-clean",
            spectral_centroid_hz=9500.0,
        ),
        _row(
            digest=_sha("perc-a"),
            path="one/perc_a.wav",
            sample_class="perc",
            family="bright-clean",
        ),
        _row(
            digest=_sha("perc-b"),
            path="one/perc_b.wav",
            sample_class="perc",
            family="bright-clean",
            spectral_centroid_hz=4200.0,
        ),
    ]
    cal = _calibration_for(rows)
    breaks = _wide_breaks()
    preset = load_preset("DnB")
    result = build_kits(breaks, rows, preset, n=2, seed=9, calibration=cal)
    assert len(result.kits) == 2
    assert result.kits[0].kit.core["kick"].sha256 == _sha("only-kick")
    assert result.kits[1].kit.core["kick"].sha256 == _sha("only-kick")
    assert "kick" in result.forced_reuse
    assert _sha("only-kick") in result.forced_reuse["kick"]


def test_independent_snare_freshness_when_kick_exhausted() -> None:
    """1 kick + 2 snares + 2 hats: snares stay distinct; only kick is forced."""

    rows = [
        _row(
            digest=_sha("only-kick"),
            path="pool/kick.wav",
            sample_class="kick",
            family="bright-clean",
        ),
        _row(
            digest=_sha("snare-best"),
            path="pool/snare_best.wav",
            sample_class="snare",
            family="bright-clean",
            spectral_centroid_hz=3400.0,
            early_crest_db=15.0,
        ),
        _row(
            digest=_sha("snare-other"),
            path="pool/snare_other.wav",
            sample_class="snare",
            family="bright-clean",
            spectral_centroid_hz=2800.0,
            early_crest_db=11.0,
        ),
        _row(
            digest=_sha("hat-a"),
            path="pool/hat_a.wav",
            sample_class="hat",
            family="bright-clean",
        ),
        _row(
            digest=_sha("hat-b"),
            path="pool/hat_b.wav",
            sample_class="hat",
            family="bright-clean",
            spectral_centroid_hz=9500.0,
        ),
        _row(
            digest=_sha("perc-a"),
            path="pool/perc_a.wav",
            sample_class="perc",
            family="bright-clean",
        ),
    ]
    cal = _calibration_for(rows)
    breaks = _wide_breaks()
    preset = load_preset("DnB")
    result = build_kits(breaks, rows, preset, n=2, seed=17, calibration=cal)
    assert len(result.kits) == 2
    snares = {built.kit.core["snare"].sha256 for built in result}
    assert snares == {_sha("snare-best"), _sha("snare-other")}
    assert "snare" not in result.forced_reuse
    assert "kick" in result.forced_reuse
    assert result.forced_reuse["kick"] == (_sha("only-kick"),)


def test_empty_perc_pool_raises_value_error_naming_perc() -> None:
    rows = [
        _row(
            digest=_sha("k"),
            path="x/kick.wav",
            sample_class="kick",
            family="bright-clean",
        ),
        _row(
            digest=_sha("s"),
            path="x/snare.wav",
            sample_class="snare",
            family="bright-clean",
        ),
        _row(
            digest=_sha("h"),
            path="x/hat.wav",
            sample_class="hat",
            family="bright-clean",
        ),
        # Perc exists but fails the tight decay gate.
        _row(
            digest=_sha("p-long"),
            path="x/perc.wav",
            sample_class="perc",
            family="bright-clean",
            decay_20db_s=0.40,
        ),
    ]
    cal = _calibration_for(rows)
    # 2-step perc gaps at 172 BPM → k*gap ≈ 0.26 s; 400 ms perc fails.
    breaks = [
        Break(
            style="DnB",
            bpm_hint=172,
            hits=(
                Hit(0, 1, 120),
                Hit(0, 17, 110),
                Hit(1, 5, 120),
                Hit(1, 21, 110),
                Hit(2, 1, 90),
                Hit(2, 9, 80),
                Hit(3, 3, 70),
                Hit(3, 5, 70),
            ),
        )
    ]
    preset = load_preset("DnB")
    with pytest.raises(ValueError, match=r"role 'perc'.*decay_rejected") as exc:
        build_kits(breaks, rows, preset, n=1, seed=1, calibration=cal)
    message = str(exc.value)
    assert "pool=" in message
    assert "one_shot_rejected=" in message
    assert "decay_rejected=" in message


def test_empty_hat_pool_raises_value_error_naming_hat() -> None:
    rows = [
        _row(
            digest=_sha("k"),
            path="x/kick.wav",
            sample_class="kick",
            family="bright-clean",
        ),
        _row(
            digest=_sha("s"),
            path="x/snare.wav",
            sample_class="snare",
            family="bright-clean",
        ),
        _row(
            digest=_sha("p"),
            path="x/perc.wav",
            sample_class="perc",
            family="bright-clean",
        ),
        # Hat exists but fails one_shot.
        _row(
            digest=_sha("h"),
            path="x/hat.wav",
            sample_class="hat",
            family="bright-clean",
            one_shot=False,
        ),
    ]
    cal = _calibration_for([r for r in rows if r["one_shot"]])
    breaks = _wide_breaks()
    preset = load_preset("DnB")
    with pytest.raises(ValueError, match=r"role 'hat'"):
        build_kits(breaks, rows, preset, n=1, seed=1, calibration=cal)


def test_mmr_returns_distinct_kits_and_component_scores() -> None:
    rows = _synthetic_pool()
    cal = _calibration_for(rows)
    breaks = _wide_breaks()
    preset = load_preset("jungle")
    result = build_kits(breaks, rows, preset, n=2, seed=13, calibration=cal)
    assert len(result.kits) == 2
    assert result.kits[0].kit != result.kits[1].kit
    kicks = {built.kit.core["kick"].sha256 for built in result}
    snares = {built.kit.core["snare"].sha256 for built in result}
    assert len(kicks) == 2
    assert len(snares) == 2
    sigs = [
        kit_signature_vector(
            {
                role: next(
                    r for r in rows if r["sha256"] == built.kit.core[role].sha256
                )
                for role in built.kit.core
            }
        )
        for built in result
    ]
    assert sigs[0] != sigs[1]
    weights = preset.weights
    for built in result:
        scores = built.scores
        assert scores.total == pytest.approx(
            weights["style_fit"] * scores.style_fit
            + weights["cohesion"] * scores.cohesion
            + weights["pack_bonus"] * scores.pack_bonus
            - weights["masking"] * scores.masking
        )


def test_cohesion_helper_reports_signature_spread() -> None:
    rows = _synthetic_pool()
    cal = _calibration_for(rows)
    matched = {
        role: next(r for r in rows if r["sha256"] == _sha(f"d1-dark-lofi-{role}"))
        for role in ("kick", "snare", "hat", "perc")
    }
    mixed = {
        "kick": next(r for r in rows if r["sha256"] == _sha("d1-dark-lofi-kick")),
        "snare": next(r for r in rows if r["sha256"] == _sha("b1-bright-clean-snare")),
        "hat": next(r for r in rows if r["sha256"] == _sha("d1-dark-lofi-hat")),
        "perc": next(r for r in rows if r["sha256"] == _sha("b1-bright-clean-perc")),
    }
    matched_c, matched_d = cohesion_score(matched, cal)
    mixed_c, mixed_d = cohesion_score(mixed, cal)
    assert matched_c > mixed_c
    assert mixed_d["spread_bandwidth_ceiling_hz"] > matched_d["spread_bandwidth_ceiling_hz"]


def test_select_samples_and_plan_variants_defaults_untouched() -> None:
    """#79 must not change #38 / #64 call signatures (smoke check)."""

    import inspect

    from ghostbreak.generator.variants import plan_variants
    from ghostbreak.samples.selection import select_samples

    select_params = inspect.signature(select_samples).parameters
    plan_params = inspect.signature(plan_variants).parameters
    assert list(select_params) == ["breaks", "rows", "seed"]
    assert "seed" in plan_params


def test_preference_fields_have_a_single_source_of_truth() -> None:
    assert solve._PREFERENCE_FIELDS is sample_features.CALIBRATION_FIELDS
    assert FEATURE_FIELDS is sample_features.CALIBRATION_FIELDS
    assert len(solve._rows_feature_vector({})) == len(feature_keys())


# ---------------------------------------------------------------------------
# One scorer per solve
# ---------------------------------------------------------------------------


def _pack_library(size: int) -> list[dict[str, Any]]:
    """Seeded rows over mixed packs, with missing values and a sha in two classes."""

    rng = random.Random(size)
    rows = []
    for index in range(size):
        sample_class = ("kick", "snare", "hat", "perc")[index % 4]
        row = _row(
            digest=_sha(f"{index:05d}"),
            path=f"pack{rng.randrange(1 + size // 6)}/{index}.wav",
            sample_class=sample_class,
            family=rng.choice(("dark-lofi", "bright-clean")),
            decay_20db_s=rng.uniform(0.02, 0.09),
            band_sub=rng.random(),
            band_mid=rng.random(),
            signature_jitter=rng.uniform(0.0, 900.0),
            subrole=rng.choice((None, "open_hat")) if sample_class == "hat" else None,
        )
        if rng.random() < 0.2:
            row["timbre"]["early_crest_db"] = None
        rows.append(row)
    rows.append({**rows[0], "class": "perc", "path": "elsewhere/copy.wav"})
    return rows


def _reference_total(kit_rows, preset, calibration, library, preference) -> float:
    """The score written out from its definition, with nothing shared between kits."""

    from ghostbreak.kits.preferences import preference_score

    style = 0.0
    for role, row in kit_rows.items():
        style += style_fit_score(row, solve._style_role(role), preset, calibration)
    folders = [row["path"].rpartition("/")[0] or "." for row in kit_rows.values()]
    best = max(set(folders), key=lambda folder: (folders.count(folder), folder))
    classes = {
        row["class"] for row in library if (row["path"].rpartition("/")[0] or ".") == best
    }
    pack = folders.count(best) / len(folders) * (len(classes) / 4.0)
    weights = preset.weights
    total = (
        weights["style_fit"] * style
        + weights["cohesion"] * cohesion_score(kit_rows, calibration)[0]
        + weights["pack_bonus"] * pack
        - weights["masking"] * masking_score(kit_rows)[0]
    )
    if preference is not None:
        total += preference_score(
            solve._rows_feature_vector(kit_rows), preference, calibration=calibration
        )
    return total


@pytest.mark.parametrize("with_preference", (False, True))
def test_shared_scorer_gives_exactly_the_per_kit_scores(with_preference: bool) -> None:
    library = _pack_library(60)
    calibration = _calibration_for(library)
    preset = load_preset("DnB")
    preference = (
        {key: 0.01 * (index % 7 - 3) for index, key in enumerate(feature_keys())}
        if with_preference
        else None
    )
    scorer = solve._KitScorer(
        preset=preset,
        calibration=calibration,
        features=library,
        preference_weights=preference,
    )
    rng = random.Random(4)
    roles = ("kick", "snare", "hat", "perc", "open_hat", "alt_snare")
    for _ in range(200):
        chosen = {
            role: rng.choice(
                [row for row in library if row["class"] == solve._style_role(role)]
            )
            for role in roles[: rng.randint(1, len(roles))]
        }
        shared = scorer.score(chosen)
        # Exact, not approx: a last-bit change can reorder the beam.
        assert shared.total == _reference_total(
            chosen, preset, calibration, library, preference
        )
        assert shared == score_partial(
            chosen,
            preset=preset,
            calibration=calibration,
            features=library,
            preference_weights=preference,
        )


def test_solve_reads_each_library_folder_a_fixed_number_of_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scoring must not rescan the library per candidate (it was quadratic)."""

    calls = 0
    original = solve.pack_folder

    def counting(path: str) -> str:
        nonlocal calls
        calls += 1
        return original(path)

    monkeypatch.setattr(solve, "pack_folder", counting)
    library = _pack_library(120)
    build_kits(
        _wide_breaks(), library, load_preset("DnB"), n=2, seed=1,
        calibration=_calibration_for(library),
    )
    # Once to index the library, then once per row object and role class.
    assert len(library) <= calls <= 6 * len(library)
