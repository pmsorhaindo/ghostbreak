"""Synthetic preference learning, active comparisons and bank selection (#109)."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace
from itertools import combinations, islice

import numpy as np
import pytest

from ghostbreak.audition.pattern_cli import main as audition
from ghostbreak.audition.pattern_session import generate_candidate_pairs
from ghostbreak.generator import apply_groove, generate_phrase_bank
from ghostbreak.generator.phrases import iter_phrase_banks
from ghostbreak.model.generate import generate_pattern_bank
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.patterns.features import PATTERN_FEATURE_SPACE, standardised_pattern_difference
from ghostbreak.patterns.learn import PATTERN_WEIGHTS_FILE, save_pattern_weights
from ghostbreak.patterns.ratings import AuditionPair, fit_pattern_preferences
from ghostbreak.patterns.selection import preferred_bank, select_active_pairs
from ghostbreak.project.bank import TRIG_MASK, _audio_offset
from ghostbreak.project.kitbanks import main as banks
from test_kitbanks import _library, _rows


@pytest.fixture
def card(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = _rows(2)
    _library(tmp_path / "pool", rows)
    (tmp_path / "index.json").write_text(json.dumps(rows))

    def write(name, *args):
        return banks([
            str(tmp_path), "--pool", "pool", "--index", "index.json", "--seed", "39",
            "--set", name, "--project", "BREAKS", *args,
        ])

    return write


# SHA-256 over all sixteen bank payloads, captured on main at d635b9a.
@pytest.mark.parametrize(("options", "digest"), [
    ([], "e7f36285d59aefc8aa0ccb85580975acafd6c6630d5d67befd68b0975d053bbd"),
    (["--count", "1"], "77bfdbf89fb39bc31e5c5841621d4009dcacc27207964144eedbd00c632ff3d1"),
    (["--kits", "2", "--count", "7", "--groove", "0.6", "--micro-timing"],
     "49ad91a38cb1fce3f4fad8c7e4ae21cc60d422f06e7ee6b538991b798134b5ae"),
    (["--bars", "8"], "a45545897f01ac5299aed44b2148d4fc9a0ea4df4be29c93a25fa7ffd167ae19"),
    (["--bars", "16"], "8b873c54b9a8ad25e350181f27e7c6814d3419d2b4dcd613e238b11d5ba4922f"),
])
def test_no_prefer_matches_main_even_with_bad_private_fit(card, tmp_path, options, digest):
    PATTERN_WEIGHTS_FILE.parent.mkdir(parents=True)
    PATTERN_WEIGHTS_FILE.write_text("invalid")
    assert card("PLAIN", *options) == 0
    payloads = sorted((tmp_path / "PLAIN/BREAKS").glob("bank*.work"))
    assert len(payloads) == 16
    assert hashlib.sha256(b"".join(p.read_bytes() for p in payloads)).hexdigest() == digest


@pytest.fixture(scope="module")
def fits():
    # Opposite listeners vote on the same within-style contrasts, never on seed 39.
    votes = []
    for seed in range(3):
        for style in ("jungle", "house", "DnB", "groovier techno"):
            docs = sorted(generate_pattern_bank(seed, 8, [style]), key=lambda d: len(d.to_break().hits))
            votes.append(AuditionPair(docs[-1], docs[0], vote="1"))
    return tuple(
        fit_pattern_preferences([replace(v, vote=vote) for v in votes], lambda_grid=(1.0,), n_folds=3)
        for vote in ("1", "2")
    )


def _trigs(bank):
    # Read the four 64-step trig masks in each pattern directly from the bank.
    def mask(pattern, track):
        start = _audio_offset(pattern, track) + TRIG_MASK
        return int.from_bytes(bank[start : start + 8], "big")

    return [tuple(mask(i, track) for track in range(4)) for i in range(16)]


def test_learned_preferences_change_written_trigs_in_both_directions(card, tmp_path, fits):
    dense, sparse = fits
    save_pattern_weights(dense)
    save_pattern_weights(sparse, tmp_path / "sparse.json")
    assert card("BASE") == card("DENSE", "--prefer") == 0
    assert card("SPARSE", "--prefer", "sparse.json", "--kits", "2") == 0

    def masks(name, index=1):
        return _trigs((tmp_path / name / "BREAKS" / f"bank{index:02}.work").read_bytes())

    assert masks("SPARSE") == masks("SPARSE", 2)
    totals = [sum(t.bit_count() for p in masks(name) for t in p) for name in ("SPARSE", "BASE", "DENSE")]
    assert totals[0] + 30 < totals[1] < totals[2] - 30
    assert card("AGAIN", "--prefer", str(PATTERN_WEIGHTS_FILE)) == 0
    assert masks("AGAIN") == masks("DENSE")


@pytest.mark.parametrize("bars", [4, 8, 16])
def test_ranking_keeps_styles_distinct_motifs_and_best_grooved_utility(fits, bars):
    dense, _ = fits
    intensity = 0.8 if bars == 4 else 0
    chosen = preferred_bank(
        dense, 39, 16, None, bars=bars, groove=intensity, timing_seed=103, template=None,
    )
    draws = list(islice(iter_phrase_banks(39, bars=bars), 4))
    assert [p.style for p in chosen] == [p.style for p in draws[0]]
    assert len({tuple(h.step for h in p.hits if h.track == 2) for p in chosen}) == 16

    def score(p, index):
        shaped, ticks = apply_groove(p, seed=103, intensity=intensity, pattern_index=index)
        return dense.utility(PatternDocument.from_break(shaped, ticks))

    for i, winner in enumerate(chosen):
        assert winner == max((bank[i] for bank in draws), key=lambda p: score(p, i))


def test_ties_keep_default_and_zero_fit_preserves_milestone(card, tmp_path):
    prior = PATTERN_FEATURE_SPACE.default_prior()
    prior["density.aux"] = 1  # constant across the generated bank
    assert preferred_bank(
        fit_pattern_preferences([], prior), 8, 16, None, bars=4, groove=0, timing_seed=8, template=None,
    ) == generate_phrase_bank(8)
    save_pattern_weights(fit_pattern_preferences([]))
    assert card("ONE", "--count", "1") == card("ZERO", "--count", "1", "--prefer") == 0
    original = (tmp_path / "ONE/BREAKS/bank01.work").read_bytes()
    assert original == (tmp_path / "ZERO/BREAKS/bank01.work").read_bytes()
    save_pattern_weights(fit_pattern_preferences([], {**prior, "density.overall": 1}))
    assert card("CHOSEN", "--count", "1", "--prefer") == 0
    assert original != (tmp_path / "CHOSEN/BREAKS/bank01.work").read_bytes()


def test_bad_preference_file_fails_before_writing(card, tmp_path, capsys):
    assert card("MISSING", "--prefer") == 2
    assert "no pattern weights" in capsys.readouterr().err
    payload = fit_pattern_preferences([]).to_json()
    (tmp_path / "kit.json").write_text(json.dumps({**payload, "space": "kit"}))
    assert card("WRONG", "--prefer", "kit.json") == 2
    assert "expected 'pattern'" in capsys.readouterr().err
    assert not (tmp_path / "MISSING").exists() and not (tmp_path / "WRONG").exists()


def test_active_batch_maximises_information_at_each_step(fits):
    model, _ = fits
    docs = generate_pattern_bank(80, 8, ["jungle"], groove_intensity=0.5)
    selected = select_active_pairs(docs, 5, seed=3, model=model)

    # Independent reference: recompute each possible determinant from scratch.
    precision = np.eye(PATTERN_FEATURE_SPACE.dim)
    contributions = {}
    for i, j in combinations(range(len(docs)), 2):
        a, b = docs[i], docs[j]
        p = model.probability_a_preferred(a, b)
        z = standardised_pattern_difference(a, b)
        contributions[i, j] = p * (1 - p) * np.outer(z, z)
    for a, b in selected:
        gains = {key: np.linalg.slogdet(precision + v)[1] for key, v in contributions.items()}
        chosen = docs.index(a), docs.index(b)
        assert gains[chosen] == pytest.approx(max(gains.values()))
        precision += contributions.pop(chosen)
    assert selected != select_active_pairs(docs, 5, seed=3)


def test_active_cold_start_extremes_and_seeded_ties():
    docs = generate_pattern_bank(13, 6)
    a, b = max(combinations(docs, 2), key=lambda ab: np.linalg.norm(standardised_pattern_difference(*ab)))
    state = random.getstate()
    assert select_active_pairs(docs, 1, seed=4) == [(a, b)]
    # Different ids with exactly the same features have no information between
    # them, and exactly equal information when compared to the third document.
    twin = replace(a, bpm_hint=a.bpm_hint + 1)
    pool = [a, twin, b, b]
    draws = [select_active_pairs(pool, 2, seed=i) for i in range(10)]
    assert {pairs[0][0].id for pairs in draws} == {a.id, twin.id}
    assert all({(x.id, y.id) for x, y in pairs} == {(a.id, b.id), (twin.id, b.id)} for pairs in draws)
    assert select_active_pairs(pool, 2, seed=4) == draws[4]
    assert random.getstate() == state
    with pytest.raises(ValueError, match="informative"):
        select_active_pairs(pool, 3, seed=4)


@pytest.mark.parametrize(("count", "seed", "error"), [
    (True, 1, TypeError), (1, False, TypeError), (0, 1, ValueError), (1, 0, ValueError),
])
def test_active_rejects_bad_requests(count, seed, error):
    with pytest.raises(error):
        select_active_pairs([], count, seed=seed)


def test_active_session_keeps_full_batch_unique_and_default_adjacent(fits):
    model, _ = fits
    default = generate_candidate_pairs(8, 3)
    bank = generate_pattern_bank(8, 4, ["jungle"], groove_intensity=0.5)
    assert [(p.pattern_a, p.pattern_b) for p in default] == list(zip(bank, bank[1:]))
    options = dict(active=True, model=model, bpm=140, scale="1/2X")
    pairs = generate_candidate_pairs(8, 15, **options)
    assert generate_candidate_pairs(8, 3, **options) == pairs[:3]
    assert len({frozenset((p.pattern_a.id, p.pattern_b.id)) for p in pairs}) == 15
    assert all(p.tempo == 140 and p.scale == "1/2X" and p.pattern_a != p.pattern_b for p in pairs)
    with pytest.raises(ValueError, match="active"):
        generate_candidate_pairs(8, 2, model=model)


@pytest.mark.parametrize("use_fit", [False, True])
def test_active_cli_blinds_selected_pairs_and_one_repeat(tmp_path, monkeypatch, fits, use_fit):
    monkeypatch.chdir(tmp_path)
    model = fits[0] if use_fit else None
    if use_fit:
        save_pattern_weights(model)
    assert audition(["--seed", "42", "--pairs", "2", "--active", "--export-only",
                     "--session-root", "sessions"]) == 0
    mapping = json.loads(next(tmp_path.glob("sessions/*/blind_mapping.json")).read_text())
    trials = mapping["trials"]
    pairs = generate_candidate_pairs(42, 2, active=True, model=model)
    assert len(trials) == 3 and sum(t["is_repeat"] for t in trials) == 1
    assert {frozenset(t["label_to_pattern"].values()) for t in trials} == {
        frozenset((p.pattern_a.id, p.pattern_b.id)) for p in pairs
    }
    assert audition(["--seed", "42", "--active", "missing.json"]) == 2
