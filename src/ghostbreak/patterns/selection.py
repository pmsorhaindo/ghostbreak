"""Generate-and-rank banks and choose informative blind comparisons (#109)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from itertools import combinations, islice

import numpy as np
from scipy.special import expit

from ghostbreak.generator import Break, GrooveTemplate, apply_groove
from ghostbreak.generator.phrases import iter_phrase_banks
from ghostbreak.model.pattern_doc import PatternDocument
from ghostbreak.patterns.features import (
    PATTERN_FEATURE_SPACE,
    pattern_feature_vector,
    pattern_scales,
)
from ghostbreak.patterns.ratings import PatternPreferences

CANDIDATES_PER_SLOT = 4


def preferred_bank(
    model: PatternPreferences,
    seed: int,
    count: int,
    styles: Sequence[str] | None,
    *,
    bars: int,
    groove: float,
    timing_seed: int,
    template: GrooveTemplate | None,
) -> list[Break]:
    """Rank each slot independently, preserving style order and unique hat motifs.

    Score the timing and dynamics at the final index. Return the original breaks
    for sample selection and variant locks, so the writer applies groove once.
    """

    draws = iter_phrase_banks(seed, count, styles, bars=bars)
    banks = list(islice(draws, CANDIDATES_PER_SLOT))

    def utility(pattern: Break, index: int) -> float:
        offsets = None
        if groove:
            pattern, offsets = apply_groove(
                pattern, seed=timing_seed, intensity=groove, pattern_index=index,
                template=template,
            )
        return model.utility(PatternDocument.from_break(pattern, offsets))

    # max keeps the first draw (the ordinary bank) on ties.
    return [
        max(candidates, key=lambda pattern: utility(pattern, index))
        for index, candidates in enumerate(zip(*banks, strict=True))
    ]


def select_active_pairs(
    documents: Sequence[PatternDocument],
    count: int,
    *,
    seed: int,
    model: PatternPreferences | None = None,
) -> list[tuple[PatternDocument, PatternDocument]]:
    """Greedily maximise Bradley–Terry information gain within a batch.

    A pair with standardised difference z contributes p(1-p) zzᵀ to the
    Fisher information. Starting from unit precision, maximise the determinant
    gain at each step. This rewards uncertain outcomes and large contrasts,
    with diminishing returns for directions already covered by this batch.
    A missing model predicts 50/50. Only exact ties use the local seeded order.
    """

    if type(seed) is not int or type(count) is not int:
        raise TypeError("seed and count must be integers")
    if count < 1:
        raise ValueError("count must be positive")
    unique = list({doc.id: doc for doc in documents}.values())
    scales = pattern_scales()
    features = [pattern_feature_vector(doc) / scales for doc in unique]
    pairs = [
        (i, j) for i, j in combinations(range(len(unique)), 2)
        if not np.array_equal(features[i], features[j])
    ]
    if len(pairs) < count:
        raise ValueError("not enough distinct, informative pattern pairs")
    random.Random(seed).shuffle(pairs)
    deltas = np.stack([features[i] - features[j] for i, j in pairs])
    if model is not None:
        margins = deltas @ PATTERN_FEATURE_SPACE.prior_vector(model.weights)
        information = expit(margins) * expit(-margins)
    else:
        information = np.full(len(pairs), 0.25)

    covariance = np.eye(PATTERN_FEATURE_SPACE.dim)
    selected = []
    available = np.ones(len(pairs), dtype=bool)
    for _ in range(count):
        gains = information * np.sum((deltas @ covariance) * deltas, axis=1)
        gains[~available] = -1
        best = int(np.argmax(gains))
        available[best] = False
        i, j = pairs[best]
        selected.append((unique[i], unique[j]))
        # Sherman–Morrison update for the chosen rank-one contribution.
        direction = covariance @ deltas[best]
        covariance -= information[best] * np.outer(direction, direction) / (1 + gains[best])
    return selected
