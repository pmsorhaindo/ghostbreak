"""Run the in-memory timing comparison with python -m ghostbreak.onset.validate."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from ghostbreak.onset.detectors import METHODS, detect
from ghostbreak.onset.synthetic import KINDS, make_clip
from ghostbreak.samples.resample import TARGET_RATE

SEEDS = (0, 1, 2, 3)
LEADS = (0, 37, 251, 769, 1470, 3029, 4410)
SNRS_DB = (20, 40, 60)


@dataclass(frozen=True)
class Result:
    method: str
    total: int
    misses: int
    bias: float
    spread: float
    p95_absolute: float
    worst_absolute: float
    within_174: float
    within_120: float


def summarize(method: str, errors: list[float | None]) -> Result:
    """Signed errors in samples. Misses count against both tick fractions."""

    found = np.array([e for e in errors if e is not None])
    absolute = np.abs(found)

    def within(bpm: int) -> float:
        tick = TARGET_RATE * 60 / (96 * bpm)
        return np.count_nonzero(absolute <= tick) / len(errors)

    if not found.size:
        raise ValueError(f"{method} missed every onset")
    return Result(
        method, len(errors), len(errors) - found.size,
        float(found.mean()), float(found.std()),
        float(np.percentile(absolute, 95)), float(absolute.max()),
        within(174), within(120),
    )


def validate(
    *,
    kinds: tuple[str, ...] = KINDS,
    seeds: tuple[int, ...] = SEEDS,
    leads: tuple[int, ...] = LEADS,
    snrs_db: tuple[int, ...] = SNRS_DB,
    attack_samples: int = 0,
) -> list[Result]:
    """Score each method on the same grid, defaulting to the 336 baseline clips."""

    errors: dict[str, list[float | None]] = {name: [] for name in METHODS}
    for kind, seed, lead, snr in product(kinds, seeds, leads, snrs_db):
        clip = make_clip(
            kind, seed=seed, leading_samples=lead, snr_db=snr, attack_samples=attack_samples
        )
        for method in METHODS:
            time = detect(clip.samples, method).first_transient_s
            error = None if time is None else time * TARGET_RATE - clip.onset_sample
            errors[method].append(error)
    return [summarize(name, values) for name, values in errors.items()]


def _units(samples: float) -> str:
    return f"{samples:.2f} / {samples * 1000 / TARGET_RATE:.3f}"


def _print_rows(group: str, rows: list[Result]) -> None:
    for row in rows:
        print(
            f"| {group} | {row.method} | {row.misses} / {row.total} | {_units(row.bias)} | "
            f"{_units(row.spread)} | {_units(row.p95_absolute)} | "
            f"{_units(row.worst_absolute)} | {row.within_174:.1%} | {row.within_120:.1%} |"
        )


if __name__ == "__main__":
    print("Times in samples / ms. Last two columns are within one tick.")
    print("| Set | Method | Misses / total | Bias | SD | P95 abs | Max abs | 174 BPM | 120 BPM |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    _print_rows("Baseline", validate())
    _print_rows("Soft snare", validate(kinds=("snare",), attack_samples=TARGET_RATE // 100))
