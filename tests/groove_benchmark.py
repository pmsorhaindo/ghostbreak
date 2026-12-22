"""Regenerate the accuracy tables in docs/groove-mining.md. Not collected by pytest.

    PYTHONPATH=src python tests/groove_benchmark.py

Everything is synthetic and seeded. Breaks: ``TRIALS`` per condition, all
conditions sharing the same loops. Each draws BPM from 85-178, swing from 0-6
ticks and snare and hat pocket from -3 to 3, then adds 0.5-tick timing jitter
and 1 dB level noise to every hit of ``planted_break``. Kits are seeds 100
upwards, alternating the two synth families. Timing is scored with the BPM
given; tempo is scored without it, and a miss is an error above 0.3 BPM.

Error is |measured - planted| of the median offset per loop. The table gives its
95th percentile (linear interpolation). Labels are scored per detected hit
against the planted role on its step, the drum when a hat is layered under it;
a hat called percussion counts as wrong.
"""

from __future__ import annotations

import numpy as np

from groove_factory import SR, planted_break, planted_toploop, render_hits
from ghostbreak.groove import analyze_loop, analyze_toploop

SEED = 2026
TRIALS = 24
FIRST_KIT = 100
CONDITIONS = (
    ("Clean", None),
    ("Noise at −50 dB", "noise"),
    ("Saturated", "saturated"),
    ("Room 9 dB under the dry sound", -9.0),
    ("Room 3 dB under the dry sound", -3.0),
    ("Room 3 dB over the dry sound", 3.0),
)
DENSE_BPM = (174, 220, 260, 300)


def family(kit: int) -> str:
    return ("bright-clean", "dark-lofi")[kit % 2]


def degrade(audio: np.ndarray, condition: str | float | None, rng: np.random.Generator):
    """Apply one condition. A number is the room's energy in dB against the dry sound."""

    if condition is None:
        return audio
    if condition == "noise":
        return audio + rng.standard_normal(audio.size) * np.abs(audio).max() * 10 ** (-50 / 20)
    if condition == "saturated":
        return np.tanh(4 * audio / np.abs(audio).max())
    t = np.arange(round(0.25 * SR)) / SR
    impulse = rng.standard_normal(t.size) * np.exp(-t / 0.06)
    impulse *= 10 ** (condition / 20) / np.sqrt(np.sum(impulse**2))
    return audio + np.convolve(audio, impulse)[: audio.size]


def score_breaks(condition: str | float | None) -> tuple[np.ndarray, float, int]:
    """Return p95 errors (snare, top, swing, drag), label accuracy and tempo misses."""

    errors, right, labelled, misses = [], 0, 0, 0
    for trial in range(TRIALS):
        rng = np.random.default_rng([SEED, trial])
        bpm, swing = rng.uniform(85, 178), rng.uniform(0, 6)
        snare, hat = rng.uniform(-3, 3, 2)
        planted = planted_break(swing=swing, snare=snare, hat=hat)
        hits = [(r, s, t + rng.normal(0, 0.5), db + rng.normal(0, 1)) for r, s, t, db in planted]
        kit = FIRST_KIT + trial
        audio = degrade(render_hits(hits, bpm, 4, seed=kit, family=family(kit)), condition, rng)
        misses += abs(analyze_loop(audio, SR).bpm - bpm) > 0.3

        loop = analyze_loop(audio, SR, bpm=bpm)
        top = [
            e.offset_ticks for e in loop.events
            if e.role in ("hat", "perc") and e.position % 2 == 0
        ]
        nan = float("nan")
        errors.append([
            loop.push_pull.get("snare", nan) - snare,
            (np.median(top) if top else nan) - hat,
            (nan if loop.swing_ticks is None else loop.swing_ticks) - swing,
            (nan if loop.ghost_drag is None else loop.ghost_drag) - 2,
        ])
        roles = {step: role for role, step, *_ in planted if role == "hat"}
        roles |= {step: role for role, step, *_ in planted if role != "hat"}
        right += sum(roles.get(e.step) == e.role for e in loop.events)
        labelled += len(loop.events)
    return np.nanpercentile(np.abs(errors), 95, axis=0), right / labelled, misses


def score_dense(bpm: float) -> tuple[float, float, float]:
    """Hats on every sixteenth, −12 dB ghosts. Return ghost recall, p95 ticks and p95 dB."""

    found, ticks, levels = 0, [], []
    for trial in range(TRIALS):
        kit = FIRST_KIT + trial
        hits = planted_toploop(bars=2, pocket=(0, 0, 0, 0))
        audio = render_hits(hits, bpm, 2, seed=kit, family=family(kit))
        top = analyze_toploop(audio, SR, bpm=bpm)
        ghosts = [e for e in top.loop.events if e.position % 4 == 1]
        found += len({e.step for e in ghosts})
        ticks += [abs(e.offset_ticks) for e in ghosts]
        loud = [e.level_db for e in top.loop.events if e.position % 4 == 0]
        levels += [abs(e.level_db - np.median(loud) + 12) for e in ghosts]
    p95 = [float(np.percentile(v, 95)) if v else float("nan") for v in (ticks, levels)]
    return found / (8 * TRIALS), *p95


def main() -> None:
    print("| Condition | Snare | Hat and perc | Swing | Ghost drag | Right label | Tempo misses |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, condition in CONDITIONS:
        errors, labels, misses = score_breaks(condition)
        cells = " | ".join(f"{value:.1f}" for value in errors)
        print(f"| {name} | {cells} | {labels:.0%} | {misses} |")
    print("\n| BPM | Ghosts found | Ghost timing, ticks | Ghost level, dB |")
    print("| ---: | ---: | ---: | ---: |")
    for bpm in DENSE_BPM:
        recall, ticks, level = score_dense(bpm)
        print(f"| {bpm} | {recall:.0%} | {ticks:.1f} | {level:.1f} |")


if __name__ == "__main__":
    main()
