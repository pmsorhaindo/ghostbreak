"""Seeded mono one-shots with a known insertion sample."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ghostbreak.samples.resample import TARGET_RATE

KINDS = ("click", "kick", "snare", "hat")


@dataclass(frozen=True)
class Clip:
    samples: np.ndarray
    onset_sample: int


def make_clip(
    kind: str,
    *,
    seed: int,
    leading_samples: int,
    snr_db: float = 40.0,
    attack_samples: int = 0,
) -> Clip:
    """Add triangular noise throughout, relative to RMS of the 120 ms body.

    Use snr_db=+inf for the clean reference. The insertion index always
    describes the clean signal, even when the prefix contains noise.
    An optional linear fade reaches full gain on its last sample.
    """

    if leading_samples < 0:
        raise ValueError("leading_samples must be non-negative")
    rng = np.random.default_rng(seed)
    t = np.arange(TARGET_RATE * 120 // 1000) / TARGET_RATE
    if kind == "click":
        body = np.zeros_like(t)
        body[0] = 1.0
    elif kind == "kick":
        # Integrate a sweep down to 50 Hz. Start one sample into the sine.
        start_hz = rng.uniform(150, 220)
        u = t + 1 / TARGET_RATE
        cycles = 50 * u + (start_hz - 50) * 0.02 * (1 - np.exp(-u / 0.02))
        body = np.sin(2 * np.pi * cycles) * np.exp(-t / 0.045)
    elif kind == "snare":
        body = rng.standard_normal(t.size) * np.exp(-t / 0.032)
    elif kind == "hat":
        bright = np.diff(rng.standard_normal(t.size + 1))
        body = bright * np.exp(-t / 0.014)
    else:
        raise ValueError(f"choose a kind from {KINDS}")

    if not 0 <= attack_samples <= body.size:
        raise ValueError("attack_samples must fit within the body")
    if attack_samples:
        # A nonzero first gain preserves the labelled insertion sample.
        body[:attack_samples] *= np.arange(1, attack_samples + 1) / attack_samples
    body *= 0.8 / np.max(np.abs(body))
    samples = np.pad(body, (leading_samples, 0))
    noise = rng.random(samples.size) - rng.random(samples.size)
    rms = np.sqrt(np.mean(body**2))
    samples += noise * (np.sqrt(6) * rms * 10 ** (-snr_db / 20))
    return Clip(samples, leading_samples)
