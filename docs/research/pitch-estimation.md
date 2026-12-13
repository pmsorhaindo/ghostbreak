# Pitch of isolated drum hits (#25)

**Use the interpolated spectrum peak with an autocorrelation check.** It gave
the smallest sweep errors and covered the short 40 Hz bodies in this
[synthetic test](../../tests/test_pitch_estimation.py). Real hits are **unverified**.

| Method | Body | Kick start | Kick end | Octave errors | False voiced | 40 Hz, 2,048 samples | 40 Hz, 3,528 samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Spectrum** | 0.35 / 1.62 | 5.19 / 8.72 | 1.07 / 4.11 | 0/36 | 0/64 | 8.05 / 12.91 | 0.41 / 0.68 |
| YIN | 1.30 / 8.11 | 74.72 / 92.84 | 1.26 / 4.81 | 0/36 | 0/64 | 0/16 voiced | 3.85 / 7.91 |
| pYIN-style | 1.30 / 8.11 | 74.72 / 92.84 | 1.26 / 4.81 | 0/36 | 0/64 | 0/16 voiced | 3.85 / 7.91 |

Errors are **mean / maximum absolute cents**, `abs(1200 × log2(estimate / target))`.
Each method voiced all 36 bodies and 12 start/end pairs. Each numeric 40 Hz
cell covers 16/16 phases. At 44.1 kHz, 2,048 samples span 1.86 periods at
40 Hz. Our YIN lag limit of half a frame misses the 1,102.5-sample period.

## Targets and windows

Pass an onset-aligned mono array to
`ghostbreak.pitch.estimate_pitch(x, rate, instrument="kick")`.
The [estimator](../../src/ghostbreak/pitch/estimators.py) skips the first
5 ms for the click. All times are relative to onset.

- **Kick** — estimate the settled fundamental over 85–165 ms. Sweep start
  and end are local pitches over 5–60 and 110–165 ms. The early target is
  the frequency at 32.5 ms. Faster changes inside the click are **unknown**.
  For shorter hits, take the last available 80 ms after the click and use
  the first and last 55 ms only if both fit without overlap.
- **Tom or tonal snare** — body pitch over 5–85 ms, shortened at the file end.
- **Hat, cymbal or clap** — default to unvoiced. The prototype abstains on
  all three labels. Review tonal claps separately. The [index](../sample-index.md)
  groups claps and toms as `perc`, so supply the instrument explicitly.

`f0_hz`, `voiced_prob`, `window_s` (duration) and `method` describe the body.
For display, round `69 + 12 × log2(f0_hz / 440)` to `midi_note` and give the
signed remainder × 100 as `cents`. Unvoiced hits have `None` in every pitch
and display field. `f0_start_hz` and `f0_end_hz` also stay `None` for missing
or rejected windows and for non-kicks.

## Decision rules

These are prototype settings. Scores describe periodicity or threshold
support. Their calibration as probabilities of correct pitch is **unknown**.
Reject silence, windows under 20 ms and estimates outside 38–810 Hz
(a margin around 40–800 Hz). Never fold an out-of-range note by an octave.

- `spectrum` — Hann window, at least 8× zero padding and a three-bin
  parabolic peak fit [3]. Only consider half or a third of the strongest
  peak if a separate peak lies within 3% of that frequency at ≥35% of its
  magnitude. Prefer the lowest match. Require ≥1.5 cycles. Score by the
  normalised correlation after mean removal at the nearest whole-sample
  period, clipped to [0, 1]. Accept at ≥0.65.
- `yin` — Gaussian low-pass (σ = 50 µs), fixed-width squared differences
  divided by their running mean [1]. Take the first local minimum below
  0.15 to avoid later period multiples. Interpolate the dip parabolically.
  Score is one minus dip depth, zero if rejected.
- `pyin` — same dips, with a continuous Beta(2, 12) threshold prior adapted
  from stage 1 of [2]. Each threshold votes for its first qualifying dip.
  Unmatched mass votes unvoiced. Require ≥0.5 total voiced mass and choose
  the dip with most votes. No sequence model or forced global minimum.

## Reproduce the measurements

Run `python -m pytest -s tests/test_pitch_estimation.py`. At 44.1 kHz the
seeded set has 12 exponentially decaying kicks gliding from 70–105 Hz to
45–70 Hz by 80 ms, 12 harmonic toms, 12 noisy tonal snares and 64 decaying
white or low-pass noise bursts passed as snares. The separate 40 Hz trials
vary starting phase and count samples after the click.

Test targets are zero false voices and zero body octave errors (within
100 cents of any nonzero octave multiple), maximum error below 25 cents
for bodies and ends, 25 for spectrum starts and 120 for YIN starts.
Require all 40 Hz estimates within 30 cents where voiced, with coverage
as in the table. These limits apply only to this set.

## Limits and private check

**Layered kicks.** In a separate check, add a 55 Hz sine to a unit 110 Hz
sine (both zero phase, 200 ms, 44.1 kHz). At sub amplitude 0.5 all three
methods chose 55 Hz. At 0.1 all chose 110 Hz. Which layer to tune is
**unknown** without listening.

**Other risks, unverified.** Hats may ring at a misleading pitch. Clipping
or distortion can promote an overtone. Long reverb can dominate the late
window. Review these by ear before tuning, even at high confidence.

**Private protocol for Michael, pending.** Pick five hits per class, including
short, layered and distorted examples. Listen blind and mark voiced, unvoiced
or unsure. Match the body and kick windows by ear or tuner at A4 = 440 Hz.
Then reveal the estimates and tally misses, false voices, cents and octaves
by class. Keep unsure cases separate and all audio, paths and notes private.

**Later use.** A verified body could guide tuning a sample copy to a key or
choosing per-step pitch p-locks. Skip uncertain hits. No generation or
playback was tested. Pitch-lock encoding is **unverified** for Modwerk 0.8.5
and **unknown** for MKII OS 1.40C. Polyphonic breaks remain outside this
proposal ([survey, open question 5](groove_resources.md#open-questions--unverified-items)).

## Sources

1. A. de Cheveigné & H. Kawahara (2002), [YIN, a fundamental frequency estimator for speech and music](https://doi.org/10.1121/1.1458024), §II, steps 2–5 and Fig. 4.
2. M. Mauch & S. Dixon (2014), [PYIN: A fundamental frequency estimator using probabilistic threshold distributions](https://doi.org/10.1109/ICASSP.2014.6853678), §2.1, equations 4–5.
3. M. Abe & J. O. Smith III (2004), [Design Criteria for Simple Sinusoidal Parameter Estimation Based on Quadratic Interpolation of FFT Magnitude Peaks](https://aes.org/publications/elibrary/elibrary-page/?id=12913), AES 117, paper 6256.
