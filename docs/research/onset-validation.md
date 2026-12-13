# Onset timing and leading silence (#22)

**Use `refined` for isolated hits.** It met the stretch goal on all 336
synthetic clips at 174 BPM. Its worst error was 14 samples (0.317 ms).
Accuracy on overlapping hits and the three private loops is **unknown**.

| Method | Bias | SD | 95th absolute | Worst absolute | ≤1 tick at 174 | ≤1 tick at 120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| flux | −31.96 / −0.725 | 32.14 / 0.729 | 96.98 / 2.199 | 97.35 / 2.208 | 100% | 100% |
| superflux | −59.66 / −1.353 | 30.96 / 0.702 | 89.60 / 2.032 | 227.83 / 5.166 | 99.7% | 100% |
| **refined** | **2.11 / 0.048** | **3.89 / 0.088** | **12 / 0.272** | **14 / 0.317** | **100%** | **100%** |
| frame512 | 75.71 / 1.717 | 140.80 / 3.193 | 261 / 5.918 | 261 / 5.918 | 57.1% | 71.4% |

Times are **samples / ms**. Error = estimate − insertion, positive when late.
Bias and spread are the mean and population SD of signed errors with no lag
removed. All methods returned 336 estimates. Misses count against the tick
fractions and drop out of error statistics. Use `60 / (96 × BPM)` seconds
per tick (about 3.6 and 5.2 ms) [1]. Playback timing on Modwerk 0.8.5 and
MKII OS 1.40C remains **unverified**.

## Reproduce the comparison

Run `PYTHONPATH=src python -m ghostbreak.onset.validate` from the repository
root [2]. The table used NumPy 2.5.5 and SciPy 1.18.1. This is a fixed
development benchmark. The same seeds recur across conditions.

- Cross four sounds with seeds 0–3, prefixes of 0, 37, 251, 769, 1470,
  3029 and 4410 samples, and nominal SNRs of 20, 40 and 60 dB. Each mono
  clip has a silent prefix and a 120 ms body at 44.1 kHz. Ground truth
  is the zero-based insertion sample before adding noise.
- Peak scale each body to 0.8. Use a single impulse, a sine kick sweeping
  exponentially from 150–220 Hz towards 50 Hz (20 ms sweep, 45 ms amplitude
  decay), a Gaussian noise snare (32 ms decay) and a first-differenced
  Gaussian noise hat (14 ms decay). Add triangular noise throughout using
  two independent uniform draws per sample, scaled for expected noise RMS
  relative to clean body RMS [2].

## Detector and report [2]

- **flux** sums squared positive changes in consecutive magnitude spectra
  [3]. **superflux** uses quarter-tone triangular bands from 27.5 Hz to
  about 16 kHz, merging duplicate FFT bins. Apply `log10(1 + band magnitude)`,
  subtract the maximum over the same band and its two neighbours two hops
  earlier, then sum positive differences [4]. Both use our 512-sample Hann
  window, 64-sample hop and three-point parabolic interpolation around each
  peak. **frame512** controls for frame timing with flux, a 1024-sample
  window, 512-sample hop and no interpolation.
- Take the first local peak at least 25% of the maximum that passes a
  power check. Measure from the frame centre, clipping early times to zero.
  Find the largest trailing 16-sample mean square within half a window
  either side. Require it to exceed 8× the median power over up to 512
  samples before that search region. With fewer than 32 preceding samples,
  use the last 512 instead.
- **refined** is a Ghostbreak design suggestion from #22. From that local
  power maximum near the flux peak, walk back within the region to the
  start of the run above both 8× the floor and 0.1% of peak power.
- `ghostbreak.onset.detect(samples, method="refined")` returns
  `first_transient_s` from clip start and `leading_silence_s`, the same
  duration for these isolated hits including any background noise.
  `method` names the row above. `confidence` is a contrast score from 0 to 1
  (`1 − 8 × floor / peak`), with no probability calibration. A miss returns
  two `None` times and confidence 0.

**Failure modes to check on real audio (unverified).** Pre-echo can trigger
early. Soft attacks can cross late or miss the peak cutoff. Reverb tails
can raise either floor estimate or merge successive hits. DC offset can
mask the rise. A changing dither noise floor can create a false crossing.

## Replace the private groove figures (plan only)

The survey's 4/6/12 ms residuals [5] cannot resolve sub-frame timing.
Issue #22 reports 924 times on the 512-sample lattice. In the control,
clicks at 1025 and 1125 both land at 1024, then 1367 lands at 1536 [2].
That jump is 11.61 ms. Removing a constant lag preserves the spacing.
This reproduces the grid only. At the default 512 hop, librosa's
`backtrack=True` selects a preceding local energy minimum (by default
using the onset envelope) [6]. It remains an option to evaluate, with
no validated lag correction.

1. Privately recover each loop's original tempo, downbeat and subdivision.
   Mark attacks and ambiguous overlaps independently of the grid. Run
   `refined` on single-hit windows with pre-roll, restore the window start
   in samples and match once per marked attack. Record misses, extra hits,
   confidence and exclusions. Check bias and 95th absolute error against
   the marks by class before trusting loop timing.
2. Keep fractional grid positions. For each loop report match count, median
   signed offset to the nearest grid step and median absolute residual
   after subtracting that offset. Use the same grid as the survey.
3. For error bars, resample whole bars with replacement and perturb each
   matched time by subtracting a signed error drawn from held-out marked
   hits of the same class. Refit the median offset on each of 2,000 draws.
   Report the 2.5th–97.5th percentiles. If bars or marks are too sparse,
   label uncertainty **unknown** and show a sensitivity run with synthetic
   errors (pooled 95th absolute error 0.272 ms) separately. Replace the
   three figures only after these checks. Keep audio and event lists private.

## Sources

1. [Format notes §10](octatrack_file_format.md#10-micro-timing-encoding-track2210), citing the MKII manual §§12.12–12.13, pp. 76–77.
2. [Synthetic signals, detectors and validation](../../src/ghostbreak/onset/) and [regression tests](../../tests/test_onset_validation.py).
3. Bello et al. (2005), [A Tutorial on Onset Detection in Music Signals](https://doi.org/10.1109/TSA.2005.851998), eq. 5.
4. Böck & Widmer (DAFx-13), [Maximum Filter Vibrato Suppression for Onset Detection](https://www.cp.jku.at/research/papers/Boeck_Widmer_DAFx_2013.pdf), eqs. 2, 4–6.
5. [Survey, Groove timing](sample-library-survey.md#groove-timing) and [issue #22](https://github.com/pmsorhaindo/ghostbreak/issues/22).
6. librosa 0.11.0 [onset_detect](https://librosa.org/doc/0.11.0/generated/librosa.onset.onset_detect.html) and [onset_backtrack](https://librosa.org/doc/0.11.0/generated/librosa.onset.onset_backtrack.html).
