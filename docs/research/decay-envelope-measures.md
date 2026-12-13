# One-shot envelopes and amp locks (#24)

**Decision for #12 and #14.** Measure a copy, keep the decay method with its
value and skip invalid hits. Leave amp locks alone. REL range, units and the
time-to-value mapping are **unknown on MKII OS 1.40C**.

| Measure | Definition | Possible amp use after calibration (#6) |
| --- | --- | --- |
| Attack (s), LAT | `A = t_end − t_start`, `log10(A / 1 s)` [1] | ATK (12), preserve the rise |
| Temporal centroid (s) | `Σ(t e) / Σe` where `e > 0.15` [1] | HOLD (13), check placement of the body |
| Effective duration (s) | `count(e > 0.40) / sample_rate` [1] | HOLD (13), retain the loud portion |
| T20, T30 (s) | Extrapolated T60 from −5…−25 or −5…−35 dB [2] | REL (14), compare decay slopes |
| Fixed decay (s) | First −20 or −40 dB crossing after RMS peak | REL (14), compare like thresholds |
| Floor (dB relative to peak) | Median of final 10% of post-peak frame levels | Veto unreliable locks |
| Tail to floor (s) | From RMS peak to last excursion's end at floor +6 dB | HOLD + REL (13–14), gate before the next hit |

Zero-based record positions follow the [writer notes](../project-writer.md#fact-backed).
At audio track +98 there are 64 × 32 bytes, with ATK/HOLD/REL/VOL/BAL/XVOL
at 12–17 and `0xFF` disabled. Playback interpretation is **unverified** on
1.40C. After a sweep, try the measured REL setting whose output on the same
hit comes closest to a desired shorter decay, matching method and HOLD.
Leave it unlocked outside the calibrated range.

## Measurement choices

`ghostbreak.envelope.measure_envelope(samples, sample_rate, is_loop=False)`
takes decoded floats (full scale 1) at the input rate. Use one isolated hit.
Pass `is_loop=True` to return `loop` with no measures. A loop's next attack
can become the apparent tail. No resampling or file I/O. The thresholds
below are Ghostbreak proposals, **unverified** on private audio.

- Check clipping before mixing. Flag absolute peaks over 1 or three consecutive
  samples at the absolute channel peak in a varying channel. On a float64 copy,
  subtract and flag each stable DC offset. Use the final tenth's median if its
  magnitude exceeds both 0.0001 and half the tail standard deviation and the
  two half-medians differ by at most 20% of that magnitude. This can miss a
  drifting bias. Sum stereo to mono as `(L + R) / 2`. Opposite phases can cancel.
- For [1], `e` is the peak-normalised Hilbert magnitude after third-order
  5 Hz Butterworth smoothing. We use zero phase, at least one second of
  zero padding and a pointwise 15% mask (the paper gives first/last bounds).
  Take first crossings of 10%, 20%, …, 100%. Among intervals shorter than
  three times their mean, use the minimum in the first and maximum in the
  last as attack endpoints. A start at sample zero or unresolved rise gives
  `None`. Centroid and RMS peak are timed from sample zero. LAT describes
  the smoothed rise. Avoid using it as a transient timestamp (#21, [3]).
- Use 5 ms RMS windows with 1 ms hops rounded to samples. Actual times use
  sample indices divided by rate. Frame level is `20 log10(RMS / peak RMS)`
  bounded below at −120 dB. Use at least six final frames if available and
  bound the floor below at −90 dB. Require 6 dB clearance below each crossing.
  End integration one hop after the last frame above floor +6 dB, requiring
  five quiet frames. Withhold the gate if the final half-medians differ by
  over 2 dB above the −90 dB limit. A fading tail may only bound the floor.
- From the peak window's start to that cutoff, sum backwards [2],
  `E[i] = Σ(k ≥ i) x[k]²`. Fit `10 log10(E[i] / E[0])` against seconds
  at hop intervals by least squares. Report `−60 / slope` for negative
  slopes with R² ≥ 0.98, ≥5 points, ≥90% band coverage, the lower endpoint
  reached and floor ≥10 dB below it. The fit bands and checks are our choices.
- `valid=False` for loops, <20 ms, silence, clipping, detected DC, floor
  above −45 dB, missing −20 dB crossing, unfinished tail or suspected long
  reverb (cutoff beyond both 100 ms and six times the −20 dB time).
  Flagged numbers are diagnostic only. This heuristic cannot distinguish
  all reverb from sustain. `decay` returns the first available labelled pair
  in T30, T20, −40, −20 order, or `None` if invalid. Keep crossing times
  separate from extrapolated T60.

## Validation

[In-memory tests](../../tests/test_envelope_measures.py) use
`0.6 × 10^(−3t/T60) × cos(2π × 1000t)` for twice T60. Results in ms,
each pair ordered **44.1 / 48 kHz**. Tolerance is 1% for fits and 2 ms
for crossings and the −84 dB gate.

| T60 | T20 fit | T30 fit | −20 | −40 | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 60.11 / 60 | 60.10 / 60 | 20.95 / 20 | 40.91 / 41 | 84.81 / 85 |
| 300 | 299.63 / 300 | 299.59 / 300 | 100.77 / 101 | 200.54 / 201 | 420.05 / 421 |
| 1200 | 1200.18 / 1200 | 1200.04 / 1200 | 400.09 / 401 | 801.18 / 800 | 1681.18 / 1680 |

For symmetric 1 kHz sine ramps rising over 200 and 400 ms, ideal 10–100%
LAT is −0.745 and −0.444. Both rates measured −0.737 and −0.444 (±0.01
tolerance), centroids 300 and 500 ms, effective durations 250 and 495 ms.
**Fast-hit limit:** a 10 ms ramp at 48 kHz read 70.7 ms after smoothing.
On the 300 ms hit at 48 kHz, Gaussian noise (seed 24, σ 0.0001) gave a
−72.2 dB floor and 341 ms gate. At σ 0.01 the floor was −32.2 dB and
invalid. A 0.02 offset, hard clipping at ±0.3 and a second slower decay
also triggered rejection in separate tests.

**Private spot checks pending.** On private copies of a kick, snare, closed
hat and ringing hit, compare crossings and the gate with listening and a
waveform cursor. Check stereo cancellation and false flags. Report only
aggregate errors and rejection counts.

## Michael's hardware sweep (#6, #16)

Use the [spare-card workflow](../mkii-run-sheet.md) under `<card-folder>`.
Keep Blank01 Modwerk 0.8.5 (`R0178  MW 0.8.5`) and MKII 1.40C runs separate.
Hold ATK, finite HOLD, level and playback settings fixed on a long steady
tone. Compare unlocked with minimum, intermediate and maximum displayed
REL values, including any special positions. Change only REL per save.
[Diff each SAVE PROJECT](../roundtrip-diff.md) against the control and
record displayed value, changed step byte and output times from release
start to −20 and −40 dB. Repeat at a second tempo to test tempo dependence.
Keep captures private. Until then the REL scale remains **unknown**.

## Sources

1. Peeters, Giordano, Susini, Misdariis & McAdams (2011), [The Timbre Toolbox](https://doi.org/10.1121/1.3642604), temporal energy envelope and Eqs. 4, 6.
2. Schroeder (1965), [New Method of Measuring Reverberation Time](https://doi.org/10.1121/1.1909343), Eq. 6 and Fig. 2.
3. Danielsen et al. (2019), [Where is the beat in that note?](https://doi.org/10.1037/xhp0000611), attack and duration in perceived timing.
