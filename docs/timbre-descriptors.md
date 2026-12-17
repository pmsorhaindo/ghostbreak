# One-shot timbre, loudness and stereo descriptors (#75)

Library-layer measures for ranking and matching drum one-shots in the
[kit pipeline](research/kit-pipeline.md). Input is a decoded float array
`(frames,)` or `(frames, channels)` plus the sample rate. No file I/O and
no resampling.

```python
from ghostbreak.timbre import measure_timbre, describe_oneshot, apply_k_weighting

result = measure_timbre(samples, sample_rate)
combo = describe_oneshot(samples, sample_rate, instrument="kick")
```

`measure_timbre` returns a frozen `TimbreDescriptors`. Every missing value
is `None`; the reason is in `undefined[field_name]`. `describe_oneshot`
composes that result with the existing `measure_envelope` and optional
`estimate_pitch` without reimplementing them.

## Measures

| Field | Unit | Definition |
| --- | --- | --- |
| `spectral_centroid_hz` | Hz | Energy-weighted mean over Hann STFT frames (2048/256) within −40 dB of the peak frame |
| `rolloff_85_hz`, `rolloff_95_hz` | Hz | Frequency holding 85% / 95% of the mean loud-frame spectrum |
| `bandwidth_ceiling_hz` | Hz | Highest bin within 60 dB of the spectral peak |
| `band_sub` / `band_body` / `band_mid` / `band_air` | fraction | Energy share of 20–90 Hz, 90–300 Hz, 0.3–3 kHz, 3–16 kHz (sums to 1). See [Band ratios](#band-ratios) |
| `flatness_attack`, `flatness_body` | 0–1 | Spectral flatness (geometric over arithmetic mean of power, DC excluded) on 0–15 ms and 15–100 ms. Computed per STFT frame within −40 dB of the window's loudest frame, then averaged, so decay across the window does not read as tonality |
| `rise_time_s` | s | Unsmoothed 10%→90% rise of running-max \|mono\| (complements smoothed LAT) |
| `early_crest_db` | dB | Peak over 0–30 ms divided by RMS over 0–80 ms |
| `hit_loudness_db` | dB | Max over a sliding 50 ms window of −0.691 + 10·log10(Σ_c G_c·z_c), K-weighted, no gating |
| `sample_peak_dbfs` | dBFS | 20·log10(max\|x\|) |
| `true_peak_dbtp` | dBTP | 4× `resample_poly` true peak (importer helper) |
| `lr_correlation` | −1…1 | Full-band L/R Pearson correlation |
| `lr_correlation_below_150hz` | −1…1 | Same after a 150 Hz low-pass. `None` when the Hann-windowed spectrum holds under −60 dB of its energy at or below 150 Hz |
| `side_mid_ratio_db` | dB | 10·log10(E_side / E_mid); `None` when side ≈ 0 |
| `mono_fold_loss_db` | dB | 20·log10(rms((L+R)/2) / mean channel RMS); −∞ when the fold cancels |

Input is mono or stereo; three or more channels raise `ValueError`, as in
`measure_envelope`. Mono inputs leave the stereo fields `None` with reason
`mono`. Spectral measures mix stereo to mono as `(L+R)/2`. The sample rate
must be an integer above 3,364 Hz (twice the K-weighting shelf corner), checked
before the duration, so a short clip never hides a bad rate. `undefined` is a
read-only mapping.

### Band ratios

The four bands are linear **energy shares** that sum to 1, not dB ratios. The
issue calls them log-energy ratios. Shares never reach −∞ on an empty band and
suit the masking overlap in #79, which multiplies and sums them. Take
`10·log10(band_x / band_y)` where a dB ratio is wanted; guard zero shares.

### Onset alignment

The STFT uses `boundary=None` and no padding, so it never invents spectral
leakage from zero-padded edges. The Hann window is zero at sample 0, so an
impulse exactly at sample 0 is invisible to the spectral measures
(`no_spectrum` if nothing else is present), and a very short click at `t = 0`
over a quieter steady tone can read as that tone. Pass onset-aligned audio with
a few milliseconds of pre-roll, or at least a hit that does not live entirely in
the first window sample. Time-domain measures (rise time, crest, loudness, peaks)
are unaffected.

## Hit loudness (not LUFS)

Ghostbreak's hit loudness is **not** BS.1770 integrated loudness and is
**not** comparable to meters that report LUFS/LKFS.

- Channels are **summed** (`G_L = G_R = 1.0`), not averaged. Dual-mono
  stereo therefore reads about +3.01 dB above the same signal as mono.
- The K-weighting cascade has about +0.691 dB gain at 997 Hz; the −0.691
  constant cancels that for a steady tone, so a 997 Hz sine at peak
  amplitude 0.1 (−20 dBFS peak, −23.01 dBFS RMS) reads about −23.0 dB mono
  and −20.0 dB dual-mono.
- Hits shorter than the 50 ms window use one block over the whole file.
  **No zero-padding** is applied to fake a longer gate.
- BS.1770 integrated loudness needs 400 ms blocks and is **undefined under
  400 ms**. Do not pad one-shots to invent an integrated LUFS value. Use
  integrated loudness only on rendered loops.

`k_weighting_sos(sample_rate)` and `apply_k_weighting(samples, sample_rate)`
are public so other meters (#80) can reuse the same filter.

## `None` reasons

| Reason | Typical cause |
| --- | --- |
| `too_short` | Duration under 20 ms |
| `silent` | No energy in the analysis signal |
| `mono` | Stereo measure on a one-channel input |
| `no_spectrum` | STFT frames have no usable energy |
| `no_band_energy` | All four bands empty (for example extreme sample rates) |
| `empty_window` | Attack or body window too short or silent |
| `no_rise` | 10%→90% crossings missing or inverted |
| `silent_window` | Early crest windows have no RMS |
| `no_side_or_mid` | Side≈0 (dual mono) or mid≈0 |
| `no_low_band_energy` | Stereo input with almost nothing at or below 150 Hz (bright hats, shakers) |

## One-shot failure modes

| Measure | Known failure modes on one-shots |
| --- | --- |
| Spectral centroid | Click-dominated kicks; quiet tails if loud-frame gating fails |
| Rolloff / bandwidth ceiling | Low-rate or lossy sources cap the ceiling; that is a real signature |
| Four-band ratios | DC offset inflates sub; phase-cancelled mono mix hides energy |
| Flatness | Silent bins; bit-crushing inflates flatness |
| Rise time | Soft noise floors trip 10% early; compare with LAT, do not equate them |
| Early crest | Clipping raises the peak window |
| Hit loudness | Not LUFS; dual-mono bias; short hits use one ungated block |
| True peak | Estimate only (default Kaiser 4×); not a conversion filter |
| Stereo correlation / fold | Phase-inverted layers cancel when folded to mono |
| Sub-150 Hz correlation | Bright percussion has no low band, so a correlation there would be numerical noise; the field is `None` instead |
| Spectral measures at sample 0 | See [Onset alignment](#onset-alignment) |

## Speed

A 1 s mono hit at 44.1 kHz takes about 9 ms on a laptop-class CPU (the test
prints its own median without asserting it). Loudness sums the squared
K-weighted channels and slides the 50 ms window with a cumulative sum, so it
is O(N) at any sample rate.

## Dependencies

Runtime stays **numpy** and **scipy** only. No librosa, pyloudnorm or soxr.
