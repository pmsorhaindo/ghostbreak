# Sample import

The importer copies one-shots into a set's `AUDIO` pool at 44.1 kHz. It does not write `project.work`. That stays with the project writer (#2–#6). What it does return is the `PATH=` string that writer will need.

Layout, using `<card-folder>` for the card directory:

```
<card-folder>/<set>/AUDIO/<file>.wav
<card-folder>/<set>/<project>/project.work
```

`PATH` is relative to the project folder, with forward slashes. The pool must be the set's `AUDIO` folder, or a directory inside it. `Path('.')` is resolved before that check, so opening the pool from inside `AUDIO` does not produce an empty segment. A copy at `AUDIO/kick.wav` is `../AUDIO/kick.wav`. A copy at `AUDIO/kicks/kick.wav` is `../AUDIO/kicks/kick.wav`. A pool that is not under a directory named `AUDIO` is refused. `..` segments are resolved first. When several folders in the path are named `audio`, the set's root is the innermost one spelled `AUDIO`, or the outer one when two are directly nested, so a copy in `<set>/AUDIO/audio` is `../AUDIO/audio/kick.wav`.

The Octatrack takes 16- or 24-bit, 44.1 kHz WAV or AIFF, mono or stereo (manual OS 1.40C, §7.2.2). Milestone 1 needs a handful of one-shots (kick, snare, hat) in that pool.

## What is copied, and what is converted

Sources are opened read-only. A SHA-256 manifest is recorded before any copy is written and checked again after the batch, including when a later file fails. The importer never modifies, moves or deletes a source. If the pool directory is the folder that already holds a source, the copy is given a new name (`kick-2.wav`) rather than replacing the source.

A file is copied byte for byte, with no resample, dither, DC removal or gain change, when all of these hold:

- sample rate is exactly 44,100 Hz
- plain PCM integer, 16- or 24-bit: WAV format tag 1, or big-endian `FORM` / `AIFF`
- mono or stereo
- the caller did not ask for a different bit depth

That is the null test: the pool file's bytes match the source. The survey found 289 of 302 files already at 44.1 kHz, so this is the common path.

`WAVE_FORMAT_EXTENSIBLE` (when the container width matches the valid bits) and AIFC `NONE` or `sowt` at that same rate and depth are not byte-copied. The manual names WAV and AIFF. Those files are rewritten as plain PCM in the requested container, with the same integer codes, and with no resample, dither, DC removal or gain change. Compressed AIFC is rejected. An `SSND` chunk is read only up to its own size, so a later `MARK` or `ID3` chunk is not treated as audio.

Anything else is converted and written as WAV. Pass `container="aiff"` to write AIFF instead. The original container is kept only on the byte-copy path. Files with more than two channels, empty files, and float files that contain NaN or infinity are rejected. There is no downmix.

Names inside one batch are matched with `casefold`. `Kick.wav` and `kick.wav` would be the same file on a FAT32 card, so the second copy is `kick-2.wav`. An existing pool file that differs only in case is not overwritten.

Default bit depth keeps a 16- or 24-bit integer source. Float, and integer wider than 24-bit, are written as 24-bit. 8-bit PCM is expanded to 16-bit. Pass `bit_depth=16` to dither 24-bit or float material down to 16-bit.

Re-importing a converted file overwrites the previous pool copy of the same name. It does not touch the source.

Importing a different file with a name the pool already holds does not overwrite that copy. The new one is numbered (`kick-2.wav`), and importing it again reuses that number. The pool keeps no record of its sources, so the importer compares audio: a pool file counts as a copy of the source when its bytes match, or when it matches the source converted with the same recipe or any of the opt-in flags (within the 1 LSB that dither can move a sample). A source edited since its last import counts as a different file. So does a copy made under `short_names` with a different DSP recipe, because short names carry no recipe tag.

## Resampler

Conversion uses `scipy.signal.resample_poly` (SciPy is BSD-3-Clause). `python-soxr` and libsoxr are not imported. libsamplerate is not imported either; one resampler keeps the result testable. The ratio is `44100:source` in lowest terms (48 kHz is 147/160, 96 kHz is 147/320).

SciPy's default window is `('kaiser', 5.0)`, about 54 dB of stopband by Kaiser's formula, on a filter of `20 * max(up, down) + 1` taps. Measured on SciPy 1.18.1, that filter does not protect the new Nyquist. A steady sine, RMS in the middle of the file relative to the source:

| Tone | Default Kaiser β = 5, 48 kHz → 44.1 kHz | Default, 96 kHz → 44.1 kHz |
| --- | ---: | ---: |
| 1 kHz | 0.01 dB | 0.01 dB |
| 20 kHz | −0.83 dB | −0.83 dB |
| 23 kHz | −11.14 dB | −11.17 dB |
| 30 kHz | — | −61.55 dB |

A 23 kHz partial aliases to 21.1 kHz. At −11 dB that alias is audible on a hat. The default window is not used.

The filter that is used is still a Kaiser window passed into `resample_poly` (the `window` argument accepts the FIR coefficients; `resample_poly` applies them and compensates the linear-phase delay, so the first output sample stays aligned with the first input sample). `kaiserord(96 dB, transition)` chooses the length. The stopband starts at `min(source, 44100) / 2`. For 48 kHz and 96 kHz that is still 22.05 kHz, and the passband still runs through 20 kHz, so the cutoff sits at 21.025 kHz. Beta is 9.6205. Below 44.1 kHz the same fraction is kept (`passband = stopband * 20000 / 22050`), which puts the stopband on the source Nyquist. A fixed 22.05 kHz stopband there sits above the source Nyquist and passes images at full level. 8 kHz through 32 kHz, including 11.025 kHz and 22.05 kHz, use that scaled design. A tone at 0.35 of the source rate, which used to come through with its image at about 0 dB, has an image about −120 dB down once the source tone is removed from the 44.1 kHz output.

| Source | up / down | Taps |
| --- | --- | ---: |
| 8 kHz | 441 / 80 | 58,183 |
| 11.025 kHz | 4 / 1 | 529 |
| 16 kHz | 441 / 160 | 58,183 |
| 22.05 kHz | 2 / 1 | 265 |
| 24 kHz | 147 / 80 | 19,395 |
| 32 kHz | 441 / 320 | 58,183 |
| 48 kHz | 147 / 160 | 21,111 |
| 96 kHz | 147 / 320 | 42,221 |
| 192 kHz | 147 / 640 | 84,439 |

A rate whose lowest-terms ratio would need more than 100,001 taps is refused. 22051 Hz is one: it is not an integer submultiple of 44.1 kHz, so the polyphase filter would be millions of taps. 48 kHz and 96 kHz are the rates the survey actually found besides 44.1 kHz.

### Measured response

SciPy 1.18.1, NumPy 2.5.5. Sine RMS, middle of a 0.75 s file, relative to the source. Both rates agree where both can represent the tone.

| Tone | Level |
| --- | ---: |
| 1 kHz, 10 kHz, 18 kHz, 20 kHz | 0.00 dB |
| 21 kHz (inside the transition; −6 dB is at 21.025 kHz) | −5.52 dB |
| 22.0 kHz | −75.77 dB |
| 23 kHz | −101.1 dB |
| 24 kHz (96 kHz source) | −110.81 dB |
| 30 kHz | −121.22 dB |
| 40 kHz | −125.89 dB |

Frequency response of the same coefficients (`freqz`, 262,144 bins): worst level from 22.05 kHz upward is **−96.12 dB**, at 22,098 Hz, for both the 48 kHz and the 96 kHz design. Passband deviation from 20 Hz to 20 kHz is 0.0001 dB.

Swept sine (linear chirp, amplitude 0.5), compared with the same chirp sampled at 44.1 kHz. Passband is instantaneous frequency 2–15 kHz. Alias energy is instantaneous frequency at and above 23 kHz.

| Sweep | Passband error | Alias RMS |
| --- | ---: | ---: |
| 96 kHz, 0.5–42 kHz, 1 s | −117.5 dB | −114.6 dB (23 kHz through the rest of the sweep) |
| 48 kHz, 0.2–23.6 kHz, 2 s | −116.7 dB | −102.1 dB (only 23.0–23.4 kHz is in the stop region) |

The tests fail if passband error rises above −100 dB, if that alias RMS rises above −96 dB, or if the coefficient stopband from 22.05 kHz rises above −96 dB. An impulse's peak stays on the source timebase (48 kHz sample 1000 lands on output sample 919).

Samples outside the file are treated as zero while the filter runs. That matches a one-shot played out of silence. A loop that does not end at zero will ring at the join; loop-aware padding is not in this importer.

## Dither

Non-subtractive triangular-PDF dither, 2 LSB peak-to-peak, as in Lipshitz, Wannamaker and Vanderkooy, "Quantization and dither: a theoretical survey", J. Audio Eng. Soc. 40(5), 355–375 (1992).

The noise is the difference of two independent uniform `[0, 1)` draws, triangular on `(−1, +1)` LSB, added before rounding. Rounding is half away from zero, then the integer rails are clipped. The dither is not subtracted again on playback.

Dither runs only when bit depth drops: float to 16 or 24, 32-bit integer to 24, 24-bit to 16. Keeping 24-bit across a resample does not dither, and neither does expanding 8- or 16-bit to a wider integer. `dither_seed` makes a batch repeatable.

On digital silence the rounded TPDF occupies only the codes −1, 0 and +1, with about three quarters of the samples on 0. That is the check in the tests.

## DC, peaks, normalisation

Normalisation is off. A quiet file is not turned up.

DC, on the conversion path only: if the median of the first edge and the median of the last edge agree within 1e−4 and the shared value is past 1e−4 (about −80 dBFS), that constant is subtracted per channel. The two edges do not overlap, so a one-frame impulse is not treated as DC. A one-shot that starts and ends in silence is left alone, because its mean is part of the hit. A 44.1 kHz 16/24-bit file is byte-copied or repacked, so any DC in it is kept. The detector misses an offset that is not sitting on both ends.

Intersample peaks, on the conversion path only: after resampling, the peak of a 4× `resample_poly` (SciPy's default Kaiser, used only as a meter) is compared with the sample peak. If that exceeds −0.1 dBTP, one gain is applied to every channel so the estimate sits on the ceiling. Stereo is not rebalanced. Files already under the ceiling, including a full-scale byte-copied 44.1 kHz file, are not turned down. −0.1 dBTP leaves room for one LSB of dither.

## What the writer receives

`import_samples` returns one `ImportedSample` per input, in order:

- `project_path` — the `PATH=` value, for example `../AUDIO/kick hat.wav`
- `pool_path` — where the copy was written
- `source_sha256` — the manifest digest of the source. Repeated inputs share it and still produce two pool files; the writer chooses whether they share a slot
- `sample_rate` (44100), `bit_depth` (16 or 24), `channels` (1 or 2), `frames`
- `byte_copied`, `dither_applied`, `gain`, `dc_baseline_removed`
- `container` — `wav` or `aiff` of the pool file
- `processing` — per-file record of every opt-in step and parameter (see below)

No Flex or Static choice is made here, and no slot number is written into a project file. The order is the caller's order.

## Opt-in processing (#81)

All of the following default to **off**. With every option left at its default, pool bytes match today's importer (dedicated regression test). Helpers live in `ghostbreak.samples.process` and are called only when enabled.

| Option | Effect |
| --- | --- |
| `trim_tail` | Cut after the last frame above the measured noise floor + 6 dB, or at −60 dB below peak (whichever comes first). Apply a 5 ms raised-cosine fade. Never trim before the −40 dB crossing. Floor comes from `measure_envelope`. |
| `fold_mono` | Fold to mono only when full-band L/R correlation > 0.99, correlation below 150 Hz > 0.99, and mono-fold loss ≥ −0.5 dB (under 0.5 dB of loss). Uses `#75` / `measure_timbre`. Otherwise keep stereo and record the reason (for example `corr_low_band 0.62 < 0.99`). The recorded `mono_fold_loss_db` is `None` when the channels cancel exactly (`L = -R`), because the loss is then −∞ dB. |
| `report_leading_silence` | Store the onset offset from `#22`'s detector in the processing record (ms and frames). Does not trim by itself. |
| `trim_leading` | Requires `report_leading_silence`. Cuts to 1 ms before the onset. |
| `short_names` | Write ASCII `[A-Za-z0-9_-]` pool names whose first 5 + last 5 characters are unique in the batch (MKII default SHORT SAMPLE NAME = BEG+END, manual OS 1.40C PERSONALIZE, VERIFIED). Collisions resolve deterministically. The source file name stays in `processing.source_name`. |

Every enabled step records its parameters on `ImportedSample.processing` (trim frame, fade length, fold decision and reason, leading-silence values, display key).

### Recipes (#105, F5-C, F5-D, F5-E, F5-F, F5-G)

The flags above are shorthand for a versioned `Recipe` (`ghostbreak.samples.recipe`), and `import_samples` always runs through one. `Recipe.from_flags(...)` builds it, or pass `import_samples(..., recipe=Recipe(...))` directly. Passing `recipe` together with any of the processing flags is an error. Output is byte-identical to the flag-only importer (golden digests in `tests/sample_recipe_golden.json`).

A recipe is JSON: `{"schema": "ghostbreak.recipe", "version": 1, "ops": [...]}`. `Recipe.to_json()` is canonical (sorted keys, no whitespace); `Recipe.from_json` / `Recipe.load` validate strictly and raise `RecipeError` (a `ValueError`) for an unknown schema, version, op or parameter, a wrongly typed parameter, a duplicate op, or ops out of order. Version 1 has twelve ops, always in this order (`Recipe` refuses anything else):

| Op | Parameters | Flag |
| --- | --- | --- |
| `leading_silence` | `trim` (bool, default `false`) | `report_leading_silence`, plus `trim_leading` when `trim` is `true` |
| `trim_tail` | none | `trim_tail` |
| `fold_mono` | none | `fold_mono` |
| `pitch_resample` | `semitones` (−24…+24, required; `0` is an exact copy) | none (F5-F) |
| `hpf` | `cutoff_hz` (10–20000, required), `order` (int 1–8, default 2) | none (F5-D) |
| `lpf` | `cutoff_hz` (10–20000, required), `order` (int 1–8, default 2) | none (F5-D) |
| `transient_shape` | `attack_db` (−12…+12, default 0), `sustain_db` (−12…+12, default 0), `fast_ms` (0.1–20, default 5), `slow_ms` (5–500, default 50; must exceed `fast_ms`) | none (F5-E) |
| `gate_tail` | `threshold_db` (−120…−6, default −60), `hold_ms` (0–500, default 10), `release_ms` (1–500, default 10) | none (F5-D) |
| `gain_peak` | `target_db` (−60…0 dBFS, required) | none (F5-D) |
| `gain_hit_loudness` | `target_db` (−70…0, required) | none (F5-D) |
| `pad_leading` | exactly one of `frames` (1–44100) or `ms` (up to 1000) | none (F5-D) |
| `short_names` | none | `short_names` |

The flags only ever build the first three and the last op. The DSP ops (F5-D, `transient_shape` and `pitch_resample`) exist only in a recipe you write; no flag or default recipe adds one, and `pad_leading` in particular stays opt-in until the #21 blind listen decides ([padding policy](padding-policy.md)). A recipe may not have an `hpf` cutoff at or above its `lpf` cutoff, or hold both gain ops. Numbers are validated as finite reals in range (bools and strings are refused) and stored as floats, so `30` and `30.0` serialise the same. Studio audition and commit go through `process.preview` / `process.commit` ([rpc.md](rpc.md#recipe-preview-and-commit-105-f5-h)).

- `pitch_resample` re-pitches a hit the way a sampler's pitch knob does: it plays the audio faster or slower and keeps the sample rate. Every frequency is multiplied by `ratio = 2 ** (semitones / 12)` and the length is divided by it, so +12 doubles the pitch and halves the length, −12 halves the pitch and doubles the length, and +7 gives the equal-tempered fifth (`ratio` 1.4983). Output frame `m` is the band-limited reconstruction of the input at `m × ratio` frames, so the shift is exact for any real `semitones`, not a rational approximation. It runs after `fold_mono` and before `hpf`, so the filters, shaper, gate and gain ops all act on the repitched hit. Notes:
  - The kernel is a Kaiser-windowed sinc (β 10, about 100 dB stopband, 48 zero crossings per side), evaluated directly rather than through a rational `resample_poly` ratio. Pitching up stretches it to cut at 0.95 of the output Nyquist, so content that would land above 22.05 kHz is removed instead of folding back (a 15 kHz sine pitched +12 st leaves nothing audible at the 14.1 kHz alias, tested below −80 dB). Pitching down cuts at 0.95 of the input Nyquist to reject interpolation images. The top ~5% of the band is therefore rolled off in both directions.
  - Each output frame's weights sum to one, so DC gain is exactly unity and a steady tone keeps its amplitude. Audio beyond either end of the file counts as silence.
  - `semitones` of `0` returns an exact copy (the file is still re-encoded, not byte-copied, like every audio-changing op). Mono and stereo are handled channel by channel, so identical channels stay identical and the image does not move.
  - Silence stays silent at the new length. Any input from one frame up works, and the output always has at least one frame. Non-finite audio, more than two channels and an empty file are refused.
  - `semitones` must be a finite number in −24…+24 (bools and strings are refused). Length is `round(frames / ratio)`: down to a quarter at +24, up to four times at −24.
  - Nothing limits the output and the kernel can overshoot a full-scale input by a fraction of a percent, so follow it with `gain_peak` when headroom matters.
  - A `leading_silence` report made earlier in the recipe is moved with the audio: `onset_frame`, `onset_ms`, `leading_silence_frames` and `leading_silence_ms` are divided by `ratio`, so they still point at the hit in the repitched output (at +12 an onset at 200 ms reports 100 ms). A later `pad_leading` then adds its padding on top, as before. The report is scaled the same whether or not `leading_silence` also trimmed.
  - The record gains `pitch_resample`, `pitch_semitones`, `pitch_ratio`, `pitch_frames_in` and `pitch_frames_out`.
- `hpf` / `lpf` are zero-phase Butterworth filters (`scipy.signal.sosfiltfilt`), so a hit keeps its transient where it was. `order` is per pass and the forward-backward run squares the magnitude: the net response is −6 dB at `cutoff_hz` and `12 × order` dB per octave steep.
- `gain_peak` scales so the peak over all channels is exactly `target_db` dBFS. Silent files are refused, like `trim_tail`.
- `gain_hit_loudness` scales so `hit_loudness_db` (the loudest 50 ms block of K-weighted channel-sum mean-square, no gating) equals `target_db`. If that would clip, the gain is capped at a 0 dBFS peak and `hit_loudness_limited` is recorded.
- `transient_shape` is a dual-envelope transient shaper that re-balances a hit's onset against its decaying tail. The detector is the per-frame peak over all channels, held for 10 ms (looking back only) to flatten the rectified waveform. A fast and a slow one-pole envelope (`fast_ms`, `slow_ms`) follow it, both starting from silence so a hit on frame 0 still counts as an onset. Where the fast envelope is above the slow one the signal is rising, and the gap in dB (saturating at 6 dB) weights `attack_db`. Where it is below, the signal is decaying and the gap weights `sustain_db`. The gain curve is smoothed over about 1 ms. One curve drives every channel, so a stereo image does not shift. Notes:
  - `attack_db` and `sustain_db` both at 0 returns an exact copy. Steady tones and DC have equal envelopes and are left at unity once they settle (about five slow time constants).
  - Gain stays within ±12 dB, so output is always finite. Silence stays silent, and any length from one frame up works. Length never changes.
  - Nothing limits the output, so a boost can pass full scale. Follow it with `gain_peak` (or `gain_hit_loudness`, which caps at 0 dBFS).
  - It sees a decay only if the tail falls faster than the slow envelope follows. With the defaults a decay constant of about 100 ms or less is shaped fully; a much longer tail has a small fast/slow gap and `sustain_db` affects it only weakly. Shorten `slow_ms` for longer tails.
  - Below about 100 Hz the held detector still ripples a little within each cycle, so extreme settings on bass-only material can add slight gain modulation. Use `hpf` or lower settings there.
  - The record gains `transient_shape`, the four parameters, and `transient_max_gain_db` / `transient_min_gain_db`, the largest and smallest gain actually applied.
- `gate_tail` closes `hold_ms` after the last frame above `threshold_db` relative to the peak, then fades to digital silence with a raised cosine over `release_ms`. Length never changes. A file that never gets quiet is left alone (`gate_frame` is `None`).
- `pad_leading` prepends digital silence. If `leading_silence` ran first, its reported onset and leading-silence values are moved by the padding so they describe the output.

Recipes with a DSP op record it on `ImportedSample.processing` as a `DspProcessingRecord` (a `ProcessingRecord` plus the per-op fields). Recipes without one still produce a plain `ProcessingRecord`, unchanged. An empty recipe is the default import.

#### Naming and provenance (F5-G)

Every recipe has a canonical identity, so outputs of different recipes can be told apart and never share a pool name:

- `Recipe.name` is a readable description: ops in recipe order, each with its parameters, e.g. `hpf(cutoff_hz=120,order=2)+gain_peak(target_db=-6)`. Floats print in their shortest exact form (`120.0` is `120`) and `-0.0` is stored as `0.0`, so equal recipes share a name and unequal ones do not. The empty recipe is `default`.
- `Recipe.fingerprint` is the SHA-256 of `Recipe.to_json()`; `short_fingerprint` is its first eight hex digits.
- `Recipe.slug` is a file-name-safe label: the first three op names, `plusN` for the rest, then the short fingerprint (`hpf-gain_peak-1a2b3c4d`). It matches `[a-z0-9_-]+`.
- `Recipe.pool_tag` is the slug for a recipe with a DSP op and `None` for any other, the empty recipe included.

A recipe with a DSP op adds its tag to every pool file it writes: `kick.wav` becomes `kick-<slug>.wav` (the extension follows `container`). Two recipes over one source therefore land on different files, whatever order they are imported in, and neither collides with the default import's `kick.wav`. Importing the same recipe over the same source again lands on the same name, as any repeated import does. The default, the flags and every flag-equivalent recipe have no tag, so their file names and bytes are exactly what they were before recipes were named (the golden digests above still pass unchanged). With `short_names` the allocated stems are kept as they are, because the MKII display key (first five plus last five characters) has no room for a tag; the provenance below still tells the recipes apart.

`DspProcessingRecord` carries `recipe_name`, `recipe_fingerprint` and `recipe_json` (the canonical JSON). A plain `ProcessingRecord` has none of these fields, so `dataclasses.asdict` of a flag-only import is the same dict as before; reading the three names on a plain record gives `None`. `Recipe.from_record(record)` returns the recipe a record names (or `None`) after checking that the name, fingerprint and JSON agree and that the JSON is canonical, and raises `RecipeError` if they do not.

`ProcessingRecord.to_dict()` gives plain JSON types and `ProcessingRecord.from_dict()` rebuilds an equal record, of the right class: a document with only the base keys is a `ProcessingRecord`, one with DSP keys a `DspProcessingRecord`. Unknown keys are refused. A DSP record saved before the provenance fields existed still loads, with them `None`.

`Recipe.output_shape(frames, channels)` bounds the file a recipe leaves from 44.1 kHz input without reading audio, for the slot and RAM planners. `pitch_resample` (`round(frames / ratio)`) and `pad_leading` change the length by a known amount. `trim_tail` and a `leading_silence` trim can only cut frames by an amount the audio decides, so `frames` is then an upper bound (`frames_exact` is `False`). `fold_mono` never changes the frame count; a stereo file it may fold to mono only makes `channels` an upper bound (`channels_exact` is `False`). `exact` is both together.

`KitFlags.recipe` (see [kits](kits.md)) stores a recipe on a kit entry, and the kit importers' internal helpers accept an optional `recipe` (default `None`, the plain import). The kit layout planner uses the shape above ([kit layout](kit-layout.md#recipe-processed-hits)). `pad_leading` stays off by default; no default flags or recipe add it.

### RAM note (INFERRED) and hardware check (#82)

Flex RAM depends on length and channel count. At typical one-shot lengths the 128 slots usually bind before Flex RAM does (**INFERRED** from the kit-pipeline note: median ~0.45 s stereo is tens of kB per slot against a ~64 MB Flex budget). Whether a trimmed slot is charged as the whole file is **UNKNOWN**. Stereo costing 2× mono and 24-bit costing 1.5× 16-bit in RAM is also **INFERRED**. Confirm on the spare card as part of the `#82` / `#16` hardware session: note free Flex RAM after SAVE PROJECT / CHANGE PROJECT for mono vs stereo, 16 vs 24-bit, a long file trimmed short, and an over-budget project.

## Licence

Verified from the installed wheels and the upstream texts named below, on 8 Dec 2026. "Verified" means that text was read. Nothing in this table was copied into the repository. This is not a claim about anyone's sample-pack licence; those terms are still unknown, and no pack audio is committed.

| Library | Role | Licence | Check |
| --- | --- | --- | --- |
| SciPy 1.18.1 | `resample_poly`, `firwin`, `kaiserord`, `freqz` | BSD-3-Clause | Verified. `LICENSE.txt` in the wheel is the 3-clause BSD text. Classifier: OSI Approved BSD. |
| SciPy wheel extras | Linked from the binary wheel, not imported as source | OpenBLAS BSD-3-Clause; LAPACK BSD-3-Clause-Open-MPI; libgfortran GPL-3.0-or-later WITH GCC-exception-3.1; libquadmath LGPL-2.1-or-later | Verified from the same `LICENSE.txt` (`Name:` blocks). Not copied into this repo. The GCC runtime exception allows an MIT program to link libgfortran. libquadmath is present as `scipy.libs/libquadmath*.so`. |
| NumPy 2.5.5 | Arrays | BSD-3-Clause, and bundled 0BSD, MIT, Zlib, CC0-1.0 | Verified. Wheel `License-Expression` and core `LICENSE.txt` (BSD-3-Clause). |
| NumPy wheel extra | OpenBLAS in the wheel | libgfortran GPL-3.0-or-later WITH GCC-exception-3.1, noted as statically linked into OpenBLAS | Verified from NumPy's `LICENSE.txt`. Not copied into this repo. |
| PyPI `soxr` 1.2.0 (`python-soxr`) | Not used | LGPL-2.1-or-later | Verified from the PyPI `license_expression`, and excluded. |
| libsoxr | Not used | LGPL-2.1-or-later | Verified as the library that PyPI `soxr` packages. Excluded. |
| libsamplerate | Not used | BSD-2-Clause since 0.1.9 (2016-09-23) | Verified from upstream `COPYING` (2-clause BSD text) and `NEWS` ("Relicense under 2 clause BSD license"). |
| PyPI `samplerate` 0.2.4 | Not used (wrapper around libsamplerate) | MIT | Verified from the PyPI `license_expression` and the package description's licence section. |

Python's `wave` and `hashlib` modules are the standard library. No GPL or LGPL source is copied into this repository. ot-tools and ot-tools-io are not read and are not dependencies.

## Tests

Synthetic signals only, generated in the pytest temp directory. The suite covers the byte-exact null copy (16-bit WAV, 24-bit stereo WAV, 16-bit AIFF), a plain-PCM rewrite of extensible WAV and AIFC `sowt`, SHA-256 unchanged (including a read-only source and a batch whose later file fails), the swept-sine alias floor, the −96 dB stopband, upsampling image rejection from 8 kHz through 32 kHz, level and length, mono/stereo, TPDF on silence (including the codes written to the pool file), no dither when the depth is kept, DC, the −0.1 dBTP ceiling on a hot square, no makeup gain on a quiet sine, forward-slash `PATH` values, an `AUDIO` subfolder, and a pool folder that already contains the source.

```
pip install -e ".[dev]"
pytest
```

## Left open

- No MKII listen yet. Copies are ready to place under `<card-folder>/<set>/AUDIO`; how that folder reaches the machine is still open.
- The project writer emits `PATH=` from `project_path` and writes the banks. See [`project-writer.md`](project-writer.md).
- Milestone 1 puts the kick, snare and hat on Flex slots 1–3. Other machine types are unchanged from the empty bank.
- Splice and Loopmasters pack terms are still unknown. None of that audio is in the repo.
- A stuck DC offset that is not present at both ends of the file is left in place.
- Loops that do not start and end at zero ring at the edges, because the resampler pads with zeros.
- The 4× true-peak meter uses SciPy's short default Kaiser, not the 96 dB conversion filter. It is a safety estimate.
- A sample rate that cannot keep a 96 dB stopband at `min(source, 44100) / 2` under 100,001 taps is rejected. 22051 Hz is one. 8 kHz through 32 kHz, including 11.025 kHz and 22.05 kHz, are converted. An AIFF rate that is not an integer number of hertz (within 0.001 Hz) is rejected rather than rounded.
