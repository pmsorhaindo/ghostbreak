# Seeded drum synth (#76)

`ghostbreak.samples.synth` generates licence-free drum one-shots in memory
and as 44.1 kHz / 24-bit WAV files. The audio is **generated and owned by
this project**. It is safe for public examples, CI fixtures and demos. No
commercial pack audio is used or redistributed.

Voices: kick, snare, ghost snare, closed hat, open hat, rim, clap, shaker.
Family presets (`dark-lofi`, `bright-clean`) set one shared processing
signature: bandwidth ceiling, noise floor, tanh saturation, room tail and
stereo width.

```python
from ghostbreak.samples.synth import render_voice, render_kit, write_kit

kick = render_voice("kick", seed=0, family="bright-clean")
kit = render_kit("dark-lofi", seed=7)
write_kit("/tmp/kit", family="bright-clean", seed=0)
```

`write_kit` writes one WAV per role plus `kit.json` (roles, family
parameters, seed). The same seed yields identical float arrays and
byte-identical WAVs. Peaks stay at or below −0.5 dBTP.

Tests import helpers from `tests/synth_fixtures.py` rather than
`tests/conftest.py`, so parallel Wave 1 fixture work does not collide.

## Processing order

Each voice is rendered dry, then the family chain runs in this order:

1. 0.5 ms fade-in, so the first sample is never a step.
2. tanh saturation, relative to the voice's own peak. A ghost snare stays
   quieter than a snare after saturation.
3. Room tail, when the family has one (wet energy a quarter of the direct
   sound).
4. Noise floor, gated to decay with the hit, so each voice ends in silence.
5. 80 ms of digital silence.
6. Stereo widening, when the family has width: a short-delayed copy of the
   voice, so each channel decays with the hit and `(L + R) / 2` is the mono
   voice.
7. An 8th-order zero-phase low-pass per channel at the family's bandwidth
   ceiling. It runs last, so noise, room and widening all respect it.
8. Peak limit to −0.5 dBTP minus a small margin for 24-bit rounding. Decoded
   WAVs stay at or below −0.5 dBTP too.

Seeds are non-negative integers.

## What the tests check

- Same seed, same arrays and byte-identical WAVs, for both families.
- Every channel of every voice passes `measure_envelope(...).valid`, across
  several seeds and both families. The clap is swept over 200 seeds.
- Ghost snare is quieter and shorter than the snare.
- Open-hat decay is at least twice the closed hat, in both families.
- `dark-lofi` has a lower bandwidth ceiling than `bright-clean` in the
  rendered audio, measured from a band-averaged spectrum, with no energy past
  the ceiling.
- Peaks, in memory and decoded from the written WAVs, are at or below
  −0.5 dBTP.
- Written files are plain 44.1 kHz / 24-bit PCM and take the importer's
  byte-copy path unchanged.

- With the #75 descriptors: kick centroid is below 300 Hz (about 60–70 Hz),
  and `dark-lofi` has a lower `bandwidth_ceiling_hz` than `bright-clean` for
  every voice except the kick, and for the kit as a whole. A saturated kick
  gains harmonics that raise its 60 dB ceiling, so the kick is left out of the
  per-voice comparison.

## Known gap: hat flatness

#76 asks for hat flatness above 0.5. `measure_timbre` computes flatness over
the whole 0–22 kHz band, so any hat with a bandwidth ceiling or a high-pass
reads far below that: about 0.01–0.02 on `bright-clean` and near zero on
`dark-lofi`. White noise itself reads about 0.56. The synth keeps its
high-passed, band-limited hats, and no test asserts the 0.5 figure. Meeting it
would need either an in-band flatness measure or an unfiltered hat, which is a
decision for the #75/#79 owner.
