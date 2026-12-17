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
