# Render golden fixtures

Each `*.json` file is one case with synthetic kits only (no samples, no paths):

- `request`: the exact params for the `pattern.render` RPC method (`pattern`
  is a PatternDocument v1, `kit` a synthetic kit spec or `null`, `tempo`,
  `scale`).
- `expected`: what a correct render returns. `sha256` is the SHA-256 of the
  24-bit stereo WAV bytes (the cache file is named `<sha256>.wav`). `frames`,
  `sample_rate`, `channels` and `bit_depth` must match exactly. `rms` and
  `peak` are linear full-scale values of the decoded WAV and must match within
  `rms_tolerance` and `peak_tolerance`.

`audition/render.py` is the reference renderer. Python CI
(`tests/test_render_golden.py`) checks all of the above. A port, such as the
Electron app's, should check the RMS and peak tolerances and use the SHA as the
byte-exact parity target.

To rewrite the files after an intended renderer or synthetic kit change, run
`python tests/fixtures/render-golden/regenerate.py` and review the diff.
