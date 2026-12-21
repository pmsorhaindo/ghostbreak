# ghostbreak-rpc sidecar (#100)

`ghostbreak-rpc` is the Python half of the studio app. It speaks JSON-RPC 2.0
as NDJSON over stdio: one JSON value per line on stdin, one response line on
stdout for each request with an `id`. A line holding an array is a batch and
gets one array back. Notifications (no `id`) get nothing. EOF on stdin exits
with status 0.

```
ghostbreak-rpc [--cache-dir DIR] [--quiet]
python -m ghostbreak.rpc
```

Errors use the standard codes: `-32700` parse error, `-32600` invalid request,
`-32601` method not found, `-32602` invalid params (`error.data.detail` says
why) and `-32603` internal error (no detail).

## Privacy

- Audio never crosses the pipe. `pattern.render` writes
  `<cache-dir>/<sha256>.wav` and returns its path. The cache defaults to
  `$GHOSTBREAK_STUDIO_CACHE`, then `data/private/studio-cache/` (git-ignored).
  The folder is a server setting, not an RPC param.
- Diagnostics are JSON lines on stderr only. Records hold method names from
  the method table, ids, error codes, timings and exception class names.
  Path-like strings (the `audition.ratings.is_path_like` rule that
  `_reject_path_like` uses) are redacted, tracebacks and exception messages are
  never logged, and result paths are never logged. Stray `print` calls from
  libraries go to stderr, not the protocol stream.

## Methods

Each method calls one public Python function and only converts JSON.

| Method | Python function | Params | Result |
| --- | --- | --- | --- |
| `pattern.render` | `ghostbreak.audition.pattern_render.render_pattern` | `pattern` (PatternDocument v1), optional `kit`, `tempo`, `scale` (`1X`, `1/2X`, `1/4X`) | `path`, `sha256`, `pattern_id`, `tempo`, `scale`, `frames`, `sample_rate`, `channels`, `bit_depth`, `duration_s`, `rms`, `peak`, `render_version` |
| `generate.bank` | `ghostbreak.model.generate.generate_pattern_bank` | optional `seed` (0), `count` (16), `styles`, `groove` (`{seed, intensity}`) | `count`, `patterns` (PatternDocument v1 objects) |
| `locks.registry` | `ghostbreak.project.lockregistry.lock_registry` | none | `schema`, `source`, `record`, `statuses`, `counts`, `locks` (index, key, page, label, status, source, range, writer, document_field) |

`audition/render.py` is the reference renderer: the document's `bpm_hint` is
the tempo unless `tempo` is given, micro-timing comes from `micro_ticks`, and
tracks without a voice are silent. WAVs are 44.1 kHz, 24-bit, stereo, peak
limited to full scale, undithered, so the same request gives the same bytes.

The reference renderer plays each step once. `trig_count`, `sample_lock`,
`slice` and `locks` in a document are ignored by `pattern.render` for now.

A synthetic kit spec (no paths) is
`{"kind": "synthetic", "family": "bright-clean", "seed": 0, "tracks": {"0": "kick"}}`.
Every key is optional. The default maps tracks 0 to 3 to `kick`, `snare`,
`closed_hat` and `rim`. Families come from `ghostbreak.samples.synth`.

`locks.registry` is built from [`project/lockspec.py`](../src/ghostbreak/project/lockspec.py),
the evidence-graded `KNOWN` / `INFERRED` / `UNKNOWN` map of lock indices 0 to 31
transcribed from [`research/parameter-locks.md`](research/parameter-locks.md).
`record` also carries the hardware-known layout facts (`base` 98, `stride` 32,
`unlocked` 255, `trig_mask_offset` 9, `sample_lock_index` 31 stored as `slot - 1`).
`tests/test_lockspec.py` fails if the doc table and `lockspec.py` drift apart.
The registry is metadata only and does not change the writer or preflight.

`lock_registry(entries)` accepts any iterable of `LockEntry`, so another
table can be supplied in the same shape.

## Golden fixtures

`tests/fixtures/render-golden/*.json` pair `pattern.render` params with the
expected WAV SHA-256, frame count and RMS and peak tolerances.
`tests/test_render_golden.py` checks them in Python CI and the Electron app can
load the same files. See the folder's README to regenerate them.
