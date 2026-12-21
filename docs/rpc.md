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

- Audio never crosses the pipe. `pattern.render` and `kit.chain_preview` write
  `<cache-dir>/<sha256>.wav` and return its path. The cache defaults to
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
| `kit.layout` | `ghostbreak.project.kitlayout.plan_layout` (`compare_layouts` for `"compare"`) | `kits`, optional `layout` (`"one-slot-per-hit"`), `slot_type`, `guard_frames`, `max_slices`, `flex_ram_budget_mb`, `flex_ram_margin` | a `ghostbreak.kit-layout` plan, or a `ghostbreak.kit-layout-comparison` |
| `kit.chain_preview` | `ghostbreak.audition.chain_preview.render_chain_preview` | optional `kit`, `bits` (16), `guard_frames` (0), `zero_cross_window` (0) | a `ghostbreak.slice-playback` document |

`audition/render.py` is the reference renderer: the document's `bpm_hint` is
the tempo unless `tempo` is given, micro-timing comes from `micro_ticks`, and
tracks without a voice are silent. WAVs are 44.1 kHz, 24-bit, stereo, peak
limited to full scale, undithered, so the same request gives the same bytes.

The reference renderer plays each step once. `trig_count`, `sample_lock`,
`slice` and `locks` in a document are ignored by `pattern.render` for now.

A synthetic kit spec (no paths) is
`{"kind": "synthetic", "family": "bright-clean", "seed": 0, "tracks": {"0": "kick"}}`.
Every key is optional. For `pattern.render` the default maps all eight tracks:
0 to 3 to `kick`, `snare`, `closed_hat` and `rim`, and the aux tracks 4 to 7 to
`clap`, `open_hat`, `shaker` and `ghost_snare` (a deliberately soft voice). A
pattern that only uses tracks 0 to 3 renders the same bytes as before.
`kit.chain_preview` keeps the four core tracks, so its chain is unchanged.
Families come from `ghostbreak.samples.synth`.

`locks.registry` is built from [`project/lockspec.py`](../src/ghostbreak/project/lockspec.py),
the evidence-graded `KNOWN` / `INFERRED` / `UNKNOWN` map of lock indices 0 to 31
transcribed from [`research/parameter-locks.md`](research/parameter-locks.md).
`record` also carries the hardware-known layout facts (`base` 98, `stride` 32,
`unlocked` 255, `trig_mask_offset` 9, `sample_lock_index` 31 stored as `slot - 1`).
`tests/test_lockspec.py` fails if the doc table and `lockspec.py` drift apart.
The registry is metadata only and does not change the writer or preflight.

`lock_registry(entries)` accepts any iterable of `LockEntry`, so another
table can be supplied in the same shape.

## `kit.layout`

Plans how kits would occupy Octatrack slots and reports the slot and Flex RAM
budget (#106, F3-F). It is plan only: it reads nothing from disk and writes
nothing. The planner is [`kit-layout.md`](kit-layout.md); this section is the
wire format.

Params (unknown keys are `-32602`):

| Param | Type | Default | Meaning |
| --- | --- | --- | --- |
| `kits` | array of kit objects, 1 to 16 | required | Kit definitions, below. |
| `layout` | `"one-slot-per-hit"`, `"chain"` or `"compare"` | `"one-slot-per-hit"` | Which plan to return. |
| `slot_type` | `"flex"` or `"static"` | `"flex"` | Slot pool to count. |
| `guard_frames` | integer 0 or more | `0` | Silent frames between chain slices. Chain only. |
| `max_slices` | integer 1 to 64 | `64` | Slices per chain. Chain only. |
| `flex_ram_budget_mb` | number above 0 | `64` | Flex RAM budget. |
| `flex_ram_margin` | number from 0 up to, not including, 1 | `0.1` | Share of the budget kept free. |

A kit object is `{"name": str, "hits": [hit, ...]}` with at least one hit. A
hit is a sample descriptor, post-import (a stereo frame counts once):

```json
{"hit_id": "kick/a.wav", "frames": 22050, "channels": 2, "sample_rate": 44100,
 "bits": 16, "roles": ["kick"], "path": null}
```

Send all seven keys: the planner's JSON loader rejects missing and unknown
keys, as it does for a kit object's `name` and `hits`. Two further keys are
optional and may be left out: `recipe` (a canonical recipe JSON string) and
`source_frames`, given together for a hit imported through a processing recipe
(see [kit layout](kit-layout.md#recipe-processed-hits)). A plan without them
is returned exactly as before. `frames` is at least 1,
`channels` is 1 or 2, `bits` is 16 or 24, `roles` are kit roles, `hit_id` is
unique within a kit and `path` is a string or `null`. `hit_id` and `path` are
names inside a sample pool. An absolute path, a drive letter, a leading
backslash or a `..` segment is `-32602`, so no filesystem location crosses the
pipe or comes back.

Result. `"one-slot-per-hit"` and `"chain"` return the `LayoutPlan.to_json()`
document unchanged:

| Key | Meaning |
| --- | --- |
| `schema`, `version` | `"ghostbreak.kit-layout"`, `1` |
| `layout`, `slot_type`, `guard_frames`, `max_slices`, `flex_ram_budget_mb`, `flex_ram_margin` | The parameters used. |
| `kits` | The kit inputs echoed back. |
| `slots` | Planned slots: `slot` (from 1), `kit_index`, `slot_type`, `sample_rate`, `channels`, `bits`, `hit_ids`, `frames`, `guard_frames`, `wav_bytes`, `ram_bytes_16bit`, `ram_bytes_24bit`, `placements`. Under `"chain"`, `placements` lists `{hit_id, slice_index, start, end}` in frames with `end` exclusive; under `"one-slot-per-hit"` it is empty. |
| `issues` | `{code, severity, message, kit_index}`. Codes are in [`kit-layout.md`](kit-layout.md#issues). |
| `budget` | The `SlotBudgetReport`: `slots_used`, `slots_over`, `flex_slots_free`, `static_slots_free`, `chain_count`, `slices_per_chain`, `total_frames`, `wav_bytes_total`, `ram`, `fits_slots`, `fits`, per-kit `kits`. |

`"compare"` returns the `LayoutComparison.to_json()` document:
`schema` `"ghostbreak.kit-layout-comparison"`, `version`, `one_slot_per_hit`
and `chain` (both plan documents), `slots_saved`, `ram_delta_16bit` and
`ram_delta_24bit`. Tell the two result shapes apart by `schema`.

A plan that does not fit is a normal result with `budget.fits` false and an
`error` issue. Only invalid input is an error. The same params give the same
bytes, and `LayoutPlan.from_json` re-plans a returned document and checks it.
Chain plans carry the `chain-unverified` info issue: nothing can write them,
and `write_kit_banks(layout="chain")` still raises `ValueError`.

## `kit.chain_preview` and the slice-playback contract

`kit.chain_preview` lets the Electron app audition one slice of a chain at a
time. It builds the kit's distinct voices into one chain WAV with
`samples/chain.py` (`build_chain`), caches it, and returns the
`ChainManifest` frame offsets as a playback table. It is strictly read-only
with respect to Octatrack data: the only file it creates is
`<cache-dir>/<wav_sha256>.wav`, and it never calls `write_chain`,
`write_kit_banks`, or anything that writes `.ot`, `markers.work`, a kit bank or
`<name>.chain.json`. The slice marker encoding is unverified on hardware
(#110, A17-A19), so the preview shows how the chain WAV is cut and not how the
Octatrack would read it.

Params (all optional, unknown keys are `-32602`):

| Param | Type | Default | Meaning |
| --- | --- | --- | --- |
| `kit` | synthetic kit spec or `null` | the default kit | Same spec as `pattern.render`. Each distinct voice role, in track order, becomes one slice with `hit_id` equal to the role. A role used by two tracks is one slice. |
| `bits` | `16` or `24` | `16` | Chain bit depth. |
| `guard_frames` | integer 0 to 441000 | `0` | Silent frames between slices. |
| `zero_cross_window` | integer 0 to 44100 | `0` | Trim each hit's edges to a zero crossing within this many frames. |

Result, `schema` `"ghostbreak.slice-playback"`, `version` `1`:

| Key | Meaning |
| --- | --- |
| `read_only` | Always `true`. |
| `path` | Absolute path of the cached chain WAV. Never logged. |
| `wav_sha256`, `wav_bytes` | Hash and size of that file. The name is `<wav_sha256>.wav`. |
| `manifest_id` | `ChainManifest.manifest_id()`. |
| `sample_rate`, `channels`, `bit_depth`, `total_frames`, `duration_s`, `guard_frames`, `slice_count` | Chain format. `channels` is 1 or 2 depending on the kit family (for example 1 for `bright-clean`, 2 for `dark-lofi`). |
| `slices` | One entry per slice, in chain order, below. |
| `manifest` | The full `ghostbreak.slice-chain` `ChainManifest` JSON (`ChainManifest.from_json` accepts it). |

Each `slices` entry:

| Key | Meaning |
| --- | --- |
| `index` | 0-based slice number. |
| `hit_id`, `role` | The hit behind the slice. |
| `start_frame` | First frame of the slice in the chain WAV. |
| `end_frame` | One past the last frame (exclusive). |
| `frames` | `end_frame - start_frame`. |
| `loop_frame` | Absolute loop frame inside the slice, or `null`. |
| `start_s`, `duration_s` | `start_frame / sample_rate` and `frames / sample_rate`. |

To play slice `i`, load `path` once and play from `start_s` for `duration_s`
(or frames `[start_frame, end_frame)` when decoding to a buffer). Guard
frames sit between slices and are silent, so a slice never includes them.
`slices[i + 1].start_frame == slices[i].end_frame + guard_frames`. The
chain's offsets equal the `placements` that `kit.layout` returns for a
`"chain"` plan of the same frame counts and `guard_frames`, and
`wav_bytes` equals the planned slot's `wav_bytes`, so the UI can mix the two.
The same params give the same file and the same response. A corrupt cache file
is rewritten. Real samples are not supported yet: audio and filesystem paths
never cross the pipe, and a server-side sample pool is not part of this slice.

Errors for both methods use the codes above. `-32602` with `error.data.detail`
covers every invalid input; the detail is for the developer and is never
logged. Logs hold the method name, id, code and timing only, so a hit name,
kit name or result path never reaches stderr.

## Golden fixtures

`tests/fixtures/render-golden/*.json` pair `pattern.render` params with the
expected WAV SHA-256, frame count and RMS and peak tolerances.
`tests/test_render_golden.py` checks them in Python CI and the Electron app can
load the same files. See the folder's README to regenerate them.
