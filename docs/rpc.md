# ghostbreak-rpc sidecar (#100)

`ghostbreak-rpc` is the Python half of the studio app. It speaks JSON-RPC 2.0
as NDJSON over stdio: one JSON value per line on stdin, one response line on
stdout for each request with an `id`. A line holding an array is a batch and
gets one array back. Notifications (no `id`) get nothing. EOF on stdin exits
with status 0.

```
ghostbreak-rpc [--cache-dir DIR] [--ratings FILE] [--weights FILE] [--app-data DIR] [--test-card DIR] [--quiet]
python -m ghostbreak.rpc
```

Errors use the standard codes: `-32700` parse error, `-32600` invalid request,
`-32601` method not found, `-32602` invalid params (`error.data.detail` says
why) and `-32603` internal error (no detail). The pattern learning methods add
four application codes from the JSON-RPC server range, listed under
[Error codes](#error-codes).

`NaN`, `Infinity` and numbers too large for a double (`1e999`) are parse errors.
A result that JSON cannot encode (one holding `NaN` or an infinity) is `-32603`
for that request only; the rest of a batch and later requests are still served.

## Privacy

- Audio never crosses the pipe. `pattern.render`, `kit.chain_preview` and
  `process.preview` write `<cache-dir>/<sha256>.wav` and return its path. The
  cache defaults to `$GHOSTBREAK_STUDIO_CACHE`, then
  `data/private/studio-cache/` (git-ignored). The folder is a server setting,
  not an RPC param.
- The pattern ratings log (`--ratings`, default
  `data/private/ratings/pattern-ab.jsonl`) and the learned weights file
  (`--weights`, default `data/private/pattern-weights.json`) are server
  settings too. No param names either file, and no result returns their location.
- `kits.*` keeps its files in the app-data folder (`--app-data`, then
  `$GHOSTBREAK_APP_DATA`, then the per-user data folder), also a server setting.
  Results do name sample roots and stored kit files, because the app shows and
  plays them.
- The pattern library (`--app-data`, then `$GHOSTBREAK_APP_DATA`, then the
  per-user data folder) is a server setting as well. Patterns, families and kits
  are named by id. A link at or below `patterns/`, `kits/` or `ratings/` that
  leads out of the library is refused.
- The test card (`--test-card`, then `$GHOSTBREAK_TEST_CARD`) is a server
  setting with no default. `banks.build` and `export.project` write only within
  it, and `preflight.run` inspects only sets inside it.
- `reference.analyze` takes private paths as params and never gives one back:
  results, errors, stored templates and log records hold numbers and the chosen
  id. `groove.save` and `groove.delete` write the learned templates in
  `data/private/groove/templates.json` (git-ignored) and nowhere else.
- Diagnostics are JSON lines on stderr only. Records hold method names from
  the method table, ids, error codes, timings and exception class names.
  Path-like strings and audio filenames (`audition.ratings.is_private_name`)
  are redacted, also in ids: the log shows `<redacted>` while the response keeps
  the id it was sent. Tracebacks and exception messages are
  never logged, and result paths are never logged. Stray `print` calls from
  libraries go to stderr, not the protocol stream.

## Methods

Each method calls one public Python function and only converts JSON.

| Method | Python function | Params | Result |
| --- | --- | --- | --- |
| `pattern.render` | `ghostbreak.audition.pattern_render.render_pattern` | `pattern` (PatternDocument v1), optional `kit` or `kit_id`, `tempo`, `scale` (`1X`, `1/2X`, `1/4X`), `fill_active`, `fill_last_bar` | `path`, `sha256`, `pattern_id`, `tempo`, `scale`, `frames`, `sample_rate`, `channels`, `bit_depth`, `duration_s`, `rms`, `peak`, `render_version`, `fill_active`, `fill_last_bar`, `kit_id` |
| `generate.bank` | `ghostbreak.model.generate.generate_pattern_bank` | optional `seed` (0), `count` (16), `styles`, `groove` (`{seed, intensity, template}`, [below](#groove-templates-108)) | `count`, `patterns` (PatternDocument v1 objects) |
| `locks.registry` | `ghostbreak.project.lockregistry.lock_registry` | none | `schema`, `source`, `record`, `statuses`, `default_allowed`, `renderer_preview_locks`, `counts`, `locks` (index, key, page, label, status, preview_only, source, range, writer, document_field) |
| `export.project` | `ghostbreak.project.export.export_project` | `patterns` (1–16 PatternDocument v1), `set_name`, `project_name`, optional `card`, `kit` or `kit_id`, `bpm`, `micro_timing`, `allow_locks`, `os_version`, `flex_ram_budget_mb` | `exported`, `set_dir`, `project_dir`, `bpm`, `patterns`, `steps`, `samples`, `bank_checksum`, `micro_timing`, `allowed_locks`, `locks_written`, `written_locks`, `preview_only`, `preview_only_locks`, `warnings`, `preflight` |
| `preflight.run` | `ghostbreak.project.preflight.check_set` | `set_dir` or `set_name` (inside `--test-card`), optional `card`, `patterns`, `steps`, `bpm`, `bars`, `banks`, `custom`, `allow_locks`, `parent_listing_before`, `parent_listing_after` | `passed`, `listing_passed`, `project_passed`, `parent_passed`, `listing`, `project`, `parent`, `files`, `hashes`, `slots`, `project_slots`, `allowed_locks`, `observed_locks`, `preview_only_locks` |
| `kit.layout` | `ghostbreak.project.kitlayout.plan_layout` (`compare_layouts` for `"compare"`) | `kits`, optional `layout` (`"one-slot-per-hit"`), `slot_type`, `guard_frames`, `max_slices`, `flex_ram_budget_mb`, `flex_ram_margin` | a `ghostbreak.kit-layout` plan, or a `ghostbreak.kit-layout-comparison` |
| `kit.chain_preview` | `ghostbreak.audition.chain_preview.render_chain_preview` | optional `kit`, `bits` (16), `guard_frames` (0), `zero_cross_window` (0) | a `ghostbreak.slice-playback` document |
| `rating.pair` | `ghostbreak.audition.pattern_session.render_matched_pair` | `seed` or `pattern_a` and `pattern_b`, plus options | a blind trial: `trial_id`, `first`, `second` (level-matched WAVs) |
| `rating.vote` | `ghostbreak.patterns.ratings.append_pattern_rating` | `trial_id`, `vote`, optional `tags`, `notes` | `recorded`, `revealed` blind mapping |
| `rating.list` | `ghostbreak.patterns.ratings.scan_pattern_ratings` | optional `limit`, `offset`, `newest_first`, `include_patterns` | `total`, `records` |
| `rating.summary` | `ghostbreak.patterns.ratings.scan_pattern_ratings` | none | vote, tag and corrupt-line counts |
| `prefs.fit` | `ghostbreak.patterns.ratings.fit_pattern_preferences` | optional `top`, `skip_corrupt`, `save`, `prior` | weights, top features, `counts`, `saved` |
| `prefs.get` | `ghostbreak.patterns.learn.load_pattern_fit` | optional `top` | the current preferences, or `available: false` |
| `prefs.reload` | `ghostbreak.patterns.learn.load_pattern_fit` | optional `top` | the preferences re-read from the weights file |
| `generate.candidates` | `ghostbreak.model.generate.generate_pattern_bank` | optional `seed`, `count`, `styles`, `groove`, `rank`, `preview` | seeded `candidates`, ranked when preferences exist |
| `process.preview` | `ghostbreak.samples.recipe_preview.preview_recipe` | `source`, optional `recipe`, `bit_depth` (24) | cached preview WAV, before/after metrics, recipe provenance |
| `process.commit` | `ghostbreak.samples.recipe_preview.commit_recipe` | `source`, `audio_pool`, optional `recipe`, `bit_depth`, `container`, `dither_seed` | one imported pool file with `ProcessingRecord` provenance |
| `kits.*` | see [Stored kits](#stored-kits-147-148) | | |
| `patterns.*`, `combo.*`, `banks.*` | see [Pattern library](#pattern-library-149-150) | | |
| `reference.analyze`, `groove.*` | see [Groove templates](#groove-templates-108) | | |

`audition/render.py` is the reference renderer: the document's `bpm_hint` is
the tempo unless `tempo` is given, micro-timing comes from `micro_ticks`, and
tracks without a voice are silent. Two loops may last at most 300 s and a stored
kit sample at most 60 s; longer requests are `-32602`, checked before any audio
is decoded. The limit covers slow scales and a slow `bpm_hint`. WAVs are
44.1 kHz, 24-bit, stereo, peak limited to full scale, undithered, so the same
request gives the same bytes.

The reference renderer plays each step once by default. `sample_lock` and
`slice` in a document are ignored by `pattern.render` for now. Preview-only
approximations apply for `ptch` (pitch), `atk`/`hold`/`rel` (AHR envelope),
`vol` (explicit AMP VOL) and `rtrg`/`rtim` (retrig) — all inferred controls
whose byte-to-unit scaling is unverified on MKII OS 1.40C. When a rendered
document carries locks, the result adds `preview_only: true`,
`preview_only_locks`, `ignored_locks` and `preview_only_note`; documents
without locks produce the exact same bytes and fields as before.
`FILL` and `!FILL` trig conditions are honoured: `fill_active` turns FILL mode on
throughout and `fill_last_bar` for the last bar of each loop. Trigs with any
other condition always play.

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
Every inferred and unknown entry is explicitly flagged `preview_only: true`
(only index 31, the hardware-known Flex sample lock, has `preview_only: false`).
`record` also carries the hardware-known layout facts (`base` 98, `stride` 32,
`unlocked` 255, `trig_mask_offset` 9, `sample_lock_index` 31 stored as `slot - 1`).
`tests/test_lockspec.py` fails if the doc table and `lockspec.py` drift apart.
`export.project` and `preflight.run` both use the same registry policy:
`allow_locks` defaults to `[15, 31]` (AMP VOL and Flex sample locks), rejecting
all other inferred and unknown locks unless explicitly opted in. Supplying
`allow_locks` **replaces** that default allowlist rather than extending it:
when exporting patterns with velocity-derived AMP VOL, include `"vol"` (or `15`
/ `"inferred"`) alongside any opted-in locks. In `export.project`, the inline
`preflight` summary reports `listing: "passed"`, `project: "passed"`,
`parent: "pending"` and `passed: false`, because comparing the card's parent
folder requires separate before/after snapshots passed to `preflight.run` (just
as with `banks.build`).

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

The Electron app in [`studio/`](../studio/README.md) is the first client of
`kit.layout` and `kit.chain_preview`. Its tests run the real sidecar and keep
fixtures of both results, so a change to either wire format fails the studio CI
job until `UPDATE_FIXTURES=1` regenerates them.

## Pattern rating, preferences and candidates (#104, F1-H)

`rating.*`, `prefs.*` and `generate.candidates` expose the Frontier 1 loop to
the Electron app (#129): audition two patterns blind, record the vote, fit
`PatternPreferences` and generate candidates ranked by what was learned. All
DSP and Bradley–Terry maths stays in Python: the same
[`ghostbreak-audition patterns`](pattern-ratings.md#ghostbreak-audition-patterns)
and [`ghostbreak-learn --space pattern`](pattern-ratings.md#ghostbreak-learn---space-pattern)
code paths run here, and the app only sends params and plays WAVs.

A typical session:

1. `generate.candidates` returns ranked `PatternDocument`s, optionally with a
   preview render each (`pattern.render` plays the same patterns on any kit).
2. `rating.pair` renders two patterns with one kit and tempo, level-matches
   them and returns two WAV paths in a random, hidden order plus a `trial_id`.
3. The app plays `first` and `second` and sends `rating.vote`. The reply
   reveals which pattern was which.
4. `prefs.fit` refits from the log and saves the weights. `prefs.get` and
   `generate.candidates` use them from then on.

The methods only append votes to the ratings log and write the weights JSON
(plus cached WAVs). None of them calls a `.ot`, bank, marker or p-lock writer,
and none changes `kit.*`, `pattern.*` or the original methods.

State. Open trials (up to 256, oldest dropped first) and the current
preferences live in memory for the life of the process. The ratings log and the
weights file are the durable record: a restarted sidecar answers `prefs.get`
from the weights file, and a trial that was lost is recovered by calling
`rating.pair` again (it re-renders from the cache).

### Error codes

| Code | Name | When |
| --- | --- | --- |
| `-32602` | invalid params | Unknown or missing param, wrong type or range, a pair that cannot be stored (identical patterns, path-like text), an unknown vote or tag. `error.data.detail` says why. The trial stays open. |
| `-32001` | trial not found | `rating.vote` with a `trial_id` that was never issued, was evicted or belongs to a previous process. Call `rating.pair` again. |
| `-32002` | trial already rated | `rating.vote` on a `trial_id` that already has a vote. Votes are append-only; start a new trial with `rating.pair` (a repeat with a different `blind_seed` is how consistency is measured). |
| `-32003` | ratings log corrupt | `prefs.fit` found corrupt lines and `skip_corrupt` is false. `error.data` has `detail` (`line N: …`, never a file name), `corrupt_count` and `corrupt_lines`. |
| `-32004` | store error | The ratings log or weights file cannot be read or written (permissions, a directory, a symlink, a weights file of another space or corrupt JSON, or `--ratings` pointing at the kit log). `error.data.detail` is generic and never names a path. |

`rating.list` and `rating.summary` tolerate corrupt lines and report them. A
corrupt weights file makes `prefs.get` and `prefs.reload` fail with `-32004`,
while `generate.candidates` carries on unranked with a `warnings` entry.

### `rating.pair`

Starts one blind A/B trial. Params (unknown keys are `-32602`). Choose one
source:

| Param | Type | Default | Meaning |
| --- | --- | --- | --- |
| `seed` | integer | none | Seed mode: the same candidate pairs as `ghostbreak-audition patterns --seed`. |
| `pairs` | integer 1 to 15 | `4` | Seed mode: pairs in the seeded bank. |
| `index` | integer 0 to `pairs - 1` | `0` | Seed mode: which pair. By default pair `i` compares bank patterns `i` and `i + 1`. |
| `active` | boolean | `false` | Seed mode only. Choose [informative pairs](pattern-ratings.md#active-comparisons) using the current fit or equal odds when absent. |
| `style` | generator style | `"jungle"` | Seed mode: style of the bank. |
| `groove_intensity` | number 0 to 1 | `0.5` | Seed mode: micro-timing of the candidates. |
| `pattern_a`, `pattern_b` | PatternDocument v1 | none | Patterns mode: two different documents to compare. The seed-mode params are rejected here. |

Common params:

| Param | Type | Default | Meaning |
| --- | --- | --- | --- |
| `tempo` | number above 0 | `bpm_hint` of the first pattern (seed mode) or of `pattern_a` | One tempo for both sides, so only the pattern differs. |
| `scale` | `1X`, `1/2X`, `1/4X` | `"1X"` | Step length, as `pattern.render`. |
| `kit` | synthetic kit spec or `null` | the full 8-track default kit | One kit for both sides (see above). |
| `blind_seed` | integer 0 to 2^63-1 | random | Fixes which pattern plays first. The same value gives the same order and `trial_id`. Omit it for a fresh random order. |
| `session_id` | token up to 64 characters, no `/`, `\`, `..` | `"rpc"` | Stored with the vote. |

Result:

| Key | Meaning |
| --- | --- |
| `trial_id` | Opaque id to pass to `rating.vote`. A hash of the play order and `session_id`. |
| `session_id`, `blind` | The session and `true`. |
| `source` | `{"mode": "seed", seed, pairs, index, style, groove_intensity}` or `{"mode": "patterns"}`. Active selection adds `"active": true` to the seed source. |
| `tempo`, `scale` | What both sides played at. |
| `first`, `second` | The two sides in play order: `label` (`"1"` or `"2"`), `path`, `sha256`, `frames`, `sample_rate`, `channels`, `bit_depth`, `duration_s`, `rms`, `peak`, `render_version`. |
| `lufs` | `first` and `second` loudness after matching and the `target` (-14). |
| `votes`, `tags` | The values `rating.vote` accepts. |

The result never names the patterns: the mapping is revealed only by
`rating.vote`. Both files are the same length, 44.1 kHz, 24-bit stereo, written
as `<cache-dir>/<sha256>.wav` (never logged). Level matching is the BS.1770
match the CLI uses (`audition/loudness.py`), so the listener rates the pattern
and not the loudness. The same params give the same files.

### `rating.vote`

Params: `trial_id` and `vote` (required), `tags` (list of `too-busy`,
`too-sparse`, `stiff`, `sloppy`, `incoherent`, `weak-groove`, `great`; default
`[]`) and `notes` (string up to 1000 characters, or `null`). `vote` is relative
to the play order: `"1"` the first side won, `"2"` the second, `"t"` tie, `"x"`
skip.

It appends one `ghostbreak.pattern-rating/1` record (see
[`pattern-ratings.md`](pattern-ratings.md#record)) with a single synced
`O_APPEND` write, so earlier lines are never rewritten and a crash keeps the
votes already given. Errors: `-32602`, `-32001`, `-32002`, `-32004`.

Result:

| Key | Meaning |
| --- | --- |
| `recorded` | `true`. |
| `trial_id`, `session_id`, `timestamp` | The trial and the stored time (ISO-8601 with offset). |
| `vote`, `tags`, `notes` | As stored. |
| `revealed` | `{"1": <pattern id>, "2": <pattern id>}`, the blind mapping. |
| `pattern_a_id`, `pattern_b_id` | The two PatternDocument ids in the order the patterns were supplied. |
| `winner_id` | The preferred pattern id, or `null` for a tie or skip. |

### `rating.list`

Params (all optional): `limit` (1 to 500, default 50), `offset` (0 or more,
default 0), `newest_first` (boolean, default `true`) and `include_patterns`
(boolean, default `false`).

Result: `total` (valid records), `offset`, `limit`, `returned`, `newest_first`,
`corrupt_count` and `records`. A record has `index` (0-based position in the
log, oldest first), `session_id`, `timestamp`, `pattern_a_id`, `pattern_b_id`,
`play_order`, `vote`, `tags` and `notes`, plus the `pattern_a` and `pattern_b`
snapshots with `include_patterns`. Pages never include corrupt lines.

### `rating.summary`

No params. Result: `total`, `votes` (counts for `"1"`, `"2"`, `"t"`, `"x"`),
`fitted` (everything but skips), `ties`, `skipped`, `tags` (a count for every
tag), `patterns` and `sessions` (distinct), `first_timestamp` and
`last_timestamp` (`null` for an empty log), `corrupt_count` and `corrupt_lines`
(line numbers, at most 20).

### `prefs.fit`

Fits `PatternPreferences` from the whole ratings log with
`fit_pattern_preferences`, which calls `learning.bt.fit`: the same fit as
`ghostbreak-learn --space pattern`. Params (all optional):

| Param | Type | Default | Meaning |
| --- | --- | --- | --- |
| `top` | integer 1 to 64 | `5` | Size of `top_positive` and `top_negative`. |
| `skip_corrupt` | boolean | `false` | Fit despite corrupt log lines. Otherwise `-32003`. |
| `save` | boolean | `true` | Write the weights file. |
| `prior` | object or `null` | zero prior | A weight for every feature, the shrinkage target (as `ghostbreak-learn --prior`). Unknown features are `-32602`. |

The fit becomes the current preferences for `prefs.get` and
`generate.candidates`. With no usable ratings the result is the prior, `saved`
is `false` and nothing is written, so an empty log never replaces learned
weights (the CLI writes the prior; this method does not).

Result: the preferences document below, plus `saved` and:

| Key | Meaning |
| --- | --- |
| `counts` | `read` (valid records), `fitted` (including ties), `ties`, `skipped` and `corrupt` (lines ignored). |
| `warnings` | Fit warnings, such as "no usable ratings" or every pair having identical features. |

Preferences document (shared by `prefs.fit`, `prefs.get` and `prefs.reload`):

| Key | Meaning |
| --- | --- |
| `available` | `true`. When no weights exist: `{"available": false, "source": null, "space": "pattern"}` and nothing else. |
| `source` | `"fit"` (this process), or `"disk"` (the weights file). |
| `space` | `"pattern"`. |
| `weights` | Every feature key in [`pattern-features.md`](pattern-features.md) to its weight. |
| `top_positive`, `top_negative` | `[{"feature", "weight"}]`: the largest positive and most negative weights (zeros excluded, ties by feature name). |
| `sample_count`, `rejected_count` | Votes fitted and skips. |
| `held_out_accuracy`, `consistency` | Cross-validated accuracy and repeat agreement, or `null`. |
| `lambda` | Chosen shrinkage. |
| `log_version`, `calibration_version`, `prior_version`, `feature_schema_version` | Provenance versions. |
| `warnings` | As above. |

Errors: `-32602`, `-32003`, `-32004`.

### `prefs.get` and `prefs.reload`

Params: optional `top` (1 to 64, default 5).

`prefs.get` returns the current preferences: the last `prefs.fit` in this
process, otherwise the weights file (loaded once and kept). `prefs.reload`
discards the in-memory model and re-reads the weights file, for example after
`ghostbreak-learn --space pattern` ran elsewhere, and returns `available:
false` if the file is gone. Errors: `-32602`, `-32004`.

### `generate.candidates`

Generates seeded candidate PatternDocuments with the same generator as
`generate.bank` and ranks them with the current preferences. Params (all
optional):

| Param | Type | Default | Meaning |
| --- | --- | --- | --- |
| `seed` | integer | `0` | Bank seed. |
| `count` | integer 1 to 16 | `8` | Candidates. |
| `styles` | list of styles | all | Cycled in order, as `generate.bank`. |
| `groove` | `{seed, intensity, template}` or `null` | `{"intensity": 0.5}` | Micro-timing, as `generate.bank` but audible by default. `intensity` 0 gives `generate.bank`'s patterns. |
| `rank` | boolean | `true` | Rank by the current preferences when there are any. |
| `preview` | `{kit, tempo, scale}` or `null` | `null` | Render every candidate as `pattern.render` does and attach the result. Every key is optional. |

Ranking uses the Bradley–Terry utility `wᵀ φ(pattern) / scale`. Only
differences matter (`utility(a) - utility(b)` is the model's pairwise
`score`, and `σ` of it is `P(a preferred over b)`), so the number is relative.
Preferences count as available when they hold any non-zero weight.

Result:

| Key | Meaning |
| --- | --- |
| `seed`, `count` | As requested and returned. |
| `ranked` | `true` when ordered by score. |
| `preferences` | `{available, source, sample_count}`; `source` and `sample_count` are `null` when unavailable. |
| `warnings` | For example an unreadable weights file. |
| `candidates` | Best first when ranked, generation order otherwise. |

Each candidate: `index` (generation order), `rank` (1 is best, or `null`),
`score` (or `null`), `pattern_id`, `pattern` (a PatternDocument v1 object) and
`preview` (a `pattern.render` result, or `null`). The same params and the same
log give the same response. Feed two candidates to `rating.pair`'s
`pattern_a` and `pattern_b` to rate them.

## Recipe preview and commit (#105, F5-H)

`process.preview` and `process.commit` expose Frontier 5's versioned
sample-processing recipes to the Electron recipe editor (#130). All DSP stays
in Python (`samples/recipe.py`); the app sends a recipe document, plays the
cached preview WAV over `gb-audio://`, and commits into a set's `AUDIO` pool.
Neither method writes `.ot`, banks, markers or p-locks. `pad_leading` stays
opt-in until the [#21](https://github.com/pmsorhaindo/ghostbreak/issues/21)
blind listen decides — see [padding-policy.md](padding-policy.md).

### Source

`source` is either:

| Form | Meaning |
| --- | --- |
| string | Absolute or relative path of a readable WAV/AIFF on the sidecar host. The source file is never modified. |
| `{"kind": "path", "path": "..."}` | Same as the string form. |
| `{"kind": "synthetic", "family", "role", "seed"}` | A synthetic one-shot from `ghostbreak.samples.synth`. Every key is optional: defaults are `bright-clean`, `kick`, `0` (the same family/seed defaults as `pattern.render`). |

Unknown source keys or kinds are `-32602`. Synthetic refs never carry a
filesystem path across the pipe as an input; path sources may, and result
paths are never logged.

### Recipe

`recipe` is a `ghostbreak.recipe` v1 document
(`{"schema": "ghostbreak.recipe", "version": 1, "ops": [...]}`), or omitted
for the empty recipe (`name` `"default"`). Validation is strict: unknown ops,
wrong types, duplicates and out-of-order ops are `-32602` with
`error.data.detail`. See [sample-import.md](sample-import.md#recipes-105-f5-c-f5-d-f5-e-f5-f-f5-g).

### `process.preview`

Params: `source` (required), optional `recipe`, optional `bit_depth` (`16` or
`24`, default `24`).

Applies the recipe in memory, encodes a PCM WAV (undithered, so the same
inputs give the same bytes) and stores it as `<cache-dir>/<sha256>.wav`. A
corrupt cache file is rewritten. The source is never written.

Result, `schema` `"ghostbreak.process-preview"`, `version` `1`:

| Key | Meaning |
| --- | --- |
| `read_only` | Always `true`. |
| `path` | Absolute path of the cached WAV. Never logged. Compatible with Studio's `gb-audio://cache/<sha256>.wav`. |
| `sha256`, `wav_bytes` | Hash and size of that file. The name is `<sha256>.wav`. |
| `sample_rate`, `channels`, `bit_depth`, `frames`, `duration_s`, `peak`, `rms`, `loudness_db` | After metrics (peak/RMS linear full-scale; `loudness_db` is `hit_loudness_db`, or `null` when silent). |
| `before`, `after` | The same metric object for the prepared source and the processed output. |
| `recipe`, `recipe_name`, `recipe_fingerprint` | The validated recipe document plus its canonical name and SHA-256. |
| `processing` | The `ProcessingRecord` / `DspProcessingRecord` from `Recipe.apply` (F5-G provenance when the recipe uses a DSP op). |
| `pad_leading` | `true` only when the recipe includes a `pad_leading` op. Default recipes are `false`. |
| `source` | The resolved source descriptor (`kind`, and either `path`/`name` or `family`/`role`/`seed`/`name`). |

Example:

```json
{"jsonrpc":"2.0","id":1,"method":"process.preview",
 "params":{
   "source":{"kind":"synthetic","role":"snare","seed":3},
   "recipe":{"schema":"ghostbreak.recipe","version":1,
             "ops":[{"op":"hpf","cutoff_hz":120,"order":2},
                    {"op":"gain_peak","target_db":-6}]}
 }}
```

### `process.commit`

Params: `source` and `audio_pool` (required), optional `recipe`, `bit_depth`
(`16` or `24`, or omit to keep the importer default), `container`
(`"wav"` / `"aiff"`, default `"wav"`) and `dither_seed` (integer ≥ 0).

`audio_pool` must be the set's `AUDIO` folder or a folder inside it (same
rule as `import_samples`). The method calls `import_samples(..., recipe=)` so
pool naming, byte-copy / convert behaviour and `ProcessingRecord` provenance
match a CLI import. Synthetic sources are materialised to a temporary WAV
first; path sources are never modified. No `.ot`, bank, marker or p-lock
writer is called.

Result, `schema` `"ghostbreak.process-commit"`, `version` `1`:

| Key | Meaning |
| --- | --- |
| `path` | Absolute path of the pool file that was written. Never logged. |
| `project_path` | The `../AUDIO/...` string a project writer would store. |
| `source_name`, `source_sha256` | Source file name and manifest digest. |
| `sha256` | SHA-256 of the written pool bytes. |
| `sample_rate`, `channels`, `bit_depth`, `frames`, `duration_s`, `container` | Pool file format. |
| `byte_copied`, `dither_applied` | As `ImportedSample`. |
| `recipe`, `recipe_name`, `recipe_fingerprint`, `processing`, `pad_leading`, `source` | As `process.preview`. |

Example:

```json
{"jsonrpc":"2.0","id":2,"method":"process.commit",
 "params":{
   "source":"/data/samples/kick.wav",
   "audio_pool":"/card/AUDIO",
   "recipe":{"schema":"ghostbreak.recipe","version":1,"ops":[]}
 }}
```

An empty or omitted recipe is the default import: no `pad_leading`, and
flag-equivalent recipes keep the pool names and bytes the importer always
produced.

## Stored kits (#147, #148)

`kits.*` configures sample roots, generates kits from them into app-data, and
evaluates and rates those kits. [kits.md](kits.md#app-data-147) explains the
scanner, the store, the score and the learning. Source samples are only read,
and no method here writes `.ot`, banks, markers or p-locks. `pad_leading` is
always off.

`genre` is `dnb`, `jungle`, `techno` or `house`; `subgenre` is one of that
genre's keys from `kits.genres`, or `null` for the parent genre.

| Method | Python function | Params | Result |
| --- | --- | --- | --- |
| `kits.genres` | `ghostbreak.kits.subgenres.genre_tree` | none | `genres`: each with `label`, `description`, `style`, `bpm` and its `subgenres` |
| `kits.sources.list` | `ghostbreak.samples.sources.load_sources` | none | `roots` (`id`, `path`, `label`, `enabled`, `available`) and `suggested` library folders found on this machine |
| `kits.sources.set` | `ghostbreak.samples.sources.save_sources` | `roots`: absolute paths, or `{path, label?, enabled?}`. Replaces the whole list | as `kits.sources.list` |
| `kits.sources.scan` | `ghostbreak.samples.sources.scan_sources` | optional `limit` (1 to 5000, default 500) new files to measure | `one_shots` per class, `one_shot_total`, `rejected` per reason, `measured`, `reused`, `remaining`, `complete`, `roots` |
| `kits.generate` | `ghostbreak.kits.store.generate_kits` | `genre`, optional `subgenre`, `seed` (0), `count` (1 to 8), `name`, `tempo` | `requested`, `count`, `kits` (details plus `existing` and `repaired`), `relaxed_gates` |
| `kits.list` | `ghostbreak.kits.store.list_kits` | optional `genre`, `subgenre`, `limit` (100), `offset` | `total`, `kits` (summaries, newest first), `unreadable` ids |
| `kits.get` | `ghostbreak.kits.store.get_kit` | `kit_id` | details plus `damaged_roles`, whose sample `path` is `null` |
| `kits.delete` | `ghostbreak.kits.store.delete_kit` | `kit_id` | `deleted`, `kit_id` |
| `kits.evaluate` | `ghostbreak.kits.evaluate.evaluate_kit` | `kit_id`, optional `genre`, `subgenre` (default the kit's own), `compare` (`none`, `genre`, `all`; default `genre`) | `evaluation`, `preference`, `comparison` (best first) |
| `kits.rate` | `ghostbreak.kits.evaluate.rate_kit` | `kit_id`, `stars` (1 to 5) or `thumbs` (`up`, `down`), and/or `against` (another kit id) with `outcome` (`this`, `other`, `tie`); optional `genre`, `subgenre`, `context` (`pattern_id`, `pattern_seed`, `tempo`) | the recorded rating |
| `kits.learn` | `ghostbreak.kits.evaluate.learn_genre` | optional `genre` (default all rated genres) | `updated` fits, `ratings_total`, `corrupt_count`, `progress` per genre and revision |

A kit summary has `kit_id`, `name`, `genre`, `subgenre`, `label`, `seed`,
`created_at`, `score` (genre fit when generated), `revision` (0 is folklore
only), `roles` and the latest `rating`. Details add `folder`, `samples` (role to
`path`, `relative_path`, `sha256`, format and `source`), `manifest`, `scores`,
`evaluation` and `pad_leading`.

`kits.sources.scan` blocks the sidecar while it measures; call it repeatedly
with a modest `limit` until `complete`. `kits.delete` cannot be undone.

Errors: `-32602` for bad params, an empty library or a role with no usable
one-shots; `-32004` when app-data cannot be read or written, or a source sample
changed since the scan, or a symlink stands where a stored folder should be;
`-32005` when no stored kit has the id.

## Pattern library (#149, #150)

Behaviour is described in [pattern-library.md](pattern-library.md).

| Method | Params | Result |
| --- | --- | --- |
| `patterns.generate_family` | `genre`, optional `subgenre`, `seed` (0), `count` (4, from 2 to 8), `name`, `bpm`, `groove_intensity` (0), `groove_template`, `save` (true) | `saved`, `family`, `patterns` (PatternDocuments in bank order) |
| `patterns.list` | optional `group` (`"family"` or `"flat"`), `genre`, `subgenre`, `family_id`, `kit_id`, `min_rating`, `sort` (`"newest"`, `"name"`, `"rating"`) | `total`, `unreadable`, then `families` and `ungrouped`, or `patterns` |
| `patterns.get` | `pattern_id` | metadata, `rating`, `pattern` |
| `patterns.delete` | `pattern_id` or `family_id` | `deleted` ids, `count` |
| `patterns.audition` | `pattern_id`, optional `kit_id` or `kit`, `tempo`, `scale`, `fill_active`, `fill_last_bar` | as `pattern.render`, plus `name` |
| `combo.rate` | `pattern_id`, `kit_id`, any of `pattern_rating`, `kit_rating`, `combo_rating` (1 to 5), optional `notes` | `recorded`, then `pattern`, `kit` and `combo` statistics |
| `combo.ratings` | optional `pattern_id`, `kit_id` | `total`, `corrupt_count`, `patterns`, `kits`, `combos`, best first |
| `banks.preview_plan` | `slots`, optional `kit_id`, `groove`, `bpm`, `micro_timing` (false), `flex_ram_budget_mb` (64) | the plan: `ready`, `slots`, `flex_slots`, `flex_ram`, `issues` |
| `banks.build` | as above, plus `set_name`, `project_name`, optional `card`, `os_version` | `set_dir`, `project_dir`, `samples`, `bank_checksum`, `preflight`, `plan` |

A slot is `{"pattern_id": id}` or `{"family_id": id}`, which adds the whole
family. A request holds at most 16 slots and 16 patterns. Either kind may carry
its own `kit_id` and `groove`; otherwise the top-level one applies, and
`"groove": null` opts a slot out. A bank groove is applied to a copy: the plan
still names the stored pattern, and each slot's `groove` says what it plays with.
A stored `template_id` that is a path or audio file name (only an older version
could record one) is shown as `null`.
With `kit_id` set, `patterns.list` sorts and filters by the combination's rating
instead of the pattern's own.

`banks.preview_plan` writes nothing. `banks.build` refuses a plan that is not
`ready`. It writes to the server's `--test-card` folder and is `-32602` without
one. `card` can name a folder within the test card; a path or link that resolves
outside it, or inside the library, is refused. The set must not exist yet.

`preflight` is `{"passed": false, "listing": "passed", "project": "passed",
"parent": "pending", "files": n}`. A set that fails the listing or project check
is removed and never returned. `passed` stays false because comparing the card's
parent folder is manual ([run sheet](full-bank-run-sheet.md#custom-banks)).

An unknown kit is `-32005`, an unknown pattern or family is `-32006`, and a
library that cannot be read or written, or is reached through a link, is
`-32004`.

## Groove templates (#108)

A groove template is a style (`DnB`, `jungle`, `house`, `groovier techno`), one of
the 13 built-in subgenres, or one learned from your own loops.
[groove-mining.md](groove-mining.md) explains what is measured and
[groove.md](groove.md) what is written.

Wherever a method takes `groove`, it is `{template, intensity, seed}`:

- `template` is an id from `groove.list`. Left out or `null`, each pattern uses
  its own style. Built-in ids win over learned ones, and no learned template
  can take a built-in id.
- `intensity` is 0 to 1. At 0 the output is exactly what it is without a groove.
  `generate.bank` defaults to 0 and `generate.candidates` to 0.5. Everywhere
  else, and in `generate.bank` when a template is named, it is required.
- `seed` defaults to the seed of the bank or of the stored pattern.

`patterns.generate_family` has the same settings as `groove_intensity` and
`groove_template`. In `banks.*`, `micro_timing` still decides whether offsets are
written; without it only the dynamics are.

| Method | Params | Result |
| --- | --- | --- |
| `reference.analyze` | `paths` (1 to 64 absolute WAV/AIFF files or folders), optional `id` (`"reference"`), `kind` (`"auto"`, `"break"`, `"toploop"`), `style`, `bpm`, `min_fit` (0.6), `limit` (64 files, up to 512) | `profiles`, `loops` (numbers per loop), `skipped` counts by reason |
| `groove.list` | optional `style` | `templates` (summaries), `learned_readable` |
| `groove.get` | `template` | a summary plus `profile` |
| `groove.save` | `profile` from `reference.analyze`, optional `replace` (false) | `saved`, `replaced`, the summary |
| `groove.delete` | `template` | `deleted`, `template` |
| `groove.apply` | `pattern` or `pattern_id`, `groove`, optional `save` (false) | `saved`, `grooved`, `pattern` (a grooved copy, or the pattern itself at intensity 0) |
| `groove.match_kits` | `template` (one with a texture), `pattern` or `pattern_id`, `kit_ids` (1 to 16), optional `tempo` | `kits` (`kit_id`, `name`, `distance`), nearest texture first |

A summary has `id`, `source` (`style`, `subgenre`, `learned` or `analyzed`),
`origin` (`mined`, or `design` for the unmeasured built-ins), `kind`, `style`,
`bpm`, `loops`, `hits`, `swing`, `has_feel`, `has_texture` and `shareable`.

`reference.analyze` only reads, and it blocks the sidecar while it measures. When
it finds both breaks and top loops it returns three profiles: `<id>-break`,
`<id>-toploop` and the two layered as `<id>`. Each of those ids that equals the
name of a source file or folder, as given or resolved, or of a file found in
one, is refused, as is a built-in id.

`groove.save` accepts mined profiles only, rejects any unknown field or stray
text, and refuses the id of a built-in. `shareable` is a floor of five loops, not
permission to publish.

`groove.apply` takes a pattern on the grid or with a style's own timing. One that
already carries dynamics or hand-set offsets is `-32602`, also as a bank slot. A
pattern from `generate.bank` or `generate.candidates` records its place in the
bank as `meta.bank_generation` (`styles`, `count`, `index`), so one from any style
sequence can be grooved again. The record is checked by regenerating the bank,
never trusted: hits that differ from what it names are refused all the same. A
saved copy leaves its family, so the family keeps its size, and never replaces a
record the library already holds: that record comes back instead. At intensity 0
nothing changes, so nothing is written whatever `save` says, and `grooved` and
`saved` are false.

A pattern given inline to `groove.apply` or `groove.match_kits` is `-32602` when
any key or string in it, metadata included, is a path or audio file name. The
error does not say which. `groove.match_kits` names no sample either: a kit whose
samples cannot be read or decoded is `-32004` with only its place in `kit_ids`,
and a kit name that is a path or file name comes back as the kit id.

Errors: `-32602` for bad params and unknown templates, `-32004` when a source or
the learned templates cannot be read or written, and `-32005` / `-32006` as above.

## Golden fixtures

`tests/fixtures/render-golden/*.json` pair `pattern.render` params with the
expected WAV SHA-256, frame count and RMS and peak tolerances.
`tests/test_render_golden.py` checks them in Python CI and the Electron app can
load the same files. See the folder's README to regenerate them.
