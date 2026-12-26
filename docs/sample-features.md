# Private descriptor cache

From the repository root, point the command at the same one-shot pool used
for [`ghostbreak-index`](sample-index.md) and pass the private index:

```sh
ghostbreak-features "<pool>" --index data/private/sample-index.json
```

The same command works as `python -m ghostbreak.samples.features "<pool>"`.
It writes `data/private/sample-features.json` and, on first run or with
`--recalibrate`, `data/private/feature-calibration.json`. Git ignores
`data/private/`. Keep the cache, calibration, overrides and terminal report
private. Summaries print **counts only** (one-shots, rejects by reason,
sub-roles, skipped-read reasons). They never print private file paths.

```sh
ghostbreak-features "<pool>" \
  --index data/private/sample-index.json \
  --output data/private/sample-features.json \
  --subrole-overrides data/private/sample-subroles.json \
  --calibration data/private/feature-calibration.json
```

## What it measures

Each cache row is keyed by the index `sha256` (files are processed in sorted
hash order). A row holds:

| Field | Source |
| --- | --- |
| `timbre` | [#75](timbre-descriptors.md) `measure_timbre` result |
| `envelope` | existing `measure_envelope` result, including `valid` and `flags` |
| `pitch` | existing `estimate_pitch` for kick/snare/perc classes; otherwise `null` |
| `one_shot` / `one_shot_reason` | one-shot gate (below) |
| `subrole` / `subrole_source` | kit sub-role (below) |
| `cache_version` | integer; bumping it re-measures every row |
| `measured_for` | the gate limits, loop cue and pitch instrument the row was measured with |

Analysis decodes into memory with `ghostbreak.samples.audio`. If the source
rate is not 44.1 kHz, analysis uses the existing SciPy
`resample_to_44100` path. python-soxr is never used. Sources are read-only.

## One-shot gate

Configurable thresholds (defaults shown):

- duration ≤ 2.0 s, or ≤ 3.0 s when the path has a cymbal cue
  (`cymbal`, `crash`, `ride`, …)
- no loop cue in folder or filename (`loop`, `loops`, `looping`)
- a single onset from the [#22](research/onset-validation.md) detector;
  peaks within 40 ms count as one flam
- `measure_envelope(...).valid`, otherwise the first envelope flag is stored
  as `one_shot_reason`

Rejected rows stay in the cache with `one_shot=false` and a reason such as
`duration`, `loop_cue`, `multi_onset`, `no_onset`, or an envelope flag.

## Sub-roles

The #34 index still uses only `kick`, `snare`, `hat`, `perc` and `other`.
Sub-roles live in this sidecar cache, never in `sample-labels.json`.

Priority:

1. `--subrole-overrides` JSON (`data/private/sample-subroles.json` by default)
2. folder then filename cues
3. acoustic fallback for a generic `hat` only: −20 dB decay ≤ 150 ms →
   `closed_hat`, otherwise `open_hat`

Cue maps:

| Sub-role | Cues |
| --- | --- |
| `closed_hat` | ch, chh, closed, closedhat, … |
| `open_hat` | oh, ohh, open, openhat, … |
| `clap` / `rim` / `shaker` / `tom` | those words and their plurals / rimshot |

An override must agree with the row's #34 class (`open_hat` requires `hat`,
`clap` requires `perc`, …). A disagreement stops the build with an error.
Putting those sub-role strings into #34's `sample-labels.json` still fails
index validation — the files stay separate on purpose.

## Incremental cache and calibration

Unchanged `sha256`, `cache_version` and `measured_for` skip descriptor work
entirely (decode and measure are not called). Changed files are re-measured.
So is a file whose verdict or pitch could differ: another `--max-duration`,
`--cymbal-max-duration` or `--flam-window` that applies to it, a move that adds
or removes a loop or cymbal cue, or a class with a different pitch path. Other
renames keep the row. Rows from before `measured_for` existed are re-measured
once. Sub-roles are resolved again on every run.
Unreadable or mismatched sources are counted under `skipped` and do not fail
the run.

`feature-calibration.json` stores versioned per-role percentiles of kit-
relevant descriptors. Adding files does **not** rewrite those percentiles
unless you pass `--recalibrate` (or the calibration file is missing).

## Privacy

Index, features, calibration, sub-role overrides and pool paths stay under
`data/private/` or outside the repository. Do not commit them. Do not paste
pack, folder or file names into public issues, docs or commit messages —
report aggregates and synthetic fixture names only.
