# Pattern ratings

`ghostbreak.patterns.ratings` stores blind A/B votes between two PatternDocuments
and turns them into Bradley–Terry observations (#104, F1-C). It is the pattern
counterpart of `audition/ratings.py` (kit votes) and `kits/preferences.py` (kit
fit). The feature space is [pattern-features.md](pattern-features.md); the fit
is the shared `ghostbreak.learning.bt`.

Ratings are private: the default log is `data/private/ratings/pattern-ab.jsonl`
(gitignored), next to but never the same file as the kit log `kit-ab.jsonl`.
See #36 before committing or publishing anything derived from them. The CLI is
described under [Command line](#command-line); the studio app reaches the same
loop through the `rating.*`, `prefs.*` and `generate.candidates` methods of
[`ghostbreak-rpc`](rpc.md#pattern-rating-preferences-and-candidates-104-f1-h)
(F1-H).

## Record

One JSON object per line, schema `ghostbreak.pattern-rating/1`.

| Key | Meaning |
| --- | --- |
| `schema` | `"ghostbreak.pattern-rating/1"` |
| `space` | `"pattern"`. Kit records have no `space` and are refused |
| `session_id`, `timestamp` | Non-empty token; ISO-8601 with a UTC offset |
| `pattern_a_id`, `pattern_b_id` | PatternDocument `id` (canonical SHA-256); must differ |
| `pattern_a`, `pattern_b` | PatternDocument snapshots, `meta` emptied. Re-hashed on load and must equal the id |
| `play_order` | The two ids in the order they were played |
| `vote` | `"1"` first played won, `"2"` second played won, `"t"` tie, `"x"` skip |
| `tags` | Subset of `TAGS` (`too-busy`, `too-sparse`, `stiff`, `sloppy`, `incoherent`, `weak-groove`, `great`) |
| `notes` | Optional string up to 1000 characters, or `null` |
| `feature_schema_version`, `calibration_version` | The pattern feature and calibration versions at rating time |

`validate_pattern_rating` rejects missing or unknown keys, another `space`, a
bad vote, tag or timestamp, a play order that is not the two patterns,
snapshots that do not hash to their ids, NaN or infinity anywhere, and
path-like strings (notes are free text and exempt). All errors are
`PatternRatingError`, a `ValueError`.

Snapshots make a record self-contained: features are recomputed from them, so
a later change to the feature scales never needs the original files. The
version fields record what was current; records written under other versions
are still fitted.

## Store

- `append_pattern_rating(record_or_pair, path=None)` validates, then appends one
  line with a single `O_APPEND` write and `fsync`. Earlier lines are never
  rewritten. If a crash left a partial last line, a newline is written first so
  the next record is not glued onto it. Symlinks and the kit log are refused.
- `scan_pattern_ratings(path)` returns the valid records and a `LineError` for
  each corrupt line. A missing file is an empty log.
- `read_pattern_ratings(path, skip_corrupt=False)` raises
  `PatternRatingLogError` naming the file and first bad line, or drops bad
  lines when `skip_corrupt=True`.
- `PatternRatingStore(path)` bundles these.

## Learning

```python
from ghostbreak.patterns.ratings import (
    AuditionPair, PatternRatingStore, fit_pattern_preferences,
)

store = PatternRatingStore()
store.append(AuditionPair(doc_a, doc_b, vote="1", session_id="s1", tags=("great",)))

model = fit_pattern_preferences(store)           # PatternPreferences
model.probability_a_preferred(doc_x, doc_y)       # σ(wᵀ z)
model.to_json()                                   # weights document, "space": "pattern"
```

`AuditionPair.to_observation()` returns a `bt.Observation` whose `delta` is
`standardised_pattern_difference(a, b)` and whose `outcome` resolves the vote
through `play_order` (+1 A preferred, −1 B, 0 tie); skips return `None` and are
counted in `rejected_count`. `fit_pattern_preferences` accepts a log path, a
store, or an iterable of pairs and records, and returns the prior when there
are no ratings. Writing the weights file is the job of `ghostbreak-learn`.

## Command line

### `ghostbreak-audition patterns`

```sh
ghostbreak-audition patterns --seed 7 --pairs 4
```

Blind, level-matched A/B sessions on `PatternDocument`s, the pattern twin of the
kit session in [audition.md](audition.md). Kit flags (`--kits`, `--pool`,
`--synthetic`, `--features`) do not exist here.

1. By default, `--pairs N` (1 to 15, default 4) candidate pairs come from one seeded bank of
   `N + 1` patterns in `--style` (default `jungle`) with `--groove-intensity`
   micro-timing (0 to 1, default 0.5). Pair `i` compares bank patterns `i` and
   `i + 1`. The same flags always give the same pairs.
2. Both sides of a pair play at the same tempo (`--bpm`, else the first
   pattern's `bpm_hint`) and `--scale`, through the same synthetic kit
   (`--kit-family`, `--kit-seed`), so only the pattern differs.
3. The two renders are level-matched (BS.1770, same as kits) and written to
   `data/private/audition-sessions/<session>/wav/pair_NN_1.wav` and `_2.wav`.
   `--session-root` overrides the folder; `--afplay` plays each file on macOS.
4. A seeded blind mapping (`blind_mapping.json`) assigns patterns to the labels
   `1` and `2`; it is shown only after the vote. The session adds one repeated
   pair (same patterns, order re-randomised) to measure consistency.
5. Vote `1`, `2`, `t` (tie) or `x` (skip), then optional comma-separated tags
   from `TAGS`. Each vote is appended at once to
   `data/private/ratings/pattern-ab.jsonl` (`--ratings` overrides it; the kit
   log is refused), so an interrupted session keeps the votes already given.
   `--export-only` writes the WAVs and exits without voting.

Errors print `ghostbreak-audition patterns: <message>` and exit 2; unknown flags
exit 2 through argparse. Tests drive the command with the `input_fn` / `stdin`
and `play_fn` hooks of `ghostbreak.audition.pattern_cli.main`.

#### Active comparisons

```sh
ghostbreak-audition patterns --seed 7 --pairs 4 --active
```

`--active [WEIGHTS]` chooses comparisons from 16 patterns in the requested
style. It reads the saved pattern fit, assuming equal odds if the default
file is absent. An explicit path must exist. With the same seed and fit,
the comparison order is reproducible. The blind shuffle and repeat still
happen after selection.

For each pair, the selector uses the standardised feature difference `z`
and predicted win probability `p`. It starts with an identity information
matrix and greedily chooses the pair giving the largest determinant after
adding `p(1-p) z zᵀ`. This favors audible contrasts with uncertain outcomes
and reduces the benefit of repeating similar contrasts within a batch.
Identical IDs, zero differences and repeated unordered pairs are excluded.
The seed breaks ties. Run the learner again after voting to update the fit.

### `ghostbreak-learn --space pattern`

```sh
ghostbreak-learn --space pattern [--log LOG] [--output OUT] [--prior PRIOR] [--top N] [--skip-corrupt]
```

Fits `PatternPreferences` from the pattern log (default
`data/private/ratings/pattern-ab.jsonl`) with `fit_pattern_preferences`, which
calls `learning.bt.fit`, and writes the weights document to
`data/private/pattern-weights.json` (`"space": "pattern"`). It prints:

- a `wrote <path> space=pattern samples=… rejected=… held_out_accuracy=…
  consistency=… lambda=…` line, then ratings read, fitted (with the number of
  ties), skipped and corrupt;
- the `--top` (default 5) largest positive and most negative learned weights.

Warnings go to stderr. With no usable ratings (a missing or empty log, or only
skips) the prior is written and a warning says so, as for kits; this replaces an
earlier weights file at `--output`. A corrupt log line fails with exit 2 naming
the file and line unless `--skip-corrupt` is given. `--prior` takes a complete
JSON object of weights (or a weights document). `--calibration` is kit-only and
`--top` and `--skip-corrupt` are pattern-only; the wrong combination is an
argparse error. `--space kit` is the default and behaves exactly as before.

### `ghostbreak-banks --prefer`

```sh
ghostbreak-learn --space pattern
ghostbreak-banks "<card-folder>" --set GHOST --project BREAKS \
  --pool "<pool>" --seed 39 --kits 2 --prefer
```

`--prefer [WEIGHTS]` reads `data/private/pattern-weights.json` or the given
path. Missing or invalid weights stop the command before writing. Without
the flag no fit is read. An all-zero fit keeps the ordinary bank.

With nonzero weights each slot gets four candidates from the seeded generator,
starting with the ordinary draw. They share the slot's style and hat motif,
keeping the 16 rhythms distinct. The highest Bradley–Terry utility wins,
with the earliest draw winning ties. Scoring includes the requested groove
at the final slot index. All kits use the same winners. Eight- and sixteen-bar
phrases are scored on their 64-step grid using the same feature scales.

For `--count 1 --bars 4`, nonzero weights select a generated pattern in place
of the fixed milestone break. Pass `--custom` to preflight for that case.
