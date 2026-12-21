# Pattern ratings

`ghostbreak.patterns.ratings` stores blind A/B votes between two PatternDocuments
and turns them into Bradley–Terry observations (#104, F1-C). It is the pattern
counterpart of `audition/ratings.py` (kit votes) and `kits/preferences.py` (kit
fit). The feature space is [pattern-features.md](pattern-features.md); the fit
is the shared `ghostbreak.learning.bt`.

Ratings are private: the default log is `data/private/ratings/pattern-ab.jsonl`
(gitignored), next to but never the same file as the kit log `kit-ab.jsonl`.
See #36 before committing or publishing anything derived from them. There is no
CLI, audio rendering or RPC here yet (F1-D, F1-F, F1-H).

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
are no ratings. Writing the weights file is left to the CLI (F1-D).
