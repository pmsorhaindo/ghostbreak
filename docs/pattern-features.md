# Pattern features

`ghostbreak.patterns.features` turns a
PatternDocument v1 (`ghostbreak.model.pattern_doc`, [schema](../schemas/pattern-document.v1.json)) into a fixed-order vector of 30 musical features.
It is the feature space for pattern A/B learning, the counterpart of the kit
features behind `kits/preferences.py` (#104, F1-B). The vector is the `φ` of
the shared Bradley–Terry model in `ghostbreak.learning.bt`.

```python
from ghostbreak.learning import bt
from ghostbreak.patterns.features import (
    PATTERN_FEATURE_SPACE,   # bt.FeatureSpace("pattern", 30 keys)
    pattern_feature_vector,  # PatternDocument -> np.ndarray, shape (30,)
    pattern_scales,          # synthetic-corpus IQR scales, shape (30,)
    standardised_pattern_difference,
)

delta = standardised_pattern_difference(doc_a, doc_b)   # (φA − φB) / scale
obs = bt.Observation(delta, vote="1", outcome=1, item_a_id=doc_a.id, item_b_id=doc_b.id)
bt.fit([obs], PATTERN_FEATURE_SPACE)
```

The extractor is a pure function of the document's trigs. It reads no audio
and no files, uses no randomness, and ignores `meta`, `style`, `bpm_hint`,
`groove` and `provenance`, so ratings cannot learn a style label or leak
private names. The same document always gives the same vector.

## Conventions

- A trig is **active** when its `velocity` is above 0. Inactive trigs are
  ignored everywhere. A document with no active trig is all zeros.
- `L` is `doc.length` and `bars = L / 16`. Positions use the sixteenth grid
  within a 16-step bar: `pos = (step − 1) mod 16`, with `pos mod 4 = 0` the
  quarter-note beats. Rates are divided by `L` or `bars`, so 16-, 32- and
  64-step patterns compare directly.
- Tracks 0–3 are the generator roles kick, snare, hat and percussion. Tracks
  4–7 are *aux*: they count towards overall features but have no role.
- Velocity is divided by 127; micro-timing ticks by 23 (`MAX_MICRO_TICKS`).
- `trig_count`, `sample_lock`, `slice` and `locks` do not change the position
  of a trig. Only `trig_count > 1` (a retrig) has a feature.

## Feature keys

Feature order is `PATTERN_FEATURE_KEYS`. Keys are stable; changing a
definition or the key list bumps `PATTERN_FEATURE_SCHEMA_VERSION`.

### Density

| Key | Definition |
| --- | --- |
| `density.overall` | Active trigs / `L` (all tracks) |
| `density.occupancy` | Distinct occupied steps / `L` |
| `density.kick` | Active kick trigs / `L` |
| `density.snare` | Active snare trigs / `L` |
| `density.hat` | Active hat trigs / `L` |
| `density.perc` | Active percussion trigs / `L` |
| `density.aux` | Active trigs on tracks 4–7 / `L` |
| `density.active_tracks` | Tracks with an active trig / 8 |
| `density.retrig_fraction` | Fraction of active trigs with `trig_count > 1` |

### Syncopation

| Key | Definition |
| --- | --- |
| `sync.lhl_per_bar` | Metrical syncopation per bar of the combined rhythm (union of all tracks). Each sixteenth position has a weight: 0 on the bar start, −1 on the half bar, −2 on other beats, −3 on other even steps and −4 on odd steps. For every onset, find the next position (cyclic in the bar) with a higher weight; if it is a rest, add the weight difference. A Longuet-Higgins and Lee style measure. A grid of steady sixteenths scores 0 |
| `sync.offbeat_fraction` | Fraction of trigs off the quarter-note beats (`pos mod 4 ≠ 0`) |
| `sync.sixteenth_fraction` | Fraction of trigs on odd positions (the "e" and "a" sixteenths) |
| `sync.kick_offbeat` | Fraction of kick trigs off the beats; 0 without kicks |
| `sync.snare_off_backbeat` | Fraction of snare trigs not on positions 4 and 12 (steps 5 and 13 of a bar); 0 without snares |

### Accent and ghost notes

| Key | Definition |
| --- | --- |
| `accent.velocity_mean` | Mean velocity |
| `accent.velocity_std` | Population standard deviation of velocity |
| `accent.velocity_range` | Max − min velocity |
| `accent.downbeat_contrast` | Mean velocity on beats − mean velocity off beats; 0 if either set is empty |
| `accent.strong_fraction` | Fraction of trigs with velocity ≥ 100 |
| `ghost.fraction` | Fraction of trigs with velocity ≤ 60 (any track) |
| `ghost.snare_per_bar` | Snare trigs with velocity ≤ 60, per bar |
| `ghost.snare_fraction` | Ghost snares / snares; 0 without snares |

The ghost threshold of 60 sits above the generator's ghost snares (36–54) and
below its normal percussion (60–84, so velocity-60 percussion is the only
overlap).

### Groove (micro-timing)

| Key | Definition |
| --- | --- |
| `groove.micro_rms` | RMS of normalised `micro_ticks` |
| `groove.micro_mean` | Mean of normalised `micro_ticks`; positive is late (laid back), negative early |
| `groove.micro_nonzero_fraction` | Fraction of trigs with non-zero `micro_ticks` |
| `groove.swing` | Mean normalised `micro_ticks` on even steps − on odd steps; 0 if either set is empty |

### Rhythmic structure

| Key | Definition |
| --- | --- |
| `rhythm.position_entropy` | Shannon entropy of the 16-position onset histogram, divided by `ln 16` (0 is one position, 1 is uniform) |
| `rhythm.bar_repetition` | Mean Jaccard similarity of the (track, position) sets of consecutive bars; 1 for a single bar |
| `rhythm.kick_snare_overlap` | Jaccard overlap of kick steps and snare steps; 0 when neither exists |
| `rhythm.bar_end_fraction` | Fraction of trigs in the last beat of a bar (`pos ≥ 12`), where fills sit |

## Calibration

`learning.bt.fit` takes standardised differences, so each feature needs a
scale. `kits/preferences.py` uses `p75 − p25` of frozen sample-descriptor
percentiles read from `data/private/feature-calibration.json`. Pattern
features need no private data, so the calibration is computed from a fully
synthetic, seeded corpus and cached in process.

### Corpus (`synthetic_corpus()`)

1. For `seed` in 0–7 and groove intensity in 0, 0.5, 1: the 16-pattern bank
   `generate_pattern_bank(seed, 16, groove_seed=seed, groove_intensity=…)`
   (all four styles). That is 384 patterns.
2. One seeded mutation of each, from `random.Random("pattern-corpus:<seed>:<intensity>:<index>")`:
   drop each trig with probability 0.15, shift velocity by −20 to 20 (kept
   in 1–127), retrig with a per-pattern rate of 0, 0.1 or 0.25, move
   percussion to an aux track on odd indexes, and move hats on steps
   `step mod 4 = 3` to another aux track on every third index. This brings
   aux density, retrigs and extra tracks into the corpus, which the generator
   alone never produces. That is another 384, 768 in total.

The corpus has no audio and no paths and is the same on every run.

### Scales (`compute_calibration()`, `pattern_scales()`)

For each feature, over the corpus, with `numpy.percentile` (linear):

- `p25`, `p50`, `p75` and `iqr = p75 − p25` are recorded.
- `scale = iqr` if `iqr > 1e-8`; otherwise the corpus standard deviation if
  that is above `1e-8`; otherwise `1.0` (the difference stays unscaled).

The fallbacks matter for features that are constant across most of the
corpus, such as `density.active_tracks`; a bare IQR floor of `1e-8` would turn
one rating into a difference of millions of units. Every scale is finite and
strictly positive.

`compute_calibration()` returns a JSON-ready mapping
(`space`, `calibration_version`, `feature_schema_version`, `corpus_size`,
`features.<key>.{p25,p50,p75,iqr,scale}`). `pattern_scales(calibration=None)`
returns the `scale` column as a vector in key order, from the default corpus or
from any mapping of that shape. `PATTERN_CALIBRATION_VERSION` goes up when the
corpus or the rule changes; changing the seeded generator also changes the
corpus, so bump it then and treat weights fitted earlier as stale.

## Not in this change

Ratings schema, pattern store, `ghostbreak-audition patterns` and
`ghostbreak-learn --space pattern` come in later parts of #104.
