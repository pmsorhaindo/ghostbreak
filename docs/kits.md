# Kit manifests, folklore presets and kit search

Kits need a stable, hashable description before anything can choose, render,
write or rate them. This document covers the data layer from #78 and the
seeded search from #79. Writing banks is #82.

Samples, indexes, caches and kit JSON stay private under `data/private/`.
They are never committed. Public docs and tests use synthetic paths only.

## Manifest

`ghostbreak.kits.manifest` defines a frozen `Kit`:

| Field | Meaning |
| --- | --- |
| `style`, `seed` | Generator style name and the seed that produced the kit |
| `core` | Role → `KitEntry` for Part defaults: `kick`, `snare`, `hat`, optional `perc` |
| `variants` | Optional role → `KitEntry` for #64 locks (`ghost_snare`, `open_hat`, `alt_hat`, `second_perc`, …) |
| `config_hash`, `index_hash` | Hashes of the scoring config and sample index |
| `cache_version`, `calibration_version` | Versions from the [#77](sample-features.md) descriptor cache |

Each `KitEntry` holds `sha256`, a pool-relative `relative_path`, and optional
`flags` for trim, fold and short name (see the [importer options](sample-import.md)).

`flags.recipe` (#105, F5-G) is an optional sample-processing
[recipe](sample-import.md#recipes-105-f5-c-f5-d-f5-e-f5-f-f5-g), stored in the
manifest as its recipe document (`{"schema": "ghostbreak.recipe", "version": 1,
"ops": [...]}`). It stands in for `trim` and `fold`, as
`import_samples(recipe=)` does for the flags, so setting both is an error. It is
left out when unset, and an empty recipe is stored as unset, so a kit without
recipes keeps its manifest bytes and `kit_id`. `KitFlags.effective_recipe()` is
the recipe an entry imports with. Recording a recipe does not change what
`write_kit_banks` writes; the layout planner reads it to size the slot
([kit layout](kit-layout.md#recipe-processed-hits)).

Canonical JSON uses sorted keys and compact separators. The kit id is
`sha256` of those bytes:

```python
from ghostbreak.kits import Kit, KitEntry, kit_id, save_kit, load_kit

kit = Kit(
    style="jungle",
    seed=39,
    core={
        "kick": KitEntry("a" * 64, "kick/a.wav"),
        "snare": KitEntry("b" * 64, "snare/a.wav"),
        "hat": KitEntry("c" * 64, "hat/a.wav"),
    },
    variants={},
    config_hash="cfg",
    index_hash="idx",
    cache_version=1,
    calibration_version=1,
)
assert kit_id(kit) == kit_id(Kit.from_json(kit.to_json()))
save_kit(kit, "demo")   # data/private/kits/demo.json
loaded = load_kit("demo")
```

`load_kit` / `save_kit` only touch `data/private/kits/`. Absolute paths,
`..` segments, symlinks and escapes outside that directory raise
`ValueError`. Unknown roles are rejected the same way.

## Folklore style presets

`ghostbreak.kits.presets` loads per-style JSON shipped in the package for
`DnB`, `jungle`, `house` and `groovier techno`. The files hold **no sample
data**. Each preset has:

- **targets** — within-role percentile ranges (`lo` / `hi` in `[0, 100]`) per
  descriptor. Every target carries `"source": "folklore"`.
- **weights** — style fit, cohesion, pack bonus and masking terms for #79.
- **`k`** — decay-gate factor (`decay_−20dB ≤ k × min_same_track_gap`).
- **`ghost_snare_policy`** — default `same_snare_low_vol` (no extra Flex slot).

These ranges are producer convention from the
[kit-pipeline research](research/kit-pipeline.md), not measurements. They
exist so #79 can score kits before ratings exist. Michael's blind votes
(#80 / #84) should replace the folklore tags over time.

```python
from ghostbreak.kits import load_preset, load_presets

preset = load_preset("jungle")
assert preset.ghost_snare_policy == "same_snare_low_vol"
assert all(
    spec["source"] == "folklore"
    for fields in preset.targets.values()
    for spec in fields.values()
)
assert set(load_presets()) == {"DnB", "jungle", "house", "groovier techno"}
```

## Adapter to #64

`kit_to_variant_inputs(kit)` returns Part defaults and index-shaped rows in
the form `plan_variants` and `write_lock_bank` already consume. It does not
change those functions or `select_samples`.

## Kit search (#79)

`ghostbreak.kits.solve.build_kits(breaks, features, preset, n, seed)` runs a
seeded conditional beam search over the [#77](sample-features.md) descriptor
cache. It does not change `select_samples` or `plan_variants` defaults; the
path is opt-in.

```python
from ghostbreak.kits import build_kits, load_preset

result = build_kits(breaks, feature_rows, load_preset("jungle"), n=4, seed=39)
kit = result.kits[0].kit
scores = result.kits[0].scores
forced = result.forced_reuse  # kick/snare sha256s reused only when the pool forces it
```

### Gates

1. Keep only rows with `one_shot=true`.
2. Per-pattern decay gate: `decay_−20dB ≤ k × min_same_track_gap(pattern, role)`.
   The gap comes from the actual breaks. Step length is `15/BPM` seconds at
   1X. 1/2X and 1/4X apply once #66 pattern scales exist; until then, 1X only.

An empty surviving **core** role (`kick`, `snare`, `hat`, `perc`) raises
`ValueError` naming the role and the gate counts. Missing variant candidates
leave a core-only kit with no error. Default ghost-snare policy
`same_snare_low_vol` needs no extra Flex slot.

### Order and search

1. kick  
2. snare | kick  
3. hat | kick, snare  
4. perc | kick, snare, hat  
5. variant roles last  

Beam width is 8. Candidates are sorted by `(score desc, sha256 asc)`. Near
ties are sampled with an isolated `random.Random(seed)`, so the same seed
and inputs reproduce, and shuffling feature rows does not change the kits.

### Score terms

```
total = λ_style · style_fit
      + λ_c · cohesion
      + λ_p · pack_bonus
      − λ_m · masking
```

Weights come from the folklore preset. Each `BuiltKit` exposes the component
scores so listening notes (#80) can explain a choice.

| Term | Meaning |
| --- | --- |
| **style_fit** | How well each role's within-role percentiles sit inside the preset's target ranges. Percentiles use the **frozen** [#77](sample-features.md) calibration (`p25`/`p50`/`p75`), not live pool ranks. |
| **cohesion** | Negative spread of the shared production signature (bandwidth ceiling, noise floor, tail, early crest, stereo width via side/mid) plus the spread of within-role spectral-centroid percentiles. Matched families stay high; mixed lo-fi/clean kits fall. |
| **pack_bonus** | Share of kit roles whose parent folder matches the modal pack folder, times that folder's completeness (`distinct_core_roles_in_folder / 4`). Same-pack priors are FOLKLORE but cheap. |
| **masking** | Penalties for kick/perc sub+body band-share overlap, snare energy below 90 Hz (`band_sub`), and snare/clap mid-band overlap when perc's sub-role is `clap` (otherwise general snare/perc mid overlap). |

### Diversity

After the beam, MMR (α 0.35) over kit signature vectors picks `n` kits.
Kick and snare hashes are not reused across those kits unless the pool
forces it; forced reuse is reported on `BuildKitsResult.forced_reuse`.

### Folklore status

Preset targets and the starting weights are **folklore** (producer
convention from the [kit-pipeline research](research/kit-pipeline.md)), not
measurements. Tag `"source": "folklore"` stays until Michael's blind votes
(#80) and private Bradley–Terry weights (#84) replace them.

## Learned preference weights (#84)

Blind A/B votes from [#80](audition.md) store a feature-difference vector
`φA − φB` (frozen [#77](sample-features.md) calibration fields × core roles).
`ghostbreak.kits.preferences.fit` fits a regularised Bradley–Terry model

```text
P(A ≻ B) = σ(wᵀ (φ(A) − φ(B)))
```

with L-BFGS-B and L2 shrinkage toward a prior `w0`. Shrinkage strength `λ` is
chosen by cross-validation. Ties count as half a win each; reject-both (`x`)
votes are excluded from the fit and counted; repeat pairs report rater
consistency.

```bash
ghostbreak-learn   # reads data/private/ratings/kit-ab.jsonl
                   # writes data/private/kit-weights.json
```

`build_kits` loads `data/private/kit-weights.json` when present and adds the
linear preference term to the folklore score; with no file, scoring is
unchanged.

The model, fit and weights document live in the shared
`ghostbreak.learning.bt` core (#104); `kits/preferences.py` is the kit
adapter. Weights files carry a `"space"` field (`"kit"` here); files written
before it existed load as `"kit"`.

### Privacy and #36

Weights are numeric coefficients plus fit metadata only — no paths and no
audio. They live strictly under `data/private/` (gitignored) and are never
committed or published. Splice terms forbid using Sounds as training material
for generative / AI models; whether that clause reaches a handful of private
scoring weights is still open under [#36](https://github.com/pmsorhaindo/ghostbreak/issues/36).
Until Michael decides, keep weights private.
