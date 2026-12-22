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

## Genres and subgenres (#147)

`ghostbreak.kits.subgenres` groups the four base presets under parent genres
and adds 21 subgenres. A parent uses its base preset unchanged; a subgenre
reuses the parent's generator style with its own folklore targets, weights,
decay factor and tempo (`kits/folklore/subgenres/<genre>-<subgenre>.json`).

| Genre | Generator style | Subgenres |
| --- | --- | --- |
| `dnb` | `DnB` | `liquid`, `neurofunk`, `roller`, `jump_up`, `minimal_deep`, `halftime` |
| `jungle` | `jungle` | `oldschool_ragga`, `amen_choppage`, `atmospheric`, `darkside` |
| `techno` | `groovier techno` | `groovier_funky`, `hypnotic_dub`, `raw_industrial`, `minimal`, `peak_time` |
| `house` | `house` | `deep`, `tech`, `classic_90s`, `garage_ukg`, `minimal_micro`, `afro_organic` |

`resolve_target("dnb", "Jump-up")` ignores case, spaces, slashes and hyphens.
Like the base presets, the ranges are **folklore**, not measurements.

## App-data (#147)

Sample sources, stored kits and kit ratings live in one folder outside the
repository: `--app-data`, else `$GHOSTBREAK_APP_DATA`, else the per-user data
folder (`~/Library/Application Support/ghostbreak` on macOS). It holds private
paths and descriptors and is never committed.

```
sample-sources.json         configured sample roots
sample-features.json        descriptor cache
feature-calibration.json    library percentiles, rewritten by every scan
kits/<kit-id>/kit.json      one stored kit
kits/<kit-id>/samples/      its own copies of the one-shots
kit-learning/               ratings.jsonl and weights-<genre>.json
```

Everything written here is owner-only (folders `0700`, files `0600`). `kits/`
and `kit-learning/` are opened without following symlinks, and writes and
deletes are relative to the open folder, so a link in their place is an error
and cannot redirect them. A ratings log with a second hard link is refused too.
This needs macOS or Linux.

### Sample sources

`ghostbreak.samples.sources` scans configured roots **read-only**.
`discover_sources()` suggests common library folders that exist (Splice,
Loopcloud, Loopmasters, Native Instruments and the `* Library` folders in the
macOS shared user folder), but nothing is scanned until it is configured.

A root may be a symlink, but not one that leads to `/` or into app-data. That
is checked when it is configured and again before each scan and generation,
because an offline root can come back as something else. Links below a root are
never followed: files are measured and copied through folders opened one by one
from the root, so a file or folder swapped for a link after the scan is refused.

A file is kept when it is a WAV or AIFF whose name or nearest telling folder
does not say loop or stem, whose name or folder gives a drum class, and which
passes the [one-shot gate](sample-features.md) (duration, single onset, valid
envelope). Unlike the [pool index](sample-index.md), the filename is trusted
before folders, because library folders are often pack titles. Unclassified
files are counted and skipped.

One scan measures at most 500 new files by default (about 10 ms each), spread
over roots and drum classes. Call it again until `remaining` is 0. Unchanged
files are reused. An offline root keeps its cached rows, but kits are only
generated from roots that are online.

### Stored kits

`ghostbreak.kits.store.generate_kits` picks kits with `build_kits` and copies
the chosen files byte for byte. Nothing is converted, trimmed or padded:
`pad_leading` stays off ([padding policy](padding-policy.md)), and the normal
importer converts once when a kit goes into a project. `kit.json` embeds the
kit manifest with paths inside the kit folder, so a stored kit loads, evaluates
and plays with its library offline. The folder name is that manifest's
`kit_id`; the same request on the same library returns the existing kit.
If a copy in that kit is missing, changed or a symlink, the samples are copied
again from the library, `kit.json` is kept, and the kit is listed in `repaired`.
If the repair fails, the old samples are put back; if even that fails, they are
kept in a `kits/.new-*/replaced` folder.

`StoredKit.damaged_roles()` names the roles without an intact copy of their
own. `list_kits` checks each `kit.json` in full and reports a damaged one as
unreadable, without hiding the others.

Before the beam search, each role is cut to a shortlist of up to 32 candidates
ranked by fit plus seeded noise. That bounds the cost on large libraries and
makes seeds differ. When every candidate for a role fails the decay gate, the
gate is widened for that role (2×, then 4×) and reported in `relaxed_gates`.

`list_kits`, `get_kit` and `rename_kit` need only the kit folder. `delete_kit`
removes that folder and nothing else.

## Genre fit (#148)

`ghostbreak.kits.evaluate.evaluate_kit(rows, target, calibration)` scores a kit
against any genre or subgenre:

```
score = 70% role fit + 15% cohesion + 15% freedom from masking
```

The shares are fixed, so one kit's scores against different targets differ only
by role fit and can be compared. Role fit compares each descriptor's library
percentile with the target range; variant roles count half. The result also has
`spectral_balance` and `envelope_punch`, a per-role and per-descriptor
breakdown, and strengths and warnings such as *"snare: decay is longer than
Neurofunk wants (library percentile 95, target 5–35)"*.

Percentiles are relative to the user's own library. A score says how well a kit
fits **given what is available**, not how it would compare with a record, and it
can move when the library changes.

Calibration anchors can tie, for example when a role has one sample. Tied
anchors count as one at the percentile nearest 50, so the library median is
always the 50th percentile. When all three tie there is nothing to measure
against and every value is a neutral 50. Generation uses the same rule.

## Learning from kit ratings (#148)

`rate_kit` stores stars (1–5), thumbs or an A/B outcome with the kits'
descriptors, so ratings outlive deleted kits. `learn_genre` turns them into
Bradley–Terry observations in the [#84](#learned-preference-weights-84) feature
space:

- an A/B outcome is one observation;
- a rated kit beats (over 3 stars) or loses to (under 3) a library-median kit;
- kits rated differently for the same subgenre are compared with each other.

Each genre gets one fit, shrunk toward zero, and each rated subgenre one shrunk
toward its genre, so unrated siblings still benefit. Later kits add the
preference to their folklore score. Its spread is capped at about that of
style fit: ratings tilt the choice but do not override the genre. Only the four
core roles are learned from; variants are not.

Kits record the learning revision they were made with, and `score_progress`
reports mean fit and stars per revision. A kit deleted and generated again at a
later revision counts under both. A rating also records the genre its
kit was generated for: a House kit rated for DnB teaches DnB, but counts in
House's progress, without those stars. Malformed ratings are skipped and
counted in `corrupt_count`. A rating's `pattern_id` may not be a path or an
audio filename. These files are separate from
`data/private/kit-weights.json`, which app-data generation does not read. The
[#36](#privacy-and-36) rule applies: keep them private.
