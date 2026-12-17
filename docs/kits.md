# Kit manifests and folklore presets

Kits need a stable, hashable description before anything can choose, render,
write or rate them. This document covers the data layer from #78. Choosing
kits is #79; writing banks is #82.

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
