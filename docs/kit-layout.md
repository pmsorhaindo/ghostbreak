# Kit layout planner: one slot per hit versus slice chains (#106, F3-C)

`ghostbreak.project.kitlayout` plans how a set of kits would occupy Octatrack
slots and reports the slot and Flex RAM budget. It is **plan only**. It writes
no WAV, `.ot`, `markers.work` or bank, and `write_kit_banks` still writes one
slot per hit. `write_kit_banks(layout="chain")` raises `ValueError`, because the
slice marker encoding is unverified on hardware (#110, A17-A19). See
[slice chains](research/slice-chains.md) for why.

| Layout | Slots | Status |
| --- | --- | --- |
| `"one-slot-per-hit"` | One per distinct hit in each kit. | The v0.1 default. What the writers do. |
| `"chain"` | One per chain of up to 64 slices. | Plan only. |

```python
from ghostbreak.project.kitlayout import (
    HitSpec, KitSpec, compare_layouts, format_report, plan_layout,
)

kit = KitSpec(
    name="jungle-a",
    hits=(
        HitSpec("kick/a.wav", frames=22050, roles=("kick",)),
        HitSpec("snare/a.wav", frames=18000, roles=("snare",)),
        HitSpec("hat/a.wav", frames=4000, roles=("hat",)),
    ),
)
comparison = compare_layouts([kit], guard_frames=64)
print(comparison.slots_saved)                 # 2
print(format_report(comparison.chain))
document = comparison.to_json()               # plain JSON types
```

`kit_spec_from_manifest(kit, source_pool, variants=False)` builds a `KitSpec`
from a `Kit` manifest by reading file headers only. It reports post-import
frames (44.1 kHz) and the importer's default bit depth.

## Rules

- A kit's hits are the distinct hits it imports, in slot order (core roles,
  then variant roles by name, as `plan_kit_banks`). A hit used for two roles is
  one hit. Kits never share slots or chains, matching the writer's per-bank
  copies. At most 16 kits.
- **One slot per hit:** hit *n* of kit *k* takes the next slot. Ranges match
  `plan_kit_banks`.
- **Chain:** hits are grouped by `(sample_rate, bits, channels)` because one
  chain WAV has one format. Each group is cut greedily into chains of at most
  `max_slices` (default and limit 64; lower it to reserve slices for padding
  variants). Each chain takes one slot. Slice `start` and `end` (exclusive,
  frames) are the offsets `build_chain` produces for the same frame counts and
  `guard_frames`; chain `wav_bytes` equals `ChainManifest.wav_bytes`.
- **Slots:** 128 Flex and 128 Static per project. `slot_type="flex"` (default)
  counts Flex slots and Flex RAM. `slot_type="static"` counts Static slots,
  which stream and use no RAM. Slice playback from Static is unverified.
- **RAM:** both in-RAM depths (16 and 24-bit) are estimated with
  `estimate_flex_ram` against 64 MB less a 10% margin. The plan fits only if
  both do, as the writer's pre-import check.

A plan that does not fit is returned, not raised, with `fits=False` and an
error issue, so the report can show by how much. Invalid inputs raise
`LayoutError`.

## Recipe-processed hits

A hit can be imported through a sample-processing
[recipe](sample-import.md#recipes-105-f5-c-f5-d-f5-e-f5-f-f5-g) (#105, F5-G).
`HitSpec` has two optional fields for it, `recipe` (the recipe's canonical JSON)
and `source_frames` (its 44.1 kHz frames before the recipe), given together.
`frames` is then what the recipe leaves (`Recipe.output_shape`). The spec
refuses a size the recipe cannot produce: exactly that many frames when the
recipe's length is known (`pitch_resample`, `pad_leading`, `fold_mono`, the
filters and gains), at most that many when a trim makes it depend on the audio.
`fold_mono` never changes frames; it only leaves the RAM estimate a channel
upper bound for a stereo hit.

- The same source under two recipes, or with and without one, is two hits and
  takes two slots (or two slices). Give them different `hit_id` values;
  `kit_spec_from_manifest` uses `<path>#<recipe slug>`.
- Slots and Flex RAM use the processed `frames`, so a pitch-down costs more RAM
  than the plain hit and a pitch-up less. Under `"chain"` the variants pack
  like any other hits.
- `kit_spec_from_manifest` reads each entry's `flags.recipe`. An entry without
  one is planned exactly as before, and trim, fold and short-name flags alone
  change nothing.
- `KitBudget.recipe_hits` and `SlotBudgetReport.recipe_hit_count` count the
  recipe-processed hits. Like the two `HitSpec` fields they are left out of the
  JSON when unset or zero, so a plan without recipes serialises byte for byte as
  it did, and keeps its `plan_id`.

The planner only counts; no writer applies a recipe to a kit yet.

## Issues

| Code | Severity | Meaning |
| --- | --- | --- |
| `chain-split` | warning | A format group has more hits than `max_slices` and uses several chains. |
| `mixed-format` | warning | A kit mixes sample rate, bit depth or channel count, so it needs one chain per format. |
| `non-standard-rate` | warning | A hit is not 44.1 kHz. The importer resamples; plan with post-import frames. |
| `mixed-core-roles` | warning | Kits differ in core roles. `plan_kit_banks` would reject the set. |
| `static-slices-unverified` | warning | Chain layout on Static slots. |
| `recipe-variants` | info | A source is imported under more than one recipe, so each variant takes its own slot. |
| `recipe-size-bound` | info | A recipe-processed hit uses a trim or mono fold, so its planned frames, and the RAM estimate, are an upper bound. |
| `no-perc` | info | A kick, snare and hat kit without perc. Track 4 has no default sample and its trigs are skipped. |
| `chain-unverified` | info | Every chain plan. Nothing can write it yet. |
| `slots-exceeded` | error | More than 128 slots of the chosen type. |
| `ram-exceeded` | error | Estimated Flex RAM is over the usable budget. |

## JSON

`LayoutPlan`, `SlotBudgetReport` and `LayoutComparison` have `to_json()` and
`from_json()`, and the first and last also have `canonical_bytes()` (sorted keys,
compact, ASCII). A plan document carries its inputs and parameters.
`LayoutPlan.from_json` re-plans those inputs and rejects a document whose
outputs differ. `plan_id()` is the SHA-256 of the canonical bytes. The
document has `schema` and `version`, and the `kit.layout` RPC method returns it
unchanged (see [`rpc.md`](rpc.md#kitlayout)). `kit.chain_preview` serves the
same slice offsets for playback, read-only.
