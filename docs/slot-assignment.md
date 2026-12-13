# One-shots and Flex slots

`import_break_samples` takes [generated breaks](break-generator.md), rows from
the [private index](sample-index.md) and the folder that was indexed. It
writes only 44.1 kHz copies to a separate `AUDIO` pool. Keep the index,
returned plan and audio private. No project or bank files are written.

```python
import json
from pathlib import Path

from ghostbreak.generator import generate_bank
from ghostbreak.samples.index import DEFAULT_INDEX
from ghostbreak.samples.selection import import_break_samples

rows = json.loads(DEFAULT_INDEX.read_text(encoding="utf-8"))
bank = generate_bank(seed=38)
plan = import_break_samples(
    bank, rows, Path("<pool>"), Path("<card-folder>/<set>/AUDIO"), seed=38
)
kick = plan.breaks[0].tracks[0]
assert kick.imported == plan.slots[kick.slot - 1]
```

## Choosing a kit

`select_samples(bank, rows, seed=38)` needs no filesystem access. It returns
source paths relative to the indexed folder, in break and track order.
Tracks 0, 1 and 2 require `kick`, `snare` and `hat` respectively. A missing
class raises `ValueError` naming it before import. Track 3 needs both
percussion hits and a `perc` row. Otherwise omit that track and skip its
trigs in #39. An `other` row may be unclassified, so it stays out of the kit.

For each class, sort distinct paths and shuffle with a local seeded
generator. The zero-based break index counts through combinations with
kick changing fastest. Each slower class rotates by the sum of the earlier
digits, so hats can change even on the first kick change. For example, two
choices in each class give 16 different four-track kits before wrapping.
A single choice in each class gives one kit across the bank. The generator
still varies the rhythms. Reordering the rows leaves the choices unchanged.

## Slot budget and writer handoff

The MKII manual (§8, see the [format notes](research/octatrack_file_format.md#1-set--project-folder-layout))
gives each **project** 128 Flex and 128 Static slots. This bank uses only
Flex 001–128. At most 4 one-shots × 16 patterns = 64 distinct slots, leaving
at least 64 free in a new project. This counts slots only, not Flex RAM.
`assign_slots` allocates in first-use order. The same indexed path reuses
one slot across patterns. Different paths remain separate even with the
same basename or digest. A 129th distinct path raises `ValueError` before
import. There is no truncation or spill into Static or recorder buffers.

Use a new set's `AUDIO` folder outside the source pool. The [importer](sample-import.md)
handles naming collisions, conversion and source manifest verification in
one batch, with dither seed 0. The frozen `SamplePlan` gives #39 two views.

- `plan.breaks` holds each `break_index` and its `tracks`. Each entry has a
  zero-based `track`, one-based `slot`, relative `source`, actual
  `imported_name` and the corresponding `ImportedSample` as `imported`.
- Iterate `enumerate(plan.slots, start=1)` once for project entries and
  markers. Use each copy's `project_path` for `PATH=` and its converted
  `frames` for `trim_end`. A blank playback range caused clicks in the
  [milestone-1 hardware check](project-writer.md#fact-backed).

## How patterns pick samples (#6)

The current `assign_flex` sets the same track default throughout the bank.
The plan deliberately contains no Part numbers or sample-lock bytes.
The targets are Modwerk 0.8.5 (Blank01, `OS_VERSION` = `R0178  MW 0.8.5`)
and MKII OS 1.40C. Playback of these mappings still needs hardware checks.

**A. Part defaults (recommended for #39 while locks are unverified).**
Link each pattern to a Part and use that Part's track defaults. The proposed
eight Parts with two patterns per Part would require eight independently
selectable Parts. The [bank layout](research/octatrack_file_format.md#5-pattern--part-sizes-and-offsets)
and `bank.new_bank` show eight records containing **four working Parts and
their four saved copies**. Plan for four patterns per Part in a full bank.
For example, group patterns 1–4, 5–8, 9–12 and 13–16. Select once per group
using a representative with percussion if any pattern in the group uses it.
Keep all 16 rhythms and assign each group's defaults to both copies.
This uses the existing Flex default mechanism and keeps one project, at
the cost of sharing kits. Confirm Part switching and reload on hardware.

**B. Sample locks per trig.** For independent kits, look up each hit's
track in its break and lock that trig to the planned slot. The
[sample-lock encoding](research/octatrack_file_format.md#12-sample-lock-bytes-30-vs-31)
is **unknown for 1.40C**. Before enabling this, #8 needs controlled saves
with and without a sample lock on Flex and Static, a bank diff and playback
verification on the target firmware.

**C. A separate project per break set.** Each project can use its own
defaults. This requires project changes to hear all the kits and loses
the single-bank workflow. With 64 slots sufficient, #23 can defer chains
and slice selection unless hardware testing gives a reason to use them.
