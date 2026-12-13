# Per-hit Flex samples (#64)

**Opt in with `write_lock_bank` for 2–16 generated patterns. Hardware pending.**
The function warns when it combines a Flex sample lock with amp VOL.
The [default writer](bank-writer.md), CLI and existing-project fill stay unchanged.

| Evidence | What it covers |
| --- | --- |
| [#6 hardware capture](https://github.com/pmsorhaindo/ghostbreak/issues/6#issuecomment-7680485763), as reported | A Flex lock stores slot − 1 at audio track + 98 + 32 × (step − 1) + 31. Byte 30 stayed `FF`. Masks at +9 and +25 did not change. |
| Generated files and preflight | Every sample trig has VOL at index 15 (0–64). Index 31 is `FF` for the Part default or 0–127 for an assigned Flex slot. All other record bytes stay `FF`. Trigless and lock-trig masks stay clear. |
| Unknown on MKII OS 1.40C | Sample lock plus VOL or any other p-lock on one step, Static locks, audible results and persistence after reload. |

## Plan and write

Use the [bank writer's setup](bank-writer.md) with private index rows and a
WAV pool. Keep plans, audio and sets private. The multi-pattern baseline is
Blank01 on Modwerk 0.8.5 (`OS_VERSION=R0178  MW 0.8.5`).

```python
from ghostbreak.generator import generate_bank
from ghostbreak.generator.variants import Variants, plan_variants
from ghostbreak.project.lockbank import write_lock_bank

options = Variants(ghost_snares=True, alternate_hats=True, per_pattern=True)
plan = plan_variants(generate_bank(39), rows, seed=39, variants=options)
written = write_lock_bank(
    "<card-folder>", "LOCKS", "BREAKS", rows, "<pool>", seed=39, variants=options
)
```

- By default, snares at velocity 54 or below use a second snare. Every
  second hat in each pattern uses a second hat. The index supplies class
  labels only, so neither hat is assumed open. A single choice keeps its slot.
- `per_pattern` defaults to false. Enable it for the [seeded kit](slot-assignment.md)
  of each pattern. To hear just those kits, disable both hit variants.
  All working and saved Parts keep A01's defaults, with percussion from
  the first kit that uses it. No Part switching (#6) or slice chains (#23).
- Each `(hit, slot)` in `plan.patterns[0]` selects `plan.sources[slot - 1]` on
  A01. Only differences from `plan.defaults[hit.track]` get a sample lock.
  The preflight LED rows show Part defaults. Use the plan for individual hits.
  With no variants the files match `write_bank`. A count of 1 always uses
  the fixed three-sample milestone break.

For byte edits, `project.samplelocks` requires an existing sample trig.
Use zero-based pattern and track numbers and one-based steps and slots.
`get_sample_lock` returns the slot or `None`. After `set_sample_lock` or
`clear_sample_lock`, call `bank.seal_bank` once after the last edit.

## Slot budget

A shared kit uses 3 slots, or 4 with percussion. A ghost snare and an
alternate hat each add at most one slot. With both variants, the shared
kit uses at most 5 slots, or 6 with percussion.

Sixteen independent kits use at most 16 × 3 = 48 slots without percussion
or 16 × 4 = 64 with percussion. Even at 64 slots, half of the project's
128 Flex slots remain free. Each distinct source path counts once. A 129th
path raises `ValueError` before import. Check Flex RAM separately on the unit.

## Hardware check needed (#8, #16)

Follow the [spare-card checks](full-bank-run-sheet.md) and record the actual
OS separately for Modwerk and stock 1.40C. Use one bank with distinct sounds
and both locks on the same steps. Check the sample and level against the plan
on each locked step and the default on the next unlocked hit. SAVE PROJECT,
reload via CHANGE PROJECT, then try Reload Part. Recheck playback after each
and [diff the saves](roundtrip-diff.md). Optionally capture a Static lock and
a sample lock plus a second parameter in separate controlled saves.
