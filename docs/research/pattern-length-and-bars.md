# Pattern length for 4, 8 and 16 bars (#20, #4)

**Keep sixteenth-note steps at 1X.** [Milestone 1](../project-writer.md)
uses A01 alone. For longer breaks, chain four-bar patterns (option A,
**unverified**). The chain bytes and whether the MKII saves the order
or needs a live cue are **unknown**.

In 4/4, total steps = bars × 16. NORMAL allows at most 64 steps per
pattern (§12.15). The table cites the MKII OS 1.40C manual sections
quoted from issue #20, not re-verified offline. Slots and Parts are our
layout choices. Odd meters are out of scope for v0.1.

| Bars × 16 | Patterns × steps each | Scale / multiplier | Bank A, first break in play order | Intended Part |
| --- | --- | --- | --- | --- |
| 4 × 16 = 64 (§12.15) | 1 × 64 (§12.15) | NORMAL 1X (§12.15) | A01, no chain (§12.2.3) | Part 1, encoding **unknown** |
| 8 × 16 = 128 (§12.15) | 2 × 64 (§12.15) | NORMAL 1X (§12.15) | Chain A01 → A02 (§12.2.3) | Part 1 throughout, encoding **unknown** |
| 16 × 16 = 256 (§12.15) | 4 × 64 (§12.15) | NORMAL 1X (§12.15) | Chain A01 → A02 → A03 → A04 (§12.2.3) | Part 1 throughout, encoding **unknown** |

A chain stays in one bank and cannot repeat a slot (§12.2.3). Allocate
disjoint groups in the 16 slots of bank A. That gives 16 singles (A01
through A16), eight pairs (A01–A02 through A15–A16) or **at most four
16-bar breaks** (A01–A04, A05–A08, A09–A12, A13–A16). Aim to switch
after step 64. Check the pattern settings (§12.11.1) separately from the
play order. The exact transition setting and its bytes are **unknown**.

## What the writer does today

At 165 BPM, expect A01 to return to step 1 after step 64 (16 beats).
The [milestone break](../project-writer.md) uses Flex tracks 1–3 on slots
001–003 without sample locks or micro-timing. The [writer](../../src/ghostbreak/project/card.py)
leaves arrangements blank and writes no chain sequence. The [bank of
breaks](../bank-writer.md) contains independent four-bar patterns.

In [bank.py](../../src/ghostbreak/project/bank.py), `set_four_bar_scale`
calls `set_pattern_scale`. It writes length 64 (`0x40`) and scale `0x02`
to both pattern-relative pairs, per-track master (`0x8EE1/0x8EE2`) and
NORMAL (`0x8EE3/0x8EE4`). Each audio track (+89/+90) and MIDI track
(+49/+50) gets the same pair. Range multiplier `0x8EE0` and mode `0x8EE5`
stay zero. Reading these bytes as NORMAL 64 at 1X is **unverified** on
stock 1.40C.

[Project text](../../src/ghostbreak/project/project_text.py) sets `PART=0`
and `PATTERN_CHANGE_CHAIN_BEHAVIOR=0`. The [bank writer](../bank-writer.md)
leaves pattern offset `0x8EE7` at zero and uses the same Flex defaults in
all four working Parts and their saved copies. The Part selector offset
and encoding remain **unknown** for 1.40C.

## Alternatives

- **B/C. Slow one 64-step pattern** (§12.15,
  quoted from issue #20, not re-verified offline).
  At 1/2X, 8 steps per bar give 8 bars of eighths.
  At 1/4X, 4 steps per bar give 16 bars of quarters. Both lose direct
  sixteenth-note placement. Micro-timing tick scaling is **unknown**.
- **D. Arrangement rows.** Test two or four rows in the order above if a
  saved sequence is essential. Each row references one pattern by a
  zero-based byte (docs.rs `ArrangementFile` relationships,
  quoted from issue #20, not re-verified offline). Row offsets and
  playback controls are **unknown**.

## MKII captures to paste into #16

```markdown
### Pattern length and chains (#20, #4)

Use a spare test card and private copies under `<card-folder>`. Start with
distinct A01–A04 at 64 steps, NORMAL 1X. Run separately on Modwerk 0.8.5
(Blank01, `OS_VERSION=R0178  MW 0.8.5`) and stock MKII OS 1.40C. Record
the actual firmware, displayed values and playback order for each run.

Use SAVE PROJECT before and after each single change. Keep separate copies
and diff `.work` and `.strd` with `ghostbreak.project.roundtrip`. Use a
second unchanged save as a control. Log file, offset, old/new bytes and
checksums. Keep files and raw reports private.

- [ ] Chain setting. In Pattern Settings, change only A01's chain behaviour
  if available. Diff bank01 and project. Check the transition step with
  the same A01 → A02 cue in separate playback tests before and after.
- [ ] Chain order. From A01 alone, cue A01 → A02 and diff the whole project.
  Repeat changing only the destination to A03. Which bytes track the cue?
- [ ] Persistence. Save with A01 → A02 cued, reload without re-cueing,
  save again and diff. Play from A01 and note the next pattern. Repeat
  with a power cycle. Record whether a live cue is needed.
- [ ] Arrangement fallback. Add one A01 row to empty arrangement 01 and
  diff arr01. In a separate save change only that row's pattern to A02
  and diff again. Repeat on row 2 to measure row spacing.
- [ ] Scale. Switch only A01 from NORMAL to per-track and diff bank01.
  From that baseline, run four independent diffs, restoring between trials.
  Vary T1 length, T1 SCALE TRACK, MASTER LENGTH (try INF) and MASTER SCALE
  one at a time. Compare the pattern tail and audio/MIDI track fields.
```

## Follow-up

Extend the [generator](../break-generator.md) to plan one 128- or 256-step
phrase, then split it every 64 steps and renumber hits from 1 in each
pattern. Have the [bank writer](../bank-writer.md) reserve consecutive
slots, reject overflow and keep one kit across each phrase. Until #16
shows how to store the order, supply a cue list. Only write chain or
arrangement bytes after a save, reload and playback check.

## Sources

- Issue #20 quotes the Elektron *Octatrack MKII User Manual* OS 1.40C
  §§12.2.3 Pattern chaining, 12.11.1 Pattern settings and 12.15 Scale setup,
  and cites docs.rs `PatternChainBehavior` and `ArrangementFile` (offline,
  **unverified**). Field names alone cannot establish chain persistence.
- [Project writer](../project-writer.md), [bank writer](../bank-writer.md)
  and [format notes §§5, 9](octatrack_file_format.md).
- [MKII run sheet](../mkii-run-sheet.md) and [SAVE PROJECT diff](../roundtrip-diff.md).
