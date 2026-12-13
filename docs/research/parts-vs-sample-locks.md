# A different break per pattern (#6)

**v0.1 keeps one kit and varies the rhythm.** The [generator](../break-generator.md)
already gives 16 distinct patterns. For **v0.2**, enable four grouped kits
only after Part switching and Reload Part pass on hardware. Defer sample
locks until a pattern or an individual hit needs its own sound.

| Choice | Flex slots out of 128 | Flex RAM budget | What else can change | Hardware check |
| --- | --- | --- | --- | --- |
| A. [Shared kit today](../bank-writer.md) | 3–4 | One kit | All four Parts start alike. Editing a Part affects patterns using it. | Play all patterns and reload the kit. |
| B. [Grouped Parts](../bank-writer.md#four-kits-in-the-plan-only) | ≤16 (4 × 4) | All distinct sounds across kits | A default edit reaches the whole group. | Part links, group boundaries and Reload Part |
| C. [Sample lock per hit](../slot-assignment.md) | ≤64 (16 × 4) for one kit per pattern | All distinct choices, even for rare hits | A missed lock falls back to the Part. Replacing a slot affects every reference. | Flex and Static separately, then trig masks |
| D. STRT/slice locks (#23, deferred) | 3–4 if using one Flex chain per class | Entire chains including padding | Reordering slices risks changing every pattern using the chain. | Slice selection and playback boundaries under #23 |

These are planning estimates for kick, snare, hat and optional percussion.
Playback on 1.40C is **unverified**. [Slots](../slot-assignment.md) are
project-wide. Reuse a path's slot and never repoint a slot used by another
bank. To compare audio sizes, sum `frames × channels × bit_depth / 8` from
the [imported copies](../sample-import.md#what-the-writer-receives) once per
distinct slot. Actual Flex RAM use on 1.40C is **unknown**. Check free RAM
before and after loading.

For B, use `plan_grouped_kits` for patterns **1–4, 5–8, 9–12, 13–16**
in Part order. Use the first pattern with percussion per group, otherwise
the first pattern. Match each working Part to its saved copy in the new
bank. The four saved records are reload copies, giving four independent
kits at most ([format notes](octatrack_file_format.md) §§2, 5). For C,
keep the Part defaults stable and explicitly lock each hit that needs a
different slot. Extra variations within a track can exceed the 64-slot
estimate. Count distinct paths again before import.

## What to lock for amp decay

For “amp decay” (quoted from issue #6, not re-verified offline), use
**REL (release)** on the MKII manual's AMP page. The manual wording is
**unverified** offline. The [writer notes](../project-writer.md#fact-backed)
list ATK/HOLD/REL/VOL/BAL/XVOL at record bytes 12–17 respectively, with
no separate DEC control. REL is therefore index **14**. Its mapping to
time is **unknown** on 1.40C.

`ghostbreak.project.plocks` requires a sample trig. It reads, writes or
clears indices 0–29 at audio track + 98 + 32 × (step − 1) + index.
`set_amp_release_plock` takes a raw 0–127 value. Clearing restores
`0xFF`. Leave +30/+31 and all masks untouched, then call `seal_bank`
once ([format notes](octatrack_file_format.md) §§5–6, 11–13). The sources
in §12 disagree about the sample-lock fields. Do not use the tentative
write rule there until both machine types have been captured.

## Michael's spare CF captures (#8, #16)

Follow the [run sheet](../mkii-run-sheet.md) separately for Blank01
Modwerk 0.8.5 (`OS_VERSION=R0178  MW 0.8.5`) and MKII OS 1.40C.
Record the displayed OS. For each setup, SAVE PROJECT twice unchanged
to identify save noise. Make **one edit per save**. Keep separate private
copies under `<card-folder>`. [Diff](../roundtrip-diff.md) successive
`bank01.work` files and matching `.strd` snapshots, checking project and
marker changes too. Record offsets, before/after bytes, checksums and
what actually played. Treat diff labels as hypotheses.

| **Unknown for 1.40C** | Controlled change and evidence |
| --- | --- |
| Part assignment | Prepare distinct saved kits and A04/A05 on Part 1. Change only A05 to Part 2, then 3, 4 and back to 1 in separate saves. Compare both pattern tails and Part copies. Only zero is documented at pattern +`0x8EE7`. Alternate A04/A05 and check Reload Part. |
| Flex sample lock | Preload distinct Flex 001–003. On A01 T1 step 1 with default 001 and an existing sample trig, lock 002, change to 003, then clear. Diff the entire 32-byte record, especially +30/+31, and masks. Check the next unlocked hit still plays 001. |
| Static sample lock | Take a fresh baseline with Static T1 and Static 001–003. Repeat the same three edits and playback checks. Derive the field and slot numbering independently. |
| Track +25 | Save a plain sample trig, add one VOL lock, then compare lock trig and trigless trig at that same step with VOL fixed. Save each state separately. Diff all eight bytes of each mask at +9, +17 and +25 and the record. |
| AMP REL | Use one isolated trig on a long steady sound with fixed short HOLD and fixed ATK. From unlocked, sweep REL through 0, 32, 64, 96 and maximum, then clear. Diff record +14 against each displayed value and measure the audible tail at each save. |

## Sources

- [Bank writer](../bank-writer.md), [slot assignment](../slot-assignment.md) and [project writer](../project-writer.md) for kit plans, defaults and AMP order.
- [Format notes](octatrack_file_format.md) §§1–2, 5–7, 11–13, including the MKII manual pp. 27–28 and §§12.4.3–12.4.4 as cited there.
- Issue #6 and its implementation brief for the proposed checks. The [run sheet](../mkii-run-sheet.md) and [round-trip guide](../roundtrip-diff.md) describe capture and comparison.
