# Micro-timing bytes (#19, #5)

**Decision — keep the candidate out of the writers by default.** The encoding and step
order are **unverified** on MKII OS 1.40C and Modwerk 0.8.5, so the writers emit
micro-timing bytes only when a caller passes `micro_timing=True`
(`--micro-timing` on `ghostbreak-banks`) alongside a nonzero `groove`. The
default writer output has no micro-timing offsets. For #5,
[bank.py](../../src/ghostbreak/project/bank.py) already places trigs with
`set_sample_trig` and writes velocity via `velocity_to_amp_vol` and
`set_amp_volume_plock`.

## Candidate pairs for one hit, no condition

Read each group as a tick magnitude n and decimal bytes A,B for each sign.
**Bold** pairs appear explicitly in [format notes §10](octatrack_file_format.md#10-micro-timing-encoding-track2210),
which also names ±1/32 (±12 ticks). Other pairs are predictions.
The issue reports eight published points (quoted from issue #19, not re-verified offline).
Their exact selection was unavailable offline, so the table covers all 47.

| n | −n | +n | n | −n | +n | n | −n | +n |
|--:|---:|---:|--:|---:|---:|--:|---:|---:|
| 0 | **0,0** | **0,0** | 8 | 28,0 | 4,0 | 16 | 24,0 | 8,0 |
| 1 | **31,128** | **0,128** | 9 | 27,128 | 4,128 | 17 | 23,128 | 8,128 |
| 2 | 31,0 | 1,0 | 10 | 27,0 | 5,0 | 18 | 23,0 | 9,0 |
| 3 | 30,128 | 1,128 | 11 | 26,128 | 5,128 | 19 | 22,128 | 9,128 |
| 4 | 30,0 | 2,0 | 12 | 26,0 | 6,0 | 20 | 22,0 | 10,0 |
| 5 | 29,128 | 2,128 | 13 | 25,128 | 6,128 | 21 | 21,128 | 10,128 |
| 6 | 29,0 | 3,0 | 14 | 25,0 | 7,0 | 22 | 21,0 | 11,0 |
| 7 | 28,128 | 3,128 | 15 | 24,128 | 7,128 | 23 | **20,128** | **11,128** |

## Candidate rule at 1X

For tick offset t in −23…+23, invert the decoder in format notes §10.

- Byte 1 (A) = `32 × (TRIG COUNT − 1) + (floor(t / 2) mod 32)`.
- Byte 2 (B) = condition in bits 0–6, plus 128 for odd t, including negative odd t.
- Decode `2 × (A & 31) + (B >> 7)` as signed six-bit ticks. Subtract 64
  for values ≥32. Reject results outside −23…+23.

Assume 64 consecutive pairs in the final 128 bytes of each audio track
(format notes §5 and [roundtrip.py](../../src/ghostbreak/project/roundtrip.py)).
For step s (1–64), A is at `track + 2210 + 2 × (s − 1)` and B follows.
[set_micro_offset](../../src/ghostbreak/project/microtiming.py) preserves
the count and condition bits. Call `bank.seal_bank` after all edits (§6).

One 1/384 note is 1/96 of a quarter, so a sixteenth is 24 ticks (manual
§§12.12–12.13 via format notes §10, [README Decisions](../../README.md#decisions)).
One tick lasts `60 / (BPM × 96)` seconds or `625 / BPM` ms.

| BPM | 120 | 140 | 165 | 170 | 174 |
|---|---:|---:|---:|---:|---:|
| ms per tick | 5.2083 | 4.4643 | 3.7879 | 3.6765 | 3.5920 |

`quantise_ticks` divides milliseconds by the unrounded tick duration or
multiplies a whole-note `Fraction` by 384. Round to the nearest tick
(ties to even), then clamp to ±23. Direct byte writes reject out-of-range values.

## Hardware decision (#8, #16)

**Unknown** on 1.40C are the other 39 values beyond the eight reported,
count 2–8 interactions with offsets, condition codes, replication onto unused
pages, sample-locked trigs and multipliers other than 1X. Test each firmware
separately. The [Blank01 baseline](../bank-writer.md) is Modwerk 0.8.5
(`OS_VERSION=R0178  MW 0.8.5`). Record the actual OS and stamp for each run.

1. On a spare CF copy, use A01 at 1X, length 16, one ordinary audio trig on
   track 1 step 5, no sample lock, count 1, no condition. SAVE PROJECT at
   zero. Keep that control and each subsequent save separately and privately
   under `<card-folder>`. Use the [round-trip diff](../roundtrip-diff.md).
2. On that same trig sweep TRIG OFFSET from −23 through +23 inclusive.
   SAVE PROJECT at each setting. Log displayed offset, both `bank01.work`
   bytes at file offsets 2248–2249 (22 + 8 + 2210 + 8), checksum and all
   changes across the 128 bytes. Accept the offset rule for this trig only
   if all 47 pairs match. Otherwise revise the mapping or arithmetic from
   the diffs. Check steps 21, 37 and 53 for copies before assuming no replication.
3. Repeat the sweep for each count 2–8 without a condition, then for counts
   1–8 with FILL. Log any unavailable combinations. Accept count packing if
   only A's high bits change by the predicted amount. Accept FILL packing if
   only B's low seven bits change to a stable code against the same count
   and offset. Revise any failing field and keep untested cases open.

## Sources

- #5 and the supplied #19 brief for scope, range and proposed experiment.
- [Format notes §§5–6, 10](octatrack_file_format.md), including the Elektron
  *Octatrack MKII User Manual* pp. 76–77 as cited there.
- [Project writer](../project-writer.md), [bank writer](../bank-writer.md)
  and [SAVE PROJECT comparison](../roundtrip-diff.md) for repo conventions.
