# Per-step feature map of a break (#14)

**Proposal.** Keep one cell per `(step_index, track)` in four bars of 4/4.
This preserves simultaneous hits and rests. Score audible onsets in milliseconds.
Plan edits with trig ticks and extra padding separately. Definitions are
provisional until #22, #24 and #25 report measured accuracy.

## Fields

Let `i = step_index`. A rest has position, track and `hit_present=false`.
All other cell fields are null. On a hit, null means unavailable or undecided.

| Field | Type | Unit or range | Null on hit | Source issue | Octatrack target |
| --- | --- | --- | --- | --- | --- |
| `step_index` | int | sixteenth, 0–63 | never | #14 | step `i + 1` |
| `bar`, `beat`, `position_in_beat` | ints | bar 1–4, beat 1–4, sixteenth 0–3 | never | #14 | derived from step |
| `track` | int | 0–3 | never | #14, #37 | audio track 1–4 |
| `hit_present` | bool | true or false | never | #10, #22 | sample trig, mask at track +9 |
| `class`, `class_source` | enums | instrument, label origin | never, use other/unclassified | #14, #34 | track and kit selection |
| `onset_offset_ms` | float | audible onset minus grid, ms | onset unknown | #10, #22 | timing goal |
| `onset_offset_ticks` | int | −23…+23 ticks, positive late | no trig plan | #13, #21, #19 | TRIG OFFSET at track +2210 + 2i, **unverified** |
| `leading_silence_ms` | float | copy start to onset, ms | no isolated onset | #10, #22 | compensate at trig |
| `padding_ms` | float | extra silence ≥0, ms | no copy plan | #13, #21 | padded Flex copy |
| `velocity_proxy_db` | float | hit peak in first 20 ms from onset, dBFS | unmeasured, silent or inseparable | #14, #26 | guide VOL |
| `velocity` | int | musical velocity 1–127 | no generated or edited value | #14, #37 | amp VOL byte 15 |
| `f0_hz`, `voiced_prob` | floats | fundamental in Hz, probability 0–1 | both null if unvoiced or unresolved | #11, #25 | compare sample choices |
| `decay_t20_ms` | float | peak to first 20 dB envelope drop, ms | no reliable crossing | #12, #24 | guide amp HOLD/REL bytes 13/14 |
| `attack_log_s` | float | log10(onset-to-peak time in seconds) | missing or nonpositive duration | #12, #24 | guide amp ATK byte 12 |
| `sample_ref` | int | opaque local ID | no selected one-shot | #14, #38, #6 | Flex slot 1–128 via plan, sample-lock byte **unknown** |

| Per break | Type | Unit | Null rule | Source issue | Octatrack target |
| --- | --- | --- | --- | --- | --- |
| `tempo_bpm` | float | quarter notes/min | required for timed grid | #14, #26 | project tempo |
| `swing_ratio` | float | first/second sixteenth duration | no valid pairs | #26 | offset guide |
| `swing_density` | float | fraction of odd indices occupied | incomplete grid | #26 | trig placement guide |
| `syncopation` | float | score **unknown** | always, pending metric | #26 | none yet |

Derive position as `(1 + i // 16, 1 + (i // 4) % 4, i % 4)`.
Use [generator](../break-generator.md) tracks 0–3 for kick, snare, hat and
optional perc. Set `class_source` to `generator` or `analysis` for inferred
roles. Prefer [index](../sample-index.md) labels when available (override,
folder, filename, then unclassified). The [survey](sample-library-survey.md)
found only 40.1% exact acoustic agreement on 142 name-labelled files.

## From measurements to edits

Use project or analysis tempo for `tempo_bpm`. One tick is `60000 / (96 × tempo_bpm)` ms
and a step is 24 ticks (MKII manual §§12.12–12.13 via [format notes §10](octatrack_file_format.md)).
For a planned hit, predict audible offset as
`onset_offset_ticks × tick_ms + leading_silence_ms + padding_ms`. Measure leading silence
before padding. For analysed audio keep the measured offset intact and leave
unknown trig choices null. Flag out-of-range plans for review.

Use Modwerk 0.8.5 Blank01 (`OS_VERSION=R0178  MW 0.8.5`) as the
[bank baseline](../bank-writer.md). Byte targets are **unverified** for MKII
OS 1.40C. Amp indices count from zero within the 32-byte p-lock record at
`track_start + 98 + 32 × i`. The [writer](../project-writer.md) locks only VOL
and leaves micro-timing at zero. Conversion from
dBFS or envelope times to knob values is **unknown**.

## Synthetic 64-step break at 165 BPM

Repeat these zero-based positions at bar starts 0, 16, 32 and 48.
Labels come from folders and peaks represent isolated hits after gain.
Unlisted cells are rests. Only the snare
has leading silence (2 ms) and added padding (0.5 ms).

| Track / class | Within bar | Sample ID | Ticks | Audible ms | Velocity | Peak dBFS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 kick | 0, 10 | 41 | 0 | 0 | 120 | −6 |
| 1 snare | 4, 12 | 42 | +1 | +6.29 | 100 | −9 |
| 2 hat | 0, 2, 4, 6, 8, 10, 12, 14 | 43 | 0 | 0 | 92 | −12 |
| 2 hat | 1, 5, 9, 13 | 43 | +2 | +7.58 | 56 | −18 |

For example, kick 41 has `f0_hz=60`, `voiced_prob=0.93`,
`decay_t20_ms=180` and `attack_log_s=−3`. Both pitch fields are null for hat 43.

### Five scores

1. **Swing.** For hats at even `i`, `i + 1` and `i + 2`, divide the first
   inter-onset interval by the second. Skip missing or nonpositive intervals.
   The median over 16 pairs is 26/22 ≈ 1.18:1, about 0.02 below Frane's
   reported 1.2:1 median (quoted from issue #14, not re-verified offline).
   Swing density counts distinct occupied odd indices across tracks
   (16/32 = 0.50). These counting and aggregation rules are provisional. Exact
   agreement with Frane (2017) is **unverified**.
2. **Backbeat delay.** Median snare offset on beats 2 and 4 at position 0 is +6.29 ms.
3. **Class balance.** Of 64 hits, 8 are kicks, 8 snares and 48 hats.
4. **Step density.** Count simultaneous hits once. 48/64 steps sound (75%).
5. **Velocity contour.** Median even-index hat peak exceeds the odd-index median by 6 dB.

### Edits to try

At index 52 (bar 4, beat 2, position 0), move the snare one tick earlier
to +2.5 ms while keeping its padding. Raise velocity from 100 to 112 for
a VOL p-lock of 56 instead of 50 ([velocity mapping](../../src/ghostbreak/project/bank.py)).
For a shorter tail, audition a lower REL lock or select a snare with a
shorter measured decay and recalculate timing. The current [shared kit](../bank-writer.md)
changes every snare using that default. Keep single-hit swaps and distinct
padded variants in the plan until sample locks are verified.

**Privacy.** Analyse copies only. Never change, move or delete sources.
Store numbers and labels only, never audio or paths. Keep commercial breaks
and their feature maps private. Never commit them or use them to train anything public.

## Sources

- #14 and sibling issues as summarised in the brief, [README Decisions and Rules](../../README.md#decisions).
- [Groove survey §b](groove_resources.md), Gillick et al. (2019), [hit, velocity and offset representation](https://doi.org/10.48550/arXiv.1905.06118), and Frane (2017), [Swing Rhythm in Classic Drum Breaks](https://doi.org/10.1525/mp.2017.34.3.291). Papers cited via the survey.
- [Format notes §§5, 10–12](octatrack_file_format.md), [slot assignment](../slot-assignment.md) and [bank writer](../bank-writer.md).
