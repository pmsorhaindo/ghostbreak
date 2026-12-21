# Padding versus micro-timing (#21)

**Round to the nearest tick and use micro-timing. Keep padding opt-in.**
Product rule for recipes and RPC: [padding-policy.md](../padding-policy.md).
This replaces #13's “pad beyond ±23” rule. At 1X, every whole-tick delay
from 0 to 23 fits on the original step. At +24 use the next step. At +29
use that step plus 5 ticks. For any delay or advance, choose the nearest
[free step on that track](../break-generator.md) within ±23 ticks of the
rounded target and apply the signed offset.

The manual (§12.12) gives 1/384 of a whole note per tick. At 1X that makes
96 ticks per quarter and **24 ticks per 16th step**. One tick lasts
`60 / (BPM * 96)` seconds. Multiply by 1,000 for ms, then by 23, 24 or
½ before rounding. The ±23 limit comes from the [format notes, §10](octatrack_file_format.md#10-micro-timing-encoding-track2210)
and is **unverified** on MKII OS 1.40C (#19).

| BPM | Tick (ms) | ±23 ticks (ms) | 16th step (ms) | Max rounding error (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 120 | 5.208 | ±119.792 | 125.000 | 2.604 |
| 140 | 4.464 | ±102.679 | 107.143 | 2.232 |
| 165 | 3.788 | ±87.121 | 90.909 | 1.894 |
| 170 | 3.676 | ±84.559 | 88.235 | 1.838 |
| 174 | 3.592 | ±82.615 | 86.207 | 1.796 |

## When could padding help?

- **Sub-tick error.** Nearest-tick rounding misses by at most half a tick.
  Whether Michael hears that difference in a break is **unknown**.
- **P-center mismatch.** The perceived beat can fall later than the onset.
  Slower attacks and longer sounds tended to shift it later (Danielsen et
  al., 2019). Even grid-aligned onsets can feel out of time with each other
  (Danielsen et al., 2024). If a hit feels late, try an earlier target
  first, then round it as above.

Only pad if a listening or null test shows why the remaining error matters
for that hit class. Record the class, tempo and reason. A null test alone
cannot establish preference. Silence only delays playback. If rounding
lands late, trigger one tick earlier and pad forward to the target.
Each distinct version kept alongside the original costs a
[slot](../slot-assignment.md) (#23). Use a new processed copy only, following
[import rules](../sample-import.md) for 44.1 kHz, band-limited SciPy
resampling when needed and dither when bit depth drops. Never modify, move
or delete a source.

## Leading-silence alignment after #21 (#102)

Padding is **not** a way to reach further than micro-timing. At 1X, ±23
ticks already covers the whole range, so a hit that needs more moves to
another step. Leading silence is for three things only:

1. **Sub-tick residual.** The part of the target that whole ticks cannot
   express, at most half a tick (1.8 to 2.6 ms across 120 to 174 BPM).
2. **P-center.** A perceived-beat correction, applied by moving the target
   earlier before it is rounded.
3. **Kit alignment.** Making hits whose attacks start at different offsets
   within their files land together.

[`samples/timing.py`](../../src/ghostbreak/samples/timing.py) plans this as
pure arithmetic. `quantise_ticks_with_residual(target, bpm)` returns the
tick count (clamped to ±23) and the leftover in ms. `plan_hit_timing`
returns the trigger offset, an optional leading pad in frames and the error
left over. Positive is later. A positive residual means the trigger lands
early and padding closes it. A negative residual means it lands late, so the
plan triggers one tick earlier and pads forward, as above, unless that
would pass −23, in which case it stays unpadded and reports the residual. A target beyond
±23 is flagged `clamped` and never padded. Padding stays opt-in
(`allow_padding=False` by default). Nothing writes the padded copies yet, and
the ±23 encoding remains unverified on hardware (#19).

## MKII checks for Michael (#16)

Follow the [spare-card run sheet](../mkii-run-sheet.md) for Blank01 on
Modwerk 0.8.5 (`OS_VERSION=R0178  MW 0.8.5`). Repeat separately on stock
1.40C. Keep all host files private under `<card-folder>`. On the unit use
a fresh 16-step pattern at 120 BPM, Normal 1X, swing and effects off.
Put short mono clicks on T1 left (steps 5 and 6) and T2 right (step 5).
Start with Flex, no locks and TRIG COUNT 1. In Grid Recording hold trig 5 on T2 and
use left/right for TRIG OFFSET (§12.12).

Record four loops in stereo at offsets 0, −6 and +6 ticks for the control
and each change below. Reset to control between rows. Measure T2's first
onset relative to T1 step 5. Report median and range, including the lag
at zero. Subtract that setting's median zero lag to get the shift.
The 1X prediction is ±31.25 ms.

| Interaction on 1.40C | Change one setting and check |
| --- | --- |
| Sample lock — **unknown** | Lock T2 step 5 to another slot with the same attack and a distinct tail (§12.6). Verify the sound and compare shifts with unlocked playback. Repeat for Flex and Static against their own controls. |
| TRIG COUNT > 1 — **unknown** | Set count to 2, then 4. The manual (§12.12) describes evenly spaced repeats up to the next step. Check first-hit shift and test whether each gap equals (time from shifted first hit to step 6) / count. |
| Other tempo multipliers — **unknown** | In Scale Setup (§12.15) try 1/8X, 1/4X, 1/2X, 3/4X, 3/2X and 2X. Compare the shift magnitude with both 31.25 ms and one quarter of the measured step. |

For each case SAVE PROJECT, reload and recheck playback. Keep separate
control and edited saves for [roundtrip comparison](../roundtrip-diff.md).
Log date, displayed OS, settings, changed bank bytes and observed timings
separately. Report deviations and any unavailable settings on #21.

## Michael's blind listen

Use the [milestone four-bar break](../project-writer.md) at **120 and
174 BPM**. For each tempo run `ghostbreak-project` as in the run sheet
with a fresh set and matching `--bpm` on writer and preflight. Keep the
kit, velocities, gain and 1X playback fixed with stretch off. The writer
supplies G. Make T and P manually on the spare MKII. Target +2.45 ticks
on every hat to test a near-maximal rounding error without a rounding tie.

| Variant | What changes |
| --- | --- |
| G · grid-exact | Leave all offsets at zero. |
| T · tick-rounded | Set hats to +2 ticks. Leave kick and snare on grid. |
| P · padded | Keep T's offsets. In a PCM editor prepend `round(0.45 × 44100 × seconds per tick)` silent frames to a copy of the imported hat, 103 at 120 or 71 at 174. Load the new file as T3's default with the full trim range. |

Save copies and any renders only under `<card-folder>`. To render, record
one steady four-bar pass per variant from the MKII. Cut at matching
downbeats and check the hat shift against the kick. Keep audio, projects
and key private.

1. A helper flips a coin for tempo order. At each tempo shuffle the six
   possible G/T/P orders and use each once. Log the key privately. Play
   each trio as A, B, C with the screen hidden and equal pauses. Michael
   scores all **12 trials** before reveal.
2. Use one row per trio. Rate groove from 1 (poor) to 5 (excellent).
   Allow ties. Note any hat that sounds early or late.

| BPM | Trial | A | B | C | Favourite or tie | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| | | | | | | |

**Result pending.** After reveal, post date, OS, hat type, mean scores by
variant and P wins/ties/losses against T per tempo on #21. Count a win
only for a higher groove score. If P beats T in at least 5 of 6 trials
at both tempos, recommend opt-in padding for this hat and timing target.
Otherwise keep tick rounding. G measures the value of moving the hats.
Only P versus T tests the residual. This is a personal decision threshold.

## Sources

- Elektron, [Octatrack MKII User Manual, OS 1.40C](https://www.elektron.se/media/2026/08/Octatrack-MKII-User-Manual_ENG_OS1.40C_260827.pdf), §§12.6, 12.12 and 12.15.
- Danielsen, Nymoen, Anderson, Câmara, Langerød, Thompson & London (2019), [Where is the beat in that note? Effects of attack, duration, and frequency on the perceived timing of musical and quasi-musical sounds](https://doi.org/10.1037/xhp0000611), *J. Exp. Psychol. Human Perception and Performance* 45(3), 402–418.
- Danielsen et al. (2024), [There’s More to Timing than Time](https://doi.org/10.1525/mp.2024.41.3.176), *Music Perception* 41(3), 176–198.
