# Eight- and sixteen-bar breaks (#66)

Each break occupies one 64-step Normal pattern. Chains aren't saved in
the project. Longer loops **lose resolution**. The generator places hits
directly on the available steps in each bar of 4/4.

| Bars | Scale | Steps per bar | Sixteenths per step | Grid |
| ---: | --- | ---: | ---: | --- |
| 4 | 1X | 16 | 1 | Sixteenths |
| 8 | 1/2X | 8 | 2 | Eighths |
| 16 | 1/4X | 4 | 4 | Quarters |

Use `generate_phrase_bank(seed=66, bars=8)` from `ghostbreak.generator`.
Pass the same `bars` to [write_bank](bank-writer.md) or
[write_existing](existing-project.md) for all selected patterns.
Both the existing-project CLI and [preflight](full-bank-run-sheet.md)
take `--bars 4`, `--bars 8` or `--bars 16`. Keep `--steps 64` for long
breaks. Preflight expects the populated patterns at the start of bank A.

The default stays four bars, byte for byte. Both writers call the original
[generator](break-generator.md) directly for four bars. In memory,
`generate_phrase_bank` returns the original `Break` objects for four bars
and `PhraseBreak` objects with a `bars` field for longer patterns. A fresh
`count=1, bars=4` still writes the [milestone break](project-writer.md).
A single longer break uses the seeded rhythm and the same Modwerk default
as a full bank.

[Groove](groove.md) and [per-hit Flex sample locks](sample-locks.md) are
four-bar only for now. Their timing and sample variation rules target
the 1X sixteenth-note grid. For 8 or 16 bars, keep `groove=0`. The writers
reject nonzero groove and leave micro-timing at zero on generated hits.
The separate `write_lock_bank` writer always generates four bars.

## Rhythm

Steps restart at 1 in this table. K is kick, S is snare. At 1X the table
shows the main groove before pickups and variations.

| Style | 1X | 1/2X | 1/4X |
| --- | --- | --- | --- |
| DnB | K 1,11 and S 5,13 | K 1,6 with optional 2 or 8 and S 3,7 | K 1,3 and S 2,4 |
| jungle | K 1, 7 or 8, 10 or 11 and S 5,13 | K 1,4 plus 5 or 6 and S 3,7 | K 1 plus 2, 3 or 4 and S 2,4 |
| house | K every beat and S 5,13 | K every beat and S 3,7 | K every beat and S 2,4 |
| groovier techno | K every beat and S 13 | K every beat with optional 8 and S 7 | K every beat and S 4 |

At 1/2X, hats cover the offbeats and three beats per bar, or one beat
for house. A quiet snare can fall on 2, 4 or 6 outside fills.

**At 1/4X, sixteen-bar breaks are coarse sketches of each style.** DnB
becomes a generic backbeat because the kick on the “and” of beat 3
falls between steps. Jungle varies the beat of its one extra kick.
Ghost snares and offbeat eighth-note hats disappear, including the
characteristic house hat. Hats play one of four beat pairs (1,3 or 2,4
or 1,4 or 2,3).

DnB accents odd hat steps and the other styles accent even steps.
Optional percussion lands on an offbeat at 1/2X or a beat at 1/4X.

The first two bars draw a pair of hat rhythms without replacement across
the bank. The pair shifts in bars 3–4 and again each four-bar phrase.
Hats drop out in bar 9 of a sixteen-bar break and play every step in the
last two bars of either length.

At 1/2X, bar 4 ends with a rising snare fill on steps 6–8. A kick pickup
on step 8 leads into the next phrase. Bar 8 has a stronger pickup.
At 1/4X, the fills in bars 4, 8 and 12 add just one snare on beat 3
and accent the existing snare on beat 4. At either scale the final fill
takes the last four steps, replacing overlapping backbeats and reaching
the only velocity 127 in the pattern on step 64.

## What goes on disk

The [#20 capture](https://github.com/pmsorhaindo/ghostbreak/issues/20#issuecomment-7680486067)
on MKII OS 1.40C with Modwerk 0.8.5 confirms the Normal pair at pattern
offsets `0x8EE3/0x8EE4`. The Blank01 baseline is `OS_VERSION=R0178  MW 0.8.5`.

| Bars | Normal length/scale (decimal) | Per-track master and each audio/MIDI track |
| ---: | --- | --- |
| 4 | 64/2 | 64/2 |
| 8 | 64/4 | 16/2 |
| 16 | 64/5 | 16/2 |

The verified four-bar writer sets every pair. For longer patterns the
writer changes only the Normal pair, matching the capture. The per-track
pair (`0x8EE1/0x8EE2`), audio +89/+90 and MIDI +49/+50 retain blank values.
Mode (`0x8EE5`) and multiplier (`0x8EE0`) stay zero. Whether the per-track
pair matters in Normal mode is unknown. The inferred 3/2X, 3/4X and 1/8X
values (1, 3, 6) are unused.

The unit copied page 1 trigs onto new pages when lengthening. How later
length edits affect generated variations and locks is unknown. The writer
sets every trig and amp VOL lock explicitly across all four pages.
Loop times have yet to be independently measured on the unit.

## Michael's MKII check

- [ ] Keep private copies under `<card-folder>`. On a spare card, load
      each length with CHANGE PROJECT and record the firmware and BPM.
- [ ] Confirm 64 steps at 1/2X and 1/4X respectively on the pattern screen.
- [ ] With the per-track pair still at 16/2, check pages 2–4 on every
      track against the preflight LED rows. Confirm each expected trig
      lights up and sounds. Tracks without trigs should stay silent.
- [ ] Time step 1 to the next step 1 at the set tempo. Expect 8 bars
      (32 beats) and 16 bars (64 beats), or `beats × 60 / BPM` seconds.
- [ ] Listen for fills at bars 4 and 8, also 12 and 16 on the longer loop.
      Check the stronger ending and the feel of each coarse grid.
- [ ] SAVE PROJECT and [diff](roundtrip-diff.md) a separate saved copy
      against the original. Check both pairs, mode, all track pairs,
      trigs, locks and checksums.
