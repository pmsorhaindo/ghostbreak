# Pattern library, native fills and custom banks (#149, #150)

Generate families of related patterns, audition them on stored kits with FILL on
or off, rate them, and build a bank from the ones you keep. Wire formats are in
[rpc.md](rpc.md#pattern-library-149-150).

## Trig conditions

A PatternDocument step may carry `trig_condition`: `FILL`, `!FILL`, `PRE`,
`!PRE`, `NEI`, `!NEI`, `1ST`, `!1ST`, a percentage (`50%`) or `A:B` (`1:2`). The
names are those of the MKII manual, OS 1.40C, §12.13. The manual does not list
which percentages the unit offers, so 1% to 99% are accepted. The key is left
out when unset, so older documents keep their ids.

A `FILL` trig sounds only in FILL mode and a `!FILL` trig only outside it. A
track holds one trig per step and a trig holds one condition, so a fill cannot
stack a `FILL` and a `!FILL` trig on one step.

## Variation families

`generate_family(genre, subgenre=, seed=, count=)` returns 2 to 8 patterns named
`<name>_A`, `<name>_B` and so on. They share tempo, kick, ghosts and percussion.

| Count | Bank order |
| ---: | --- |
| 2 | core, turnaround |
| 3 | stripped, core, turnaround |
| 4 (default) | stripped, core, busy, turnaround |
| 5 | adds percussive before busy |
| 6 | adds syncopated after busy |
| 7 | adds breakdown after syncopated |
| 8 | adds peak before the turnaround |

Genres are `dnb`, `jungle`, `techno` and `house`, with the subgenre names of the
kit taxonomy (#147). Every pattern has a fill in bar 4: `snare-roll`,
`perc-rush`, `kick-dropout` or `break-chop`.

`groove_intensity` and `groove_template` give the whole family one
[groove](groove.md), for example `dnb-liquid`. The template is part of the family
id, so the same family with another groove is a separate family. `groove.apply`
makes a grooved copy of one stored pattern instead.

## App-data folder

`--app-data`, then `$GHOSTBREAK_APP_DATA`, then the per-user data folder
(`~/Library/Application Support/ghostbreak` on macOS).

```
<app_data>/patterns/<pattern-id>/pattern.json
<app_data>/kits/<kit-id>/kit.json, samples/*.wav   (written by the kit store, only read here)
<app_data>/ratings/combo.jsonl
```

The app-data folder may be a link. The folders and files above may not lead
out of it: such links are refused for reads, writes and deletes.

Ratings are 1 to 5 stars for a pattern, a kit, or the two together, and are
never mixed. They sort and filter the library. They do not train the A/B
preference model in [pattern-ratings.md](pattern-ratings.md). Deleting a pattern
keeps its ratings in the log.

## Custom banks

Up to 16 patterns, each with its own kit, become bank A of a **new** set. A
family stays adjacent, in family order, at the place of its first chosen member.
A family chosen on two kits plays through once per kit, first-chosen kit first.

A bank can also put a [groove template](rpc.md#groove-templates-108) on patterns
stored on the grid, for all slots or slot by slot. The stored patterns do not change.

Over RPC the set goes to the server's `--test-card` folder and nowhere else.

| Plan issue | Level | Meaning |
| --- | --- | --- |
| `fill-conditions-not-written` | warning | See below |
| `sample-locks-pending` | warning | More than one kit. The first kit with a sample for a track is its Part default and other kits use Flex sample locks, which are unverified alongside amp VOL |
| `micro-timing-unverified` | warning | `micro_timing` was asked for (#19) |
| `micro-timing-not-written` | info | Offsets were dropped to the grid |
| `tempo` | info | The bank has one tempo, unlike these patterns' own |
| `silent-tracks` | info | The kit has no sample for a track, so its trigs are left out |
| `families-grouped` | info | Slots were reordered to keep families adjacent |
| `length`, `unsupported-trigs`, `unsupported-condition`, `stacked-trigs`, `missing-core-trigs`, `samples` | error | The build is refused |

**FILL is not on the card yet.** How a bank file stores trig conditions is
unverified until the [#110](https://github.com/pmsorhaindo/ghostbreak/issues/110)
capture, so no condition bytes are written. The bank holds each pattern as it
plays outside FILL mode: `!FILL` trigs become plain trigs and `FILL` trigs are
left out. Pressing FILL on the unit changes nothing in these banks. The stored
patterns keep their conditions, so banks can be rebuilt once the encoding is known.

Pattern-to-Part links stay at Part 1. Samples are imported without a recipe, so
nothing is padded ([padding policy](padding-policy.md)). The finished set runs
through preflight's listing and project checks and is removed if either fails.
Preflight's parent-listing check stays manual, with `--custom`
([run sheet](full-bank-run-sheet.md#custom-banks)).
