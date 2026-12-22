# Break generator

`generate_bank` returns a list of four-bar patterns. It reads no samples,
needs no index and writes no files.

```python
from ghostbreak.generator import generate_bank

bank = generate_bank(seed=37)
for pattern in bank:
    print(pattern.style, pattern.bpm_hint, len(pattern.hits))

pair = generate_bank(seed=37, count=2, styles=["house", "jungle"])
```

Pass an integer seed and a count from 1 to 16. The default bank cycles
through `DnB`, `jungle`, `house` and `groovier techno` four times. To change
the order or make a single-style bank, pass a non-empty list or tuple of
these names. The generator repeats that sequence until the bank is full.
Each call uses its own `random.Random(seed)`.

## Adjusting the generator

`STYLE_PARAMS` holds the immutable `GeneratorParams` for each style. Copy a
preset to change the tempo hint or any of the four probabilities below.
Each probability accepts values from 0 to 1 inclusive.

```python
from dataclasses import replace
from ghostbreak.generator import STYLE_PARAMS, generate_bank

settings = replace(STYLE_PARAMS["jungle"], ghost=0.8, perc=0.1)
bank = generate_bank(37, styles=["jungle"], params=settings)
```

The optional `params` applies to every slot. Without it each style uses its
original settings and draw order. `generate_phrase_bank` accepts the same
argument. Its longer phrases use the tempo and percussion settings, and
eight-bar phrases also use the ghost probability. Their hat motifs and
turnarounds follow the [phrase rules](phrase-breaks.md).

`generate_pattern_bank` records explicit settings under
`meta.bank_generation.params` for regeneration. Default documents and IDs
stay unchanged. To choose between generated patterns using listener votes,
see [preference ranking](pattern-ratings.md#ghostbreak-banks---prefer).

## What the writer receives

Each frozen `Break` has a `style`, a suggested listening tempo in `bpm_hint`,
`steps=64` and a tuple of `ghostbreak.project.breakbeat.Hit` objects sorted
by step then track. Steps run from 1 to 64. Track 0 is kick, 1 snare, 2 hat
and 3 optional percussion. Each track has at most one trig per step.
Pass the integer velocities (1–127) to the [writer's](project-writer.md)
`velocity_to_amp_vol` function. Slot assignment and project tempo selection
belong to later stages.

## Placement rules

Step numbers below restart at 1 in each 16-step bar. Beats fall on
1, 5, 9 and 13. Offbeat eighths fall on 3, 7, 11 and 15.

| Style | BPM hint | Kick | Main snare | Hat accents |
| --- | ---: | --- | --- | --- |
| DnB | 172 | 1 and 11, with a 50% chance of one extra on 3, 8 or 15 | 5 and 13 | Beats louder than offbeats |
| jungle | 165 | 1, either 7 or 8, and either 10 or 11 | 5 and 13, moving 13 to 12 in bar 4 | Offbeats louder than beats |
| house | 124 | All four beats | 5 and 13 | Offbeats only on the eighth-note grid |
| groovier techno | 132 | All four beats, with a 50% chance of one extra on 8 or 16 | 13 | Offbeats louder than beats |

Strong hats play at velocity 92 and lighter eighths at 68. Each bar also
has one quiet hat at velocity 52 just before a beat (4, 8, 12 or 16).
The first two bars choose a pair of these pickups and bars 3 and 4 repeat
it. The generator draws from the 16 possible pairs without replacement.
No other hats use those steps, so every pattern differs in trig placement
even if the writer leaves out percussion and ignores velocities.

The generator draws independently at each eligible step, or once per
eligible bar for a fill.

| Style | Extra hat | Ghost snare | Percussion | Fill |
| --- | ---: | ---: | ---: | ---: |
| DnB | 25% | 30% | 20% | 50% |
| jungle | 60% | 55% | 40% | 80% |
| house | 20% | 10% | 30% | 20% |
| groovier techno | 45% | 15% | 65% | 40% |

- Extra hats on 2, 6, 10 and 14 play at velocity 44. The alternating
  accents suggest swing while every trig stays on the grid.
- Ghost snares on 4, 7 and 10 play at velocity 36–54.
- Percussion on 3, 6, 11 and 14 plays at velocity 60–84.
- Bars 2 and 4 can end with a rising snare roll on 15 and 16 (76, 96).
  Jungle starts the roll on 14 at velocity 58.

These are starting points for listening. The generator makes no hardware
settings. Playback of a generated bank on the MKII running OS 1.40C remains
unverified.
