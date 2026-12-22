# Per-style micro-timing

One tick is 1/384 of a whole note. At 1X a sixteenth takes 24 ticks at any
tempo. Positive ticks play late and negative ticks play early. These are
listening starting points. None of the presets were measured. To measure your
own loops, see [groove mining](groove-mining.md).

| Style | Swing | Kick | Snare | Hat | Perc | Hat/perc jitter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DnB | +2 | 0 | +1 | −1 | 0 | ±1 |
| jungle | +5 | 0 | +2 | −1 | 0 | ±1 |
| house | +3 | 0 | +1 | 0 | 0 | ±1 |
| groovier techno | +4 | 0 | 0 | −1 | +1 | ±1 |

Each row is a built-in `GrooveTemplate` (swing, kick/snare/hat/perc push-pull and
jitter) whose id is the style name. `groove_offsets` picks the template for
`pattern.style`. Pass `template=` to use another one, built-in or your own,
whatever the pattern's style.

Swing delays every instrument on even sixteenths (2, 4, …, 16 in each bar).
The instrument columns give only the extra push/pull. A DnB kick on step 8
gets +2 ticks of swing and zero extra ticks at full intensity.

The second sixteenth falls at `(24 + swing) / 48` of the pair before
instrument adjustments, about
54–60% here. [groove_resources.md](research/groove_resources.md) describes
MPC swing from 50–75% and cites 54–62% for house hats and percussion.
Its Frane section describes uneven sixteenths in classic breaks.

Add the track's push/pull to swing and draw −1, 0 or +1 tick for each hat
and percussion hit. Multiply the sum by intensity (0–1), round once to the
nearest tick (ties to even) and clamp to ±23. Clamp early hits on step 1
and late hits on step 64 to zero. Interior page boundaries are unrestricted.
A custom bank written with micro-timing refuses a stored pattern that breaks
either edge rule, however it was made, and the bank writer itself raises.

## Python

```python
from ghostbreak.generator import generate_bank, groove_offsets

pattern = generate_bank(seed=37)[1]
offsets = groove_offsets(pattern, seed=37, intensity=0.5, pattern_index=1)
```

```python
from ghostbreak.generator import GrooveTemplate, get_template

loose = GrooveTemplate("loose", swing=4, push_pull=(0, 1, -1, 0), jitter=2)
groove_offsets(pattern, seed=37, template=loose)
groove_offsets(pattern, seed=37, template=get_template("jungle"))
```

### Templates with a feel

`GrooveTemplate.feel` is optional and none of the four defaults has one. A
template that does, mined from your loops or built in for a subgenre, also
carries timing and accents by step, ghost-note feel, a correlated humanizer
and a drift across bars. See [groove-mining.md](groove-mining.md).

```python
from ghostbreak.generator import apply_groove
from ghostbreak.groove import find_template

shaped, offsets = apply_groove(pattern, seed=37, template=find_template("jungle-chopped"))
```

`groove_velocities` returns only the new hits. One dB is 127/64 of velocity, so
−12 dB takes off 24. That is the inverse of the audition renderer, which counts
one amp VOL step as 1 dB, so an audition plays the measured contour. It is a
convention: the Octatrack's VOL curve is uncaptured, and both must change once
it is known. Tracks and steps never change, and
without a feel neither do velocities.

Documents from `generate_pattern_bank` with groove record the template in
`groove.template_id`. The key is left out when unset, so earlier documents
keep their ids.

Only existing hits with non-zero offsets appear, keyed by zero-based track
and one-based step. The groove RNG uses its own seed and the zero-based
destination pattern index. It never changes rhythm or samples, and only a
template with a feel changes velocities.

## Writing it to a bank

Pass `groove=0.5`, `micro_timing=True` and optionally `groove_seed=37` and
`groove_template=find_template("jungle-chopped")` to [`write_bank`](bank-writer.md),
`write_kit_banks` or [`write_existing`](existing-project.md). Both command lines
take the same settings:

```sh
ghostbreak-banks "<card-folder>" --set GROOVE --project BREAKS --pool "<pool>" --seed 39 \
  --groove 0.7 --groove-seed 37 --groove-template jungle-chopped --micro-timing
```

- `groove` defaults to `0.0`. At 0 the output is byte-identical to a bank
  written without any of these options, whatever the template.
- A nonzero `groove` is refused without `micro_timing=True` (`--micro-timing`).
  The encoding is confirmed for the cases below, and the opt-in stays because
  the listed unknowns do.
- Without a template each pattern uses its own style. A template replaces that
  for every pattern. `--groove-template` takes a style, a subgenre or an id
  [you mined](groove-mining.md). A built-in id wins over a mined one, so a
  learned template saved under a style or subgenre id is never used.
- A template with a feel also changes the amp VOL locks. Samples are still
  chosen from the generated velocities, so a softened backbeat keeps its own
  snare instead of the ghost variant.
- The writers use `seed` when `groove_seed` is omitted. `write_existing` adds
  `bank number - 1` to the chosen seed: with `groove_seed=37`, bank 3 uses 39
  whether filled alone or alongside other banks. Only picked patterns receive
  groove.
- The fixed `write_bank(count=1)` milestone validates the options and stays on
  the grid. `bars=8` and `bars=16` refuse groove: their steps are not sixteenths.

`generate_family(..., groove_intensity=0.7, groove_template=…)` does the same for
a [variation family](pattern-library.md). `groove_document(document, template,
intensity=0.7)` grooves a stored PatternDocument and gives the same result as
generating it with that template. It refuses a pattern that already carries
dynamics or hand-set timing, because dynamics cannot be applied twice.

## Hardware

The [#19 capture](https://github.com/pmsorhaindo/ghostbreak/issues/19#issuecomment-7680485490)
confirmed the [encoding](research/microtiming-encoding.md) for −23, −12,
−1, +1, +2, +12 and +23 ticks at 1X on 16-step patterns on MKII OS 1.40C
(Modwerk 0.8.5 build). The capture did not record the project's OS stamp.

**Listening check: passed** (Michael, MKII OS 1.40C, Modwerk 0.8.5, reported in
[#65](https://github.com/pmsorhaindo/ghostbreak/issues/65)). One project held
DnB, jungle, house and techno at intensity 0, 0.5 and 1, at 165 BPM with offsets
from −2 to +7 ticks. The intensities were audibly different in every style. That
project used the four style defaults with an amp VOL lock on every hit.

Not reported separately, so still unknown on 1.40C:

- a negative offset on step 1 and a positive offset crossing the pattern end.
  The edge rules keep both out of every bank;
- whether offsets sit exactly right on pages 2–4 of a 64-step pattern;
- offsets combined with trig counts or conditions;
- templates with a feel, and which intensity suits each style.

To repeat the check, write three fresh sets under `<card-folder>` with the same
seed, kit and tempo at intensities 0, 0.5 and 1, with `--micro-timing` for the
nonzero ones and `--groove-template` for a feel. Follow the
[bank run sheet](full-bank-run-sheet.md) on the spare card. Compare the same
patterns by ear. Listen to the loop from step 64 to step 1, to pages 2–4, and
for the accents and quiet hits from the velocity locks.
