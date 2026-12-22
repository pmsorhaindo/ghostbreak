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
destination pattern index. It leaves rhythm, velocities and samples alone.

Pass `groove=0.5`, `micro_timing=True` and optionally `groove_seed=37` to
[`write_bank`](bank-writer.md) or [`write_existing`](existing-project.md).
Micro-timing bytes are unverified until #19 is hardware-confirmed, so the
writers refuse a nonzero `groove` without the explicit `micro_timing=True`
opt-in (`--micro-timing` on `ghostbreak-banks`). Default output has no
micro-timing offsets. `groove` defaults to `0.0` (on grid) and the writers use
`seed` when `groove_seed` is omitted. `write_existing` adds `bank number - 1` to the chosen seed.
With `groove_seed=37`, bank 3 uses 39 whether filled alone
or alongside other banks. Only picked patterns receive groove. The fixed
`write_bank(count=1)` milestone validates both options and stays on the grid.

## Hardware listening check (Michael, pending)

The [#19 capture](https://github.com/pmsorhaindo/ghostbreak/issues/19#issuecomment-7680485490)
confirmed the [encoding](research/microtiming-encoding.md) for −23, −12,
−1, +1, +2, +12 and +23 ticks at 1X on 16-step patterns on MKII OS 1.40C
(Modwerk 0.8.5 build). The capture did not record the project's OS stamp.

Still unknown on 1.40C are playback beyond 16 steps, a negative offset on
step 1, a positive offset crossing the pattern end, and offsets combined
with amp VOL locks, trig counts or conditions. The writers put an amp VOL
lock on every hit.

Under `<card-folder>`, write three fresh sets with the same seed, kit and
tempo at intensities 0, 0.5 and 1, passing `micro_timing=True` (or `--micro-timing`
on `ghostbreak-banks`) for the nonzero ones. Follow the [bank run sheet](full-bank-run-sheet.md)
on the spare card. Compare the same patterns by ear. Check the loop from
step 64 to step 1, verify offsets on pages 2–4 of each 64-step pattern
and listen for the same accents and quiet hits from the velocity locks.
