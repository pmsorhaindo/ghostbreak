# Groove mining (#108, #26)

`ghostbreak.groove` measures the timing, dynamics and texture of drum breaks
and top loops on your own machine, pools them into an anonymous template and
gives that template to the [generator](groove.md). It also ships 13 subgenre
templates as starting points.

```sh
ghostbreak-groove-mine "<loops folder>" --id "my jungle" --style jungle
# or: python -m ghostbreak.groove ...
```

```python
from ghostbreak.groove import find_template, read_pool
from ghostbreak.model.generate import generate_pattern_bank

pool = read_pool("data/private/groove/templates.json")
generate_pattern_bank(37, styles=["jungle"], groove_intensity=0.7,
                      groove_template=find_template("my jungle", pool))
```

Use `find_template("dnb-liquid")` for a built-in. `apply_groove(pattern, seed=…,
template=…)` does the same for one `Break` and returns the pattern with new
velocities plus its tick offsets.

The bank writers, variation families and stored patterns take the same templates
([groove.md](groove.md#writing-it-to-a-bank)), as do the
[RPC methods](rpc.md#groove-templates-108). On the command line, mined ids are
looked up in `data/private/groove/templates.json`:

```sh
ghostbreak-banks "<card-folder>" --set MINE --project BREAKS --pool "<pool>" --seed 39 \
  --groove 0.7 --groove-template "my jungle" --micro-timing
```

## What it assumes about a loop

The file starts on a downbeat, holds one tempo and is in 4/4 on a sixteenth
grid. Only the first 64 seconds are analysed. That limits the measurement, not
memory: the importer still reads and decodes the whole file, up to its own size
limit. WAV and AIFF only.

- **Tempo** is searched from 80 to 180 BPM. A name such as `…_174bpm.wav` or
  `--bpm` settles it. Audio alone cannot tell a hard triplet swing at 100 BPM
  from a straight grid at 150, or a loop with nothing on the even sixteenths
  from one at half the tempo. `bpm_range` in Python is a hard limit: a loop
  outside it gets a poor `fit`, never a tempo outside the range.
- A hit more than half a sixteenth (12 ticks) from its step is read as the next step.
- **Layered hits** count once, as the kick or snare. The hat under a backbeat
  is masked, so break templates usually know hats only between the drums. Mine
  top loops as well and the two are layered.

## Measures

One tick is 1/384 of a whole note. Every offset is given in ticks and in ms.

| Measure | Definition |
| --- | --- |
| Lag | Median signed residual on the odd sixteenths. Removed. Swing moves only the even ones, so it cannot leak in |
| Zero | Median kick on the odd sixteenths. Without kicks, the hits on the four beats |
| Offsets | Count, mean, median, SD, 10th/90th percentile and a −23…+23 histogram by role |
| Swing | Median even minus median odd sixteenth *within* a role, so a late snare is not read as swing. Ratio is `(24 + s) / (24 − s)` |
| Swing density | Share of even sixteenths holding a hit (Frane 2017), over the steps analysed. A loop may end inside a bar |
| Level | Peak of the role's own band in dB, against the role's 90th percentile |
| Ghost | A hit at −9 dB or lower. Ghost drag is its extra delay after swing |
| Coupling | Slope of timing on level, both with the repeating pattern removed. Zero unless clearly correlated |
| Spread, persistence | SD and lag-1 correlation of what is left |
| Bar drift | Mean offset of bars 1–4 of the phrase. Needs four bars |

Top loops add the pocket of each sixteenth of the beat, a 16-step accent
contour, and ghost spacing, ratio and decay (`analyze_toploop`).

Roles come from band relations: a kick doubles the 30–140 Hz band, a snare has
both a shell tone and wire noise, shakers swell in and rides ring on. Kick and
snare times are read in their own bands, so an early hat does not move the kick
under it. `role_by_step` overrides a label.

Texture (`measure_texture`) is level-independent: air and high-shelf tilt,
crest, transient sharpness, noise floor, tail level and density, side/mid
width and correlation. `TextureProfile.distance` ranks a render or a kit
against a mined texture. Texture is a property of sound, so it does not move a
trig or change a sample. It chooses the kit: `ghostbreak.groove.match.rank_kits`
(`groove.match_kits` over RPC) renders a pattern on each stored kit and puts the
nearest first. Subgenre templates have no texture, because nobody measured one.

## Accuracy

Checked on synthetic loops only, 24 per row, with random tempo, swing, pocket
and kit, 0.5-tick jitter and 1 dB level noise. Columns are the 95th percentile
error in ticks. `PYTHONPATH=src python tests/groove_benchmark.py` prints both
tables below in about two minutes; its docstring gives the seeds and the scoring.

| Condition | Snare | Hat and perc | Swing | Ghost drag | Right label |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.4 | 0.4 | 0.4 | 0.5 | 99% |
| Noise at −50 dB | 0.4 | 0.4 | 0.4 | 0.5 | 100% |
| Saturated | 0.4 | 0.4 | 0.5 | 0.9 | 96% |
| Room 9 dB under the dry sound | 0.4 | 0.4 | 0.4 | 0.6 | 98% |
| Room 3 dB under the dry sound | 0.4 | 0.6 | 1.5 | 1.4 | 92% |
| Room 3 dB over the dry sound | 0.4 | 0.6 | 1.4 | 1.5 | 84% |

Tempo was found in every case. Most label errors are hats called percussion, so
in a pool each of the two fills in what the other lacks. Single loops can be
further out: swing by 2–3 ticks in a room, and ghost drag by most of a step when
a ghost lands past the half-step limit. Pools take medians for that reason.
`tests/test_groove_mining.py` repeats a smaller version of this check.

At high tempo a ghost falls into the tail of the hit before it. These are hats
on every sixteenth with ghosts 12 dB down, one every four steps:

| BPM | Ghosts found | Ghost timing, ticks | Ghost level, dB |
| ---: | ---: | ---: | ---: |
| 174 | 100% | 0.9 | 1.2 |
| 220 | 100% | 2.7 | 2.2 |
| 260 | 96% | 1.8 | 3.7 |
| 300 | 58% | 2.5 | 4.9 |

Above about 230 BPM `LoopAnalysis.dense` is true and the CLI counts such loops:
take ghost counts and swing density there as lower bounds. Voices longer than a
step hide ghosts sooner. The synthetic shaker already loses its −12 dB hits at
174 BPM, and `dense` does not catch that.

**Accuracy on real recordings is not known.** Acoustic kits, vinyl noise and
bleed are harder than these voices. Slow attacks also read late, by up to
3 ms for the synthetic shaker.

## Templates

A mined profile stores medians over loops, so each loop counts once whatever
its length. A step nobody played stays empty and falls back to swing and
push/pull. Pool loops that share a feel: the median of unlike grooves
describes none of them.

`GrooveTemplate.feel` holds what a static swing cannot:

- offsets and accents by sixteenth, for each track;
- a humanizer that walks (persistence) instead of jittering, and moves timing
  and level together (coupling);
- ghost drag, level and decay. Accents and ghosts are in dB against the track's
  loudest step;
- a push or pull for each bar of the phrase.

`intensity` scales all of it. Expert timing was rated no better when
exaggerated beyond the original (Senn et al. 2016), so intensity stops at 1.

### Built-in subgenres

These are **design starting points, not measurements**. No published timing
data was found for these styles. `origin` is `design`, and `basis` lists the
few choices that follow a paper. Tune them by ear.

| Style | Templates |
| --- | --- |
| DnB | `dnb-two-step`, `dnb-liquid`, `dnb-halftime` |
| jungle | `jungle-chopped`, `jungle-atmospheric` |
| groovier techno | `techno-peak`, `techno-minimal`, `techno-dub`, `techno-broken` |
| house | `house-deep`, `house-jackin`, `house-tech`, `house-garage` |

## Privacy and publication

- Sources are only read. Nothing prints or stores a file name, path or pack
  name. Skipped files are counted by reason, and argument errors do not repeat
  the argument.
- Output must be under `data/private/` at the root of the checkout, the one
  folder of that name git ignores. The CLI and `write_pool` both check, after
  following symlinks and before creating anything. Outside a checkout the
  working directory counts as the root.
- Output inside a source folder is refused, under any spelling of its name.
- A file reached twice counts once. Two *copies* of a file still count twice.
- The JSON has no field for a source. Reading it rejects unknown keys, text or
  out-of-range values in number fields, and any `basis` line that is not built in.
- The `--id` is stored. Do not use a pack or track name. The command and
  `reference.analyze` refuse an id when it, or a `-break` or `-toploop` id made
  from it, equals the name of a source file or folder (as given or resolved,
  links included) or of a loop found in one. Built-in ids are refused too:
  a learned feel under a style's id could later be applied twice.
- Over RPC, analysis writes nothing, and saving a template is a separate call.
- `shareable` needs five loops, and a step then needs two loops behind it.
  That is a floor, not permission: quoting or publishing any mined result
  waits for Michael's approval (#26).

### Private measurement protocol (#26, awaiting approval)

1. Make one folder per target style and kind (breaks, top loops), at least
   five loops each from at least five recordings.
2. Mine each folder with known tempi. Listen to anything rejected for poor fit.
3. Check 20 random hits per folder by eye against the waveform before
   trusting the pool. This is the missing real-audio validation.
4. Publish only pooled profiles, with the number of loops, after approval.

## Where the literature stops

The evidence table and citations are in
[groove_resources.md](research/groove_resources.md#e-subgenre-groove-evidence-and-gaps-26).
In short: classic breaks have been measured, club styles have been described
in interviews, and nothing was found that measures the timing of jungle, DnB,
house or techno drums.

| Published | Ghostbreak adds |
| --- | --- |
| Swing ratio and density of 30 breaks (Frane 2017) | The same measures for your loops, by role and step |
| Timing and intensity covary when drummers play late or early (Danielsen et al. 2015, Câmara et al. 2020) | A measured ticks-per-dB slope that the generator plays back |
| Up to 65% of drum timing variability recurs (Hellmer & Madison 2015) | Recurring curves stored apart from the residual |
| Hi-hat timing and level have long-range correlations (Räsänen et al. 2015) | One lag-1 persistence value. It approximates that behaviour and cannot reproduce it |
| Producers shape feel through sound on a fixed grid (Brøvig-Hanssen et al. 2022) | Accent contours that work at zero swing, and a texture profile |

Whether any of this *sounds* better than static swing is untested. The
[pattern ratings](pattern-ratings.md) A/B session is the way to find out.
