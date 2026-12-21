# Write a bank of breaks

Use the [private index](sample-index.md) and the same pool it describes.
The card folder must exist outside the source pool. Choose a new set name.
Keep the index, samples, generated set and any plans private.

```python
import json
from pathlib import Path

from ghostbreak.project.bankwrite import write_bank
from ghostbreak.samples.index import DEFAULT_INDEX

rows = json.loads(DEFAULT_INDEX.read_text(encoding="utf-8"))
written = write_bank(
    Path("<card-folder>"), "GHOST", "BREAKS", rows, Path("<pool>"),
    seed=39, count=16, bpm=165,
)
# One kit per bank (#82): same breaks in banks 1..N. --kits 1 matches above.
written = write_bank(
    Path("<card-folder>"), "KITS", "BREAKS", rows, Path("<pool>"),
    seed=39, count=16, kits=4,
)
```

CLI: `ghostbreak-banks "<card-folder>" --set GHOST --project BREAKS --pool "<pool>" --seed 39 --kits 4`.
Hardware checks live in [kit-banks-run-sheet.md](kit-banks-run-sheet.md).

The function returns the same `WrittenSet` as [write_break](project-writer.md).
It refuses an existing set, including case variants. If a write fails it
removes only the set it created.

- With `count=2` through `16` (default 16), bank 1 starts with that many
  [generated breaks](break-generator.md). Pass `styles` to change the cycle.
  Each pattern has 64 steps at 1X and one amp VOL lock per sample trig.
  Unused patterns and banks 2–16 stay empty.
- One project tempo (default 165 BPM) applies throughout. The writer leaves
  per-pattern tempo disabled and mirrors that tempo in every bank tempo word.
  It ignores style BPM hints.
- The multi-pattern default is Blank01 on Modwerk 0.8.5
  (`OS_VERSION=R0178  MW 0.8.5`). With `count=1`, the writer uses the fixed
  milestone-1 rhythm, three indexed samples and the original milestone-1
  OS string. This reproduces `write_break` byte for byte with the same three
  files and settings. Pass `os_version` to override either default.

## One shared kit on disk

The writer uses [#38 slot assignment](slot-assignment.md) once for the bank.
It selects the first pattern with percussion as the representative, falling
back to the first pattern. Kick, snare and hat are required. Track 3
(zero-based) gets trigs and locks only if the bank has percussion hits
and the index has a percussion sample.

All four working Parts and their saved copies receive the same Flex defaults.
Only the selected sources are imported. Each unique copy supplies its actual
`project_path` for `PATH=` and its converted 44.1 kHz frame count for
`trim_end`. Empty playback ranges caused clicks in the milestone-1 check.

## Four kits in the plan only

This is fallback (a) for #39. The [milestone notes](project-writer.md)
and the [format notes](research/octatrack_file_format.md#5-pattern--part-sizes-and-offsets)
place the pattern's Part assignment at `0x8EE7`. Only the value 0 (Part 1)
is captured on hardware ([kit pipeline](research/kit-pipeline.md)). The values for
switching to Parts 2–4 are **unverified for MKII OS 1.40C**. The writer leaves
`0x8EE7` at 0 and writes no sample locks. Playback of the full bank still needs
a hardware check.

```python
from ghostbreak.generator import generate_bank
from ghostbreak.project.bankwrite import plan_grouped_kits

plan = plan_grouped_kits(generate_bank(seed=39), rows, seed=39)
kick_for_pattern_5 = plan.sources[plan.kits[1][0] - 1]
```

This preview reads no audio and writes nothing. Each entry in `plan.kits`
holds one-based slots in track order for patterns 1–4, 5–8, 9–12 or 13–16.
Each group, including a short last group, uses the same representative rule.
`plan.sources` lists relative paths in first-use order across groups, so
reused paths keep their slot. At most 16 slots are needed. To enable the
plan, first diff controlled Part changes on hardware (#6, #8), then verify
switching and Reload Part with matching working and saved defaults.
