# Compare a project before and after SAVE PROJECT

Keep a copy of the [writer's output](project-writer.md) under
`<card-folder>` before loading the test set. On the spare card, load it on
the MKII, check playback, then press SAVE PROJECT. Copy the saved project
back to a **separate** folder under `<card-folder>`. Pass the two project
directories containing `project.work` in that order.

```sh
python -m ghostbreak.project.roundtrip "<card-folder>/written/BREAK" "<card-folder>/saved/BREAK"
python -m ghostbreak.project.roundtrip "<card-folder>/written/BREAK" "<card-folder>/saved/BREAK" --json --max-diffs 1000
```

The command reads regular files recursively, refuses symlinks and special
files, and prints to stdout. It leaves both folders alone and never follows
a project `PATH=` into the set's audio pool. Keep the report private. File
names and byte previews may include sample information.

| Exit | Meaning |
| --- | --- |
| 0 | All file names and bytes match |
| 1 | At least one file differs, including an added `.strd` |
| 2 | Usage or I/O error |

## Reading the report

Files are paired by exact relative name. Each row gives the status and the
written and saved sizes in bytes. An extra or missing file is reported as
a whole. SAVE PROJECT can add `.strd` snapshots. Each has its own row and
its own checks, even when there was only a `.work` file before saving.

For changed files, a line such as
`0x00008F +1 pattern 1 / track 1 / step 1 amp-volume p-lock  3c -> ff`
means one byte changed at zero-based file offset 143. Offsets and byte
previews are hexadecimal. Lengths are decimal. Runs split at field
boundaries and the shorter end of file. A dash means no byte on that side.
A preview shows at most the first 16 bytes of a run. Comparison uses the
same offsets throughout, so inserting a byte can change many later runs.
Unknown fields appear as `raw`. Labels use the [documented layout](research/octatrack_file_format.md)
and writer offsets, including when a version byte changes.

`--max-diffs` limits the total number of runs across all files (default
200, zero for summaries only). Affected files show an omission notice.
Increase the limit until no runs are omitted for a complete listing.
The limit leaves file status, sizes, facts and exit code intact.

## 1.40C facts

The section shows observations for each side. Equal facts appear once as
`both`. Repeated values are grouped into inclusive ranges. Pattern, track,
step and part numbers start at 1. Values here are decimal.

- `OS_VERSION` preserves spaces. The Modwerk 0.8.5 Blank01 reference is
  `R0178  MW 0.8.5`. The current writer defaults to `R0173      1.40`.
  The MKII 1.40C save string is **unknown for 1.40C** until captured.
- For every full-size bank, read `[length, scale]` for all 16 patterns,
  both master pairs, all eight audio and eight MIDI tracks, plus the
  multiplier and mode. The writer uses `[64, 2]` for the four-bar break.
- Machine type bytes cover all eight tracks in each of four working parts
  followed by their four saved copies. The writer uses 1 for Flex.
- For bank 01 pattern 1, each milestone hit from `four_bar_break()` is
  checked against `velocity_to_amp_vol` at p-lock byte 15. A removed lock
  reads as 255. This is a reference comparison specific to that break.
  Other patterns' changed locks still appear by track and step in the diff.
  Several velocities can map to one byte, so no inverse is assumed.
- Each bank, markers file and arrangement shows its version byte and
  stored and recomputed checksum. The wrapping sum starts at byte 20 for
  banks and 16 for markers, arrangements and optional `.ot` sidecars.
  It excludes the final big-endian word. A mismatch is flagged even if
  the two inputs are identical. Short files may have unavailable checks.
  Unexpected bank sizes skip fixed-layout facts but still get byte diffs.

The interpretation of length and scale, velocity playback and Flex type
remains unverified for MKII OS 1.40C. An unchanged byte shows what survived
the save. Record what the unit displayed and played separately.

## JSON and Python

`--json` emits the same report as the library returns. The library defaults
to unlimited runs.

```python
from ghostbreak.project.roundtrip import diff_projects

report = diff_projects("<card-folder>/written/BREAK", "<card-folder>/saved/BREAK")
print(report["facts"]["project.work"]["saved"]["OS_VERSION"])
print(report["facts"]["bank01.work"]["saved"]["patterns"][0]["master"])
```

`identical` describes the whole comparison. `files` and `facts` use relative
file names as keys. Each file has `status`, `written_size`, `saved_size`,
`truncated` and `runs`. Each run has integer `offset` and `length`, a `field`
and hex previews `written` and `saved`. Facts are keyed by the available
sides. Lists follow file order. `amp_volume` includes the offset, velocity,
expected and actual byte and match flag for each hit. Unavailable values
are `null`.

## Record a hardware finding

Open a new issue or add a PR note linked to #8, #15 and #33. Leave #15
unchanged. Include a row for its version table with the firmware, exact
`OS_VERSION` spacing, file versions, field and offset, written and saved
values, checksum result and playback observation. Distinguish an untouched
save from a deliberate edit. Use `<card-folder>` and omit sample names,
private paths, raw reports and project files. If a repeatable difference
requires a template change, link a separate writer PR with a synthetic
regression test for that observation.
