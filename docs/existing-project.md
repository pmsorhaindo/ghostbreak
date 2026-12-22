# Fill banks in a copied project

Start with a **local copy of a whole set** under `<card-folder>`. Point
`--source` at the directory containing `project.work` in that copy.
The card folder is the local test folder you supply. The writer cannot
tell a copy from an original placed there. Keep originals and the live
card out of this workflow. Use a separate [indexed one-shot pool](sample-index.md).

```sh
python -m ghostbreak.project.existing "<card-folder>" \
  --source "<card-folder>/COPY/BREAKS" --dest-set FILLED \
  --banks 2,3 --patterns 1-8 --seed 51 --pool "<pool>"
```

This fills B01–B08 and C01–C08 in `<card-folder>/FILLED/BREAKS`.
Bank and pattern numbers run from 1 to 16. Both options accept comma
lists and inclusive ranges. Omit `--patterns` to replace all 16 patterns
in each chosen bank. Use `--index` for a non-default index. Keep the
set, index, audio and reports private. `--groove`, `--groove-seed`,
`--groove-template` and `--micro-timing` put the hits off the grid
([groove.md](groove.md#writing-it-to-a-bank)).

The Python entry point is `ghostbreak.project.existing.write_existing`.
Pass `card_folder, source, dest_set, rows, source_pool` followed by
`banks=[2, 3], patterns=range(1, 9), seed=51`. It returns a
[WrittenSet](bank-writer.md) whose `samples` lists just the new imports.

## What changes

- Each selected pattern is replaced, including its audio and MIDI tracks.
  The six bytes after scale mode stay intact, including the original
  tempo word and Part link. The [generator](break-generator.md) uses
  `seed + bank number - 1` and fills the selected numbers in ascending
  order. Even a single selection gets a generated four-bar break.
- Each bank uses the [bank writer's](bank-writer.md) shared kit rule.
  One representative per selected bank goes through [selection](slot-assignment.md)
  in bank order. Tracks 1–3 get kick, snare and hat. Track 4 gets percussion
  only when requested by the rhythm and present in the index.
- For each kit track empty in every unpicked pattern, the writer sets
  the Flex machine and slot in all four working Parts and their four
  saved copies inside `bankNN.work`. Reload Part is expected to restore
  the new kit. Michael still needs to confirm this on the MKII.
- The writer compares each unpicked audio track with the blank track,
  ignoring only length and scale. Any other difference protects that
  track's defaults. Generated hits then use its existing sound, which
  may differ from the indexed class. All four working Parts and their
  saved copies must agree on one assigned Flex slot with a Flex machine
  for that protected kit track. If you changed a slot on the MKII without
  using Save Part, a project that previously filled may now fail this
  check even after SAVE PROJECT. The writer stops before creating the
  destination so it won't overwrite the sound Reload Part would restore
  for an unpicked pattern. When copies disagree, the error shows the machine
  byte and one-based Flex slot for working Part 1 and the first differing copy.
- Defaults on other tracks, Part names, all other Part parameters, bank
  flags, unpicked patterns and all other banks keep their bytes.
  Existing slots and audio stay even when no longer used.
  Arrangements keep their bytes and can still refer to replaced patterns.
  Other projects, extra files and `.strd` snapshots are copied untouched.
- Distinct new source paths take the lowest free Flex numbers in first-use
  order across all chosen banks. Flex and Static each have their own
  001–128 list. Like the current bank writer, this generates Flex kits
  only. Static slots and recorders 129–136 stay untouched. A shortage
  reports required and free counts before creating the destination.
  This checks slot capacity only. Check available Flex memory on the unit.
- New audio goes into a fresh `AUDIO/GHOST` subfolder (`GHOST-2` and so on
  if occupied). The writer inserts only new CRLF sample blocks using the
  original `TEMPOx24`. It initializes just their marker records with
  full converted frame counts as trim ends. Only edited banks and edited
  markers get new checksums. [Project text has no checksum](research/octatrack_file_format.md#3-projectwork-text-format).

## Saved Parts and project snapshots

In the [13 Dec 2026 SAVE PROJECT capture](https://github.com/pmsorhaindo/ghostbreak/issues/33),
each `.strd` matched its `.work` file byte for byte. SAVE PROJECT left
the old defaults in the saved Parts. This is why the fill updates both
Part copies directly while leaving the source project's `.strd` snapshots
unchanged in the copy.

The byte just before the Part names (`0x9B4B2` for bank 2, Part 1)
changed from `00` to `01` on save. It may indicate saved or edited
state. The working Part byte at `+0x1B` changed from `6c` to `6d`.
Both meanings are unknown for MKII OS 1.40C. The fill preserves both bytes.

## Before loading

The writer reads the whole source set into memory, including audio.
It refuses links, special files, case collisions and existing destinations.
The selected project needs the 26 working files, version 19 project text
with all eight recorder records, and sample paths present in the copy.
The writer checks binary sizes, headers, versions, sums and bank structure.
It leaves existing audio undecoded. A write failure removes the newly
created set. Run against an idle copy with enough memory for the set.

Compare both project directories using [roundtrip](roundtrip-diff.md).
Exit 1 is expected for a changed project. Check that the only changes are
the selected banks and, for new slots, `project.work` and `markers.work`.
Inserting sample blocks shifts later byte offsets in the text report.

```sh
python -m ghostbreak.project.roundtrip "<card-folder>/COPY/BREAKS" "<card-folder>/FILLED/BREAKS"
```

The reference is Blank01 on Modwerk 0.8.5 (`R0178  MW 0.8.5`). The
source OS stamp and project settings are preserved. The exact stock
MKII OS 1.40C stamp, Part switching, sample-lock encoding, bank-used
flags and playback after these edits remain unverified. The writer
doesn't switch Parts, add sample locks or set speculative flags.
Use the [existing-project run sheet](existing-project-run-sheet.md).
