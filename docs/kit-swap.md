# Sibling-project kit swap

Re-skin an existing project by writing a **new sibling project in the same
set**. The audio pool is exclusive to a set and shared by every project in
that set (manual §7.2). Banks and arrangements stay byte-identical; only
mapped Flex `PATH=` lines and the matching `markers.work` trim records
change. Reach the sibling with PROJECT → CHANGE PROJECT.

```sh
ghostbreak-swap "<card-folder>/<set>" \
  --source BREAK --project BREAK_KITB --kit-id kitb \
  --map 1="<pool>/kick_b.wav" \
  --map 2="<pool>/snare_b.wav" \
  --map 3="<pool>/hat_b.wav"
```

The Python entry point is `ghostbreak.project.kitswap.swap_project_kit`.
Pass `set_dir, source_project, new_project, mapping`. `kit_id` names the
`AUDIO/<kit-id>/` folder and defaults to `new_project`.
`mapping` is one-based Flex slot → replacement one-shot path.

## What changes

- Every `bank*.work` and `arr*.work` from the source is copied byte for byte.
- **No `.strd` files** are written. A saved source's `project.strd` and
  `markers.strd` still hold the old kit, so RELOAD PROJECT on the sibling
  would restore it. SAVE PROJECT on the device once so the unit's snapshots
  match the new `.work` files.
- Replacement one-shots are imported into `AUDIO/<kit-id>/` at 44.1 kHz
  through the existing [importer](sample-import.md).
- Only the mapped `[SAMPLE]` `PATH=` lines in `project.work` change.
- Matching `markers.work` records are rewritten: `trim_end` is the new frame
  count, other fields stay zero as the writer does today, checksum resealed.
- Sample locks store slot numbers, not file paths. Locked hits therefore
  follow the re-pointed slots automatically; lock bytes are not edited.

## Safety guards

Unlike the fresh-set writer, this tool writes into an **existing** set:

- Refuses if `new_project` or `AUDIO/<kit-id>` already exists
  (case-insensitive; FAT16/FAT32, manual §3.4.1).
- Refuses `new_project` equal to `AUDIO` (any case), or names with path
  separators or `..`.
- Refuses if the set folder, the source project or any created path is or
  contains a symlink.
- Refuses if the source project is not inside `<card-folder>`.
- Refuses Static slots and recorder slots (129–136). Mapped slots must
  already be assigned Flex samples. Flex and Static have separate 1–128
  lists, so a Static slot with the same number does not block the Flex one.
- Stages both new folders under temporary names in the set. Renames them
  into place only after every write succeeds. On any failure, removes both
  staged folders and leaves the set as it was.

Keep source samples, the live card and private paths out of this workflow.
Use synthetic or private one-shots only.

## Compare after a swap

```sh
python -m ghostbreak.project.roundtrip \
  "<card-folder>/<set>/BREAK" "<card-folder>/<set>/BREAK_KITB"
```

Expect exit 1. The only non-identical working files should be `project.work`
and `markers.work`. Every `bank*.work` and `arr*.work` must stay identical.
The new project must contain no `.strd` files.

## Preflight after a swap

Run [preflight](kit-banks-run-sheet.md#before-copying-preflight) with the same
`--patterns` and `--banks` as before the swap. It checks every project in the
set. With `--banks N` it reads which bank owns each Flex slot from the source
project's `AUDIO/kitNN/` paths, because `AUDIO/<kit-id>/` names no bank. Keep
the source project in the set, or the swapped slots have no known owner and
preflight fails.

## Hardware check (Michael, spare card, fold into #16)

1. Create the sibling project and CHANGE PROJECT between the two, both
   stopped and while playing.
2. Time the switch and note whether audio stops. This is UNKNOWN.
3. Confirm there are no clicks at the new trim ends.
4. SAVE PROJECT once on the sibling so `.strd` snapshots match the new kit.
