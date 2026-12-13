# MKII run sheet for milestone 1

For a generated bank, use the [A01–A16 run sheet](full-bank-run-sheet.md).

Michael runs steps 4–8 on a spare test card. Use a fresh set for each run.
Keep the set, listings, hashes and completed sheet private.

## Before copying the set (steps 1–3)

Replace the placeholders with local names. Use the existing test folder
`<card-folder>` and three WAV one-shots. Take the first snapshot **before**
running the [writer](project-writer.md). Choose fresh listing filenames each
time. The snapshot command refuses to overwrite a file.

```sh
python -m ghostbreak.project.preflight "<card-folder>" --snapshot "<card-folder>/before.json"

ghostbreak-project "<card-folder>" --set "<set>" --project "<project>" \
  --kick "<pool>/kick.wav" --snare "<pool>/snare.wav" --hat "<pool>/hat.wav" \
  --os-version "R0178  MW 0.8.5"

python -m ghostbreak.project.preflight "<card-folder>" --snapshot "<card-folder>/after.json"
python -m ghostbreak.project.preflight "<card-folder>/<set>" \
  --parent-listing-before "<card-folder>/before.json" \
  --parent-listing-after "<card-folder>/after.json"
```

Keep the SHA-256 table before copying. **Stop on any FAIL.** The checker
returns a nonzero exit code if any point fails.

1. Check for 44.1 kHz WAV copies in `AUDIO`, 26 project `.work` files and no `.strd`.
2. Check the file headers, versions, sums, CRLF text, sample paths, Flex
   assignments, playback ranges, trigs, lengths, scales and tempo.
3. Compare the parent listings. Both snapshots are required. They record
   names and metadata of the entries beside `<card-folder>`. They never
   open those files or enter those folders. A match cannot rule out changes
   deeper inside another folder or writes undone between snapshots.

The default check expects bank A pattern 01 with the LEDs below, 64 steps
and 165 BPM. For a different run, use `--patterns 16`, `--steps 32` or
`--bpm 124` as appropriate. For multiple patterns or a different length,
the checker looks for kick, snare and hat trigs within each populated
pattern and verifies the default Flex slot for each sounding track.

## At the MKII (steps 4–8)

Copy only the checked set to the spare card. The command above uses the
Blank01 Modwerk 0.8.5 stamp. The exact stock OS 1.40C project stamp and
acceptance of the [documented file versions](research/octatrack_file_format.md)
on 1.40C remain unknown. Record the version the unit actually shows on each
line. Repeat on 1.40C to verify that target separately.

| Step | What to check | Date | OS shown | PASS / FAIL |
| --- | --- | --- | --- | --- |
| 4 | Use PROJECT → CHANGE PROJECT to load the new project. No file, checksum or sample error appears. Select A01. | ______ | ______ | ______ |
| 5a | Flex 001 shows the kick filename in the AUDIO listing under SHA-256. Preview it and listen for the full kick. | ______ | ______ | ______ |
| 5b | Flex 002 shows the snare filename. Preview the full snare. | ______ | ______ | ______ |
| 5c | Flex 003 shows the hat filename. Preview the full hat. A click or silence on any slot is a failure. | ______ | ______ | ______ |
| 6a | Check A01 length 64 at 1×. Check each track on all four pages. Count keys from 1 on each page. | ______ | ______ | ______ |
| 6b | Track 1 kick LEDs on pages 1–4 light at 1, 3, 8, 11, 14. | ______ | ______ | ______ |
| 6c | Track 2 snare LEDs on pages 1–4 light at 5, 13, 15. | ______ | ______ | ______ |
| 6d | Track 3 hat LEDs on pages 1–4 light at 1, 3, 5, 7, 9, 11, 13, 15. | ______ | ______ | ______ |
| 7 | Confirm 165 BPM. Press PLAY and count exactly four bars (16 beats). Hear all three sounds. Check that step 1 returns immediately after step 64, then stop. | ______ | ______ | ______ |
| 8a | Wait for card activity to finish. Power-cycle the MKII. Check that the project loads without errors and A01 still plays with the same sounds, length and tempo. | ______ | ______ | ______ |
| 8b | Optional SAVE PROJECT on the spare card. Wait for the save to finish. Check for new `.strd` files and keep a separate private copy for comparison. Mark skipped if unused. | ______ | ______ | ______ |
