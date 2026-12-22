# MKII run sheet for A01–A16

Michael runs this extension of the [milestone-1 check](mkii-run-sheet.md)
on a **spare test card**. Keep the index, set, snapshots, checker output
and completed sheet private. Use a fresh sheet for each run.

## Before copying the set (steps 1–3)

From the repository root, use the [private index](sample-index.md) and
the same one-shot pool it describes. Choose WAV sources for this test.
Replace `<pool>` and `<card-folder>` below. The card folder must already
exist outside the pool. Pick a fresh set name and two new snapshot names
for each run. Stop if any command fails.

```sh
python -m ghostbreak.project.preflight "<card-folder>" --snapshot "<card-folder>/before.json"

python - <<'PY'
import json
from pathlib import Path

from ghostbreak.project.bankwrite import write_bank
from ghostbreak.samples.index import DEFAULT_INDEX

rows = json.loads(DEFAULT_INDEX.read_text(encoding="utf-8"))
write_bank(
    Path("<card-folder>"), "GHOST", "BREAKS", rows, Path("<pool>"),
    seed=39, count=16, bpm=165,
)
PY

python -m ghostbreak.project.preflight "<card-folder>" --snapshot "<card-folder>/after.json"
python -m ghostbreak.project.preflight "<card-folder>/GHOST" --patterns 16 \
  --parent-listing-before "<card-folder>/before.json" \
  --parent-listing-after "<card-folder>/after.json"
```

**Stop on any FAIL.** Keep the Flex filenames, trig LEDs and SHA-256
table from this run. The checker returns a nonzero exit code on failure.

### Custom banks

For a set from `banks.build` or `write_custom_bank`, take `before.json` before
building and `after.json` after it. Then check the set with `--custom`, its
pattern count and its tempo. Without `--custom`, a one-pattern set is compared
with the milestone break and fails.

```sh
python -m ghostbreak.project.preflight "<card-folder>/<set>" --custom \
  --patterns 1 --bpm 124 \
  --parent-listing-before "<card-folder>/before.json" \
  --parent-listing-after "<card-folder>/after.json"
```

### Results

| Step | Check before copying | Date | OS shown | PASS / FAIL |
| --- | --- | --- | --- | --- |
| 1 | AUDIO contains 44.1 kHz WAV copies. The project has 26 `.work` files and no `.strd`. | ______ | N/A | ______ |
| 2 | Headers, versions, checksums, project text, paths, trims, Flex assignments, trigs, locks, lengths, scales and tempo pass. | ______ | N/A | ______ |
| 3 | Both snapshots match. They compare names and metadata beside `<card-folder>` and cannot detect changes deeper inside sibling folders. | ______ | N/A | ______ |

## Load and preview (steps 4–5)

Copy only the checked set to the spare card. The [bank writer](bank-writer.md)
uses Blank01 on Modwerk 0.8.5 (`OS_VERSION=R0178  MW 0.8.5`). Record the
version the unit actually shows. Repeat on stock MKII OS 1.40C to verify
that target. Its exact project stamp and acceptance of the file versions,
scale, Flex and amp VOL settings remain unconfirmed.

All 16 patterns share **one kit** until Part switching is verified (#6, #8).
Match each filename to the checker's **Flex / WAV in AUDIO** list. Preview
the entire sound without reselecting it. A click, silence or wrong sound
fails the check. Mark 5d N/A if there is no percussion slot.

| Step | Check on the MKII | Date | OS shown | PASS / FAIL |
| --- | --- | --- | --- | --- |
| 4 | Use PROJECT → CHANGE PROJECT to load BREAKS from GHOST. No file, checksum or sample error appears. Select A01. | ______ | ______ | ______ |
| 5a | Flex 001 matches the listed filename and previews the kick. | ______ | ______ | ______ |
| 5b | Flex 002 matches the listed filename and previews the snare. | ______ | ______ | ______ |
| 5c | Flex 003 matches the listed filename and previews the hat. | ______ | ______ | ______ |
| 5d | If listed, Flex 004 matches the filename and previews the percussion. | ______ | ______ | ______ |

## Check each pattern twice (steps 6–8)

6. **Length and LEDs.** Select the pattern and confirm 64 steps at 1×.
   Check all audio tracks on pages 1–4 against its printed rows. Count
   keys 1–16 again on each page. A vertical bar separates pages. A dash
   means no LEDs on that page. Tracks with no row should be dark throughout.
7. **Play.** Confirm 165 BPM and press PLAY. Listen for the same kick
   (T1), snare (T2) and hat (T3) you previewed. Expect percussion only
   where T4 has trigs. Count exactly four bars (16 beats). Step 1 should
   follow step 64 immediately. Stop and record both results before moving on.
8. **Reload.** After all 16 first plays, stop and wait for card activity
   to finish. Power-cycle the MKII and reload the project. Record 8a below.
   Repeat steps 6 and 7 for **every** pattern and fill in the last column.
   Mark PASS there only if both checks still pass.

| Pattern | Style to listen for | Date | OS shown | 6 LEDs & length PASS / FAIL | 7 Playback PASS / FAIL | 8 After reload PASS / FAIL |
| --- | --- | --- | --- | --- | --- | --- |
| A01 | DnB | ______ | ______ | ______ | ______ | ______ |
| A02 | jungle | ______ | ______ | ______ | ______ | ______ |
| A03 | house | ______ | ______ | ______ | ______ | ______ |
| A04 | groovier techno | ______ | ______ | ______ | ______ | ______ |
| A05 | DnB | ______ | ______ | ______ | ______ | ______ |
| A06 | jungle | ______ | ______ | ______ | ______ | ______ |
| A07 | house | ______ | ______ | ______ | ______ | ______ |
| A08 | groovier techno | ______ | ______ | ______ | ______ | ______ |
| A09 | DnB | ______ | ______ | ______ | ______ | ______ |
| A10 | jungle | ______ | ______ | ______ | ______ | ______ |
| A11 | house | ______ | ______ | ______ | ______ | ______ |
| A12 | groovier techno | ______ | ______ | ______ | ______ | ______ |
| A13 | DnB | ______ | ______ | ______ | ______ | ______ |
| A14 | jungle | ______ | ______ | ______ | ______ | ______ |
| A15 | house | ______ | ______ | ______ | ______ | ______ |
| A16 | groovier techno | ______ | ______ | ______ | ______ | ______ |

| Step | Check across the bank | Date | OS shown | PASS / FAIL |
| --- | --- | --- | --- | --- |
| 8a | After the power cycle, BREAKS reloads without file, checksum or sample errors. | ______ | ______ | ______ |
| **Michael’s listening check (#28)** | Across A01–A16, do the breaks sound like the listed styles at the project tempo? Style accuracy is Michael’s call. | ______ | ______ | ______ |
| 8b | Optional SAVE PROJECT on the spare card. Wait for completion, check for new `.strd` files and keep a separate private copy for [comparison](roundtrip-diff.md). Mark skipped if unused. | ______ | ______ | ______ |

The LED rows describe the bank on disk. The checker verifies one amp VOL
lock in the [writer's range](project-writer.md) of 0–64 per sample trig
and no other locks. It cannot identify a different valid rhythm or an
in-range velocity change from the files alone. Record any mismatch by
pattern, track, page and key.
