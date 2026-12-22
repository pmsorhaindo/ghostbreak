# MKII run sheet for kit-per-bank swaps (#82)

Fold these checks into the [#16 capture session](mkii-run-sheet.md)
rather than running a separate one. Use a **spare test card**. Keep the
index, set, snapshots and completed sheet private.

## What the writer does

`ghostbreak.project.kitbanks.write_kit_banks` (CLI `--kits N` on the
fresh-project writer) copies the same generated breaks into banks 1..N.
Bank *b* holds kit *b* as Flex defaults in all four working Parts and all
four saved Parts. Pattern Part bytes stay at Part 1. Lock-free kits use
only those Part defaults; ghost notes keep the existing amp VOL lock on
the same snare.

```sh
ghostbreak-banks "<card-folder>" --set GHOST --project BREAKS \
  --pool "<pool>" --seed 39 --kits 4 --count 16
```

Or from Python:

```python
from ghostbreak.project.bankwrite import write_bank

write_bank(
    "<card-folder>", "GHOST", "BREAKS", rows, "<pool>",
    seed=39, count=16, kits=4,
)
```

By default `--kits 1` matches the single-kit `write_bank` output byte for byte.
Add [`--prefer`](pattern-ratings.md#ghostbreak-banks---prefer) to rank breaks
with learned pattern weights before copying them across kits.

**CHAIN AFTER.** With the default CHAIN AFTER = PAT.LEN (manual §8.6.3,
VERIFIED), a bank switch starts only when the playing pattern ends. On
16-bar patterns that wait can be up to 16 bars. Michael accepted that
latency (13 Dec 2026); this writer does not change CHAIN AFTER.

Part saved/edited flag bytes `0x9B4AE`–`0x9B4B2` stay as the fresh writer
leaves them (meaning UNKNOWN, #62).

## Before copying (preflight)

```sh
python -m ghostbreak.project.preflight "<card-folder>" --snapshot "<card-folder>/before.json"
# write the set with --kits N
python -m ghostbreak.project.preflight "<card-folder>" --snapshot "<card-folder>/after.json"
python -m ghostbreak.project.preflight "<card-folder>/GHOST" --patterns 16 --banks N \
  --parent-listing-before "<card-folder>/before.json" \
  --parent-listing-after "<card-folder>/after.json"
```

Stop on any FAIL. Working and saved Parts must match in every populated
bank. Every sample lock must land in that bank's disjoint slot range.

## Hardware check (Michael, spare card, fold into #16)

| Step | Check on the MKII | Date | OS shown | PASS / FAIL |
| --- | --- | --- | --- | --- |
| K1 | Play A01 and switch to B01, then D01, mid-loop. Confirm the kit changes at the pattern end. | ______ | ______ | ______ |
| K2 | Try a 16-bar pattern and note the wait before the new kit starts. | ______ | ______ | ______ |
| K3 | Reload Part (`[FUNC]` + `[CUE]`, manual §10.2.3). Confirm each bank's kit stays. | ______ | ______ | ______ |
| K4 | SAVE PROJECT, then CHANGE PROJECT. Note free Flex RAM in the slot list. | ______ | ______ | ______ |
| K5 | Optional: with `--variants`, confirm locked hits follow the bank. Sample locks combined with amp VOL remain hardware-pending on MKII OS 1.40C (#64). | ______ | ______ | ______ |

Record Modwerk and stock 1.40C separately when both are tested.
