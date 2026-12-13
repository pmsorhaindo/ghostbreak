# Project writer (milestone 1)

`ghostbreak-project` writes one new set into a card folder you pass in. It does not look up a home directory. The set folder must not already exist; an existing one is left untouched.

```
ghostbreak-project <card-folder> --set <set> --project <project> \
  --kick '<pool>/AUDIO/kick.wav' \
  --snare '<pool>/AUDIO/snare.wav' \
  --hat '<pool>/AUDIO/hat.wav'
```

That is also `python -m ghostbreak.project`. The default tempo is 165 BPM. `--os-version` replaces the `OS_VERSION` string. The default is the 1.40 reference value `R0173      1.40` (R0173, six spaces, `1.40`), because no surveyed project carries a 1.40C string.

Replace the example paths with the three one-shots. The writer reads only the files you pass. Each is copied into the new set's `AUDIO` folder as 44.1 kHz WAV, byte for byte when it is already 44.1 kHz PCM. A conversion uses a fixed dither seed, so a second run of the same inputs matches the first byte for byte, including `project.work`, every bank, `markers.work` and the arrangements. `PATH=` is `ImportedSample.project_path` (`../AUDIO/...`, forward slashes, spaces kept). Bank 1, pattern 1 is a 64-step break on Flex tracks 1–3 (slots 001–003). The other fifteen banks are empty at the same tempo. The project directory holds the 26 `.work` files and no `.strd`.

## What the break is

Four bars, the same 16-step cell on each page. The table is musical velocity, 0–127. Amp VOL is bipolar, and 64 is 0 dB, so each velocity is mapped with `(velocity * 64 + 63) // 127`. A velocity of 127 becomes amp VOL 64. Nothing in this break boosts past unity. Steps are 1-based. Bar 4 step 1 kicks at 127 instead of 120.

| Track | Steps in each bar | Velocity |
| --- | --- | --- |
| 1 kick | 1, 3, 8, 11, 14 | 120, 80, 110, 100, 70 |
| 2 snare | 5, 13, 15 | 127, 110, 48 |
| 3 hat | 1, 3, 5, 7, 9, 11, 13, 15 | 90, 55, 80, 48, 88, 52, 78, 44 |

No micro-timing, no sample locks, no conditional trigs, no other p-locks. Eight- and sixteen-bar patterns are not written.

## Fact-backed

These match the 1.40 files surveyed for this milestone (empty bank, Jam01 project text, blank markers, blank arrangement). A 120 BPM bank with no trigs is byte-identical to that empty bank. Tests compare the generated defaults against recorded SHA-256 digests. The checksums below are computed, not stored as constants in the writer.

- Bank: 636,113 bytes. Header `FORM` / `DPS1BANK`, version byte `0x17` at index 21. Checksum is the wrapping u16 sum of bytes from index 20, stored big-endian in the last two bytes, and it is not part of the sum.
- Sixteen patterns of 36,588 bytes from offset 22. Magic `PTRN`. Eight audio tracks of 2,338 bytes from pattern+8 (`TRAC`, track index at +8). Eight MIDI tracks of 2,233 bytes from pattern+18,712 (`MTRA`).
- Sample-trig mask at audio track+9, eight bytes. Step 1 is bit 0 of mask byte 7. Step 16 is bit 7 of byte 6. Step 64 is bit 7 of byte 0. Formula: byte `7 - (step-1)//8`, bit `(step-1) % 8`.
- P-lock area at audio track+98: 64 records of 32 bytes. `0xFF` means not locked. Amp VOL is byte 15 of the record (playback 0–5, LFO 6–11, amp ATK/HOLD/REL/VOL/BAL/XVOL at 12–17). The empty bank stores VOL `0x40` (64), which is 0 dB on a bipolar −64…+63 knob. Milestone 1 writes only that byte, mapped from musical velocity onto 0–64, and leaves bytes 30 and 31 at `0xFF` (no sample lock). The lock-trig mask at track+25 stays clear, which is how an ordinary p-locked sample trig is stored.
- Micro-timing is the last 128 bytes of the audio track (track+2210). They stay zero: offset 0, one hit, no condition.
- Empty pattern tail, the last 12 bytes: per-track multiplier `0x00`, per-track length 16 and scale `0x02` (`0x8EE1`/`0x8EE2`), Normal-mode length 16 and scale `0x02` (`0x8EE3`/`0x8EE4`), scale mode 0 at `0x8EE5`, then the big-endian tempo word at `0x8EEA`. 120 BPM is `0x0B40` (2880). The same length/scale pair is on each audio track at +89/+90 and each MIDI track at +49/+50. Part number at pattern `0x8EE7` stays 0. Four bars write 64 into both length bytes and leave both scale bytes at `0x02`.
- Eight parts of 6,331 bytes from file offset 585,430. Magic `PART`. Parts 4–7 repeat parts 0–3, including the part-index byte (0–3, not 4–7). Machine type is the byte at part+`0x2B` per track: 0 is Static in the empty bank. The five-byte slot record at part+`0x2D3` is static, flex, two zeros, pickup. Flex is slot−1. Pickup `0x80`–`0x87` is recorder buffers 1–8. Part names `ONE`, `TWO`, `THREE`, `FOUR` are 7-byte fields after five zero bytes, then the checksum.
- Markers: 207,000 bytes, `DPS1SAMP`, version 4. Arrangements: 11,336 bytes, `DPS1ARRA`, version 6. Their checksum is the wrapping u16 sum from byte 16.
- Each assigned Flex slot in `markers.work` has a `trim_end` equal to the frame count of its 44.1 kHz file in the set's `AUDIO` folder. Each frame includes all channels. The MKII loaded the original project with blank markers, but the samples only clicked because their playback ranges were empty. After reselecting the three samples and saving on the unit, a diff against the generated `markers.work` showed changes only to those three trim ends and the checksum. The writer leaves `trim_start`, loop points, slices and every other record field at zero, as the unit did. See [the record layout](research/octatrack_file_format.md#7-markerswork).
- Project text: CRLF, `VERSION=19`, no checksum. `TEMPOx24` and every sample `BPMx24` are BPM×24. Slots below 100 are `SLOT=001` style; recorder slots 129–136 stay three digits either way. Assigned one-shots use `TSMODE=0` (timestretch off) and `GAIN=48` (0 dB). Recorder slots keep the empty project's `TSMODE=2` and `GAIN=72`. `PATTERN_TEMPO_ENABLED=0`. Empty Jam01 at 120 BPM is reproduced when `selected_track=5`, which is the track that capture had selected. A new project starts at `TRACK=0`.

Tempo is written into all sixteen patterns of every bank. 165 BPM is `3960` / `0x0F78`.

## Checking the 1.40 references

`python -m pytest -vv tests/test_project.py::test_defaults_match_reference_digests` checks the four generated outputs against [the recorded SHA-256 hashes](../tests/reference_hashes.json) on every run, including CI. These hashes cover the surveyed 1.40 files. Byte equivalence for 1.40C is unknown.

For local checks, set `GHOSTBREAK_REFERENCE_DIR=<card-folder>` to a directory outside the repository containing symbolic links to the private files. Name each link exactly as its key in the JSON file, without an extension. The tests read each available reference, verify its hash and compare its bytes directly with the generated output. Missing links leave the generated hash check in place.

## Assumptions still open for hardware check #8

- A 1.40C unit accepts `OS_VERSION=R0173      1.40` and the unchanged file version bytes. `--os-version` is there so a captured 1.40C string can be stamped without another code change.
- Both length bytes at `0x40` and both scale bytes left at `0x02`, plus the per-track length bytes, are 64 steps at 1X on the unit. `0x02` meaning 1X follows the multiplier order, not a file that was edited on this card.
- Amp VOL at p-lock byte 15 is the level the sequencer plays, and 64 is what the ear hears as unity. The index follows the manual's amp page and the empty bank's `0x40` default. It is not a volume lock captured on this card.
- Leaving the track+25 mask clear is accepted when a sample trig also has a volume lock.
- Machine type 1 is Flex in this file. The empty bank's 0 bytes are Static. The 1 = Flex mapping was measured against 1.40C firmware notes, not by diffing a Flex bank saved from this card.
- The flex slot byte is slot−1, and writing the same machine and slot into all eight part copies (working and saved) is enough. The five tail bytes before the part names stay zero.
- Confirm that a freshly generated `.work`-only project with populated Flex trim ends and blank arrangements plays all four bars from the card without reselecting samples.
- `PATTERN_TEMPO_ENABLED=0` with both the project `TEMPOx24` and every pattern tempo word set to 3960 is how the unit shows 165. Per-pattern tempo was not switched on.

## Out of scope

Sample locks, conditional trigs, non-zero micro-timing, chains, and 8- or 16-bar patterns. No samples are committed. The private reference files used to check the empty bank are not in this repository.
