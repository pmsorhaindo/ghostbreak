# Ghostbreak

Ghostbreak generates fresh drum breaks as Elektron Octatrack projects, as a rhythmic basis for tracks.

The sample importer writes 44.1 kHz copies into a set's `AUDIO` pool and leaves sources untouched. See [`docs/sample-import.md`](docs/sample-import.md). The milestone-1 project writer puts those copies on three Flex tracks in one 4-bar break. See [`docs/project-writer.md`](docs/project-writer.md).

## What it is meant to do

1. Find one-shot samples in a user's library.
2. Classify them (kick, snare, hi-hat, vocal, perc, synth, and so on).
3. Optionally process none, some or all of the hits. Processing includes 44.1 kHz band-limited resample copies, with dither when bit depth drops, and leading-silence padding where Octatrack micro-timing cannot place a hit exactly.
4. Sequence them Octatrack-style, with parameter locks (p-locks) and micro-timing.
5. Write a full Octatrack project, with samples assigned to the correct tracks per pattern.
6. Rate the patterns so the system can learn and generate the next set to match.
7. Learn groove timing, pitch changes and similar traits from existing breaks.

## Rules

- Never modify, move or delete source samples. Work from copies only.
- Convert everything to 44.1 kHz. Conversions are copies only, using band-limited resampling, with dither when bit depth drops. The importer uses SciPy (`resample_poly`, BSD-3-Clause). python-soxr and libsoxr are not used. See the licence table in [`docs/sample-import.md`](docs/sample-import.md).
- The Octatrack writer will be a clean-room MIT implementation. No GPL or AGPL dependencies, and no bundled Elektron or octapy factory templates.
- Hardware testing only on a spare CompactFlash (CF) card or a separate set, never on a live working card.
- The ot-tools / ot-tools-io author's policy forbids AI tools scanning that source. Only its published docs.rs documentation may be used.
- Commercial break recordings are used only privately. They are never committed here and never used to train anything public.
- Product names are "inspired by" only. This project makes no brand claims.

## Workflow

Implementer: Grok Build on Grok 4.7. Reviewer: Google Neon / Antigravity. The implementer and reviewer come from different model families.

## Milestone 1

One 4-bar break at 165 BPM. Flex slots 001, 002 and 003 are the kick, snare and hat. The writer reads only those three files and copies each into the new set's `AUDIO` folder as 44.1 kHz WAV. A file that is already 44.1 kHz, 16- or 24-bit PCM WAV is copied byte for byte. The same inputs produce byte-identical project, bank, markers and arrangement files.

The approved one-shots live under the pool's `AUDIO` folder:

```
ghostbreak-project <card-folder> --set <set> --project <project> \
  --kick '<pool>/AUDIO/Kicks/Techno/BD 909 Clean Long F 02.wav' \
  --snare '<pool>/AUDIO/Snares/Techno/Snare_Piccolo_II.wav' \
  --hat '<pool>/AUDIO/Hats/Closed/Techno/High Hat - Tight Dirt.wav'
```

After it loads, save the project on the MKII and copy it back. That save is the diff against this output.

## Status

Research notes are in [`docs/research/`](docs/research/). Sample import is implemented (`ghostbreak.samples`). The milestone-1 writer is implemented (`ghostbreak-project`, `ghostbreak.project.write_break`): one 64-step break at 165 BPM, velocity mapped onto an amp-volume p-lock that stays at or below 0 dB, micro-timing left at zero. It creates a new set folder in the card folder you pass and refuses a set folder that already exists.

Open questions before a generated project is written to a card:

- How does `<card-folder>` reach the MKII (a spare CompactFlash card, or another route)?
- Where will pattern ratings happen?

## Licence

MIT. Copyright (c) 2026 Michael Sorhaindo.
