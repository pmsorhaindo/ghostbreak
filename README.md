# Ghostbreak

Ghostbreak generates fresh drum breaks as Elektron Octatrack projects, as a rhythmic basis for tracks.

`ghostbreak-index "<pool>"` builds a [private one-shot index](docs/sample-index.md) from folder and file names, with optional label corrections.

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

## Decisions

Recorded 8 Dec 2026 (Europe/Amsterdam), from Michael's answers.

- **Hardware target:** Elektron Octatrack MKII, OS 1.40C. Format facts are written for 1.40C. Facts documented only for other versions (for example the 1.40B file versions and `OS_VERSION` string in the format notes) are marked **unknown for 1.40C** until a hardware capture confirms them. See #15.
- **Test card (for now):** `<card-folder>`, a local folder on Michael's Mac under `<card-folder>`. Ghostbreak writes **only** there. The other folders under `<card-folder>` hold real backups and OS files and are never read, written, moved or renamed by Ghostbreak or its tooling.
- **Format reference:** the writer copies `OS_VERSION` and file version bytes from a blank project that Michael creates on his own MKII. No Elektron or octapy template is bundled.
- **Source policy:** only Elektron manuals, docs.rs documentation pages (never `/src/`), public writeups whose licence allows it, and hardware captures from Michael's unit. Details in #17.
- **Resampler:** sample-rate conversion to 44.1 kHz uses SciPy (BSD-3-Clause) or libsamplerate (BSD-2-Clause) only. python-soxr / libsoxr (LGPL-2.1-or-later) is excluded. See #27.
- **First milestone:** one generated 4-bar break (one 64-step pattern, three tracks, track default samples, no sample locks, no micro-timing) that loads and plays from the card on the MKII. See #18 for the ordered plan and the exact acceptance check.
- **v0.1 is done when** Ghostbreak can generate a bank of breaks from Michael's Splice and Loopmasters one-shot samples, and the project loads and plays on the MKII (1.40C). Criteria are being made measurable in #28.
- **Samples and licences:** Splice and Loopmasters licence terms are not yet checked. Samples, generated audio and generated projects stay private and are never committed.
- **Timing facts used so far:** the micro-timing grid is 1/384 note (manual), so one 16th step is 24 ticks and a tick is 60 / (BPM x 96) seconds. The ±23-tick offset byte encoding is only partly published and stays unverified until captured on hardware (#19).
- **Open (unanswered):** will Michael create the blank 1.40C reference project; how `<card-folder>` reaches the MKII; tempo and which three one-shots for the first break; whether a three-track break with default samples is acceptable as the first proof; where pattern ratings happen; style-accuracy check for v0.1.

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
