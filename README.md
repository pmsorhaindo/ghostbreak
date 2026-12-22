# Ghostbreak

Ghostbreak generates fresh drum breaks as Elektron Octatrack projects, as a rhythmic basis for tracks.

`ghostbreak-index "<pool>"` builds a [private one-shot index](docs/sample-index.md) from folder and file names, with optional label corrections.

The [Electron studio app](studio/README.md) (`studio/`) is a UI over the `ghostbreak-rpc` sidecar. It has a layout planner, slice playback, pattern rating, a sample-processing recipe editor, and a kit generator and library.

The sample importer writes 44.1 kHz copies into a set's `AUDIO` pool and leaves sources untouched. See [`docs/sample-import.md`](docs/sample-import.md). The milestone-1 project writer puts those copies on three Flex tracks in one 4-bar break. See [`docs/project-writer.md`](docs/project-writer.md).

## What it is meant to do

1. Find one-shot samples in a user's library.
2. Classify them (kick, snare, hi-hat, vocal, perc, synth, and so on).
3. Optionally process none, some or all of the hits. Processing includes 44.1 kHz band-limited resample copies, with dither when bit depth drops, and leading-silence padding for sub-tick alignment or P-center (perceived beat) tuning, only when a listening or null test shows it matters (see [padding vs micro-timing](docs/research/padding-vs-microtiming.md)).
4. Sequence them Octatrack-style, with parameter locks (p-locks) and micro-timing.
5. Write a full Octatrack project, with samples assigned to the correct tracks per pattern.
6. Rate the patterns so the system can learn and generate the next set to match.
7. Learn groove timing, pitch changes and similar traits from existing breaks.

## Rules

- Never modify, move or delete source samples. Work from copies only.
- Convert everything to 44.1 kHz. Conversions are copies only, using band-limited resampling, with dither when bit depth drops. The importer uses SciPy (`resample_poly`, BSD-3-Clause). python-soxr and libsoxr are not used. See the licence table in [`docs/sample-import.md`](docs/sample-import.md).
- The Octatrack writer is a clean-room MIT implementation. No GPL or AGPL dependencies, and no bundled Elektron or octapy factory templates.
- Hardware testing only on a spare CompactFlash (CF) card or a separate set, never on a live working card.
- Follow the source policy in [Decisions](#decisions) and #17. Never scan or read ot-tools / ot-tools-io source. For those crates, use only published docs.rs documentation pages (never `/src/`).
- Commercial break recordings are used only privately. They are never committed here and never used to train anything public.
- Product names are "inspired by" only. This project makes no brand claims.

## Workflow

Implementer: Grok Build on Grok 4.7. Reviewer: Google Neon / Antigravity. The implementer and reviewer come from different model families.

## Decisions

Recorded 8 Dec 2026 (Europe/Amsterdam), from Michael's answers.

- **Hardware target:** Elektron Octatrack MKII, OS 1.40C. Format facts are written for 1.40C. Facts documented only for other versions (for example the 1.40B file versions and `OS_VERSION` string in the format notes) are marked **unknown for 1.40C** until a hardware capture confirms them. See #15.
- **Test card (for now)** — Ghostbreak writes test projects **only** to `<card-folder>`, a dedicated local folder. Its sibling folders hold real backups and OS files. Ghostbreak and its tooling never read, write, move or rename them.
- **Format reference** — The writer defaults to the surveyed 1.40 string `OS_VERSION=R0173      1.40` (#15). The exact string and file version bytes are unknown for 1.40C. Check them with a SAVE PROJECT round trip on the MKII by comparing the saved files with the generated originals (#16).
- **Source policy:** only Elektron manuals, docs.rs documentation pages (never `/src/`), public writeups whose licence allows it, and hardware captures from Michael's unit. Details in #17.
- **Resampler:** sample-rate conversion to 44.1 kHz uses SciPy (BSD-3-Clause) or libsamplerate (BSD-2-Clause) only. python-soxr / libsoxr (LGPL-2.1-or-later) is excluded. See #27.
- **First milestone** — One 4-bar break at 165 BPM must load and play from the card on the MKII. The 64-step pattern uses the approved kick, snare and hat as the default samples on three Flex tracks, with no sample locks or micro-timing. See #18 for the acceptance check.
- **v0.1 is done when** Ghostbreak can generate a bank of breaks from Michael's Splice and Loopmasters one-shot samples, and the project loads and plays on the MKII (1.40C). Criteria are being made measurable in #28.
- **Samples and licences:** Splice and Loopmasters licence terms are not yet checked. Samples, generated audio and generated projects stay private and are never committed.
- **Timing facts used so far:** the micro-timing grid is 1/384 note (manual), so one 16th step is 24 ticks and a tick is 60 / (BPM x 96) seconds. The ±23-tick offset byte encoding is only partly published and stays unverified until captured on hardware (#19).
- **Open (unanswered)** — How will projects get from `<card-folder>` to the MKII? Where will pattern ratings happen? How will Michael check style accuracy for v0.1?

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

- [`ghostbreak-index`](docs/sample-index.md) builds a private one-shot index from folder and file names, with optional label overrides (#34).
- [`ghostbreak-features`](docs/sample-features.md) builds a private SHA-256 descriptor cache, one-shot gate and kit sub-roles from that index (#77).
- [Kit manifests, folklore presets and kit search](docs/kits.md) define a hashable kit id, style targets, a #64 variant adapter (#78) and a seeded beam-search kit solver (#79). They also cover genres and subgenres, the sample-source scanner and the app-data kit store (#147), and genre-fit evaluation with learning from kit ratings (#148).
- [`ghostbreak-rpc`](docs/rpc.md) is a JSON-RPC 2.0 sidecar over stdio (NDJSON) for the studio app, with `pattern.render`, `generate.bank`, `locks.registry`, `kit.layout` and `kit.chain_preview` (plan-only layouts and the read-only slice-playback contract, #106), the pattern rating and learning loop (`rating.*`, `prefs.*`, `generate.candidates`, #104), sample recipes (`process.preview`, `process.commit`, #105), stored kits (`kits.*`, #147, #148), the [pattern library](docs/pattern-library.md) with native fills, ratings and custom banks (`patterns.*`, `combo.*`, `banks.*`, #149, #150), loop analysis and groove templates (`reference.analyze`, `groove.*`, #108), and golden render fixtures (#100).
- [`ghostbreak-audition`](docs/audition.md) renders breaks offline, level-matches kit A/B pairs to −14 LUFS, and logs blind votes under `data/private/` (#80).
- [Kit-per-bank writer](docs/kit-banks-run-sheet.md) (`ghostbreak-banks --kits N`) copies the same breaks into banks 1..N, one kit per bank (#82).
- [Kit layout planner](docs/kit-layout.md) compares `one-slot-per-hit` (the default) with `layout="chain"` slot and RAM budgets. Plan only, nothing is written (#106 F3-C).
- [`generate_bank(seed)`](docs/break-generator.md) returns 16 distinct 4-bar breaks in memory by default (#37).
- [`ghostbreak-groove-mine`](docs/groove-mining.md) measures the timing, dynamics and texture of your own breaks and top loops, and pools them into anonymous groove templates for the generator and the bank writers (#108, #26).
- The [milestone-1 writer](docs/project-writer.md) (`ghostbreak-project`) uses the [sample importer](docs/sample-import.md) to copy three one-shots at 44.1 kHz and writes one 64-step break in a new set. Playback on the MKII with the updated Flex trim ends still needs confirmation.

See the [research notes](docs/research/) for background.

## Licence

MIT. Copyright (c) 2026 Michael Sorhaindo.
