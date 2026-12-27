# Agent guidelines

Instructions for coding agents (Claude Code, Codex, Antigravity, Grok, Cursor agents) working in this repository.
Read the Rules, Workflow and Decisions sections of [README.md](README.md) before starting work.

## What this is

Ghostbreak generates fresh drum breaks as Elektron Octatrack MKII (OS 1.40C) projects, as a rhythmic basis for
tracks. It indexes and classifies one-shot samples, optionally processes them, sequences them Octatrack-style with
parameter locks and micro-timing, writes Octatrack projects, and learns from pattern ratings and existing breaks.

## Layout

- `src/ghostbreak/`: the Python package.
  - `samples/`: indexing, features, conversion and import of one-shots.
  - `kits/`: kit manifests, folklore presets, solver and stored kits.
  - `appdata.py`: the app-data folder outside the repo (sample-source config, descriptor cache, stored kits
    and patterns, ratings, learned weights).
  - `generator/`, `patterns/`, `learning/`, `model/`: break generation, pattern documents, ratings and learning.
  - `groove/`, `onset/`, `pitch/`, `timbre/`, `envelope/`: analysis of timing, onsets and sound.
  - `project/`: Octatrack project, bank and set writers (clean-room MIT implementation).
  - `rpc/`: the `ghostbreak-rpc` JSON-RPC 2.0 sidecar over stdio (NDJSON).
  - `audition/`: offline renders, level-matched A/B pairs and blind votes.
- `studio/`: the Electron studio app, a thin UI over `ghostbreak-rpc`. All planning and audio building stay in Python.
- `schemas/`: JSON schemas (for example `pattern-document.v1.json`).
- `tests/`: pytest suite. Tests synthesise their own signals.
- `docs/`: feature docs and run sheets; `docs/research/` holds background notes.
- `data/private/`, `samples/`: private local data. Git ignores them.

## Checks

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest -vv  # one process; add e.g. "-n 4" for workers (CI uses every core)

cd studio
npm ci
npm run typecheck
npm run build
GHOSTBREAK_REQUIRE_RPC=1 npm test
```

CI (`.github/workflows/ci.yml`) runs the Python tests (Python 3.12) and the studio typecheck, build and tests
(Node 22). Python 3.11 or newer is required; the studio needs Node 22.12+, 24 or 26+. Never edit a check, test or
workflow just to make it pass.

## Invariants and hygiene

- **Keep private material out of the repo:** no private track names, pack names, artist names, file paths, source
  samples, commercial break recordings, generated audio or generated projects. Commercial break recordings are
  used only privately and never used to train anything public. Private indexes and groove templates live under
  `data/private/`; private caches, stored kits and patterns, ratings and learned weights live in the app-data
  folder outside the repo (`src/ghostbreak/appdata.py`, [docs/kits.md](docs/kits.md)). Never commit any of it, and
  never commit audio files (only synthetic fixtures under `tests/fixtures/` are allowed).
- Never modify, move or delete source samples. Work from copies only.
- Convert to 44.1 kHz with band-limited resampling (SciPy `resample_poly`, or libsamplerate), with dither when bit
  depth drops. No python-soxr or
  libsoxr (LGPL), and no GPL or AGPL dependencies. No bundled Elektron or octapy factory templates.
- Source policy: only Elektron manuals, docs.rs documentation pages (never `/src/`), public writeups whose licence
  allows it, and hardware captures from Michael's unit. Never scan or read ot-tools / ot-tools-io source.
- Hardware testing only on a spare CompactFlash card or a separate set, never on a live working card. Test
  projects go only to the dedicated test card folder; never read, write, move or rename its sibling folders.
- Don't quote or publish mined groove results without Michael's approval.
- Product names are "inspired by" only; make no brand claims.

## Review process

Every pull request is reviewed by a model from a different model family than the one that implemented it.

1. **Draft first.** Open the PR as a draft while iterating, and mark it ready for review when the work is done.
2. **Review.** The reviewer posts its findings on the PR and tags each one as blocking or a suggestion. Start every
   review body and comment with `Review by <model name>`. Check correctness, the privacy and licence rules above,
   that format claims are verified for OS 1.40C (or marked unknown), and that changes have tests of behaviour.
3. **Address.** The implementer resumes its previous session for the PR and answers every comment on the PR: what
   it changed (with the commit), or why it did not. Rerun the affected tests and push.
4. **Push back when it is right to.** Pushback is allowed and encouraged when it leads to more correct,
   maintainable work. The reviewer does one short re-review pass to confirm each comment is resolved or the
   pushback is accepted.
5. **Merge.** Michael decides merges. A PR may be auto-merged only under Michael's saved auto-merge rule: both
   models state on the PR that the change doesn't change the product's direction, meets the issue's expectations
   and is not a one-way door, and every CI check is green.
