# Ghostbreak Studio

The Electron app for Ghostbreak. It is a thin UI: all planning and all audio
building (chain WAVs included) happen in the Python sidecar `ghostbreak-rpc`
([`docs/rpc.md`](../docs/rpc.md)). The app only sends JSON-RPC 2.0 requests over
NDJSON on stdio and draws the answers.

Views so far:

- **Layout planner** (#131, Frontier 3) compares `one-slot-per-hit` (the default)
  with `chain` using `kit.layout`: Flex and Static slot counts, Flex RAM against
  the budget, WAV size, chain splits and warnings.
- **Slice playback** (#131, Frontier 3) builds a chain preview with
  `kit.chain_preview` (the `ghostbreak.slice-playback` contract) and plays one
  slice or the whole chain from the returned frame offsets.
- **Pattern rating & audition** (#129, Frontier 1) generates candidates with
  `generate.candidates`, renders audition WAVs with `pattern.render` (including
  the 8-track kit), runs blind A/B trials via `rating.pair` / `rating.vote`, and
  shows preference / learned-weight summaries from `prefs.*` and
  `rating.summary`. All DSP and Bradley–Terry maths stay in Python.
- **Sample-processing recipe editor** (#130, Frontier 5) builds a
  `ghostbreak.recipe` v1 document (hpf / lpf / gain / gate / transient /
  pitch_resample / opt-in `pad_leading`), live-auditions before/after via
  `process.preview` over `gb-audio://`, and commits into a set `AUDIO` pool with
  `process.commit`. Recipe presets and `KitFlags.recipe` JSON load into the
  builder; DSP stays in Python. `pad_leading` remains off by default
  ([padding-policy.md](../docs/padding-policy.md)).
- **Kits** (#151) configures and scans your sample folders (`kits.sources.*`,
  read-only), generates kits per genre and subgenre (`kits.generate`), shows
  genre fit per slot (`kits.evaluate`), plays each one-shot, and keeps a library
  to filter, rate, learn from and delete (`kits.list`, `kits.rate`,
  `kits.learn`, `kits.delete`). Kits live in the sidecar's
  [app-data folder](../docs/kits.md#app-data-147). One-shots play through a
  `process.preview` cache WAV without a recipe, so AIFF samples work too.
- **Pattern & kit library** (#152) lists stored pattern families next to the kits
  in app data and generates new families (`patterns.*`, `kits.*`). Any pattern
  plays on any kit's own one-shots; the FILL toggle and the kit can change while
  it plays, at the same position. Patterns, kits and pairs get separate star
  ratings (`combo.*`), which filter and sort both lists. Up to 16 patterns become
  slots A01 to A16 of a custom bank (`banks.*`), and unwanted patterns, families
  and kits can be deleted after a confirmation. See
  [pattern-library.md](../docs/pattern-library.md).

Octatrack binary marker writes (`markers.work` / `.ot`) remain gated until
hardware capture (#110 / #111). Layout and slice playback are plan-only or
read-only; pattern rating only appends the private ratings log and writes the
weights JSON; the recipe editor only caches preview WAVs and (on commit) writes
one pool file with `ProcessingRecord` provenance. Exporting a custom bank writes a
new set on the test card, without trig conditions until #110. The app says so.

## Run it

You need Node 22.12+, 24 or 26+ (Vitest does not support 23 or 25) and Python 3.11 or newer.

```bash
# from the repo root: the sidecar
python3 -m pip install -e ".[dev]"

# then the app
cd studio
npm install
npm start
```

`npm start` builds the TypeScript and opens the window. The app launches
`ghostbreak-rpc` itself. If it is not on your `PATH` (for example it lives in a
virtualenv), point the app at it:

```bash
GHOSTBREAK_RPC=/path/to/.venv/bin/ghostbreak-rpc npm start
GHOSTBREAK_RPC="python3 -m ghostbreak.rpc" npm start
```

Exporting a custom bank needs a test card folder. The sidecar writes nowhere
else, and refuses to export without one:

```bash
GHOSTBREAK_TEST_CARD=/path/to/test-card npm start
```

`GHOSTBREAK_APP_DATA` points the library at another folder than the default.

The app passes `--cache-dir` itself (`<userData>/studio-cache`). Cached WAVs are
stored there under their SHA-256 and played through a `gb-audio://` protocol
that serves only regular `<sha256>.wav` files from that folder (no symlinks) and
answers 404 when one is missing.

On a headless Linux box use `xvfb-run -a npm start -- --no-sandbox`.

## Test

```bash
npm test            # Vitest: unit, component (jsdom) and real-sidecar tests
npm run typecheck   # tsc over src and test
```

`test/sidecar.integration.test.ts`, `test/kitSidecar.integration.test.ts` and
`test/patternBank.integration.test.ts` run the real `ghostbreak-rpc`, so they need
the Python install above. The kit and pattern bank tests use synthetic samples and
temporary app-data folders. Without the sidecar all three are skipped, unless
`GHOSTBREAK_REQUIRE_RPC=1` is set (CI does). The first compares live responses with
the fixtures in `test/fixtures/` and checks that the chain preview's slice
offsets equal `kit.layout`'s chain placements. If a Python change alters a
response, regenerate the fixtures:

```bash
UPDATE_FIXTURES=1 npx vitest run test/sidecar.integration.test.ts
```

## Layout

| Path | Role |
| --- | --- |
| `src/main/` | Electron main process: sidecar launcher, NDJSON `RpcClient`, IPC handler (allow-lists the studio methods), audio protocol |
| `src/preload/` | `contextBridge` exposing `window.studio.rpc(method, params)` and `pickFolder()` |
| `src/shared/` | Wire types (`wire.ts`) and IPC constants (`protocol.ts`) |
| `src/renderer/` | The UI. `app.ts` holds the view list; add a `StudioView` there |
| `test/` | Vitest tests and fixtures |

To add another view, allow-list its RPC methods in `src/shared/protocol.ts`, add
typed wrappers in `src/renderer/api.ts`, and register a `StudioView` in
`src/renderer/app.ts`.
