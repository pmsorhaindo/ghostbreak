# Ghostbreak Studio

The Electron app for Ghostbreak. It is a thin UI: all planning and all audio
building (chain WAVs included) happen in the Python sidecar `ghostbreak-rpc`
([`docs/rpc.md`](../docs/rpc.md)). The app only sends JSON-RPC 2.0 requests over
NDJSON on stdio and draws the answers.

Views so far (#131, Frontier 3):

- **Layout planner** compares `one-slot-per-hit` (the default) with `chain`
  using `kit.layout`: Flex and Static slot counts, Flex RAM against the budget,
  WAV size, chain splits and warnings.
- **Slice playback** builds a chain preview with `kit.chain_preview` (the
  `ghostbreak.slice-playback` contract) and plays one slice or the whole chain
  from the returned frame offsets.

Octatrack binary marker writes (`markers.work` / `.ot`) remain gated until
hardware capture (#110 / #111). Both views are plan-only or read-only, and the
app says so.

## Run it

You need Node 20 or newer and Python 3.11 or newer.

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

The app passes `--cache-dir` itself (`<userData>/studio-cache`). Chain WAVs are
cached there under their SHA-256 and played through a `gb-audio://` protocol
that serves only `<sha256>.wav` files from that folder.

On a headless Linux box use `xvfb-run -a npm start -- --no-sandbox`.

## Test

```bash
npm test            # Vitest: unit, component (jsdom) and real-sidecar tests
npm run typecheck   # tsc over src and test
```

`test/sidecar.integration.test.ts` runs the real `ghostbreak-rpc`, so it needs
the Python install above. Without it the file is skipped, unless
`GHOSTBREAK_REQUIRE_RPC=1` is set (CI does). It compares live responses with
the fixtures in `test/fixtures/` and checks that the chain preview's slice
offsets equal `kit.layout`'s chain placements. If a Python change alters a
response, regenerate the fixtures:

```bash
UPDATE_FIXTURES=1 npx vitest run test/sidecar.integration.test.ts
```

## Layout

| Path | Role |
| --- | --- |
| `src/main/` | Electron main process: sidecar launcher, NDJSON `RpcClient`, IPC handler (allow-lists `kit.layout` and `kit.chain_preview`), audio protocol |
| `src/preload/` | `contextBridge` exposing `window.studio.rpc(method, params)` |
| `src/shared/` | Wire types (`wire.ts`) and IPC constants (`protocol.ts`) |
| `src/renderer/` | The UI. `app.ts` holds the view list; add a `StudioView` there |
| `test/` | Vitest tests and fixtures |

To add a view for #129 (pattern rating) or #130 (recipe editor), add its
methods to `ALLOWED_METHODS` in `src/shared/protocol.ts`, a typed wrapper in
`src/renderer/api.ts`, and a `StudioView` in `src/renderer/views/`. The two
tabs are already reserved in `src/renderer/app.ts`.
