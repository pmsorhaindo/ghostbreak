// @vitest-environment jsdom
import { spawn } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, unlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { serveAudioRequest } from "../src/main/audioProtocol";
import { createRpcHandler } from "../src/main/ipc";
import { RpcClient } from "../src/main/rpcClient";
import { resolveSidecarCommand } from "../src/main/sidecar";
import { StudioApi, StudioRpcError, fetchAudioBytes } from "../src/renderer/api";
import { mountApp } from "../src/renderer/app";
import { KIT_NOT_FOUND, KitApi } from "../src/renderer/kitApi";
import { WavPlayer } from "../src/renderer/player";
import { kitView } from "../src/renderer/views/kitView";
import type { GenreKey, KitDetail } from "../src/shared/kitWire";
import type { StudioBridge } from "../src/shared/protocol";
import type { ProcessPreviewResult } from "../src/shared/wire";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";
import { flush } from "./helpers/fakeBridge";
import { kitBackend, summary } from "./helpers/kits";
import { realSidecarCommand } from "./helpers/sidecar";

// The kit view and its RPC calls against the real Python sidecar, on a synthetic sample library.
// App-data and home are temporary folders, so nothing here sees the machine's own samples or kits.
const command = realSidecarCommand();
if (command === null && process.env.GHOSTBREAK_REQUIRE_RPC === "1") {
  throw new Error("ghostbreak-rpc is required but was not found (pip install -e .)");
}
const suite = command === null ? describe.skip : describe;

const VOICES = { kick: "Kicks", snare: "Snares", closed_hat: "Hats", open_hat: "Hats", clap: "Claps", rim: "Percussion" };
const LONG = 60_000;

/** Sorted keys at every level of a plain JSON value; lists are described by their first item. */
function shape(value: unknown): unknown {
  if (Array.isArray(value)) return value.length ? [shape(value[0])] : [];
  if (value === null || typeof value !== "object") return typeof value;
  return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([key, child]) => [key, shape(child)]));
}

function files(root: string): Record<string, string> {
  const names = readdirSync(root, { recursive: true, encoding: "utf8" }).filter((name) => statSync(join(root, name)).isFile());
  return Object.fromEntries(names.sort().map((name) => [name, `${statSync(join(root, name)).mtimeMs}:${readFileSync(join(root, name)).toString("base64")}`]));
}

suite("kits against the real ghostbreak-rpc sidecar", () => {
  let root = "";
  let library = "";
  let cache = "";
  let client: RpcClient;
  let child: ReturnType<typeof spawn>;
  let bridge: StudioBridge;
  let api: KitApi;

  beforeAll(async () => {
    root = mkdtempSync(join(tmpdir(), "gb-kits-"));
    library = join(root, "library");
    cache = join(root, "cache");
    mkdirSync(join(root, "home"));
    const spec = resolveSidecarCommand({ GHOSTBREAK_RPC: command ?? undefined }, cache);
    child = spawn(spec.command, [...spec.args, "--app-data", join(root, "app"), "--quiet"], {
      stdio: ["pipe", "pipe", "inherit"],
      env: { ...process.env, HOME: join(root, "home") },
    });
    client = new RpcClient({ stdin: child.stdin!, stdout: child.stdout! }, { timeoutMs: LONG });
    const handler = createRpcHandler(() => client);
    // What crosses Electron IPC is a structured clone.
    bridge = { rpc: async (method, params) => structuredClone(await handler(method, structuredClone(params))) };
    api = new KitApi(new StudioApi(bridge));

    for (const family of ["dark-lofi", "bright-clean"]) {
      for (const [role, folder] of Object.entries(VOICES)) {
        for (const seed of [0, 1, 2]) {
          const voice = await client.call<ProcessPreviewResult>("process.preview", { source: { kind: "synthetic", family, role, seed } });
          const target = join(library, family, "One Shots", folder);
          mkdirSync(target, { recursive: true });
          copyFileSync(voice.path, join(target, `${role}_0${seed}.wav`));
        }
      }
    }
  }, LONG);

  afterAll(() => {
    client.close();
    child.kill();
    rmSync(root, { recursive: true, force: true });
  });

  it("runs the whole workflow from the UI and leaves the source samples alone", async () => {
    const before = files(library);
    const audio = new FakeContext(fakeBuffer());
    const fetched: Response[] = [];
    const el = document.createElement("div");
    document.body.replaceChildren(el);
    mountApp(
      el,
      {
        api: new StudioApi(bridge),
        createPlayer: () => {
          throw new Error("unused");
        },
        createWavPlayer: () =>
          new WavPlayer(audio, (url) =>
            fetchAudioBytes(url, async (target) => {
              const response = await serveAudioRequest(target, cache);
              fetched.push(response);
              return response;
            }),
          ),
      },
      [kitView, { id: "other", title: "other", render: () => document.createElement("section") }],
    );
    const find = (id: string) => el.querySelector<HTMLInputElement>(`[data-testid="${id}"]`);
    const text = (id: string) => find(id)?.textContent ?? "";
    const until = (check: () => void) => expect.poll(() => (check(), true), { timeout: LONG }).toBe(true);
    const click = (id: string) => {
      const target = find(id);
      if (!target || target.disabled) throw new Error(`cannot click ${id}`);
      target.click();
    };
    const choose = (id: string, value: string) => {
      find(id)!.value = value;
      find(id)!.dispatchEvent(new Event("change"));
      expect(find(id)!.value).toBe(value);
    };

    await until(() => expect(find("kit-generate")!.disabled).toBe(false));
    await until(() => expect(find("source-add")!.disabled).toBe(false));
    click("kit-generate");
    await until(() => expect(text("generate-status")).toContain("scan them first"));

    find("source-path")!.value = library;
    click("source-add");
    await until(() => expect(text("source-table")).toContain(library));
    click("source-scan");
    await until(() => expect(text("source-status")).toBe("Scan complete."));
    expect(text("scan-summary")).toContain("Measured 36 new files, 0 left");

    choose("kit-genre", "house");
    choose("kit-subgenre", "deep");
    find("kit-seed")!.value = "3";
    click("kit-generate");
    await until(() => expect(text("generate-status")).toContain("from seed 3"));
    await until(() => expect(find("fit-comparison")).not.toBeNull());
    const { kits } = await api.listAll();
    const kit = kits[0]!;
    expect(kit).toMatchObject({ genre: "house", subgenre: "deep", seed: 3 });
    expect(Number(text("fit-score"))).toBe(kit.score);

    for (const role of kit.roles) {
      click(`audition-${role}`);
      await until(() => expect(find(`audition-${role}`)!.classList.contains("playing")).toBe(true));
    }
    expect(audio.sources).toHaveLength(kit.roles.length);
    expect(fetched.map((response) => response.status)).toEqual(kit.roles.map(() => 200));

    click("rate-5");
    await until(() => expect(text(`kit-rating-${kit.kit_id}`)).toBe("★★★★★"));
    click("kit-learn");
    await until(() => expect(text("learn-status")).toContain("House updated to revision 1"));

    click(`kit-delete-${kit.kit_id}`);
    click("kit-delete-confirm");
    await until(() => expect(text("library-status")).toContain("Deleted"));
    expect(existsSync(join(root, "app", "kits", kit.kit_id))).toBe(false);
    expect(find("detail-empty")).not.toBeNull();

    click("tab-other");
    await flush();
    expect(audio.closed).toBe(1);
    expect(audio.sources.every((source) => source.stopped)).toBe(true);
    expect(files(library)).toEqual(before);
  }, LONG);

  it("answers with the shapes the unit-test sidecar uses", async () => {
    const fake = kitBackend([summary(1)]);
    const fakeApi = new KitApi(new StudioApi({ rpc: fake.handler }));
    const strip = (detail: KitDetail) => {
      // Which roles, fields and texts there are depends on the samples; compare one of each.
      const { samples, manifest: _m, evaluation, rating: _r, ...rest } = detail;
      const { roles, strengths: _s, warnings: _w, components, ...fit } = evaluation;
      return { ...rest, sample: samples.kick, components: Object.keys(components).sort(), fit, field: Object.values(roles.kick!.fields)[0] };
    };

    const genres = await api.genres();
    expect(genres.map((item) => item.genre)).toEqual(["dnb", "jungle", "techno", "house"]);
    expect(shape(genres)).toEqual(shape(await fakeApi.genres()));
    expect(shape((await api.setSources([{ path: library, label: "Library", enabled: true }])).roots)).toEqual(shape((await fakeApi.sources()).roots));

    const { one_shots, rejected: _a, ...scan } = await api.scan();
    const { one_shots: _b, rejected: _c, ...fakeScan } = await fakeApi.scan();
    expect(Object.keys(one_shots).sort()).toEqual(["hat", "kick", "perc", "snare"]);
    expect(shape(scan)).toEqual(shape(fakeScan));

    const params = { genre: "dnb" as GenreKey, subgenre: "liquid", seed: 5, count: 1 };
    const made = await api.generate(params);
    const fakeMade = await fakeApi.generate(params);
    expect(Object.keys(made).sort()).toEqual(Object.keys(fakeMade).sort());
    expect(shape(strip(made.kits[0]!))).toEqual(shape(strip(fakeMade.kits[0]!)));
    expect((await api.generate(params)).kits[0]!.existing).toBe(true);

    const id = made.kits[0]!.kit_id;
    const fakeId = fakeMade.kits[0]!.kit_id;
    const rated = await api.rate({ kit_id: id, stars: 4 });
    expect(shape(rated)).toEqual(shape(await fakeApi.rate({ kit_id: fakeId, stars: 4 })));
    expect(await api.rate({ kit_id: id, thumbs: "up" })).toMatchObject({ stars: null, thumbs: "up" });
    expect((await api.listAll()).kits[0]!.rating).toMatchObject({ stars: null, thumbs: "up" });
    await api.rate({ kit_id: id, stars: 4 });
    expect(shape(await api.listAll())).toEqual(shape({ ...(await fakeApi.listAll()), unreadable: [] }));

    const learned = await api.learn();
    expect(Object.keys(learned).sort()).toEqual(Object.keys(await fakeApi.learn()).sort());
    expect(shape(learned.progress.dnb)).toEqual(shape((await fakeApi.learn()).progress.dnb));
    expect(learned.updated.find((item) => item.genre === "dnb")).toMatchObject({ revision: 1, changed: true });

    const real = await api.evaluate({ kit_id: id, genre: "techno", subgenre: null, compare: "all" });
    const mock = await fakeApi.evaluate({ kit_id: fakeId, genre: "techno", subgenre: null, compare: "all" });
    expect(real.evaluation).toMatchObject({ genre: "techno", subgenre: null });
    expect(real.comparison).toHaveLength(25);
    expect(Object.keys(real).sort()).toEqual(Object.keys(mock).sort());
    const own = await api.evaluate({ kit_id: id, compare: "all" });
    expect(shape(own.preference)).toEqual(shape((await fakeApi.evaluate({ kit_id: fakeId })).preference));
  }, LONG);

  it("reports a damaged slot without a path, and typed errors for missing kits", async () => {
    const made = (await api.generate({ genre: "techno", subgenre: null, seed: 1, count: 1 })).kits[0]!;
    unlinkSync(made.samples.kick!.path!);
    const damaged = await api.get(made.kit_id);
    expect(damaged.damaged_roles).toEqual(["kick"]);
    expect(damaged.samples.kick!.path).toBeNull();
    await api.delete(made.kit_id);
    const error = await api.get(made.kit_id).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(StudioRpcError);
    expect((error as StudioRpcError).code).toBe(KIT_NOT_FOUND);
  }, LONG);
});
