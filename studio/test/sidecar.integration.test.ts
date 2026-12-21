import { spawn } from "node:child_process";
import { mkdtempSync, existsSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { RpcCallError, RpcClient } from "../src/main/rpcClient";
import { resolveSidecarCommand } from "../src/main/sidecar";
import { audioUrlForPath, cacheWavName } from "../src/shared/protocol";
import type { LayoutComparison, SlicePlayback } from "../src/shared/wire";
import { KIT_PRESETS, manyHits } from "../src/renderer/presets";
import { buildComparisonModel } from "../src/renderer/layoutModel";
import { loadFixture } from "./helpers/fixtures";
import { realSidecarCommand } from "./helpers/sidecar";

// These tests drive the real Python sidecar, so they guard the wire contract in docs/rpc.md.
// CI sets GHOSTBREAK_REQUIRE_RPC=1 so a missing sidecar fails instead of skipping.
const command = realSidecarCommand();
if (command === null && process.env.GHOSTBREAK_REQUIRE_RPC === "1") {
  throw new Error("ghostbreak-rpc is required but was not found (pip install -e .)");
}
const suite = command === null ? describe.skip : describe;

const UPDATE = process.env.UPDATE_FIXTURES === "1";
const fixtureDir = join(__dirname, "fixtures");

const BREAK_KIT = KIT_PRESETS.find((p) => p.id === "break")!.kits;
const PARAMS = { guard_frames: 64 } as const;
const PREVIEW = { kit: { kind: "synthetic", family: "bright-clean", seed: 0 }, bits: 16, guard_frames: 64, zero_cross_window: 0 } as const;

suite("real ghostbreak-rpc sidecar", () => {
  let cache = "";
  let client: RpcClient;
  let child: ReturnType<typeof spawn>;

  beforeAll(() => {
    cache = mkdtempSync(join(tmpdir(), "gb-studio-"));
    const spec = resolveSidecarCommand({ GHOSTBREAK_RPC: command ?? undefined }, cache);
    child = spawn(spec.command, [...spec.args, "--quiet"], { stdio: ["pipe", "pipe", "inherit"] });
    client = new RpcClient({ stdin: child.stdin!, stdout: child.stdout! }, { timeoutMs: 60_000 });
  });

  afterAll(() => {
    client.close();
    child.kill();
    rmSync(cache, { recursive: true, force: true });
  });

  function expectFixture(name: string, value: unknown): void {
    const path = join(fixtureDir, name);
    if (UPDATE) writeFileSync(path, JSON.stringify(value, null, 1) + "\n");
    expect(
      value,
      `fixture ${name} is stale; run UPDATE_FIXTURES=1 npx vitest run test/sidecar.integration.test.ts`,
    ).toEqual(loadFixture(name));
  }

  it("kit.layout compare matches the checked-in break fixture", async () => {
    const result = await client.call<LayoutComparison>("kit.layout", { kits: BREAK_KIT, layout: "compare", ...PARAMS });
    expectFixture("compare-break.json", result);
  });

  it("kit.layout compare matches the oversized fixture and reports a chain split", async () => {
    const kits = [{ name: "big-pool", hits: manyHits(70) }];
    const result = await client.call<LayoutComparison>("kit.layout", { kits, layout: "compare", ...PARAMS });
    expectFixture("compare-oversized.json", result);
    expect(buildComparisonModel(result).splits[0]?.chains).toBe(2);
  });

  it("kit.chain_preview matches the fixture, with the path swapped for the cache name", async () => {
    const result = await client.call<SlicePlayback>("kit.chain_preview", PREVIEW);
    const name = cacheWavName(result.path);
    expect(name).toBe(`${result.wav_sha256}.wav`);
    expect(existsSync(result.path)).toBe(true);
    expect(audioUrlForPath(result.path)).toBe(`gb-audio://cache/${result.wav_sha256}.wav`);
    expectFixture("chain-preview.json", { ...result, path: `/cache/${name}` });
  });

  it("chain preview offsets equal kit.layout chain placements for the same frame counts", async () => {
    const preview = await client.call<SlicePlayback>("kit.chain_preview", PREVIEW);
    const hits = preview.slices.map((slice) => ({
      hit_id: slice.hit_id,
      frames: slice.frames,
      channels: preview.channels,
      sample_rate: preview.sample_rate,
      bits: preview.bit_depth,
      roles: [],
      path: null,
    }));
    const plan = await client.call<LayoutComparison>("kit.layout", {
      kits: [{ name: "preview", hits }],
      layout: "compare",
      guard_frames: preview.guard_frames,
    });
    const placements = plan.chain.slots[0]!.placements;
    expect(placements.map((p) => [p.start, p.end])).toEqual(preview.slices.map((s) => [s.start_frame, s.end_frame]));
    expect(plan.chain.slots[0]!.wav_bytes).toBe(preview.wav_bytes);
  });

  it("surfaces invalid params as an RpcCallError with detail", async () => {
    const error = await client.call("kit.layout", { kits: [] }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(RpcCallError);
    expect((error as RpcCallError).code).toBe(-32602);
    expect((error as RpcCallError).detail).toBeTruthy();
  });
});
