import { spawn } from "node:child_process";
import { mkdtempSync, existsSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { RpcCallError, RpcClient } from "../src/main/rpcClient";
import { resolveSidecarCommand } from "../src/main/sidecar";
import { audioUrlForPath, cacheWavName } from "../src/shared/protocol";
import type {
  GenerateCandidatesResult,
  LayoutComparison,
  PatternRenderResult,
  PreferencesResult,
  RatingPairResult,
  RatingSummary,
  SlicePlayback,
} from "../src/shared/wire";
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
const CANDIDATES = {
  seed: 7,
  count: 2,
  styles: ["jungle"],
  rank: false,
  groove: { intensity: 0.5 },
  preview: { tempo: 170, scale: "1X" },
} as const;
const PAIR = {
  seed: 7,
  pairs: 1,
  index: 0,
  blind_seed: 1,
  tempo: 170,
  scale: "1X",
  style: "jungle",
  groove_intensity: 0.5,
  session_id: "studio",
} as const;

function stripCachePaths(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(stripCachePaths);
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
      if (key === "path" && typeof child === "string") {
        const name = cacheWavName(child);
        out[key] = name ? `/cache/${name}` : child;
      } else {
        out[key] = stripCachePaths(child);
      }
    }
    return out;
  }
  return value;
}

/** Level-match LUFS can differ in the last bits across NumPy/SciPy builds. */
function stabilizeFloats(value: unknown): unknown {
  if (typeof value === "number" && Number.isFinite(value)) {
    return Math.round(value * 1e8) / 1e8;
  }
  if (Array.isArray(value)) return value.map(stabilizeFloats);
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
      out[key] = stabilizeFloats(child);
    }
    return out;
  }
  return value;
}

function fixturePayload(value: unknown): unknown {
  return stabilizeFloats(stripCachePaths(value));
}

suite("real ghostbreak-rpc sidecar", () => {
  let cache = "";
  let client: RpcClient;
  let child: ReturnType<typeof spawn>;

  beforeAll(() => {
    cache = mkdtempSync(join(tmpdir(), "gb-studio-"));
    const ratings = join(cache, "ratings.jsonl");
    const weights = join(cache, "weights.json");
    const spec = resolveSidecarCommand({ GHOSTBREAK_RPC: command ?? undefined }, cache);
    child = spawn(
      spec.command,
      [...spec.args, "--ratings", ratings, "--weights", weights, "--quiet"],
      { stdio: ["pipe", "pipe", "inherit"] },
    );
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

  it("prefs.get and rating.summary match the empty fixtures on a fresh sidecar", async () => {
    const prefs = await client.call<PreferencesResult>("prefs.get");
    expectFixture("prefs-unavailable.json", prefs);
    const summary = await client.call<RatingSummary>("rating.summary");
    expectFixture("rating-summary-empty.json", summary);
  });

  it("generate.candidates with preview matches the fixture and serves cache WAVs", async () => {
    const result = await client.call<GenerateCandidatesResult>("generate.candidates", CANDIDATES);
    expect(result.count).toBe(2);
    expect(result.ranked).toBe(false);
    const preview = result.candidates[0]!.preview!;
    const name = cacheWavName(preview.path);
    expect(name).toBe(`${preview.sha256}.wav`);
    expect(existsSync(preview.path)).toBe(true);
    expect(audioUrlForPath(preview.path)).toBe(`gb-audio://cache/${preview.sha256}.wav`);
    expectFixture("candidates-preview.json", fixturePayload(result));
  });

  it("pattern.render matches the fixture for a candidate pattern", async () => {
    const bank = await client.call<GenerateCandidatesResult>("generate.candidates", {
      ...CANDIDATES,
      preview: null,
    });
    const result = await client.call<PatternRenderResult>("pattern.render", {
      pattern: bank.candidates[0]!.pattern,
      tempo: 170,
      scale: "1X",
    });
    const name = cacheWavName(result.path);
    expect(name).toBe(`${result.sha256}.wav`);
    expect(existsSync(result.path)).toBe(true);
    expectFixture("pattern-render.json", fixturePayload(result));
  });

  it("rating.pair matches the fixture and rating.vote reveals the blind mapping", async () => {
    const pair = await client.call<RatingPairResult>("rating.pair", PAIR);
    expect(pair.blind).toBe(true);
    expect(cacheWavName(pair.first.path)).toBe(`${pair.first.sha256}.wav`);
    expect(cacheWavName(pair.second.path)).toBe(`${pair.second.sha256}.wav`);
    expect(existsSync(pair.first.path)).toBe(true);
    expectFixture("rating-pair.json", fixturePayload(pair));
    expect(pair.lufs.first).toBeCloseTo(pair.lufs.target, 6);
    expect(pair.lufs.second).toBeCloseTo(pair.lufs.target, 6);

    const vote = await client.call<{ recorded: boolean; revealed: Record<string, string>; winner_id: string | null }>(
      "rating.vote",
      { trial_id: pair.trial_id, vote: "1", tags: ["great"], notes: null },
    );
    expect(vote.recorded).toBe(true);
    expect(vote.revealed["1"]).toBeTruthy();
    expect(vote.winner_id).toBe(vote.revealed["1"]);

    const summary = await client.call<RatingSummary>("rating.summary");
    expect(summary.total).toBeGreaterThanOrEqual(1);
    expect(summary.votes["1"]).toBeGreaterThanOrEqual(1);
  });

  it("prefs.fit returns a preferences document without binary writers", async () => {
    const pair = await client.call<RatingPairResult>("rating.pair", { ...PAIR, blind_seed: 2 });
    await client.call("rating.vote", { trial_id: pair.trial_id, vote: "2", tags: [], notes: null });
    const prefs = await client.call<PreferencesResult>("prefs.fit", { save: true });
    expect(prefs.available).toBe(true);
    if (prefs.available) {
      expect(prefs.space).toBe("pattern");
      expect(prefs.source).toBe("fit");
      expect(Object.keys(prefs.weights).length).toBeGreaterThan(0);
      expect(Array.isArray(prefs.top_positive)).toBe(true);
    }
  });

  it("surfaces invalid params as an RpcCallError with detail", async () => {
    const error = await client.call("kit.layout", { kits: [] }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(RpcCallError);
    expect((error as RpcCallError).code).toBe(-32602);
    expect((error as RpcCallError).detail).toBeTruthy();
  });

  it("rejects Frontier 1 invalid params with -32602", async () => {
    const error = await client.call("generate.candidates", { count: 99 }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(RpcCallError);
    expect((error as RpcCallError).code).toBe(-32602);
  });
});
