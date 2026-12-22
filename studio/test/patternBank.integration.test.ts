import { spawn } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { createRpcHandler } from "../src/main/ipc";
import { RpcClient } from "../src/main/rpcClient";
import { resolveSidecarCommand } from "../src/main/sidecar";
import { StudioApi } from "../src/renderer/api";
import { auditionParams } from "../src/renderer/patternAudition";
import { PatternBankApi } from "../src/renderer/patternBankApi";
import { BankDraft } from "../src/renderer/patternBankModel";
import type { BankPlan, StoredKitSummary, StoredPatternSummary } from "../src/shared/patternBankWire";
import type { ProcessPreviewResult } from "../src/shared/wire";
import { FakeLibrary, storedFamily, storedKit } from "./helpers/fakeLibrary";
import { realSidecarCommand } from "./helpers/sidecar";

// Drives the real sidecar through the IPC handler and the renderer's own API wrappers. The kits come
// from synthetic one-shots in a temp folder, which is also the app-data folder and the test card.
const command = realSidecarCommand();
if (command === null && process.env.GHOSTBREAK_REQUIRE_RPC === "1") {
  throw new Error("ghostbreak-rpc is required but was not found (pip install -e .)");
}
const suite = command === null ? describe.skip : describe;

const VOICES = { kick: "Kicks", snare: "Snares", closed_hat: "Hats", open_hat: "Hats", clap: "Claps", rim: "Percussion" };

/** The keys at every level, with a list described by its first item. */
function shape(value: unknown): unknown {
  if (Array.isArray(value)) return value.length === 0 ? [] : [shape(value[0])];
  if (value === null || typeof value !== "object") return "value";
  return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b)).map(([key, child]) => [key, shape(child)]));
}

suite("pattern library against the real sidecar", () => {
  let root = "";
  let client: RpcClient;
  let child: ReturnType<typeof spawn>;
  let api: PatternBankApi;
  let kits: StoredKitSummary[] = [];
  let patterns: StoredPatternSummary[] = [];

  beforeAll(async () => {
    root = mkdtempSync(join(tmpdir(), "gb-bank-"));
    mkdirSync(join(root, "card"));
    const spec = resolveSidecarCommand({ GHOSTBREAK_RPC: command ?? undefined }, join(root, "cache"));
    child = spawn(spec.command, [...spec.args, "--app-data", join(root, "app"), "--test-card", join(root, "card"), "--quiet"], {
      stdio: ["pipe", "pipe", "inherit"],
    });
    client = new RpcClient({ stdin: child.stdin!, stdout: child.stdout! });
    const handler = createRpcHandler(() => client);
    api = new PatternBankApi(new StudioApi({ rpc: handler }));

    const samples = join(root, "library", "One Shots");
    for (const [role, folder] of Object.entries(VOICES)) {
      mkdirSync(join(samples, folder), { recursive: true });
      for (const family of ["dark-lofi", "bright-clean"]) {
        for (let seed = 0; seed < 3; seed++) {
          const { path } = await client.call<ProcessPreviewResult>("process.preview", { source: { kind: "synthetic", family, role, seed } });
          copyFileSync(path, join(samples, folder, `${role}_${family}_${seed}.wav`));
        }
      }
    }
    await client.call("kits.sources.set", { roots: [join(root, "library")] });
    await client.call("kits.sources.scan", {});
    await client.call("kits.generate", { genre: "dnb", seed: 1, count: 2 });
  }, 60_000);

  afterAll(() => {
    client.close();
    child.kill();
    rmSync(root, { recursive: true, force: true });
  });

  it("generates and lists a family and the stored kits", async () => {
    const tree = await api.genres();
    expect(tree.genres.map((genre) => genre.genre)).toContain("dnb");
    const made = await api.generateFamily({ genre: "dnb", subgenre: tree.genres[0]!.subgenres[0]!.subgenre!, seed: 3, count: 3, groove_intensity: 0 });
    expect(made.saved).toBe(true);
    const listed = await api.patterns({ sort: "newest", genre: "dnb" });
    patterns = listed.families[0]!.patterns;
    expect(patterns.map((item) => item.variation_label)).toEqual(["A", "B", "C"]);
    kits = (await api.kits()).kits;
    expect(kits).toHaveLength(2);
  });

  it("auditions on the kit's own samples, and FILL sounds different on both", async () => {
    const hashes = new Set<string>();
    for (const kitId of [kits[0]!.kit_id, null]) {
      for (const fill of [false, true]) {
        const result = await api.audition(auditionParams({ patternId: patterns[1]!.pattern_id, kitId, fill, scale: "1X" }));
        expect(result.kit_id).toBe(kitId);
        expect(existsSync(result.path)).toBe(true);
        hashes.add(result.sha256);
      }
    }
    expect(hashes.size).toBe(4);
  });

  it("keeps the three ratings apart and sorts by the one asked for", async () => {
    const [a, b] = patterns as [StoredPatternSummary, StoredPatternSummary];
    const kit_id = kits[0]!.kit_id;
    expect((await api.rate({ pattern_id: a.pattern_id, pattern_rating: 4 })).recorded).toBe(1);
    expect((await api.rate({ pattern_id: b.pattern_id, kit_id, pattern_rating: 1, kit_rating: 3, combo_rating: 5 })).recorded).toBe(3);
    const ids = async (params: object) => (await api.patterns({ sort: "rating", min_rating: 2, ...params })).families.flatMap((f) => f.patterns.map((item) => item.pattern_id));
    expect(await ids({})).toEqual([a.pattern_id]);
    expect(await ids({ kit_id })).toEqual([b.pattern_id]);
    expect((await api.ratings()).kits[0]).toMatchObject({ kit_id, mean: 3 });
  });

  it("answers with the keys the test double uses", async () => {
    const [real, other] = kits as [StoredKitSummary, StoredKitSummary];
    const fake = new FakeLibrary(storedFamily("F", 1, 3), [storedKit(1), storedKit(2)]);
    const [first] = fake.patterns as [StoredPatternSummary];
    const pair = { pattern_id: patterns[0]!.pattern_id, kit_id: real.kit_id };
    const fakePair = { pattern_id: first.pattern_id, kit_id: "kit-1" };
    const stars = { pattern_rating: 4, kit_rating: 4, combo_rating: 4 };
    const fakeCall = (method: string, params: unknown) => (fake.handle(method, params) as { result: unknown }).result;
    const same = async (method: string, realParams: unknown, fakeParams: unknown) =>
      expect(shape(fakeCall(method, fakeParams)), method).toEqual(shape(await client.call(method, realParams)));
    await same("combo.rate", { ...pair, ...stars }, { ...fakePair, ...stars });
    await same("combo.ratings", {}, {});
    await same("kits.genres", {}, {});
    await same("patterns.audition", pair, fakePair);
    // One slot on one kit reports only the FILL warning, whose shape stands for every issue.
    await same("banks.preview_plan", { slots: [pair] }, { slots: [fakePair] });
    // A grooved slot reports its groove; the plain one above reports null.
    const groove = { template: "dnb-liquid", intensity: 0.5, seed: 7 };
    await same("banks.preview_plan", { slots: [{ ...pair, groove }] }, { slots: [{ ...fakePair, groove }] });
    await same("banks.preview_plan", { slots: [pair], groove }, { slots: [fakePair], groove });
    const grooved = await client.call<BankPlan>("banks.preview_plan", { slots: [pair], groove });
    expect(grooved.slots[0]!.groove).toEqual(groove);
    expect(grooved.slots[0]!.pattern_id).toBe(pair.pattern_id);
    expect((await client.call<BankPlan>("banks.preview_plan", { slots: [{ ...pair, groove: null }], groove })).slots[0]!.groove).toBeNull();
    expect((await api.previewBank({ slots: [pair] })).slots[0]!.groove).toBeNull();
    const page = { limit: 500, offset: 0 };
    await same("kits.list", page, page);
    expect(other.kit_id).not.toBe(real.kit_id);
    // Ratings sit beside each listed pattern as null or statistics; compare unrated ones.
    const strip = (value: unknown) => JSON.parse(JSON.stringify(value, (key, child) => (key === "rating" || key === "combo_rating" ? null : child)));
    expect(shape(strip(fakeCall("patterns.list", {})))).toEqual(shape(strip(await client.call("patterns.list", {}))));
  });

  it("plans the bank in family order, whose order it then keeps, and writes it to the test card", async () => {
    const draft = new BankDraft();
    for (const [i, item] of [...patterns].reverse().entries()) {
      const kit = kits[i % 2]!;
      draft.add([{ patternId: item.pattern_id, name: item.name, familyId: item.family_id, label: item.variation_label, kitId: kit.kit_id, kitName: kit.name }]);
    }
    draft.setOptions({ bpm: 170, microTiming: false });
    const plan = await api.previewBank(draft.params());
    draft.adopt(plan);
    expect(draft.entries.map((item) => item.label)).toEqual(["A", "B", "C"]);
    expect(plan.ready).toBe(true);
    expect(plan.issues.map((issue) => issue.code)).toContain("families-grouped");
    // Adopting the plan's order is stable: planning it again moves nothing.
    const again = await api.previewBank(draft.params());
    expect(again.slots).toEqual(plan.slots);

    const built = await api.buildBank({ ...draft.params(), set_name: "STUDIO", project_name: "BANK" });
    expect(built.preflight).toMatchObject({ listing: "passed", project: "passed", parent: "pending", passed: false });
    expect(built.plan).toEqual(again);
    expect(existsSync(join(root, "card", "STUDIO", "BANK"))).toBe(true);
    await expect(api.buildBank({ ...draft.params(), set_name: "STUDIO", project_name: "BANK" })).rejects.toThrow("refusing to write into existing folder");
  });

  it("deletes a pattern, the rest of its family and a kit, and refuses to do it twice", async () => {
    const [first] = patterns as [StoredPatternSummary];
    expect(await api.deletePatterns({ pattern_id: first.pattern_id })).toEqual({ deleted: [first.pattern_id], count: 1 });
    expect((await api.deletePatterns({ family_id: first.family_id! })).count).toBe(2);
    expect((await api.patterns()).total).toBe(0);
    await expect(api.deletePatterns({ pattern_id: first.pattern_id })).rejects.toMatchObject({ code: -32006 });
    await api.deleteKit(kits[0]!.kit_id);
    expect((await api.kits()).kits.map((kit) => kit.kit_id)).toEqual([kits[1]!.kit_id]);
    await expect(api.deleteKit(kits[0]!.kit_id)).rejects.toMatchObject({ code: -32005 });
  });
});
