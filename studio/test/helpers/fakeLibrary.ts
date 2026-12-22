import type { RpcEnvelope } from "../../src/shared/protocol";
import type {
  BankPlan,
  BankPlanGroove,
  BankPlanParams,
  ComboRateParams,
  GenerateFamilyParams,
  GrooveParams,
  PatternAuditionParams,
  PatternsListParams,
  RankedRating,
  StoredKitSummary,
  StoredPatternSummary,
} from "../../src/shared/patternBankWire";

export const patternId = (n: number) => n.toString(16).padStart(64, "0");
export const kitId = (n: number) => `kit-${n}`;

export function storedKit(n: number, over: Partial<StoredKitSummary> = {}): StoredKitSummary {
  return {
    kit_id: kitId(n),
    name: `Kit ${n}`,
    genre: "dnb",
    subgenre: null,
    label: "Drum & bass",
    seed: n,
    created_at: "2026-01-01T00:00:00+00:00",
    score: 80 + n,
    revision: 0,
    roles: ["hat", "kick", "snare"],
    rating: null,
    ...over,
  };
}

/** `count` members of one family with ids from `first`. */
export function storedFamily(name: string, first: number, count: number, genre = "dnb"): StoredPatternSummary[] {
  return Array.from({ length: count }, (_, i) => ({
    pattern_id: patternId(first + i),
    name: `${name}_${"ABCDEFGH"[i]}`,
    family_id: `fam-${name}`,
    variation_label: "ABCDEFGH"[i]!,
    variation_role: "core",
    bank_order_hint: i,
    genre,
    subgenre: null,
    fill: "snare-roll",
    style: "DnB",
    bpm: 172,
    seed: 1,
    created_at: "2026-01-01T00:00:00+00:00",
    rating: null,
    combo_rating: null,
  }));
}

const ok = (result: unknown): RpcEnvelope => ({ ok: true, result });
const fail = (code: number, message: string, detail: string): RpcEnvelope => ({ ok: false, error: { code, message, detail } });

/**
 * The sidecar's library in memory. `sidecar.integration.test.ts` checks that its answers have the
 * same keys as the real ones.
 */
export class FakeLibrary {
  ratings: { target: string; pattern_id: string | null; kit_id: string | null; rating: number }[] = [];
  unreadablePatterns: string[] = [];
  unreadableKits: string[] = [];
  testCard = true;

  constructor(
    public patterns: StoredPatternSummary[] = [],
    public kits: StoredKitSummary[] = [],
  ) {}

  handle = (method: string, raw: unknown): RpcEnvelope => {
    const params = (raw ?? {}) as Record<string, unknown>;
    switch (method) {
      case "kits.genres":
        return ok({ genres: ["dnb", "house"].map((genre) => ({ ...genreInfo(genre, null), subgenres: [genreInfo(genre, `${genre}-sub`)] })) });
      case "kits.list": {
        const { limit, offset } = params as { limit: number; offset: number };
        return ok({ total: this.kits.length, offset, limit, kits: this.kits.slice(offset, offset + limit), unreadable: this.unreadableKits });
      }
      case "kits.delete": {
        const before = this.kits.length + this.unreadableKits.length;
        this.kits = this.kits.filter((kit) => kit.kit_id !== params.kit_id);
        this.unreadableKits = this.unreadableKits.filter((id) => id !== params.kit_id);
        if (this.kits.length + this.unreadableKits.length === before) return fail(-32005, "Kit not found", "no stored kit");
        return ok({ deleted: true, kit_id: params.kit_id });
      }
      case "patterns.generate_family": {
        const { genre, seed = 0, count = 4, name = `${genre}-${seed}` } = params as unknown as GenerateFamilyParams;
        const made = storedFamily(name, 1000 + seed * 10, count, genre);
        this.patterns = [...made, ...this.patterns];
        const family = { family_id: `fam-${name}`, name, genre, subgenre: null, bpm: 172, seed, count };
        return ok({ saved: true, family, patterns: made.map((item) => ({ id: item.pattern_id })) });
      }
      case "patterns.list":
        return ok(this.list(params as PatternsListParams));
      case "patterns.delete": {
        const gone = this.patterns
          .map((item) => (item.pattern_id === params.pattern_id || (params.family_id !== undefined && item.family_id === params.family_id) ? item.pattern_id : null))
          .concat(this.unreadablePatterns.filter((id) => id === params.pattern_id))
          .filter((id) => id !== null);
        if (gone.length === 0) return fail(-32006, "Pattern not found", "no stored pattern");
        this.patterns = this.patterns.filter((item) => !gone.includes(item.pattern_id));
        this.unreadablePatterns = this.unreadablePatterns.filter((id) => !gone.includes(id));
        return ok({ deleted: gone, count: gone.length });
      }
      case "patterns.audition":
        return ok(this.audition(params as unknown as PatternAuditionParams));
      case "combo.rate": {
        const given = params as ComboRateParams;
        const before = this.ratings.length;
        for (const target of ["pattern", "kit", "combo"] as const) {
          const rating = given[`${target}_rating`];
          if (rating === undefined) continue;
          this.ratings.push({
            target,
            rating,
            pattern_id: target === "kit" ? null : given.pattern_id!,
            kit_id: target === "pattern" ? null : given.kit_id!,
          });
        }
        const [pattern_id, kit_id] = [given.pattern_id ?? null, given.kit_id ?? null];
        return ok({
          recorded: this.ratings.length - before,
          pattern_id,
          kit_id,
          pattern: this.stats("pattern", pattern_id, null),
          kit: this.stats("kit", null, kit_id),
          combo: this.stats("combo", pattern_id, kit_id),
        });
      }
      case "combo.ratings":
        return ok({ total: this.ratings.length, corrupt_count: 0, patterns: this.ranked("pattern"), kits: this.ranked("kit"), combos: this.ranked("combo") });
      case "banks.preview_plan":
        return this.plan(params as unknown as BankPlanParams);
      case "banks.build": {
        if (!this.testCard) return fail(-32602, "Invalid params", "banks.build needs the server's --test-card setting");
        const plan = this.plan(params as unknown as BankPlanParams);
        if (!plan.ok) return plan;
        return ok({
          built: true,
          set_dir: `/card/${params.set_name}`,
          project_dir: `/card/${params.set_name}/${params.project_name}`,
          samples: 3,
          bank_checksum: 1,
          preflight: { passed: false, listing: "passed", project: "passed", parent: "pending", files: 9 },
          plan: plan.result,
        });
      }
      default:
        return fail(-32601, "Method not found", method);
    }
  };

  private stats(target: string, pattern: string | null, kit: string | null) {
    const found = this.ratings.filter((r) => r.target === target && r.pattern_id === pattern && r.kit_id === kit);
    if (found.length === 0) return null;
    return {
      count: found.length,
      mean: found.reduce((sum, r) => sum + r.rating, 0) / found.length,
      latest: found.at(-1)!.rating,
      last_rated: "2026-01-01T00:00:00+00:00",
    };
  }

  private ranked(target: string): RankedRating[] {
    const pairs = new Map(this.ratings.filter((r) => r.target === target).map((r) => [`${r.pattern_id}|${r.kit_id}`, r]));
    return [...pairs.values()].map((r) => ({ pattern_id: r.pattern_id, kit_id: r.kit_id, ...this.stats(target, r.pattern_id, r.kit_id)! }));
  }

  private list({ genre, family_id, kit_id, min_rating, sort }: PatternsListParams) {
    const score = (item: StoredPatternSummary) =>
      (kit_id === undefined ? this.stats("pattern", item.pattern_id, null) : this.stats("combo", item.pattern_id, kit_id))?.mean ?? null;
    const chosen = this.patterns.filter(
      (item) =>
        (genre === undefined || item.genre === genre) &&
        (family_id === undefined || item.family_id === family_id) &&
        (min_rating === undefined || (score(item) ?? 0) >= min_rating),
    );
    const mean = (rows: StoredPatternSummary[]) => {
      const values = rows.map(score).filter((value) => value !== null);
      return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
    };
    const families = [...new Set(chosen.map((item) => item.family_id).filter((id) => id !== null))].map((id) => {
      const patterns = chosen.filter((item) => item.family_id === id);
      const first = patterns[0]!;
      const { genre: g, subgenre, bpm, seed, created_at } = first;
      return { family_id: id, name: id.replace("fam-", ""), genre: g, subgenre, bpm, seed, created_at, count: patterns.length, mean_rating: mean(patterns), patterns };
    });
    if (sort === "rating") families.sort((a, b) => (b.mean_rating ?? 0) - (a.mean_rating ?? 0));
    if (sort === "name") families.sort((a, b) => a.name.localeCompare(b.name));
    return { group: "family", total: chosen.length, unreadable: this.unreadablePatterns, families, ungrouped: chosen.filter((item) => item.family_id === null) };
  }

  /** Each pattern, kit and FILL mode has its own WAV name, so a test can tell what was played. */
  private audition(params: PatternAuditionParams) {
    const fill = params.fill_active ? "f" : "0";
    const sha = `${params.pattern_id.slice(-8)}${fill}${(params.kit_id ?? "none").replace(/\D/g, "").padStart(3, "0")}`.padStart(64, "0");
    return {
      name: "x", path: `/cache/${sha}.wav`, sha256: sha, pattern_id: params.pattern_id, tempo: params.tempo ?? 172, scale: params.scale ?? "1X",
      frames: 441000, sample_rate: 44100, channels: 2, bit_depth: 24, duration_s: 10, rms: 0.1, peak: 0.9, render_version: 1,
      fill_active: params.fill_active ?? false, fill_last_bar: false, kit_id: params.kit_id ?? null,
    };
  }

  /** Keeps families adjacent in family order, like `arrange_entries`. */
  private plan(params: BankPlanParams): RpcEnvelope {
    const entries = [];
    for (const slot of params.slots) {
      const pattern = this.patterns.find((item) => item.pattern_id === slot.pattern_id);
      const kit = this.kits.find((item) => item.kit_id === slot.kit_id);
      if (pattern === undefined) return fail(-32006, "Pattern not found", "no stored pattern");
      if (kit === undefined) return fail(-32005, "Kit not found", `no stored kit ${slot.kit_id}`);
      entries.push({ pattern, kit, groove: plannedGroove(slot.groove === undefined ? params.groove : slot.groove) });
    }
    const blocks = new Map<string, typeof entries>();
    entries.forEach((entry, i) => {
      const key = entry.pattern.family_id ?? String(i);
      blocks.set(key, [...(blocks.get(key) ?? []), entry]);
    });
    const ordered = [...blocks.values()].flatMap((block) => block.sort((a, b) => a.pattern.bank_order_hint - b.pattern.bank_order_hint));
    const plan: BankPlan = {
      ready: true,
      bpm: params.bpm ?? 172,
      micro_timing: params.micro_timing ?? false,
      pad_leading: false,
      slots: ordered.map(({ pattern, kit, groove }, i) => ({
        slot: `A${String(i + 1).padStart(2, "0")}`,
        pattern_id: pattern.pattern_id,
        name: pattern.name,
        family_id: pattern.family_id,
        variation_label: pattern.variation_label,
        bpm_hint: pattern.bpm,
        groove,
        kit_id: kit.kit_id,
        kit_name: kit.name,
        trigs_written: 50,
        fill_trigs: 4,
        not_fill_trigs: 2,
      })),
      flex_slots: [{ slot: 1, kit_id: params.slots[0]!.kit_id, file: "kick.wav" }],
      flex_ram: { bytes_16bit: 1000, bytes_24bit: 2048, budget_bytes: 67108864 },
      issues: [{ level: "warning", code: "fill-conditions-not-written", message: "FILL trigs are left out", slots: ["A01"] }],
    };
    return ok(plan);
  }
}

/** Like the sidecar: null without a groove, else what the slot is written with. */
function plannedGroove(groove: GrooveParams | null | undefined): BankPlanGroove | null {
  if (!groove || !groove.intensity) return null;
  return { template: groove.template ?? "DnB", intensity: groove.intensity, seed: groove.seed ?? 0 };
}

function genreInfo(genre: string, subgenre: string | null) {
  return { genre, subgenre, label: subgenre ?? genre.toUpperCase(), description: "", style: genre, bpm: 172 };
}
