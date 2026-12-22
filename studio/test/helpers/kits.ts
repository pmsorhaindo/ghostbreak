import type {
  GenreInfo,
  GenreKey,
  KitEvaluateResult,
  KitEvaluation,
  KitGetResult,
  KitRating,
  KitSample,
  KitScanResult,
  KitSummary,
  SampleSourceInfo,
} from "../../src/shared/kitWire";
import type { RpcEnvelope } from "../../src/shared/protocol";
import { processPreview } from "./fixtures";

// Synthetic `kits.*` answers. kitSidecar.integration.test.ts checks their keys against the real sidecar.

export const kitId = (n: number) => n.toString(16).padStart(64, "0");

const target = (genre: GenreKey, subgenre: string | null, label: string, bpm: number) => ({
  genre,
  subgenre,
  label,
  description: `${label} drums.`,
  style: genre,
  bpm,
});

export const GENRES: GenreInfo[] = [
  { ...target("dnb", null, "Drum & bass", 172), subgenres: [target("dnb", "liquid", "Liquid", 174), target("dnb", "neurofunk", "Neurofunk", 174)] },
  { ...target("jungle", null, "Jungle", 165), subgenres: [target("jungle", "darkside", "Darkside", 160)] },
  { ...target("techno", null, "Techno", 132), subgenres: [target("techno", "peak_time", "Peak time", 136)] },
  { ...target("house", null, "House", 124), subgenres: [target("house", "deep", "Deep house", 122)] },
];

export function source(id: string, extra: Partial<SampleSourceInfo> = {}): SampleSourceInfo {
  return { id, path: `/samples/${id}`, label: id, enabled: true, available: true, ...extra };
}

export function scanResult(extra: Partial<KitScanResult> = {}): KitScanResult {
  return {
    roots: [{ ...source("packs"), audio_files: 40 }],
    one_shots: { hat: 10, kick: 8, perc: 6, snare: 9 },
    one_shot_total: 33,
    rejected: { loop_name: 4, unclassified: 3 },
    measured: 33,
    reused: 0,
    remaining: 0,
    complete: true,
    ...extra,
  };
}

export function sample(role: string, id = kitId(1)): KitSample {
  return {
    path: `/app/kits/${id}/samples/${role}.wav`,
    relative_path: `samples/${role}.wav`,
    sha256: "c".repeat(64),
    subrole: role === "perc" ? "clap" : null,
    sample_rate: 44100,
    channels: 1,
    bit_depth: 24,
    frames: 22050,
    source: { root_id: "packs", root_label: "Packs", path: `One Shots/${role}_01.wav` },
  };
}

export function evaluation(extra: Partial<KitEvaluation> = {}): KitEvaluation {
  const fields = {
    decay_20db_s: { value: 0.4, percentile: 95, lo: 5, hi: 35, fit: 0 },
    spectral_centroid_hz: { value: 900, percentile: 50, lo: 40, hi: 70, fit: 1 },
  };
  return {
    genre: "dnb",
    subgenre: "liquid",
    label: "Liquid",
    score: 81.5,
    components: { role_fit: 78.2, spectral_balance: 88, envelope_punch: null, cohesion: 90.1, masking: 88.4 },
    roles: {
      kick: { score: 91, fields },
      snare: { score: 42.5, fields },
      hat: { score: 77, fields },
      perc: { score: null, fields: {} },
      open_hat: { score: 66, fields },
    },
    strengths: ["kick: sits well in the Liquid range"],
    warnings: ["snare: decay is longer than Liquid wants (library percentile 95, target 5–35)"],
    ...extra,
  };
}

export function summary(n: number, extra: Partial<KitSummary> = {}): KitSummary {
  return {
    kit_id: kitId(n),
    name: `Kit ${n}`,
    genre: "dnb",
    subgenre: "liquid",
    label: "Liquid",
    seed: n,
    created_at: "2026-01-01T00:00:00.000000+00:00",
    score: 80 + n,
    revision: 0,
    roles: ["hat", "kick", "open_hat", "perc", "snare"],
    rating: null,
    ...extra,
  };
}

export function detail(kit: KitSummary, extra: Partial<KitGetResult> = {}): KitGetResult {
  return {
    ...kit,
    folder: `/app/kits/${kit.kit_id}`,
    samples: Object.fromEntries(kit.roles.map((role) => [role, sample(role, kit.kit_id)])),
    manifest: {},
    scores: { total: 1, style_fit: 1, cohesion: 0, pack_bonus: 0, masking: 0, preference: 0 },
    evaluation: evaluation({ genre: kit.genre, subgenre: kit.subgenre, label: kit.label }),
    pad_leading: false,
    damaged_roles: [],
    ...extra,
  };
}

type Handler = (params: Record<string, unknown>) => unknown;

export const rpcError = (code: number, message: string, detailText?: string): RpcEnvelope => ({
  ok: false,
  error: { code, message, ...(detailText ? { detail: detailText } : {}) },
});

/** An in-memory `kits.*` sidecar. `overrides` replace a method; one may return an envelope to fail. */
export function kitBackend(initial: KitSummary[] = [], overrides: Record<string, Handler> = {}) {
  const store = {
    kits: [...initial],
    unreadable: [] as string[],
    roots: [source("packs")],
    suggested: [source("splice", { label: "Splice" })],
    damaged: [] as string[],
    next: 100,
  };
  const find = (id: unknown) => store.kits.find((kit) => kit.kit_id === id);
  const methods: Record<string, Handler> = {
    "kits.genres": () => ({ genres: GENRES }),
    "kits.sources.list": () => ({ roots: store.roots, suggested: store.suggested }),
    "kits.sources.set": ({ roots }) => {
      store.roots = (roots as { path: string; label?: string; enabled?: boolean }[]).map((root) => {
        const name = root.path.split("/").pop()!;
        return source(name, { path: root.path, label: root.label ?? name, enabled: root.enabled ?? true });
      });
      store.suggested = store.suggested.filter((item) => !store.roots.some((root) => root.path === item.path));
      return { roots: store.roots, suggested: store.suggested };
    },
    "kits.sources.scan": () => scanResult(),
    "kits.generate": (params) => {
      const genre = GENRES.find((item) => item.genre === params.genre)!;
      const label = genre.subgenres.find((item) => item.subgenre === params.subgenre)?.label ?? genre.label;
      const made = Array.from({ length: params.count as number }, () =>
        summary(store.next++, { genre: genre.genre, subgenre: params.subgenre as string | null, label, seed: params.seed as number }),
      );
      store.kits.unshift(...made);
      return {
        requested: params.count,
        count: made.length,
        kits: made.map((kit) => {
          const { damaged_roles: _omit, ...rest } = detail(kit);
          return { ...rest, existing: false, repaired: false };
        }),
        relaxed_gates: {},
      };
    },
    "kits.list": ({ limit, offset }) => ({
      total: store.kits.length,
      offset,
      limit,
      kits: store.kits.slice(offset as number, (offset as number) + (limit as number)),
      unreadable: store.unreadable,
    }),
    "kits.get": ({ kit_id }) => {
      const kit = find(kit_id);
      if (!kit) return rpcError(-32005, "Kit not found", "no stored kit has this id");
      const result = detail(kit, { damaged_roles: store.damaged });
      for (const role of store.damaged) result.samples[role]!.path = null;
      return result;
    },
    "kits.delete": ({ kit_id }) => {
      if (!find(kit_id) && !store.unreadable.includes(kit_id as string)) return rpcError(-32005, "Kit not found");
      store.kits = store.kits.filter((kit) => kit.kit_id !== kit_id);
      store.unreadable = store.unreadable.filter((id) => id !== kit_id);
      return { deleted: true, kit_id };
    },
    "kits.evaluate": (params): KitEvaluateResult => {
      const kit = find(params.kit_id)!;
      const genre = (params.genre ?? kit.genre) as GenreKey;
      const subgenre = (params.genre ? params.subgenre : kit.subgenre) as string | null;
      const info = GENRES.flatMap((item) => [item, ...item.subgenres]).find((item) => item.genre === genre && item.subgenre === subgenre)!;
      return {
        kit_id: kit.kit_id,
        evaluation: evaluation({ genre, subgenre, label: info.label, score: params.genre ? 33.3 : 82.4 }),
        preference: { genre, subgenre, revision: 2, probability: 0.624 },
        comparison: [
          { genre: "dnb", subgenre: "liquid", label: "Liquid", score: 82.4 },
          { genre: "house", subgenre: null, label: "House", score: 33.3 },
        ],
      };
    },
    "kits.rate": ({ kit_id, stars, thumbs }) => {
      const kit = find(kit_id)!;
      const rating: KitRating = {
        stars: (stars as number) ?? null,
        thumbs: (thumbs as KitRating["thumbs"]) ?? null,
        genre: kit.genre,
        subgenre: kit.subgenre,
        timestamp: "2026-01-02T00:00:00+00:00",
      };
      store.kits = store.kits.map((item) => (item === kit ? { ...item, rating } : item));
      return { recorded: true, kit_id, ...rating, context: {}, against: null, outcome: null };
    },
    "kits.learn": () => ({
      updated: [{ genre: "dnb", revision: 1, changed: true, ratings: 1, fits: [] }],
      ratings_total: 1,
      corrupt_count: 0,
      progress: { dnb: [{ revision: 0, kits: 2, mean_fit: 81.2, rated: 1, mean_stars: 5 }] },
    }),
    "process.preview": () => ({ ...processPreview(), path: `/cache/${processPreview().sha256}.wav` }),
    ...overrides,
  };
  const handler = async (method: string, params: unknown): Promise<RpcEnvelope> => {
    const answer = await methods[method]?.((params ?? {}) as Record<string, unknown>);
    if (answer === undefined) return rpcError(-32601, "Method not found");
    return typeof answer === "object" && answer !== null && "ok" in answer ? (answer as RpcEnvelope) : { ok: true, result: answer };
  };
  return { store, handler };
}
