import type {
  GenreInfo,
  GenreKey,
  KitEvaluation,
  KitGenerateParams,
  KitGenerateResult,
  KitLearnResult,
  KitRating,
  KitSample,
  KitScanResult,
  KitSourcesResult,
  KitSummary,
  RoleFieldFit,
  SampleSourceInput,
} from "../shared/kitWire.js";

export const CORE_ROLES = ["kick", "snare", "hat", "perc"] as const;
export const MAX_KITS = 8;
export const MAX_NAME = 120;
const MAX_RANDOM_SEED = 1_000_000;

export type Parsed<T> = { ok: true; value: T } | { ok: false; error: string };

export function roleLabel(role: string): string {
  const text = role.replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Core roles in playing order, then variants by name. */
export function orderRoles(roles: Iterable<string>): string[] {
  const rank = (role: string) => {
    const index = (CORE_ROLES as readonly string[]).indexOf(role);
    return index < 0 ? CORE_ROLES.length : index;
  };
  return [...roles].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
}

export function scoreText(score: number | null): string {
  return score === null ? "—" : score.toFixed(1);
}

// ---------------------------------------------------------------------------
// Sources
// ---------------------------------------------------------------------------

export function sourceInputs(state: KitSourcesResult): SampleSourceInput[] {
  return state.roots.map(({ path, label, enabled }) => ({ path, label, enabled }));
}

/** The new full list for `kits.sources.set`. The sidecar decides whether the path itself is allowed. */
export function addSource(state: KitSourcesResult, path: string, label = ""): Parsed<SampleSourceInput[]> {
  const folder = path.trim();
  const name = label.trim();
  if (!folder) return { ok: false, error: "Enter or choose a folder first." };
  if (state.roots.some((root) => root.path === folder)) return { ok: false, error: "That folder is already in the list." };
  return { ok: true, value: [...sourceInputs(state), { path: folder, ...(name ? { label: name } : {}), enabled: true }] };
}

export function setSourceEnabled(state: KitSourcesResult, id: string, enabled: boolean): SampleSourceInput[] {
  return sourceInputs({ ...state, roots: state.roots.map((root) => (root.id === id ? { ...root, enabled } : root)) });
}

export function removeSource(state: KitSourcesResult, id: string): SampleSourceInput[] {
  return sourceInputs({ ...state, roots: state.roots.filter((root) => root.id !== id) });
}

/** Core roles without a single usable one-shot. A kit cannot be generated until each has one. */
export function missingRoles(scan: KitScanResult): string[] {
  return CORE_ROLES.filter((role) => !scan.one_shots[role]);
}

export function countsText(counts: Record<string, number>): string {
  const entries = Object.entries(counts).filter(([, count]) => count > 0);
  return entries.length ? entries.map(([name, count]) => `${name.replaceAll("_", " ")} ${count}`).join(", ") : "none";
}

// ---------------------------------------------------------------------------
// Generator
// ---------------------------------------------------------------------------

export interface GenerateForm {
  genre: string;
  /** "" is the parent genre. */
  subgenre: string;
  /** "" picks a random seed. */
  seed: string;
  count: string;
  name: string;
}

export function parseGenerateForm(
  form: GenerateForm,
  genres: GenreInfo[],
  random: () => number = Math.random,
): Parsed<KitGenerateParams> {
  const genre = genres.find((item) => item.genre === form.genre);
  if (!genre) return { ok: false, error: "Pick a genre." };
  const subgenre = form.subgenre || null;
  if (subgenre !== null && !genre.subgenres.some((item) => item.subgenre === subgenre)) {
    return { ok: false, error: `Pick a ${genre.label} subgenre.` };
  }
  const count = Number(form.count);
  if (!form.count.trim() || !Number.isInteger(count) || count < 1 || count > MAX_KITS) {
    return { ok: false, error: `Kits must be a whole number from 1 to ${MAX_KITS}.` };
  }
  // The sidecar's own default is always seed 0, which would keep returning the same kit.
  const seed = form.seed.trim() ? Number(form.seed) : Math.floor(random() * MAX_RANDOM_SEED);
  if (!Number.isSafeInteger(seed)) return { ok: false, error: "Seed must be a whole number." };
  const name = form.name.trim();
  if (name.length > MAX_NAME) return { ok: false, error: `Name must be at most ${MAX_NAME} characters.` };
  return { ok: true, value: { genre: genre.genre, subgenre, seed, count, ...(name ? { name } : {}) } };
}

/** What the user should know about a result beyond the kits themselves. */
export function generationNotes(result: KitGenerateResult): string[] {
  const notes: string[] = [];
  if (result.count < result.requested) {
    notes.push(`Your library could only make ${result.count} of ${result.requested} kits. Scan more one-shots for variety.`);
  }
  const existing = result.kits.filter((kit) => kit.existing).length;
  if (existing) notes.push(`${existing} already in the library: the same seed and library make the same kit.`);
  const repaired = result.kits.filter((kit) => kit.repaired).length;
  if (repaired) notes.push(`${repaired} had damaged samples, which were copied again.`);
  const relaxed = orderRoles(Object.keys(result.relaxed_gates));
  if (relaxed.length) {
    notes.push(`Longer decays were allowed for ${relaxed.map((role) => role.replaceAll("_", " ")).join(", ")}: no one-shot was short enough for this tempo.`);
  }
  return notes;
}

// ---------------------------------------------------------------------------
// Library
// ---------------------------------------------------------------------------

export const RATING_FILTERS = [
  { value: "any", label: "Any rating" },
  { value: "unrated", label: "Not rated" },
  { value: "rated", label: "Rated" },
  { value: "liked", label: "Liked (4+ stars or thumbs up)" },
  { value: "disliked", label: "Disliked (1–2 stars or thumbs down)" },
] as const;
export type RatingFilter = (typeof RATING_FILTERS)[number]["value"];

/** Subgenre filter value for kits made for the parent genre itself. No subgenre key looks like it. */
export const PARENT_ONLY = "(parent)";

export interface KitFilter {
  /** "" matches every genre. */
  genre: string;
  /** "" matches every subgenre. */
  subgenre: string;
  rating: RatingFilter;
}

export function filterKits(kits: KitSummary[], filter: KitFilter): KitSummary[] {
  return kits.filter(
    (kit) =>
      (!filter.genre || kit.genre === filter.genre) &&
      (!filter.subgenre || (filter.subgenre === PARENT_ONLY ? kit.subgenre === null : kit.subgenre === filter.subgenre)) &&
      matchesRating(kit.rating, filter.rating),
  );
}

function matchesRating(rating: KitRating | null, filter: RatingFilter): boolean {
  switch (filter) {
    case "any":
      return true;
    case "unrated":
      return rating === null;
    case "rated":
      return rating !== null;
    case "liked":
      return rating !== null && (rating.thumbs === "up" || (rating.stars ?? 0) >= 4);
    case "disliked":
      return rating !== null && (rating.thumbs === "down" || (rating.stars ?? 5) <= 2);
  }
}

export function ratingText(rating: KitRating | null): string {
  if (rating === null) return "Not rated";
  if (rating.stars !== null) return "★".repeat(rating.stars) + "☆".repeat(5 - rating.stars);
  return rating.thumbs === "up" ? "Thumbs up" : "Thumbs down";
}

export function learnSummary(result: KitLearnResult, genres: GenreInfo[]): string {
  const label = (key: GenreKey) => genres.find((item) => item.genre === key)?.label ?? key;
  const skipped = result.corrupt_count ? ` ${result.corrupt_count} unreadable ratings were skipped.` : "";
  if (!result.updated.length) return `No ratings to learn from yet. Rate some kits first.${skipped}`;
  const parts = result.updated.map(
    (item) => `${label(item.genre)} ${item.changed ? "updated to" : "unchanged at"} revision ${item.revision}`,
  );
  return `Learned from ${result.ratings_total} ratings: ${parts.join(", ")}.${skipped}`;
}

// ---------------------------------------------------------------------------
// Genre fit
// ---------------------------------------------------------------------------

export interface SlotRow {
  role: string;
  sample: KitSample;
  damaged: boolean;
  score: number | null;
  fields: [name: string, fit: RoleFieldFit][];
}

/** One row per kit slot, with what the evaluation says about it. */
export function slotRows(
  samples: Record<string, KitSample>,
  damaged: readonly string[],
  evaluation: KitEvaluation,
): SlotRow[] {
  return orderRoles(Object.keys(samples)).map((role) => {
    const sample = samples[role]!;
    const fit = evaluation.roles[role];
    return {
      role,
      sample,
      damaged: damaged.includes(role) || sample.path === null,
      score: fit?.score ?? null,
      fields: Object.entries(fit?.fields ?? {}),
    };
  });
}

export function componentRows(evaluation: KitEvaluation): { key: string; label: string; score: number | null; hint: string }[] {
  const c = evaluation.components;
  return [
    { key: "role_fit", label: "Role fit", score: c.role_fit, hint: "70% of the score. How well each hit suits the genre." },
    { key: "cohesion", label: "Cohesion", score: c.cohesion, hint: "15% of the score. How much the hits sound like one kit." },
    { key: "masking", label: "Clarity (masking)", score: c.masking, hint: "15% of the score. 100 means no hit masks another." },
    { key: "spectral_balance", label: "Spectral balance", score: c.spectral_balance, hint: "The tone part of role fit." },
    { key: "envelope_punch", label: "Envelope and punch", score: c.envelope_punch, hint: "The attack and decay part of role fit." },
  ];
}

const FIELD_LABELS: Record<string, string> = {
  spectral_centroid_hz: "Tone (centroid)",
  rolloff_95_hz: "Top end (rolloff)",
  bandwidth_ceiling_hz: "Bandwidth",
  band_sub: "Sub energy",
  band_body: "Low-mid body",
  band_mid: "Midrange",
  band_air: "Air",
  flatness_attack: "Attack noise",
  flatness_body: "Body noise",
  early_crest_db: "Attack punch",
  hit_loudness_db: "Level",
  decay_20db_s: "Decay",
  decay_40db_s: "Tail",
};

export function fieldLabel(name: string): string {
  return FIELD_LABELS[name] ?? name;
}

/** `genre` or `genre/subgenre`, for option values. */
export function targetKey(target: { genre: string; subgenre: string | null }): string {
  return target.subgenre === null ? target.genre : `${target.genre}/${target.subgenre}`;
}
