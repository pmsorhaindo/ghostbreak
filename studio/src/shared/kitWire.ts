/** Wire types for `kits.*` (docs/rpc.md, "Stored kits"). */

export type GenreKey = "dnb" | "jungle" | "techno" | "house";
export type Thumbs = "up" | "down";
export type KitCompare = "none" | "genre" | "all";

export interface GenreTargetInfo {
  genre: GenreKey;
  subgenre: string | null;
  label: string;
  description: string;
  style: string;
  bpm: number;
}

export interface GenreInfo extends GenreTargetInfo {
  subgenres: GenreTargetInfo[];
}

export interface KitGenresResult {
  genres: GenreInfo[];
}

export interface SampleSourceInfo {
  id: string;
  path: string;
  label: string;
  enabled: boolean;
  available: boolean;
}

export interface KitSourcesResult {
  roots: SampleSourceInfo[];
  /** Common library folders found on this machine that are not configured. */
  suggested: SampleSourceInfo[];
}

export interface SampleSourceInput {
  path: string;
  label?: string;
  enabled?: boolean;
}

export interface KitScanResult {
  roots: (SampleSourceInfo & { audio_files: number })[];
  one_shots: Record<string, number>;
  one_shot_total: number;
  rejected: Record<string, number>;
  measured: number;
  reused: number;
  remaining: number;
  complete: boolean;
}

/** The latest star or thumb rating of a kit. Exactly one of `stars` and `thumbs` is set. */
export interface KitRating {
  stars: number | null;
  thumbs: Thumbs | null;
  genre: GenreKey;
  subgenre: string | null;
  timestamp: string;
}

export interface KitSummary {
  kit_id: string;
  name: string;
  genre: GenreKey;
  subgenre: string | null;
  label: string;
  seed: number;
  created_at: string;
  /** Genre fit (0–100) when the kit was generated. */
  score: number;
  /** Learning revision it was generated with; 0 is folklore only. */
  revision: number;
  roles: string[];
  rating: KitRating | null;
}

export interface KitSample {
  /** Absolute path of the kit's own copy, or null when that copy is damaged. */
  path: string | null;
  relative_path: string;
  sha256: string;
  subrole: string | null;
  sample_rate: number;
  channels: number;
  bit_depth: number;
  frames: number;
  source: { root_id: string; root_label: string; path: string };
}

export interface RoleFieldFit {
  value: number;
  percentile: number;
  lo: number;
  hi: number;
  /** 0–1, unlike the scores. */
  fit: number;
}

export interface RoleFit {
  score: number | null;
  fields: Record<string, RoleFieldFit>;
}

export interface KitEvaluation {
  genre: GenreKey;
  subgenre: string | null;
  label: string;
  score: number;
  components: {
    role_fit: number;
    spectral_balance: number | null;
    envelope_punch: number | null;
    cohesion: number;
    /** Clarity: 100 means nothing masks. */
    masking: number;
  };
  roles: Record<string, RoleFit>;
  strengths: string[];
  warnings: string[];
}

export interface KitDetail extends KitSummary {
  folder: string;
  samples: Record<string, KitSample>;
  manifest: Record<string, unknown>;
  scores: Record<string, number>;
  evaluation: KitEvaluation;
  pad_leading: boolean;
}

export interface KitGetResult extends KitDetail {
  damaged_roles: string[];
}

export interface GeneratedKit extends KitDetail {
  /** The same request had already made this kit. */
  existing: boolean;
  /** Its damaged samples were copied again. */
  repaired: boolean;
}

export interface KitGenerateParams {
  genre: GenreKey;
  subgenre?: string | null;
  seed?: number;
  count?: number;
  name?: string;
  tempo?: number;
}

export interface KitGenerateResult {
  requested: number;
  count: number;
  kits: GeneratedKit[];
  /** Role → decay-gate factor it needed when the preset's own left nothing. */
  relaxed_gates: Record<string, number>;
}

export interface KitListParams {
  genre?: GenreKey;
  subgenre?: string | null;
  limit?: number;
  offset?: number;
}

export interface KitListResult {
  total: number;
  offset: number;
  limit: number;
  kits: KitSummary[];
  unreadable: string[];
}

export interface KitDeleteResult {
  deleted: true;
  kit_id: string;
}

export interface KitEvaluateParams {
  kit_id: string;
  genre?: GenreKey;
  subgenre?: string | null;
  compare?: KitCompare;
}

export interface GenreScore {
  genre: GenreKey;
  subgenre: string | null;
  label: string;
  score: number;
}

export interface KitEvaluateResult {
  kit_id: string;
  evaluation: KitEvaluation;
  /** What earlier ratings predict, or null before `kits.learn`. */
  preference: { genre: GenreKey; subgenre: string | null; revision: number; probability: number } | null;
  /** Best first. Absent with `compare: "none"`. */
  comparison?: GenreScore[];
}

export type KitRateParams = { kit_id: string } & (
  | { stars: number; thumbs?: undefined }
  | { thumbs: Thumbs; stars?: undefined }
);

export interface KitRateResult extends KitRating {
  recorded: true;
  kit_id: string;
  context: Record<string, unknown>;
  against: string | null;
  outcome: string | null;
}

export interface KitProgress {
  revision: number;
  kits: number;
  mean_fit: number;
  rated: number;
  mean_stars: number | null;
}

export interface KitLearnResult {
  updated: {
    genre: GenreKey;
    revision: number;
    changed: boolean;
    ratings: number;
    fits: {
      subgenre: string | null;
      sample_count: number;
      held_out_accuracy: number | null;
      lambda: number;
      top_weights: { feature: string; weight: number }[];
    }[];
  }[];
  ratings_total: number;
  corrupt_count: number;
  progress: Partial<Record<GenreKey, KitProgress[]>>;
}
