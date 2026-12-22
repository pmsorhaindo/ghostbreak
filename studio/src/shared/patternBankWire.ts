/** Wire types for `patterns.*`, `combo.*`, `banks.*` and the `kits.*` calls the pattern bank view makes. */
import type { PatternDocument, PatternRenderResult, PatternScale } from "./wire.js";

export interface GenreInfo {
  genre: string;
  subgenre: string | null;
  label: string;
  description: string;
  style: string;
  bpm: number;
}

export interface GenreTreeResult {
  genres: (GenreInfo & { subgenres: GenreInfo[] })[];
}

export interface StoredKitSummary {
  kit_id: string;
  name: string;
  genre: string;
  subgenre: string | null;
  label: string;
  seed: number;
  created_at: string;
  /** Genre fit from 0 to 100 when the kit was generated. */
  score: number | null;
  revision: number;
  roles: string[];
  /** The latest `kits.rate` rating, which trains kit generation. Not the `combo.rate` stars. */
  rating: Record<string, unknown> | null;
}

export interface KitsListResult {
  total: number;
  offset: number;
  limit: number;
  kits: StoredKitSummary[];
  unreadable: string[];
}

export interface RatingStats {
  count: number;
  mean: number;
  latest: number;
  last_rated: string;
}

export interface StoredPatternSummary {
  pattern_id: string;
  name: string;
  family_id: string | null;
  variation_label: string | null;
  variation_role: string | null;
  bank_order_hint: number;
  genre: string | null;
  subgenre: string | null;
  fill: string | null;
  style: string;
  bpm: number;
  seed: number | null;
  created_at: string;
  rating: RatingStats | null;
  combo_rating: RatingStats | null;
}

export interface FamilyInfo {
  family_id: string;
  name: string;
  genre: string | null;
  subgenre: string | null;
  bpm: number;
  seed: number | null;
  count: number;
}

export interface StoredFamily extends FamilyInfo {
  created_at: string;
  mean_rating: number | null;
  patterns: StoredPatternSummary[];
}

export interface GenerateFamilyParams {
  genre: string;
  subgenre?: string;
  seed?: number;
  count?: number;
  name?: string;
  bpm?: number;
  groove_intensity?: number;
  /** A groove.list id. Needs groove_intensity. */
  groove_template?: string;
}

export interface GenerateFamilyResult {
  saved: boolean;
  family: FamilyInfo;
  patterns: PatternDocument[];
}

export type PatternSort = "newest" | "name" | "rating";

export interface PatternsListParams {
  genre?: string;
  family_id?: string;
  /** Makes `min_rating` and `sort: "rating"` use the rating of the pattern on this kit. */
  kit_id?: string;
  min_rating?: number;
  sort?: PatternSort;
}

/** `patterns.list` with the default `group: "family"`. */
export interface PatternsListResult {
  group: "family";
  total: number;
  unreadable: string[];
  families: StoredFamily[];
  ungrouped: StoredPatternSummary[];
}

export interface PatternAuditionParams {
  pattern_id: string;
  kit_id?: string;
  tempo?: number;
  scale?: PatternScale;
  fill_active?: boolean;
}

export type PatternAuditionResult = PatternRenderResult & { name: string };

export interface ComboRateParams {
  pattern_id?: string;
  kit_id?: string;
  pattern_rating?: number;
  kit_rating?: number;
  combo_rating?: number;
}

export interface ComboRateResult {
  recorded: number;
  pattern_id: string | null;
  kit_id: string | null;
  pattern: RatingStats | null;
  kit: RatingStats | null;
  combo: RatingStats | null;
}

export interface RankedRating extends RatingStats {
  pattern_id: string | null;
  kit_id: string | null;
}

export interface ComboRatingsResult {
  total: number;
  corrupt_count: number;
  patterns: RankedRating[];
  kits: RankedRating[];
  combos: RankedRating[];
}

/**
 * A bank's or slot's `groove`: a template from groove.list (default: each pattern's style),
 * an intensity from 0 to 1 (required here), and a seed.
 */
export interface GrooveParams {
  template?: string;
  intensity: number;
  seed?: number;
}

export interface BankPlanSlotParams {
  pattern_id: string;
  kit_id: string;
  /** Overrides the bank's groove for this slot. `null` keeps the stored pattern as it is. */
  groove?: GrooveParams | null;
}

export interface BankPlanParams {
  slots: BankPlanSlotParams[];
  bpm?: number;
  micro_timing?: boolean;
  /** Put on every slot that gives none of its own. */
  groove?: GrooveParams;
}

/** The groove a slot is written with, or null when it plays as stored with none. */
export interface BankPlanGroove {
  template: string | null;
  intensity: number | null;
  seed: number | null;
}

export interface BankPlanSlot {
  slot: string;
  pattern_id: string;
  name: string | null;
  family_id: string | null;
  variation_label: string | null;
  bpm_hint: number;
  groove: BankPlanGroove | null;
  kit_id: string;
  kit_name: string;
  trigs_written: number;
  fill_trigs: number;
  not_fill_trigs: number;
}

export interface BankPlanIssue {
  level: "error" | "warning" | "info";
  code: string;
  message: string;
  slots: string[];
}

export interface BankPlan {
  ready: boolean;
  bpm: number;
  micro_timing: boolean;
  pad_leading: false;
  slots: BankPlanSlot[];
  flex_slots: { slot: number; kit_id: string; file: string }[];
  flex_ram: { bytes_16bit: number; bytes_24bit: number; budget_bytes: number } | null;
  issues: BankPlanIssue[];
}

export interface BankBuildParams extends BankPlanParams {
  set_name: string;
  project_name: string;
}

export interface BankBuildResult {
  built: true;
  set_dir: string;
  project_dir: string;
  samples: number;
  bank_checksum: number;
  /** `passed` stays false while `parent`, a check done by hand, is pending. */
  preflight: {
    passed: boolean;
    listing: "passed" | "failed";
    project: "passed" | "failed";
    parent: "pending";
    files: number;
  };
  plan: BankPlan;
}
