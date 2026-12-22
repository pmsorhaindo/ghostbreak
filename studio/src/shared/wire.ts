export type LayoutName = "one-slot-per-hit" | "chain";
export type SlotType = "flex" | "static";
export type Severity = "info" | "warning" | "error";

export interface HitSpec {
  hit_id: string;
  frames: number;
  channels: 1 | 2;
  sample_rate: number;
  bits: 16 | 24;
  roles: string[];
  path: string | null;
}

export interface KitSpec {
  name: string;
  hits: HitSpec[];
}

export interface KitLayoutParams {
  kits: KitSpec[];
  layout?: LayoutName | "compare";
  slot_type?: SlotType;
  guard_frames?: number;
  max_slices?: number;
  flex_ram_budget_mb?: number;
  flex_ram_margin?: number;
}

export interface LayoutIssue {
  code: string;
  severity: Severity;
  message: string;
  kit_index: number | null;
}

export interface Placement {
  hit_id: string;
  slice_index: number;
  start: number;
  end: number;
}

export interface PlannedSlot {
  slot: number;
  kit_index: number;
  slot_type: SlotType;
  sample_rate: number;
  channels: number;
  bits: number;
  hit_ids: string[];
  frames: number;
  guard_frames: number;
  wav_bytes: number;
  ram_bytes_16bit: number;
  ram_bytes_24bit: number;
  placements: Placement[];
}

export interface RamReport {
  budget_bytes: number;
  usable_bytes: number;
  margin: number;
  bytes_16bit: number;
  bytes_24bit: number;
  fits_16bit: boolean;
  fits_24bit: boolean;
}

export interface KitBudget {
  kit_index: number;
  name: string;
  hit_count: number;
  slots: number;
  chains: number;
  frames: number;
  slot_start: number;
  slot_end: number;
  ram_bytes_16bit: number;
  ram_bytes_24bit: number;
}

export interface SlotBudget {
  layout: LayoutName;
  slot_type: SlotType;
  slot_limit: number;
  slots_used: number;
  slots_over: number;
  flex_slots_used: number;
  flex_slots_free: number;
  static_slots_used: number;
  static_slots_free: number;
  chain_count: number;
  slices_per_chain: number[];
  hit_count: number;
  kit_count: number;
  total_frames: number;
  guard_frames_total: number;
  wav_bytes_total: number;
  ram: RamReport;
  fits_slots: boolean;
  fits: boolean;
  kits: KitBudget[];
}

export interface LayoutPlan {
  schema: "ghostbreak.kit-layout";
  version: number;
  layout: LayoutName;
  slot_type: SlotType;
  guard_frames: number;
  max_slices: number;
  flex_ram_budget_mb: number;
  flex_ram_margin: number;
  kits: KitSpec[];
  slots: PlannedSlot[];
  issues: LayoutIssue[];
  budget: SlotBudget;
}

export interface LayoutComparison {
  schema: "ghostbreak.kit-layout-comparison";
  version: number;
  one_slot_per_hit: LayoutPlan;
  chain: LayoutPlan;
  slots_saved: number;
  ram_delta_16bit: number;
  ram_delta_24bit: number;
}

export interface SyntheticKitSpec {
  kind: "synthetic";
  family?: string;
  seed?: number;
  tracks?: Record<string, string>;
}

export interface ChainPreviewParams {
  kit?: SyntheticKitSpec | null;
  bits?: 16 | 24;
  guard_frames?: number;
  zero_cross_window?: number;
}

export interface PlaybackSlice {
  index: number;
  hit_id: string;
  role: string;
  start_frame: number;
  end_frame: number;
  frames: number;
  loop_frame: number | null;
  start_s: number;
  duration_s: number;
}

export interface SlicePlayback {
  schema: "ghostbreak.slice-playback";
  version: number;
  read_only: true;
  path: string;
  wav_sha256: string;
  wav_bytes: number;
  manifest_id: string;
  sample_rate: number;
  channels: number;
  bit_depth: number;
  total_frames: number;
  duration_s: number;
  guard_frames: number;
  slice_count: number;
  slices: PlaybackSlice[];
  manifest: Record<string, unknown>;
}

/** PatternDocument v1. Round-tripped as-is to ``rating.pair``. */
export type PatternDocument = {
  schema: string;
  id: string;
  style: string;
  bpm_hint: number;
  length: number;
  [key: string]: unknown;
};

export type PatternScale = "1X" | "1/2X" | "1/4X";
export type RatingVote = "1" | "2" | "t" | "x";
export type RatingTag =
  | "too-busy"
  | "too-sparse"
  | "stiff"
  | "sloppy"
  | "incoherent"
  | "weak-groove"
  | "great";

export interface PatternRenderParams {
  pattern: PatternDocument;
  kit?: SyntheticKitSpec | null;
  tempo?: number;
  scale?: PatternScale;
  /** A stored kit's id. Give this or `kit`, not both. */
  kit_id?: string | null;
  /** Play FILL trigs and silence !FILL trigs throughout, or in the last bar only. */
  fill_active?: boolean;
  fill_last_bar?: boolean;
}

export interface PatternRenderResult {
  path: string;
  sha256: string;
  pattern_id: string;
  tempo: number;
  scale: string;
  frames: number;
  sample_rate: number;
  channels: number;
  bit_depth: number;
  duration_s: number;
  rms: number;
  peak: number;
  render_version: number;
  /** Absent when built from a `rating.pair` side. */
  fill_active?: boolean;
  fill_last_bar?: boolean;
  kit_id?: string | null;
}

export interface GrooveParams {
  seed?: number;
  intensity?: number;
  /** A style, subgenre or learned template id, as listed by `groove.list`. */
  template?: string | null;
}

export interface CandidatePreviewParams {
  kit?: SyntheticKitSpec | null;
  tempo?: number;
  scale?: PatternScale;
}

export interface GenerateCandidatesParams {
  seed?: number;
  count?: number;
  styles?: string[];
  groove?: GrooveParams | null;
  rank?: boolean;
  preview?: CandidatePreviewParams | null;
}

export interface CandidatePreferencesMeta {
  available: boolean;
  source: string | null;
  sample_count: number | null;
}

export interface PatternCandidate {
  index: number;
  rank: number | null;
  score: number | null;
  pattern_id: string;
  pattern: PatternDocument;
  preview: PatternRenderResult | null;
}

export interface GenerateCandidatesResult {
  seed: number;
  count: number;
  ranked: boolean;
  preferences: CandidatePreferencesMeta;
  warnings: string[];
  candidates: PatternCandidate[];
}

export interface RatingPairParams {
  seed?: number;
  pairs?: number;
  index?: number;
  style?: string;
  groove_intensity?: number;
  pattern_a?: PatternDocument;
  pattern_b?: PatternDocument;
  tempo?: number;
  scale?: PatternScale;
  kit?: SyntheticKitSpec | null;
  blind_seed?: number;
  session_id?: string;
}

export interface RatingSide {
  label: "1" | "2";
  path: string;
  sha256: string;
  frames: number;
  sample_rate: number;
  channels: number;
  bit_depth: number;
  duration_s: number;
  rms: number;
  peak: number;
  render_version: number;
}

export interface RatingPairResult {
  trial_id: string;
  session_id: string;
  blind: true;
  source: Record<string, unknown>;
  tempo: number;
  scale: string;
  first: RatingSide;
  second: RatingSide;
  lufs: { first: number; second: number; target: number };
  votes: RatingVote[];
  tags: RatingTag[];
}

export interface RatingVoteParams {
  trial_id: string;
  vote: RatingVote;
  tags?: RatingTag[];
  notes?: string | null;
}

export interface RatingVoteResult {
  recorded: true;
  trial_id: string;
  session_id: string;
  timestamp: string;
  vote: RatingVote;
  tags: RatingTag[];
  notes: string | null;
  revealed: { "1": string; "2": string };
  pattern_a_id: string;
  pattern_b_id: string;
  winner_id: string | null;
}

export interface RatingListParams {
  limit?: number;
  offset?: number;
  newest_first?: boolean;
  include_patterns?: boolean;
}

export interface RatingRecord {
  index: number;
  session_id: string;
  timestamp: string;
  pattern_a_id: string;
  pattern_b_id: string;
  play_order: string[];
  vote: RatingVote;
  tags: RatingTag[];
  notes: string | null;
  pattern_a?: PatternDocument;
  pattern_b?: PatternDocument;
}

export interface RatingListResult {
  total: number;
  offset: number;
  limit: number;
  returned: number;
  newest_first: boolean;
  corrupt_count: number;
  records: RatingRecord[];
}

export interface RatingSummary {
  total: number;
  votes: Record<RatingVote, number>;
  fitted: number;
  ties: number;
  skipped: number;
  tags: Record<string, number>;
  patterns: number;
  sessions: number;
  first_timestamp: string | null;
  last_timestamp: string | null;
  corrupt_count: number;
  corrupt_lines: number[];
}

export interface PrefsParams {
  top?: number;
}

export interface PrefsFitParams extends PrefsParams {
  skip_corrupt?: boolean;
  save?: boolean;
  prior?: Record<string, number> | null;
}

export interface FeatureWeight {
  feature: string;
  weight: number;
}

export interface PreferencesUnavailable {
  available: false;
  source: null;
  space: "pattern";
}

export interface PreferencesAvailable {
  available: true;
  source: string | null;
  space: "pattern";
  weights: Record<string, number>;
  top_positive: FeatureWeight[];
  top_negative: FeatureWeight[];
  sample_count: number;
  rejected_count: number;
  held_out_accuracy: number | null;
  consistency: number | null;
  lambda: number;
  log_version: string;
  calibration_version: string;
  prior_version: string;
  feature_schema_version: string;
  warnings: string[];
  saved?: boolean;
  counts?: {
    read: number;
    fitted: number;
    ties: number;
    skipped: number;
    corrupt: number;
  };
}

export type PreferencesResult = PreferencesUnavailable | PreferencesAvailable;

/** ghostbreak.recipe v1 document. DSP stays in Python; Studio only builds JSON. */
export type RecipeSchema = "ghostbreak.recipe";

export type RecipeOp =
  | { op: "leading_silence"; trim?: boolean }
  | { op: "trim_tail" }
  | { op: "fold_mono" }
  | { op: "pitch_resample"; semitones: number }
  | { op: "hpf"; cutoff_hz: number; order?: number }
  | { op: "lpf"; cutoff_hz: number; order?: number }
  | {
      op: "transient_shape";
      attack_db?: number;
      sustain_db?: number;
      fast_ms?: number;
      slow_ms?: number;
    }
  | { op: "gate_tail"; threshold_db?: number; hold_ms?: number; release_ms?: number }
  | { op: "gain_peak"; target_db: number }
  | { op: "gain_hit_loudness"; target_db: number }
  | { op: "pad_leading"; frames: number; ms?: never }
  | { op: "pad_leading"; frames?: never; ms: number }
  | { op: "short_names" };

export interface RecipeDocument {
  schema: RecipeSchema;
  version: 1;
  ops: RecipeOp[];
}

export type ProcessSource =
  | string
  | { kind: "path"; path: string }
  | { kind: "synthetic"; family?: string; role?: string; seed?: number };

export interface ProcessPreviewParams {
  source: ProcessSource;
  recipe?: RecipeDocument | null;
  bit_depth?: 16 | 24;
}

export interface AudioMetrics {
  frames: number;
  channels: number;
  sample_rate: number;
  duration_s: number;
  peak: number;
  rms: number;
  loudness_db: number | null;
}

/** ProcessingRecord / DspProcessingRecord as plain JSON from the sidecar. */
export type ProcessingRecordWire = Record<string, unknown>;

export interface ProcessPreviewResult {
  schema: "ghostbreak.process-preview";
  version: number;
  read_only: true;
  path: string;
  sha256: string;
  wav_bytes: number;
  sample_rate: number;
  channels: number;
  bit_depth: number;
  frames: number;
  duration_s: number;
  peak: number;
  rms: number;
  loudness_db: number | null;
  before: AudioMetrics;
  after: AudioMetrics;
  recipe: RecipeDocument;
  recipe_name: string;
  recipe_fingerprint: string;
  processing: ProcessingRecordWire;
  pad_leading: boolean;
  source: Record<string, unknown>;
}

export interface ProcessCommitParams {
  source: ProcessSource;
  audio_pool: string;
  recipe?: RecipeDocument | null;
  bit_depth?: 16 | 24 | null;
  container?: "wav" | "aiff";
  dither_seed?: number | null;
}

export interface ProcessCommitResult {
  schema: "ghostbreak.process-commit";
  version: number;
  path: string;
  project_path: string;
  source_name: string;
  source_sha256: string;
  sha256: string;
  sample_rate: number;
  channels: number;
  bit_depth: number;
  frames: number;
  duration_s: number;
  container: string;
  byte_copied: boolean;
  dither_applied: boolean;
  recipe: RecipeDocument;
  recipe_name: string;
  recipe_fingerprint: string;
  processing: ProcessingRecordWire;
  pad_leading: boolean;
  source: Record<string, unknown>;
}
