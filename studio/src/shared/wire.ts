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
