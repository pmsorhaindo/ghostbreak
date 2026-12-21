import type { LayoutComparison, LayoutIssue, LayoutName, LayoutPlan } from "../shared/wire.js";
import { formatBytes, formatFrames } from "./format.js";

export const DEFAULT_LAYOUT: LayoutName = "one-slot-per-hit";

export const GATE_NOTICE =
  "Octatrack binary marker writes (markers.work / .ot) remain gated until hardware capture (#110 / #111). " +
  "Chain layouts are a plan only: the writers still write one slot per hit.";

export interface ComparisonRow {
  label: string;
  onePerHit: string;
  chain: string;
}

export interface ChainSplit {
  kitIndex: number;
  kitName: string;
  chains: number;
  slicesPerChain: number[];
}

export interface TaggedIssue {
  layout: LayoutName;
  issue: LayoutIssue;
}

export interface ComparisonModel {
  rows: ComparisonRow[];
  slotsSaved: number;
  ramDelta16: number;
  ramDelta24: number;
  splits: ChainSplit[];
  issues: TaggedIssue[];
  fits: Record<LayoutName, boolean>;
}

function row(label: string, pick: (plan: LayoutPlan) => string, cmp: LayoutComparison): ComparisonRow {
  return { label, onePerHit: pick(cmp.one_slot_per_hit), chain: pick(cmp.chain) };
}

function ramText(used: number, usable: number): string {
  return `${formatBytes(used)} of ${formatBytes(usable)}`;
}

export function chainSplits(plan: LayoutPlan): ChainSplit[] {
  return plan.budget.kits
    .filter((kit) => kit.chains > 1)
    .map((kit) => ({
      kitIndex: kit.kit_index,
      kitName: kit.name,
      chains: kit.chains,
      slicesPerChain: plan.slots.filter((slot) => slot.kit_index === kit.kit_index).map((slot) => slot.placements.length),
    }));
}

export function buildComparisonModel(cmp: LayoutComparison): ComparisonModel {
  const rows: ComparisonRow[] = [
    row("Slots used", (p) => `${p.budget.slots_used} of ${p.budget.slot_limit} ${p.slot_type}`, cmp),
    row("Flex slots used / free", (p) => `${p.budget.flex_slots_used} / ${p.budget.flex_slots_free}`, cmp),
    row("Static slots used / free", (p) => `${p.budget.static_slots_used} / ${p.budget.static_slots_free}`, cmp),
    row("Chains", (p) => String(p.budget.chain_count), cmp),
    row("Slices per chain", (p) => (p.budget.slices_per_chain.length ? p.budget.slices_per_chain.join(", ") : "none"), cmp),
    row("Audio frames", (p) => formatFrames(p.budget.total_frames), cmp),
    row("WAV size", (p) => formatBytes(p.budget.wav_bytes_total), cmp),
    row("Flex RAM at 16-bit", (p) => ramText(p.budget.ram.bytes_16bit, p.budget.ram.usable_bytes), cmp),
    row("Flex RAM at 24-bit", (p) => ramText(p.budget.ram.bytes_24bit, p.budget.ram.usable_bytes), cmp),
    row("Fits", (p) => (p.budget.fits ? "yes" : "no"), cmp),
  ];
  const issues: TaggedIssue[] = [
    ...cmp.one_slot_per_hit.issues.map((issue) => ({ layout: "one-slot-per-hit" as const, issue })),
    ...cmp.chain.issues.map((issue) => ({ layout: "chain" as const, issue })),
  ];
  return {
    rows,
    slotsSaved: cmp.slots_saved,
    ramDelta16: cmp.ram_delta_16bit,
    ramDelta24: cmp.ram_delta_24bit,
    splits: chainSplits(cmp.chain),
    issues,
    fits: { "one-slot-per-hit": cmp.one_slot_per_hit.budget.fits, chain: cmp.chain.budget.fits },
  };
}

export function planFor(cmp: LayoutComparison, layout: LayoutName): LayoutPlan {
  return layout === "chain" ? cmp.chain : cmp.one_slot_per_hit;
}

export function describeSlotsSaved(saved: number): string {
  if (saved > 0) return `Chain layout saves ${saved} slot${saved === 1 ? "" : "s"}.`;
  if (saved < 0) return `Chain layout needs ${-saved} more slot${saved === -1 ? "" : "s"}.`;
  return "Both layouts use the same number of slots.";
}
