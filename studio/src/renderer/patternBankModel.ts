import type {
  BankPlan,
  BankPlanParams,
  ComboRateParams,
  ComboRatingsResult,
  RatingStats,
  StoredKitSummary,
} from "../shared/patternBankWire.js";

export const BANK_SLOTS = 16;

export function slotName(index: number): string {
  return `A${String(index + 1).padStart(2, "0")}`;
}

// ---------------------------------------------------------------------------
// Ratings
// ---------------------------------------------------------------------------

export type RatingTarget = "pattern" | "kit" | "combo";
export const RATING_TARGETS: readonly RatingTarget[] = ["pattern", "kit", "combo"];

/** What "rating" means in a filter or sort: the item alone, or together with the other selection. */
export type RatingBasis = "own" | "combo";

const NO_RATINGS: ComboRatingsResult = { total: 0, corrupt_count: 0, patterns: [], kits: [], combos: [] };

/** `combo.ratings` as lookups. The three targets are never mixed. */
export class RatingIndex {
  private readonly stats = new Map<string, RatingStats>();

  constructor(ratings: ComboRatingsResult = NO_RATINGS) {
    for (const row of [...ratings.patterns, ...ratings.kits, ...ratings.combos]) {
      this.stats.set(this.key(row.pattern_id, row.kit_id), row);
    }
  }

  pattern(patternId: string): RatingStats | null {
    return this.stats.get(this.key(patternId, null)) ?? null;
  }

  kit(kitId: string): RatingStats | null {
    return this.stats.get(this.key(null, kitId)) ?? null;
  }

  combo(patternId: string | null, kitId: string | null): RatingStats | null {
    if (patternId === null || kitId === null) return null;
    return this.stats.get(this.key(patternId, kitId)) ?? null;
  }

  private key(patternId: string | null, kitId: string | null): string {
    return `${patternId ?? ""}|${kitId ?? ""}`;
  }
}

export function ratingText(stats: RatingStats | null): string {
  return stats === null ? "—" : `★ ${stats.mean.toFixed(1)} (${stats.count})`;
}

export type Stars = Record<RatingTarget, number | null>;

/** Params that record `targets`, or null when one has no stars or needs an id that is not selected. */
export function rateParams(
  stars: Stars,
  targets: readonly RatingTarget[],
  patternId: string | null,
  kitId: string | null,
): ComboRateParams | null {
  const params: ComboRateParams = {};
  for (const target of targets) {
    const value = stars[target];
    if (value === null) return null;
    if (target !== "kit") {
      if (patternId === null) return null;
      params.pattern_id = patternId;
    }
    if (target !== "pattern") {
      if (kitId === null) return null;
      params.kit_id = kitId;
    }
    params[`${target}_rating`] = value;
  }
  return targets.length === 0 ? null : params;
}

// ---------------------------------------------------------------------------
// Kits
// ---------------------------------------------------------------------------

export type KitSort = "newest" | "name" | "rating" | "fit";

export interface KitQuery {
  genre: string;
  minRating: number;
  sort: KitSort;
  basis: RatingBasis;
  patternId: string | null;
}

/** Filters and sorts kits by their star ratings, which `kits.list` does not know. Ties keep the given order. */
export function visibleKits(kits: readonly StoredKitSummary[], ratings: RatingIndex, query: KitQuery): StoredKitSummary[] {
  const mean = (kit: StoredKitSummary): number =>
    (query.basis === "combo" ? ratings.combo(query.patternId, kit.kit_id) : ratings.kit(kit.kit_id))?.mean ?? 0;
  const shown = kits.filter(
    (kit) => (query.genre === "" || kit.genre === query.genre) && (query.minRating === 0 || mean(kit) >= query.minRating),
  );
  if (query.sort === "name") return shown.sort((a, b) => a.name.localeCompare(b.name));
  if (query.sort === "rating") return shown.sort((a, b) => mean(b) - mean(a));
  if (query.sort === "fit") return shown.sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
  return shown;
}

// ---------------------------------------------------------------------------
// Bank
// ---------------------------------------------------------------------------

export interface BankEntry {
  patternId: string;
  name: string;
  familyId: string | null;
  label: string | null;
  kitId: string;
  kitName: string;
}

/**
 * The bank being put together. `banks.preview_plan` decides the final order (it keeps each family
 * adjacent), so `adopt` takes the plan's order over. Any edit drops the plan until the next preview.
 */
export class BankDraft {
  entries: readonly BankEntry[] = [];
  plan: BankPlan | null = null;
  bpm: number | null = null;
  microTiming = false;
  setName = "";
  projectName = "";

  get free(): number {
    return BANK_SLOTS - this.entries.length;
  }

  /** Adds all of `added`, or none and returns false when they do not fit. */
  add(added: readonly BankEntry[]): boolean {
    if (added.length > this.free) return false;
    this.edit([...this.entries, ...added]);
    return true;
  }

  removeAt(index: number): void {
    this.edit(this.entries.filter((_, i) => i !== index));
  }

  /** Drops every slot that uses one of these patterns or kits. Returns whether any did. */
  removeUses(ids: readonly string[]): boolean {
    if (this.slotsUsing(ids).length === 0) return false;
    this.edit(this.entries.filter((entry) => !ids.includes(entry.patternId) && !ids.includes(entry.kitId)));
    return true;
  }

  slotsUsing(ids: readonly string[]): string[] {
    return this.entries.flatMap((entry, i) => (ids.includes(entry.patternId) || ids.includes(entry.kitId) ? [slotName(i)] : []));
  }

  setKit(index: number, kitId: string, kitName: string): void {
    this.edit(this.entries.map((entry, i) => (i === index ? { ...entry, kitId, kitName } : entry)));
  }

  clear(): void {
    this.edit([]);
  }

  setOptions(options: { bpm: number | null; microTiming: boolean }): void {
    this.bpm = options.bpm;
    this.microTiming = options.microTiming;
    this.plan = null;
  }

  /** Whether the block holding `index` has another block to swap with in that direction. */
  canMove(index: number, delta: -1 | 1): boolean {
    const [start, end] = this.block(index);
    return delta < 0 ? start > 0 : end < this.entries.length;
  }

  /** Swaps the whole family (or single pattern) at `index` with its neighbour, so families stay adjacent. */
  move(index: number, delta: -1 | 1): void {
    if (!this.canMove(index, delta)) return;
    const own = this.block(index);
    const other = this.block(delta < 0 ? own[0] - 1 : own[1]);
    const [first, second] = delta < 0 ? [other, own] : [own, other];
    this.edit([
      ...this.entries.slice(0, first[0]),
      ...this.entries.slice(...second),
      ...this.entries.slice(...first),
      ...this.entries.slice(second[1]),
    ]);
  }

  params(): BankPlanParams {
    return {
      slots: this.entries.map((entry) => ({ pattern_id: entry.patternId, kit_id: entry.kitId })),
      ...(this.bpm === null ? {} : { bpm: this.bpm }),
      micro_timing: this.microTiming,
    };
  }

  /** Stores a preview of the current entries and takes over its order. */
  adopt(plan: BankPlan): void {
    this.entries = plan.slots.map((slot) => ({
      patternId: slot.pattern_id,
      name: slot.name ?? slot.pattern_id.slice(0, 12),
      familyId: slot.family_id,
      label: slot.variation_label,
      kitId: slot.kit_id,
      kitName: slot.kit_name,
    }));
    this.plan = plan;
  }

  private edit(entries: readonly BankEntry[]): void {
    this.entries = entries;
    this.plan = null;
  }

  /** The `[start, end)` run of slots that share the family at `index`. */
  private block(index: number): [number, number] {
    const family = this.entries[index]?.familyId ?? null;
    if (family === null) return [index, index + 1];
    let start = index;
    let end = index + 1;
    while (start > 0 && this.entries[start - 1]?.familyId === family) start -= 1;
    while (this.entries[end]?.familyId === family) end += 1;
    return [start, end];
  }
}
