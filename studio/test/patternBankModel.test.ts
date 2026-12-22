import { describe, expect, it } from "vitest";
import {
  BANK_SLOTS,
  BankDraft,
  RatingIndex,
  rateParams,
  ratingText,
  slotName,
  visibleKits,
  type BankEntry,
  type KitQuery,
} from "../src/renderer/patternBankModel";
import type { BankPlan } from "../src/shared/patternBankWire";
import { FakeLibrary, storedFamily, storedKit } from "./helpers/fakeLibrary";

const entry = (name: string, familyId: string | null = null, kitId = "k1"): BankEntry => ({
  patternId: name, name, familyId, label: null, kitId, kitName: kitId,
});
const order = (draft: BankDraft) => draft.entries.map((item) => item.name).join(" ");
const stat = (mean: number) => ({ count: 1, mean, latest: mean, last_rated: "" });

describe("ratings", () => {
  const index = new RatingIndex({
    total: 3,
    corrupt_count: 0,
    patterns: [{ pattern_id: "p", kit_id: null, ...stat(2) }],
    kits: [{ pattern_id: null, kit_id: "kit-1", ...stat(3) }],
    combos: [{ pattern_id: "p", kit_id: "kit-2", ...stat(5) }],
  });

  it("keeps pattern, kit and combination ratings apart", () => {
    expect(index.pattern("p")?.mean).toBe(2);
    expect(index.kit("kit-1")?.mean).toBe(3);
    expect(index.kit("kit-2")).toBeNull();
    expect(index.combo("p", "kit-2")?.mean).toBe(5);
    expect(index.combo("p", "kit-1")).toBeNull();
    expect(index.combo("p", null)).toBeNull();
    expect(ratingText(null)).toBe("—");
    expect(ratingText(index.kit("kit-1"))).toBe("★ 3.0 (1)");
  });

  it("sends only the chosen targets with only the ids they need", () => {
    const stars = { pattern: 4, kit: 3, combo: 5 };
    expect(rateParams(stars, ["pattern"], "p", "k")).toEqual({ pattern_id: "p", pattern_rating: 4 });
    expect(rateParams(stars, ["kit"], "p", "k")).toEqual({ kit_id: "k", kit_rating: 3 });
    expect(rateParams(stars, ["combo"], "p", "k")).toEqual({ pattern_id: "p", kit_id: "k", combo_rating: 5 });
    expect(rateParams(stars, ["pattern", "kit", "combo"], "p", "k")).toEqual({
      pattern_id: "p", kit_id: "k", pattern_rating: 4, kit_rating: 3, combo_rating: 5,
    });
    expect(rateParams(stars, ["combo"], "p", null)).toBeNull();
    expect(rateParams({ ...stars, kit: null }, ["kit"], "p", "k")).toBeNull();
    expect(rateParams(stars, [], "p", "k")).toBeNull();
  });

  it("filters and sorts kits by their own rating or the one with the selected pattern", () => {
    const kits = [storedKit(1), storedKit(2), storedKit(3, { genre: "house" })];
    const query: KitQuery = { genre: "", minRating: 0, sort: "newest", basis: "own", patternId: "p" };
    const ids = (over: Partial<KitQuery>) => visibleKits(kits, index, { ...query, ...over }).map((kit) => kit.kit_id);
    expect(ids({})).toEqual(["kit-1", "kit-2", "kit-3"]);
    expect(ids({ sort: "fit" })).toEqual(["kit-3", "kit-2", "kit-1"]);
    expect(ids({ genre: "house" })).toEqual(["kit-3"]);
    expect(ids({ minRating: 3 })).toEqual(["kit-1"]);
    expect(ids({ sort: "rating", basis: "combo" })).toEqual(["kit-2", "kit-1", "kit-3"]);
    expect(ids({ minRating: 1, basis: "combo", patternId: null })).toEqual([]);
  });
});

describe("BankDraft", () => {
  it("names slots A01 to A16 and refuses additions that do not fit as a whole", () => {
    const draft = new BankDraft();
    expect([slotName(0), slotName(15)]).toEqual(["A01", "A16"]);
    expect(draft.add(Array.from({ length: 14 }, (_, i) => entry(`p${i}`)))).toBe(true);
    expect(draft.add([entry("x"), entry("y"), entry("z")])).toBe(false);
    expect(draft.entries).toHaveLength(14);
    expect(draft.add([entry("x"), entry("y")])).toBe(true);
    expect(draft.free).toBe(0);
    expect(draft.entries).toHaveLength(BANK_SLOTS);
  });

  it("moves whole families past their neighbours and never splits one", () => {
    const draft = new BankDraft();
    draft.add([entry("solo"), entry("a1", "a"), entry("a2", "a"), entry("b1", "b"), entry("b2", "b")]);
    expect(draft.canMove(0, -1)).toBe(false);
    expect(draft.canMove(3, 1)).toBe(false);
    draft.move(4, -1);
    expect(order(draft)).toBe("solo b1 b2 a1 a2");
    draft.move(0, 1);
    expect(order(draft)).toBe("b1 b2 solo a1 a2");
    draft.move(0, -1);
    expect(order(draft)).toBe("b1 b2 solo a1 a2");
  });

  it("does not treat patterns without a family as one block", () => {
    const draft = new BankDraft();
    draft.add([entry("x"), entry("y")]);
    draft.move(1, -1);
    expect(order(draft)).toBe("y x");
  });

  it("takes over the plan's order and drops the plan on every edit", () => {
    const [a, b] = storedFamily("F", 1, 2);
    const library = new FakeLibrary([a!, b!], [storedKit(1), storedKit(2)]);
    const draft = new BankDraft();
    const preview = () => {
      const envelope = library.handle("banks.preview_plan", draft.params());
      if (!envelope.ok) throw new Error("no plan");
      draft.adopt(envelope.result as BankPlan);
    };
    for (const item of [b!, a!]) draft.add([{ ...entry(item.name, item.family_id, "kit-1"), patternId: item.pattern_id }]);
    const edits = [
      () => draft.setKit(0, "kit-2", "Kit 2"),
      () => draft.setOptions({ bpm: 170, microTiming: true }),
      () => draft.removeAt(1),
      () => draft.clear(),
    ];
    for (const edit of edits) {
      preview();
      expect(draft.plan).not.toBeNull();
      expect(order(draft)).toMatch(/^F_A/);
      edit();
      expect(draft.plan).toBeNull();
    }
  });

  it("finds and removes the slots that use a deleted pattern or kit", () => {
    const draft = new BankDraft();
    draft.add([entry("p1"), entry("p2", null, "k2"), entry("p1", null, "k2")]);
    expect(draft.slotsUsing(["p1"])).toEqual(["A01", "A03"]);
    expect(draft.slotsUsing(["k2"])).toEqual(["A02", "A03"]);
    expect(draft.removeUses(["other"])).toBe(false);
    expect(draft.removeUses(["k2"])).toBe(true);
    expect(order(draft)).toBe("p1");
  });
});
