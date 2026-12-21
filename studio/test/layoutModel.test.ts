import { describe, expect, it } from "vitest";
import { DEFAULT_LAYOUT, GATE_NOTICE, buildComparisonModel, chainSplits, describeSlotsSaved, planFor } from "../src/renderer/layoutModel";
import { formatBytes } from "../src/renderer/format";
import { breakComparison, oversizedComparison } from "./helpers/fixtures";

describe("layout model", () => {
  it("defaults to one slot per hit", () => {
    expect(DEFAULT_LAYOUT).toBe("one-slot-per-hit");
  });

  it("states that marker writes stay gated on #110 / #111", () => {
    expect(GATE_NOTICE).toContain("markers.work");
    expect(GATE_NOTICE).toContain(".ot");
    expect(GATE_NOTICE).toContain("#110 / #111");
  });

  it("presents the sidecar's numbers side by side without recomputing them", () => {
    const cmp = breakComparison();
    const model = buildComparisonModel(cmp);
    const row = (label: string) => model.rows.find((r) => r.label === label)!;
    expect(row("Slots used").onePerHit).toBe(`${cmp.one_slot_per_hit.budget.slots_used} of 128 flex`);
    expect(row("Slots used").chain).toBe(`${cmp.chain.budget.slots_used} of 128 flex`);
    expect(row("Flex slots used / free").chain).toBe(`${cmp.chain.budget.flex_slots_used} / ${cmp.chain.budget.flex_slots_free}`);
    expect(row("Static slots used / free").chain).toBe(`0 / 128`);
    expect(row("Chains").chain).toBe("1");
    expect(row("Chains").onePerHit).toBe("0");
    expect(row("Slices per chain").chain).toBe("4");
    expect(row("Flex RAM at 16-bit").chain).toContain(formatBytes(cmp.chain.budget.ram.usable_bytes));
    expect(row("Fits").onePerHit).toBe("yes");
    expect(model.slotsSaved).toBe(cmp.slots_saved);
    expect(model.ramDelta16).toBe(cmp.ram_delta_16bit);
  });

  it("reports chain splits per kit from the plan's slots", () => {
    const cmp = oversizedComparison();
    const splits = chainSplits(cmp.chain);
    expect(splits).toEqual([{ kitIndex: 0, kitName: "big-pool", chains: 2, slicesPerChain: [64, 6] }]);
    expect(chainSplits(cmp.one_slot_per_hit)).toEqual([]);
    expect(buildComparisonModel(cmp).issues.some(({ layout, issue }) => layout === "chain" && issue.code === "chain-split")).toBe(true);
  });

  it("tags issues with their layout and picks plans", () => {
    const cmp = breakComparison();
    const model = buildComparisonModel(cmp);
    expect(model.issues.every(({ layout }) => layout === "chain" || layout === "one-slot-per-hit")).toBe(true);
    expect(planFor(cmp, "chain")).toBe(cmp.chain);
    expect(planFor(cmp, DEFAULT_LAYOUT)).toBe(cmp.one_slot_per_hit);
  });

  it("describes slot savings", () => {
    expect(describeSlotsSaved(2)).toBe("Chain layout saves 2 slots.");
    expect(describeSlotsSaved(1)).toBe("Chain layout saves 1 slot.");
    expect(describeSlotsSaved(0)).toBe("Both layouts use the same number of slots.");
    expect(describeSlotsSaved(-1)).toBe("Chain layout needs 1 more slot.");
  });
});

describe("formatBytes", () => {
  it("scales units", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2.00 KiB");
    expect(formatBytes(64 * 1024 * 1024)).toBe("64.0 MiB");
  });
});
