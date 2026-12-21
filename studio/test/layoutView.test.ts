// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { StudioApi } from "../src/renderer/api";
import { renderLayoutView } from "../src/renderer/views/layoutView";
import type { ViewContext } from "../src/renderer/views/types";
import { breakComparison, oversizedComparison } from "./helpers/fixtures";
import { fakeBridge, flush } from "./helpers/fakeBridge";

function mount(handler: Parameters<typeof fakeBridge>[0]) {
  const { bridge, calls } = fakeBridge(handler);
  const ctx: ViewContext = {
    api: new StudioApi(bridge),
    createPlayer: () => {
      throw new Error("unused");
    },
    createWavPlayer: () => {
      throw new Error("unused");
    },
  };
  const el = renderLayoutView(ctx);
  document.body.replaceChildren(el);
  const q = <T extends HTMLElement>(id: string) => el.querySelector<T>(`[data-testid="${id}"]`)!;
  return { el, calls, q };
}

describe("layout view", () => {
  it("shows the gate notice and defaults the switcher to one-slot-per-hit", () => {
    const { q } = mount(() => ({ ok: true, result: breakComparison() }));
    expect(q("gate-notice").textContent).toContain("markers.work");
    expect(q("gate-notice").textContent).toContain("#110 / #111");
    expect(q<HTMLInputElement>("layout-one-slot-per-hit").checked).toBe(true);
    expect(q<HTMLInputElement>("layout-chain").checked).toBe(false);
  });

  it("asks kit.layout to compare, with the form values and no JS-side planning", async () => {
    const { q, calls } = mount(() => ({ ok: true, result: breakComparison() }));
    q<HTMLInputElement>("guard-frames").value = "128";
    q<HTMLSelectElement>("slot-type").value = "static";
    q("plan-layout").click();
    await flush();
    expect(calls).toHaveLength(1);
    expect(calls[0]!.method).toBe("kit.layout");
    const params = calls[0]!.params as Record<string, unknown>;
    expect(params).toMatchObject({ layout: "compare", slot_type: "static", guard_frames: 128, max_slices: 64, flex_ram_budget_mb: 64, flex_ram_margin: 0.1 });
    expect((params.kits as unknown[]).length).toBe(1);
  });

  it("renders the comparison, with the default layout highlighted and the chain note", async () => {
    const cmp = breakComparison();
    const { q, el } = mount(() => ({ ok: true, result: cmp }));
    q("plan-layout").click();
    await flush();
    const table = q("comparison-table");
    expect(table.textContent).toContain("Flex slots used / free");
    expect(table.textContent).toContain("Static slots used / free");
    expect(table.textContent).toContain("Flex RAM at 24-bit");
    expect(table.querySelector("th.active")?.getAttribute("data-layout")).toBe("one-slot-per-hit");
    expect(q("summary").textContent).toContain(`saves ${cmp.slots_saved} slot`);
    expect(q("slot-table").querySelectorAll("tbody tr")).toHaveLength(cmp.one_slot_per_hit.slots.length);
    expect(el.textContent).not.toContain("Chain plan only.");
  });

  it("switching layout re-renders from the same result without another RPC call", async () => {
    const cmp = breakComparison();
    const { q, el, calls } = mount(() => ({ ok: true, result: cmp }));
    q("plan-layout").click();
    await flush();
    const radio = q<HTMLInputElement>("layout-chain");
    radio.checked = true;
    radio.dispatchEvent(new Event("change"));
    expect(q("comparison-table").querySelector("th.active")?.getAttribute("data-layout")).toBe("chain");
    expect(q("slot-table").querySelectorAll("tbody tr")).toHaveLength(cmp.chain.slots.length);
    expect(el.textContent).toContain("Chain plan only.");
    expect(calls).toHaveLength(1);
  });

  it("lists chain splits and warnings for an oversized kit", async () => {
    const { q } = mount(() => ({ ok: true, result: oversizedComparison() }));
    q("plan-layout").click();
    await flush();
    expect(q("splits").textContent).toContain("big-pool: 2 chains (slices 64 + 6)");
    expect(q("issues").querySelector('[data-code="chain-split"]')).not.toBeNull();
  });

  it("shows a server validation error with its detail", async () => {
    const { q } = mount(() => ({ ok: false, error: { code: -32602, message: "Invalid params", detail: "hit_id must be unique" } }));
    q("plan-layout").click();
    await flush();
    expect(q("layout-status").textContent).toBe("Invalid params: hit_id must be unique");
    expect(q("layout-results").children).toHaveLength(0);
  });

  it("reports bad kit JSON without calling the sidecar", async () => {
    const { q, calls } = mount(() => ({ ok: true, result: breakComparison() }));
    q<HTMLTextAreaElement>("kit-json").value = "[";
    q("plan-layout").click();
    await flush();
    expect(q("layout-status").textContent).toContain("not valid");
    expect(calls).toHaveLength(0);
  });

  it("loads another preset into the editor", () => {
    const { q } = mount(() => ({ ok: true, result: breakComparison() }));
    const select = q<HTMLSelectElement>("kit-preset");
    select.value = "two-kits";
    select.dispatchEvent(new Event("change"));
    expect(JSON.parse(q<HTMLTextAreaElement>("kit-json").value)).toHaveLength(2);
  });
});
