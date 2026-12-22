// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { StudioApi } from "../src/renderer/api";
import { mountApp } from "../src/renderer/app";
import { BankDraft } from "../src/renderer/patternBankModel";
import { SlicePlayer, WavPlayer } from "../src/renderer/player";
import { createPatternBankView, renderPatternBankView } from "../src/renderer/views/patternBankView";
import type { ViewContext } from "../src/renderer/views/types";
import type { RpcEnvelope } from "../src/shared/protocol";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";
import { fakeBridge, flush } from "./helpers/fakeBridge";
import { FakeLibrary, kitId, patternId, storedFamily, storedKit } from "./helpers/fakeLibrary";

type Handler = (method: string, params: unknown) => RpcEnvelope | Promise<RpcEnvelope>;

function context(handler: Handler) {
  const { bridge, calls } = fakeBridge(handler);
  const contexts: FakeContext[] = [];
  const fetched: string[] = [];
  const audio = () => {
    const made = new FakeContext(fakeBuffer());
    contexts.push(made);
    return made;
  };
  const ctx: ViewContext = {
    api: new StudioApi(bridge),
    createPlayer: () => new SlicePlayer(audio(), async () => new ArrayBuffer(4)),
    createWavPlayer: () =>
      new WavPlayer(audio(), async (url) => {
        fetched.push(url);
        return new ArrayBuffer(4);
      }),
  };
  return { ctx, calls, contexts, fetched };
}

/** Families F (A to D, ids 1 to 4) and G (A and B, ids 5 and 6), and two kits. */
function library() {
  return new FakeLibrary([...storedFamily("F", 1, 4), ...storedFamily("G", 5, 2, "house")], [storedKit(1), storedKit(2, { genre: "house" })]);
}

async function mount(lib = library(), wrap: (handler: Handler) => Handler = (handler) => handler, draft = new BankDraft()) {
  const made = context(wrap(lib.handle));
  const el = renderPatternBankView(made.ctx, draft);
  document.body.replaceChildren(el);
  await flush();
  const find = <T extends HTMLElement = HTMLButtonElement>(id: string) => el.querySelector<T>(`[data-testid="${id}"]`);
  const q = <T extends HTMLElement = HTMLButtonElement>(id: string): T => {
    const found = find<T>(id);
    if (found === null) throw new Error(`no ${id}`);
    return found;
  };
  const click = async (id: string) => {
    q(id).click();
    await flush();
  };
  const set = async (id: string, value: string, type = "change") => {
    const control = q<HTMLInputElement>(id);
    control.value = value;
    control.dispatchEvent(new Event(type));
    await flush();
  };
  const text = (id: string) => q(id).textContent ?? "";
  const names = (id: string, attr: string) => [...q(id).querySelectorAll(`[${attr}]`)].map((row) => row.getAttribute(attr));
  const bank = () =>
    [...q("bank-list").querySelectorAll("tr[data-slot]")].map((row) => row.children[1]!.textContent).filter((name) => name !== "empty").join(" ");
  const of = (method: string) => made.calls.filter((call) => call.method === method).map((call) => call.params);
  return { ...made, lib, el, draft, find, q, click, set, text, names, bank, of };
}

const p = (n: number, id: string) => `${id}-${patternId(n)}`;

describe("browse and generate", () => {
  it("lists families with their variations in order, next to the stored kits", async () => {
    const view = await mount();
    expect(view.names("pattern-list", "data-pattern")).toEqual([1, 2, 3, 4, 5, 6].map(patternId));
    expect(view.q("family-fam-F").querySelectorAll("tr[data-pattern]")).toHaveLength(4);
    expect(view.names("kit-list", "data-kit")).toEqual([kitId(1), kitId(2)]);
    // The newest kit is chosen, so auditions start on real one-shots.
    expect(view.text("audition-selection")).toContain("Kit 1");
    expect(view.of("patterns.list")).toEqual([{ sort: "newest" }]);
    expect(view.of("kits.list")).toEqual([{ limit: 500, offset: 0 }]);
  });

  it("reads every page of kits", async () => {
    const lib = library();
    lib.kits = Array.from({ length: 501 }, (_, i) => storedKit(i));
    const view = await mount(lib);
    expect(view.of("kits.list")).toEqual([{ limit: 500, offset: 0 }, { limit: 500, offset: 500 }]);
    expect(view.names("kit-list", "data-kit")).toHaveLength(501);
  });

  it("generates a family with the given options, lists it and moves on to the next seed", async () => {
    const view = await mount();
    await view.set("gen-genre", "house");
    await view.set("gen-subgenre", "house-sub");
    await view.set("gen-seed", "7");
    await view.set("gen-count", "3");
    await view.set("gen-bpm", "125");
    await view.set("gen-name", " Mine ");
    await view.click("generate-family");
    expect(view.of("patterns.generate_family")).toEqual([
      { genre: "house", subgenre: "house-sub", name: "Mine", seed: 7, count: 3, bpm: 125, groove_intensity: 0 },
    ]);
    expect(view.q("family-fam-Mine").querySelectorAll("tr[data-pattern]")).toHaveLength(3);
    expect(view.q<HTMLInputElement>("gen-seed").value).toBe("8");
    expect(view.text("gen-status")).toContain("Saved Mine: 3 patterns");
  });

  it("reports a failed generation and lets the user try again", async () => {
    const view = await mount(library(), (handler) => (method, params) =>
      method === "patterns.generate_family" ? { ok: false, error: { code: -32602, message: "Invalid params", detail: "count must be 2 to 8" } } : handler(method, params));
    await view.click("generate-family");
    expect(view.text("gen-status")).toBe("Invalid params: count must be 2 to 8");
    expect(view.q("generate-family").disabled).toBe(false);
  });

  it("cannot generate before the genres are known", async () => {
    let release = () => {};
    const view = await mount(library(), (handler) => (method, params) =>
      method === "kits.genres" ? new Promise((resolve) => (release = () => resolve(handler(method, params)))) : handler(method, params));
    expect(view.q("generate-family").disabled).toBe(true);
    release();
    await flush();
    expect(view.q("generate-family").disabled).toBe(false);
  });

  it("keeps patterns usable when the kits cannot be read", async () => {
    const view = await mount(library(), (handler) => (method, params) =>
      method === "kits.list" ? { ok: false, error: { code: -32004, message: "Store error" } } : handler(method, params));
    expect(view.text("kit-status")).toBe("Store error");
    await view.click(p(1, "play"));
    expect(view.of("patterns.audition")[0]).not.toHaveProperty("kit_id");
    expect(view.text("audition-status")).toContain("built-in synthetic kit");
  });

  it("shows only the newest answer when filters change quickly", async () => {
    const waiting: (() => void)[] = [];
    let hold = false;
    const view = await mount(library(), (handler) => (method, params) => {
      if (method !== "patterns.list" || !hold) return handler(method, params);
      return new Promise((resolve) => waiting.push(() => resolve(handler(method, params))));
    });
    hold = true;
    await view.set("pattern-genre", "dnb");
    await view.set("pattern-genre", "house");
    waiting[1]!();
    await flush();
    waiting[0]!();
    await flush();
    expect(view.names("pattern-list", "data-pattern")).toEqual([5, 6].map(patternId));
  });
});

describe("audition", () => {
  it("plays a pattern on the selected kit and swaps FILL in while it plays", async () => {
    const view = await mount();
    await view.click("select-kit-kit-2");
    await view.click(p(2, "play"));
    expect(view.of("patterns.audition")).toEqual([
      { pattern_id: patternId(2), kit_id: "kit-2", scale: "1X", fill_active: false },
    ]);
    expect(view.text("audition-status")).toBe("Playing F_B on Kit 2, FILL off.");
    expect(view.q(p(2, "play")).classList.contains("playing")).toBe(true);

    view.contexts[0]!.currentTime = 2;
    await view.click("fill-toggle");
    expect(view.q("fill-toggle").getAttribute("aria-pressed")).toBe("true");
    expect(view.of("patterns.audition")[1]).toMatchObject({ pattern_id: patternId(2), kit_id: "kit-2", fill_active: true });
    expect(view.contexts[0]!.sources[1]!.started?.offset).toBe(2);
    expect(view.text("audition-status")).toBe("Playing F_B on Kit 2, FILL on.");

    await view.click("fill-toggle");
    expect(view.of("patterns.audition")[2]).toMatchObject({ fill_active: false });
    expect(new Set(view.fetched).size).toBe(2);
    expect(view.contexts).toHaveLength(1);

    await view.click("audition-stop");
    expect(view.contexts[0]!.sources.every((source) => source.stopped)).toBe(true);
    expect(view.text("audition-status")).toBe("");
    expect(view.q(p(2, "play")).classList.contains("playing")).toBe(false);
  });

  it("keeps the FILL choice for the next audition and moves a playing pattern to a newly chosen kit", async () => {
    const view = await mount();
    await view.click("fill-toggle");
    expect(view.of("patterns.audition")).toEqual([]);
    await view.set("audition-tempo", "90");
    await view.click(p(1, "play"));
    expect(view.of("patterns.audition")[0]).toMatchObject({ kit_id: "kit-1", fill_active: true, tempo: 90 });
    await view.click("select-kit-kit-2");
    expect(view.of("patterns.audition")[1]).toMatchObject({ pattern_id: patternId(1), kit_id: "kit-2", fill_active: true, tempo: 90 });
  });

  it("closes its audio when the tab changes, also for a render still on its way", async () => {
    const lib = library();
    let release = () => {};
    let hold = false;
    const made = context((method, params) => {
      if (method !== "patterns.audition" || !hold) return lib.handle(method, params);
      return new Promise((resolve) => (release = () => resolve(lib.handle(method, params))));
    });
    const root = document.createElement("div");
    mountApp(root, made.ctx, [createPatternBankView(), { id: "other", title: "other", render: () => document.createElement("section") }]);
    await flush();
    const click = (id: string) => root.querySelector<HTMLElement>(`[data-testid="${id}"]`)!.click();
    click(p(1, "play"));
    await flush();
    hold = true;
    click("fill-toggle");
    await flush();
    click("tab-other");
    release();
    await flush();
    expect(made.contexts).toHaveLength(1);
    expect(made.contexts[0]!.closed).toBe(1);
    expect(made.contexts[0]!.sources).toHaveLength(1);
    expect(made.contexts[0]!.sources[0]!.stopped).toBe(true);
  });
});

describe("ratings", () => {
  it("rates the pattern, the kit and the combination one by one", async () => {
    const view = await mount();
    await view.click(p(1, "select-pattern"));
    for (const [target, stars] of [["pattern", 4], ["kit", 2], ["combo", 5]] as const) {
      await view.click(`rate-${target}-${stars}`);
      await view.click(`save-${target}`);
    }
    expect(view.of("combo.rate")).toEqual([
      { pattern_id: patternId(1), pattern_rating: 4 },
      { kit_id: "kit-1", kit_rating: 2 },
      { pattern_id: patternId(1), kit_id: "kit-1", combo_rating: 5 },
    ]);
    expect([view.text("current-pattern"), view.text("current-kit"), view.text("current-combo")]).toEqual(["★ 4.0 (1)", "★ 2.0 (1)", "★ 5.0 (1)"]);
    expect(view.text(p(1, "pattern-rating"))).toBe("★ 4.0 (1)");
    expect(view.text(p(1, "combo-rating"))).toBe("★ 5.0 (1)");
    expect(view.text("kit-rating-kit-1")).toBe("★ 2.0 (1)");
    expect(view.text("kit-combo-rating-kit-2")).toBe("—");
    expect(view.q("save-pattern").disabled).toBe(true);
  });

  it("saves several ratings together in one call", async () => {
    const view = await mount();
    await view.click(p(1, "select-pattern"));
    expect(view.q("save-all").disabled).toBe(true);
    for (const id of ["rate-pattern-3", "rate-kit-4", "rate-combo-5"]) await view.click(id);
    await view.click("save-all");
    expect(view.of("combo.rate")).toEqual([
      { pattern_id: patternId(1), kit_id: "kit-1", pattern_rating: 3, kit_rating: 4, combo_rating: 5 },
    ]);
    expect(view.text("rate-status")).toBe("Saved 3 ratings.");
  });

  it("disables what needs a missing half, and clears unsaved stars with the selection", async () => {
    const view = await mount();
    expect(view.q("rate-pattern-1").disabled).toBe(true);
    expect(view.q("rate-combo-1").disabled).toBe(true);
    await view.click("rate-kit-3");
    await view.click(p(1, "select-pattern"));
    await view.click("rate-combo-3");
    await view.click("select-kit-none");
    expect(view.q("rate-kit-1").disabled).toBe(true);
    expect(view.q("save-all").textContent).toBe("Save all (0)");
  });

  it("records a double click once and reports a failure without losing the stars", async () => {
    let failing = true;
    const view = await mount(library(), (handler) => (method, params) =>
      method === "combo.rate" && failing ? { ok: false, error: { code: -32004, message: "Store error" } } : handler(method, params));
    await view.click("rate-kit-3");
    await view.click("save-kit");
    expect(view.text("rate-status")).toBe("Store error");
    expect(view.q("save-kit").disabled).toBe(false);
    failing = false;
    const save = view.q("save-kit");
    save.click();
    save.click();
    await flush();
    expect(view.lib.ratings).toHaveLength(1);
  });

  it("filters and sorts patterns by their own rating or the one on the selected kit", async () => {
    const lib = library();
    lib.ratings = [
      { target: "pattern", pattern_id: patternId(1), kit_id: null, rating: 5 },
      { target: "combo", pattern_id: patternId(6), kit_id: "kit-1", rating: 4 },
    ];
    const view = await mount(lib);
    await view.set("pattern-min-rating", "4");
    expect(view.names("pattern-list", "data-pattern")).toEqual([patternId(1)]);
    await view.set("pattern-basis", "combo");
    expect(view.of("patterns.list").at(-1)).toEqual({ sort: "newest", min_rating: 4, kit_id: "kit-1" });
    expect(view.names("pattern-list", "data-pattern")).toEqual([patternId(6)]);
    await view.set("pattern-min-rating", "0");
    await view.set("pattern-sort", "rating");
    expect(view.names("pattern-list", "data-pattern")[0]).toBe(patternId(5));
    // Another kit means other combinations. Without a kit only the pattern's own rating is left.
    await view.click("select-kit-kit-2");
    expect(view.of("patterns.list").at(-1)).toEqual({ sort: "rating", kit_id: "kit-2" });
    await view.click("select-kit-none");
    expect(view.of("patterns.list").at(-1)).toEqual({ sort: "rating" });
    expect(view.q<HTMLSelectElement>("pattern-basis").value).toBe("own");
  });

  it("filters and sorts kits by their own rating or the one with the selected pattern", async () => {
    const lib = library();
    lib.ratings = [
      { target: "kit", pattern_id: null, kit_id: "kit-2", rating: 5 },
      { target: "combo", pattern_id: patternId(1), kit_id: "kit-1", rating: 3 },
    ];
    const view = await mount(lib);
    await view.set("kit-sort", "rating");
    expect(view.names("kit-list", "data-kit")).toEqual(["kit-2", "kit-1"]);
    await view.click(p(1, "select-pattern"));
    await view.set("kit-basis", "combo");
    expect(view.names("kit-list", "data-kit")).toEqual(["kit-1", "kit-2"]);
    await view.set("kit-min-rating", "3");
    expect(view.names("kit-list", "data-kit")).toEqual(["kit-1"]);
  });
});

describe("custom bank", () => {
  it("shows A01 to A16 and keeps variations adjacent and in order, however they are added", async () => {
    const view = await mount();
    expect(view.names("bank-list", "data-slot")).toEqual(Array.from({ length: 16 }, (_, i) => `A${String(i + 1).padStart(2, "0")}`));
    await view.click(p(2, "add"));
    await view.click("add-family-fam-G");
    await view.click(p(1, "add"));
    expect(view.bank()).toBe("F_A F_B G_A G_B");
    await view.click("slot-down-A01");
    expect(view.bank()).toBe("G_A G_B F_A F_B");
    await view.click("slot-remove-A01");
    expect(view.bank()).toBe("G_B F_A F_B");
    await view.click("clear-bank");
    expect(view.bank()).toBe("");
    expect(view.q("export-bank").disabled).toBe(true);
  });

  it("refuses a selection that does not fit in 16 slots, and one without a stored kit", async () => {
    const view = await mount(new FakeLibrary([...storedFamily("X", 1, 8), ...storedFamily("Y", 11, 7), ...storedFamily("Z", 21, 2)], [storedKit(1)]));
    for (const name of ["X", "Y", "Z"]) await view.click(`add-family-fam-${name}`);
    expect(view.text("bank-status")).toContain("2 more do not fit in 1 free slots");
    expect(view.draft.entries).toHaveLength(15);
    await view.click(p(21, "add"));
    expect(view.draft.entries).toHaveLength(16);
    await view.click("select-kit-none");
    await view.click(p(22, "add"));
    expect(view.text("bank-status")).toContain("Select a stored kit first");
  });

  it("plans with a kit per slot, the BPM and micro-timing, and shows the preflight summary", async () => {
    const view = await mount();
    await view.click("add-family-fam-G");
    await view.set("slot-kit-A02", "kit-2");
    await view.set("bank-bpm", "126");
    view.q("bank-micro-timing").click();
    await flush();
    expect(view.of("banks.preview_plan").at(-1)).toEqual({
      slots: [{ pattern_id: patternId(5), kit_id: "kit-1" }, { pattern_id: patternId(6), kit_id: "kit-2" }],
      bpm: 126,
      micro_timing: true,
    });
    expect(view.text("plan-summary")).toBe("Ready to export: 2 of 16 patterns at 126 BPM, 1 Flex slots, 2.00 KiB of 64.0 MiB Flex RAM at 24-bit.");
    expect(view.text("plan-issues")).toContain("FILL trigs are left out (A01)");
  });

  it("exports exactly the planned bank and reports what preflight checked", async () => {
    const view = await mount();
    await view.click("add-family-fam-G");
    expect(view.q("export-bank").disabled).toBe(true);
    await view.set("set-name", "MYSET", "input");
    await view.set("project-name", "PROJ", "input");
    const button = view.q("export-bank");
    button.click();
    button.click();
    await flush();
    expect(view.of("banks.build")).toEqual([{ ...(view.of("banks.preview_plan").at(-1) as object), set_name: "MYSET", project_name: "PROJ" }]);
    expect(view.text("build-result")).toContain("Exported 2 patterns and 3 samples to /card/MYSET.");
    expect(view.text("build-result")).toContain("listing passed, project passed, card parent folder pending");
    // The result belongs to the bank as it was.
    await view.click("slot-remove-A01");
    expect(view.find("build-result")).toBeNull();
  });

  it("does not export a plan with errors, or while an edit is being checked", async () => {
    let ready = false;
    let release = () => {};
    let hold = false;
    const view = await mount(library(), (handler) => (method, params) => {
      const answer = handler(method, params);
      if (method !== "banks.preview_plan" || !answer || !("ok" in answer) || !answer.ok) return answer;
      const edited: RpcEnvelope = { ok: true, result: { ...(answer.result as object), ready } };
      return hold ? new Promise((resolve) => (release = () => resolve(edited))) : edited;
    });
    await view.set("set-name", "S", "input");
    await view.set("project-name", "P", "input");
    await view.click(p(1, "add"));
    expect(view.text("plan-summary")).toContain("Cannot be exported yet");
    expect(view.q("export-bank").disabled).toBe(true);
    ready = true;
    await view.click(p(2, "add"));
    expect(view.q("export-bank").disabled).toBe(false);
    hold = true;
    await view.click(p(3, "add"));
    expect(view.q("export-bank").disabled).toBe(true);
    release();
    await flush();
    expect(view.q("export-bank").disabled).toBe(false);
  });

  it("ignores the plan of an older edit", async () => {
    const waiting: (() => void)[] = [];
    const view = await mount(library(), (handler) => (method, params) =>
      method === "banks.preview_plan" ? new Promise((resolve) => waiting.push(() => resolve(handler(method, params)))) : handler(method, params));
    await view.click(p(1, "add"));
    await view.click(p(2, "add"));
    waiting[1]!();
    await flush();
    waiting[0]!();
    await flush();
    expect(view.bank()).toBe("F_A F_B");
  });

  it("explains how to set a test card when the sidecar has none", async () => {
    const lib = library();
    lib.testCard = false;
    const view = await mount(lib);
    await view.click(p(1, "add"));
    await view.set("set-name", "S", "input");
    await view.set("project-name", "P", "input");
    await view.click("export-bank");
    expect(view.text("bank-status")).toContain("GHOSTBREAK_TEST_CARD");
    expect(view.q("export-bank").disabled).toBe(false);
  });

  it("keeps the bank across a tab change and checks it again", async () => {
    const lib = library();
    const draft = new BankDraft();
    const first = await mount(lib, undefined, draft);
    await first.click("add-family-fam-G");
    await first.set("set-name", "KEPT", "input");
    lib.kits = [storedKit(2)];
    const second = await mount(lib, undefined, draft);
    expect(second.bank()).toBe("G_A G_B");
    expect(second.q<HTMLInputElement>("set-name").value).toBe("KEPT");
    expect(second.text("bank-status")).toContain("Kit not found");
    expect(second.q("export-bank").disabled).toBe(true);
    expect(second.q("slot-kit-A01").textContent).toContain("Kit 1 (missing)");
    await second.set("slot-kit-A01", "kit-2");
    await second.set("slot-kit-A02", "kit-2");
    expect(second.q("export-bank").disabled).toBe(true); // no project name yet
    expect(second.text("plan-summary")).toContain("Ready");
  });
});

describe("delete", () => {
  it("asks first, and cancelling deletes nothing", async () => {
    const view = await mount();
    await view.click(p(1, "delete"));
    expect(view.text("confirm-delete-panel")).toContain("Delete pattern F_A? This cannot be undone.");
    expect(document.activeElement).toBe(view.q("cancel-delete"));
    await view.click("cancel-delete");
    expect(view.find("confirm-delete-panel")).toBeNull();
    expect(view.of("patterns.delete")).toEqual([]);
  });

  it("deletes one pattern, stops it, and takes it out of the selection and the bank", async () => {
    const view = await mount();
    await view.click("add-family-fam-F");
    await view.click(p(2, "play"));
    await view.click(p(2, "delete"));
    expect(view.text("confirm-slots")).toContain("A02");
    await view.click("confirm-delete");
    expect(view.of("patterns.delete")).toEqual([{ pattern_id: patternId(2) }]);
    expect(view.names("pattern-list", "data-pattern")).not.toContain(patternId(2));
    expect(view.contexts[0]!.sources[0]!.stopped).toBe(true);
    expect(view.text("audition-selection")).toContain("No pattern selected");
    expect(view.bank()).toBe("F_A F_C F_D");
    expect(view.find("confirm-delete-panel")).toBeNull();
  });

  it("names every member of a family before deleting it, also those a filter hides", async () => {
    const lib = library();
    lib.ratings = [{ target: "pattern", pattern_id: patternId(1), kit_id: null, rating: 5 }];
    const view = await mount(lib);
    await view.set("pattern-min-rating", "5");
    expect(view.names("pattern-list", "data-pattern")).toEqual([patternId(1)]);
    await view.click("delete-family-fam-F");
    expect(view.text("confirm-delete-panel")).toContain("all 4 of its patterns (F_A, F_B, F_C, F_D)");
    await view.click("confirm-delete");
    expect(view.of("patterns.delete")).toEqual([{ family_id: "fam-F" }]);
    expect(lib.patterns.map((item) => item.name)).toEqual(["G_A", "G_B"]);
  });

  it("deletes a kit, stops an audition on it and drops its bank slots", async () => {
    const view = await mount();
    await view.click(p(1, "add"));
    await view.click("select-kit-kit-2");
    await view.click(p(2, "add"));
    await view.click(p(2, "play"));
    await view.click("delete-kit-kit-2");
    await view.click("confirm-delete");
    expect(view.of("kits.delete")).toEqual([{ kit_id: "kit-2" }]);
    expect(view.names("kit-list", "data-kit")).toEqual(["kit-1"]);
    expect(view.contexts[0]!.sources.every((source) => source.stopped)).toBe(true);
    expect(view.of("patterns.audition")).toHaveLength(1);
    expect(view.text("audition-selection")).toContain("built-in synthetic kit");
    expect(view.bank()).toBe("F_A");
  });

  it("offers damaged patterns and kits for deletion", async () => {
    const lib = library();
    lib.unreadablePatterns = [patternId(99)];
    lib.unreadableKits = ["broken"];
    const view = await mount(lib);
    await view.click(p(99, "delete"));
    await view.click("confirm-delete");
    await view.click("delete-broken");
    await view.click("confirm-delete");
    expect(view.of("patterns.delete")).toEqual([{ pattern_id: patternId(99) }]);
    expect(view.of("kits.delete")).toEqual([{ kit_id: "broken" }]);
    expect(view.find("unreadable-patterns")).toBeNull();
    expect(view.find("unreadable-kits")).toBeNull();
  });

  it("runs one delete at a time, and reloads the lists after a failure", async () => {
    let answer = (_envelope: RpcEnvelope) => {};
    const view = await mount(library(), (handler) => (method, params) =>
      method === "patterns.delete" ? new Promise((resolve) => (answer = resolve)) : handler(method, params));
    await view.click(p(1, "delete"));
    view.q("confirm-delete").click();
    expect(view.q("confirm-delete").disabled).toBe(true);
    await view.click(p(2, "delete"));
    expect(view.text("confirm-delete-panel")).toContain("F_A");
    const lists = view.of("patterns.list").length;
    answer({ ok: false, error: { code: -32004, message: "Store error" } });
    await flush();
    expect(view.of("patterns.delete")).toHaveLength(1);
    expect(view.text("delete-status")).toBe("Store error");
    expect(view.of("patterns.list").length).toBe(lists + 1);
    expect(view.names("pattern-list", "data-pattern")).toContain(patternId(1));
  });
});
