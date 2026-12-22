// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import { StudioApi } from "../src/renderer/api";
import { mountApp } from "../src/renderer/app";
import { LIST_PAGE, SCAN_LIMIT } from "../src/renderer/kitApi";
import { WavPlayer } from "../src/renderer/player";
import { kitView } from "../src/renderer/views/kitView";
import type { KitSummary } from "../src/shared/kitWire";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";
import { fakeBridge, flush } from "./helpers/fakeBridge";
import { kitBackend, kitId, rpcError, scanResult, source, summary } from "./helpers/kits";

type Overrides = Parameters<typeof kitBackend>[1];

/** Mounts the view in the real app shell, next to an empty tab to switch to. */
async function mount(kits: KitSummary[] = [], overrides: Overrides = {}, pickFolder?: () => Promise<string | null>) {
  const { store, handler } = kitBackend(kits, overrides);
  const { bridge, calls } = fakeBridge(handler);
  if (pickFolder) bridge.pickFolder = pickFolder;
  const contexts: FakeContext[] = [];
  const el = document.createElement("div");
  document.body.replaceChildren(el);
  mountApp(
    el,
    {
      api: new StudioApi(bridge),
      createPlayer: () => {
        throw new Error("unused");
      },
      createWavPlayer: () => {
        const audio = new FakeContext(fakeBuffer(44100));
        contexts.push(audio);
        return new WavPlayer(audio, async () => new ArrayBuffer(4));
      },
    },
    [kitView, { id: "other", title: "other", render: () => document.createElement("section") }],
  );
  await flush();
  const find = (id: string) => el.querySelector<HTMLElement>(`[data-testid="${id}"]`);
  const q = <T extends HTMLElement = HTMLElement>(id: string): T => {
    const found = find(id);
    if (!found) throw new Error(`no element ${id}`);
    return found as T;
  };
  const click = async (id: string) => {
    q(id).click();
    await flush();
  };
  const set = async (id: string, value: string) => {
    const control = q<HTMLInputElement>(id);
    control.value = value;
    control.dispatchEvent(new Event("change"));
    await flush();
  };
  const sent = (method: string) => calls.filter((call) => call.method === method).map((call) => call.params);
  const rows = () => [...el.querySelectorAll<HTMLElement>("[data-testid='library-table'] tbody tr")].map((row) => row.dataset.kit);
  return { el, store, contexts, find, q, click, set, sent, rows, calls };
}

/** A promise to finish by hand. */
function gate() {
  let open = () => {};
  const passed = new Promise<void>((resolve) => (open = resolve));
  return { open, passed };
}

describe("sample folders", () => {
  it("lists configured and suggested folders", async () => {
    const { q } = await mount();
    expect(q("source-table").textContent).toContain("/samples/packs");
    expect(q("source-table").textContent).toContain("Online");
    expect(q("source-suggested").textContent).toContain("Splice");
  });

  it("folds away a long list of suggestions", async () => {
    const list = (count: number) => () => ({ roots: [], suggested: Array.from({ length: count }, (_, i) => source(`lib${i}`)) });
    const folded = async (count: number) => !(await mount([], { "kits.sources.list": list(count) })).q("source-suggested").closest("details")!.open;
    expect(await folded(5)).toBe(false);
    expect(await folded(6)).toBe(true);
  });

  it("adds typed and suggested folders by sending the whole list", async () => {
    const { q, click, set, sent } = await mount();
    await set("source-path", "/samples/custom");
    await set("source-label", "Mine");
    await click("source-add");
    expect(sent("kits.sources.set")[0]).toEqual({
      roots: [
        { path: "/samples/packs", label: "packs", enabled: true },
        { path: "/samples/custom", label: "Mine", enabled: true },
      ],
    });
    expect(q<HTMLInputElement>("source-path").value).toBe("");
    await click("source-suggest-splice");
    expect((sent("kits.sources.set")[1] as { roots: unknown[] }).roots).toHaveLength(3);
    expect(q("source-table").textContent).toContain("/samples/splice");
  });

  it("disables and removes a folder", async () => {
    const { q, click, sent } = await mount();
    await click("source-use-packs");
    expect(sent("kits.sources.set")[0]).toEqual({ roots: [{ path: "/samples/packs", label: "packs", enabled: false }] });
    expect(q<HTMLButtonElement>("source-scan").disabled).toBe(true);
    await click("source-remove-packs");
    expect(sent("kits.sources.set")[1]).toEqual({ roots: [] });
    expect(q("source-empty")).toBeTruthy();
  });

  it("uses the folder picker when there is one, and does nothing when it is cancelled", async () => {
    expect((await mount()).find("source-browse")).toBeNull();
    const pick = vi.fn<() => Promise<string | null>>().mockResolvedValueOnce(null).mockResolvedValueOnce("/samples/picked");
    const { click, sent } = await mount([], {}, pick);
    await click("source-browse");
    expect(sent("kits.sources.set")).toEqual([]);
    await click("source-browse");
    expect(sent("kits.sources.set")).toHaveLength(1);
  });

  it("shows why a folder was refused and keeps what was typed", async () => {
    const { q, click, set, sent } = await mount([], {
      "kits.sources.set": () => rpcError(-32602, "Invalid params", "a sample root path must be absolute"),
    });
    await click("source-add");
    expect(q("source-status").className).toContain("error");
    expect(sent("kits.sources.set")).toEqual([]);
    await set("source-path", "relative");
    await click("source-add");
    expect(q("source-status").textContent).toContain("must be absolute");
    expect(q<HTMLInputElement>("source-path").value).toBe("relative");
    expect(q("source-table").textContent).toContain("/samples/packs");
  });

  it("allows no edits until the list has loaded, because saving replaces it", async () => {
    let fail = true;
    const { q, click } = await mount([], {
      "kits.sources.list": () => (fail ? rpcError(-32004, "Store error") : { roots: [source("packs")], suggested: [] }),
    });
    expect(q("source-status").textContent).toContain("Store error");
    expect(q<HTMLButtonElement>("source-add").disabled).toBe(true);
    expect(q<HTMLButtonElement>("source-scan").disabled).toBe(true);
    fail = false;
    await click("source-reload");
    expect(q<HTMLButtonElement>("source-add").disabled).toBe(false);
    expect(q<HTMLButtonElement>("source-scan").disabled).toBe(false);
  });

  it("scans in steps until complete and reports counts, gaps and offline folders", async () => {
    const steps = [
      scanResult({ measured: 500, remaining: 20, complete: false }),
      scanResult({
        measured: 20,
        one_shots: { kick: 2, snare: 3 },
        roots: [{ ...source("packs"), audio_files: 1234 }, { ...source("usb", { available: false }), audio_files: 0 }],
      }),
    ];
    const { q, click, sent } = await mount([], { "kits.sources.scan": () => steps.shift() });
    await click("source-scan");
    expect(sent("kits.sources.scan")).toEqual([{ limit: SCAN_LIMIT }, { limit: SCAN_LIMIT }]);
    expect(q("source-status").textContent).toBe("Scan complete.");
    expect(q("scan-summary").textContent).toContain("Measured 520 new files, 0 left");
    expect(q("scan-rejected").textContent).toContain("loop name 4");
    expect(q("scan-notes").textContent).toContain("No usable hat, perc");
    expect(q("scan-notes").textContent).toContain("1 offline");
    expect(q("source-table").textContent).toContain("1,234");
  });

  it("stops a scan on request, when it stalls, and when the view closes", async () => {
    const partial = () => scanResult({ measured: 500, remaining: 900, complete: false });
    let step = gate();
    const stopped = await mount([], { "kits.sources.scan": () => step.passed.then(partial) });
    await stopped.click("source-scan");
    expect(stopped.q<HTMLButtonElement>("source-scan").disabled).toBe(true);
    await stopped.click("source-scan-stop");
    step.open();
    await flush();
    expect(stopped.sent("kits.sources.scan")).toHaveLength(1);
    expect(stopped.q("source-status").textContent).toContain("Scan stopped");
    expect(stopped.q<HTMLButtonElement>("source-scan").disabled).toBe(false);

    const stalled = await mount([], { "kits.sources.scan": () => scanResult({ measured: 0, remaining: 3, complete: false }) });
    await stalled.click("source-scan");
    expect(stalled.sent("kits.sources.scan")).toHaveLength(1);

    step = gate();
    const closed = await mount([], { "kits.sources.scan": () => step.passed.then(partial) });
    await closed.click("source-scan");
    await closed.click("tab-other");
    step.open();
    await flush();
    expect(closed.sent("kits.sources.scan")).toHaveLength(1);
  });
});

describe("generator", () => {
  it("offers the four genres with their own subgenres", async () => {
    const { q, set } = await mount();
    const values = (id: string) => [...q<HTMLSelectElement>(id).options].map((option) => option.value);
    expect(values("kit-genre")).toEqual(["dnb", "jungle", "techno", "house"]);
    expect(values("kit-subgenre")).toEqual(["", "liquid", "neurofunk"]);
    await set("kit-genre", "house");
    expect(values("kit-subgenre")).toEqual(["", "deep"]);
    expect(q("kit-target").textContent).toContain("124 BPM");
    await set("kit-subgenre", "deep");
    expect(q("kit-target").textContent).toContain("122 BPM");
  });

  it("generates into the library and opens the first kit", async () => {
    const { q, set, click, sent, rows } = await mount([summary(1)]);
    await set("kit-genre", "techno");
    await set("kit-subgenre", "peak_time");
    await set("kit-seed", "9");
    await set("kit-count", "2");
    await click("kit-generate");
    expect(sent("kits.generate")).toEqual([{ genre: "techno", subgenre: "peak_time", seed: 9, count: 2 }]);
    expect(q("generate-status").textContent).toBe("Generated 2 kits from seed 9.");
    expect(rows()).toHaveLength(3);
    expect(q("detail-name").textContent).toBe("Kit 100");
    await click(`generated-open-${kitId(101)}`);
    expect(q("detail-name").textContent).toBe("Kit 101");
  });

  it("checks the form before calling the sidecar", async () => {
    const { q, set, click, sent } = await mount();
    await set("kit-count", "9");
    await click("kit-generate");
    expect(q("generate-status").textContent).toContain("1 to 8");
    expect(sent("kits.generate")).toEqual([]);
  });

  it("shows a generation error and can be used again", async () => {
    const { q, click } = await mount([], {
      "kits.generate": () => rpcError(-32602, "Invalid params", "no one-shots available; configure sample sources and scan them first"),
    });
    await click("kit-generate");
    expect(q("generate-status").className).toContain("error");
    expect(q("generate-status").textContent).toContain("scan them first");
    expect(q<HTMLButtonElement>("kit-generate").disabled).toBe(false);
  });

  it("sends one request for a double click", async () => {
    const { q, sent } = await mount();
    q("kit-generate").click();
    q("kit-generate").click();
    await flush();
    expect(sent("kits.generate")).toHaveLength(1);
  });

  it("can retry when the genres did not load", async () => {
    let fail = true;
    const { q, click } = await mount([], { "kits.genres": () => (fail ? rpcError(-32000, "sidecar is not running") : { genres: [] }) });
    expect(q("genres-status").textContent).toContain("not running");
    expect(q<HTMLButtonElement>("kit-generate").disabled).toBe(true);
    expect(q("genres-retry").hidden).toBe(false);
    fail = false;
    await click("genres-retry");
    expect(q("genres-retry").hidden).toBe(true);
  });
});

describe("genre fit", () => {
  it("shows the score, components, slots, reasons and learned preference", async () => {
    const { el, q, click, sent } = await mount([summary(1)]);
    await click(`kit-open-${kitId(1)}`);
    expect(sent("kits.evaluate")).toEqual([{ kit_id: kitId(1), compare: "all" }]);
    expect(q("fit-score").textContent).toBe("82.4");
    expect(q("fit-score").querySelector("meter")!.getAttribute("value")).toBe("82.4");
    const components = [...q("fit-components").querySelectorAll("tr")].map((row) => row.querySelector("strong")!.textContent);
    expect(components).toEqual(["78.2", "90.1", "88.4", "88.0", "—"]);
    const slots = [...el.querySelectorAll<HTMLElement>("[data-testid='slot-table'] tbody tr")].map((row) => row.dataset.role);
    expect(slots).toEqual(["kick", "snare", "hat", "perc", "open_hat"]);
    expect(q("slot-score-snare").textContent).toBe("42.5");
    expect(q("slot-score-perc").textContent).toBe("—");
    expect(q("slot-fields-snare").textContent).toContain("Decay: percentile 95, target 5–35");
    expect(q("fit-strengths").textContent).toContain("kick: sits well");
    expect(q("fit-warnings").textContent).toContain("snare: decay is longer");
    expect(q("fit-comparison").textContent).toContain("Liquid 82.4, House 33.3");
    expect(q("fit-preference").textContent).toContain("62%");
  });

  it("scores the kit against another genre", async () => {
    const { q, click, set, sent } = await mount([summary(1)]);
    await click(`kit-open-${kitId(1)}`);
    await set("fit-target", "house");
    expect(sent("kits.evaluate").at(-1)).toEqual({ kit_id: kitId(1), genre: "house", subgenre: null, compare: "all" });
    expect(q("fit-score").textContent).toBe("33.3");
    await set("fit-target", "techno/peak_time");
    expect(sent("kits.evaluate").at(-1)).toMatchObject({ genre: "techno", subgenre: "peak_time" });
  });

  it("falls back to the stored scores when evaluation fails", async () => {
    const { q, click } = await mount([summary(1)], { "kits.evaluate": () => rpcError(-32004, "Store error") });
    await click(`kit-open-${kitId(1)}`);
    expect(q("detail-status").textContent).toContain("Store error");
    expect(q("fit-score").textContent).toBe("81.5");
    expect(q<HTMLSelectElement>("fit-target").value).toBe("dnb/liquid");
  });

  it("shows only the kit opened last, whichever answer comes first", async () => {
    const slow = gate();
    const { handler } = kitBackend([summary(1), summary(2)]);
    const get = async (params: Record<string, unknown>) => {
      if (params.kit_id === kitId(1)) await slow.passed;
      return handler("kits.get", params);
    };
    const { q, click, sent } = await mount([summary(1), summary(2)], { "kits.get": get });
    await click(`kit-open-${kitId(1)}`);
    await click(`kit-open-${kitId(2)}`);
    slow.open();
    await flush();
    expect(q("detail-name").textContent).toBe("Kit 2");
    expect(sent("kits.evaluate")).toHaveLength(1);
  });

  it("reuses a kit's genre, subgenre and seed in the generator", async () => {
    const { q, click } = await mount([summary(4, { genre: "house", subgenre: "deep" })]);
    await click(`kit-open-${kitId(4)}`);
    await click("kit-reuse");
    expect(["kit-genre", "kit-subgenre", "kit-seed"].map((id) => q<HTMLInputElement>(id).value)).toEqual(["house", "deep", "4"]);
  });
});

describe("audition", () => {
  it("plays each slot through the cache on one audio context", async () => {
    const { q, click, sent, contexts } = await mount([summary(1), summary(2)]);
    await click(`kit-open-${kitId(1)}`);
    await click("audition-kick");
    expect(sent("process.preview")[0]).toEqual({ source: { kind: "path", path: `/app/kits/${kitId(1)}/samples/kick.wav` } });
    expect(q("audition-kick").classList.contains("playing")).toBe(true);
    await click("audition-open_hat");
    expect(q("audition-kick").classList.contains("playing")).toBe(false);
    expect(q("audition-open_hat").classList.contains("playing")).toBe(true);
    await click(`kit-open-${kitId(2)}`);
    await click("audition-snare");
    expect(contexts).toHaveLength(1);
    expect(contexts[0]!.sources.map((item) => item.stopped)).toEqual([true, true, false]);
    await click("audition-stop");
    expect(contexts[0]!.sources[2]!.stopped).toBe(true);
    expect(contexts[0]!.closed).toBe(0);
  });

  it("plays only the last slot asked for, and nothing after Stop", async () => {
    const slow = gate();
    const { handler } = kitBackend();
    const { q, click, contexts } = await mount([summary(1)], {
      "process.preview": async (params) => {
        if ((params.source as { path: string }).path.endsWith("kick.wav")) await slow.passed;
        return handler("process.preview", params);
      },
    });
    await click(`kit-open-${kitId(1)}`);
    await click("audition-kick");
    await click("audition-snare");
    slow.open();
    await flush();
    expect(contexts[0]!.sources).toHaveLength(1);
    expect(q("audition-snare").classList.contains("playing")).toBe(true);

    q("audition-hat").click();
    q("audition-stop").click();
    await flush();
    expect(contexts[0]!.sources).toHaveLength(1);
    expect(q("audition-status").textContent).toBe("");
  });

  it("closes the audio context when the view closes, and stays silent if a preview is still loading", async () => {
    const playing = await mount([summary(1)]);
    await playing.click(`kit-open-${kitId(1)}`);
    await playing.click("audition-kick");
    await playing.click("tab-other");
    expect(playing.contexts[0]!.sources[0]!.stopped).toBe(true);
    expect(playing.contexts[0]!.closed).toBe(1);

    const slow = gate();
    const { handler } = kitBackend();
    const loading = await mount([summary(1)], { "process.preview": (params) => slow.passed.then(() => handler("process.preview", params)) });
    await loading.click(`kit-open-${kitId(1)}`);
    await loading.click("audition-kick");
    await loading.click("tab-other");
    slow.open();
    await flush();
    expect(loading.contexts).toHaveLength(0);
  });

  it("opens and closes one context per visit", async () => {
    const { q, click, contexts } = await mount([summary(1)]);
    for (let visit = 0; visit < 3; visit++) {
      await click("tab-kits");
      await click(`kit-open-${kitId(1)}`);
      await click("audition-kick");
      expect(q("audition-kick").classList.contains("playing")).toBe(true);
      await click("tab-other");
    }
    expect(contexts.map((item) => item.closed)).toEqual([1, 1, 1]);
  });

  it("does not offer a damaged slot", async () => {
    const { q, click, store } = await mount([summary(1)]);
    store.damaged = ["kick"];
    await click(`kit-open-${kitId(1)}`);
    expect(q<HTMLButtonElement>("audition-kick").disabled).toBe(true);
    expect(q<HTMLButtonElement>("audition-snare").disabled).toBe(false);
    expect(q("detail-damaged").textContent).toContain("Kick");
  });

  it("reports a failed preview or a path outside the cache", async () => {
    for (const [answer, text] of [
      [rpcError(-32602, "Invalid params", "source path does not exist: kick.wav"), "does not exist"],
      [{ schema: "ghostbreak.process-preview", path: "/elsewhere/kick.wav", duration_s: 1 }, "not a cache WAV"],
    ] as const) {
      const { q, click, contexts } = await mount([summary(1)], { "process.preview": () => answer });
      await click(`kit-open-${kitId(1)}`);
      await click("audition-kick");
      expect(q("audition-status").className).toContain("error");
      expect(q("audition-status").textContent).toContain(text);
      expect(contexts).toHaveLength(0);
    }
  });
});

describe("rating and learning", () => {
  it("saves stars and thumbs and updates the library", async () => {
    const { q, click, sent } = await mount([summary(1)]);
    await click(`kit-open-${kitId(1)}`);
    q("rate-4").focus();
    await click("rate-4");
    expect(sent("kits.rate")).toEqual([{ kit_id: kitId(1), stars: 4 }]);
    expect(q("rate-4").getAttribute("aria-pressed")).toBe("true");
    expect(document.activeElement).toBe(q("rate-4"));
    expect(q(`kit-rating-${kitId(1)}`).textContent).toBe("★★★★☆");
    await click("rate-down");
    expect(sent("kits.rate")[1]).toEqual({ kit_id: kitId(1), thumbs: "down" });
    expect(q("rate-4").getAttribute("aria-pressed")).toBe("false");
    expect(q(`kit-rating-${kitId(1)}`).textContent).toBe("Thumbs down");
  });

  it("keeps the old rating when saving fails", async () => {
    const { q, click } = await mount([summary(1)], { "kits.rate": () => rpcError(-32004, "Store error") });
    await click(`kit-open-${kitId(1)}`);
    await click("rate-5");
    expect(q("rate-status").textContent).toContain("Store error");
    expect(q("detail-rating").textContent).toBe("Not rated");
    expect(q(`kit-rating-${kitId(1)}`).textContent).toBe("Not rated");
  });

  it("gives a late rating to its own kit, not the one open now", async () => {
    const slow = gate();
    const backend = kitBackend([summary(1), summary(2)]);
    const { q, click } = await mount([summary(1), summary(2)], { "kits.rate": (params) => slow.passed.then(() => backend.handler("kits.rate", params)) });
    await click(`kit-open-${kitId(1)}`);
    await click("rate-5");
    await click(`kit-open-${kitId(2)}`);
    slow.open();
    await flush();
    expect(q("detail-rating").textContent).toBe("Not rated");
    expect(q(`kit-rating-${kitId(1)}`).textContent).toBe("★★★★★");
    expect(q(`kit-rating-${kitId(2)}`).textContent).toBe("Not rated");
  });

  it("learns on request and shows progress", async () => {
    const { q, click, sent } = await mount([summary(1)]);
    expect(sent("kits.learn")).toEqual([]);
    await click("kit-learn");
    expect(q("learn-status").textContent).toContain("Drum & bass updated to revision 1");
    expect(q("learn-progress").textContent).toContain("5.00");
  });

  it("shows a learning error", async () => {
    const { q, click } = await mount([], { "kits.learn": () => rpcError(-32602, "Invalid params", "scan the sample sources before learning") });
    await click("kit-learn");
    expect(q("learn-status").textContent).toContain("scan the sample sources");
    expect(q<HTMLButtonElement>("kit-learn").disabled).toBe(false);
  });
});

describe("library", () => {
  it("filters by genre, subgenre and rating", async () => {
    const rating = { stars: 5, thumbs: null, genre: "dnb", subgenre: null, timestamp: "t" } as const;
    const { q, set, rows } = await mount([summary(1), summary(2, { subgenre: null, rating }), summary(3, { genre: "house", subgenre: "deep" })]);
    expect(rows()).toHaveLength(3);
    expect(q<HTMLSelectElement>("filter-subgenre").disabled).toBe(true);
    await set("filter-genre", "dnb");
    expect(rows()).toEqual([kitId(1), kitId(2)]);
    await set("filter-subgenre", "liquid");
    expect(rows()).toEqual([kitId(1)]);
    await set("filter-genre", "dnb");
    await set("filter-rating", "liked");
    expect(rows()).toEqual([kitId(2)]);
    expect(q("library-summary").textContent).toBe("Showing 1 of 3 kits.");
  });

  it("loads every page of a large library", async () => {
    const { rows, sent } = await mount(Array.from({ length: LIST_PAGE + 1 }, (_, i) => summary(i + 1)));
    expect(sent("kits.list")).toEqual([{ limit: LIST_PAGE, offset: 0 }, { limit: LIST_PAGE, offset: LIST_PAGE }]);
    expect(rows()).toHaveLength(LIST_PAGE + 1);
  });

  it("deletes only after confirmation, then closes the kit and stops its audio", async () => {
    const { q, find, click, sent, rows, contexts } = await mount([summary(1), summary(2)]);
    await click(`kit-open-${kitId(1)}`);
    await click("audition-kick");
    await click(`kit-delete-${kitId(1)}`);
    expect(sent("kits.delete")).toEqual([]);
    expect(document.activeElement).toBe(q("kit-delete-cancel"));
    await click("kit-delete-cancel");
    expect(find("kit-delete-confirm")).toBeNull();
    expect(rows()).toHaveLength(2);

    await click(`kit-delete-${kitId(1)}`);
    await click("kit-delete-confirm");
    expect(sent("kits.delete")).toEqual([{ kit_id: kitId(1) }]);
    expect(rows()).toEqual([kitId(2)]);
    expect(q("detail-empty")).toBeTruthy();
    expect(contexts[0]!.sources[0]!.stopped).toBe(true);
    expect(q("library-status").textContent).toContain("Deleted Kit 1");
  });

  it("drops a deleted kit from the last generated kits, and leaves another open kit alone", async () => {
    const { q, find, click } = await mount([summary(1)]);
    await click("kit-generate");
    await click(`kit-open-${kitId(1)}`);
    await click(`kit-delete-${kitId(100)}`);
    await click("kit-delete-confirm");
    expect(find("generated-kits")).toBeNull();
    expect(q("detail-name").textContent).toBe("Kit 1");
  });

  it("keeps the kit when deletion fails, and drops one that is already gone", async () => {
    let answer = rpcError(-32004, "Store error");
    const { q, click, rows } = await mount([summary(1)], { "kits.delete": () => answer });
    await click(`kit-delete-${kitId(1)}`);
    await click("kit-delete-confirm");
    expect(q("library-status").className).toContain("error");
    expect(rows()).toEqual([kitId(1)]);
    answer = rpcError(-32005, "Kit not found");
    await click(`kit-delete-${kitId(1)}`);
    await click("kit-delete-confirm");
    expect(rows()).toEqual([]);
    expect(q("library-status").textContent).toContain("already gone");
  });

  it("lists unreadable kits and can delete them", async () => {
    const { q, find, click, store, sent } = await mount();
    store.unreadable = [kitId(9)];
    await click("library-refresh");
    expect(q("library-unreadable")).toBeTruthy();
    await click(`kit-delete-${kitId(9)}`);
    await click("kit-delete-confirm");
    expect(sent("kits.delete")).toEqual([{ kit_id: kitId(9) }]);
    expect(find("library-unreadable")).toBeNull();
  });

  it("shows a list error and recovers on refresh", async () => {
    let fail = true;
    const { q, click, rows } = await mount([summary(1)], {
      "kits.list": () => (fail ? rpcError(-32004, "Store error", "a symlink is in the way") : { total: 1, offset: 0, limit: 500, kits: [summary(1)], unreadable: [] }),
    });
    expect(q("library-status").textContent).toContain("symlink");
    fail = false;
    await click("library-refresh");
    expect(rows()).toHaveLength(1);
    expect(q("library-status").textContent).toBe("");
  });
});
