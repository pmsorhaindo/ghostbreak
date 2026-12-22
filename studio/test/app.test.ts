// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import { StudioApi, StudioRpcError, fetchAudioBytes } from "../src/renderer/api";
import { VIEWS, mountApp } from "../src/renderer/app";
import { WavPlayer } from "../src/renderer/player";
import type { StudioView } from "../src/renderer/views/types";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";
import { fakeBridge } from "./helpers/fakeBridge";

const emptyPrefs = { available: false as const, source: null, space: "pattern" as const };
const emptySummary = {
  total: 0,
  votes: { "1": 0, "2": 0, t: 0, x: 0 },
  fitted: 0,
  ties: 0,
  skipped: 0,
  tags: {},
  patterns: 0,
  sessions: 0,
  first_timestamp: null,
  last_timestamp: null,
  corrupt_count: 0,
  corrupt_lines: [],
};

describe("app shell", () => {
  const { bridge } = fakeBridge((method) => {
    if (method === "prefs.get") return { ok: true, result: emptyPrefs };
    if (method === "rating.summary") return { ok: true, result: emptySummary };
    return { ok: false, error: { code: 1, message: "x" } };
  });
  const ctx = {
    api: new StudioApi(bridge),
    createPlayer: () => {
      throw new Error("unused");
    },
    createWavPlayer: () => {
      throw new Error("unused");
    },
  };

  it("opens the layout planner first and switches views from the tabs", () => {
    const root = document.createElement("div");
    mountApp(root, ctx);
    expect(root.querySelector("[data-view='layout'].view")).not.toBeNull();
    (root.querySelector("[data-testid='tab-playback']") as HTMLButtonElement).click();
    expect(root.querySelector("section[data-view='playback']")).not.toBeNull();
    expect(root.querySelector("[data-testid='tab-playback']")?.getAttribute("aria-selected")).toBe("true");
  });

  it("activates the pattern rating and recipe editor tabs", () => {
    const root = document.createElement("div");
    mountApp(root, ctx);
    const rating = root.querySelector<HTMLButtonElement>("[data-testid='tab-rating']")!;
    expect(rating.disabled).toBe(false);
    expect(rating.textContent).toBe("Pattern rating");
    rating.click();
    expect(root.querySelector("section[data-view='rating']")).not.toBeNull();
    const recipe = root.querySelector<HTMLButtonElement>("[data-testid='tab-recipe']")!;
    expect(recipe.disabled).toBe(false);
    expect(recipe.textContent).toBe("Recipe editor");
    recipe.click();
    expect(root.querySelector("section[data-view='recipe']")).not.toBeNull();
    expect(VIEWS.filter((v) => !v.planned).map((v) => v.id)).toEqual(["layout", "playback", "rating", "recipe", "pattern-bank", "kits"]);
  });

  it("opens the kits tab and tells a view when it closes", () => {
    const root = document.createElement("div");
    mountApp(root, ctx);
    root.querySelector<HTMLButtonElement>("[data-testid='tab-kits']")!.click();
    expect(root.querySelector("section[data-view='kits']")).not.toBeNull();

    let signal: AbortSignal | undefined;
    mountApp(root, ctx, [
      { id: "one", title: "one", render: (viewCtx) => ((signal = viewCtx.signal), document.createElement("section")) },
      { id: "two", title: "two", render: () => document.createElement("section") },
    ]);
    expect(signal?.aborted).toBe(false);
    root.querySelector<HTMLButtonElement>("[data-testid='tab-two']")!.click();
    expect(signal?.aborted).toBe(true);
  });

  it("stops a view's players when another tab opens", () => {
    const root = document.createElement("div");
    const dispose = vi.fn();
    const playing = { ...ctx, createWavPlayer: () => ({ dispose }) as unknown as WavPlayer };
    const view = (id: string, render: StudioView["render"]): StudioView => ({ id, title: id, render });
    mountApp(root, playing, [
      view("one", (viewCtx) => {
        viewCtx.createWavPlayer(44100);
        return document.createElement("section");
      }),
      view("two", () => document.createElement("section")),
    ]);
    expect(dispose).not.toHaveBeenCalled();
    root.querySelector<HTMLButtonElement>("[data-testid='tab-two']")!.click();
    expect(dispose).toHaveBeenCalledTimes(1);
  });

  it("keeps a render that finishes after the tab changed silent, with a new or a reused player", async () => {
    for (const reuse of [false, true]) {
      const root = document.createElement("div");
      const audio = new FakeContext(fakeBuffer());
      const created: WavPlayer[] = [];
      const createWavPlayer = () => {
        const player = new WavPlayer(audio, async () => new ArrayBuffer(4));
        created.push(player);
        return player;
      };
      let finishRpc = () => {};
      const rpc = new Promise<void>((resolve) => (finishRpc = resolve));
      let audition: Promise<void> | undefined;
      mountApp(root, { ...ctx, createWavPlayer }, [
        {
          id: "one",
          title: "one",
          render: (viewCtx) => {
            const early = reuse ? viewCtx.createWavPlayer(44100) : null;
            audition = rpc.then(async () => {
              const player = early ?? viewCtx.createWavPlayer(44100);
              if ((await player.load("u", 1)) !== null) await player.play("late");
            });
            return document.createElement("section");
          },
        },
        { id: "two", title: "two", render: () => document.createElement("section") },
      ]);
      root.querySelector<HTMLButtonElement>("[data-testid='tab-two']")!.click();
      finishRpc();
      await audition;
      expect(created).toHaveLength(1);
      expect(audio.sources).toHaveLength(0);
      expect(audio.closed).toBe(1);
    }
  });
});

describe("fetchAudioBytes", () => {
  it("returns the bytes, and reports a missing WAV instead of decoding the 404 body", async () => {
    const bytes = await fetchAudioBytes("gb-audio://cache/x.wav", async () => new Response("RIFF"));
    expect(bytes.byteLength).toBe(4);
    const missing = fetchAudioBytes("gb-audio://cache/x.wav", async () => new Response("not found", { status: 404 }));
    await expect(missing).rejects.toBeInstanceOf(StudioRpcError);
    await expect(missing).rejects.toThrow("Cached audio is missing");
    await expect(fetchAudioBytes("u", async () => new Response("", { status: 500 }))).rejects.toThrow("could not be read");
  });
});
