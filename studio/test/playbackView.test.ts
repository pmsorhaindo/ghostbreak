// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import { StudioApi } from "../src/renderer/api";
import { SlicePlayer } from "../src/renderer/player";
import { renderPlaybackView } from "../src/renderer/views/playbackView";
import type { ViewContext } from "../src/renderer/views/types";
import type { RpcEnvelope } from "../src/shared/protocol";
import { chainPreview } from "./helpers/fixtures";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";
import { fakeBridge, flush } from "./helpers/fakeBridge";

const SHA = chainPreview().wav_sha256;

function mount(
  handler: Parameters<typeof fakeBridge>[0],
  fetchBytes: (url: string) => Promise<ArrayBuffer> = async () => new ArrayBuffer(4),
) {
  const { bridge, calls } = fakeBridge(handler);
  const audio = new FakeContext(fakeBuffer(2000));
  const fetched: string[] = [];
  const rates: number[] = [];
  const ctx: ViewContext = {
    api: new StudioApi(bridge),
    createPlayer: (rate) => {
      rates.push(rate);
      return new SlicePlayer(audio, async (url) => {
        fetched.push(url);
        return fetchBytes(url);
      });
    },
    createWavPlayer: () => {
      throw new Error("unused");
    },
  };
  const el = renderPlaybackView(ctx);
  document.body.replaceChildren(el);
  const q = <T extends HTMLElement>(id: string) => el.querySelector<T>(`[data-testid="${id}"]`)!;
  return { el, calls, q, audio, fetched, rates };
}

beforeEach(() => {
  HTMLCanvasElement.prototype.getContext = (() => null) as never;
});

describe("playback view", () => {
  it("builds a chain preview from kit.chain_preview and lists every slice", async () => {
    const preview = { ...chainPreview(), path: `/any/dir/${SHA}.wav` };
    const { q, calls, fetched, rates } = mount(() => ({ ok: true, result: preview }));
    q<HTMLInputElement>("chain-guard").value = "64";
    q<HTMLSelectElement>("bits").value = "24";
    q("build-preview").click();
    await flush();
    expect(calls[0]).toEqual({
      method: "kit.chain_preview",
      params: { kit: { kind: "synthetic", family: "bright-clean", seed: 0 }, bits: 24, guard_frames: 64, zero_cross_window: 0 },
    });
    expect(fetched).toEqual([`gb-audio://cache/${SHA}.wav`]);
    expect(rates).toEqual([preview.sample_rate]);
    expect(q("slice-table").querySelectorAll("tbody tr")).toHaveLength(preview.slice_count);
    expect(q("chain-summary").textContent).toContain(`${preview.slice_count} slices`);
    expect(q("playback-results").textContent).toContain("no Octatrack files are written");
    expect(q("playback-results").textContent).not.toContain("/any/dir");
  });

  it("plays one slice or the full chain from the offsets the sidecar returned", async () => {
    const preview = { ...chainPreview(), path: `/c/${SHA}.wav` };
    const { q, audio } = mount(() => ({ ok: true, result: preview }));
    q("build-preview").click();
    await flush();
    q("play-slice-2").click();
    await flush();
    const slice = preview.slices[2]!;
    expect(audio.sources[0]!.started).toEqual({ when: 0, offset: slice.start_s, duration: slice.duration_s });
    expect(q("play-slice-2").classList.contains("playing")).toBe(true);
    q("play-chain").click();
    await flush();
    expect(audio.sources[1]!.started).toEqual({ when: 0, offset: 0, duration: preview.duration_s });
    expect(audio.sources[0]!.stopped).toBe(true);
    q("stop").click();
    expect(audio.sources[1]!.stopped).toBe(true);
    expect(q("play-slice-2").classList.contains("playing")).toBe(false);
  });

  it("plays the slice under a waveform click, snapping gaps to the nearest slice", async () => {
    const preview = { ...chainPreview(), path: `/c/${SHA}.wav` };
    const { q, audio } = mount(() => ({ ok: true, result: preview }));
    q("build-preview").click();
    await flush();
    const canvas = q<HTMLCanvasElement>("waveform");
    canvas.getBoundingClientRect = () => ({ left: 0, width: 1000, top: 0, height: 100, right: 1000, bottom: 100, x: 0, y: 0, toJSON() {} });
    const target = preview.slices[3]!;
    const clientX = ((target.start_frame + 10) / preview.total_frames) * 1000;
    canvas.dispatchEvent(new MouseEvent("click", { clientX }));
    await flush();
    expect(audio.sources[0]!.started?.offset).toBe(target.start_s);
  });

  it("shows a sidecar error", async () => {
    const { q } = mount(() => ({ ok: false, error: { code: -32602, message: "Invalid params", detail: "guard_frames out of range" } }));
    q("build-preview").click();
    await flush();
    expect(q("playback-status").textContent).toBe("Invalid params: guard_frames out of range");
  });

  it("refuses a preview path that is not a cache WAV", async () => {
    const { q, fetched } = mount(() => ({ ok: true, result: { ...chainPreview(), path: "/etc/passwd" } }));
    q("build-preview").click();
    await flush();
    expect(fetched).toHaveLength(0);
    expect(q("playback-status").className).toContain("error");
  });

  it("repeats the Octatrack gate notice", () => {
    const { el } = mount(() => ({ ok: true, result: chainPreview() }));
    expect(el.querySelector('[data-testid="gate-notice"]')?.textContent).toContain("#110 / #111");
  });
});

describe("overlapping builds", () => {
  const shaA = "a".repeat(64);
  const shaB = "b".repeat(64);
  const urlOf = (sha: string) => `gb-audio://cache/${sha}.wav`;
  /** Chain `b` has fewer slices than `a` and starts them later, so a mix-up shows. */
  const chains = {
    a: { ...chainPreview(), path: `/c/${shaA}.wav` },
    b: {
      ...chainPreview(),
      path: `/c/${shaB}.wav`,
      slice_count: 2,
      slices: chainPreview().slices.slice(0, 2).map((slice) => ({ ...slice, start_s: slice.start_s + 5 })),
    },
  };

  /** The nth build gets the nth pending preview; previews and WAV reads end when the test says so. */
  function mountPending() {
    const previews: ((envelope: RpcEnvelope) => void)[] = [];
    const reads = new Map<string, { resolve(bytes: ArrayBuffer): void; reject(error: Error): void }>();
    const view = mount(
      () => new Promise((resolve) => previews.push(resolve)),
      (url) => new Promise((resolve, reject) => reads.set(url, { resolve, reject })),
    );
    const build = async () => {
      view.q("build-preview").click();
      await flush();
    };
    const preview = async (n: number, chain: "a" | "b") => {
      previews[n]!({ ok: true, result: chains[chain] });
      await flush();
    };
    const read = async (sha: string) => {
      reads.get(urlOf(sha))!.resolve(new ArrayBuffer(4));
      await flush();
    };
    const rows = () => view.q("slice-table")?.querySelectorAll("tbody tr").length;
    const playedOffset = async () => {
      view.q("play-slice-1").click();
      await flush();
      return view.audio.sources.at(-1)?.started?.offset;
    };
    return { ...view, previews, reads, build, preview, read, rows, playedOffset };
  }

  it("Stop during a rebuild stops the old chain and lets the new one finish", async () => {
    const { q, audio, build, preview, read, rows, playedOffset } = mountPending();
    await build();
    await preview(0, "a");
    await read(shaA);
    await build();
    await preview(1, "b");
    // The old table still works while the new WAV loads.
    expect(rows()).toBe(chains.a.slice_count);
    expect(await playedOffset()).toBe(chains.a.slices[1]!.start_s);
    q("stop").click();
    expect(audio.sources[0]!.stopped).toBe(true);
    expect(await playedOffset()).toBe(chains.a.slices[1]!.start_s);
    await read(shaB);
    expect(audio.sources[1]!.stopped).toBe(true);
    expect(q("playback-status").textContent).toBe("");
    expect(rows()).toBe(2);
    expect(await playedOffset()).toBe(chains.b.slices[1]!.start_s);
  });

  it("shows and plays the last build when the previews finish out of order", async () => {
    const { q, fetched, build, preview, read, rows, playedOffset } = mountPending();
    await build();
    await build();
    await preview(1, "b");
    await preview(0, "a");
    expect(fetched).toEqual([urlOf(shaB)]);
    expect(q("playback-status").textContent).toBe("Building chain...");
    await read(shaB);
    expect(q("playback-status").textContent).toBe("");
    expect(rows()).toBe(2);
    expect(await playedOffset()).toBe(chains.b.slices[1]!.start_s);
  });

  it("shows and plays the last build when the WAV reads finish out of order", async () => {
    const { build, preview, read, rows, playedOffset } = mountPending();
    await build();
    await preview(0, "a");
    await build();
    await preview(1, "b");
    await read(shaB);
    await read(shaA);
    expect(rows()).toBe(2);
    expect(await playedOffset()).toBe(chains.b.slices[1]!.start_s);
  });

  it("ignores a superseded build that fails, in its preview or its WAV read", async () => {
    const { q, previews, reads, build, preview, read, rows, playedOffset } = mountPending();
    await build();
    await build();
    await preview(1, "a");
    await build();
    await preview(2, "b");
    await read(shaB);
    previews[0]!({ ok: false, error: { code: 1, message: "old preview failed" } });
    reads.get(urlOf(shaA))!.reject(new Error("missing"));
    await flush();
    expect(q("playback-status").textContent).toBe("");
    expect(q("playback-status").className).toBe("status");
    expect(rows()).toBe(2);
    expect(await playedOffset()).toBe(chains.b.slices[1]!.start_s);
  });

  it("silences and clears the old chain when the latest build fails", async () => {
    const { q, audio, reads, build, preview, read, rows, playedOffset } = mountPending();
    await build();
    await preview(0, "a");
    await read(shaA);
    await build();
    await preview(1, "b");
    await playedOffset();
    reads.get(urlOf(shaB))!.reject(new Error("missing"));
    await flush();
    expect(audio.sources[0]!.stopped).toBe(true);
    expect(rows()).toBeUndefined();
    expect(q("playback-status").className).toContain("error");
  });
});
