// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import { StudioApi } from "../src/renderer/api";
import { SlicePlayer } from "../src/renderer/player";
import { renderPlaybackView } from "../src/renderer/views/playbackView";
import type { ViewContext } from "../src/renderer/views/types";
import { chainPreview } from "./helpers/fixtures";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";
import { fakeBridge, flush } from "./helpers/fakeBridge";

const SHA = chainPreview().wav_sha256;

function mount(handler: Parameters<typeof fakeBridge>[0]) {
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
        return new ArrayBuffer(4);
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
