import { describe, expect, it } from "vitest";
import { SlicePlayer, WavPlayer, type PlayState, type WavPlayState } from "../src/renderer/player";
import { chainPreview, patternRender } from "./helpers/fixtures";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";

async function loaded() {
  const ctx = new FakeContext(fakeBuffer());
  const urls: string[] = [];
  const player = new SlicePlayer(ctx, async (url) => {
    urls.push(url);
    return new ArrayBuffer(8);
  });
  const playback = chainPreview();
  await player.load("gb-audio://cache/x.wav", playback);
  return { ctx, player, playback, urls };
}

describe("SlicePlayer", () => {
  it("decodes the chain WAV once and plays a slice from start_s for duration_s", async () => {
    const { ctx, player, playback, urls } = await loaded();
    await player.playSlice(1);
    const slice = playback.slices[1]!;
    expect(urls).toEqual(["gb-audio://cache/x.wav"]);
    expect(ctx.decoded).toBe(1);
    expect(ctx.sources[0]!.started).toEqual({ when: 0, offset: slice.start_s, duration: slice.duration_s });
    expect(player.state).toEqual({ mode: "slice", index: 1 });
  });

  it("plays the full chain from zero for the whole duration", async () => {
    const { ctx, player, playback } = await loaded();
    await player.playChain();
    expect(ctx.sources[0]!.started).toEqual({ when: 0, offset: 0, duration: playback.duration_s });
    expect(player.state).toEqual({ mode: "chain" });
  });

  it("stops the previous source before starting another and reports state changes", async () => {
    const { ctx, player } = await loaded();
    const states: PlayState[] = [];
    player.onChange((s) => states.push(s));
    await player.playSlice(0);
    await player.playSlice(2);
    expect(ctx.sources[0]!.stopped).toBe(true);
    player.stop();
    expect(states.map((s) => s.mode)).toEqual(["idle", "slice", "idle", "slice", "idle"]);
  });

  it("returns to idle when the source ends, and ignores a stale end", async () => {
    const { ctx, player } = await loaded();
    await player.playSlice(0);
    const first = ctx.sources[0]!;
    await player.playSlice(1);
    first.onended?.();
    expect(player.state).toEqual({ mode: "slice", index: 1 });
    ctx.sources[1]!.onended?.();
    expect(player.state).toEqual({ mode: "idle" });
  });

  it("tracks the playhead in chain frames", async () => {
    const { ctx, player, playback } = await loaded();
    expect(player.positionFrame()).toBeNull();
    await player.playSlice(1);
    ctx.currentTime = 0.1;
    const expected = Math.round((playback.slices[1]!.start_s + 0.1) * playback.sample_rate);
    expect(player.positionFrame()).toBe(expected);
  });

  it("refuses to play before a chain is loaded or for a missing slice", async () => {
    const player = new SlicePlayer(new FakeContext(fakeBuffer()), async () => new ArrayBuffer(0));
    await expect(player.playChain()).rejects.toThrow("no chain loaded");
    const { player: ready } = await loaded();
    await expect(ready.playSlice(99)).rejects.toThrow("no slice 99");
  });
});

describe("WavPlayer", () => {
  it("decodes a break WAV once and plays it from the start for its duration", async () => {
    const ctx = new FakeContext(fakeBuffer());
    const urls: string[] = [];
    const player = new WavPlayer(ctx, async (url) => {
      urls.push(url);
      return new ArrayBuffer(8);
    });
    const render = patternRender();
    await player.load(`gb-audio://cache/${render.sha256}.wav`, render.duration_s);
    const states: WavPlayState[] = [];
    player.onChange((state) => states.push(state));
    await player.play("first");
    expect(urls).toEqual([`gb-audio://cache/${render.sha256}.wav`]);
    expect(ctx.decoded).toBe(1);
    expect(ctx.sources[0]!.started).toEqual({ when: 0, offset: 0, duration: render.duration_s });
    expect(player.state).toEqual({ mode: "playing", label: "first" });
    player.stop();
    expect(states.map((s) => s.mode)).toEqual(["idle", "playing", "idle"]);
  });

  it("refuses to play before a WAV is loaded", async () => {
    const player = new WavPlayer(new FakeContext(fakeBuffer()), async () => new ArrayBuffer(0));
    await expect(player.play("x")).rejects.toThrow("no audio loaded");
  });
});
