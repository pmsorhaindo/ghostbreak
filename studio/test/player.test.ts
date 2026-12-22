import { describe, expect, it } from "vitest";
import { SlicePlayer, WavPlayer, type AudioBufferLike, type PlayState, type WavPlayState } from "../src/renderer/player";
import { chainPreview, patternRender } from "./helpers/fixtures";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";
import { flush } from "./helpers/fakeBridge";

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

describe("superseded playback", () => {
  /** A WavPlayer whose fetches finish only when the test says so. */
  function deferred() {
    const ctx = new FakeContext(fakeBuffer());
    const buffers = new Map<ArrayBuffer, AudioBufferLike>();
    ctx.decodeAudioData = async (bytes?: ArrayBuffer) => buffers.get(bytes!)!;
    const finish: Record<string, () => void> = {};
    const decoded: Record<string, AudioBufferLike> = { a: fakeBuffer(10), b: fakeBuffer(20) };
    const player = new WavPlayer(ctx, (url) =>
      new Promise((resolve) => {
        finish[url] = () => {
          const bytes = new ArrayBuffer(8);
          buffers.set(bytes, decoded[url]!);
          resolve(bytes);
        };
      }),
    );
    const audition = async (url: string) => {
      if ((await player.load(url, 1)) !== null) await player.play(url);
    };
    return { ctx, player, finish, decoded, audition };
  }

  it("plays only the last WAV asked for, whichever load finishes first", async () => {
    for (const order of [["a", "b"], ["b", "a"]] as const) {
      const { ctx, player, finish, decoded, audition } = deferred();
      const both = [audition("a"), audition("b")];
      finish[order[0]]!();
      await flush();
      finish[order[1]]!();
      await Promise.all(both);
      expect(ctx.sources).toHaveLength(1);
      expect(ctx.sources[0]!.buffer).toBe(decoded.b);
      expect(player.state).toEqual({ mode: "playing", label: "b" });
    }
  });

  it("does not start after stop was pressed during the load", async () => {
    const { ctx, player, finish, audition } = deferred();
    const pending = audition("a");
    player.stop();
    finish.a!();
    await pending;
    expect(ctx.sources).toHaveLength(0);
    expect(player.state).toEqual({ mode: "idle" });
  });

  it("starts one source for two rapid slice clicks", async () => {
    const { ctx, player } = await loaded();
    await Promise.all([player.playSlice(0), player.playSlice(1)]);
    expect(ctx.sources).toHaveLength(1);
    expect(player.state).toEqual({ mode: "slice", index: 1 });
  });
});

describe("dispose", () => {
  const players = {
    WavPlayer: (ctx: FakeContext, fetch: () => Promise<ArrayBuffer>) => {
      const player = new WavPlayer(ctx, fetch);
      return { player, load: () => player.load("u", 1), play: () => player.play("x") };
    },
    SlicePlayer: (ctx: FakeContext, fetch: () => Promise<ArrayBuffer>) => {
      const player = new SlicePlayer(ctx, fetch);
      return { player, load: () => player.load("u", chainPreview()), play: () => player.playChain() };
    },
  };

  for (const [name, create] of Object.entries(players)) {
    it(`${name} stops its source and closes its audio context once`, async () => {
      const ctx = new FakeContext(fakeBuffer());
      const { player, load, play } = create(ctx, async () => new ArrayBuffer(4));
      await load();
      await play();
      player.dispose();
      player.dispose();
      expect(ctx.sources[0]!.stopped).toBe(true);
      expect(ctx.closed).toBe(1);
      await expect(load()).resolves.toBeNull();
      await play();
      expect(ctx.sources).toHaveLength(1);
    });

    it(`${name} stays quiet when the closed context rejects work already under way`, async () => {
      const ctx = new FakeContext(fakeBuffer());
      const { player, load, play } = create(ctx, async () => new ArrayBuffer(4));
      await load();
      let fail = () => {};
      ctx.resume = () => new Promise((_, reject) => (fail = () => reject(new Error("closed"))));
      const playing = play();
      player.dispose();
      fail();
      await expect(playing).resolves.toBeUndefined();

      const other = create(new FakeContext(fakeBuffer()), () => new Promise((_, reject) => (fail = () => reject(new Error("closed")))));
      const loading = other.load();
      other.player.dispose();
      fail();
      await expect(loading).resolves.toBeNull();
    });

    it(`${name} still reports a decode or resume failure of its own`, async () => {
      const ctx = new FakeContext(fakeBuffer());
      const { load, play } = create(ctx, async () => new ArrayBuffer(4));
      await load();
      ctx.resume = () => Promise.reject(new Error("no device"));
      await expect(play()).rejects.toThrow("no device");
      ctx.decodeAudioData = () => Promise.reject(new Error("bad wav"));
      await expect(load()).rejects.toThrow("bad wav");
    });
  }
});
