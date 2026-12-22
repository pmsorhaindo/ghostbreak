import { describe, expect, it } from "vitest";
import { StudioRpcError } from "../src/renderer/api";
import { PatternAudition, auditionParams, type AuditionRequest, type AuditionState } from "../src/renderer/patternAudition";
import { WavPlayer, type AudioBufferLike } from "../src/renderer/player";
import type { PatternAuditionParams, PatternAuditionResult } from "../src/shared/patternBankWire";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";
import { flush } from "./helpers/fakeBridge";
import { FakeLibrary, patternId } from "./helpers/fakeLibrary";

const REQUEST: AuditionRequest = { patternId: patternId(1), kitId: "kit-1", fill: false, scale: "1X" };

function render(params: PatternAuditionParams, over: Partial<PatternAuditionResult> = {}): PatternAuditionResult {
  const envelope = new FakeLibrary().handle("patterns.audition", params);
  return { ...((envelope as { result: PatternAuditionResult }).result), ...over };
}

/** Renders and fetches wait until the test lets them go. */
function setup(options: { manual?: boolean } = {}) {
  const contexts: FakeContext[] = [];
  const renders: { params: PatternAuditionParams; resolve(over?: Partial<PatternAuditionResult>): void; reject(error: unknown): void }[] = [];
  const fetched: string[] = [];
  let fetchBytes = async (_url: string) => new ArrayBuffer(4);
  const states: AuditionState[] = [];
  const audition = new PatternAudition(
    {
      render: (params) =>
        new Promise((resolve, reject) => {
          renders.push({ params, resolve: (over) => resolve(render(params, over)), reject });
          if (!options.manual) resolve(render(params));
        }),
      createPlayer: () => {
        const context = new FakeContext(fakeBuffer());
        contexts.push(context);
        return new WavPlayer(context, (url) => {
          fetched.push(url);
          return fetchBytes(url);
        });
      },
    },
    (state) => states.push(state),
  );
  const sounding = () => contexts.flatMap((c) => c.sources).filter((s) => s.started !== null && !s.stopped);
  return { audition, contexts, renders, fetched, states, sounding, setFetch: (f: typeof fetchBytes) => (fetchBytes = f) };
}

describe("auditionParams", () => {
  it("maps FILL, and leaves out what is not chosen", () => {
    expect(auditionParams(REQUEST)).toEqual({ pattern_id: patternId(1), kit_id: "kit-1", scale: "1X", fill_active: false });
    expect(auditionParams({ ...REQUEST, fill: true, tempo: 90 })).toMatchObject({ fill_active: true, tempo: 90 });
    expect(auditionParams({ ...REQUEST, kitId: null })).not.toHaveProperty("kit_id");
  });
});

describe("PatternAudition", () => {
  it("swaps FILL in at the current position and keeps the old render sounding until then", async () => {
    const { audition, contexts, renders, sounding } = setup({ manual: true });
    void audition.play(REQUEST);
    renders[0]!.resolve();
    await flush();
    const context = contexts[0]!;
    context.currentTime = 4;
    void audition.change({ fill: true });
    await flush();
    expect(audition.state.status).toBe("loading");
    expect(sounding()).toEqual([context.sources[0]]);
    context.currentTime = 4.5;
    renders[1]!.resolve();
    await flush();
    expect(renders[1]!.params.fill_active).toBe(true);
    expect(sounding()).toEqual([context.sources[1]]);
    expect(context.sources[1]!.started).toEqual({ when: 0, offset: 4.5, duration: 5.5 });
    // The position carries over a second change too.
    context.currentTime = 6;
    void audition.change({ kitId: "kit-2" });
    renders[2]!.resolve();
    await flush();
    expect(context.sources[2]!.started?.offset).toBe(6);
    expect(audition.state).toMatchObject({ status: "playing", request: { fill: true, kitId: "kit-2" } });
  });

  it("starts another pattern from the beginning and stops the old one at once", async () => {
    const { audition, contexts, renders, sounding } = setup({ manual: true });
    void audition.play(REQUEST);
    renders[0]!.resolve();
    await flush();
    contexts[0]!.currentTime = 3;
    void audition.play({ ...REQUEST, patternId: patternId(2) });
    expect(sounding()).toEqual([]);
    renders[1]!.resolve();
    await flush();
    expect(sounding()[0]!.started?.offset).toBe(0);
  });

  it("plays only the latest of several requests, whatever order the renders finish in", async () => {
    const { audition, contexts, renders } = setup({ manual: true });
    void audition.play(REQUEST);
    void audition.change({ fill: true });
    void audition.change({ fill: false });
    void audition.change({ fill: true });
    for (const i of [3, 1, 0, 2]) {
      renders[i]!.resolve();
      await flush();
    }
    expect(contexts).toHaveLength(1);
    expect(contexts[0]!.sources).toHaveLength(1);
    expect(renders).toHaveLength(4);
    expect(audition.state).toMatchObject({ status: "playing", request: { fill: true } });
  });

  it("does not start a swap that a newer change overtook while its WAV was loading", async () => {
    const { audition, contexts, renders, setFetch } = setup({ manual: true });
    void audition.play(REQUEST);
    renders[0]!.resolve();
    await flush();
    let release = () => {};
    setFetch(() => new Promise((resolve) => (release = () => resolve(new ArrayBuffer(4)))));
    void audition.change({ fill: true });
    renders[1]!.resolve();
    await flush();
    void audition.change({ fill: false });
    release();
    await flush();
    expect(contexts[0]!.sources).toHaveLength(1);
    renders[2]!.resolve();
    await flush();
    release();
    await flush();
    expect(contexts[0]!.sources).toHaveLength(2);
    expect(audition.state).toMatchObject({ status: "playing", request: { fill: false } });
  });

  it("stays silent when stopped during a render, a fetch or a swap", async () => {
    const { audition, renders, setFetch, sounding } = setup({ manual: true });
    void audition.play(REQUEST);
    audition.stop();
    renders[0]!.resolve();
    await flush();
    expect(sounding()).toEqual([]);

    let release = () => {};
    setFetch(() => new Promise((resolve) => (release = () => resolve(new ArrayBuffer(4)))));
    void audition.play(REQUEST);
    renders[1]!.resolve();
    await flush();
    audition.stop();
    release();
    await flush();
    expect(sounding()).toEqual([]);
    expect(audition.state).toEqual({ status: "idle" });
  });

  it("ignores FILL while nothing plays", async () => {
    const { audition, renders } = setup();
    await audition.change({ fill: true });
    expect(renders).toHaveLength(0);
    expect(audition.state).toEqual({ status: "idle" });
  });

  it("goes idle when the render ends, but not when the old one ends during a swap", async () => {
    const { audition, contexts, renders } = setup({ manual: true });
    void audition.play(REQUEST);
    renders[0]!.resolve();
    await flush();
    void audition.change({ fill: true });
    contexts[0]!.sources[0]!.onended!();
    expect(audition.state.status).toBe("loading");
    renders[1]!.resolve();
    await flush();
    expect(contexts[0]!.sources[1]!.started?.offset).toBe(0);
    contexts[0]!.sources[1]!.onended!();
    expect(audition.state).toEqual({ status: "idle" });
  });

  it("stops and reports a failed render, a bad path and a missing WAV; a stale failure is ignored", async () => {
    const { audition, renders, sounding, setFetch } = setup({ manual: true });
    void audition.play(REQUEST);
    renders[0]!.resolve();
    await flush();
    void audition.change({ fill: true });
    renders[1]!.reject(new StudioRpcError(-32005, "Kit not found", "no stored kit"));
    await flush();
    expect(audition.state).toEqual({ status: "error", message: "Kit not found: no stored kit" });
    expect(sounding()).toEqual([]);

    void audition.play(REQUEST);
    renders[2]!.resolve({ path: "/etc/passwd" });
    await flush();
    expect(audition.state).toMatchObject({ status: "error", message: "render path is not a cache WAV" });

    setFetch(() => Promise.reject(new StudioRpcError(404, "Cached audio is missing")));
    void audition.play(REQUEST);
    renders[3]!.resolve();
    await flush();
    expect(audition.state).toMatchObject({ status: "error", message: "Cached audio is missing" });

    setFetch(async () => new ArrayBuffer(4));
    void audition.play(REQUEST);
    void audition.play(REQUEST);
    renders[5]!.resolve();
    await flush();
    renders[4]!.reject(new Error("late"));
    await flush();
    expect(audition.state.status).toBe("playing");
  });

  it("uses one AudioContext for many auditions and closes it when the sample rate changes", async () => {
    const { audition, contexts, renders } = setup({ manual: true });
    for (let i = 0; i < 20; i++) {
      void audition.play(REQUEST);
      renders[i]!.resolve();
      await flush(2);
    }
    expect(contexts).toHaveLength(1);
    void audition.play(REQUEST);
    renders[20]!.resolve({ sample_rate: 48000 });
    await flush();
    expect(contexts.map((context) => context.closed)).toEqual([1, 0]);
    expect(audition.state.status).toBe("playing");
  });

  it("knows which pattern and kit are in use", async () => {
    const { audition } = setup();
    expect(audition.uses("kit-1")).toBe(false);
    await audition.play(REQUEST);
    expect([audition.uses(patternId(1)), audition.uses("kit-1"), audition.uses("kit-2")]).toEqual([true, true, false]);
    audition.stop();
    expect(audition.uses("kit-1")).toBe(false);
  });
});

describe("WavPlayer disposal", () => {
  it("closes its AudioContext once, and work the closing broke stays quiet", async () => {
    const context = new FakeContext(fakeBuffer());
    let failDecode = (_error: Error) => {};
    context.decodeAudioData = () => new Promise<AudioBufferLike>((_, reject) => (failDecode = reject));
    const player = new WavPlayer(context, async () => new ArrayBuffer(4));
    const swap = player.swap("u", 1, "x");
    await flush();
    player.dispose();
    player.dispose();
    failDecode(new Error("context closed"));
    await expect(swap).resolves.toBe(false);
    await expect(player.swap("u", 1, "x")).resolves.toBe(false);
    expect(context.closed).toBe(1);
    expect(context.sources).toHaveLength(0);
  });
});
