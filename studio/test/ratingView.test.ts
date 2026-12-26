// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { StudioApi } from "../src/renderer/api";
import { WavPlayer } from "../src/renderer/player";
import { renderRatingView } from "../src/renderer/views/ratingView";
import type { ViewContext } from "../src/renderer/views/types";
import type { RpcEnvelope } from "../src/shared/protocol";
import {
  candidatesPreview,
  patternRender,
  prefsUnavailable,
  ratingPair,
  ratingSummaryEmpty,
} from "./helpers/fixtures";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";
import { fakeBridge, flush } from "./helpers/fakeBridge";

const SHA = patternRender().sha256;
const PAIR = ratingPair();

function mount(handler: (method: string, params: unknown) => RpcEnvelope | Promise<RpcEnvelope>) {
  const { bridge, calls } = fakeBridge(handler);
  const audio = new FakeContext(fakeBuffer(44100));
  const fetched: string[] = [];
  const rates: number[] = [];
  const ctx: ViewContext = {
    api: new StudioApi(bridge),
    createPlayer: () => {
      throw new Error("unused");
    },
    createWavPlayer: (rate) => {
      rates.push(rate);
      return new WavPlayer(audio, async (url) => {
        fetched.push(url);
        return new ArrayBuffer(4);
      });
    },
  };
  const el = renderRatingView(ctx);
  document.body.replaceChildren(el);
  const q = <T extends HTMLElement>(id: string) => el.querySelector<T>(`[data-testid="${id}"]`)!;
  return { el, calls, q, audio, fetched, rates };
}

function defaultHandler(method: string, params: unknown): RpcEnvelope {
  if (method === "prefs.get" || method === "prefs.fit" || method === "prefs.reload") {
    return { ok: true, result: prefsUnavailable() };
  }
  if (method === "rating.summary") return { ok: true, result: ratingSummaryEmpty() };
  if (method === "generate.candidates") {
    const result = candidatesPreview();
    for (const cand of result.candidates) {
      if (cand.preview) cand.preview = { ...cand.preview, path: `/cache/${cand.preview.sha256}.wav` };
    }
    return { ok: true, result };
  }
  if (method === "pattern.render") {
    return { ok: true, result: { ...patternRender(), path: `/cache/${SHA}.wav` } };
  }
  if (method === "rating.pair") {
    return {
      ok: true,
      result: {
        ...PAIR,
        first: { ...PAIR.first, path: `/cache/${PAIR.first.sha256}.wav` },
        second: { ...PAIR.second, path: `/cache/${PAIR.second.sha256}.wav` },
      },
    };
  }
  if (method === "rating.vote") {
    return {
      ok: true,
      result: {
        recorded: true,
        trial_id: PAIR.trial_id,
        session_id: "studio",
        timestamp: "2026-01-01T00:00:00+00:00",
        vote: (params as { vote: string }).vote,
        tags: [],
        notes: null,
        revealed: { "1": "aaa", "2": "bbb" },
        pattern_a_id: "aaa",
        pattern_b_id: "bbb",
        winner_id: (params as { vote: string }).vote === "1" ? "aaa" : (params as { vote: string }).vote === "2" ? "bbb" : null,
      },
    };
  }
  return { ok: false, error: { code: -32601, message: `unexpected ${method}` } };
}

describe("rating view", () => {
  it("loads prefs/summary on mount and repeats the hardware gate notice", async () => {
    const { el, calls, q } = mount(defaultHandler);
    await flush();
    expect(calls.map((c) => c.method).sort()).toEqual(["prefs.get", "rating.summary"]);
    expect(q("gate-notice").textContent).toContain("#110 / #111");
    expect(q("prefs-unavailable").textContent).toContain("No learned preferences");
    expect(el.getAttribute("data-view")).toBe("rating");
  });

  it("generates candidates with preview and lists them for audition", async () => {
    const { q, calls, fetched, rates, audio } = mount(defaultHandler);
    await flush();
    q<HTMLInputElement>("cand-seed").value = "7";
    q<HTMLInputElement>("cand-count").value = "2";
    q("generate-candidates").click();
    await flush();
    const generate = calls.find((c) => c.method === "generate.candidates");
    expect(generate?.params).toMatchObject({
      seed: 7,
      count: 2,
      styles: ["jungle"],
      groove: { intensity: 0.5 },
      rank: true,
      preview: { tempo: 170, scale: "1X" },
    });
    expect(q("cand-table").querySelectorAll("tbody tr")).toHaveLength(2);
    expect(q("cand-summary").textContent).toContain("2 candidates");
    q("audition-0").click();
    await flush();
    expect(fetched[0]).toBe(`gb-audio://cache/${candidatesPreview().candidates[0]!.preview!.sha256}.wav`);
    expect(rates[0]).toBe(candidatesPreview().candidates[0]!.preview!.sample_rate);
    expect(audio.sources[0]!.started?.duration).toBe(candidatesPreview().candidates[0]!.preview!.duration_s);
  });

  it("starts a seeded blind trial, plays both sides, and records a vote", async () => {
    const { q, calls, fetched, audio } = mount(defaultHandler);
    await flush();
    q<HTMLInputElement>("pair-seed").value = "7";
    q<HTMLInputElement>("pair-pairs").value = "1";
    q<HTMLInputElement>("pair-index").value = "0";
    q<HTMLInputElement>("blind-seed").value = "1";
    q("start-seed-trial").click();
    await flush();
    expect(calls.some((c) => c.method === "rating.pair")).toBe(true);
    const pairCall = calls.find((c) => c.method === "rating.pair")!;
    expect(pairCall.params).toMatchObject({
      seed: 7,
      pairs: 1,
      index: 0,
      blind_seed: 1,
      session_id: "studio",
      tempo: 170,
      scale: "1X",
    });
    expect(q("trial-summary").textContent).toContain(PAIR.trial_id.slice(0, 12));
    q("play-first").click();
    await flush();
    expect(fetched).toContain(`gb-audio://cache/${PAIR.first.sha256}.wav`);
    expect(audio.sources[0]!.started).toEqual({ when: 0, offset: 0, duration: PAIR.first.duration_s });
    q("play-second").click();
    await flush();
    expect(fetched).toContain(`gb-audio://cache/${PAIR.second.sha256}.wav`);
    expect(audio.sources[0]!.stopped).toBe(true);
    q("vote-1").click();
    await flush();
    const vote = calls.find((c) => c.method === "rating.vote");
    expect(vote?.params).toMatchObject({ trial_id: PAIR.trial_id, vote: "1" });
    expect(q("vote-revealed").textContent).toContain("Recorded vote 1");
  });

  it("starts a pattern trial from selected A/B candidates", async () => {
    const { q, calls } = mount(defaultHandler);
    await flush();
    q("generate-candidates").click();
    await flush();
    q("pick-a-0").click();
    q("pick-b-1").click();
    expect(q("selection-summary").textContent).toContain("A:");
    q("start-pattern-trial").click();
    await flush();
    const pair = calls.find((c) => c.method === "rating.pair" && (c.params as { pattern_a?: unknown }).pattern_a);
    expect(pair).toBeTruthy();
    const params = pair!.params as { pattern_a: { id: string }; pattern_b: { id: string } };
    expect(params.pattern_a.id).toBe(candidatesPreview().candidates[0]!.pattern_id);
    expect(params.pattern_b.id).toBe(candidatesPreview().candidates[1]!.pattern_id);
  });

  it("fits preferences through prefs.fit without local maths", async () => {
    const { q, calls } = mount(defaultHandler);
    await flush();
    q("fit-prefs").click();
    await flush();
    expect(calls.some((c) => c.method === "prefs.fit")).toBe(true);
    expect(q("prefs-unavailable").textContent).toContain("No learned preferences");
  });

  it("shows a sidecar error on the candidate status line", async () => {
    const { q } = mount((method) => {
      if (method === "generate.candidates") {
        return { ok: false, error: { code: -32602, message: "Invalid params", detail: "count out of range" } };
      }
      return defaultHandler(method, {});
    });
    await flush();
    q("generate-candidates").click();
    await flush();
    expect(q("cand-status").textContent).toBe("Invalid params: count out of range");
  });

  it("refuses a render path that is not a cache WAV", async () => {
    const { q, fetched } = mount((method, params) => {
      if (method === "generate.candidates") {
        const result = candidatesPreview();
        result.candidates[0]!.preview = { ...result.candidates[0]!.preview!, path: "/etc/passwd" };
        return { ok: true, result };
      }
      return defaultHandler(method, params);
    });
    await flush();
    q("generate-candidates").click();
    await flush();
    q("audition-0").click();
    await flush();
    expect(fetched).toHaveLength(0);
    expect(q("cand-status").className).toContain("error");
  });

  describe("overlapping trial and vote requests", () => {
    const OLD = "old-trial-00";
    const NEW = "new-trial-00";
    const FAILED: RpcEnvelope = { ok: false, error: { code: -32000, message: "sidecar failed" } };

    const pairAnswer = (id: string): RpcEnvelope => ({ ok: true, result: { ...PAIR, trial_id: id } });

    /** Mounts the view with rating.pair and rating.vote held until the test answers them, in call order. */
    async function mountHeld() {
      const held: { method: string; answer: (envelope: RpcEnvelope) => void }[] = [];
      const view = mount((method, params) =>
        method === "rating.pair" || method === "rating.vote"
          ? new Promise<RpcEnvelope>((answer) => held.push({ method, answer }))
          : defaultHandler(method, params),
      );
      const settle = async (index: number, method: string, envelope: RpcEnvelope) => {
        expect(held[index]?.method).toBe(method);
        held[index]!.answer(envelope);
        await flush();
      };
      const click = async (id: string) => {
        view.q(id).click();
        await flush();
      };
      await flush();
      return { ...view, settle, click };
    }

    /** As above, with trial OLD on screen (held request 0). */
    async function mountWithOldTrial() {
      const view = await mountHeld();
      await view.click("start-seed-trial");
      await view.settle(0, "rating.pair", pairAnswer(OLD));
      return view;
    }

    type View = Awaited<ReturnType<typeof mountHeld>>;
    const voteAnswer = (vote = "1") => defaultHandler("rating.vote", { vote });

    function expectUnrated({ q }: View, id: string): void {
      expect(q("trial-summary").textContent).toContain(id);
      expect(q("vote-revealed")).toBeNull();
      for (const vote of ["1", "2", "t", "x"]) expect(q(`vote-${vote}`).hasAttribute("disabled")).toBe(false);
    }

    it.each([
      ["vote, then start; vote answered first", ["vote-1", "start-seed-trial"], ["vote", "pair"]],
      ["vote, then start; pair answered first", ["vote-1", "start-seed-trial"], ["pair", "vote"]],
      ["start, then vote; vote answered first", ["start-seed-trial", "vote-1"], ["vote", "pair"]],
      ["start, then vote; pair answered first", ["start-seed-trial", "vote-1"], ["pair", "vote"]],
    ])("leaves the new trial open for rating: %s", async (_name, clicks, answers) => {
      const view = await mountWithOldTrial();
      for (const id of clicks) await view.click(id);
      for (const answer of answers) {
        const index = clicks.indexOf(answer === "vote" ? "vote-1" : "start-seed-trial") + 1;
        await view.settle(index, `rating.${answer}`, answer === "vote" ? voteAnswer() : pairAnswer(NEW));
      }
      expectUnrated(view, NEW);
      expect(view.calls.find((c) => c.method === "rating.vote")?.params).toMatchObject({ trial_id: OLD });

      await view.click("vote-2");
      expect(view.calls.filter((c) => c.method === "rating.vote")[1]?.params).toMatchObject({ trial_id: NEW, vote: "2" });
      await view.settle(3, "rating.vote", voteAnswer("2"));
      expect(view.q("vote-revealed").textContent).toContain("Recorded vote 2");
    });

    it("refreshes preferences for a vote answered after its trial was replaced", async () => {
      const view = await mountWithOldTrial();
      await view.click("vote-1");
      await view.click("start-seed-trial");
      await view.settle(2, "rating.pair", pairAnswer(NEW));
      const before = view.calls.filter((c) => c.method === "prefs.get").length;
      await view.settle(1, "rating.vote", voteAnswer());
      expect(view.calls.filter((c) => c.method === "prefs.get")).toHaveLength(before + 1);
    });

    it("sends tags and notes entered for the old trial while the new pair renders, then resets them", async () => {
      const view = await mountWithOldTrial();
      await view.click("start-seed-trial");
      view.q<HTMLInputElement>("tag-stiff").checked = true;
      view.q<HTMLInputElement>("vote-notes").value = "old";
      await view.click("vote-1");
      expect(view.calls.at(-1)?.params).toMatchObject({ trial_id: OLD, tags: ["stiff"], notes: "old" });
      await view.settle(1, "rating.pair", pairAnswer(NEW));
      expect(view.q<HTMLInputElement>("tag-stiff").checked).toBe(false);
      expect(view.q<HTMLInputElement>("vote-notes").value).toBe("");
    });

    it("keeps the newest trial when an earlier pair request is answered last", async () => {
      const view = await mountHeld();
      await view.click("start-seed-trial");
      await view.click("start-seed-trial");
      await view.settle(1, "rating.pair", pairAnswer(NEW));
      await view.click("vote-1");
      await view.settle(2, "rating.vote", voteAnswer());
      await view.settle(0, "rating.pair", pairAnswer(OLD));
      expect(view.q("trial-summary").textContent).toContain(NEW);
      expect(view.q("vote-revealed").textContent).toContain("Recorded vote 1");
    });

    it("ignores a superseded pair request that fails", async () => {
      const view = await mountHeld();
      await view.click("start-seed-trial");
      await view.click("start-seed-trial");
      await view.settle(1, "rating.pair", pairAnswer(NEW));
      await view.settle(0, "rating.pair", FAILED);
      expectUnrated(view, NEW);
      expect(view.q("trial-status").textContent).toBe("");
    });

    it("keeps a pending trial when a later start is refused before it is sent", async () => {
      const view = await mountHeld();
      await view.click("start-seed-trial");
      await view.click("start-pattern-trial");
      expect(view.q("trial-status").textContent).toContain("pick two different candidates");
      await view.settle(0, "rating.pair", pairAnswer(NEW));
      expectUnrated(view, NEW);
    });

    it("keeps the old trial voted, and the error shown, when the new pair fails", async () => {
      const view = await mountWithOldTrial();
      await view.click("vote-1");
      await view.click("start-seed-trial");
      await view.settle(2, "rating.pair", FAILED);
      await view.settle(1, "rating.vote", voteAnswer());
      expect(view.q("trial-status").textContent).toContain("sidecar failed");
      expect(view.q("trial-summary").textContent).toContain(OLD);
      expect(view.q("vote-revealed").textContent).toContain("Recorded vote 1");
      expect(view.q("vote-1").hasAttribute("disabled")).toBe(true);
    });
  });
});
