// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { StudioApi } from "../src/renderer/api";
import { WavPlayer } from "../src/renderer/player";
import { EMPTY_RECIPE, RECIPE_PRESETS } from "../src/renderer/recipeModel";
import { renderRecipeView } from "../src/renderer/views/recipeView";
import type { ViewContext } from "../src/renderer/views/types";
import type { RpcEnvelope } from "../src/shared/protocol";
import type { ProcessCommitResult, ProcessPreviewResult, RecipeDocument } from "../src/shared/wire";
import { FakeContext, fakeBuffer } from "./helpers/fakeAudio";
import { fakeBridge, flush } from "./helpers/fakeBridge";

const SHA_AFTER = "a".repeat(64);
const SHA_BEFORE = "b".repeat(64);

function metrics(frames: number, peak: number) {
  return {
    frames,
    channels: 1,
    sample_rate: 44100,
    duration_s: frames / 44100,
    peak,
    rms: peak / 4,
    loudness_db: -12,
  };
}

function previewResult(recipe: RecipeDocument, sha: string, frames = 18000): ProcessPreviewResult {
  const after = metrics(frames + (recipe.ops.some((op) => op.op === "pad_leading") ? 441 : 0), 0.5);
  return {
    schema: "ghostbreak.process-preview",
    version: 1,
    read_only: true,
    path: `/cache/${sha}.wav`,
    sha256: sha,
    wav_bytes: 1000,
    sample_rate: 44100,
    channels: 1,
    bit_depth: 24,
    frames: after.frames,
    duration_s: after.duration_s,
    peak: after.peak,
    rms: after.rms,
    loudness_db: after.loudness_db,
    before: metrics(frames, 0.9),
    after,
    recipe,
    recipe_name: recipe.ops.length ? "custom" : "default",
    recipe_fingerprint: sha,
    processing: { hpf: recipe.ops.some((op) => op.op === "hpf") },
    pad_leading: recipe.ops.some((op) => op.op === "pad_leading"),
    source: { kind: "synthetic", family: "bright-clean", role: "snare", seed: 3, name: "snare.wav" },
  };
}

function commitResult(recipe: RecipeDocument): ProcessCommitResult {
  return {
    schema: "ghostbreak.process-commit",
    version: 1,
    path: "/card/AUDIO/snare.wav",
    project_path: "../AUDIO/snare.wav",
    source_name: "snare.wav",
    source_sha256: "c".repeat(64),
    sha256: "d".repeat(64),
    sample_rate: 44100,
    channels: 1,
    bit_depth: 24,
    frames: 18000,
    duration_s: 18000 / 44100,
    container: "wav",
    byte_copied: false,
    dither_applied: false,
    recipe,
    recipe_name: recipe.ops.length ? "custom" : "default",
    recipe_fingerprint: "e".repeat(64),
    processing: {},
    pad_leading: recipe.ops.some((op) => op.op === "pad_leading"),
    source: { kind: "synthetic", role: "snare", seed: 3, name: "snare.wav" },
  };
}

function mount(handler: (method: string, params: unknown) => RpcEnvelope | Promise<RpcEnvelope>) {
  const { bridge, calls } = fakeBridge(handler);
  const audio = new FakeContext(fakeBuffer(44100));
  const fetched: string[] = [];
  const ctx: ViewContext = {
    api: new StudioApi(bridge),
    createPlayer: () => {
      throw new Error("unused");
    },
    createWavPlayer: (rate) => {
      expect(rate).toBe(44100);
      return new WavPlayer(audio, async (url) => {
        fetched.push(url);
        return new ArrayBuffer(4);
      });
    },
  };
  const el = renderRecipeView(ctx);
  document.body.replaceChildren(el);
  const q = <T extends HTMLElement>(id: string) => el.querySelector<T>(`[data-testid="${id}"]`)!;
  return { el, calls, q, fetched, audio };
}

describe("recipe view", () => {
  it("shows the hardware gate and padding-policy notices with pad_leading off", () => {
    const { el, q } = mount(() => ({ ok: false, error: { code: 1, message: "unused" } }));
    expect(el.getAttribute("data-view")).toBe("recipe");
    expect(q("gate-notice").textContent).toContain("#110 / #111");
    expect(q("gate-notice").textContent).toMatch(/\.ot/);
    expect(q("pad-policy").textContent).toContain("opt-in");
    expect(q<HTMLSelectElement>("pad-mode").value).toBe("off");
    expect(JSON.parse(q("recipe-json").textContent || "")).toEqual(EMPTY_RECIPE);
  });

  it("applies a DSP preset and live-previews before/after over gb-audio://", async () => {
    const hpfGain = RECIPE_PRESETS.find((p) => p.id === "hpf-gain")!.recipe;
    const { q, calls, fetched, audio } = mount((method, params) => {
      if (method !== "process.preview") return { ok: false, error: { code: -32601, message: method } };
      const recipe = (params as { recipe: RecipeDocument }).recipe;
      const sha = recipe.ops.length ? SHA_AFTER : SHA_BEFORE;
      return { ok: true, result: previewResult(recipe, sha) };
    });

    q<HTMLSelectElement>("recipe-preset").value = "hpf-gain";
    q("recipe-preset").dispatchEvent(new Event("change"));
    expect(JSON.parse(q("recipe-json").textContent || "")).toEqual(hpfGain);
    expect(q("preset-note").textContent).toContain("DSP");

    q("run-preview").click();
    await flush();

    const previews = calls.filter((c) => c.method === "process.preview");
    expect(previews).toHaveLength(2);
    expect(previews[0]?.params).toMatchObject({
      source: { kind: "synthetic", family: "bright-clean", role: "snare", seed: 3 },
      recipe: hpfGain,
      bit_depth: 24,
    });
    expect(previews[1]?.params).toMatchObject({ recipe: EMPTY_RECIPE });
    expect(q("preview-summary").textContent).toContain("pad_leading=false");
    expect(q("metrics-before").textContent).toContain("Peak");
    expect(q("metrics-after").textContent).toContain("Peak");

    q("play-after").click();
    await flush();
    expect(fetched).toContain(`gb-audio://cache/${SHA_AFTER}.wav`);
    expect(audio.decoded).toBeGreaterThan(0);
    expect(audio.sources.some((source) => source.started !== null)).toBe(true);

    q("play-before").click();
    await flush();
    expect(fetched).toContain(`gb-audio://cache/${SHA_BEFORE}.wav`);
  });

  it("loads KitFlags.recipe JSON including an opt-in pad_leading recipe", async () => {
    const pad = RECIPE_PRESETS.find((p) => p.id === "pad-leading-opt-in")!.recipe;
    const { q } = mount(() => ({ ok: false, error: { code: 1, message: "unused" } }));
    q<HTMLTextAreaElement>("kit-flags-json").value = JSON.stringify({ recipe: pad, trim: false });
    q("load-kit-flags").click();
    await flush();
    expect(q<HTMLSelectElement>("pad-mode").value).toBe("ms");
    expect(JSON.parse(q("recipe-json").textContent || "")).toEqual(pad);
    expect(q("recipe-status").textContent).toContain("pad_leading");
  });

  it("commits the current recipe into an AUDIO pool path", async () => {
    const { q, calls } = mount((method, params) => {
      if (method === "process.commit") {
        return { ok: true, result: commitResult((params as { recipe: RecipeDocument }).recipe) };
      }
      return { ok: false, error: { code: -32601, message: method } };
    });
    q<HTMLInputElement>("audio-pool").value = "/card/AUDIO";
    q("run-commit").click();
    await flush();
    expect(calls).toEqual([
      {
        method: "process.commit",
        params: {
          source: { kind: "synthetic", family: "bright-clean", role: "snare", seed: 3 },
          audio_pool: "/card/AUDIO",
          recipe: EMPTY_RECIPE,
          bit_depth: 24,
          container: "wav",
        },
      },
    ]);
    expect(q("commit-summary").textContent).toContain("../AUDIO/snare.wav");
    expect(q("commit-summary").textContent).toContain("pad_leading=false");
  });

  it("surfaces sidecar validation errors without calling commit when the builder is invalid", async () => {
    const { q, calls } = mount(() => ({ ok: false, error: { code: 1, message: "unused" } }));
    q<HTMLInputElement>("op-hpf").checked = true;
    q("op-hpf").dispatchEvent(new Event("change"));
    q<HTMLInputElement>("op-lpf").checked = true;
    q("op-lpf").dispatchEvent(new Event("change"));
    q<HTMLInputElement>("hpf-cutoff").value = "9000";
    q("hpf-cutoff").dispatchEvent(new Event("input"));
    q<HTMLInputElement>("lpf-cutoff").value = "1000";
    q("lpf-cutoff").dispatchEvent(new Event("input"));
    q("run-preview").click();
    await flush();
    expect(calls).toEqual([]);
    expect(q("recipe-status").textContent).toContain("hpf cutoff");
  });

  // [input, op it feeds, op key, fallback]: every number field of the builder.
  const NUMBER_FIELDS = [
    ["pitch-semitones", "pitch_resample", "semitones", 0],
    ["hpf-cutoff", "hpf", "cutoff_hz", 120],
    ["hpf-order", "hpf", "order", 2],
    ["lpf-cutoff", "lpf", "cutoff_hz", 8000],
    ["lpf-order", "lpf", "order", 2],
    ["transient-attack", "transient_shape", "attack_db", 0],
    ["transient-sustain", "transient_shape", "sustain_db", 0],
    ["transient-fast", "transient_shape", "fast_ms", 5],
    ["transient-slow", "transient_shape", "slow_ms", 50],
    ["gate-threshold", "gate_tail", "threshold_db", -60],
    ["gate-hold", "gate_tail", "hold_ms", 10],
    ["gate-release", "gate_tail", "release_ms", 10],
    ["gain-target", "gain_peak", "target_db", -6],
    ["pad-frames", "pad_leading", "frames", 441],
    ["pad-ms", "pad_leading", "ms", 10],
  ] as const;

  function mountWithEveryOp(padMode: "frames" | "ms") {
    const view = mount((method, params) => {
      if (method !== "process.preview") return { ok: false, error: { code: -32601, message: method } };
      return { ok: true, result: previewResult((params as { recipe: RecipeDocument }).recipe, SHA_AFTER) };
    });
    for (const id of ["op-pitch", "op-hpf", "op-lpf", "op-transient", "op-gate"]) view.q<HTMLInputElement>(id).checked = true;
    view.q<HTMLSelectElement>("gain-mode").value = "peak";
    view.q<HTMLSelectElement>("pad-mode").value = padMode;
    const type = (id: string, text: string) => {
      view.q<HTMLInputElement>(id).value = text;
      view.q(id).dispatchEvent(new Event("input"));
    };
    const opValue = (op: string, key: string): unknown => {
      const recipe = JSON.parse(view.q("recipe-json").textContent || "") as RecipeDocument;
      return (recipe.ops.find((item) => item.op === op) as unknown as Record<string, unknown>)[key];
    };
    return { ...view, type, opValue };
  }

  it.each(NUMBER_FIELDS)("falls back when %s is cleared or blank", (id, op, key, fallback) => {
    const { q, type, opValue } = mountWithEveryOp(id === "pad-frames" ? "frames" : "ms");
    const typed = id === "lpf-cutoff" ? 9000 : 7; // The low-pass must stay above the high-pass.
    type(id, String(typed));
    expect(opValue(op, key)).toBe(typed);
    type(id, "");
    expect(opValue(op, key)).toBe(fallback);
    // A number input reports blank text as "", so read whitespace through a text input.
    q<HTMLInputElement>(id).type = "text";
    type(id, "  ");
    expect(opValue(op, key)).toBe(fallback);
  });

  it("previews a cleared gain target at -6 dBFS but keeps an explicit 0", async () => {
    const { q, calls, type, opValue } = mountWithEveryOp("ms");
    type("gain-target", "");
    q("run-preview").click();
    await flush();
    const sent = (calls[0]?.params as { recipe: RecipeDocument }).recipe;
    expect(sent.ops).toContainEqual({ op: "gain_peak", target_db: -6 });

    type("gain-target", "0");
    expect(opValue("gain_peak", "target_db")).toBe(0);
    type("gate-hold", "0");
    expect(opValue("gate_tail", "hold_ms")).toBe(0);
  });
});
