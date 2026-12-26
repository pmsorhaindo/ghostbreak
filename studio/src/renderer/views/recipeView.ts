import { StudioRpcError } from "../api.js";
import { clear, h } from "../dom.js";
import { formatBytes, formatFrames, formatSeconds } from "../format.js";
import { GATE_NOTICE } from "../layoutModel.js";
import type { WavPlayer, WavPlayState } from "../player.js";
import {
  RECIPE_PRESETS,
  buildRecipe,
  defaultRecipeEditorState,
  editorStateFromRecipe,
  parseRecipeOrKitFlags,
  recipeHasPadLeading,
  type RecipeEditorState,
} from "../recipeModel.js";
import { audioUrlForPath } from "../../shared/protocol.js";
import type {
  AudioMetrics,
  ProcessCommitResult,
  ProcessPreviewResult,
  ProcessSource,
  RecipeDocument,
} from "../../shared/wire.js";
import type { StudioView, ViewContext } from "./types.js";

const FAMILIES = ["bright-clean", "dark-lofi"] as const;
const ROLES = ["kick", "snare", "closed_hat", "open_hat", "rim", "clap", "shaker", "ghost_snare"] as const;

function field(label: string, control: HTMLElement): HTMLElement {
  return h("label", { className: "field" }, h("span", {}, label), control);
}

function recipeGateBanner(): HTMLElement {
  return h(
    "div",
    { className: "gate-notice", role: "note", "data-testid": "gate-notice" },
    h("strong", {}, "Audition & pool import only. "),
    "process.preview caches a WAV; process.commit writes one AUDIO pool file with ProcessingRecord provenance. ",
    "No .ot, bank, marker or p-lock writes. ",
    GATE_NOTICE,
  );
}

function paddingPolicyNote(): HTMLElement {
  return h(
    "div",
    { className: "pad-policy", role: "note", "data-testid": "pad-policy" },
    h("strong", {}, "pad_leading is opt-in / off by default. "),
    "Leave it off until the #21 blind listen decides (docs/padding-policy.md). Use micro-timing for within-step offsets.",
  );
}

function metricCell(label: string, value: string): HTMLElement {
  return h("tr", {}, h("th", {}, label), h("td", {}, value));
}

function formatMetric(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

function metricsTable(title: string, metrics: AudioMetrics, testId: string): HTMLElement {
  return h(
    "div",
    { className: "metrics-panel", "data-testid": testId },
    h("h4", {}, title),
    h(
      "table",
      { className: "metrics" },
      h(
        "tbody",
        {},
        metricCell("Frames", formatFrames(metrics.frames)),
        metricCell("Duration", formatSeconds(metrics.duration_s)),
        metricCell("Peak", formatMetric(metrics.peak)),
        metricCell("RMS", formatMetric(metrics.rms)),
        metricCell("Loudness dB", formatMetric(metrics.loudness_db, 2)),
        metricCell("Channels", String(metrics.channels)),
        metricCell("Sample rate", `${metrics.sample_rate} Hz`),
      ),
    ),
  );
}

/** An empty, blank or unreadable input is `fallback`: Number("") would be 0. */
function num(input: HTMLInputElement, fallback: number): number {
  const value = input.value.trim() === "" ? Number.NaN : Number(input.value);
  return Number.isFinite(value) ? value : fallback;
}

export function renderRecipeView(ctx: ViewContext): HTMLElement {
  let state = defaultRecipeEditorState();
  let recipe: RecipeDocument | null = null;
  let afterPreview: ProcessPreviewResult | null = null;
  let beforePreview: ProcessPreviewResult | null = null;
  let commitResult: ProcessCommitResult | null = null;
  let player: WavPlayer | null = null;
  let playingLabel: string | null = null;

  const sourceKind = h(
    "select",
    { id: "source-kind", "data-testid": "source-kind" },
    h("option", { value: "synthetic", selected: true }, "synthetic"),
    h("option", { value: "path" }, "path"),
  ) as HTMLSelectElement;
  const family = h(
    "select",
    { id: "recipe-family", "data-testid": "recipe-family" },
    ...FAMILIES.map((name) => h("option", { value: name, selected: name === "bright-clean" }, name)),
  ) as HTMLSelectElement;
  const role = h(
    "select",
    { id: "recipe-role", "data-testid": "recipe-role" },
    ...ROLES.map((name) => h("option", { value: name, selected: name === "snare" }, name)),
  ) as HTMLSelectElement;
  const seed = h("input", { id: "recipe-seed", type: "number", min: 0, value: 3, "data-testid": "recipe-seed" }) as HTMLInputElement;
  const sourcePath = h("input", {
    id: "source-path",
    type: "text",
    placeholder: "/path/to/hit.wav",
    "data-testid": "source-path",
    disabled: true,
  }) as HTMLInputElement;
  const bitDepth = h(
    "select",
    { id: "recipe-bits", "data-testid": "recipe-bits" },
    h("option", { value: "24", selected: true }, "24"),
    h("option", { value: "16" }, "16"),
  ) as HTMLSelectElement;

  const preset = h(
    "select",
    { id: "recipe-preset", "data-testid": "recipe-preset" },
    h("option", { value: "", selected: true }, "Custom / builder"),
    ...RECIPE_PRESETS.map((item) => h("option", { value: item.id }, item.label)),
  ) as HTMLSelectElement;
  const presetNote = h("p", { className: "muted", "data-testid": "preset-note" }, "");
  const kitFlagsJson = h("textarea", {
    id: "kit-flags-json",
    rows: 4,
    "data-testid": "kit-flags-json",
    placeholder: '{"schema":"ghostbreak.recipe","version":1,"ops":[]} or KitFlags JSON with "recipe"',
  }) as HTMLTextAreaElement;

  const leadingSilence = h("input", { type: "checkbox", "data-testid": "op-leading-silence" }) as HTMLInputElement;
  const trimLeading = h("input", { type: "checkbox", "data-testid": "op-trim-leading" }) as HTMLInputElement;
  const trimTail = h("input", { type: "checkbox", "data-testid": "op-trim-tail" }) as HTMLInputElement;
  const foldMono = h("input", { type: "checkbox", "data-testid": "op-fold-mono" }) as HTMLInputElement;
  const shortNames = h("input", { type: "checkbox", "data-testid": "op-short-names" }) as HTMLInputElement;

  const pitchEnabled = h("input", { type: "checkbox", "data-testid": "op-pitch" }) as HTMLInputElement;
  const pitchSemitones = h("input", {
    type: "number",
    min: -24,
    max: 24,
    step: "any",
    value: 0,
    "data-testid": "pitch-semitones",
  }) as HTMLInputElement;

  const hpfEnabled = h("input", { type: "checkbox", "data-testid": "op-hpf" }) as HTMLInputElement;
  const hpfCutoff = h("input", { type: "number", min: 10, max: 20000, step: "any", value: 120, "data-testid": "hpf-cutoff" }) as HTMLInputElement;
  const hpfOrder = h("input", { type: "number", min: 1, max: 8, value: 2, "data-testid": "hpf-order" }) as HTMLInputElement;

  const lpfEnabled = h("input", { type: "checkbox", "data-testid": "op-lpf" }) as HTMLInputElement;
  const lpfCutoff = h("input", { type: "number", min: 10, max: 20000, step: "any", value: 8000, "data-testid": "lpf-cutoff" }) as HTMLInputElement;
  const lpfOrder = h("input", { type: "number", min: 1, max: 8, value: 2, "data-testid": "lpf-order" }) as HTMLInputElement;

  const transientEnabled = h("input", { type: "checkbox", "data-testid": "op-transient" }) as HTMLInputElement;
  const transientAttack = h("input", {
    type: "number",
    min: -12,
    max: 12,
    step: "any",
    value: 0,
    "data-testid": "transient-attack",
  }) as HTMLInputElement;
  const transientSustain = h("input", {
    type: "number",
    min: -12,
    max: 12,
    step: "any",
    value: 0,
    "data-testid": "transient-sustain",
  }) as HTMLInputElement;
  const transientFast = h("input", {
    type: "number",
    min: 0.1,
    max: 20,
    step: "any",
    value: 5,
    "data-testid": "transient-fast",
  }) as HTMLInputElement;
  const transientSlow = h("input", {
    type: "number",
    min: 5,
    max: 500,
    step: "any",
    value: 50,
    "data-testid": "transient-slow",
  }) as HTMLInputElement;

  const gateEnabled = h("input", { type: "checkbox", "data-testid": "op-gate" }) as HTMLInputElement;
  const gateThreshold = h("input", {
    type: "number",
    min: -120,
    max: -6,
    step: "any",
    value: -60,
    "data-testid": "gate-threshold",
  }) as HTMLInputElement;
  const gateHold = h("input", { type: "number", min: 0, max: 500, step: "any", value: 10, "data-testid": "gate-hold" }) as HTMLInputElement;
  const gateRelease = h("input", {
    type: "number",
    min: 1,
    max: 500,
    step: "any",
    value: 10,
    "data-testid": "gate-release",
  }) as HTMLInputElement;

  const gainMode = h(
    "select",
    { "data-testid": "gain-mode" },
    h("option", { value: "none", selected: true }, "off"),
    h("option", { value: "peak" }, "gain_peak"),
    h("option", { value: "hit_loudness" }, "gain_hit_loudness"),
  ) as HTMLSelectElement;
  const gainTarget = h("input", {
    type: "number",
    min: -70,
    max: 0,
    step: "any",
    value: -6,
    "data-testid": "gain-target",
  }) as HTMLInputElement;

  const padMode = h(
    "select",
    { "data-testid": "pad-mode" },
    h("option", { value: "off", selected: true }, "off (default)"),
    h("option", { value: "frames" }, "frames (opt-in)"),
    h("option", { value: "ms" }, "ms (opt-in)"),
  ) as HTMLSelectElement;
  const padFrames = h("input", {
    type: "number",
    min: 1,
    max: 44100,
    value: 441,
    "data-testid": "pad-frames",
  }) as HTMLInputElement;
  const padMs = h("input", {
    type: "number",
    min: 0,
    max: 1000,
    step: "any",
    value: 10,
    "data-testid": "pad-ms",
  }) as HTMLInputElement;

  const audioPool = h("input", {
    id: "audio-pool",
    type: "text",
    placeholder: "/card/AUDIO",
    "data-testid": "audio-pool",
  }) as HTMLInputElement;
  const container = h(
    "select",
    { "data-testid": "commit-container" },
    h("option", { value: "wav", selected: true }, "wav"),
    h("option", { value: "aiff" }, "aiff"),
  ) as HTMLSelectElement;

  const recipeJson = h("pre", { className: "recipe-json", "data-testid": "recipe-json" }, "");
  const status = h("p", { className: "status", role: "status", "data-testid": "recipe-status" });
  const results = h("div", { className: "results", "data-testid": "recipe-results" });
  const commitStatus = h("p", { className: "status", role: "status", "data-testid": "commit-status" });
  const commitBody = h("div", { className: "results", "data-testid": "commit-results" });

  const root = h("section", { className: "view", "data-view": "recipe" });

  function readState(): RecipeEditorState {
    return {
      leadingSilence: leadingSilence.checked,
      trimLeading: trimLeading.checked,
      trimTail: trimTail.checked,
      foldMono: foldMono.checked,
      shortNames: shortNames.checked,
      pitchEnabled: pitchEnabled.checked,
      pitchSemitones: num(pitchSemitones, 0),
      hpfEnabled: hpfEnabled.checked,
      hpfCutoffHz: num(hpfCutoff, 120),
      hpfOrder: Math.round(num(hpfOrder, 2)),
      lpfEnabled: lpfEnabled.checked,
      lpfCutoffHz: num(lpfCutoff, 8000),
      lpfOrder: Math.round(num(lpfOrder, 2)),
      transientEnabled: transientEnabled.checked,
      transientAttackDb: num(transientAttack, 0),
      transientSustainDb: num(transientSustain, 0),
      transientFastMs: num(transientFast, 5),
      transientSlowMs: num(transientSlow, 50),
      gateEnabled: gateEnabled.checked,
      gateThresholdDb: num(gateThreshold, -60),
      gateHoldMs: num(gateHold, 10),
      gateReleaseMs: num(gateRelease, 10),
      gainMode: gainMode.value as RecipeEditorState["gainMode"],
      gainTargetDb: num(gainTarget, -6),
      padMode: padMode.value as RecipeEditorState["padMode"],
      padFrames: Math.round(num(padFrames, 441)),
      padMs: num(padMs, 10),
    };
  }

  function writeState(next: RecipeEditorState): void {
    state = next;
    leadingSilence.checked = next.leadingSilence;
    trimLeading.checked = next.trimLeading;
    trimTail.checked = next.trimTail;
    foldMono.checked = next.foldMono;
    shortNames.checked = next.shortNames;
    pitchEnabled.checked = next.pitchEnabled;
    pitchSemitones.value = String(next.pitchSemitones);
    hpfEnabled.checked = next.hpfEnabled;
    hpfCutoff.value = String(next.hpfCutoffHz);
    hpfOrder.value = String(next.hpfOrder);
    lpfEnabled.checked = next.lpfEnabled;
    lpfCutoff.value = String(next.lpfCutoffHz);
    lpfOrder.value = String(next.lpfOrder);
    transientEnabled.checked = next.transientEnabled;
    transientAttack.value = String(next.transientAttackDb);
    transientSustain.value = String(next.transientSustainDb);
    transientFast.value = String(next.transientFastMs);
    transientSlow.value = String(next.transientSlowMs);
    gateEnabled.checked = next.gateEnabled;
    gateThreshold.value = String(next.gateThresholdDb);
    gateHold.value = String(next.gateHoldMs);
    gateRelease.value = String(next.gateReleaseMs);
    gainMode.value = next.gainMode;
    gainTarget.value = String(next.gainTargetDb);
    padMode.value = next.padMode;
    padFrames.value = String(next.padFrames);
    padMs.value = String(next.padMs);
  }

  function syncRecipeJson(): BuildOutcome {
    state = readState();
    const built = buildRecipe(state);
    if (!built.ok) {
      recipe = null;
      recipeJson.textContent = built.error;
      return built;
    }
    recipe = built.recipe;
    recipeJson.textContent = JSON.stringify(built.recipe, null, 2);
    return built;
  }

  type BuildOutcome = ReturnType<typeof buildRecipe>;

  function currentSource(): ProcessSource {
    if (sourceKind.value === "path") {
      const path = sourcePath.value.trim();
      if (!path) throw new StudioRpcError(-32602, "source path is required");
      return path;
    }
    return {
      kind: "synthetic",
      family: family.value,
      role: role.value,
      seed: Number(seed.value) || 0,
    };
  }

  function onPlayState(playState: WavPlayState): void {
    playingLabel = playState.mode === "playing" ? playState.label : null;
    for (const button of root.querySelectorAll<HTMLButtonElement>("button[data-play]")) {
      button.classList.toggle("playing", playingLabel !== null && button.dataset.play === playingLabel);
    }
  }

  async function ensurePlayer(sampleRate: number): Promise<WavPlayer> {
    if (!player) {
      player = ctx.createWavPlayer(sampleRate);
      player.onChange(onPlayState);
    }
    return player;
  }

  async function audition(label: string, preview: ProcessPreviewResult): Promise<void> {
    const url = audioUrlForPath(preview.path);
    if (url === null) throw new StudioRpcError(-32603, "preview path is not a cache WAV");
    const wav = await ensurePlayer(preview.sample_rate);
    if ((await wav.load(url, preview.duration_s)) === null) return;
    await wav.play(label);
  }

  function paintResults(): void {
    clear(results);
    if (!afterPreview) return;
    const stop = h("button", { type: "button", "data-testid": "stop-preview" }, "Stop");
    stop.addEventListener("click", () => player?.stop());
    const playBefore = h("button", { type: "button", "data-play": "before", "data-testid": "play-before" }, "Play before");
    playBefore.disabled = !beforePreview;
    playBefore.addEventListener("click", () => {
      if (!beforePreview) return;
      void run(async () => audition("before", beforePreview!), status);
    });
    const playAfter = h("button", { type: "button", "data-play": "after", "data-testid": "play-after" }, "Play after");
    playAfter.addEventListener("click", () => {
      if (!afterPreview) return;
      void run(async () => audition("after", afterPreview!), status);
    });

    results.append(
      h(
        "p",
        { className: "summary", "data-testid": "preview-summary" },
        `${afterPreview.recipe_name} · ${formatFrames(afterPreview.frames)} frames (${formatSeconds(afterPreview.duration_s)}), `,
        `${afterPreview.sample_rate} Hz, ${afterPreview.bit_depth}-bit, ${formatBytes(afterPreview.wav_bytes)}. `,
        `pad_leading=${String(afterPreview.pad_leading)}. fingerprint ${afterPreview.recipe_fingerprint.slice(0, 12)}.`,
      ),
      h("p", { className: "muted", "data-testid": "preview-source" }, `source ${JSON.stringify(afterPreview.source)}`),
      h("div", { className: "actions" }, playBefore, playAfter, stop),
      h(
        "div",
        { className: "metrics-grid", "data-testid": "metrics-grid" },
        metricsTable("Before", afterPreview.before, "metrics-before"),
        metricsTable("After", afterPreview.after, "metrics-after"),
      ),
      h(
        "p",
        { className: "muted", "data-testid": "processing-meta" },
        `processing keys: ${Object.keys(afterPreview.processing).filter((key) => afterPreview!.processing[key]).slice(0, 12).join(", ") || "none"}`,
      ),
    );
  }

  function paintCommit(): void {
    clear(commitBody);
    if (!commitResult) return;
    commitBody.append(
      h(
        "p",
        { className: "summary", "data-testid": "commit-summary" },
        `Wrote ${commitResult.source_name} → ${commitResult.project_path} `,
        `(${formatFrames(commitResult.frames)} frames, ${commitResult.bit_depth}-bit ${commitResult.container}, `,
        `pad_leading=${String(commitResult.pad_leading)}, byte_copied=${String(commitResult.byte_copied)}).`,
      ),
      h("p", { className: "muted", "data-testid": "commit-fingerprint" }, `recipe ${commitResult.recipe_name} · ${commitResult.recipe_fingerprint.slice(0, 12)}`),
    );
  }

  async function run(task: () => Promise<void>, target: HTMLElement): Promise<void> {
    target.className = "status";
    target.textContent = "Working…";
    try {
      await task();
      target.textContent = "";
    } catch (error) {
      target.className = "status error";
      target.textContent = error instanceof StudioRpcError ? error.message : "Request failed.";
    }
  }

  async function preview(): Promise<void> {
    const built = syncRecipeJson();
    if (!built.ok) {
      status.className = "status error";
      status.textContent = built.error;
      return;
    }
    await run(async () => {
      player?.stop();
      const source = currentSource();
      const bits = Number(bitDepth.value) === 16 ? 16 : 24;
      afterPreview = await ctx.api.processPreview({ source, recipe: built.recipe, bit_depth: bits });
      beforePreview = recipeHasPadLeading(built.recipe) || built.recipe.ops.length > 0
        ? await ctx.api.processPreview({ source, recipe: { schema: "ghostbreak.recipe", version: 1, ops: [] }, bit_depth: bits })
        : afterPreview;
      commitResult = null;
      paintResults();
      paintCommit();
      if (afterPreview.pad_leading) {
        status.className = "status";
        status.textContent = "Preview ready. pad_leading is enabled on this recipe (opt-in).";
      }
    }, status);
  }

  async function commit(): Promise<void> {
    const built = syncRecipeJson();
    if (!built.ok) {
      commitStatus.className = "status error";
      commitStatus.textContent = built.error;
      return;
    }
    const pool = audioPool.value.trim();
    if (!pool) {
      commitStatus.className = "status error";
      commitStatus.textContent = "audio_pool is required (the set AUDIO folder).";
      return;
    }
    await run(async () => {
      commitResult = await ctx.api.processCommit({
        source: currentSource(),
        audio_pool: pool,
        recipe: built.recipe,
        bit_depth: Number(bitDepth.value) === 16 ? 16 : 24,
        container: container.value === "aiff" ? "aiff" : "wav",
      });
      paintCommit();
    }, commitStatus);
  }

  function applyPreset(id: string): void {
    const found = RECIPE_PRESETS.find((item) => item.id === id);
    if (!found) {
      presetNote.textContent = "";
      return;
    }
    writeState(editorStateFromRecipe(found.recipe));
    kitFlagsJson.value = JSON.stringify(found.recipe, null, 2);
    presetNote.textContent = found.note;
    syncRecipeJson();
  }

  function loadKitFlags(): void {
    const parsed = parseRecipeOrKitFlags(kitFlagsJson.value);
    if (!parsed.ok) {
      status.className = "status error";
      status.textContent = parsed.error;
      return;
    }
    writeState(editorStateFromRecipe(parsed.recipe));
    preset.value = "";
    presetNote.textContent = "Loaded from recipe / KitFlags.recipe JSON.";
    syncRecipeJson();
    status.className = "status";
    status.textContent = recipeHasPadLeading(parsed.recipe)
      ? "Loaded recipe includes pad_leading (opt-in)."
      : "Loaded recipe (pad_leading off).";
  }

  sourceKind.addEventListener("change", () => {
    const pathMode = sourceKind.value === "path";
    sourcePath.disabled = !pathMode;
    family.disabled = pathMode;
    role.disabled = pathMode;
    seed.disabled = pathMode;
  });
  preset.addEventListener("change", () => applyPreset(preset.value));
  for (const control of [
    leadingSilence,
    trimLeading,
    trimTail,
    foldMono,
    shortNames,
    pitchEnabled,
    pitchSemitones,
    hpfEnabled,
    hpfCutoff,
    hpfOrder,
    lpfEnabled,
    lpfCutoff,
    lpfOrder,
    transientEnabled,
    transientAttack,
    transientSustain,
    transientFast,
    transientSlow,
    gateEnabled,
    gateThreshold,
    gateHold,
    gateRelease,
    gainMode,
    gainTarget,
    padMode,
    padFrames,
    padMs,
  ]) {
    control.addEventListener("change", () => {
      preset.value = "";
      syncRecipeJson();
    });
    control.addEventListener("input", () => {
      preset.value = "";
      syncRecipeJson();
    });
  }

  const previewBtn = h("button", { type: "button", "data-testid": "run-preview" }, "Live preview");
  previewBtn.addEventListener("click", () => void preview());
  const commitBtn = h("button", { type: "button", "data-testid": "run-commit" }, "Commit to AUDIO pool");
  commitBtn.addEventListener("click", () => void commit());
  const loadFlagsBtn = h("button", { type: "button", "data-testid": "load-kit-flags" }, "Apply recipe / KitFlags JSON");
  loadFlagsBtn.addEventListener("click", () => loadKitFlags());

  writeState(state);
  syncRecipeJson();

  root.append(
    h("h2", {}, "Sample-processing recipe editor"),
    h(
      "p",
      { className: "muted" },
      "Build a ghostbreak.recipe v1 document and audition it through process.preview / process.commit. All DSP stays in Python.",
    ),
    recipeGateBanner(),
    paddingPolicyNote(),
    h("h3", {}, "Source"),
    h(
      "div",
      { className: "form" },
      field("Kind", sourceKind),
      field("Synthetic family", family),
      field("Role", role),
      field("Seed", seed),
      field("Path", sourcePath),
      field("Bit depth", bitDepth),
    ),
    h("h3", {}, "Recipe presets & KitFlags.recipe"),
    h("div", { className: "form" }, field("Preset", preset)),
    presetNote,
    field("Recipe or KitFlags JSON", kitFlagsJson),
    h("div", { className: "actions" }, loadFlagsBtn),
    h("h3", {}, "Recipe builder"),
    h(
      "div",
      { className: "op-grid", "data-testid": "op-grid" },
      h("label", { className: "op" }, leadingSilence, " leading_silence"),
      h("label", { className: "op" }, trimLeading, " trim_leading"),
      h("label", { className: "op" }, trimTail, " trim_tail"),
      h("label", { className: "op" }, foldMono, " fold_mono"),
      h("label", { className: "op" }, shortNames, " short_names"),
    ),
    h(
      "div",
      { className: "form" },
      h("label", { className: "field" }, h("span", {}, "pitch_resample"), pitchEnabled),
      field("Semitones", pitchSemitones),
      h("label", { className: "field" }, h("span", {}, "hpf"), hpfEnabled),
      field("HPF cutoff Hz", hpfCutoff),
      field("HPF order", hpfOrder),
      h("label", { className: "field" }, h("span", {}, "lpf"), lpfEnabled),
      field("LPF cutoff Hz", lpfCutoff),
      field("LPF order", lpfOrder),
      h("label", { className: "field" }, h("span", {}, "transient_shape"), transientEnabled),
      field("Attack dB", transientAttack),
      field("Sustain dB", transientSustain),
      field("Fast ms", transientFast),
      field("Slow ms", transientSlow),
      h("label", { className: "field" }, h("span", {}, "gate_tail"), gateEnabled),
      field("Threshold dB", gateThreshold),
      field("Hold ms", gateHold),
      field("Release ms", gateRelease),
      field("Gain", gainMode),
      field("Gain target dB", gainTarget),
      field("pad_leading", padMode),
      field("Pad frames", padFrames),
      field("Pad ms", padMs),
    ),
    h("h4", {}, "Recipe JSON (sent to sidecar)"),
    recipeJson,
    h("div", { className: "actions" }, previewBtn),
    status,
    results,
    h("h3", {}, "Commit / apply"),
    h(
      "p",
      { className: "muted" },
      "Writes one imported pool file via import_samples(..., recipe=). Source files are never modified.",
    ),
    h("div", { className: "form" }, field("AUDIO pool", audioPool), field("Container", container)),
    h("div", { className: "actions" }, commitBtn),
    commitStatus,
    commitBody,
  );

  return root;
}

export const recipeView: StudioView = {
  id: "recipe",
  title: "Recipe editor",
  render: renderRecipeView,
};
