import type { RecipeDocument, RecipeOp } from "../shared/wire.js";

/** Fixed v1 op order from docs/sample-import.md. Studio never reorders past this. */
export const RECIPE_OP_ORDER = [
  "leading_silence",
  "trim_tail",
  "fold_mono",
  "pitch_resample",
  "hpf",
  "lpf",
  "transient_shape",
  "gate_tail",
  "gain_peak",
  "gain_hit_loudness",
  "pad_leading",
  "short_names",
] as const;

export type RecipeOpName = (typeof RECIPE_OP_ORDER)[number];

export type GainMode = "none" | "peak" | "hit_loudness";
export type PadMode = "off" | "frames" | "ms";

/** UI state for the recipe builder. No DSP — only fields that become recipe JSON. */
export interface RecipeEditorState {
  leadingSilence: boolean;
  trimLeading: boolean;
  trimTail: boolean;
  foldMono: boolean;
  shortNames: boolean;
  pitchEnabled: boolean;
  pitchSemitones: number;
  hpfEnabled: boolean;
  hpfCutoffHz: number;
  hpfOrder: number;
  lpfEnabled: boolean;
  lpfCutoffHz: number;
  lpfOrder: number;
  transientEnabled: boolean;
  transientAttackDb: number;
  transientSustainDb: number;
  transientFastMs: number;
  transientSlowMs: number;
  gateEnabled: boolean;
  gateThresholdDb: number;
  gateHoldMs: number;
  gateReleaseMs: number;
  gainMode: GainMode;
  gainTargetDb: number;
  /** Opt-in only; default off per docs/padding-policy.md until #21. */
  padMode: PadMode;
  padFrames: number;
  padMs: number;
}

export const EMPTY_RECIPE: RecipeDocument = {
  schema: "ghostbreak.recipe",
  version: 1,
  ops: [],
};

export function defaultRecipeEditorState(): RecipeEditorState {
  return {
    leadingSilence: false,
    trimLeading: false,
    trimTail: false,
    foldMono: false,
    shortNames: false,
    pitchEnabled: false,
    pitchSemitones: 0,
    hpfEnabled: false,
    hpfCutoffHz: 120,
    hpfOrder: 2,
    lpfEnabled: false,
    lpfCutoffHz: 8000,
    lpfOrder: 2,
    transientEnabled: false,
    transientAttackDb: 0,
    transientSustainDb: 0,
    transientFastMs: 5,
    transientSlowMs: 50,
    gateEnabled: false,
    gateThresholdDb: -60,
    gateHoldMs: 10,
    gateReleaseMs: 10,
    gainMode: "none",
    gainTargetDb: -6,
    padMode: "off",
    padFrames: 441,
    padMs: 10,
  };
}

export type BuildRecipeResult = { ok: true; recipe: RecipeDocument } | { ok: false; error: string };

/** Assemble a v1 recipe document in canonical op order. Sidecar still validates. */
export function buildRecipe(state: RecipeEditorState): BuildRecipeResult {
  if (state.trimLeading && !state.leadingSilence) {
    return { ok: false, error: "trim_leading requires leading_silence" };
  }
  if (state.hpfEnabled && state.lpfEnabled && state.hpfCutoffHz >= state.lpfCutoffHz) {
    return { ok: false, error: "hpf cutoff_hz must be below lpf cutoff_hz" };
  }
  if (state.transientEnabled && state.transientFastMs >= state.transientSlowMs) {
    return { ok: false, error: "transient_shape fast_ms must be below slow_ms" };
  }
  if (state.padMode === "frames" && !(Number.isInteger(state.padFrames) && state.padFrames >= 1)) {
    return { ok: false, error: "pad_leading frames must be an integer ≥ 1" };
  }
  if (state.padMode === "ms" && !(Number.isFinite(state.padMs) && state.padMs > 0)) {
    return { ok: false, error: "pad_leading ms must be a positive number" };
  }

  const ops: RecipeOp[] = [];
  if (state.leadingSilence) ops.push({ op: "leading_silence", trim: state.trimLeading });
  if (state.trimTail) ops.push({ op: "trim_tail" });
  if (state.foldMono) ops.push({ op: "fold_mono" });
  if (state.pitchEnabled) ops.push({ op: "pitch_resample", semitones: state.pitchSemitones });
  if (state.hpfEnabled) ops.push({ op: "hpf", cutoff_hz: state.hpfCutoffHz, order: state.hpfOrder });
  if (state.lpfEnabled) ops.push({ op: "lpf", cutoff_hz: state.lpfCutoffHz, order: state.lpfOrder });
  if (state.transientEnabled) {
    ops.push({
      op: "transient_shape",
      attack_db: state.transientAttackDb,
      sustain_db: state.transientSustainDb,
      fast_ms: state.transientFastMs,
      slow_ms: state.transientSlowMs,
    });
  }
  if (state.gateEnabled) {
    ops.push({
      op: "gate_tail",
      threshold_db: state.gateThresholdDb,
      hold_ms: state.gateHoldMs,
      release_ms: state.gateReleaseMs,
    });
  }
  if (state.gainMode === "peak") ops.push({ op: "gain_peak", target_db: state.gainTargetDb });
  if (state.gainMode === "hit_loudness") ops.push({ op: "gain_hit_loudness", target_db: state.gainTargetDb });
  if (state.padMode === "frames") ops.push({ op: "pad_leading", frames: state.padFrames });
  if (state.padMode === "ms") ops.push({ op: "pad_leading", ms: state.padMs });
  if (state.shortNames) ops.push({ op: "short_names" });

  return { ok: true, recipe: { schema: "ghostbreak.recipe", version: 1, ops } };
}

export function recipeHasPadLeading(recipe: RecipeDocument): boolean {
  return recipe.ops.some((op) => op.op === "pad_leading");
}

/** Map a validated recipe document back onto editor toggles (best-effort for presets). */
export function editorStateFromRecipe(recipe: RecipeDocument): RecipeEditorState {
  const state = defaultRecipeEditorState();
  for (const op of recipe.ops) {
    switch (op.op) {
      case "leading_silence":
        state.leadingSilence = true;
        state.trimLeading = Boolean(op.trim);
        break;
      case "trim_tail":
        state.trimTail = true;
        break;
      case "fold_mono":
        state.foldMono = true;
        break;
      case "short_names":
        state.shortNames = true;
        break;
      case "pitch_resample":
        state.pitchEnabled = true;
        state.pitchSemitones = op.semitones;
        break;
      case "hpf":
        state.hpfEnabled = true;
        state.hpfCutoffHz = op.cutoff_hz;
        state.hpfOrder = op.order ?? 2;
        break;
      case "lpf":
        state.lpfEnabled = true;
        state.lpfCutoffHz = op.cutoff_hz;
        state.lpfOrder = op.order ?? 2;
        break;
      case "transient_shape":
        state.transientEnabled = true;
        state.transientAttackDb = op.attack_db ?? 0;
        state.transientSustainDb = op.sustain_db ?? 0;
        state.transientFastMs = op.fast_ms ?? 5;
        state.transientSlowMs = op.slow_ms ?? 50;
        break;
      case "gate_tail":
        state.gateEnabled = true;
        state.gateThresholdDb = op.threshold_db ?? -60;
        state.gateHoldMs = op.hold_ms ?? 10;
        state.gateReleaseMs = op.release_ms ?? 10;
        break;
      case "gain_peak":
        state.gainMode = "peak";
        state.gainTargetDb = op.target_db;
        break;
      case "gain_hit_loudness":
        state.gainMode = "hit_loudness";
        state.gainTargetDb = op.target_db;
        break;
      case "pad_leading":
        if (op.frames !== undefined && op.frames !== null) {
          state.padMode = "frames";
          state.padFrames = op.frames;
        } else if (op.ms !== undefined && op.ms !== null) {
          state.padMode = "ms";
          state.padMs = op.ms;
        }
        break;
    }
  }
  return state;
}

export type ParsedRecipe = { ok: true; recipe: RecipeDocument } | { ok: false; error: string };

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asRecipeDocument(value: unknown): ParsedRecipe {
  if (!isObject(value)) return { ok: false, error: "Recipe must be a JSON object." };
  if (value.schema !== "ghostbreak.recipe") {
    return { ok: false, error: 'Recipe schema must be "ghostbreak.recipe".' };
  }
  if (value.version !== 1) return { ok: false, error: "Recipe version must be 1." };
  if (!Array.isArray(value.ops)) return { ok: false, error: "Recipe ops must be an array." };
  for (const op of value.ops) {
    if (!isObject(op) || typeof op.op !== "string") {
      return { ok: false, error: "Each op must be an object with an op name." };
    }
    // The builder has no control for an unknown op and would silently drop it.
    if (!(RECIPE_OP_ORDER as readonly string[]).includes(op.op)) {
      return { ok: false, error: `Unknown recipe op "${op.op}".` };
    }
  }
  return { ok: true, recipe: value as unknown as RecipeDocument };
}

/** Parse a recipe document or a KitFlags object that carries ``recipe``. */
export function parseRecipeOrKitFlags(text: string): ParsedRecipe {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch (error) {
    return { ok: false, error: `JSON is not valid: ${(error as Error).message}` };
  }
  if (!isObject(value)) return { ok: false, error: "Expected a recipe or KitFlags JSON object." };
  if (value.schema === "ghostbreak.recipe") return asRecipeDocument(value);
  if ("recipe" in value) {
    if (value.recipe === null || value.recipe === undefined) {
      return { ok: true, recipe: EMPTY_RECIPE };
    }
    return asRecipeDocument(value.recipe);
  }
  return {
    ok: false,
    error: 'Expected {"schema":"ghostbreak.recipe",...} or KitFlags JSON with a "recipe" field.',
  };
}

export interface RecipePreset {
  id: string;
  label: string;
  /** Short note shown in the UI (padding policy, flag-equivalent, etc.). */
  note: string;
  recipe: RecipeDocument;
}

/** Named recipes for the editor. Values mirror Python Recipe documents — no DSP here. */
export const RECIPE_PRESETS: RecipePreset[] = [
  {
    id: "default",
    label: "Default (empty)",
    note: "Flag-equivalent empty recipe. pad_leading stays off.",
    recipe: EMPTY_RECIPE,
  },
  {
    id: "trim-fold",
    label: "Trim tail + fold mono",
    note: "KitFlags-style flag recipe (from_flags). No DSP ops.",
    recipe: {
      schema: "ghostbreak.recipe",
      version: 1,
      ops: [{ op: "trim_tail" }, { op: "fold_mono" }],
    },
  },
  {
    id: "hpf-gain",
    label: "HPF 120 Hz + peak −6 dBFS",
    note: "Common DSP pair from the process.preview example in docs/rpc.md.",
    recipe: {
      schema: "ghostbreak.recipe",
      version: 1,
      ops: [
        { op: "hpf", cutoff_hz: 120, order: 2 },
        { op: "gain_peak", target_db: -6 },
      ],
    },
  },
  {
    id: "gate-tail",
    label: "Gate tail (defaults)",
    note: "gate_tail with threshold −60 dB, hold/release 10 ms.",
    recipe: {
      schema: "ghostbreak.recipe",
      version: 1,
      ops: [{ op: "gate_tail", threshold_db: -60, hold_ms: 10, release_ms: 10 }],
    },
  },
  {
    id: "transient-attack",
    label: "Transient shaper (+6 dB attack)",
    note: "transient_shape boosts the onset; follow with gain_peak if needed.",
    recipe: {
      schema: "ghostbreak.recipe",
      version: 1,
      ops: [
        { op: "transient_shape", attack_db: 6, sustain_db: -3, fast_ms: 5, slow_ms: 50 },
        { op: "gain_peak", target_db: -1 },
      ],
    },
  },
  {
    id: "pitch-up-12",
    label: "Pitch +12 semitones",
    note: "pitch_resample doubles pitch and halves length.",
    recipe: {
      schema: "ghostbreak.recipe",
      version: 1,
      ops: [{ op: "pitch_resample", semitones: 12 }],
    },
  },
  {
    id: "pad-leading-opt-in",
    label: "Pad leading 10 ms (opt-in)",
    note: "pad_leading is off by default until #21; this preset opts in explicitly.",
    recipe: {
      schema: "ghostbreak.recipe",
      version: 1,
      ops: [{ op: "pad_leading", ms: 10 }],
    },
  },
];
