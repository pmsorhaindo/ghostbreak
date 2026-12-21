import { describe, expect, it } from "vitest";
import {
  EMPTY_RECIPE,
  RECIPE_OP_ORDER,
  RECIPE_PRESETS,
  buildRecipe,
  defaultRecipeEditorState,
  editorStateFromRecipe,
  parseRecipeOrKitFlags,
  recipeHasPadLeading,
} from "../src/renderer/recipeModel";

describe("recipeModel", () => {
  it("defaults to an empty recipe with pad_leading off", () => {
    const built = buildRecipe(defaultRecipeEditorState());
    expect(built).toEqual({ ok: true, recipe: EMPTY_RECIPE });
    expect(recipeHasPadLeading(EMPTY_RECIPE)).toBe(false);
    expect(RECIPE_PRESETS.find((p) => p.id === "default")?.recipe).toEqual(EMPTY_RECIPE);
  });

  it("emits DSP ops in the fixed v1 order without inventing pad_leading", () => {
    const state = defaultRecipeEditorState();
    state.shortNames = true;
    state.trimTail = true;
    state.pitchEnabled = true;
    state.pitchSemitones = 7;
    state.hpfEnabled = true;
    state.hpfCutoffHz = 120;
    state.lpfEnabled = true;
    state.lpfCutoffHz = 8000;
    state.gateEnabled = true;
    state.gainMode = "peak";
    state.gainTargetDb = -6;
    state.padMode = "off";
    const built = buildRecipe(state);
    expect(built.ok).toBe(true);
    if (!built.ok) return;
    const names = built.recipe.ops.map((op) => op.op);
    expect(names).toEqual(["trim_tail", "pitch_resample", "hpf", "lpf", "gate_tail", "gain_peak", "short_names"]);
    const ranks = names.map((name) => RECIPE_OP_ORDER.indexOf(name));
    expect(ranks).toEqual([...ranks].sort((a, b) => a - b));
    expect(recipeHasPadLeading(built.recipe)).toBe(false);
  });

  it("includes pad_leading only when the editor opts in", () => {
    const frames = defaultRecipeEditorState();
    frames.padMode = "frames";
    frames.padFrames = 441;
    const withFrames = buildRecipe(frames);
    expect(withFrames.ok).toBe(true);
    if (withFrames.ok) {
      expect(withFrames.recipe.ops).toEqual([{ op: "pad_leading", frames: 441 }]);
      expect(recipeHasPadLeading(withFrames.recipe)).toBe(true);
    }

    const ms = defaultRecipeEditorState();
    ms.padMode = "ms";
    ms.padMs = 2.5;
    const withMs = buildRecipe(ms);
    expect(withMs.ok).toBe(true);
    if (withMs.ok) expect(withMs.recipe.ops).toEqual([{ op: "pad_leading", ms: 2.5 }]);
  });

  it("refuses trim_leading without leading_silence and crossed filter cutoffs", () => {
    const trim = defaultRecipeEditorState();
    trim.trimLeading = true;
    expect(buildRecipe(trim)).toMatchObject({ ok: false });

    const filters = defaultRecipeEditorState();
    filters.hpfEnabled = true;
    filters.lpfEnabled = true;
    filters.hpfCutoffHz = 9000;
    filters.lpfCutoffHz = 1000;
    expect(buildRecipe(filters)).toMatchObject({ ok: false, error: expect.stringContaining("hpf cutoff") });
  });

  it("round-trips presets through editorStateFromRecipe", () => {
    for (const preset of RECIPE_PRESETS) {
      const rebuilt = buildRecipe(editorStateFromRecipe(preset.recipe));
      expect(rebuilt).toEqual({ ok: true, recipe: preset.recipe });
    }
  });

  it("parses recipe documents and KitFlags.recipe wrappers", () => {
    const recipe = RECIPE_PRESETS.find((p) => p.id === "hpf-gain")!.recipe;
    expect(parseRecipeOrKitFlags(JSON.stringify(recipe))).toEqual({ ok: true, recipe });
    expect(parseRecipeOrKitFlags(JSON.stringify({ trim: false, fold: false, recipe }))).toEqual({
      ok: true,
      recipe,
    });
    expect(parseRecipeOrKitFlags(JSON.stringify({ recipe: null }))).toEqual({ ok: true, recipe: EMPTY_RECIPE });
    expect(parseRecipeOrKitFlags("{")).toMatchObject({ ok: false });
    expect(parseRecipeOrKitFlags(JSON.stringify({ trim: true }))).toMatchObject({ ok: false });
  });

  it("refuses an op the builder does not know instead of dropping it", () => {
    const recipe = { schema: "ghostbreak.recipe", version: 1, ops: [{ op: "trim_tail" }, { op: "reverb" }] };
    expect(parseRecipeOrKitFlags(JSON.stringify(recipe))).toEqual({ ok: false, error: 'Unknown recipe op "reverb".' });
  });
});
