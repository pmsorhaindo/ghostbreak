// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { StudioApi } from "../src/renderer/api";
import { VIEWS, mountApp } from "../src/renderer/app";
import { fakeBridge } from "./helpers/fakeBridge";

const emptyPrefs = { available: false as const, source: null, space: "pattern" as const };
const emptySummary = {
  total: 0,
  votes: { "1": 0, "2": 0, t: 0, x: 0 },
  fitted: 0,
  ties: 0,
  skipped: 0,
  tags: {},
  patterns: 0,
  sessions: 0,
  first_timestamp: null,
  last_timestamp: null,
  corrupt_count: 0,
  corrupt_lines: [],
};

describe("app shell", () => {
  const { bridge } = fakeBridge((method) => {
    if (method === "prefs.get") return { ok: true, result: emptyPrefs };
    if (method === "rating.summary") return { ok: true, result: emptySummary };
    return { ok: false, error: { code: 1, message: "x" } };
  });
  const ctx = {
    api: new StudioApi(bridge),
    createPlayer: () => {
      throw new Error("unused");
    },
    createWavPlayer: () => {
      throw new Error("unused");
    },
  };

  it("opens the layout planner first and switches views from the tabs", () => {
    const root = document.createElement("div");
    mountApp(root, ctx);
    expect(root.querySelector("[data-view='layout'].view")).not.toBeNull();
    (root.querySelector("[data-testid='tab-playback']") as HTMLButtonElement).click();
    expect(root.querySelector("section[data-view='playback']")).not.toBeNull();
    expect(root.querySelector("[data-testid='tab-playback']")?.getAttribute("aria-selected")).toBe("true");
  });

  it("activates the pattern rating and recipe editor tabs", () => {
    const root = document.createElement("div");
    mountApp(root, ctx);
    const rating = root.querySelector<HTMLButtonElement>("[data-testid='tab-rating']")!;
    expect(rating.disabled).toBe(false);
    expect(rating.textContent).toBe("Pattern rating");
    rating.click();
    expect(root.querySelector("section[data-view='rating']")).not.toBeNull();
    const recipe = root.querySelector<HTMLButtonElement>("[data-testid='tab-recipe']")!;
    expect(recipe.disabled).toBe(false);
    expect(recipe.textContent).toBe("Recipe editor");
    recipe.click();
    expect(root.querySelector("section[data-view='recipe']")).not.toBeNull();
    expect(VIEWS.filter((v) => !v.planned).map((v) => v.id)).toEqual(["layout", "playback", "rating", "recipe"]);
  });
});
