// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { StudioApi } from "../src/renderer/api";
import { VIEWS, mountApp } from "../src/renderer/app";
import { fakeBridge } from "./helpers/fakeBridge";

describe("app shell", () => {
  const { bridge } = fakeBridge(() => ({ ok: false, error: { code: 1, message: "x" } }));
  const ctx = { api: new StudioApi(bridge), createPlayer: () => { throw new Error("unused"); } };

  it("opens the layout planner first and switches views from the tabs", () => {
    const root = document.createElement("div");
    mountApp(root, ctx);
    expect(root.querySelector("[data-view='layout'].view")).not.toBeNull();
    (root.querySelector("[data-testid='tab-playback']") as HTMLButtonElement).click();
    expect(root.querySelector("section[data-view='playback']")).not.toBeNull();
    expect(root.querySelector("[data-testid='tab-playback']")?.getAttribute("aria-selected")).toBe("true");
  });

  it("reserves disabled tabs for the planned #129 and #130 views", () => {
    const root = document.createElement("div");
    mountApp(root, ctx);
    const rating = root.querySelector<HTMLButtonElement>("[data-testid='tab-rating']")!;
    expect(rating.disabled).toBe(true);
    expect(rating.textContent).toContain("#129");
    expect(root.querySelector<HTMLButtonElement>("[data-testid='tab-recipe']")!.textContent).toContain("#130");
    expect(VIEWS.filter((v) => !v.planned).map((v) => v.id)).toEqual(["layout", "playback"]);
  });
});
