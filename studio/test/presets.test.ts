import { describe, expect, it } from "vitest";
import { KIT_PRESETS, manyHits, parseKitsJson } from "../src/renderer/presets";

describe("kit presets", () => {
  it("all presets use the exact seven hit keys the planner requires", () => {
    for (const preset of KIT_PRESETS) {
      for (const hit of preset.kits.flatMap((k) => k.hits)) {
        expect(Object.keys(hit).sort()).toEqual(["bits", "channels", "frames", "hit_id", "path", "roles", "sample_rate"]);
        expect(hit.hit_id.startsWith("/")).toBe(false);
        expect(hit.path).toBeNull();
      }
    }
  });

  it("has unique hit ids in the oversized kit", () => {
    const ids = manyHits(70).map((h) => h.hit_id);
    expect(new Set(ids).size).toBe(70);
  });

  it("parses kit JSON shape only", () => {
    expect(parseKitsJson("[{}]")).toEqual({ ok: true, kits: [{}] });
    expect(parseKitsJson("{")).toMatchObject({ ok: false });
    expect(parseKitsJson("[]")).toMatchObject({ ok: false });
    expect(parseKitsJson("{}")).toMatchObject({ ok: false });
    expect(parseKitsJson("[1]")).toMatchObject({ ok: false });
  });
});
