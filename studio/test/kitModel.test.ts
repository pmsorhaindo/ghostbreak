import { describe, expect, it } from "vitest";
import {
  PARENT_ONLY,
  addSource,
  componentRows,
  countsText,
  filterKits,
  generationNotes,
  learnSummary,
  missingRoles,
  orderRoles,
  parseGenerateForm,
  ratingText,
  removeSource,
  setSourceEnabled,
  slotRows,
  type RatingFilter,
} from "../src/renderer/kitModel";
import type { GeneratedKit, KitRating } from "../src/shared/kitWire";
import { GENRES, detail, evaluation, kitId, scanResult, source, summary } from "./helpers/kits";

const FORM = { genre: "dnb", subgenre: "liquid", seed: "7", count: "2", name: "" };
const rated = (extra: Partial<KitRating>): KitRating => ({ stars: null, thumbs: null, genre: "dnb", subgenre: null, timestamp: "t", ...extra });

describe("sources", () => {
  const state = { roots: [source("a", { enabled: false }), source("b")], suggested: [] };

  it("adds a trimmed folder to the full list, keeping the other roots as they were", () => {
    expect(addSource(state, "  /new  ", " New ")).toEqual({
      ok: true,
      value: [
        { path: "/samples/a", label: "a", enabled: false },
        { path: "/samples/b", label: "b", enabled: true },
        { path: "/new", label: "New", enabled: true },
      ],
    });
    expect(addSource(state, "/new")).toMatchObject({ ok: true, value: [{}, {}, { path: "/new", enabled: true }] });
  });

  it("refuses an empty or repeated folder", () => {
    expect(addSource(state, " ").ok).toBe(false);
    expect(addSource(state, "/samples/a").ok).toBe(false);
  });

  it("toggles and removes one root", () => {
    expect(setSourceEnabled(state, "a", true).map((root) => root.enabled)).toEqual([true, true]);
    expect(removeSource(state, "a").map((root) => root.path)).toEqual(["/samples/b"]);
  });

  it("names the core roles a scan did not find", () => {
    expect(missingRoles(scanResult())).toEqual([]);
    expect(missingRoles(scanResult({ one_shots: { kick: 3, hat: 0 } }))).toEqual(["snare", "hat", "perc"]);
    expect(countsText({ loop_name: 2, duration: 0 })).toBe("loop name 2");
    expect(countsText({})).toBe("none");
  });
});

describe("generate form", () => {
  it("builds the RPC params, with null for the parent genre", () => {
    expect(parseGenerateForm(FORM, GENRES)).toEqual({ ok: true, value: { genre: "dnb", subgenre: "liquid", seed: 7, count: 2 } });
    expect(parseGenerateForm({ ...FORM, subgenre: "", name: " Mine " }, GENRES)).toEqual({
      ok: true,
      value: { genre: "dnb", subgenre: null, seed: 7, count: 2, name: "Mine" },
    });
  });

  it("picks a random whole seed when the field is empty, and keeps an explicit 0", () => {
    expect(parseGenerateForm({ ...FORM, seed: "" }, GENRES, () => 0.5)).toMatchObject({ value: { seed: 500_000 } });
    expect(parseGenerateForm({ ...FORM, seed: "0" }, GENRES, () => 0.5)).toMatchObject({ value: { seed: 0 } });
  });

  it.each([
    [{ genre: "" }, "genre"],
    [{ subgenre: "deep" }, "subgenre"],
    [{ count: "0" }, "1 to 8"],
    [{ count: "9" }, "1 to 8"],
    [{ count: "1.5" }, "1 to 8"],
    [{ count: "" }, "1 to 8"],
    [{ seed: "1.5" }, "Seed"],
    [{ seed: "1e20" }, "Seed"],
    [{ name: "x".repeat(121) }, "120"],
  ])("rejects %o", (change, text) => {
    const result = parseGenerateForm({ ...FORM, ...change }, GENRES);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error).toContain(text);
  });

  it("explains short, repeated, repaired and relaxed results", () => {
    const kit = (n: number, existing: boolean, repaired: boolean): GeneratedKit => ({ ...detail(summary(n)), existing, repaired });
    const notes = generationNotes({ requested: 3, count: 2, kits: [kit(1, true, true), kit(2, false, false)], relaxed_gates: { snare: 2, kick: 4 } });
    expect(notes).toHaveLength(4);
    expect(notes[0]).toContain("2 of 3");
    expect(notes[3]).toContain("kick, snare");
    expect(generationNotes({ requested: 1, count: 1, kits: [kit(1, false, false)], relaxed_gates: {} })).toEqual([]);
  });
});

describe("library", () => {
  const kits = [
    summary(1, { rating: rated({ stars: 5 }) }),
    summary(2, { subgenre: null, label: "Drum & bass", rating: rated({ thumbs: "down" }) }),
    summary(3, { genre: "house", subgenre: "deep", rating: rated({ stars: 3 }) }),
    summary(4, { genre: "house", subgenre: "deep", rating: rated({ thumbs: "up" }) }),
    summary(5, { genre: "techno", subgenre: null, rating: rated({ stars: 2 }) }),
    summary(6),
  ];
  const ids = (genre: string, subgenre: string, rating: RatingFilter) =>
    filterKits(kits, { genre, subgenre, rating }).map((kit) => kits.indexOf(kit) + 1);

  it("filters by genre and subgenre, and by kits of the parent genre alone", () => {
    expect(ids("", "", "any")).toEqual([1, 2, 3, 4, 5, 6]);
    expect(ids("dnb", "", "any")).toEqual([1, 2, 6]);
    expect(ids("dnb", "liquid", "any")).toEqual([1, 6]);
    expect(ids("dnb", PARENT_ONLY, "any")).toEqual([2]);
  });

  it("filters by rating, reading thumbs as well as stars", () => {
    expect(ids("", "", "unrated")).toEqual([6]);
    expect(ids("", "", "rated")).toEqual([1, 2, 3, 4, 5]);
    expect(ids("", "", "liked")).toEqual([1, 4]);
    expect(ids("", "", "disliked")).toEqual([2, 5]);
    expect(ids("house", "deep", "liked")).toEqual([4]);
  });

  it("describes ratings and learning", () => {
    expect(ratingText(null)).toBe("Not rated");
    expect(ratingText(rated({ stars: 3 }))).toBe("★★★☆☆");
    expect(ratingText(rated({ thumbs: "up" }))).toBe("Thumbs up");
    const none = { updated: [], ratings_total: 0, corrupt_count: 2, progress: {} };
    expect(learnSummary(none, GENRES)).toMatch(/Rate some kits first.*2 unreadable/);
    const updated = [
      { genre: "dnb" as const, revision: 2, changed: true, ratings: 3, fits: [] },
      { genre: "house" as const, revision: 1, changed: false, ratings: 1, fits: [] },
    ];
    expect(learnSummary({ ...none, corrupt_count: 0, updated, ratings_total: 4 }, GENRES)).toBe(
      "Learned from 4 ratings: Drum & bass updated to revision 2, House unchanged at revision 1.",
    );
  });
});

describe("genre fit", () => {
  it("lists slots in core order with their scores, and marks damaged ones", () => {
    const kit = detail(summary(1));
    kit.samples.hat!.path = null;
    const rows = slotRows(kit.samples, ["kick"], evaluation());
    expect(rows.map((row) => [row.role, row.score, row.damaged])).toEqual([
      ["kick", 91, true],
      ["snare", 42.5, false],
      ["hat", 77, true],
      ["perc", null, false],
      ["open_hat", 66, false],
    ]);
    expect(rows[0]!.fields.map(([name]) => name)).toEqual(["decay_20db_s", "spectral_centroid_hz"]);
    expect(orderRoles(["open_hat", "perc", "alt_hat", "kick"])).toEqual(["kick", "perc", "alt_hat", "open_hat"]);
  });

  it("copes with a role the evaluation does not cover", () => {
    expect(slotRows({ kick: detail(summary(1)).samples.kick! }, [], evaluation({ roles: {} }))[0]).toMatchObject({ score: null, fields: [] });
  });

  it("shows every component, also an unmeasured one", () => {
    const rows = componentRows(evaluation());
    expect(rows.map((row) => row.key)).toEqual(["role_fit", "cohesion", "masking", "spectral_balance", "envelope_punch"]);
    expect(rows.at(-1)!.score).toBeNull();
    expect(kitId(1)).toHaveLength(64);
  });
});
