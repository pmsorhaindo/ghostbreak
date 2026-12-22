import { StudioRpcError } from "../api.js";
import { clear, h } from "../dom.js";
import { formatBytes } from "../format.js";
import { PatternAudition, type AuditionState } from "../patternAudition.js";
import { PatternBankApi } from "../patternBankApi.js";
import {
  BANK_SLOTS,
  BankDraft,
  RATING_TARGETS,
  RatingIndex,
  rateParams,
  ratingText,
  slotName,
  visibleKits,
  type BankEntry,
  type KitSort,
  type RatingBasis,
  type RatingTarget,
  type Stars,
} from "../patternBankModel.js";
import type {
  BankBuildResult,
  BankPlan,
  GenerateFamilyParams,
  GenreTreeResult,
  PatternSort,
  PatternsListResult,
  StoredFamily,
  StoredKitSummary,
  StoredPatternSummary,
} from "../../shared/patternBankWire.js";
import type { PatternScale } from "../../shared/wire.js";
import type { StudioView, ViewContext } from "./types.js";

interface DeleteRequest {
  title: string;
  /** Pattern or kit ids that go, to find the bank slots that use them. */
  ids: string[];
  run(): Promise<unknown>;
}

function errorText(error: unknown): string {
  if (!(error instanceof StudioRpcError)) return "Request failed.";
  if (error.detail?.includes("--test-card")) {
    return `${error.message}. Quit, set GHOSTBREAK_TEST_CARD to your test card folder and start the studio again.`;
  }
  return error.message;
}

function field(label: string, control: HTMLElement): HTMLElement {
  return h("label", { className: "field" }, h("span", {}, label), control);
}

function button(testId: string, label: string, onClick: () => void, attrs: Record<string, string | boolean | undefined> = {}): HTMLButtonElement {
  return h("button", { type: "button", "data-testid": testId, onClick, ...attrs }, label);
}

function select(testId: string, options: [value: string, label: string][]): HTMLSelectElement {
  return h("select", { "data-testid": testId }, ...options.map(([value, label]) => h("option", { value }, label)));
}

function statusLine(testId: string) {
  const el = h("p", { className: "status", role: "status", "data-testid": testId });
  const show = (text: string, error = false) => {
    el.className = error ? "status error" : "status";
    el.textContent = text;
  };
  return { el, show };
}

/** An empty or unreadable number input is null, so the sidecar's default applies. */
function numberOrNull(input: HTMLInputElement): number | null {
  const value = input.value.trim() === "" ? Number.NaN : Number(input.value);
  return Number.isFinite(value) ? value : null;
}

/** Rebuilds `container` and gives the keyboard focus back to the control with the same test id. */
function repaint(container: HTMLElement, ...children: (Node | null)[]): void {
  const active = document.activeElement;
  const focused = active instanceof HTMLElement && container.contains(active) ? active.dataset.testid : undefined;
  clear(container);
  container.append(...children.filter((child): child is Node => child !== null));
  if (focused === undefined) return;
  for (const el of container.querySelectorAll<HTMLElement>("[data-testid]")) {
    if (el.dataset.testid === focused) return el.focus();
  }
}

const RATING_FILTER: [string, string][] = [["0", "Any"], ["1", "1+"], ["2", "2+"], ["3", "3+"], ["4", "4+"], ["5", "5"]];

export function renderPatternBankView(ctx: ViewContext, draft: BankDraft = new BankDraft()): HTMLElement {
  const api = new PatternBankApi(ctx.api);
  let genres: GenreTreeResult["genres"] = [];
  let library: PatternsListResult | null = null;
  let kits: StoredKitSummary[] = [];
  let unreadableKits: string[] = [];
  let kitsLoaded = false;
  let ratings = new RatingIndex();
  let pattern: StoredPatternSummary | null = null;
  let kit: StoredKitSummary | null = null;
  let stars: Stars = { pattern: null, kit: null, combo: null };
  let pendingDelete: DeleteRequest | null = null;
  let deleting = false;
  let rating = false;
  let building = false;
  let built: BankBuildResult | null = null;
  /** Each kind of request keeps a counter, so only its latest answer is used. */
  const latest = { patterns: 0, kits: 0, ratings: 0, plan: 0, deleteLookup: 0 };

  // --- generate -----------------------------------------------------------

  const genGenre = select("gen-genre", []);
  const genSubgenre = select("gen-subgenre", []);
  const genSeed = h("input", { type: "number", min: 0, step: 1, value: 0, "data-testid": "gen-seed" });
  const genCount = h("input", { type: "number", min: 2, max: 8, step: 1, value: 4, "data-testid": "gen-count" });
  const genBpm = h("input", { type: "number", min: 30, max: 300, step: 1, placeholder: "genre default", "data-testid": "gen-bpm" });
  const genGroove = h("input", { type: "number", min: 0, max: 1, step: 0.1, value: 0, "data-testid": "gen-groove" });
  const genName = h("input", { type: "text", maxlength: 40, placeholder: "automatic", "data-testid": "gen-name" });
  const genStatus = statusLine("gen-status");
  const generateButton = button("generate-family", "Generate family", () => void generate(), { disabled: true });

  function paintSubgenres(): void {
    const subgenres = genres.find((genre) => genre.genre === genGenre.value)?.subgenres ?? [];
    repaint(
      genSubgenre,
      h("option", { value: "" }, "Any"),
      ...subgenres.map((sub) => h("option", { value: sub.subgenre ?? "" }, sub.label)),
    );
  }
  genGenre.addEventListener("change", paintSubgenres);

  async function loadGenres(): Promise<void> {
    try {
      genres = (await api.genres()).genres;
      const options = () => genres.map((genre) => h("option", { value: genre.genre }, genre.label));
      repaint(genGenre, ...options());
      for (const filter of [patternGenre, kitGenre]) filter.append(...options());
      paintSubgenres();
      generateButton.disabled = false;
    } catch (error) {
      genStatus.show(errorText(error), true);
    }
  }

  async function generate(): Promise<void> {
    const params: GenerateFamilyParams = { genre: genGenre.value };
    if (genSubgenre.value) params.subgenre = genSubgenre.value;
    if (genName.value.trim()) params.name = genName.value.trim();
    const seed = numberOrNull(genSeed);
    const count = numberOrNull(genCount);
    const bpm = numberOrNull(genBpm);
    const groove = numberOrNull(genGroove);
    if (seed !== null) params.seed = seed;
    if (count !== null) params.count = count;
    if (bpm !== null) params.bpm = bpm;
    if (groove !== null) params.groove_intensity = groove;
    generateButton.disabled = true;
    genStatus.show("Generating...");
    try {
      const { family } = await api.generateFamily(params);
      genStatus.show(`Saved ${family.name}: ${family.count} patterns at ${family.bpm} BPM.`);
      // The same seed gives the same family again, so move on to the next one.
      genSeed.value = String(family.seed === null ? 0 : family.seed + 1);
      await loadPatterns();
    } catch (error) {
      genStatus.show(errorText(error), true);
    } finally {
      generateButton.disabled = false;
    }
  }

  // --- browse -------------------------------------------------------------

  const patternGenre = select("pattern-genre", [["", "All"]]);
  const patternRating = select("pattern-min-rating", RATING_FILTER);
  const patternSort = select("pattern-sort", [["newest", "Newest"], ["name", "Name"], ["rating", "Rating"]]);
  const patternBasis = select("pattern-basis", [["own", "Pattern"], ["combo", "With selected kit"]]);
  const patternStatus = statusLine("pattern-status");
  const patternList = h("div", { "data-testid": "pattern-list" });
  const kitGenre = select("kit-genre", [["", "All"]]);
  const kitRating = select("kit-min-rating", RATING_FILTER);
  const kitSort = select("kit-sort", [["newest", "Newest"], ["name", "Name"], ["rating", "Rating"], ["fit", "Genre fit"]]);
  const kitBasis = select("kit-basis", [["own", "Kit"], ["combo", "With selected pattern"]]);
  const kitStatus = statusLine("kit-status");
  const kitList = h("div", { "data-testid": "kit-list" });
  for (const control of [patternGenre, patternRating, patternSort, patternBasis]) {
    control.addEventListener("change", () => void loadPatterns());
  }
  for (const control of [kitGenre, kitRating, kitSort, kitBasis]) control.addEventListener("change", () => paintKits());

  /** Rating by combination needs the other half of the pair. */
  function syncBasis(control: HTMLSelectElement, available: boolean): void {
    const combo = control.querySelector<HTMLOptionElement>("option[value='combo']");
    if (combo) combo.disabled = !available;
    if (!available) control.value = "own";
  }

  async function loadPatterns(): Promise<void> {
    const token = ++latest.patterns;
    patternStatus.show("Loading patterns...");
    try {
      const min = Number(patternRating.value);
      const result = await api.patterns({
        sort: patternSort.value as PatternSort,
        ...(patternGenre.value === "" ? {} : { genre: patternGenre.value }),
        ...(min === 0 ? {} : { min_rating: min }),
        ...(patternBasis.value === "combo" && kit !== null ? { kit_id: kit.kit_id } : {}),
      });
      if (token !== latest.patterns) return;
      library = result;
      patternStatus.show("");
      paintPatterns();
    } catch (error) {
      if (token === latest.patterns) patternStatus.show(errorText(error), true);
    }
  }

  async function loadKits(): Promise<void> {
    const token = ++latest.kits;
    kitStatus.show("Loading kits...");
    try {
      const result = await api.kits();
      if (token !== latest.kits) return;
      kits = result.kits;
      unreadableKits = result.unreadable;
      const selected = kits.find((item) => item.kit_id === kit?.kit_id) ?? null;
      // Start on real one-shots when there are any.
      const next = selected ?? (kitsLoaded ? null : (kits[0] ?? null));
      kitsLoaded = true;
      kitStatus.show("");
      if (next?.kit_id === kit?.kit_id) paintKits();
      else selectKit(next);
      paintBank();
    } catch (error) {
      if (token === latest.kits) kitStatus.show(errorText(error), true);
    }
  }

  async function loadRatings(): Promise<void> {
    const token = ++latest.ratings;
    try {
      const result = await api.ratings();
      if (token !== latest.ratings) return;
      ratings = new RatingIndex(result);
      paintPatterns();
      paintKits();
      paintRating();
    } catch (error) {
      if (token === latest.ratings) rateStatus.show(errorText(error), true);
    }
  }

  function selectPattern(next: StoredPatternSummary | null): void {
    if (next?.pattern_id !== pattern?.pattern_id) stars = { ...stars, pattern: null, combo: null };
    pattern = next;
    syncBasis(kitBasis, pattern !== null);
    paintPatterns();
    paintKits();
    paintRating();
    paintAudition();
  }

  function selectKit(next: StoredKitSummary | null): void {
    if (next?.kit_id !== kit?.kit_id) stars = { ...stars, kit: null, combo: null };
    kit = next;
    const reload = patternBasis.value === "combo";
    syncBasis(patternBasis, kit !== null);
    paintPatterns();
    paintKits();
    paintRating();
    paintAudition();
    if (reload) void loadPatterns();
    void audition.change({ kitId: kit?.kit_id ?? null });
  }

  function patternRow(item: StoredPatternSummary): HTMLElement {
    const id = item.pattern_id;
    const chosen = pattern?.pattern_id === id;
    return h(
      "tr",
      { className: chosen ? "chosen" : "", "data-pattern": id },
      h("td", {}, button(`play-${id}`, "Play", () => {
        selectPattern(item);
        play();
      }, { "data-play": id })),
      h("td", {}, item.variation_label ?? "—"),
      h("td", {}, button(`select-pattern-${id}`, item.name, () => selectPattern(item), { "aria-pressed": String(chosen) })),
      h("td", {}, [item.variation_role, item.fill].filter(Boolean).join(", ") || item.style),
      h("td", { "data-testid": `pattern-rating-${id}` }, ratingText(ratings.pattern(id))),
      h("td", { "data-testid": `combo-rating-${id}` }, ratingText(ratings.combo(id, kit?.kit_id ?? null))),
      h(
        "td",
        { className: "row-actions" },
        button(`add-${id}`, "Add", () => addToBank([item]), { "aria-label": `Add ${item.name} to the bank` }),
        button(`delete-${id}`, "Delete", () => askDelete({
          title: `Delete pattern ${item.name}?`,
          ids: [id],
          run: () => api.deletePatterns({ pattern_id: id }),
        }), { "aria-label": `Delete ${item.name}` }),
      ),
    );
  }

  function patternTable(rows: StoredPatternSummary[]): HTMLElement {
    return h(
      "table",
      {},
      h("thead", {}, h("tr", {}, ...["", "Var", "Pattern", "Role, fill", "Rating", "On this kit", ""].map((t) => h("th", {}, t)))),
      h("tbody", {}, ...rows.map(patternRow)),
    );
  }

  function familyBlock(family: StoredFamily): HTMLElement {
    const genre = [family.genre, family.subgenre].filter(Boolean).join(" / ");
    return h(
      "section",
      { className: "family", "data-testid": `family-${family.family_id}` },
      h(
        "div",
        { className: "actions" },
        h("strong", {}, family.name),
        h("span", { className: "muted" }, `${genre}, ${family.bpm} BPM, ${family.patterns.length} shown`),
        button(`add-family-${family.family_id}`, `Add ${family.patterns.length} to bank`, () => addToBank(family.patterns)),
        button(`delete-family-${family.family_id}`, "Delete family", () => void askDeleteFamily(family)),
      ),
      patternTable(family.patterns),
    );
  }

  function unreadableList(kind: "pattern" | "kit", ids: readonly string[], run: (id: string) => Promise<unknown>): HTMLElement | null {
    if (ids.length === 0) return null;
    return h(
      "ul",
      { className: "issues", "data-testid": `unreadable-${kind}s` },
      ...ids.map((id) =>
        h(
          "li",
          { className: "issue warning" },
          `Damaged ${kind} ${id.slice(0, 12)} cannot be read. `,
          button(`delete-${id}`, "Delete", () => askDelete({ title: `Delete damaged ${kind} ${id.slice(0, 12)}?`, ids: [id], run: () => run(id) })),
        ),
      ),
    );
  }

  function paintPatterns(): void {
    if (library === null) return;
    const { families, ungrouped, unreadable } = library;
    repaint(
      patternList,
      library.total === 0 ? h("p", { className: "muted", "data-testid": "no-patterns" }, "No patterns match. Generate a family or loosen the filters.") : null,
      ...families.map(familyBlock),
      ungrouped.length ? h("section", { className: "family", "data-testid": "ungrouped" }, h("strong", {}, "Not in a family"), patternTable(ungrouped)) : null,
      unreadableList("pattern", unreadable, (id) => api.deletePatterns({ pattern_id: id })),
    );
    markPlaying();
  }

  function kitRow(item: StoredKitSummary): HTMLElement {
    const id = item.kit_id;
    const chosen = kit?.kit_id === id;
    return h(
      "tr",
      { className: chosen ? "chosen" : "", "data-kit": id },
      h("td", {}, button(`select-kit-${id}`, item.name, () => selectKit(item), { "aria-pressed": String(chosen) })),
      h("td", {}, item.label),
      h("td", {}, item.score === null ? "—" : item.score.toFixed(0)),
      h("td", { "data-testid": `kit-rating-${id}` }, ratingText(ratings.kit(id))),
      h("td", { "data-testid": `kit-combo-rating-${id}` }, ratingText(ratings.combo(pattern?.pattern_id ?? null, id))),
      h("td", {}, button(`delete-kit-${id}`, "Delete", () => askDelete({
        title: `Delete kit ${item.name}?`,
        ids: [id],
        run: () => api.deleteKit(id),
      }), { "aria-label": `Delete ${item.name}` })),
    );
  }

  function paintKits(): void {
    if (!kitsLoaded) return;
    const shown = visibleKits(kits, ratings, {
      genre: kitGenre.value,
      minRating: Number(kitRating.value),
      sort: kitSort.value as KitSort,
      basis: kitBasis.value as RatingBasis,
      patternId: pattern?.pattern_id ?? null,
    });
    repaint(
      kitList,
      h("div", { className: "actions" }, button("select-kit-none", "Built-in synthetic kit", () => selectKit(null), { "aria-pressed": String(kit === null) })),
      shown.length === 0
        ? h("p", { className: "muted", "data-testid": "no-kits" }, kits.length === 0 ? "No stored kits yet." : "No kits match the filters.")
        : h(
            "table",
            {},
            h("thead", {}, h("tr", {}, ...["Kit", "Genre", "Fit", "Rating", "With this pattern", ""].map((t) => h("th", {}, t)))),
            h("tbody", {}, ...shown.map(kitRow)),
          ),
      unreadableList("kit", unreadableKits, (id) => api.deleteKit(id)),
    );
  }

  // --- audition -----------------------------------------------------------

  let fillOn = false;
  const playButton = button("audition-play", "Play selected", () => play());
  const fillButton = button("fill-toggle", "FILL", () => {
    fillOn = !fillOn;
    fillButton.setAttribute("aria-pressed", String(fillOn));
    void audition.change({ fill: fillOn });
  }, { "aria-pressed": "false" });
  const tempo = h("input", { type: "number", min: 1, step: "any", placeholder: "pattern's own", "data-testid": "audition-tempo" });
  const scale = select("audition-scale", [["1X", "1X"], ["1/2X", "1/2X"], ["1/4X", "1/4X"]]);
  const auditionStatus = statusLine("audition-status");
  const selection = h("strong", { "data-testid": "audition-selection" });
  const names = new Map<string, string>();
  const audition = new PatternAudition(
    { render: (params) => api.audition(params), createPlayer: (rate) => ctx.createWavPlayer(rate) },
    (state) => paintAudition(state),
  );

  function play(): void {
    if (pattern === null) return;
    const bpm = numberOrNull(tempo);
    void audition.play({
      patternId: pattern.pattern_id,
      kitId: kit?.kit_id ?? null,
      fill: fillOn,
      scale: scale.value as PatternScale,
      ...(bpm === null ? {} : { tempo: bpm }),
    });
  }

  function markPlaying(): void {
    for (const el of patternList.querySelectorAll<HTMLElement>("button[data-play]")) {
      const on = audition.uses(el.dataset.play ?? "");
      el.classList.toggle("playing", on);
    }
  }

  function paintAudition(state: AuditionState = audition.state): void {
    if (pattern !== null) names.set(pattern.pattern_id, pattern.name);
    if (kit !== null) names.set(kit.kit_id, kit.name);
    selection.textContent = `${pattern?.name ?? "No pattern selected"} on ${kit?.name ?? "the built-in synthetic kit"}`;
    playButton.disabled = pattern === null;
    markPlaying();
    if (state.status === "idle") return auditionStatus.show("");
    if (state.status === "error") return auditionStatus.show(state.message, true);
    const { patternId, kitId, fill } = state.request;
    const what = `${names.get(patternId) ?? "pattern"} on ${kitId === null ? "the built-in synthetic kit" : (names.get(kitId) ?? "kit")}, FILL ${fill ? "on" : "off"}`;
    auditionStatus.show(state.status === "loading" ? `Rendering ${what}...` : `Playing ${what}.`);
  }

  // --- ratings ------------------------------------------------------------

  const rateStatus = statusLine("rate-status");
  const ratePanel = h("div", { className: "bar-row", "data-testid": "rate-panel" });

  function paintRating(): void {
    const patternId = pattern?.pattern_id ?? null;
    const kitId = kit?.kit_id ?? null;
    const rows: Record<RatingTarget, { label: string; ready: boolean; now: string }> = {
      pattern: { label: "Pattern", ready: patternId !== null, now: ratingText(patternId === null ? null : ratings.pattern(patternId)) },
      kit: { label: "Kit", ready: kitId !== null, now: ratingText(kitId === null ? null : ratings.kit(kitId)) },
      combo: { label: "Pattern + kit", ready: patternId !== null && kitId !== null, now: ratingText(ratings.combo(patternId, kitId)) },
    };
    const save = (targets: RatingTarget[]) => () => void saveRatings(targets);
    const given = RATING_TARGETS.filter((target) => stars[target] !== null);
    repaint(
      ratePanel,
      ...RATING_TARGETS.map((target) => {
        const row = rows[target];
        return h(
          "div",
          { className: "rate-row", role: "group", "aria-label": `${row.label} rating` },
          h("span", { className: "rate-label" }, row.label),
          ...[1, 2, 3, 4, 5].map((value) =>
            button(`rate-${target}-${value}`, (stars[target] ?? 0) >= value ? "★" : "☆", () => {
              stars = { ...stars, [target]: stars[target] === value ? null : value };
              paintRating();
            }, { className: "star", disabled: !row.ready || rating, "aria-label": `${value} of 5`, "aria-pressed": String(stars[target] === value) }),
          ),
          button(`save-${target}`, "Save", save([target]), { disabled: stars[target] === null || rating }),
          h("span", { className: "muted", "data-testid": `current-${target}` }, row.now),
        );
      }),
      button("save-all", `Save all (${given.length})`, save(given), { disabled: given.length === 0 || rating }),
    );
  }

  async function saveRatings(targets: RatingTarget[]): Promise<void> {
    const patternId = pattern?.pattern_id ?? null;
    const kitId = kit?.kit_id ?? null;
    const params = rateParams(stars, targets, patternId, kitId);
    if (params === null || rating) return;
    rating = true;
    rateStatus.show("Saving...");
    paintRating();
    try {
      const { recorded } = await api.rate(params);
      rateStatus.show(recorded === 1 ? "Saved 1 rating." : `Saved ${recorded} ratings.`);
      // Stars for a newer selection are not the ones that were saved.
      if (patternId === (pattern?.pattern_id ?? null) && kitId === (kit?.kit_id ?? null)) {
        stars = { ...stars };
        for (const target of targets) stars[target] = null;
      }
    } catch (error) {
      rateStatus.show(errorText(error), true);
    } finally {
      rating = false;
      paintRating();
    }
    // Sorting and filtering by rating happen in the sidecar.
    await Promise.all([loadRatings(), loadPatterns()]);
  }

  // --- delete -------------------------------------------------------------

  const confirmHost = h("div", { "data-testid": "confirm-host" });
  const deleteStatus = statusLine("delete-status");

  function askDelete(request: DeleteRequest): void {
    if (deleting) return;
    latest.deleteLookup += 1;
    pendingDelete = request;
    deleteStatus.show("");
    paintConfirm();
    confirmHost.querySelector<HTMLElement>("[data-testid='cancel-delete']")?.focus();
  }

  /** Filters can hide members, but the whole family is deleted, so count them all first. */
  async function askDeleteFamily(family: StoredFamily): Promise<void> {
    if (deleting) return;
    const token = ++latest.deleteLookup;
    try {
      const all = (await api.patterns({ family_id: family.family_id })).families[0]?.patterns ?? [];
      if (token !== latest.deleteLookup || deleting) return;
      askDelete({
        title: `Delete family ${family.name} and all ${all.length} of its patterns (${all.map((item) => item.name).join(", ")})?`,
        ids: all.map((item) => item.pattern_id),
        run: () => api.deletePatterns({ family_id: family.family_id }),
      });
    } catch (error) {
      if (token === latest.deleteLookup) deleteStatus.show(errorText(error), true);
    }
  }

  function paintConfirm(): void {
    clear(confirmHost);
    if (pendingDelete === null) return;
    const slots = draft.slotsUsing(pendingDelete.ids);
    confirmHost.append(
      h(
        "div",
        { className: "gate-notice", role: "alertdialog", "aria-label": "Confirm delete", "data-testid": "confirm-delete-panel" },
        h("p", {}, h("strong", {}, pendingDelete.title), " This cannot be undone. Its ratings stay in the log."),
        slots.length ? h("p", { "data-testid": "confirm-slots" }, `It also leaves the bank below: ${slots.join(", ")}.`) : null,
        h(
          "div",
          { className: "actions" },
          button("cancel-delete", "Cancel", () => {
            pendingDelete = null;
            paintConfirm();
          }, { disabled: deleting }),
          button("confirm-delete", deleting ? "Deleting..." : "Delete", () => void runDelete(), { disabled: deleting }),
        ),
      ),
    );
  }

  async function runDelete(): Promise<void> {
    const request = pendingDelete;
    if (request === null || deleting) return;
    deleting = true;
    paintConfirm();
    try {
      await request.run();
      deleteStatus.show("Deleted.");
      if (request.ids.some((id) => audition.uses(id))) audition.stop();
      if (pattern !== null && request.ids.includes(pattern.pattern_id)) selectPattern(null);
      if (kit !== null && request.ids.includes(kit.kit_id)) selectKit(null);
      if (draft.removeUses(request.ids)) void replan();
    } catch (error) {
      deleteStatus.show(errorText(error), true);
    } finally {
      deleting = false;
      pendingDelete = null;
      paintConfirm();
    }
    // Also after a failure: a family delete can stop halfway.
    await Promise.all([loadPatterns(), loadKits()]);
  }

  // --- bank ---------------------------------------------------------------

  const bankStatus = statusLine("bank-status");
  const bankList = h("div", { "data-testid": "bank-list" });
  const preflight = h("div", { "data-testid": "preflight" });
  const bankBpm = h("input", { type: "number", min: 30, max: 300, step: 1, value: draft.bpm ?? "", placeholder: "first pattern's", "data-testid": "bank-bpm" });
  const microTiming = h("input", { type: "checkbox", checked: draft.microTiming, "data-testid": "bank-micro-timing" });
  const setName = h("input", { type: "text", maxlength: 64, value: draft.setName, "data-testid": "set-name" });
  const projectName = h("input", { type: "text", maxlength: 64, value: draft.projectName, "data-testid": "project-name" });
  const exportButton = button("export-bank", "Export bank", () => void exportBank());
  for (const control of [bankBpm, microTiming]) {
    control.addEventListener("change", () => {
      draft.setOptions({ bpm: numberOrNull(bankBpm), microTiming: microTiming.checked });
      void replan();
    });
  }
  for (const control of [setName, projectName]) {
    control.addEventListener("input", () => {
      draft.setName = setName.value;
      draft.projectName = projectName.value;
      paintExport();
    });
  }

  function addToBank(items: readonly StoredPatternSummary[]): void {
    if (kit === null) return bankStatus.show("Select a stored kit first. A bank needs real one-shots.", true);
    const { kit_id: kitId, name: kitName } = kit;
    const added = items.map((item): BankEntry => ({
      patternId: item.pattern_id,
      name: item.name,
      familyId: item.family_id,
      label: item.variation_label,
      kitId,
      kitName,
    }));
    if (!draft.add(added)) {
      return bankStatus.show(`A bank holds ${BANK_SLOTS} patterns. ${added.length} more do not fit in ${draft.free} free slots.`, true);
    }
    void replan();
  }

  /** Previews the bank after an edit. The sidecar orders it, so its answer replaces the list. */
  async function replan(): Promise<void> {
    const token = ++latest.plan;
    built = null;
    draft.plan = null;
    bankStatus.show(draft.entries.length === 0 ? "" : "Checking the bank...");
    paintBank();
    if (draft.entries.length === 0) return;
    try {
      const plan = await api.previewBank(draft.params());
      if (token !== latest.plan) return;
      draft.adopt(plan);
      bankStatus.show("");
      paintBank();
    } catch (error) {
      if (token === latest.plan) bankStatus.show(errorText(error), true);
    }
  }

  function bankRow(index: number): HTMLElement {
    const slot = slotName(index);
    const entry = draft.entries[index];
    if (entry === undefined) {
      return h("tr", { "data-slot": slot }, h("td", {}, slot), h("td", { className: "muted", colspan: 4 }, "empty"));
    }
    const kitChoice = h(
      "select",
      { "data-testid": `slot-kit-${slot}`, "aria-label": `Kit for ${slot}` },
      kits.some((item) => item.kit_id === entry.kitId) ? null : h("option", { value: entry.kitId, selected: true }, kitsLoaded ? `${entry.kitName} (missing)` : entry.kitName),
      ...kits.map((item) => h("option", { value: item.kit_id, selected: item.kit_id === entry.kitId }, item.name)),
    );
    kitChoice.addEventListener("change", () => {
      const chosen = kits.find((item) => item.kit_id === kitChoice.value);
      if (chosen === undefined) return;
      draft.setKit(index, chosen.kit_id, chosen.name);
      void replan();
    });
    const move = (delta: -1 | 1) => () => {
      draft.move(index, delta);
      void replan();
    };
    const planned = draft.plan?.slots[index];
    return h(
      "tr",
      { "data-slot": slot },
      h("td", {}, slot),
      h("td", {}, entry.name),
      h("td", {}, kitChoice),
      h("td", { className: "muted" }, planned ? `${planned.trigs_written} trigs, ${planned.fill_trigs} FILL left out` : "—"),
      h(
        "td",
        { className: "row-actions" },
        button(`slot-up-${slot}`, "↑", move(-1), { disabled: !draft.canMove(index, -1), "aria-label": `Move ${entry.name} and its family up` }),
        button(`slot-down-${slot}`, "↓", move(1), { disabled: !draft.canMove(index, 1), "aria-label": `Move ${entry.name} and its family down` }),
        button(`slot-remove-${slot}`, "Remove", () => {
          draft.removeAt(index);
          void replan();
        }, { "aria-label": `Remove ${entry.name} from ${slot}` }),
      ),
    );
  }

  function planSummary(plan: BankPlan): HTMLElement {
    const ram = plan.flex_ram;
    const facts = [
      `${plan.slots.length} of ${BANK_SLOTS} patterns at ${plan.bpm} BPM`,
      `${plan.flex_slots.length} Flex slots`,
      ...(ram === null ? [] : [`${formatBytes(ram.bytes_24bit)} of ${formatBytes(ram.budget_bytes)} Flex RAM at 24-bit`]),
    ];
    return h(
      "div",
      {},
      h("p", { className: "summary", "data-testid": "plan-summary" }, `${plan.ready ? "Ready to export" : "Cannot be exported yet"}: ${facts.join(", ")}.`),
      h(
        "ul",
        { className: "issues", "data-testid": "plan-issues" },
        ...plan.issues.map((issue) =>
          h("li", { className: `issue ${issue.level}` }, h("span", { className: "badge" }, issue.level), `${issue.message}${issue.slots.length ? ` (${issue.slots.join(", ")})` : ""}`),
        ),
      ),
    );
  }

  function buildSummary(result: BankBuildResult): HTMLElement {
    const { preflight: checks } = result;
    return h(
      "div",
      { "data-testid": "build-result" },
      h("p", { className: "summary" }, `Exported ${result.plan.slots.length} patterns and ${result.samples} samples to ${result.set_dir}.`),
      h("p", {}, `Preflight on ${checks.files} files: listing ${checks.listing}, project ${checks.project}, card parent folder ${checks.parent}.`),
      h("p", { className: "muted" }, "Comparing the card's parent folder is a manual step. See the custom banks part of the run sheet before you use the card."),
    );
  }

  function paintExport(): void {
    exportButton.disabled = building || draft.plan?.ready !== true || setName.value === "" || projectName.value === "";
    exportButton.textContent = building ? "Exporting..." : "Export bank";
  }

  function paintBank(): void {
    repaint(
      bankList,
      h(
        "table",
        {},
        h("thead", {}, h("tr", {}, ...["Slot", "Pattern", "Kit", "Written", ""].map((t) => h("th", {}, t)))),
        h("tbody", {}, ...Array.from({ length: BANK_SLOTS }, (_, i) => bankRow(i))),
      ),
      h("div", { className: "actions" }, button("clear-bank", "Clear bank", () => {
        draft.clear();
        void replan();
      }, { disabled: draft.entries.length === 0 })),
    );
    clear(preflight);
    if (draft.plan !== null) preflight.append(planSummary(draft.plan));
    if (built !== null) preflight.append(buildSummary(built));
    paintExport();
  }

  async function exportBank(): Promise<void> {
    if (building || draft.plan?.ready !== true) return;
    const token = latest.plan;
    building = true;
    built = null;
    bankStatus.show("Writing the set...");
    paintBank();
    try {
      const result = await api.buildBank({ ...draft.params(), set_name: setName.value, project_name: projectName.value });
      built = result;
      if (token === latest.plan) bankStatus.show("");
    } catch (error) {
      // Shown even after an edit: nothing else says the export failed.
      bankStatus.show(errorText(error), true);
    } finally {
      building = false;
      paintBank();
    }
  }

  // --- page ---------------------------------------------------------------

  const root = h(
    "section",
    { className: "view", "data-view": "pattern-bank" },
    h("h2", {}, "Pattern & kit library"),
    h("p", { className: "muted" }, "Browse and generate pattern families, hear them on your stored kits, rate them and build a custom bank. All rendering and planning stay in ghostbreak-rpc."),
    h("h3", {}, "Generate a family"),
    h(
      "div",
      { className: "form" },
      field("Genre", genGenre),
      field("Subgenre", genSubgenre),
      field("Seed", genSeed),
      field("Variations", genCount),
      field("BPM", genBpm),
      field("Groove intensity", genGroove),
      field("Name", genName),
    ),
    h("div", { className: "actions" }, generateButton),
    genStatus.el,
    h("h3", {}, "Audition"),
    h(
      "div",
      { className: "audition-bar" },
      h(
        "div",
        { className: "bar-row" },
        playButton,
        button("audition-stop", "Stop", () => audition.stop()),
        fillButton,
        h("label", {}, "Tempo ", tempo),
        h("label", {}, "Scale ", scale),
        selection,
      ),
      auditionStatus.el,
      ratePanel,
      rateStatus.el,
      // In the bar that stays in view, because the item to delete can be far down the page.
      confirmHost,
      deleteStatus.el,
    ),
    h("h3", {}, "Patterns"),
    h("div", { className: "form" }, field("Genre", patternGenre), field("Minimum rating", patternRating), field("Sort", patternSort), field("Rating of", patternBasis)),
    patternStatus.el,
    patternList,
    h("h3", {}, "Kits"),
    h("div", { className: "form" }, field("Genre", kitGenre), field("Minimum rating", kitRating), field("Sort", kitSort), field("Rating of", kitBasis)),
    kitStatus.el,
    kitList,
    h("h3", {}, "Custom bank"),
    h("p", { className: "muted" }, "Up to 16 patterns become bank A of a new set on the test card. Families stay together in their A, B, C order, so moving one pattern moves its family."),
    h("div", { className: "form" }, field("Bank BPM", bankBpm), field("Write micro-timing", microTiming), field("Set name", setName), field("Project name", projectName)),
    bankStatus.el,
    bankList,
    preflight,
    h("div", { className: "actions" }, exportButton),
  );

  syncBasis(patternBasis, false);
  syncBasis(kitBasis, false);
  paintAudition();
  paintRating();
  // A bank kept from an earlier visit is checked again: its patterns or kits may be gone by now.
  void replan();
  void loadGenres();
  void loadPatterns();
  void loadKits();
  void loadRatings();
  return root;
}

/** The bank being built outlives a tab change. */
export function createPatternBankView(): StudioView {
  const draft = new BankDraft();
  return { id: "pattern-bank", title: "Pattern & kit library", render: (ctx) => renderPatternBankView(ctx, draft) };
}

export const patternBankView: StudioView = createPatternBankView();
