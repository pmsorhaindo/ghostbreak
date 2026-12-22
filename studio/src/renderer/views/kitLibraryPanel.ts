import type { GenreInfo, KitLearnResult, KitRating, KitSummary } from "../../shared/kitWire.js";
import { StudioRpcError } from "../api.js";
import { clear, h } from "../dom.js";
import { KIT_NOT_FOUND, type KitApi } from "../kitApi.js";
import { PARENT_ONLY, RATING_FILTERS, filterKits, learnSummary, ratingText, scoreText, type RatingFilter } from "../kitModel.js";
import { StatusLine, button, field, options } from "./kitUi.js";

export interface LibraryPanel {
  element: HTMLElement;
  setGenres(genres: GenreInfo[]): void;
  refresh(): Promise<void>;
  select(kitId: string | null): void;
  setRating(kitId: string, rating: KitRating): void;
}

export function libraryPanel(api: KitApi, events: { onOpen(kitId: string): void; onDeleted(kitId: string): void }): LibraryPanel {
  let genres: GenreInfo[] = [];
  let kits: KitSummary[] | null = null;
  let unreadable: string[] = [];
  let learned: KitLearnResult | null = null;
  let selected: string | null = null;
  let confirming: string | null = null;
  let deleting = false;

  const status = new StatusLine("library-status");
  const learnStatus = new StatusLine("learn-status");
  const genre = h("select", { "data-testid": "filter-genre" });
  const subgenre = h("select", { "data-testid": "filter-subgenre" });
  const rating = h("select", { "data-testid": "filter-rating" }, ...options([...RATING_FILTERS], "any"));
  const refreshBtn = button("Refresh", "library-refresh", () => void refresh());
  const learnBtn = button("Learn from ratings", "kit-learn", () => void learn());
  const body = h("div", { "data-testid": "library-results" });
  const learnBody = h("div", { "data-testid": "learn-results" });

  genre.addEventListener("change", () => {
    paintSubgenres();
    paint();
  });
  subgenre.addEventListener("change", () => paint());
  rating.addEventListener("change", () => paint());

  function paintSubgenres(): void {
    const chosen = genres.find((item) => item.genre === genre.value);
    subgenre.replaceChildren(
      ...options([
        { value: "", label: "Any subgenre" },
        ...(chosen
          ? [
              { value: PARENT_ONLY, label: "General (no subgenre)" },
              ...chosen.subgenres.map((item) => ({ value: item.subgenre ?? "", label: item.label })),
            ]
          : []),
      ]),
    );
    subgenre.disabled = !chosen;
  }

  function paint(): void {
    clear(body);
    if (!kits) return;
    const shown = filterKits(kits, { genre: genre.value, subgenre: subgenre.value, rating: rating.value as RatingFilter });
    body.append(
      h("p", { className: "muted", "data-testid": "library-summary" }, kits.length ? `Showing ${shown.length} of ${kits.length} kits.` : "No kits yet. Generate one above."),
    );
    if (shown.length) {
      body.append(
        h(
          "table",
          { "data-testid": "library-table" },
          h("thead", {}, h("tr", {}, ...["", "Kit", "Style", "Genre fit", "Rating", "Seed", "Made", ""].map((text) => h("th", {}, text)))),
          h("tbody", {}, ...shown.map(row)),
        ),
      );
    }
    if (unreadable.length) {
      body.append(
        h("p", { className: "muted" }, "These kits have damaged files and cannot be opened:"),
        h(
          "ul",
          { className: "issues", "data-testid": "library-unreadable" },
          ...unreadable.map((id) => h("li", { className: "issue warning" }, `Kit ${id.slice(0, 12)} `, ...deleteControls(id, `kit ${id.slice(0, 12)}`))),
        ),
      );
    }
  }

  function row(kit: KitSummary): HTMLElement {
    return h(
      "tr",
      { "data-kit": kit.kit_id, "aria-current": kit.kit_id === selected ? "true" : undefined },
      h("td", {}, button("Open", `kit-open-${kit.kit_id}`, () => events.onOpen(kit.kit_id), { "aria-label": `Open ${kit.name}` })),
      h("td", {}, kit.name),
      h("td", {}, kit.label),
      h("td", {}, scoreText(kit.score)),
      h("td", { "data-testid": `kit-rating-${kit.kit_id}` }, ratingText(kit.rating)),
      h("td", {}, String(kit.seed)),
      h("td", {}, new Date(kit.created_at).toLocaleDateString()),
      h("td", {}, ...deleteControls(kit.kit_id, kit.name)),
    );
  }

  function deleteControls(kitId: string, name: string): (Node | string)[] {
    if (confirming !== kitId) {
      return [
        button("Delete", `kit-delete-${kitId}`, () => {
          confirming = kitId;
          paint();
          body.querySelector<HTMLButtonElement>("[data-testid='kit-delete-cancel']")?.focus();
        }, { disabled: deleting, "aria-label": `Delete ${name}` }),
      ];
    }
    return [
      h("span", {}, `Delete ${name} for good? `),
      button("Delete kit", "kit-delete-confirm", () => void remove(kitId, name), { className: "danger", disabled: deleting }),
      " ",
      button("Keep", "kit-delete-cancel", () => {
        confirming = null;
        paint();
      }, { disabled: deleting }),
    ];
  }

  async function remove(kitId: string, name: string): Promise<void> {
    if (deleting) return;
    deleting = true;
    paint();
    await status.run(async () => {
      let text = `Deleted ${name}. The source samples were not touched.`;
      try {
        await api.delete(kitId);
      } catch (error) {
        if (!(error instanceof StudioRpcError && error.code === KIT_NOT_FOUND)) throw error;
        text = `${name} was already gone.`;
      }
      kits = kits?.filter((kit) => kit.kit_id !== kitId) ?? null;
      unreadable = unreadable.filter((id) => id !== kitId);
      events.onDeleted(kitId);
      return text;
    }, "Deleting…");
    deleting = false;
    confirming = null;
    paint();
  }

  async function refresh(): Promise<void> {
    refreshBtn.disabled = true;
    await status.run(async () => {
      ({ kits, unreadable } = await api.listAll());
      paint();
    }, "Loading kits…");
    refreshBtn.disabled = false;
  }

  async function learn(): Promise<void> {
    learnBtn.disabled = true;
    await learnStatus.run(async () => {
      learned = await api.learn();
      paintLearned();
      return learnSummary(learned, genres);
    }, "Learning…");
    learnBtn.disabled = false;
  }

  function paintLearned(): void {
    clear(learnBody);
    const rows = genres.flatMap((item) => (learned?.progress[item.genre] ?? []).map((entry) => ({ label: item.label, ...entry })));
    if (!rows.length) return;
    learnBody.append(
      h(
        "table",
        { "data-testid": "learn-progress" },
        h("thead", {}, h("tr", {}, ...["Genre", "Learning revision", "Kits", "Mean genre fit", "Rated", "Mean stars"].map((text) => h("th", {}, text)))),
        h(
          "tbody",
          {},
          ...rows.map((entry) =>
            h(
              "tr",
              {},
              h("td", {}, entry.label),
              h("td", {}, entry.revision === 0 ? "0 (before learning)" : String(entry.revision)),
              h("td", {}, String(entry.kits)),
              h("td", {}, scoreText(entry.mean_fit)),
              h("td", {}, String(entry.rated)),
              h("td", {}, entry.mean_stars === null ? "—" : entry.mean_stars.toFixed(2)),
            ),
          ),
        ),
      ),
    );
  }

  paintSubgenres();
  return {
    element: h(
      "section",
      { className: "kit-panel", "data-testid": "library-panel" },
      h("h3", {}, "Kit library"),
      h("div", { className: "form" }, field("Genre", genre), field("Subgenre", subgenre), field("Rating", rating)),
      h("div", { className: "actions" }, refreshBtn),
      status.element,
      body,
      h("h3", {}, "Learning"),
      h("p", { className: "muted" }, "Ratings are saved at once but only change new kits after you learn from them."),
      h("div", { className: "actions" }, learnBtn),
      learnStatus.element,
      learnBody,
    ),
    setGenres(next) {
      genres = next;
      genre.replaceChildren(...options([{ value: "", label: "Any genre" }, ...genres.map((item) => ({ value: item.genre, label: item.label }))]));
      paintSubgenres();
      paint();
    },
    refresh,
    select(kitId) {
      selected = kitId;
      paint();
    },
    setRating(kitId, next) {
      kits = kits?.map((kit) => (kit.kit_id === kitId ? { ...kit, rating: next } : kit)) ?? null;
      paint();
    },
  };
}
