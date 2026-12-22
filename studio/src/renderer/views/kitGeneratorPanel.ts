import type { GenreInfo, KitGenerateResult, KitSummary } from "../../shared/kitWire.js";
import { clear, h } from "../dom.js";
import type { KitApi } from "../kitApi.js";
import { MAX_KITS, MAX_NAME, generationNotes, parseGenerateForm, scoreText } from "../kitModel.js";
import { StatusLine, button, field, noteList, options } from "./kitUi.js";

export interface GeneratorPanel {
  element: HTMLElement;
  setGenres(genres: GenreInfo[]): void;
  /** Fills the form with a stored kit's genre, subgenre and seed. */
  reuse(kit: KitSummary): void;
  /** Drops a deleted kit from the last result. */
  forget(kitId: string): void;
}

export function generatorPanel(
  api: KitApi,
  events: { onGenerated(result: KitGenerateResult): void; onOpen(kitId: string): void },
): GeneratorPanel {
  let genres: GenreInfo[] = [];
  let result: KitGenerateResult | null = null;
  let busy = false;

  const status = new StatusLine("generate-status");
  const genre = h("select", { "data-testid": "kit-genre" });
  const subgenre = h("select", { "data-testid": "kit-subgenre" });
  const seed = h("input", { type: "number", step: 1, placeholder: "random", "data-testid": "kit-seed" });
  const count = h("input", { type: "number", min: 1, max: MAX_KITS, step: 1, value: 1, "data-testid": "kit-count" });
  const name = h("input", { type: "text", maxlength: MAX_NAME, placeholder: "automatic", "data-testid": "kit-name" });
  const about = h("p", { className: "muted", "data-testid": "kit-target" });
  const generateBtn = button("Generate kits", "kit-generate", () => void generate());
  const body = h("div", { "data-testid": "generate-results" });

  genre.addEventListener("change", () => paintSubgenres());
  subgenre.addEventListener("change", () => paintAbout());

  const selectedGenre = () => genres.find((item) => item.genre === genre.value);

  function paintSubgenres(selected = ""): void {
    const chosen = selectedGenre();
    subgenre.replaceChildren(
      ...options(
        [
          { value: "", label: "General (no subgenre)" },
          ...(chosen?.subgenres ?? []).map((item) => ({ value: item.subgenre ?? "", label: item.label })),
        ],
        selected,
      ),
    );
    paintAbout();
  }

  function paintAbout(): void {
    const chosen = selectedGenre();
    const target = chosen?.subgenres.find((item) => item.subgenre === subgenre.value) ?? chosen;
    about.textContent = target ? `${target.description} About ${target.bpm} BPM.` : "";
  }

  function paint(): void {
    generateBtn.disabled = busy || genres.length === 0;
    clear(body);
    if (!result) return;
    const notes = noteList(generationNotes(result), "generate-notes");
    if (notes) body.append(notes);
    body.append(
      h(
        "ul",
        { className: "issues", "data-testid": "generated-kits" },
        ...result.kits.map((kit) =>
          h(
            "li",
            { className: "issue" },
            button("Open", `generated-open-${kit.kit_id}`, () => events.onOpen(kit.kit_id), { "aria-label": `Open ${kit.name}` }),
            ` ${kit.name} · genre fit ${scoreText(kit.score)} · seed ${kit.seed}`,
          ),
        ),
      ),
    );
  }

  async function generate(): Promise<void> {
    if (busy) return;
    // A number input reports text it cannot parse as "", which would otherwise mean "random".
    if (seed.validity.badInput) {
      status.show("Seed must be a whole number.", true);
      return;
    }
    const params = parseGenerateForm(
      { genre: genre.value, subgenre: subgenre.value, seed: seed.value, count: count.value, name: name.value },
      genres,
    );
    if (!params.ok) {
      status.show(params.error, true);
      return;
    }
    busy = true;
    paint();
    let made: KitGenerateResult | null = null;
    await status.run(async () => {
      made = result = await api.generate(params.value);
      return `Generated ${result.count} ${result.count === 1 ? "kit" : "kits"} from seed ${params.value.seed}.`;
    }, "Generating…");
    busy = false;
    paint();
    if (made) events.onGenerated(made);
  }

  paint();
  return {
    element: h(
      "section",
      { className: "kit-panel", "data-testid": "generator-panel" },
      h("h3", {}, "Generate kits"),
      h("div", { className: "form" }, field("Genre", genre), field("Subgenre", subgenre), field("Seed", seed), field("Kits", count), field("Name", name)),
      about,
      h("div", { className: "actions" }, generateBtn),
      status.element,
      body,
    ),
    setGenres(next) {
      genres = next;
      genre.replaceChildren(...options(genres.map((item) => ({ value: item.genre, label: item.label }))));
      paintSubgenres();
      paint();
    },
    reuse(kit) {
      genre.value = kit.genre;
      paintSubgenres(kit.subgenre ?? "");
      seed.value = String(kit.seed);
      status.show(`Using the settings of ${kit.name}. Change the seed for a different kit.`);
      generateBtn.focus();
    },
    forget(kitId) {
      if (!result) return;
      result = { ...result, kits: result.kits.filter((kit) => kit.kit_id !== kitId) };
      if (result.kits.length === 0) result = null;
      paint();
    },
  };
}
