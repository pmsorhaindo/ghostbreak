import type { GenreInfo, GenreKey, KitEvaluation, KitEvaluateResult, KitGetResult, KitRating, KitSummary, Thumbs } from "../../shared/kitWire.js";
import { audioUrlForPath } from "../../shared/protocol.js";
import { StudioRpcError } from "../api.js";
import { clear, h } from "../dom.js";
import { formatSeconds } from "../format.js";
import type { KitApi } from "../kitApi.js";
import { componentRows, fieldLabel, ratingText, roleLabel, slotRows, targetKey, type SlotRow } from "../kitModel.js";
import type { WavPlayer } from "../player.js";
import { StatusLine, button, field, noteList, options, scoreMeter } from "./kitUi.js";
import type { ViewContext } from "./types.js";

/** `process.preview` always answers at this rate. */
const PREVIEW_RATE = 44100;
const BEST_MATCHES = 5;

export interface DetailPanel {
  element: HTMLElement;
  setGenres(genres: GenreInfo[]): void;
  open(kitId: string): Promise<void>;
  /** Closes the kit if it is the open one, and stops its audio. */
  forget(kitId: string): void;
}

/** One kit: genre fit, per-slot audition and rating. */
export function detailPanel(
  api: KitApi,
  ctx: Pick<ViewContext, "createWavPlayer" | "signal">,
  events: { onRated(kitId: string, rating: KitRating): void; onReuse(kit: KitSummary): void },
): DetailPanel {
  let genres: GenreInfo[] = [];
  /** The kit asked for last. Answers about any other kit are stale. */
  let wanted: string | null = null;
  let kit: KitGetResult | null = null;
  let evaluated: KitEvaluateResult | null = null;
  let rating = false;
  let evaluation = 0;

  // One player, so one audio context, for as long as the view is open. The app shell disposes of it.
  let player: WavPlayer | null = null;
  let audition = 0;
  let playing: string | null = null;

  const status = new StatusLine("detail-status");
  const audioStatus = new StatusLine("audition-status");
  const rateStatus = new StatusLine("rate-status");
  const body = h("div", { "data-testid": "detail-body" });

  // -- Audition -------------------------------------------------------------

  function ensurePlayer(): WavPlayer {
    if (!player) {
      player = ctx.createWavPlayer(PREVIEW_RATE);
      player.onChange((state) => {
        playing = state.mode === "playing" ? state.label : null;
        paintPlaying();
      });
    }
    return player;
  }

  function paintPlaying(): void {
    for (const element of body.querySelectorAll<HTMLButtonElement>("button[data-play]")) {
      element.classList.toggle("playing", element.dataset.play === playing);
    }
  }

  function stopAudio(): void {
    audition += 1;
    player?.stop();
    audioStatus.show("");
  }

  async function play(role: string, path: string): Promise<void> {
    stopAudio();
    const id = audition;
    await audioStatus.run(async () => {
      const preview = await api.previewSample(path);
      if (id !== audition || ctx.signal?.aborted) return;
      const url = audioUrlForPath(preview.path);
      if (url === null) throw new StudioRpcError(-32603, "Preview path is not a cache WAV");
      const wav = ensurePlayer();
      if ((await wav.load(url, preview.duration_s)) === null || id !== audition) return;
      await wav.play(role);
    }, `Loading ${roleLabel(role).toLowerCase()}…`);
  }

  // -- Loading --------------------------------------------------------------

  async function open(kitId: string): Promise<void> {
    stopAudio();
    rateStatus.show("");
    wanted = kitId;
    kit = null;
    evaluated = null;
    paint();
    const loaded = await status.run(async () => {
      const result = await api.get(kitId);
      if (wanted !== kitId) return;
      kit = result;
      paint();
    }, "Loading kit…");
    if (loaded && wanted === kitId) await evaluate();
  }

  /** Scores the open kit against a target, by default the one it was made for. */
  async function evaluate(target?: { genre: GenreKey; subgenre: string | null }): Promise<void> {
    const kitId = wanted;
    if (kitId === null) return;
    const id = ++evaluation;
    await status.run(async () => {
      const result = await api.evaluate({ kit_id: kitId, ...target, compare: "all" });
      if (id === evaluation && wanted === kitId) evaluated = result;
    }, "Evaluating…");
    // Also after a failure, so the target menu goes back to the scores on show.
    if (id === evaluation && wanted === kitId) paint();
  }

  async function rate(value: { stars: number } | { thumbs: Thumbs }): Promise<void> {
    const kitId = kit?.kit_id;
    if (!kitId || rating) return;
    rating = true;
    await rateStatus.run(async () => {
      const { stars, thumbs, genre, subgenre, timestamp } = await api.rate({ kit_id: kitId, ...value });
      const saved: KitRating = { stars, thumbs, genre, subgenre, timestamp };
      if (kit?.kit_id === kitId) kit = { ...kit, rating: saved };
      events.onRated(kitId, saved);
      return wanted === kitId ? "Rating saved. Learn from ratings to use it for new kits." : "";
    }, "Saving…");
    rating = false;
    paint();
  }

  // -- Drawing --------------------------------------------------------------

  function paint(): void {
    const focused = body.contains(document.activeElement) ? (document.activeElement as HTMLElement).dataset.testid : undefined;
    draw();
    // Redrawing replaces the control that was just used; keep the keyboard where it was.
    if (focused) body.querySelector<HTMLElement>(`[data-testid="${focused}"]`)?.focus();
  }

  function draw(): void {
    clear(body);
    if (!kit) {
      if (wanted === null) body.append(h("p", { className: "muted", "data-testid": "detail-empty" }, "Open a kit to see its genre fit, hear it and rate it."));
      return;
    }
    const shown = kit;
    // Until `kits.evaluate` answers, or if it fails, show the scores saved with the kit.
    const fit = evaluated?.evaluation ?? shown.evaluation;
    body.append(
      h("h4", { "data-testid": "detail-name" }, shown.name),
      h(
        "p",
        { className: "muted", "data-testid": "detail-meta" },
        `Made for ${shown.label}, seed ${shown.seed}, ${shown.revision === 0 ? "before any learning" : `learning revision ${shown.revision}`}. Kit ID ${shown.kit_id.slice(0, 12)}.`,
      ),
      h("div", { className: "actions" }, button("Reuse settings", "kit-reuse", () => events.onReuse(shown))),
    );
    if (shown.damaged_roles.length) {
      body.append(
        h(
          "p",
          { className: "gate-notice", "data-testid": "detail-damaged" },
          `Damaged or missing samples: ${shown.damaged_roles.map((role) => roleLabel(role)).join(", ")}. ` +
            "Generate with the same settings and library to copy them again.",
        ),
      );
    }
    body.append(ratingControls(shown), fitSummary(fit), slotTable(slotRows(shown.samples, shown.damaged_roles, fit)));
    paintPlaying();
  }

  function ratingControls(shown: KitGetResult): HTMLElement {
    const current = shown.rating;
    const choice = (text: string, name: string, testId: string, pressed: boolean, value: { stars: number } | { thumbs: Thumbs }) =>
      button(text, testId, () => void rate(value), { "aria-label": name, "aria-pressed": String(pressed) });
    return h(
      "div",
      { className: "actions", role: "group", "aria-label": "Rate this kit", "data-testid": "rate-controls" },
      ...[1, 2, 3, 4, 5].map((stars) =>
        choice(`${stars}★`, `${stars} ${stars === 1 ? "star" : "stars"}`, `rate-${stars}`, current?.stars === stars, { stars }),
      ),
      choice("👍", "Thumbs up", "rate-up", current?.thumbs === "up", { thumbs: "up" }),
      choice("👎", "Thumbs down", "rate-down", current?.thumbs === "down", { thumbs: "down" }),
      h("span", { className: "muted", "data-testid": "detail-rating" }, ratingText(current)),
    );
  }

  function fitSummary(fit: KitEvaluation): HTMLElement {
    const targets = genres.flatMap((genre) => [genre, ...genre.subgenres]);
    const menu = h(
      "select",
      { "data-testid": "fit-target", disabled: targets.length === 0 },
      ...options(
        targets.map((item) => ({ value: targetKey(item), label: item.subgenre === null ? item.label : `– ${item.label}` })),
        targetKey(fit),
      ),
    );
    menu.addEventListener("change", () => {
      const target = targets.find((item) => targetKey(item) === menu.value);
      if (target) void evaluate({ genre: target.genre, subgenre: target.subgenre });
    });
    const best = evaluated?.comparison?.slice(0, BEST_MATCHES) ?? [];
    const learned = evaluated?.preference;
    return h(
      "div",
      { "data-testid": "fit-summary" },
      h("h3", {}, "Genre fit"),
      h("p", { className: "fit-score" }, `${fit.label}: `, scoreMeter(fit.score, `Genre fit for ${fit.label}`, "fit-score"), " out of 100"),
      h("p", { className: "muted" }, "Measured against your own library, so it can change after a scan."),
      field("Score against", menu),
      h(
        "table",
        { className: "metrics", "data-testid": "fit-components" },
        h(
          "tbody",
          {},
          ...componentRows(fit).map((row) =>
            h("tr", { "data-component": row.key }, h("th", { scope: "row" }, row.label), h("td", {}, scoreMeter(row.score, row.label)), h("td", { className: "muted" }, row.hint)),
          ),
        ),
      ),
      noteList(fit.strengths.map((text) => `+ ${text}`), "fit-strengths"),
      noteList(fit.warnings.map((text) => `! ${text}`), "fit-warnings", "issues warnings"),
      best.length
        ? h("p", { className: "muted", "data-testid": "fit-comparison" }, `Best matches: ${best.map((item) => `${item.label} ${item.score.toFixed(1)}`).join(", ")}.`)
        : null,
      learned
        ? h(
            "p",
            { className: "muted", "data-testid": "fit-preference" },
            `From your ratings (revision ${learned.revision}): ${Math.round(learned.probability * 100)}% chance you prefer this to a typical kit from your library.`,
          )
        : null,
    );
  }

  function slotTable(rows: SlotRow[]): HTMLElement {
    return h(
      "div",
      {},
      h("h3", {}, "Slots"),
      h("div", { className: "actions" }, button("Stop", "audition-stop", stopAudio)),
      h(
        "table",
        { "data-testid": "slot-table" },
        h("thead", {}, h("tr", {}, ...["", "Slot", "Genre fit", "Sample", "Details"].map((text) => h("th", {}, text)))),
        h("tbody", {}, ...rows.map(slotRow)),
      ),
    );
  }

  function slotRow(row: SlotRow): HTMLElement {
    const { role, sample } = row;
    const name = roleLabel(role);
    const audition = button("Play", `audition-${role}`, () => sample.path !== null && void play(role, sample.path), {
      "data-play": role,
      "aria-label": `Play ${name}`,
      disabled: row.damaged,
    });
    return h(
      "tr",
      { "data-role": role },
      h("td", {}, audition),
      h("td", {}, name, sample.subrole && sample.subrole !== role ? h("span", { className: "muted" }, ` ${sample.subrole.replaceAll("_", " ")}`) : null),
      h("td", {}, scoreMeter(row.score, `${name} genre fit`, `slot-score-${role}`)),
      h(
        "td",
        { className: "path" },
        `${sample.source.root_label}: ${sample.source.path.split("/").pop() ?? ""}`,
        h("br"),
        h(
          "span",
          { className: "muted" },
          row.damaged ? "damaged" : `${formatSeconds(sample.frames / sample.sample_rate)}, ${sample.sample_rate} Hz, ${sample.bit_depth}-bit, ${sample.channels === 1 ? "mono" : "stereo"}`,
        ),
      ),
      h("td", {}, row.fields.length ? fieldDetails(row) : "—"),
    );
  }

  function fieldDetails(row: SlotRow): HTMLElement {
    return h(
      "details",
      { "data-testid": `slot-fields-${row.role}` },
      h("summary", {}, `${row.fields.filter(([, fit]) => fit.fit >= 1).length} of ${row.fields.length} in range`),
      h(
        "ul",
        { className: "weights" },
        ...row.fields.map(([name, fit]) =>
          h("li", {}, `${fieldLabel(name)}: percentile ${fit.percentile.toFixed(0)}, target ${fit.lo.toFixed(0)}–${fit.hi.toFixed(0)}`),
        ),
      ),
    );
  }

  paint();
  return {
    element: h("section", { className: "kit-panel", "data-testid": "detail-panel" }, h("h3", {}, "Kit"), status.element, audioStatus.element, rateStatus.element, body),
    setGenres(next) {
      genres = next;
      paint();
    },
    open,
    forget(kitId) {
      if (wanted !== kitId) return;
      stopAudio();
      status.show("");
      rateStatus.show("");
      wanted = null;
      kit = null;
      evaluated = null;
      paint();
    },
  };
}
