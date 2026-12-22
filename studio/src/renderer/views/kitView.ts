import { h } from "../dom.js";
import { KitApi } from "../kitApi.js";
import { detailPanel } from "./kitDetailPanel.js";
import { generatorPanel } from "./kitGeneratorPanel.js";
import { libraryPanel } from "./kitLibraryPanel.js";
import { sourcesPanel } from "./kitSourcesPanel.js";
import { StatusLine, button } from "./kitUi.js";
import type { StudioView, ViewContext } from "./types.js";

export function renderKitView(ctx: ViewContext): HTMLElement {
  const api = new KitApi(ctx.api);
  const status = new StatusLine("genres-status");
  const retry = button("Try again", "genres-retry", () => void loadGenres(), { hidden: true });

  const sources = sourcesPanel(api, ctx.signal);
  const generator = generatorPanel(api, {
    onGenerated(result) {
      void library.refresh();
      const first = result.kits[0];
      if (first) openKit(first.kit_id);
    },
    onOpen: openKit,
  });
  const library = libraryPanel(api, {
    onOpen: openKit,
    onDeleted(kitId) {
      detail.forget(kitId);
      generator.forget(kitId);
    },
  });
  const detail = detailPanel(api, ctx, {
    onRated: library.setRating,
    onReuse: generator.reuse,
  });

  function openKit(kitId: string): void {
    library.select(kitId);
    void detail.open(kitId);
  }

  async function loadGenres(): Promise<void> {
    retry.hidden = true;
    const ok = await status.run(async () => {
      const genres = await api.genres();
      for (const panel of [generator, library, detail]) panel.setGenres(genres);
    }, "Loading genres…");
    retry.hidden = ok;
  }

  void loadGenres();
  void sources.load();
  void library.refresh();

  return h(
    "section",
    { className: "view", "data-view": "kits" },
    h("h2", {}, "Kit generator and library"),
    h("p", { className: "muted" }, "Build one-shot kits from your own samples. Kits keep their own copies in the app's data folder, and your sample folders are never changed."),
    status.element,
    retry,
    sources.element,
    generator.element,
    detail.element,
    library.element,
  );
}

export const kitView: StudioView = {
  id: "kits",
  title: "Kits",
  render: renderKitView,
};
