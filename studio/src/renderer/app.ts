import { clear, h } from "./dom.js";
import { layoutView } from "./views/layoutView.js";
import { playbackView } from "./views/playbackView.js";
import { ratingView } from "./views/ratingView.js";
import { recipeView } from "./views/recipeView.js";
import type { StudioView, ViewContext } from "./views/types.js";

export const VIEWS: StudioView[] = [layoutView, playbackView, ratingView, recipeView];

export function mountApp(root: HTMLElement, ctx: ViewContext, views: StudioView[] = VIEWS): void {
  const nav = h("nav", { className: "tabs", role: "tablist" });
  const main = h("main", { "data-testid": "view-host" });
  // Leaving a view removes its Stop button, so its audio must stop with it.
  const players = new Set<{ stop(): void }>();
  const track = <T extends { stop(): void }>(player: T): T => {
    players.add(player);
    return player;
  };
  const viewCtx: ViewContext = {
    api: ctx.api,
    createPlayer: (rate) => track(ctx.createPlayer(rate)),
    createWavPlayer: (rate) => track(ctx.createWavPlayer(rate)),
  };
  const show = (view: StudioView) => {
    players.forEach((player) => player.stop());
    players.clear();
    clear(main);
    main.append(view.render(viewCtx));
    for (const tab of nav.querySelectorAll("button")) {
      tab.setAttribute("aria-selected", String(tab.dataset.view === view.id));
    }
  };
  for (const view of views) {
    const tab = h(
      "button",
      { type: "button", role: "tab", "data-view": view.id, "data-testid": `tab-${view.id}`, disabled: view.planned !== undefined },
      view.planned ? `${view.title} (${view.planned})` : view.title,
    );
    tab.addEventListener("click", () => show(view));
    nav.append(tab);
  }
  clear(root);
  root.append(h("header", {}, h("h1", {}, "Ghostbreak Studio"), nav), main);
  const first = views.find((view) => view.planned === undefined);
  if (first) show(first);
}
