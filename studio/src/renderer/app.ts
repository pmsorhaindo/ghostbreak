import { clear, h } from "./dom.js";
import { kitView } from "./views/kitView.js";
import { layoutView } from "./views/layoutView.js";
import { patternBankView } from "./views/patternBankView.js";
import { playbackView } from "./views/playbackView.js";
import { ratingView } from "./views/ratingView.js";
import { recipeView } from "./views/recipeView.js";
import type { StudioView, ViewContext } from "./views/types.js";

export const VIEWS: StudioView[] = [layoutView, playbackView, ratingView, recipeView, patternBankView, kitView];

export function mountApp(root: HTMLElement, ctx: ViewContext, views: StudioView[] = VIEWS): void {
  const nav = h("nav", { className: "tabs", role: "tablist" });
  const main = h("main", { "data-testid": "view-host" });
  let closeView = () => {};
  /**
   * Leaving a view removes its Stop button, so its audio must end with it. The view's own pending
   * work can outlive it and reuse a player or ask for a new one, so both stay silent from then on.
   */
  const openView = (): ViewContext => {
    const players = new Set<{ dispose(): void }>();
    const closing = new AbortController();
    let closed = false;
    const track = <T extends { dispose(): void }>(player: T): T => {
      if (closed) player.dispose();
      else players.add(player);
      return player;
    };
    closeView = () => {
      closed = true;
      closing.abort();
      players.forEach((player) => player.dispose());
      players.clear();
    };
    return {
      api: ctx.api,
      createPlayer: (rate) => track(ctx.createPlayer(rate)),
      createWavPlayer: (rate) => track(ctx.createWavPlayer(rate)),
      signal: closing.signal,
    };
  };
  const show = (view: StudioView) => {
    closeView();
    clear(main);
    main.append(view.render(openView()));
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
