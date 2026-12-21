import { clear, h } from "./dom.js";
import { layoutView } from "./views/layoutView.js";
import { playbackView } from "./views/playbackView.js";
import type { StudioView, ViewContext } from "./views/types.js";

/** Later frontiers add a view here: #129 pattern rating, #130 recipe editor. */
export const VIEWS: StudioView[] = [
  layoutView,
  playbackView,
  {
    id: "rating",
    title: "Pattern rating",
    planned: "#129",
    render: () => h("section", { className: "view" }, h("p", {}, "Planned in #129.")),
  },
  {
    id: "recipe",
    title: "Recipe editor",
    planned: "#130",
    render: () => h("section", { className: "view" }, h("p", {}, "Planned in #130.")),
  },
];

export function mountApp(root: HTMLElement, ctx: ViewContext, views: StudioView[] = VIEWS): void {
  const nav = h("nav", { className: "tabs", role: "tablist" });
  const main = h("main", { "data-testid": "view-host" });
  const show = (view: StudioView) => {
    clear(main);
    main.append(view.render(ctx));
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
