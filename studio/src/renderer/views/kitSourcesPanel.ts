import type { KitScanResult, KitSourcesResult, SampleSourceInfo, SampleSourceInput } from "../../shared/kitWire.js";
import { clear, h } from "../dom.js";
import type { KitApi } from "../kitApi.js";
import { addSource, countsText, missingRoles, removeSource, setSourceEnabled } from "../kitModel.js";
import { StatusLine, button, field, noteList } from "./kitUi.js";

const SUGGESTIONS_OPEN = 5;

/** Configures sample folders and scans them. Sample files are only ever read, by the sidecar. */
export function sourcesPanel(api: KitApi, signal?: AbortSignal): { element: HTMLElement; load(): Promise<void> } {
  // Null until loaded. `kits.sources.set` replaces the whole list, so nothing may be edited before then.
  let state: KitSourcesResult | null = null;
  let scan: KitScanResult | null = null;
  let measured = 0;
  let busy = false;
  let scanning = false;
  let stopRequested = false;

  const status = new StatusLine("source-status");
  const path = h("input", { type: "text", "data-testid": "source-path", placeholder: "/path/to/one-shots", spellcheck: "false" });
  const label = h("input", { type: "text", "data-testid": "source-label", placeholder: "optional" });
  const add = button("Add folder", "source-add", () => void addFolder(path.value, label.value));
  const browse = api.canPickFolder ? button("Browse…", "source-browse", () => void browseFolder()) : null;
  const scanBtn = button("Scan for one-shots", "source-scan", () => void runScan());
  const stopBtn = button("Stop scan", "source-scan-stop", () => {
    stopRequested = true;
    stopBtn.disabled = true;
  });
  const reload = button("Reload folders", "source-reload", () => void load());
  const list = h("div", { "data-testid": "source-list" });
  const scanBody = h("div", { "data-testid": "scan-results" });

  function paint(): void {
    const locked = busy || state === null;
    for (const control of [path, label, add, ...(browse ? [browse] : [])]) control.disabled = locked;
    reload.disabled = busy;
    scanBtn.disabled = locked || !state?.roots.some((root) => root.enabled);
    stopBtn.disabled = !scanning || stopRequested;
    clear(list);
    if (!state) return;
    list.append(state.roots.length ? rootTable(state.roots) : h("p", { className: "muted", "data-testid": "source-empty" }, "No sample folders yet. Add one to generate kits from it."));
    if (state.suggested.length) {
      list.append(
        h(
          "details",
          // Some machines have dozens of libraries, which would push the generator off the screen.
          { open: state.suggested.length <= SUGGESTIONS_OPEN },
          h("summary", { className: "muted" }, `Sample libraries found on this machine (${state.suggested.length})`),
          h("ul", { className: "issues", "data-testid": "source-suggested" }, ...state.suggested.map(suggestion)),
        ),
      );
    }
  }

  function rootTable(roots: SampleSourceInfo[]): HTMLElement {
    const files = new Map(scan?.roots.map((root) => [root.id, root.audio_files]));
    return h(
      "table",
      { "data-testid": "source-table" },
      h("thead", {}, h("tr", {}, ...["Use", "Label", "Folder", "State", "Audio files", ""].map((text) => h("th", {}, text)))),
      h(
        "tbody",
        {},
        ...roots.map((root) => {
          const use = h("input", { type: "checkbox", checked: root.enabled, disabled: busy, "aria-label": `Use ${root.label}`, "data-testid": `source-use-${root.id}` });
          use.addEventListener("change", () => state && void save(setSourceEnabled(state, root.id, use.checked)));
          return h(
            "tr",
            { "data-source": root.id },
            h("td", {}, use),
            h("td", {}, root.label),
            h("td", { className: "path" }, root.path),
            h("td", {}, root.available ? "Online" : "Offline"),
            h("td", {}, files.get(root.id)?.toLocaleString("en-US") ?? "—"),
            h(
              "td",
              {},
              button("Remove", `source-remove-${root.id}`, () => state && void save(removeSource(state, root.id)), {
                disabled: busy,
                "aria-label": `Remove ${root.label} from the list`,
              }),
            ),
          );
        }),
      ),
    );
  }

  function suggestion(root: SampleSourceInfo): HTMLElement {
    return h(
      "li",
      { className: "issue" },
      button("Add", `source-suggest-${root.id}`, () => void addFolder(root.path, root.label), { disabled: busy, "aria-label": `Add ${root.label}` }),
      ` ${root.label} `,
      h("span", { className: "muted" }, root.path),
    );
  }

  function paintScan(): void {
    clear(scanBody);
    if (!scan) return;
    const missing = missingRoles(scan);
    const offline = scan.roots.filter((root) => !root.available).length;
    const notes = [
      ...(missing.length ? [`No usable ${missing.join(", ")} one-shots yet. Kits need at least one of each core role.`] : []),
      ...(offline ? [`${offline} offline: earlier results are kept, but kits only use online folders.`] : []),
    ];
    scanBody.append(
      h(
        "p",
        { className: "summary", "data-testid": "scan-summary" },
        `${scan.one_shot_total.toLocaleString("en-US")} one-shots (${countsText(scan.one_shots)}). ` +
          `Measured ${measured.toLocaleString("en-US")} new files, ${scan.remaining.toLocaleString("en-US")} left.`,
      ),
      h("p", { className: "muted", "data-testid": "scan-rejected" }, `Skipped: ${countsText(scan.rejected)}.`),
    );
    const list = noteList(notes, "scan-notes");
    if (list) scanBody.append(list);
  }

  /** Runs one task with the controls locked. */
  async function locked(task: () => Promise<string | void>, working?: string): Promise<boolean> {
    if (busy) return false;
    busy = true;
    paint();
    const ok = await status.run(task, working);
    busy = false;
    paint();
    return ok;
  }

  async function load(): Promise<void> {
    await locked(async () => {
      state = await api.sources();
    }, "Loading sample folders…");
  }

  function save(roots: SampleSourceInput[]): Promise<boolean> {
    return locked(async () => {
      state = await api.setSources(roots);
      return "Saved. Scan to update the one-shots.";
    });
  }

  async function addFolder(folder: string, name: string): Promise<void> {
    if (!state) return;
    const next = addSource(state, folder, name);
    if (!next.ok) {
      status.show(next.error, true);
      return;
    }
    if (await save(next.value)) {
      path.value = "";
      label.value = "";
    }
  }

  async function browseFolder(): Promise<void> {
    let picked: string | null = null;
    if (await locked(async () => void (picked = await api.pickFolder()), "Choosing a folder…")) {
      if (picked !== null) await addFolder(picked, label.value);
    }
  }

  async function runScan(): Promise<void> {
    if (busy) return;
    scanning = true;
    stopRequested = false;
    measured = 0;
    // One call measures a limited number of files, so other requests get a turn in between.
    await locked(async () => {
      for (;;) {
        const result = await api.scan();
        scan = result;
        measured += result.measured;
        paintScan();
        if (result.complete) return "Scan complete.";
        if (signal?.aborted || stopRequested) return "Scan stopped. Scan again to measure the rest.";
        if (result.measured === 0) return "The scan made no progress. Check the folders and try again.";
      }
    }, "Scanning…");
    scanning = false;
    paint();
  }

  paint();
  return {
    element: h(
      "section",
      { className: "kit-panel", "data-testid": "source-panel" },
      h("h3", {}, "Sample folders"),
      h("p", { className: "muted" }, "Folders with your own one-shots, such as Splice, Loopmasters, Loopcloud or Native Instruments. They are only read. Removing one here does not delete any files."),
      list,
      h("div", { className: "form" }, field("Folder", path), field("Label", label)),
      h("div", { className: "actions" }, browse, add, scanBtn, stopBtn, reload),
      status.element,
      scanBody,
    ),
    load,
  };
}
