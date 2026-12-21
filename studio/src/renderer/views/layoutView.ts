import { StudioRpcError } from "../api.js";
import { clear, h } from "../dom.js";
import { formatBytes, formatFrames } from "../format.js";
import {
  DEFAULT_LAYOUT,
  GATE_NOTICE,
  buildComparisonModel,
  describeSlotsSaved,
  planFor,
  type ComparisonModel,
} from "../layoutModel.js";
import { KIT_PRESETS, parseKitsJson } from "../presets.js";
import type { LayoutComparison, LayoutName, SlotType } from "../../shared/wire.js";
import type { StudioView, ViewContext } from "./types.js";

export function gateBanner(): HTMLElement {
  return h("div", { className: "gate-notice", role: "note", "data-testid": "gate-notice" }, h("strong", {}, "Plan only. "), GATE_NOTICE);
}

function renderComparison(model: ComparisonModel, active: LayoutName): HTMLElement {
  const head = h(
    "tr",
    {},
    h("th", {}, ""),
    ...(["one-slot-per-hit", "chain"] as LayoutName[]).map((layout) =>
      h(
        "th",
        { className: layout === active ? "active" : "", "data-layout": layout },
        layout === "one-slot-per-hit" ? "One slot per hit (default)" : "Chain",
      ),
    ),
  );
  const body = model.rows.map((row) =>
    h("tr", {}, h("th", { scope: "row" }, row.label), h("td", {}, row.onePerHit), h("td", {}, row.chain)),
  );
  return h(
    "table",
    { className: "comparison", "data-testid": "comparison-table" },
    h("thead", {}, head),
    h("tbody", {}, ...body),
  );
}

function renderIssues(model: ComparisonModel): HTMLElement {
  const list = h("ul", { className: "issues", "data-testid": "issues" });
  const warnings = model.issues.filter(({ issue }) => issue.severity !== "info" || issue.code !== "chain-unverified");
  for (const { layout, issue } of warnings) {
    list.append(
      h(
        "li",
        { className: `issue ${issue.severity}`, "data-code": issue.code },
        h("span", { className: "badge" }, issue.severity),
        h("span", { className: "layout-tag" }, layout),
        ` ${issue.message}`,
      ),
    );
  }
  if (!warnings.length) list.append(h("li", { className: "issue none" }, "No warnings."));
  return list;
}

function renderSplits(model: ComparisonModel): HTMLElement {
  if (!model.splits.length) return h("p", { className: "muted", "data-testid": "splits" }, "No chain splits: every kit fits one chain per format.");
  return h(
    "ul",
    { "data-testid": "splits" },
    ...model.splits.map((split) =>
      h("li", {}, `${split.kitName}: ${split.chains} chains (slices ${split.slicesPerChain.join(" + ")})`),
    ),
  );
}

function renderSlots(cmp: LayoutComparison, layout: LayoutName): HTMLElement {
  const plan = planFor(cmp, layout);
  const shown = plan.slots.slice(0, 64);
  const table = h(
    "table",
    { className: "slots", "data-testid": "slot-table" },
    h("thead", {}, h("tr", {}, ...["Slot", "Kit", "Hits", "Frames", "WAV", "RAM 16-bit"].map((t) => h("th", {}, t)))),
    h(
      "tbody",
      {},
      ...shown.map((slot) =>
        h(
          "tr",
          {},
          h("td", {}, String(slot.slot)),
          h("td", {}, plan.kits[slot.kit_index]?.name ?? String(slot.kit_index)),
          h("td", {}, slot.hit_ids.length > 3 ? `${slot.hit_ids.slice(0, 3).join(", ")} +${slot.hit_ids.length - 3}` : slot.hit_ids.join(", ")),
          h("td", {}, formatFrames(slot.frames)),
          h("td", {}, formatBytes(slot.wav_bytes)),
          h("td", {}, formatBytes(slot.ram_bytes_16bit)),
        ),
      ),
    ),
  );
  const more = plan.slots.length > shown.length ? h("p", { className: "muted" }, `Showing ${shown.length} of ${plan.slots.length} slots.`) : null;
  return h("div", {}, table, more);
}

export function renderLayoutView(ctx: ViewContext): HTMLElement {
  let active: LayoutName = DEFAULT_LAYOUT;
  let comparison: LayoutComparison | null = null;

  const presetSelect = h(
    "select",
    { id: "kit-preset", "data-testid": "kit-preset" },
    ...KIT_PRESETS.map((preset) => h("option", { value: preset.id }, preset.label)),
  );
  const kitText = h("textarea", { id: "kit-json", rows: 10, spellcheck: false, "data-testid": "kit-json" });
  const setPreset = () => {
    const preset = KIT_PRESETS.find((p) => p.id === presetSelect.value) ?? KIT_PRESETS[0];
    kitText.value = JSON.stringify(preset?.kits ?? [], null, 1);
  };
  presetSelect.addEventListener("change", setPreset);
  setPreset();

  const slotType = h("select", { id: "slot-type", "data-testid": "slot-type" }, h("option", { value: "flex" }, "Flex"), h("option", { value: "static" }, "Static"));
  const guard = h("input", { id: "guard-frames", type: "number", min: 0, value: 64, "data-testid": "guard-frames" });
  const maxSlices = h("input", { id: "max-slices", type: "number", min: 1, max: 64, value: 64, "data-testid": "max-slices" });
  const ramMb = h("input", { id: "ram-mb", type: "number", min: 1, step: "any", value: 64, "data-testid": "ram-mb" });
  const margin = h("input", { id: "ram-margin", type: "number", min: 0, max: 0.99, step: 0.01, value: 0.1, "data-testid": "ram-margin" });

  const status = h("p", { className: "status", role: "status", "data-testid": "layout-status" });
  const results = h("div", { className: "results", "data-testid": "layout-results" });

  const switcher = h("fieldset", { className: "switcher", "data-testid": "layout-switcher" }, h("legend", {}, "Layout shown in detail"));
  for (const [value, label] of [
    ["one-slot-per-hit", "One slot per hit (default)"],
    ["chain", "Chain (plan only)"],
  ] as const) {
    const radio = h("input", { type: "radio", name: "layout", value, checked: value === active, "data-testid": `layout-${value}` });
    radio.addEventListener("change", () => {
      active = value;
      paint();
    });
    switcher.append(h("label", {}, radio, ` ${label}`));
  }

  function paint(): void {
    clear(results);
    if (!comparison) return;
    const model = buildComparisonModel(comparison);
    results.append(
      h("p", { className: "summary", "data-testid": "summary" }, `${describeSlotsSaved(model.slotsSaved)} 16-bit RAM change ${model.ramDelta16 >= 0 ? "+" : "-"}${formatBytes(Math.abs(model.ramDelta16))}, 24-bit ${model.ramDelta24 >= 0 ? "+" : "-"}${formatBytes(Math.abs(model.ramDelta24))}.`),
      renderComparison(model, active),
      h("h3", {}, "Chain splits"),
      renderSplits(model),
      h("h3", {}, "Warnings"),
      renderIssues(model),
      h("h3", {}, active === "chain" ? "Chain slots" : "One-slot-per-hit slots"),
      ...(active === "chain"
        ? [h("p", { className: "muted" }, "Chain plan only. No writer accepts it until the marker encoding is verified on hardware.")]
        : []),
      renderSlots(comparison, active),
    );
  }

  async function run(): Promise<void> {
    status.textContent = "";
    const parsed = parseKitsJson(kitText.value);
    if (!parsed.ok) {
      status.textContent = parsed.error;
      status.className = "status error";
      return;
    }
    status.className = "status";
    status.textContent = "Planning...";
    try {
      comparison = await ctx.api.kitLayoutCompare({
        kits: parsed.kits,
        slot_type: slotType.value as SlotType,
        guard_frames: Number(guard.value),
        max_slices: Number(maxSlices.value),
        flex_ram_budget_mb: Number(ramMb.value),
        flex_ram_margin: Number(margin.value),
      });
      status.textContent = "";
      paint();
    } catch (error) {
      comparison = null;
      clear(results);
      status.className = "status error";
      status.textContent = error instanceof StudioRpcError ? error.message : "Planning failed.";
    }
  }

  const field = (label: string, control: HTMLElement) => h("label", { className: "field" }, h("span", {}, label), control);
  const runButton = h("button", { type: "button", id: "plan-layout", "data-testid": "plan-layout" }, "Compare layouts");
  runButton.addEventListener("click", () => void run());

  return h(
    "section",
    { className: "view", "data-view": "layout" },
    h("h2", {}, "Slice-chain layout planner"),
    h("p", { className: "muted" }, "Plans come from ghostbreak-rpc kit.layout. Nothing is written."),
    gateBanner(),
    h(
      "div",
      { className: "form" },
      field("Kit preset", presetSelect),
      field("Slot type", slotType),
      field("Guard frames", guard),
      field("Max slices", maxSlices),
      field("Flex RAM budget (MB)", ramMb),
      field("RAM margin", margin),
    ),
    field("Kits (JSON, sent as kit.layout kits)", kitText),
    h("div", { className: "actions" }, runButton),
    status,
    switcher,
    results,
  );
}

export const layoutView: StudioView = {
  id: "layout",
  title: "Layout planner",
  render: renderLayoutView,
};
