import { StudioRpcError } from "../api.js";
import { h } from "../dom.js";
import { scoreText } from "../kitModel.js";

export function field(label: string, control: HTMLElement): HTMLElement {
  return h("label", { className: "field" }, h("span", {}, label), control);
}

export function button(label: string, testId: string, onClick: () => void, attrs: Record<string, string | boolean> = {}): HTMLButtonElement {
  const element = h("button", { type: "button", "data-testid": testId, ...attrs }, label);
  element.addEventListener("click", onClick);
  return element;
}

export function options(items: { value: string; label: string }[], selected = ""): HTMLOptionElement[] {
  return items.map(({ value, label }) => h("option", { value, selected: value === selected }, label));
}

export function noteList(items: string[], testId: string, className = "issues"): HTMLElement | null {
  return items.length ? h("ul", { className, "data-testid": testId }, ...items.map((item) => h("li", {}, item))) : null;
}

/** A 0–100 score as a number and a bar. The colour bands are the sidecar's weak (50) and strong (80) limits. */
export function scoreMeter(score: number | null, label: string, testId?: string): HTMLElement {
  return h(
    "span",
    { className: "score", "data-testid": testId },
    h("strong", {}, scoreText(score)),
    score === null ? null : h("meter", { min: 0, max: 100, low: 50, high: 80, optimum: 100, value: score, "aria-label": label }),
  );
}

export function errorText(error: unknown): string {
  return error instanceof StudioRpcError ? error.message : "Request failed.";
}

/** One status paragraph. Only the newest task may write to it, so a slow old one cannot hide newer news. */
export class StatusLine {
  readonly element: HTMLElement;
  private latest = 0;

  constructor(testId: string) {
    this.element = h("p", { className: "status", role: "status", "data-testid": testId });
  }

  show(text: string, error = false): void {
    this.latest += 1;
    this.write(text, error);
  }

  /** Runs `task` and shows the text it returns, or its error. Resolves to whether it succeeded. */
  async run(task: () => Promise<string | void>, working = "Working…"): Promise<boolean> {
    const id = ++this.latest;
    this.write(working, false);
    try {
      const text = await task();
      if (id === this.latest) this.write(text ?? "", false);
      return true;
    } catch (error) {
      if (id === this.latest) this.write(errorText(error), true);
      return false;
    }
  }

  private write(text: string, error: boolean): void {
    this.element.className = error ? "status error" : "status";
    this.element.textContent = text;
  }
}
