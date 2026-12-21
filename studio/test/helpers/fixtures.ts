import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { LayoutComparison, SlicePlayback } from "../../src/shared/wire";

const dir = join(__dirname, "..", "fixtures");

export function loadFixture<T>(name: string): T {
  return JSON.parse(readFileSync(join(dir, name), "utf8")) as T;
}

export const breakComparison = () => loadFixture<LayoutComparison>("compare-break.json");
export const oversizedComparison = () => loadFixture<LayoutComparison>("compare-oversized.json");
export const chainPreview = () => loadFixture<SlicePlayback>("chain-preview.json");
