import { readFileSync } from "node:fs";
import { join } from "node:path";
import type {
  GenerateCandidatesResult,
  LayoutComparison,
  PatternRenderResult,
  PreferencesResult,
  ProcessPreviewResult,
  RatingPairResult,
  RatingSummary,
  SlicePlayback,
} from "../../src/shared/wire";

const dir = join(__dirname, "..", "fixtures");

export function loadFixture<T>(name: string): T {
  return JSON.parse(readFileSync(join(dir, name), "utf8")) as T;
}

export const breakComparison = () => loadFixture<LayoutComparison>("compare-break.json");
export const oversizedComparison = () => loadFixture<LayoutComparison>("compare-oversized.json");
export const chainPreview = () => loadFixture<SlicePlayback>("chain-preview.json");
export const candidatesPreview = () => loadFixture<GenerateCandidatesResult>("candidates-preview.json");
export const ratingPair = () => loadFixture<RatingPairResult>("rating-pair.json");
export const patternRender = () => loadFixture<PatternRenderResult>("pattern-render.json");
export const ratingSummaryEmpty = () => loadFixture<RatingSummary>("rating-summary-empty.json");
export const prefsUnavailable = () => loadFixture<PreferencesResult>("prefs-unavailable.json");
export const processPreview = () => loadFixture<ProcessPreviewResult>("process-preview.json");
