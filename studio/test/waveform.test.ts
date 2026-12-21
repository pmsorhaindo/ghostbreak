import { describe, expect, it } from "vitest";
import { computePeaks, nearestSlice, sliceAtFrame } from "../src/renderer/waveform";
import { chainPreview } from "./helpers/fixtures";

describe("waveform helpers", () => {
  it("computes min and max per bin", () => {
    const peaks = computePeaks(Float32Array.from([0, 0.5, -0.5, 1, -1, 0.25, 0, 0]), 4);
    expect(Array.from(peaks.max)).toEqual([0.5, 1, 0.25, 0]);
    expect(Array.from(peaks.min)).toEqual([0, -0.5, -1, 0]);
  });

  it("handles empty input", () => {
    expect(computePeaks(new Float32Array(), 3).max).toHaveLength(3);
  });

  it("finds slices by frame with exclusive ends and gaps", () => {
    const { slices } = chainPreview();
    const [a, b] = slices;
    expect(sliceAtFrame(slices, 0)?.index).toBe(0);
    expect(sliceAtFrame(slices, a!.end_frame - 1)?.index).toBe(0);
    expect(sliceAtFrame(slices, a!.end_frame)).toBeNull();
    expect(sliceAtFrame(slices, b!.start_frame)?.index).toBe(1);
  });

  it("snaps a click in a guard gap to the nearest slice", () => {
    const { slices } = chainPreview();
    const [a, b] = slices;
    expect(nearestSlice(slices, a!.end_frame)?.index).toBe(0);
    expect(nearestSlice(slices, b!.start_frame - 1)?.index).toBe(1);
    expect(nearestSlice([], 5)).toBeNull();
  });
});
