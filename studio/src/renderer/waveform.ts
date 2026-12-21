import type { PlaybackSlice } from "../shared/wire.js";

export interface Peaks {
  min: Float32Array;
  max: Float32Array;
}

export function computePeaks(samples: Float32Array, bins: number): Peaks {
  const min = new Float32Array(bins);
  const max = new Float32Array(bins);
  if (samples.length === 0 || bins <= 0) return { min, max };
  const per = samples.length / bins;
  for (let b = 0; b < bins; b++) {
    const from = Math.floor(b * per);
    const to = Math.max(from + 1, Math.min(samples.length, Math.floor((b + 1) * per)));
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = from; i < to; i++) {
      const v = samples[i] ?? 0;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    min[b] = lo;
    max[b] = hi;
  }
  return { min, max };
}

/** The slice whose frames contain `frame`, or null inside a guard gap or outside the chain. */
export function sliceAtFrame(slices: PlaybackSlice[], frame: number): PlaybackSlice | null {
  return slices.find((slice) => frame >= slice.start_frame && frame < slice.end_frame) ?? null;
}

/** The slice nearest to `frame`, used for clicks that land in a guard gap. */
export function nearestSlice(slices: PlaybackSlice[], frame: number): PlaybackSlice | null {
  let best: PlaybackSlice | null = null;
  let bestDistance = Infinity;
  for (const slice of slices) {
    const distance = frame < slice.start_frame ? slice.start_frame - frame : frame >= slice.end_frame ? frame - slice.end_frame + 1 : 0;
    if (distance < bestDistance) {
      best = slice;
      bestDistance = distance;
    }
  }
  return best;
}

export function drawWaveform(
  canvas: HTMLCanvasElement,
  peaks: Peaks,
  slices: PlaybackSlice[],
  totalFrames: number,
  options: { activeIndex: number | null; playheadFrame: number | null },
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);
  const x = (frame: number) => (frame / totalFrames) * width;
  slices.forEach((slice) => {
    ctx.fillStyle = slice.index === options.activeIndex ? "rgba(255, 190, 80, 0.28)" : "rgba(120, 160, 255, 0.10)";
    ctx.fillRect(x(slice.start_frame), 0, x(slice.end_frame) - x(slice.start_frame), height);
  });
  ctx.strokeStyle = "#8fb3ff";
  ctx.beginPath();
  const mid = height / 2;
  for (let i = 0; i < peaks.min.length; i++) {
    const px = (i / peaks.min.length) * width;
    ctx.moveTo(px, mid - (peaks.max[i] ?? 0) * mid);
    ctx.lineTo(px, mid - (peaks.min[i] ?? 0) * mid);
  }
  ctx.stroke();
  ctx.strokeStyle = "#ffbe50";
  slices.forEach((slice) => {
    ctx.beginPath();
    ctx.moveTo(x(slice.start_frame), 0);
    ctx.lineTo(x(slice.start_frame), height);
    ctx.stroke();
  });
  if (options.playheadFrame !== null) {
    ctx.strokeStyle = "#ffffff";
    ctx.beginPath();
    ctx.moveTo(x(options.playheadFrame), 0);
    ctx.lineTo(x(options.playheadFrame), height);
    ctx.stroke();
  }
}
