import { StudioRpcError } from "../api.js";
import { clear, h } from "../dom.js";
import { formatBytes, formatFrames, formatSeconds } from "../format.js";
import { audioUrlForPath } from "../../shared/protocol.js";
import type { SlicePlayback } from "../../shared/wire.js";
import { computePeaks, drawWaveform, nearestSlice, sliceAtFrame, type Peaks } from "../waveform.js";
import type { PlayState, SlicePlayer } from "../player.js";
import { gateBanner } from "./layoutView.js";
import type { StudioView, ViewContext } from "./types.js";

export function renderPlaybackView(ctx: ViewContext): HTMLElement {
  let playback: SlicePlayback | null = null;
  let player: SlicePlayer | null = null;
  let peaks: Peaks | null = null;
  let raf = 0;
  /** Bumped by every build. Only the latest one may paint, report an error or replace `player`. */
  let latestBuild = 0;

  const family = h("select", { id: "family", "data-testid": "family" }, h("option", { value: "bright-clean" }, "bright-clean"), h("option", { value: "dark-lofi" }, "dark-lofi"));
  const seed = h("input", { id: "seed", type: "number", min: 0, value: 0, "data-testid": "seed" });
  const bits = h("select", { id: "bits", "data-testid": "bits" }, h("option", { value: "16" }, "16"), h("option", { value: "24" }, "24"));
  const guard = h("input", { id: "chain-guard", type: "number", min: 0, max: 441000, value: 64, "data-testid": "chain-guard" });
  const zero = h("input", { id: "zero-cross", type: "number", min: 0, max: 44100, value: 0, "data-testid": "zero-cross" });
  const status = h("p", { className: "status", role: "status", "data-testid": "playback-status" });
  const body = h("div", { className: "results", "data-testid": "playback-results" });
  const canvas = h("canvas", { width: 960, height: 160, "data-testid": "waveform" });

  function paintWave(state: PlayState): void {
    if (!playback || !peaks) return;
    const frame = player?.positionFrame() ?? null;
    const active =
      state.mode === "slice" ? state.index : frame !== null ? (sliceAtFrame(playback.slices, frame)?.index ?? null) : null;
    drawWaveform(canvas, peaks, playback.slices, playback.total_frames, { activeIndex: active, playheadFrame: frame });
  }

  function tick(): void {
    if (player && player.state.mode !== "idle") {
      paintWave(player.state);
      raf = requestAnimationFrame(tick);
    }
  }

  function onState(state: PlayState): void {
    cancelAnimationFrame(raf);
    paintWave(state);
    for (const button of body.querySelectorAll<HTMLButtonElement>("button[data-slice]")) {
      const playing = state.mode === "slice" && String(state.index) === button.dataset.slice;
      button.classList.toggle("playing", playing);
    }
    if (state.mode !== "idle") raf = requestAnimationFrame(tick);
  }

  function paintResult(result: SlicePlayback): void {
    clear(body);
    const stop = h("button", { type: "button", "data-testid": "stop" }, "Stop");
    stop.addEventListener("click", () => player?.stop());
    const full = h("button", { type: "button", "data-testid": "play-chain" }, "Play full chain");
    full.addEventListener("click", () => void player?.playChain());
    canvas.onclick = (event) => {
      const rect = canvas.getBoundingClientRect();
      const frame = ((event.clientX - rect.left) / (rect.width || canvas.width)) * result.total_frames;
      const slice = nearestSlice(result.slices, frame);
      if (slice) void player?.playSlice(slice.index);
    };
    body.append(
      h(
        "p",
        { className: "summary", "data-testid": "chain-summary" },
        `${result.slice_count} slices, ${formatFrames(result.total_frames)} frames (${formatSeconds(result.duration_s)}), ${result.sample_rate} Hz, ${result.bit_depth}-bit, ${result.channels === 1 ? "mono" : "stereo"}, ${formatBytes(result.wav_bytes)}, ${result.guard_frames} guard frames.`,
      ),
      h("p", { className: "muted" }, `manifest ${result.manifest_id.slice(0, 12)}, wav ${result.wav_sha256.slice(0, 12)}. Read only preview; no Octatrack files are written.`),
      h("div", { className: "actions" }, full, stop),
      canvas,
      h(
        "table",
        { className: "slices", "data-testid": "slice-table" },
        h("thead", {}, h("tr", {}, ...["", "Slice", "Role", "Start", "End", "Frames", "Duration"].map((t) => h("th", {}, t)))),
        h(
          "tbody",
          {},
          ...result.slices.map((slice) => {
            const play = h("button", { type: "button", "data-slice": String(slice.index), "data-testid": `play-slice-${slice.index}` }, "Play");
            play.addEventListener("click", () => void player?.playSlice(slice.index));
            return h(
              "tr",
              {},
              h("td", {}, play),
              h("td", {}, `${slice.index}: ${slice.hit_id}`),
              h("td", {}, slice.role),
              h("td", {}, formatFrames(slice.start_frame)),
              h("td", {}, formatFrames(slice.end_frame)),
              h("td", {}, formatFrames(slice.frames)),
              h("td", {}, formatSeconds(slice.duration_s)),
            );
          }),
        ),
      ),
    );
  }

  async function run(): Promise<void> {
    const token = ++latestBuild;
    player?.stop();
    status.className = "status";
    status.textContent = "Building chain...";
    try {
      const result = await ctx.api.chainPreview({
        kit: { kind: "synthetic", family: family.value, seed: Number(seed.value) },
        bits: Number(bits.value) === 24 ? 24 : 16,
        guard_frames: Number(guard.value),
        zero_cross_window: Number(zero.value),
      });
      if (token !== latestBuild) return;
      const url = audioUrlForPath(result.path);
      if (url === null) throw new StudioRpcError(-32603, "preview path is not a cache WAV");
      // Until this load is done the old table, its buttons and its player stay a working set, so
      // Stop there silences the old chain and does not cancel this build.
      const next = ctx.createPlayer(result.sample_rate);
      const buffer = await next.load(url, result);
      // `buffer` is null only when the app closed this view.
      if (token !== latestBuild || buffer === null) return;
      peaks = computePeaks(buffer.getChannelData(0), canvas.width);
      player?.stop();
      player = next;
      player.onChange(onState);
      playback = result;
      paintResult(result);
      paintWave({ mode: "idle" });
      status.textContent = "";
    } catch (error) {
      if (token !== latestBuild) return;
      player?.stop();
      player = null;
      playback = null;
      clear(body);
      status.className = "status error";
      status.textContent = error instanceof StudioRpcError ? error.message : "Could not load the chain preview.";
    }
  }

  const field = (label: string, control: HTMLElement) => h("label", { className: "field" }, h("span", {}, label), control);
  const build = h("button", { type: "button", id: "build-preview", "data-testid": "build-preview" }, "Build chain preview");
  build.addEventListener("click", () => void run());

  return h(
    "section",
    { className: "view", "data-view": "playback" },
    h("h2", {}, "Slice playback"),
    h("p", { className: "muted" }, "The chain WAV and slice offsets come from ghostbreak-rpc kit.chain_preview. Real samples are not supported yet, so this previews a synthetic kit."),
    gateBanner(),
    h("div", { className: "form" }, field("Synthetic family", family), field("Seed", seed), field("Bit depth", bits), field("Guard frames", guard), field("Zero-cross window", zero)),
    h("div", { className: "actions" }, build),
    status,
    body,
  );
}

export const playbackView: StudioView = {
  id: "playback",
  title: "Slice playback",
  render: renderPlaybackView,
};
