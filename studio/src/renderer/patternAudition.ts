import { audioUrlForPath } from "../shared/protocol.js";
import type { PatternAuditionParams, PatternAuditionResult } from "../shared/patternBankWire.js";
import type { PatternScale } from "../shared/wire.js";
import { StudioRpcError } from "./api.js";
import type { WavPlayer } from "./player.js";

export interface AuditionRequest {
  patternId: string;
  /** null plays the sidecar's built-in synthetic kit. */
  kitId: string | null;
  /** Hold FILL mode: play FILL trigs and silence !FILL trigs. */
  fill: boolean;
  tempo?: number;
  scale: PatternScale;
}

export type AuditionState =
  | { status: "idle" }
  | { status: "loading" | "playing"; request: AuditionRequest }
  | { status: "error"; message: string };

export interface AuditionDeps {
  render(params: PatternAuditionParams): Promise<PatternAuditionResult>;
  createPlayer(sampleRate: number): WavPlayer;
}

export function auditionParams(request: AuditionRequest): PatternAuditionParams {
  return {
    pattern_id: request.patternId,
    ...(request.kitId === null ? {} : { kit_id: request.kitId }),
    ...(request.tempo === undefined ? {} : { tempo: request.tempo }),
    scale: request.scale,
    fill_active: request.fill,
  };
}

/**
 * Plays one stored pattern at a time and lets FILL and the kit change while it plays. Only the latest
 * request may sound or report, and one player (so one AudioContext) is reused throughout.
 */
export class PatternAudition {
  state: AuditionState = { status: "idle" };
  private player: WavPlayer | null = null;
  private playerRate = 0;
  /** Bumped by every play, change and stop. */
  private latest = 0;

  constructor(
    private readonly deps: AuditionDeps,
    private readonly onChange: (state: AuditionState) => void = () => {},
  ) {}

  /** Plays from the start. Whatever was playing stops at once. */
  play(request: AuditionRequest): Promise<void> {
    return this.start(request, false);
  }

  /** Changes what is playing at its current position. Does nothing when nothing plays or loads. */
  async change(patch: Partial<Pick<AuditionRequest, "fill" | "kitId">>): Promise<void> {
    if (this.state.status !== "loading" && this.state.status !== "playing") return;
    await this.start({ ...this.state.request, ...patch }, true);
  }

  stop(): void {
    this.latest += 1;
    this.player?.stop();
    this.set({ status: "idle" });
  }

  /** True while this pattern or kit is playing or loading. */
  uses(id: string): boolean {
    if (this.state.status !== "loading" && this.state.status !== "playing") return false;
    return this.state.request.patternId === id || this.state.request.kitId === id;
  }

  private async start(request: AuditionRequest, keepPosition: boolean): Promise<void> {
    const token = ++this.latest;
    this.set({ status: "loading", request });
    if (keepPosition) this.player?.cancelPending();
    else this.player?.stop();
    try {
      const render = await this.deps.render(auditionParams(request));
      if (token !== this.latest) return;
      const url = audioUrlForPath(render.path);
      if (url === null) throw new StudioRpcError(-32603, "render path is not a cache WAV");
      const started = await this.playerFor(render.sample_rate).swap(url, render.duration_s, request.patternId);
      if (token !== this.latest) return;
      // `started` is false only when the app closed this view.
      this.set(started ? { status: "playing", request } : { status: "idle" });
    } catch (error) {
      if (token !== this.latest) return;
      this.player?.stop();
      this.set({ status: "error", message: error instanceof StudioRpcError ? error.message : "Could not play the pattern." });
    }
  }

  private playerFor(sampleRate: number): WavPlayer {
    if (this.player !== null && this.playerRate === sampleRate) return this.player;
    this.player?.dispose();
    const player = this.deps.createPlayer(sampleRate);
    player.onChange((state) => {
      // While loading, the old render ending is not the end of the audition.
      if (player === this.player && state.mode === "idle" && this.state.status === "playing") this.set({ status: "idle" });
    });
    this.player = player;
    this.playerRate = sampleRate;
    return player;
  }

  private set(state: AuditionState): void {
    this.state = state;
    this.onChange(state);
  }
}
