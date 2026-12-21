import type { StudioApi } from "../api.js";
import type { SlicePlayer, WavPlayer } from "../player.js";

export interface ViewContext {
  api: StudioApi;
  createPlayer(sampleRate: number): SlicePlayer;
  createWavPlayer(sampleRate: number): WavPlayer;
}

export interface StudioView {
  id: string;
  title: string;
  /** Planned views render a placeholder until their issue lands. */
  planned?: string;
  render(ctx: ViewContext): HTMLElement;
}
