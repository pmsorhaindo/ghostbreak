import type { PlaybackSlice, SlicePlayback } from "../shared/wire.js";

export interface AudioBufferLike {
  length: number;
  sampleRate: number;
  duration: number;
  getChannelData(channel: number): Float32Array;
}

export interface SourceLike {
  buffer: AudioBufferLike | null;
  onended: (() => void) | null;
  connect(destination: unknown): void;
  start(when?: number, offset?: number, duration?: number): void;
  stop(): void;
}

export interface AudioContextLike {
  readonly currentTime: number;
  readonly destination: unknown;
  decodeAudioData(bytes: ArrayBuffer): Promise<AudioBufferLike>;
  createBufferSource(): SourceLike;
  resume(): Promise<void>;
}

export type PlayState =
  | { mode: "idle" }
  | { mode: "slice"; index: number }
  | { mode: "chain" };

/**
 * Plays slices out of the one decoded chain WAV using the offsets the sidecar returned.
 * It cuts nothing and builds nothing: slice `i` is `start_s` for `duration_s`.
 */
export class SlicePlayer {
  state: PlayState = { mode: "idle" };
  buffer: AudioBufferLike | null = null;
  private playback: SlicePlayback | null = null;
  private source: SourceLike | null = null;
  private startedAt = 0;
  private offsetS = 0;
  private listeners = new Set<(state: PlayState) => void>();

  constructor(
    private readonly ctx: AudioContextLike,
    private readonly fetchBytes: (url: string) => Promise<ArrayBuffer>,
  ) {}

  onChange(listener: (state: PlayState) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  async load(url: string, playback: SlicePlayback): Promise<AudioBufferLike> {
    this.stop();
    this.buffer = null;
    this.playback = playback;
    this.buffer = await this.ctx.decodeAudioData(await this.fetchBytes(url));
    return this.buffer;
  }

  async playSlice(index: number): Promise<void> {
    const slice = this.slice(index);
    await this.start({ mode: "slice", index }, slice.start_s, slice.duration_s);
  }

  async playChain(): Promise<void> {
    const playback = this.requirePlayback();
    await this.start({ mode: "chain" }, 0, playback.duration_s);
  }

  stop(): void {
    const source = this.source;
    this.source = null;
    if (source) {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // Already stopped.
      }
    }
    this.set({ mode: "idle" });
  }

  /** Current chain frame while playing, else null. */
  positionFrame(): number | null {
    if (this.state.mode === "idle" || !this.playback) return null;
    const seconds = this.offsetS + (this.ctx.currentTime - this.startedAt);
    return Math.max(0, Math.round(seconds * this.playback.sample_rate));
  }

  private async start(state: PlayState, offsetS: number, durationS: number): Promise<void> {
    if (!this.buffer) throw new Error("no chain loaded");
    this.stop();
    await this.ctx.resume();
    const source = this.ctx.createBufferSource();
    source.buffer = this.buffer;
    source.connect(this.ctx.destination);
    source.onended = () => {
      if (this.source === source) {
        this.source = null;
        this.set({ mode: "idle" });
      }
    };
    this.source = source;
    this.offsetS = offsetS;
    this.startedAt = this.ctx.currentTime;
    source.start(0, offsetS, durationS);
    this.set(state);
  }

  private slice(index: number): PlaybackSlice {
    const slice = this.requirePlayback().slices[index];
    if (!slice) throw new Error(`no slice ${index}`);
    return slice;
  }

  private requirePlayback(): SlicePlayback {
    if (!this.playback) throw new Error("no chain loaded");
    return this.playback;
  }

  private set(state: PlayState): void {
    this.state = state;
    this.listeners.forEach((listener) => listener(state));
  }
}

export type WavPlayState = { mode: "idle" } | { mode: "playing"; label: string };

/** Plays one cached break WAV end-to-end. No slicing, no DSP. */
export class WavPlayer {
  state: WavPlayState = { mode: "idle" };
  buffer: AudioBufferLike | null = null;
  private source: SourceLike | null = null;
  private durationS = 0;
  private listeners = new Set<(state: WavPlayState) => void>();

  constructor(
    private readonly ctx: AudioContextLike,
    private readonly fetchBytes: (url: string) => Promise<ArrayBuffer>,
  ) {}

  onChange(listener: (state: WavPlayState) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  async load(url: string, durationS: number): Promise<AudioBufferLike> {
    this.stop();
    this.buffer = null;
    this.durationS = durationS;
    this.buffer = await this.ctx.decodeAudioData(await this.fetchBytes(url));
    return this.buffer;
  }

  async play(label: string): Promise<void> {
    if (!this.buffer) throw new Error("no audio loaded");
    this.stop();
    await this.ctx.resume();
    const source = this.ctx.createBufferSource();
    source.buffer = this.buffer;
    source.connect(this.ctx.destination);
    source.onended = () => {
      if (this.source === source) {
        this.source = null;
        this.set({ mode: "idle" });
      }
    };
    this.source = source;
    source.start(0, 0, this.durationS);
    this.set({ mode: "playing", label });
  }

  stop(): void {
    const source = this.source;
    this.source = null;
    if (source) {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // Already stopped.
      }
    }
    this.set({ mode: "idle" });
  }

  private set(state: WavPlayState): void {
    this.state = state;
    this.listeners.forEach((listener) => listener(state));
  }
}
