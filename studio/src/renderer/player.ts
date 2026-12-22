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
  /** Releases the audio device. Browsers cap how many contexts can be open. */
  close?(): Promise<void>;
}

function closeContext(ctx: AudioContextLike): void {
  ctx.close?.().catch(() => {
    // Already closed.
  });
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
  /** Bumped by every load, play and stop, so an older pending one can see it was superseded. */
  private generation = 0;
  private disposed = false;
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

  /** Resolves to null when a later load, play or stop superseded this one, or after `dispose()`. */
  async load(url: string, playback: SlicePlayback): Promise<AudioBufferLike | null> {
    if (this.disposed) return null;
    this.stop();
    this.buffer = null;
    this.playback = playback;
    const generation = this.generation;
    let buffer: AudioBufferLike;
    try {
      buffer = await this.ctx.decodeAudioData(await this.fetchBytes(url));
    } catch (error) {
      // A superseded load has nothing to report; `dispose()` may have closed the context under it.
      if (generation !== this.generation) return null;
      throw error;
    }
    if (generation !== this.generation) return null;
    this.buffer = buffer;
    return buffer;
  }

  async playSlice(index: number): Promise<void> {
    const slice = this.slice(index);
    await this.start({ mode: "slice", index }, slice.start_s, slice.duration_s);
  }

  async playChain(): Promise<void> {
    const playback = this.requirePlayback();
    await this.start({ mode: "chain" }, 0, playback.duration_s);
  }

  /**
   * Stops for good and releases the audio context, which this player owns: later loads and plays do
   * nothing. For work still pending when a view closes.
   */
  dispose(): void {
    if (this.disposed) return;
    this.stop();
    this.disposed = true;
    this.buffer = null;
    closeContext(this.ctx);
  }

  stop(): void {
    this.generation += 1;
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
    if (this.disposed) return;
    if (!this.buffer) throw new Error("no chain loaded");
    this.stop();
    const generation = this.generation;
    try {
      await this.ctx.resume();
    } catch (error) {
      if (generation === this.generation) throw error;
    }
    if (generation !== this.generation) return;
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
  /** Bumped by every load, play and stop, so an older pending one can see it was superseded. */
  private generation = 0;
  private disposed = false;
  private durationS = 0;
  /** Context time at which the playing WAV's first frame sounded, or would have. */
  private originS = 0;
  private listeners = new Set<(state: WavPlayState) => void>();

  constructor(
    private readonly ctx: AudioContextLike,
    private readonly fetchBytes: (url: string) => Promise<ArrayBuffer>,
  ) {}

  onChange(listener: (state: WavPlayState) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** Resolves to null when a later load, play or stop superseded this one, or after `dispose()`; do not play then. */
  async load(url: string, durationS: number): Promise<AudioBufferLike | null> {
    if (this.disposed) return null;
    this.stop();
    this.buffer = null;
    this.durationS = durationS;
    const generation = this.generation;
    let buffer: AudioBufferLike;
    try {
      buffer = await this.ctx.decodeAudioData(await this.fetchBytes(url));
    } catch (error) {
      // A superseded load has nothing to report; `dispose()` may have closed the context under it.
      if (generation !== this.generation) return null;
      throw error;
    }
    if (generation !== this.generation) return null;
    this.buffer = buffer;
    return buffer;
  }

  async play(label: string): Promise<void> {
    if (this.disposed) return;
    if (!this.buffer) throw new Error("no audio loaded");
    this.stop();
    const generation = this.generation;
    try {
      await this.ctx.resume();
    } catch (error) {
      if (generation === this.generation) throw error;
    }
    if (generation !== this.generation) return;
    this.begin(label, 0);
  }

  /**
   * Plays another render of the same timeline from the current position, or from the start when
   * nothing plays. The old render sounds until the new one is decoded. Resolves to false when a later
   * call superseded this one, or after `dispose()`.
   */
  async swap(url: string, durationS: number, label: string): Promise<boolean> {
    if (this.disposed) return false;
    const generation = ++this.generation;
    let buffer: AudioBufferLike;
    try {
      buffer = await this.ctx.decodeAudioData(await this.fetchBytes(url));
      if (generation === this.generation) await this.ctx.resume();
    } catch (error) {
      if (generation !== this.generation) return false;
      throw error;
    }
    if (generation !== this.generation) return false;
    const position = this.state.mode === "playing" ? Math.max(0, this.ctx.currentTime - this.originS) : 0;
    this.stop();
    this.buffer = buffer;
    this.durationS = durationS;
    // The two renders' tails differ in length, so the new one may already be over.
    this.begin(label, position < durationS ? position : 0);
    return true;
  }

  /** Abandons a pending load, play or swap. What already plays goes on. */
  cancelPending(): void {
    this.generation += 1;
  }

  private begin(label: string, offsetS: number): void {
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
    this.originS = this.ctx.currentTime - offsetS;
    source.start(0, offsetS, this.durationS - offsetS);
    this.set({ mode: "playing", label });
  }

  /**
   * Stops for good and releases the audio context, which this player owns: later loads and plays do
   * nothing. For work still pending when a view closes.
   */
  dispose(): void {
    if (this.disposed) return;
    this.stop();
    this.disposed = true;
    this.buffer = null;
    closeContext(this.ctx);
  }

  stop(): void {
    this.generation += 1;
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
