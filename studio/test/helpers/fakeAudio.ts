import type { AudioBufferLike, AudioContextLike, SourceLike } from "../../src/renderer/player";

export class FakeSource implements SourceLike {
  buffer: AudioBufferLike | null = null;
  onended: (() => void) | null = null;
  started: { when?: number; offset?: number; duration?: number } | null = null;
  stopped = false;
  connect(): void {}
  start(when?: number, offset?: number, duration?: number): void {
    this.started = { when, offset, duration };
  }
  stop(): void {
    this.stopped = true;
  }
}

export class FakeContext implements AudioContextLike {
  currentTime = 0;
  destination = {};
  sources: FakeSource[] = [];
  decoded = 0;
  closed = 0;
  constructor(private readonly buffer: AudioBufferLike) {}
  async decodeAudioData(_bytes?: ArrayBuffer): Promise<AudioBufferLike> {
    this.decoded += 1;
    return this.buffer;
  }
  createBufferSource(): FakeSource {
    const source = new FakeSource();
    this.sources.push(source);
    return source;
  }
  async resume(): Promise<void> {}
  async close(): Promise<void> {
    this.closed += 1;
  }
}

export function fakeBuffer(length = 1000, sampleRate = 44100): AudioBufferLike {
  const data = new Float32Array(length).map((_, i) => Math.sin(i / 10));
  return { length, sampleRate, duration: length / sampleRate, getChannelData: () => data };
}
