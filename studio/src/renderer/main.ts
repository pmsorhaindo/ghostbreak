import type { StudioBridge } from "../shared/protocol.js";
import { StudioApi, fetchAudioBytes } from "./api.js";
import { mountApp } from "./app.js";
import { SlicePlayer, WavPlayer, type AudioContextLike } from "./player.js";

declare global {
  interface Window {
    studio: StudioBridge;
  }
}

function audioContext(sampleRate: number): AudioContextLike {
  return new AudioContext({ sampleRate }) as unknown as AudioContextLike;
}

const root = document.getElementById("app");
if (root) {
  mountApp(root, {
    api: new StudioApi(window.studio),
    createPlayer: (sampleRate) => new SlicePlayer(audioContext(sampleRate), (url) => fetchAudioBytes(url)),
    createWavPlayer: (sampleRate) => new WavPlayer(audioContext(sampleRate), (url) => fetchAudioBytes(url)),
  });
}
