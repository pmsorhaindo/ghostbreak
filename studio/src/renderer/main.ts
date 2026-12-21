import type { StudioBridge } from "../shared/protocol.js";
import { StudioApi } from "./api.js";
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

async function fetchBytes(url: string): Promise<ArrayBuffer> {
  return (await fetch(url)).arrayBuffer();
}

const root = document.getElementById("app");
if (root) {
  mountApp(root, {
    api: new StudioApi(window.studio),
    createPlayer: (sampleRate) => new SlicePlayer(audioContext(sampleRate), fetchBytes),
    createWavPlayer: (sampleRate) => new WavPlayer(audioContext(sampleRate), fetchBytes),
  });
}
