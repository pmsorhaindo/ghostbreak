import type { StudioBridge } from "../shared/protocol.js";
import { StudioApi } from "./api.js";
import { mountApp } from "./app.js";
import { SlicePlayer, type AudioContextLike } from "./player.js";

declare global {
  interface Window {
    studio: StudioBridge;
  }
}

const root = document.getElementById("app");
if (root) {
  mountApp(root, {
    api: new StudioApi(window.studio),
    createPlayer: (sampleRate) =>
      new SlicePlayer(
        new AudioContext({ sampleRate }) as unknown as AudioContextLike,
        async (url) => (await fetch(url)).arrayBuffer(),
      ),
  });
}
