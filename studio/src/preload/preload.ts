import { contextBridge, ipcRenderer } from "electron";
import type { StudioBridge } from "../shared/protocol.js";

// A sandboxed preload can only require electron, so the channel names are repeated here.
// test/protocol.test.ts checks they match shared/protocol.ts.
const RPC_CHANNEL = "studio:rpc";
const FOLDER_CHANNEL = "studio:pick-folder";

const bridge: StudioBridge = {
  rpc: (method, params) => ipcRenderer.invoke(RPC_CHANNEL, method, params),
  pickFolder: () => ipcRenderer.invoke(FOLDER_CHANNEL),
};

contextBridge.exposeInMainWorld("studio", bridge);
