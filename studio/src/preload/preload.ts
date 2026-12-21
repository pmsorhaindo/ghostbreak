import { contextBridge, ipcRenderer } from "electron";
import type { StudioBridge } from "../shared/protocol.js";

// A sandboxed preload can only require electron, so the channel name is repeated here.
// test/protocol.test.ts checks it matches RPC_CHANNEL in shared/protocol.ts.
const RPC_CHANNEL = "studio:rpc";

const bridge: StudioBridge = {
  rpc: (method, params) => ipcRenderer.invoke(RPC_CHANNEL, method, params),
};

contextBridge.exposeInMainWorld("studio", bridge);
