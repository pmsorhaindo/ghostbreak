import { app, BrowserWindow, ipcMain, net, protocol } from "electron";
import { join } from "node:path";
import { serveAudioRequest } from "./audioProtocol.js";
import { createRpcHandler } from "./ipc.js";
import { RpcCallError, TRANSPORT_CLOSED } from "./rpcClient.js";
import { SidecarManager, resolveSidecarCommand, startSidecar } from "./sidecar.js";
import { AUDIO_SCHEME, RPC_CHANNEL } from "../shared/protocol.js";

protocol.registerSchemesAsPrivileged([
  { scheme: AUDIO_SCHEME, privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true, corsEnabled: true } },
]);

const cacheDir = () => join(app.getPath("userData"), "studio-cache");
const sidecar = new SidecarManager((onExit) => startSidecar(resolveSidecarCommand(process.env, cacheDir()), onExit));

async function createWindow(): Promise<void> {
  const window = new BrowserWindow({
    width: 1180,
    height: 820,
    backgroundColor: "#12141a",
    webPreferences: {
      preload: join(__dirname, "..", "preload", "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  await window.loadFile(join(__dirname, "..", "..", "esm", "renderer", "index.html"));
}

app.whenReady().then(async () => {
  protocol.handle(AUDIO_SCHEME, (request) => serveAudioRequest(request.url, cacheDir(), (url) => net.fetch(url)));
  const handler = createRpcHandler(() => ({
    call(method, params) {
      return sidecar.ensure().client.call(method, params).catch((error: unknown) => {
        if (error instanceof RpcCallError && error.code === TRANSPORT_CLOSED && sidecar.lastExit) {
          throw new RpcCallError({ code: TRANSPORT_CLOSED, message: sidecar.lastExit });
        }
        throw error;
      });
    },
  }));
  ipcMain.handle(RPC_CHANNEL, (_event, method: unknown, params: unknown) => handler(method, params));
  await createWindow();
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) void createWindow();
  });
});

app.on("window-all-closed", () => {
  sidecar.stop();
  if (process.platform !== "darwin") app.quit();
});

// Cmd+Q and app.quit() never emit window-all-closed. before-quit fires while windows can still
// send requests, so will-quit stops anything they restarted.
app.on("before-quit", () => sidecar.stop());
app.on("will-quit", () => sidecar.stop());
