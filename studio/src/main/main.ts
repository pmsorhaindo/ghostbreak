import { app, BrowserWindow, dialog, ipcMain, protocol } from "electron";
import { join } from "node:path";
import { serveAudioRequest } from "./audioProtocol.js";
import { pickFolder } from "./folderPicker.js";
import { createRpcHandler } from "./ipc.js";
import { RpcCallError, TRANSPORT_CLOSED } from "./rpcClient.js";
import { SidecarManager, resolveSidecarCommand, startSidecar, stopSidecarOnQuit } from "./sidecar.js";
import { AUDIO_SCHEME, FOLDER_CHANNEL, RPC_CHANNEL } from "../shared/protocol.js";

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
  protocol.handle(AUDIO_SCHEME, (request) => serveAudioRequest(request.url, cacheDir()));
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
  ipcMain.handle(FOLDER_CHANNEL, (event) => {
    const window = BrowserWindow.fromWebContents(event.sender);
    return pickFolder((options) => (window ? dialog.showOpenDialog(window, options) : dialog.showOpenDialog(options)));
  });
  await createWindow();
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) void createWindow();
  });
});

app.on("window-all-closed", () => {
  void sidecar.stop();
  if (process.platform !== "darwin") app.quit();
});

// Cmd+Q and app.quit() never emit window-all-closed.
stopSidecarOnQuit(app, sidecar);
