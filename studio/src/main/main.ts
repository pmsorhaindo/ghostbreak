import { app, BrowserWindow, ipcMain, net, protocol } from "electron";
import { join } from "node:path";
import { resolveAudioRequest } from "./audioProtocol.js";
import { createRpcHandler } from "./ipc.js";
import { RpcCallError, TRANSPORT_CLOSED } from "./rpcClient.js";
import { resolveSidecarCommand, startSidecar, type Sidecar } from "./sidecar.js";
import { AUDIO_SCHEME, RPC_CHANNEL } from "../shared/protocol.js";

protocol.registerSchemesAsPrivileged([
  { scheme: AUDIO_SCHEME, privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true, corsEnabled: true } },
]);

let sidecar: Sidecar | null = null;
let lastExit = "";

function ensureSidecar(cacheDir: string): Sidecar {
  if (sidecar === null) {
    sidecar = startSidecar(resolveSidecarCommand(process.env, cacheDir), (reason) => {
      lastExit = reason;
      sidecar = null;
    });
  }
  return sidecar;
}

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
  const cacheDir = join(app.getPath("userData"), "studio-cache");
  protocol.handle(AUDIO_SCHEME, async (request) => {
    const target = resolveAudioRequest(request.url, cacheDir);
    if (target === null) return new Response("not found", { status: 404 });
    const file = await net.fetch(target);
    const headers = new Headers(file.headers);
    headers.set("Access-Control-Allow-Origin", "*");
    return new Response(file.body, { status: file.status, headers });
  });
  const handler = createRpcHandler(() => ({
    call(method, params) {
      const running = ensureSidecar(cacheDir);
      return running.client.call(method, params).catch((error: unknown) => {
        if (error instanceof RpcCallError && error.code === TRANSPORT_CLOSED && lastExit) {
          throw new RpcCallError({ code: TRANSPORT_CLOSED, message: lastExit });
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
  sidecar?.stop();
  if (process.platform !== "darwin") app.quit();
});
