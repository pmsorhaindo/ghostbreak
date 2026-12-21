import { EventEmitter } from "node:events";
import { describe, expect, it, vi } from "vitest";
import { SidecarManager, resolveSidecarCommand, splitCommand, startSidecar, stopSidecarOnQuit, type Sidecar } from "../src/main/sidecar";

describe("sidecar command", () => {
  it("defaults to the ghostbreak-rpc console script with the cache dir", () => {
    expect(resolveSidecarCommand({}, "/cache")).toEqual({ command: "ghostbreak-rpc", args: ["--cache-dir", "/cache"] });
  });

  it("honours GHOSTBREAK_RPC with arguments and quotes", () => {
    expect(resolveSidecarCommand({ GHOSTBREAK_RPC: `python3 -m ghostbreak.rpc` }, "/c")).toEqual({
      command: "python3",
      args: ["-m", "ghostbreak.rpc", "--cache-dir", "/c"],
    });
    expect(splitCommand(`"/opt/my venv/bin/ghostbreak-rpc" --quiet`)).toEqual(["/opt/my venv/bin/ghostbreak-rpc", "--quiet"]);
  });

  it("ignores a blank override", () => {
    expect(resolveSidecarCommand({ GHOSTBREAK_RPC: "  " }, "/c").command).toBe("ghostbreak-rpc");
  });
});

describe("startSidecar", () => {
  const node = (script: string) => ({ command: process.execPath, args: ["-e", script] });

  it("lets a sidecar finish and exit by itself when stopped", async () => {
    const onExit = vi.fn();
    const sidecar = startSidecar(node(`process.stdin.resume().on("end", () => setTimeout(() => process.exit(7), 50))`), onExit);
    sidecar.stop();
    sidecar.stop();
    await vi.waitFor(() => expect(onExit).toHaveBeenCalledTimes(1), 5000);
    expect(onExit).toHaveBeenCalledWith("sidecar exited (7)");
  });

  it("kills a sidecar that ignores the end of its input", async () => {
    const onExit = vi.fn();
    const sidecar = startSidecar(node("setInterval(() => {}, 1000)"), onExit, 50);
    sidecar.stop();
    await vi.waitFor(() => expect(onExit).toHaveBeenCalledWith("sidecar exited (SIGTERM)"), 5000);
  });

  it("reports a command that cannot start once", async () => {
    const onExit = vi.fn();
    startSidecar({ command: "/nonexistent/ghostbreak-rpc", args: [] }, onExit);
    await vi.waitFor(() => expect(onExit).toHaveBeenCalled());
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(onExit).toHaveBeenCalledTimes(1);
    expect(onExit.mock.calls[0]![0]).toContain("could not start");
  });
});

describe("SidecarManager", () => {
  function setup() {
    const started: { sidecar: Sidecar; exit: (reason: string) => void; stop: () => Promise<void> }[] = [];
    const manager = new SidecarManager((exit) => {
      const stop = vi.fn(async () => {});
      const sidecar = { stop } as unknown as Sidecar;
      started.push({ sidecar, exit, stop });
      return sidecar;
    });
    return { manager, started };
  }

  it("reuses the running sidecar and restarts after it exits, keeping the reason", () => {
    const { manager, started } = setup();
    expect(manager.ensure()).toBe(manager.ensure());
    expect(started).toHaveLength(1);
    started[0]!.exit("sidecar exited (1)");
    expect(manager.lastExit).toBe("sidecar exited (1)");
    expect(manager.ensure()).toBe(started[1]!.sidecar);
  });

  it("starts a new sidecar right after stop, and a late exit does not drop it", () => {
    const { manager, started } = setup();
    manager.ensure();
    manager.stop();
    manager.stop();
    expect(started[0]!.stop).toHaveBeenCalledTimes(1);
    const replacement = manager.ensure();
    started[0]!.exit("sidecar exited (0)");
    expect(manager.ensure()).toBe(replacement);
    expect(manager.lastExit).toBe("");
    expect(started).toHaveLength(2);
  });
});

describe("stopSidecarOnQuit", () => {
  /** Like Electron: quit() emits will-quit and leaves unless a listener prevented it. */
  class FakeApp extends EventEmitter {
    quits = 0;
    left = false;
    quit(): void {
      this.quits += 1;
      let prevented = false;
      this.emit("will-quit", { preventDefault: () => (prevented = true) });
      this.left = !prevented;
    }
  }
  function quitting(script: string, graceMs: number) {
    const app = new FakeApp();
    const manager = new SidecarManager((onExit) =>
      startSidecar({ command: process.execPath, args: ["-e", script] }, onExit, graceMs),
    );
    stopSidecarOnQuit(app, manager);
    return { app, manager };
  }

  it("holds the quit until the sidecar finished its work and exited, then quits once", async () => {
    const { app, manager } = quitting(`process.stdin.resume().on("end", () => setTimeout(() => process.exit(7), 100))`, 10_000);
    const { child } = manager.ensure();
    app.quit();
    expect(app.left).toBe(false);
    await vi.waitFor(() => expect(app.left).toBe(true), 5000);
    expect(child.exitCode).toBe(7);
    expect(app.quits).toBe(2);
  });

  it("also waits for a sidecar that closing the last window already stopped", async () => {
    const { app, manager } = quitting(`process.stdin.resume().on("end", () => process.exit(7))`, 10_000);
    const { child } = manager.ensure();
    void manager.stop();
    app.quit();
    expect(app.left).toBe(false);
    await vi.waitFor(() => expect(app.left).toBe(true), 5000);
    expect(child.exitCode).toBe(7);
  });

  it("kills a sidecar that ignores the end of its input, and quits", async () => {
    const { app, manager } = quitting("setInterval(() => {}, 1000)", 50);
    const { child } = manager.ensure();
    app.quit();
    expect(app.left).toBe(false);
    await vi.waitFor(() => expect(app.left).toBe(true), 5000);
    await vi.waitFor(() => expect(child.signalCode).toBe("SIGTERM"), 5000);
  });

  it("quits at once when no sidecar runs", () => {
    const { app } = quitting("", 50);
    app.quit();
    expect(app.left).toBe(true);
    expect(app.quits).toBe(1);
  });
});
