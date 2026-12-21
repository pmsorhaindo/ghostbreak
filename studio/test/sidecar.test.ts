import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { SidecarManager, resolveSidecarCommand, splitCommand, startSidecar, type Sidecar } from "../src/main/sidecar";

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
    const started: { sidecar: Sidecar; exit: (reason: string) => void; stop: ReturnType<typeof vi.fn> }[] = [];
    const manager = new SidecarManager((exit) => {
      const stop = vi.fn();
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

describe("main process quit hooks", () => {
  it("stops the sidecar on every way out, because Cmd+Q never emits window-all-closed", () => {
    const source = readFileSync(join(__dirname, "..", "src", "main", "main.ts"), "utf8");
    expect(source).toContain('app.on("before-quit", () => sidecar.stop());');
    expect(source).toContain('app.on("will-quit", () => sidecar.stop());');
  });
});
