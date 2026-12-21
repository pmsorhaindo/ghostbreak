import { spawn, type ChildProcess } from "node:child_process";
import { RpcClient } from "./rpcClient.js";

export interface SidecarCommand {
  command: string;
  args: string[];
}

export function splitCommand(text: string): string[] {
  const parts: string[] = [];
  const pattern = /"([^"]*)"|'([^']*)'|(\S+)/g;
  for (const match of text.matchAll(pattern)) {
    parts.push(match[1] ?? match[2] ?? match[3] ?? "");
  }
  return parts;
}

/**
 * `GHOSTBREAK_RPC` overrides the launch command (for example
 * `python3 -m ghostbreak.rpc` or a venv path). The default is the
 * `ghostbreak-rpc` console script from `pip install -e .`.
 */
export function resolveSidecarCommand(
  env: Record<string, string | undefined>,
  cacheDir: string,
): SidecarCommand {
  const override = env.GHOSTBREAK_RPC?.trim();
  const parts = override ? splitCommand(override) : ["ghostbreak-rpc"];
  const [command = "ghostbreak-rpc", ...args] = parts;
  return { command, args: [...args, "--cache-dir", cacheDir] };
}

export interface Sidecar {
  client: RpcClient;
  child: ChildProcess;
  stop(): void;
}

export const STOP_GRACE_MS = 2000;

/**
 * `stop()` closes stdin, which ends the sidecar's read loop once the current request is done, so a
 * vote or a pool commit is not cut off half-written. It is killed only if still alive after `graceMs`.
 */
export function startSidecar(
  spec: SidecarCommand,
  onExit?: (reason: string) => void,
  graceMs: number = STOP_GRACE_MS,
): Sidecar {
  const child = spawn(spec.command, spec.args, { stdio: ["pipe", "pipe", "inherit"] });
  if (!child.stdin || !child.stdout) throw new Error("sidecar stdio is unavailable");
  const client = new RpcClient({ stdin: child.stdin, stdout: child.stdout });
  let reported = false;
  const report = (reason: string) => {
    if (reported) return;
    reported = true;
    onExit?.(reason);
  };
  child.on("error", (error) => {
    client.close();
    report(`could not start ${spec.command}: ${error.message}`);
  });
  let killTimer: ReturnType<typeof setTimeout> | undefined;
  child.on("exit", (code, signal) => {
    clearTimeout(killTimer);
    report(`sidecar exited (${signal ?? code})`);
  });
  return {
    client,
    child,
    stop() {
      client.close();
      if (killTimer !== undefined || child.exitCode !== null || child.signalCode !== null) return;
      killTimer = setTimeout(() => child.kill(), graceMs);
      killTimer.unref();
    },
  };
}

export type StartSidecar = (onExit: (reason: string) => void) => Sidecar;

/** Owns the one running sidecar: starts it on demand, forgets it on exit or stop. */
export class SidecarManager {
  /** Why the last sidecar went away by itself, or "" after a deliberate stop. */
  lastExit = "";
  private current: Sidecar | null = null;

  constructor(private readonly start: StartSidecar) {}

  ensure(): Sidecar {
    if (this.current === null) {
      const started: Sidecar = this.start((reason) => {
        // A stopped sidecar exits after its replacement may have started; ignore it then.
        if (this.current !== started) return;
        this.lastExit = reason;
        this.current = null;
      });
      this.current = started;
    }
    return this.current;
  }

  /** Safe to call more than once. The next `ensure()` starts a new process. */
  stop(): void {
    const running = this.current;
    this.current = null;
    this.lastExit = "";
    running?.stop();
  }
}
