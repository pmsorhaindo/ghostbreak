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

export function startSidecar(spec: SidecarCommand, onExit?: (reason: string) => void): Sidecar {
  const child = spawn(spec.command, spec.args, { stdio: ["pipe", "pipe", "inherit"] });
  if (!child.stdin || !child.stdout) throw new Error("sidecar stdio is unavailable");
  const client = new RpcClient({ stdin: child.stdin, stdout: child.stdout });
  child.on("error", (error) => {
    client.close();
    onExit?.(`could not start ${spec.command}: ${error.message}`);
  });
  child.on("exit", (code, signal) => onExit?.(`sidecar exited (${signal ?? code})`));
  return {
    client,
    child,
    stop() {
      client.close();
      child.kill();
    },
  };
}
