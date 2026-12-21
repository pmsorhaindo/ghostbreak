import { spawnSync } from "node:child_process";

/** Resolves a launch command for the real sidecar, or null when it is not installed. */
export function realSidecarCommand(): string | null {
  const candidates = [process.env.GHOSTBREAK_RPC, "ghostbreak-rpc", "python3 -m ghostbreak.rpc"].filter(
    (c): c is string => !!c,
  );
  for (const candidate of candidates) {
    const [cmd = "", ...args] = candidate.split(" ");
    const probe = spawnSync(cmd, [...args, "--help"], { encoding: "utf8", input: "" });
    if (probe.status === 0 || (probe.error === undefined && probe.stdout.length > 0)) return candidate;
  }
  return null;
}
