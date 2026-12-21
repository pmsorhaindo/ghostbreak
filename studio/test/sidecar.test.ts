import { describe, expect, it } from "vitest";
import { resolveSidecarCommand, splitCommand } from "../src/main/sidecar";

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
