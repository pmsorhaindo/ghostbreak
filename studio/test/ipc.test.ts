import { describe, expect, it, vi } from "vitest";
import { createRpcHandler } from "../src/main/ipc";
import { RpcCallError } from "../src/main/rpcClient";
import { ALLOWED_METHODS, isAllowedMethod } from "../src/shared/protocol";

describe("createRpcHandler", () => {
  it("forwards allow-listed methods and wraps the result", async () => {
    const call = vi.fn().mockResolvedValue({ schema: "x" });
    const handler = createRpcHandler(() => ({ call }));
    await expect(handler("kit.layout", { a: 1 })).resolves.toEqual({ ok: true, result: { schema: "x" } });
    expect(call).toHaveBeenCalledWith("kit.layout", { a: 1 });
  });

  it("only exposes the Frontier 3 methods", () => {
    expect([...ALLOWED_METHODS]).toEqual(["kit.layout", "kit.chain_preview"]);
    expect(isAllowedMethod("pattern.render")).toBe(false);
    expect(isAllowedMethod(42)).toBe(false);
  });

  it("refuses other methods without calling the sidecar", async () => {
    const call = vi.fn();
    const handler = createRpcHandler(() => ({ call }));
    const envelope = await handler("pattern.render", {});
    expect(envelope).toMatchObject({ ok: false, error: { code: -32600 } });
    expect(call).not.toHaveBeenCalled();
  });

  it("maps RpcCallError to an error envelope and hides other failures", async () => {
    const detailed = createRpcHandler(() => ({
      call: () => Promise.reject(new RpcCallError({ code: -32602, message: "Invalid params", detail: "bad" })),
    }));
    await expect(detailed("kit.layout", {})).resolves.toEqual({
      ok: false,
      error: { code: -32602, message: "Invalid params", detail: "bad" },
    });
    const opaque = createRpcHandler(() => ({ call: () => Promise.reject(new Error("/secret/path")) }));
    const envelope = await opaque("kit.layout", {});
    expect(JSON.stringify(envelope)).not.toContain("/secret/path");
    expect(envelope.ok).toBe(false);
  });
});
