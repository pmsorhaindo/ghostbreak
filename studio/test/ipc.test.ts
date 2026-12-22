import { describe, expect, it, vi } from "vitest";
import { pickFolder } from "../src/main/folderPicker";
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

  it("exposes only the methods the studio views use and refuses the rest", () => {
    expect([...ALLOWED_METHODS]).toEqual([
      "kit.layout",
      "kit.chain_preview",
      "pattern.render",
      "generate.candidates",
      "rating.pair",
      "rating.vote",
      "rating.list",
      "rating.summary",
      "prefs.fit",
      "prefs.get",
      "prefs.reload",
      "process.preview",
      "process.commit",
      "kits.genres",
      "kits.sources.list",
      "kits.sources.set",
      "kits.sources.scan",
      "kits.generate",
      "kits.list",
      "kits.get",
      "kits.delete",
      "kits.evaluate",
      "kits.rate",
      "kits.learn",
      "patterns.generate_family",
      "patterns.list",
      "patterns.delete",
      "patterns.audition",
      "combo.rate",
      "combo.ratings",
      "banks.preview_plan",
      "banks.build",
    ]);
    expect(isAllowedMethod("pattern.render")).toBe(true);
    expect(isAllowedMethod("process.preview")).toBe(true);
    expect(isAllowedMethod("generate.bank")).toBe(false);
    expect(isAllowedMethod(42)).toBe(false);
  });

  it("refuses other methods without calling the sidecar", async () => {
    const call = vi.fn();
    const handler = createRpcHandler(() => ({ call }));
    const envelope = await handler("generate.bank", {});
    expect(envelope).toMatchObject({ ok: false, error: { code: -32600 } });
    expect(call).not.toHaveBeenCalled();
  });

  it("forwards the pattern bank calls unchanged and passes their error details back", async () => {
    const call = vi.fn().mockResolvedValue({ deleted: ["p"], count: 1 });
    const handler = createRpcHandler(() => ({ call }));
    for (const [method, params] of [
      ["patterns.audition", { pattern_id: "p", kit_id: "k", fill_active: true }],
      ["combo.rate", { pattern_id: "p", kit_id: "k", combo_rating: 5 }],
      ["banks.build", { slots: [], set_name: "S", project_name: "P" }],
      ["patterns.delete", { family_id: "f" }],
    ] as const) {
      expect((await handler(method, params)).ok).toBe(true);
      expect(call).toHaveBeenLastCalledWith(method, params);
    }
    const missing = createRpcHandler(() => ({
      call: () => Promise.reject(new RpcCallError({ code: -32005, message: "Kit not found", detail: "no stored kit k" })),
    }));
    await expect(missing("kits.delete", { kit_id: "k" })).resolves.toEqual({
      ok: false,
      error: { code: -32005, message: "Kit not found", detail: "no stored kit k" },
    });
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

describe("pickFolder", () => {
  it("asks for one directory and returns its path, or null when cancelled", async () => {
    const show = vi.fn().mockResolvedValue({ canceled: false, filePaths: ["/samples"] });
    await expect(pickFolder(show)).resolves.toBe("/samples");
    expect(show.mock.calls[0]![0].properties).toEqual(["openDirectory"]);
    await expect(pickFolder(async () => ({ canceled: true, filePaths: [] }))).resolves.toBeNull();
    await expect(pickFolder(async () => ({ canceled: false, filePaths: [] }))).resolves.toBeNull();
  });
});
