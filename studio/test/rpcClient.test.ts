import { PassThrough } from "node:stream";
import { describe, expect, it, vi } from "vitest";
import { RpcCallError, RpcClient, TIMEOUT, TRANSPORT_CLOSED } from "../src/main/rpcClient";

function setup(timeoutMs = 1000) {
  const stdin = new PassThrough();
  const stdout = new PassThrough();
  const written: string[] = [];
  stdin.on("data", (chunk: Buffer) => written.push(...chunk.toString().split("\n").filter(Boolean)));
  const client = new RpcClient({ stdin, stdout }, { timeoutMs });
  const reply = (value: unknown) => stdout.write(JSON.stringify(value) + "\n");
  return { client, stdin, stdout, written, reply };
}

describe("RpcClient", () => {
  it("writes one NDJSON JSON-RPC 2.0 request per line and resolves the result", async () => {
    const { client, written, reply } = setup();
    const promise = client.call("kit.layout", { kits: [] });
    await vi.waitFor(() => expect(written).toHaveLength(1));
    expect(JSON.parse(written[0]!)).toEqual({ jsonrpc: "2.0", id: 1, method: "kit.layout", params: { kits: [] } });
    reply({ jsonrpc: "2.0", id: 1, result: { ok: 1 } });
    await expect(promise).resolves.toEqual({ ok: 1 });
  });

  it("omits params when none are given", async () => {
    const { client, written } = setup();
    void client.call("locks.registry").catch(() => undefined);
    await vi.waitFor(() => expect(written).toHaveLength(1));
    expect(JSON.parse(written[0]!)).not.toHaveProperty("params");
  });

  it("matches out-of-order responses by id", async () => {
    const { client, written, reply } = setup();
    const a = client.call("a");
    const b = client.call("b");
    await vi.waitFor(() => expect(written).toHaveLength(2));
    reply({ jsonrpc: "2.0", id: 2, result: "B" });
    reply({ jsonrpc: "2.0", id: 1, result: "A" });
    await expect(Promise.all([a, b])).resolves.toEqual(["A", "B"]);
  });

  it("reassembles responses split across chunks and several in one chunk", async () => {
    const { client, stdout, written } = setup();
    const a = client.call("a");
    const b = client.call("b");
    await vi.waitFor(() => expect(written).toHaveLength(2));
    const line1 = JSON.stringify({ jsonrpc: "2.0", id: 1, result: 1 });
    const line2 = JSON.stringify({ jsonrpc: "2.0", id: 2, result: 2 });
    stdout.write(line1.slice(0, 10));
    stdout.write(line1.slice(10) + "\n" + line2 + "\n");
    await expect(Promise.all([a, b])).resolves.toEqual([1, 2]);
  });

  it("rejects with code, message and detail on a JSON-RPC error", async () => {
    const { client, written, reply } = setup();
    const promise = client.call("kit.layout", {});
    await vi.waitFor(() => expect(written).toHaveLength(1));
    reply({ jsonrpc: "2.0", id: 1, error: { code: -32602, message: "Invalid params", data: { detail: "kits is required" } } });
    const error = await promise.catch((e: unknown) => e);
    expect(error).toBeInstanceOf(RpcCallError);
    expect(error).toMatchObject({ code: -32602, message: "Invalid params", detail: "kits is required" });
  });

  it("ignores garbage, notifications and unknown ids", async () => {
    const { client, stdout, written, reply } = setup();
    const promise = client.call("a");
    await vi.waitFor(() => expect(written).toHaveLength(1));
    stdout.write("not json\n[1,2]\n\n");
    reply({ jsonrpc: "2.0", method: "note" });
    reply({ jsonrpc: "2.0", id: 99, result: "stray" });
    reply({ jsonrpc: "2.0", id: 1, result: "ok" });
    await expect(promise).resolves.toBe("ok");
  });

  it("times out a request that gets no response", async () => {
    const { client } = setup(20);
    await expect(client.call("slow")).rejects.toMatchObject({ code: TIMEOUT });
  });

  it("rejects pending calls and later calls when the sidecar closes its output", async () => {
    const { client, stdout, written } = setup();
    const pending = client.call("a");
    await vi.waitFor(() => expect(written).toHaveLength(1));
    stdout.end();
    await expect(pending).rejects.toMatchObject({ code: TRANSPORT_CLOSED });
    await expect(client.call("b")).rejects.toMatchObject({ code: TRANSPORT_CLOSED });
  });
});
