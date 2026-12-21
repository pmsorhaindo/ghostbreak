import type { Readable, Writable } from "node:stream";
import type { RpcErrorPayload } from "../shared/protocol.js";

export class RpcCallError extends Error {
  readonly code: number;
  readonly detail?: string;

  constructor(payload: RpcErrorPayload) {
    super(payload.message);
    this.name = "RpcCallError";
    this.code = payload.code;
    this.detail = payload.detail;
  }

  toPayload(): RpcErrorPayload {
    return this.detail === undefined
      ? { code: this.code, message: this.message }
      : { code: this.code, message: this.message, detail: this.detail };
  }
}

export const TRANSPORT_CLOSED = -32000;
export const TIMEOUT = -32001;

export interface RpcTransport {
  stdin: Writable;
  stdout: Readable;
}

interface Pending {
  resolve(value: unknown): void;
  reject(error: RpcCallError): void;
  timer: ReturnType<typeof setTimeout> | undefined;
}

export interface RpcClientOptions {
  timeoutMs?: number;
}

/** JSON-RPC 2.0 over NDJSON, one request per line, one response per line. */
export class RpcClient {
  private nextId = 1;
  private readonly pending = new Map<number, Pending>();
  private buffer = "";
  private closed = false;
  private readonly timeoutMs: number;

  constructor(
    private readonly transport: RpcTransport,
    options: RpcClientOptions = {},
  ) {
    this.timeoutMs = options.timeoutMs ?? 60_000;
    transport.stdout.setEncoding("utf8");
    transport.stdout.on("data", (chunk: string) => this.onData(chunk));
    transport.stdout.on("end", () => this.failAll("sidecar closed its output"));
    transport.stdout.on("close", () => this.failAll("sidecar closed its output"));
    transport.stdin.on("error", () => this.failAll("sidecar input closed"));
  }

  call<T = unknown>(method: string, params?: unknown): Promise<T> {
    if (this.closed) {
      return Promise.reject(new RpcCallError({ code: TRANSPORT_CLOSED, message: "sidecar is not running" }));
    }
    const id = this.nextId++;
    const request: Record<string, unknown> = { jsonrpc: "2.0", id, method };
    if (params !== undefined) request.params = params;
    return new Promise<T>((resolve, reject) => {
      const timer =
        this.timeoutMs > 0
          ? setTimeout(() => {
              this.pending.delete(id);
              reject(new RpcCallError({ code: TIMEOUT, message: `${method} timed out` }));
            }, this.timeoutMs)
          : undefined;
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject, timer });
      this.transport.stdin.write(JSON.stringify(request) + "\n", (error) => {
        if (error) this.settle(id, new RpcCallError({ code: TRANSPORT_CLOSED, message: "could not write to sidecar" }));
      });
    });
  }

  close(): void {
    this.failAll("client closed");
    this.transport.stdin.end();
  }

  private onData(chunk: string): void {
    this.buffer += chunk;
    let newline = this.buffer.indexOf("\n");
    while (newline >= 0) {
      const line = this.buffer.slice(0, newline).trim();
      this.buffer = this.buffer.slice(newline + 1);
      if (line) this.onLine(line);
      newline = this.buffer.indexOf("\n");
    }
  }

  private onLine(line: string): void {
    let message: unknown;
    try {
      message = JSON.parse(line);
    } catch {
      return;
    }
    if (typeof message !== "object" || message === null || Array.isArray(message)) return;
    const { id, result, error } = message as {
      id?: unknown;
      result?: unknown;
      error?: { code?: unknown; message?: unknown; data?: { detail?: unknown } };
    };
    if (typeof id !== "number") return;
    if (error !== undefined && error !== null) {
      const detail = error.data?.detail;
      this.settle(
        id,
        new RpcCallError({
          code: typeof error.code === "number" ? error.code : -32603,
          message: typeof error.message === "string" ? error.message : "RPC error",
          ...(typeof detail === "string" ? { detail } : {}),
        }),
      );
      return;
    }
    this.settle(id, undefined, result);
  }

  private settle(id: number, error?: RpcCallError, result?: unknown): void {
    const entry = this.pending.get(id);
    if (!entry) return;
    this.pending.delete(id);
    if (entry.timer !== undefined) clearTimeout(entry.timer);
    if (error) entry.reject(error);
    else entry.resolve(result);
  }

  private failAll(reason: string): void {
    this.closed = true;
    for (const id of [...this.pending.keys()]) {
      this.settle(id, new RpcCallError({ code: TRANSPORT_CLOSED, message: reason }));
    }
  }
}
