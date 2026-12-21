import type { RpcEnvelope, StudioBridge } from "../../src/shared/protocol";

export interface Call {
  method: string;
  params: unknown;
}

export function fakeBridge(handler: (method: string, params: unknown) => RpcEnvelope | Promise<RpcEnvelope>) {
  const calls: Call[] = [];
  const bridge: StudioBridge = {
    async rpc(method, params) {
      calls.push({ method, params });
      return handler(method, params);
    },
  };
  return { bridge, calls };
}

export async function flush(times = 6): Promise<void> {
  for (let i = 0; i < times; i++) await new Promise((resolve) => setTimeout(resolve, 0));
}
