import { isAllowedMethod, type RpcEnvelope } from "../shared/protocol.js";
import { RpcCallError } from "./rpcClient.js";

export interface Caller {
  call(method: string, params?: unknown): Promise<unknown>;
}

const INVALID_REQUEST = -32600;
const INTERNAL_ERROR = -32603;

/** Forwards allow-listed methods to the sidecar and never throws across IPC. */
export function createRpcHandler(getCaller: () => Caller) {
  return async (method: unknown, params: unknown): Promise<RpcEnvelope> => {
    if (!isAllowedMethod(method)) {
      return { ok: false, error: { code: INVALID_REQUEST, message: "method is not exposed to the studio UI" } };
    }
    try {
      return { ok: true, result: await getCaller().call(method, params) };
    } catch (error) {
      if (error instanceof RpcCallError) return { ok: false, error: error.toPayload() };
      return { ok: false, error: { code: INTERNAL_ERROR, message: "sidecar request failed" } };
    }
  };
}
