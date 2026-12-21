import type { RpcEnvelope, StudioBridge } from "../shared/protocol.js";
import type {
  ChainPreviewParams,
  KitLayoutParams,
  LayoutComparison,
  SlicePlayback,
} from "../shared/wire.js";

export class StudioRpcError extends Error {
  constructor(
    readonly code: number,
    message: string,
    readonly detail?: string,
  ) {
    super(detail ? `${message}: ${detail}` : message);
    this.name = "StudioRpcError";
  }
}

function unwrap<T>(envelope: RpcEnvelope): T {
  if (!envelope.ok) throw new StudioRpcError(envelope.error.code, envelope.error.message, envelope.error.detail);
  return envelope.result as T;
}

/** Typed wrappers over the two Frontier 3 methods. No planning happens here. */
export class StudioApi {
  constructor(private readonly bridge: StudioBridge) {}

  async kitLayoutCompare(params: Omit<KitLayoutParams, "layout">): Promise<LayoutComparison> {
    const result = unwrap<LayoutComparison>(await this.bridge.rpc("kit.layout", { ...params, layout: "compare" }));
    if (result.schema !== "ghostbreak.kit-layout-comparison") {
      throw new StudioRpcError(-32603, "unexpected kit.layout result", result.schema);
    }
    return result;
  }

  async chainPreview(params: ChainPreviewParams): Promise<SlicePlayback> {
    const result = unwrap<SlicePlayback>(await this.bridge.rpc("kit.chain_preview", params));
    if (result.schema !== "ghostbreak.slice-playback") {
      throw new StudioRpcError(-32603, "unexpected kit.chain_preview result", result.schema);
    }
    return result;
  }
}
